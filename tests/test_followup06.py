from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock
import zipfile
import numpy as np
from followup04.protocol import build_plan as p4
from followup05.protocol import build_plan as p5
from followup06.protocol import build_plan,QUESTIONS,ARMS,check_frozen,ROOT,implementation_hash,verify_installation,file_hash,recorded_reference_hashes
from followup06.analysis import (gaussian_posterior,gaussian_velocity,mixture_posterior,mixture_cdf,
                                 crps,decomposition,analytic_reference)
from followup06.codec import encode,decode
from followup06 import campaign
from followup06.report import package,build_report


def plan_fixture():
    base=json.loads((ROOT/'configs/baseline64.json').read_text())
    old=p5(Path('/project'),Path('/project/runs/followup05'),base,p4(Path('/project'),Path('/project/runs/followup04'),base,True))
    return build_plan(Path('/project'),Path('/experiment'),base,old)


class Followup06PlanTests(unittest.TestCase):
    def test_every_question_has_work_and_all_arms_have_three_training_seeds(self):
        p=plan_fixture(); self.assertEqual(set(p['question_coverage']),set(QUESTIONS))
        self.assertTrue(all(p['question_coverage'].values()))
        new=[m for m in p['models'].values() if m['origin']=='new']
        self.assertEqual({m['label'] for m in new},set(ARMS))
        for arm in ARMS:
            selected=[m for m in new if m['label']==arm]
            self.assertEqual({m['seed'] for m in selected},{2445,2446,2447})
            self.assertEqual({m['optimizer_updates'] for m in selected},{200,2000,10000})
        self.assertEqual(p['expected_new_optimizer_updates'],330000)

    def test_no_long_chain_precedes_breadth_and_early_snapshots(self):
        p=plan_fixture(); jobs=p['jobs']; train=[j for j in jobs if j['kind']=='train']
        self.assertEqual([j['spec']['target'] for j in train],sorted(j['spec']['target'] for j in train))
        first=next(i for i,j in enumerate(jobs) if j['kind']=='train')
        self.assertTrue({'analytic','toy','metrics','teacher'}.issubset({j['kind'] for j in jobs[:first]}))
        self.assertTrue({'sampling','condition','code','precision','controls'}.issubset({j['spec'].get('family') for j in jobs[:first]}))
        self.assertEqual(sum(j['spec']['target']==200 for j in train),33)

    def test_job_graph_is_topological_and_training_uses_original_split_only(self):
        p=plan_fixture(); seen=set()
        for j in p['jobs']:
            self.assertTrue(set(j['depends_on']).issubset(seen)); self.assertNotIn(j['id'],seen); seen.add(j['id'])
            self.assertTrue(j['output'].startswith('/experiment/'))
            if j['kind']=='train':
                cfg=j['spec']['config']; self.assertEqual(cfg['batch_size']*cfg['accumulation'],32)
                self.assertEqual(cfg['image_size'],64); self.assertEqual(cfg['base_channels'],32)
                self.assertFalse(any(k in cfg for k in ('research','followup04','followup05')))
        self.assertFalse(p['final_test_used']); self.assertIn('not the project deadline',p['meeting'])

    def test_existing_direct_model_is_a_control_and_never_retrained_for_denoising(self):
        p=plan_fixture()
        self.assertFalse(any(j['kind']=='train' and p['models'][j['spec']['model']]['label']=='direct' for j in p['jobs']))
        self.assertEqual(sum(j['kind']=='train' and p['models'][j['spec']['model']]['label']=='inpaint_direct' for j in p['jobs']),9)

    def test_reflow_depends_on_train_only_teacher_pairs_and_warm_start_counts_a_second_model(self):
        p=plan_fixture()
        for j in p['jobs']:
            if j['kind']!='train': continue
            s=j['spec']['config']['followup06']
            if s['arm']=='reflow': self.assertIn('teacher_pairs',j['depends_on'])
            if s['arm']=='mean_start': self.assertEqual(s['source'],'denoiser'); self.assertIn('direct_checkpoint',s)

    def test_all_four_archived_hashes_are_unchanged(self):
        self.assertEqual(len(check_frozen()),4)

    def test_archived_weights_are_bound_to_recorded_provenance(self):
        models={'a':dict(origin='archived',previous_model_id='old_a'),'b':dict(origin='archived',previous_model_id='old_b')}
        previous=dict(references={'old_a':dict(checkpoint_sha256='aaa')},jobs=[dict(id='train_b',kind='train',model='old_b')])
        status=dict(jobs={'train_b':dict(state='completed',outputs=dict(checkpoint_sha256='bbb'))})
        self.assertEqual(recorded_reference_hashes(previous,status,models),dict(a='aaa',b='bbb'))
        status['jobs']['train_b']['state']='failed'
        with self.assertRaises(ValueError): recorded_reference_hashes(previous,status,models)


class Followup06MathTests(unittest.TestCase):
    def test_mse_decomposition_is_exact_and_averaging_reduces_variance_not_fixed_bias(self):
        x=np.array([1.,2.]); draws=np.array([[2.,2.],[0.,4.],[2.,0.],[0.,2.]])
        r=decomposition(x,draws)
        self.assertAlmostEqual(r['identity_residual'],0.,places=14)
        self.assertGreater(r['mean_individual_mse'],r['mean_image_mse'])

    def test_one_euler_step_of_exact_gaussian_field_is_the_posterior_mean(self):
        z=np.array([-2.,0.,3.]); mean,var=gaussian_posterior(.4,.2)
        np.testing.assert_allclose(z+gaussian_velocity(z,0.,.4,.2),mean,atol=1e-14)
        rows=[r for r in analytic_reference()['rows'] if r['sigma']==.2]
        self.assertAlmostEqual(rows[0]['output_variance'],0.)
        self.assertLess(abs(rows[-1]['output_variance']-var),.001)
        self.assertGreater(rows[-1]['expected_single_sample_mse'],rows[0]['expected_single_sample_mse'])

    def test_mixture_conditioning_preserves_symmetric_modes_and_updates_with_observation(self):
        w,m,v=mixture_posterior(0.,.4)
        np.testing.assert_allclose(w,[.5,.5]); self.assertAlmostEqual(m[0],-m[1]); self.assertGreater(v,0)
        self.assertAlmostEqual(float(mixture_cdf(0.,0.,.4)),.5)
        wp,_,_=mixture_posterior(1.,.1); self.assertGreater(wp[1],.999)
        cdf=mixture_cdf(np.linspace(-2,2,500),0.,.4)
        self.assertTrue(np.all(np.diff(cdf)>=0)); self.assertLess(cdf[0],1e-8); self.assertGreater(cdf[-1],1-1e-8)

    def test_crps_matches_pairwise_definition_and_point_prediction_absolute_error(self):
        a=np.array([-.5,.1,.7,1.]); y=.2
        expected=np.mean(abs(a-y))-.5*np.mean(abs(a[:,None]-a[None,:]))
        self.assertAlmostEqual(float(crps(a,y)),expected)
        self.assertAlmostEqual(float(crps(np.full(16,.7),.1)),.6)


class Followup06CodecTests(unittest.TestCase):
    def test_all_bit_widths_roundtrip_the_actual_packet_with_quantization_bound(self):
        a=np.random.RandomState(8).uniform(-2,2,(1,3,9,7)).astype(np.float32)
        for bits in (4,6,8,12,16):
            packet,r=encode(a,bits,3.,scale=1.2,coordinate='centred'); b,h=decode(packet)
            self.assertEqual(b.shape,a.shape); self.assertEqual(h['coordinate'],'centred')
            self.assertEqual(len(packet),r['packet_bytes']); self.assertEqual(r['packet_bytes'],r['payload_bytes']+r['header_bytes'])
            self.assertLessEqual(float(abs(a-b).max()),3*1.2/(2**(bits-1)-1)/2+1e-6)

    def test_centred_coordinate_uses_decoder_side_information_without_hiding_it(self):
        y=np.array([.9,-.8],dtype=np.float32); x=y+np.array([.001,-.002],dtype=np.float32)
        packet,_=encode(x-y,8,.01,coordinate='centred'); residual,header=decode(packet)
        np.testing.assert_allclose(y+residual,x,atol=.00005)
        self.assertEqual(header['coordinate'],'centred')
        self.assertGreater(len(packet),0)

    def test_clipping_is_reported_and_invalid_scales_rejected(self):
        packet,r=encode(np.array([-10.,0.,10.]),8,1.)
        b,_=decode(packet); np.testing.assert_allclose(b,[-1.,0.,1.]); self.assertAlmostEqual(r['clipped_fraction'],2/3)
        for bits,radius,scale in [(3,1,1),(8,0,1),(8,1,0),(8,float('nan'),1)]:
            with self.assertRaises(ValueError): encode([0.],bits,radius,scale)


class Followup06HandoffTests(unittest.TestCase):
    def test_update_detects_missing_tests_and_changed_implementation(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); names=['tests/test_followup06.py','tests/test_followup06_runtime.py','followup06/runtime.py']
            for name in names:
                path=root/name; path.parent.mkdir(parents=True,exist_ok=True); path.write_text('fixture')
            manifest=dict(files=[dict(path=n,sha256=file_hash(root/n)) for n in names],implementation_sha256=implementation_hash(root))
            (root/'FOLLOWUP06_UPDATE_MANIFEST.json').write_text(json.dumps(manifest))
            self.assertEqual(verify_installation(root)['files_verified'],3)
            (root/names[1]).unlink()
            with self.assertRaises(ValueError): verify_installation(root)

    def test_result_bundle_protects_breadth_and_omits_training_tensors(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'campaign'; root.mkdir(); jobs=[]; status=dict(state='running',jobs={})
            for n in range(2):
                folder=root/'jobs'/str(n); (folder/'examples').mkdir(parents=True)
                (folder/'summary.json').write_text('{}'); (folder/'latest.pt').write_bytes(b'weights')
                for k in range(3): (folder/'examples'/('%d.png'%k)).write_bytes(bytes([k])*20)
                jobs.append(dict(id=str(n),output=str(folder))); status['jobs'][str(n)]=dict(state='completed')
            (root/'plan.json').write_text(json.dumps(dict(jobs=jobs))); (root/'status.json').write_text(json.dumps(status))
            with zipfile.ZipFile(package(root,max_image_mb=40/1024**2)) as z:
                self.assertIn('jobs/0/examples/0.png',z.namelist()); self.assertIn('jobs/1/examples/0.png',z.namelist())
                self.assertFalse(any(n.endswith('.pt') for n in z.namelist()))
                manifest=json.loads(z.read('bundle_manifest.json')); self.assertEqual(len(manifest['omitted_examples']),4)
                for r in manifest['files']:
                    self.assertEqual(__import__('hashlib').sha256(z.read(r['path'])).hexdigest(),r['sha256'])

    def test_controller_continues_independent_families_and_resume_retries_failed_work(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); plan=dict(jobs=[dict(id='a',kind='analytic',questions=['R1'],depends_on=[]),
                dict(id='b',kind='analytic',questions=['R2'],depends_on=['a']),dict(id='c',kind='analytic',questions=['R3'],depends_on=[])])
            state=dict(jobs={}); failure=[True]; called=[]
            def execute(j,*args):
                called.append(j['id'])
                if j['id']=='a' and failure[0]: raise ValueError('fixture')
                return dict(hash=j['id'])
            with mock.patch.object(campaign,'execute',side_effect=execute),mock.patch.object(campaign,'validate_job',side_effect=lambda j,*args:dict(hash=j['id'])),mock.patch.object(campaign,'build_report'),mock.patch.object(campaign,'refresh'):
                campaign.run_jobs(plan,state,root,None,time.monotonic()+20)
                self.assertEqual(state['jobs']['c']['state'],'completed'); self.assertEqual(state['jobs']['b']['state'],'blocked')
                called.clear(); failure[0]=False; campaign.run_jobs(plan,state,root,None,time.monotonic()+20)
                self.assertEqual(called,['a','b']); self.assertEqual(state['state'],'completed')

    def test_stop_request_prevents_another_job_without_discarding_results(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); (root/'STOP_AFTER_JOB').touch(); state=dict(jobs={'old':dict(state='completed')})
            campaign.run_jobs(dict(jobs=[dict(id='next')]),state,root,None,time.monotonic()+10)
            self.assertEqual(state['state'],'stopped_by_user'); self.assertEqual(state['jobs']['old']['state'],'completed')


if __name__=='__main__': unittest.main()
