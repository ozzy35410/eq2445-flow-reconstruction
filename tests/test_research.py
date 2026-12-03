import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile
from unittest import mock

import numpy as np
from research.protocol import make_jobs, nfe, validate_case, validate_research
from research.report import paired_changes, condition_key, package_results

HAS_RUNTIME=all(importlib.util.find_spec(n) is not None for n in ('torch','flow_matching'))


class ResearchProtocolTests(unittest.TestCase):
    def jobs(self,stage='diagnostics'):
        return make_jobs('/long.pt','/short.pt',dict(seed=2445),'/output',stage)

    def test_200_steps_and_matched_nfe_are_both_included(self):
        jobs={j['id']:j for j in self.jobs()}
        self.assertEqual(jobs['solver_euler_200']['case']['steps'],200)
        self.assertEqual(jobs['solver_midpoint_200']['case']['steps'],200)
        self.assertEqual(nfe('midpoint',100),nfe('euler',200))
        self.assertEqual(nfe('midpoint',200),nfe('euler',400))
        self.assertTrue(jobs['solver_euler_400']['case']['keep_float'])

    def test_diagnostics_reuse_checkpoints_without_training_or_test_split(self):
        jobs=self.jobs()
        self.assertTrue(all(j['kind']=='evaluate' for j in jobs))
        self.assertEqual({j['checkpoint'] for j in jobs},{'/long.pt','/short.pt'})
        self.assertTrue(all(j['case']['limit']==200 for j in jobs if j['case']['family']!='calibration'))
        cases=[json.dumps((j['checkpoint'],j['case']),sort_keys=True) for j in jobs]
        self.assertEqual(len(cases),len(set(cases)))

    def test_clean_observation_label_and_warm_start_are_distinct(self):
        jobs={j['id']:j for j in self.jobs()}
        self.assertEqual(jobs['clean_sigma0']['case']['sigmas'],[0.])
        self.assertIsNone(jobs['clean_sigma0']['case']['model_sigma'])
        self.assertEqual(jobs['clean_label005']['case']['model_sigma'],.05)
        self.assertEqual(jobs['warm_start_diagnostic']['case']['initial'],'observed')
        self.assertEqual(jobs['short_low_noise']['checkpoint'],'/short.pt')

    def test_path_changes_retrain_and_keep_immutable_early_snapshots(self):
        jobs=self.jobs('paths')
        training=[j for j in jobs if j['kind']=='train']
        self.assertEqual(len(training),6)
        self.assertEqual({j['config']['research']['mode'] for j in training},
                         {'conditional_observed','conditional_latent','unconditional_latent'})
        for j in training:
            self.assertEqual(j['config']['keep_every'],2000)
            self.assertIn('step_%06d.pt'%j['target'],j['checkpoint'])
            self.assertNotEqual(j['checkpoint'],'/long.pt')
        unconditional=[j for j in jobs if j['kind']=='evaluate' and 'unconditional' in j['id']]
        self.assertTrue(all(j['case']['family']=='roundtrip' for j in unconditional))

    def test_invalid_numerical_and_quantization_cases_fail_early(self):
        template=self.jobs()[0]['case']
        for changes in ({'steps':0},{'method':'rk999'},{'precision':'int8'},
                        {'sigmas':[0.,float('nan')]},{'sigmas':[.2,.2]},
                        {'weight_bits':1},{'latent_bits':8}):
            with self.assertRaises(ValueError):validate_case(dict(template,**changes))
        for p in (float('nan'),1.,-.1):
            with self.assertRaises(ValueError):validate_research(dict(mode='conditional_latent',zero_probability=p))

    def test_full_condition_key_never_mixes_noise_levels(self):
        def row(sigma,score):
            return dict(image='same.jpg',sigma=sigma,model_sigma=sigma,observation_seed=0,latent_seed=0,
                        distortion='model',mse=1.,psnr=score,dists=.1,lpips=.01)
        first=[row(.05,30),row(.2,25)]
        second=[row(.2,24),row(.05,30)]
        result=paired_changes(first,second,draws=20)
        values={r['sigma']:r['mean'] for r in result if r['metric']=='psnr'}
        self.assertEqual(values,{.05:0.,.2:1.})
        with self.assertRaises(ValueError):paired_changes(first+first,second)

    def test_infinite_identity_psnr_is_not_an_infinite_quality_gain(self):
        row=dict(image='a',sigma=0.,model_sigma=0.,observation_seed=0,latent_seed=0,
                 distortion='model',mse=0.,psnr=math.inf,dists=0.,lpips=0.)
        with np.errstate(invalid='ignore'):
            result=paired_changes([row],[row],draws=10)
        psnr=next(r for r in result if r['metric']=='psnr')
        self.assertNotIn('mean',psnr)
        self.assertIn('note',psnr)
        self.assertEqual(next(r for r in result if r['metric']=='mse')['mean'],0.)

    def test_roundtrip_identity_does_not_measure_generative_quality(self):
        # A completely untrained zero field still has perfect analysis/synthesis.
        from eq2445.protocol import integrate_reference
        image=np.array([.1,-.3,2.])
        code=integrate_reference(lambda x,t:np.zeros_like(x),image,8,'euler')
        restored=integrate_reference(lambda x,t:np.zeros_like(x),code,8,'midpoint')
        np.testing.assert_array_equal(image,restored)
        # Image information was retained in the code, not created by the field.
        np.testing.assert_array_equal(code,image)

    def test_conditional_gaussian_flow_matches_analytic_posterior_path(self):
        from eq2445.protocol import integrate_reference
        y,sigma,z=1.2,.4,np.array([-1.,0.,1.])
        mean=y/(1+sigma*sigma);variance=sigma*sigma/(1+sigma*sigma)
        def field(u,t):
            q=(1-t)**2+t*t*variance
            return mean+(t*variance-(1-t))/q*(u-t*mean)
        result=integrate_reference(field,z,200,'midpoint')
        np.testing.assert_allclose(result,mean+math.sqrt(variance)*z,atol=1e-4)
        self.assertLess(variance,1.)

    def test_bundle_contains_diagnostics_not_float_caches_or_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'run';root.mkdir()
            (root/'plan.json').write_text('{}')
            (root/'latest.pt').write_bytes(b'weights excluded')
            (root/'outputs_float32.npy').write_bytes(b'large cache excluded')
            (root/'credentials.env').write_text('excluded fixture')
            archive=package_results(root)
            with zipfile.ZipFile(archive) as z:
                self.assertIn('plan.json',z.namelist())
                self.assertFalse(any(n.endswith(('.pt','.npy','.env')) for n in z.namelist()))
                manifest=json.loads(z.read('bundle_manifest.json'))
                self.assertEqual(manifest['files'][0]['sha256'],hashlib.sha256(b'{}').hexdigest())

    def test_controller_continues_independent_jobs_and_verifies_resume(self):
        from research import campaign
        from research.protocol import research_hash
        with tempfile.TemporaryDirectory() as temp:
            parent=Path(temp);root=parent/'batch'
            names=['class%d/image%03d.jpg'%(i%10,i) for i in range(200)]
            manifest=parent/'splits.json';manifest.write_text(json.dumps(dict(images=[dict(path=n,split='val') for n in names])))
            cfg=dict(image_size=64,manifest=str(manifest),seed=2445)
            long=parent/'long.pt';short=parent/'short.pt';long.write_bytes(b'long fixture');short.write_bytes(b'short fixture')
            jobs=make_jobs(long,short,cfg,root)[:2]
            for job in jobs:job['case'].update(keep_float=False,save_examples=False)
            calls=[];fail_once=[True]
            def checkpoint(path):
                return dict(step=10000 if Path(path)==long else 2000,config=cfg,
                            manifest_sha256=campaign.sha256(manifest),source_sha256=campaign.source_hash())
            def run(command,log,deadline):
                module=command[3]
                if module=='scripts.check_dependencies':
                    (root/'dependencies.json').write_text(json.dumps(dict(packages={'fixture':'1'})))
                elif module=='research.evaluate':
                    folder=Path(command[command.index('--out')+1]);calls.append(folder.name)
                    if folder.name==jobs[0]['id'] and fail_once[0]:
                        fail_once[0]=False;raise RuntimeError('Transient fixture failure')
                    folder.mkdir(parents=True)
                    spec=json.loads(Path(command[command.index('--case')+1]).read_text())
                    ckpt=Path(command[command.index('--checkpoint')+1])
                    meta=dict(case=spec,checkpoint_sha256=campaign.sha256(ckpt),research_source_sha256=research_hash(),
                              split='val',manifest_sha256=campaign.sha256(manifest),metrics='psnr_dists_lpips_alex',images=names)
                    (folder/'summary.json').write_text(json.dumps(meta))
                    rows=[dict(image=name,sigma=sigma,model_sigma=sigma,distortion='model',
                               observation_seed=0,latent_seed=0,nfe_decode=nfe(spec['method'],spec['steps']),nfe_encode=0,
                               mse=.01,raw_output_mse=.04,dists=.1,lpips=.02,psnr=20.,input_psnr=15.,input_dists=.2,input_lpips=.1)
                          for name in names for sigma in spec['sigmas']]
                    with (folder/'per_image.csv').open('w',newline='') as stream:
                        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            argv=['research.campaign','--long-checkpoint',str(long),'--short-checkpoint',str(short),'--out',str(root)]
            with mock.patch.object(campaign,'checkpoint_info',side_effect=checkpoint), \
                 mock.patch.object(campaign,'make_jobs',return_value=jobs), \
                 mock.patch.object(campaign,'run_command',side_effect=run), \
                 mock.patch.object(campaign,'build_report'), \
                 mock.patch.object(sys,'argv',argv):
                self.assertEqual(campaign.main(),1)
                self.assertTrue(root.with_name(root.name+'_results.zip').is_file())
                with mock.patch.object(sys,'argv',argv+['--resume']):
                    self.assertEqual(campaign.main(),0)
                self.assertEqual(calls.count(jobs[0]['id']),2)
                self.assertEqual(calls.count(jobs[1]['id']),1)
                target=Path(jobs[1]['output'])/'per_image.csv'
                with target.open('a') as stream:stream.write('tampered\n')
                with mock.patch.object(sys,'argv',argv+['--resume']):
                    self.assertEqual(campaign.main(),1)
                self.assertEqual(json.loads((root/'campaign_status.json').read_text())['state'],'failed')


@unittest.skipUnless(HAS_RUNTIME,'Requires PyTorch/flow_matching; run on KTH with --require-runtime')
class ResearchRuntimeTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1);torch.manual_seed(2445)

    def test_path_uses_observation_as_source_and_correct_velocity(self):
        import torch
        from research.runtime import training_pair
        clean=torch.randn(4,3,16,16)
        path,observed,sigma=training_pair(clean,.05,.4,dict(mode='conditional_observed',zero_probability=0.))
        torch.testing.assert_close(path.x_0,observed)
        torch.testing.assert_close(path.dx_t,clean-observed)
        t=path.t[:,None,None,None]
        torch.testing.assert_close(path.x_t,(1-t)*observed+t*clean)

    def test_zero_mixture_and_unconditional_inputs(self):
        import torch
        from research.runtime import training_pair
        clean=torch.randn(4,3,16,16)
        _,observed,sigma=training_pair(clean,.05,.4,dict(mode='conditional_latent',zero_probability=.99999999))
        torch.testing.assert_close(sigma,torch.zeros_like(sigma))
        torch.testing.assert_close(observed,clean)
        path,condition,sigma=training_pair(clean,.05,.4,dict(mode='unconditional_latent',zero_probability=0.))
        self.assertEqual(int(torch.count_nonzero(condition)),0)
        self.assertEqual(int(torch.count_nonzero(sigma)),0)
        self.assertGreater(float(path.x_0.abs().sum()),0.)

    def test_baseline_sampler_is_identical_when_objective_unchanged(self):
        import torch
        from eq2445.flow import training_pair as old
        from research.runtime import training_pair as new
        clean=torch.randn(2,3,16,16)
        torch.manual_seed(15);a,y,s=old(clean,.05,.4)
        torch.manual_seed(15);b,y2,s2=new(clean,.05,.4,dict(mode='conditional_latent',zero_probability=0.))
        torch.testing.assert_close(a.x_t,b.x_t,rtol=0,atol=0)
        torch.testing.assert_close(a.dx_t,b.dx_t,rtol=0,atol=0)
        torch.testing.assert_close(y,y2,rtol=0,atol=0)
        torch.testing.assert_close(s,s2,rtol=0,atol=0)

    def test_reverse_direction_nfe_and_no_trajectory_clipping(self):
        import torch
        from research.runtime import integrate
        class Constant(torch.nn.Module):
            def forward(self,x,t,y,sigma):return torch.ones_like(x)*2
        original=torch.ones(1,3,16,16)*4
        for method in ('euler','midpoint'):
            code,c1=integrate(Constant(),original,torch.zeros_like(original),.2,8,method,reverse=True)
            restored,c2=integrate(Constant(),code,torch.zeros_like(original),.2,8,method)
            torch.testing.assert_close(code,original-2)
            torch.testing.assert_close(restored,original)
            self.assertEqual(c1,nfe(method,8));self.assertEqual(c2,nfe(method,8))

    def test_quantization_error_bound_zero_and_clipping(self):
        import torch
        from research.runtime import symmetric_quantize,quantize_weights
        x=torch.linspace(-1,1,1001)
        for bits in (8,12,16):
            q,info=symmetric_quantize(x,bits,clip=1.)
            self.assertLessEqual(float((q-x).abs().max()),info['step']/2+1e-6)
        q,info=symmetric_quantize(torch.tensor([-2.,0.,2.]),8,clip=1.)
        torch.testing.assert_close(q,torch.tensor([-1.,0.,1.]))
        self.assertAlmostEqual(info['clipped_fraction'],2/3,places=6)
        q,_=symmetric_quantize(torch.zeros(4),8)
        self.assertTrue(torch.equal(q,torch.zeros(4)))
        model=torch.nn.Linear(4,4)
        metadata=quantize_weights(model,8)
        self.assertEqual(metadata['actual_storage_dtype'],'float32')

    def test_research_training_resume_and_zero_noise_evaluation(self):
        import torch
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            def run(*args):
                p=subprocess.run([sys.executable,'-m',*map(str,args)],env=env,capture_output=True,text=True,timeout=90)
                self.assertEqual(p.returncode,0,p.stdout+p.stderr)
            run('scripts.make_smoke_data','--out',root/'images','--count',12)
            run('scripts.prepare_data','--root',root/'images','--output',root/'splits.json')
            cfg=json.loads(Path('configs/smoke_cpu.json').read_text())
            cfg.update(data_root=str(root/'images'),manifest=str(root/'splits.json'),max_steps=3,max_seconds=120,
                       research=dict(mode='conditional_observed',zero_probability=0.))
            config=root/'config.json';config.write_text(json.dumps(cfg))
            run('research.train','--config',config,'--out',root/'full')
            cfg['max_steps']=2;config.write_text(json.dumps(cfg))
            run('research.train','--config',config,'--out',root/'resumed')
            cfg['max_steps']=3;config.write_text(json.dumps(cfg))
            run('research.train','--config',config,'--out',root/'resumed','--resume',root/'resumed/latest.pt')
            a=torch.load(root/'full/latest.pt',weights_only=True)
            b=torch.load(root/'resumed/latest.pt',weights_only=True)
            for name,value in a['model'].items():torch.testing.assert_close(value,b['model'][name],rtol=0,atol=0)
            case=make_jobs('/a','/b',{},root,limit=1)[0]['case']
            case.update(sigmas=[0.],steps=2,precision='fp32',keep_float=False)
            spec=root/'case.json';spec.write_text(json.dumps(case))
            run('research.evaluate','--checkpoint',root/'full/latest.pt','--case',spec,'--out',root/'evaluation','--device','cpu','--psnr-only')
            meta=json.loads((root/'evaluation/summary.json').read_text())
            self.assertEqual(meta['results'][0]['scores']['input_psnr']['positive_infinity_count'],1)
            self.assertTrue(meta['out_of_distribution'])


if __name__=='__main__':
    unittest.main()
