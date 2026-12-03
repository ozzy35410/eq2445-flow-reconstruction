import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest import mock
import numpy as np
from followup04.protocol import build_plan,code_variants,integration_grid,verify_installation,file_hash,CORE_HASH,RESEARCH_HASH

HAS_RUNTIME=all(importlib.util.find_spec(n) is not None for n in ('torch','flow_matching'))


class FollowupPlanTests(unittest.TestCase):
    def plan(self,reuse=False):
        base=json.loads(Path('configs/baseline64.json').read_text())
        return build_plan(Path('/project'),Path('/output'),base,reuse)

    def test_200_is_an_optimizer_checkpoint_at_fixed_solver(self):
        plan=self.plan()
        self.assertEqual(plan['training_update_targets'],[200,2000,10000])
        for label in ('baseline','observed','zero_mixture','observed_jitter01'):
            jobs=[j for j in plan['jobs'] if j['kind']=='evaluate' and j['id'].startswith('progress_'+label+'_s2445_')]
            self.assertEqual(len(jobs),3)
            self.assertEqual({plan['models'][j['model']]['optimizer_updates'] for j in jobs},{200,2000,10000})
            self.assertTrue(all(any(v['id']=='e32' and v['ode_steps']==32 for v in j['spec']['variants']) for j in jobs))
            self.assertTrue(all(j['spec']['sigmas']==[0.,.05,.2,.4] and j['spec']['limit']==200 for j in jobs))

    def test_native_200_is_reused_without_training_from_later_weights(self):
        plan=self.plan(True)
        self.assertEqual(plan['models']['baseline_s2445_u000200']['checkpoint'],'/project/runs/imagenette_2000_02/train/step_000200.pt')
        self.assertFalse(any(j['kind']=='train' and plan['models'][j['model']]['label']=='baseline' for j in plan['jobs']))

    def test_replayed_prefix_has_a_separate_archived_2k_reference(self):
        plan=self.plan()
        for label in ('baseline','observed','zero_mixture','unconditional'):
            replay=plan['models'][label+'_s2445_u002000_replay']
            original=plan['models'][label+'_s2445_u002000']
            self.assertNotEqual(replay['checkpoint'],original['checkpoint'])
            job=next(j for j in plan['jobs'] if j['id']=='prefix_'+label)
            self.assertEqual(job['model'],replay['id']);self.assertEqual(job['reference'],original['checkpoint'])

    def test_training_only_writes_the_new_output_and_snapshot_targets(self):
        plan=self.plan()
        for job in plan['jobs']:
            self.assertIn(job['model'],plan['models'])
            if job['kind']=='train':
                self.assertTrue(job['output'].startswith('/output/training/'))
                self.assertIn('step_%06d.pt'%job['target'],job['checkpoint'])
                self.assertEqual(plan['models'][job['model']]['optimizer_updates'],job['target'])

    def test_replications_and_stochastic_observed_source_are_explicit(self):
        plan=self.plan()
        for label in ('observed','zero_mixture'):
            for seed in (2446,2447):
                self.assertEqual({m['optimizer_updates'] for m in plan['models'].values() if m['label']==label and m['seed']==seed},{200,2000,10000})
        jitter=plan['models']['observed_jitter01_s2445_u010000']
        self.assertEqual(jitter['config']['followup04']['source_jitter'],.1)
        self.assertEqual(jitter['expected_model_source'],'followup04')

    def test_quantization_has_clipping_only_precision_and_perturbation_controls(self):
        variants=code_variants();lookup={v['id']:v for v in variants}
        self.assertEqual(len(lookup),len(variants));self.assertEqual(variants[0]['id'],'float')
        self.assertEqual({v['bits'] for v in variants if v['kind']=='quantize'},{8,12,16})
        self.assertEqual(lookup['clip_r6']['radius'],lookup['q8_r6']['radius'])
        self.assertEqual(lookup['q8_maxabs']['radius'],'maxabs')
        self.assertEqual({v['seed'] for v in variants if v['kind']=='perturb' and v['epsilon']==.001},{0,1})

    def test_jittered_grid_is_deterministic_monotone_and_fixed_at_endpoints(self):
        a=integration_grid(401,'jittered');b=integration_grid(401,'jittered')
        np.testing.assert_array_equal(a,b)
        self.assertEqual(a[0],0.);self.assertEqual(a[-1],1.)
        self.assertTrue(np.all(np.diff(a)>0));self.assertFalse(np.array_equal(a,integration_grid(401)))
        with self.assertRaises(ValueError):integration_grid(0)

    def test_frozen_fingerprints_are_unchanged(self):
        from scripts.run_campaign import source_hash
        from research.protocol import research_hash
        self.assertEqual(source_hash(),CORE_HASH);self.assertEqual(research_hash(),RESEARCH_HASH)

    def test_wrong_objective_is_rejected_even_with_matching_source_and_step(self):
        from followup04 import campaign
        model=self.plan(True)['models']['observed_s2445_u002000']
        info=dict(step=2000,source_sha256=RESEARCH_HASH,manifest_sha256='fixture',
                  config=dict(seed=2445,image_size=64,research=dict(mode='conditional_observed',zero_probability=0.)))
        with mock.patch.object(campaign,'checkpoint_info',return_value=info),mock.patch.object(campaign,'file_hash',return_value='hash'):
            self.assertEqual(campaign.validate_model(model,'fixture'),{'checkpoint_sha256':'hash'})
            info['config']['research']['mode']='conditional_latent'
            with self.assertRaises(ValueError):campaign.validate_model(model,'fixture')

    def test_paired_noise_comparison_uses_its_own_input_and_fixed_images(self):
        from followup04.report import paired
        rows=[dict(image='class/'+str(i),sigma=.05,variant='e8_obs1',observation_seed=1,latent_seed=0,
                   psnr=32.+i,dists=.1,lpips=.02) for i in range(4)]
        own_input=[dict(r,psnr=r['psnr']-1.,dists=.2,lpips=.03) for r in rows]
        result=paired(rows,own_input)
        psnr=next(r for r in result if r['metric']=='psnr')
        self.assertEqual(psnr['n_images'],4);self.assertEqual(psnr['model_minus_reference'],1.)
        self.assertEqual(psnr['ci95'],[1.,1.])
        for r in own_input:r['observation_seed']=2
        self.assertEqual(paired(rows,own_input),[])

    def test_missing_test_files_cannot_pass_installation_verification(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);names=['tests/test_research.py','tests/test_followup04.py','scripts/run_tests.py']
            for name in names:
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('fixture')
            manifest=dict(files=[dict(path=name,sha256=file_hash(root/name)) for name in names])
            (root/'FOLLOWUP04_UPDATE_MANIFEST.json').write_text(json.dumps(manifest))
            self.assertEqual(verify_installation(root)['files_verified'],3)
            (root/names[0]).unlink()
            with self.assertRaises(ValueError):verify_installation(root)

    def test_missing_discovered_module_stops_before_running_partial_suite(self):
        from scripts import run_tests
        class Demo(unittest.TestCase):
            def test_ok(self):pass
        Demo.__module__='test_research'
        with mock.patch.object(sys,'argv',['run_tests','--require-module','test_followup04']), \
             mock.patch.object(run_tests.unittest.defaultTestLoader,'discover',return_value=unittest.TestSuite([Demo('test_ok')])), \
             mock.patch.object(run_tests.unittest,'TextTestRunner') as runner:
            self.assertEqual(run_tests.main(),1);runner.assert_not_called()

    def test_controller_keeps_early_snapshots_when_latest_advances(self):
        from followup04 import campaign
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'configs').mkdir()
            models={};jobs=[]
            for target in (200,2000,10000):
                name='m%d'%target;checkpoint=root/'training/m'/('step_%06d.pt'%target)
                models[name]=dict(id=name,label='baseline',seed=2445,optimizer_updates=target,checkpoint=str(checkpoint),expected_model_source=CORE_HASH)
                jobs.append(dict(id='train_'+name,kind='train',model=name,module='fixture',target=target,output=str(checkpoint.parent),
                                 checkpoint=str(checkpoint),config=dict(seed=2445,max_steps=target,keep_every=2000)))
            plan=dict(models=models,manifest_sha256='fixture')
            def run(command,log,deadline):
                cfg=json.loads(Path(command[command.index('--config')+1]).read_text());folder=Path(command[command.index('--out')+1]);folder.mkdir(parents=True,exist_ok=True)
                (folder/'latest.pt').write_text(json.dumps(dict(step=cfg['max_steps'],config=cfg)))
            def peek(path):return json.loads(Path(path).read_text())
            with mock.patch.object(campaign,'run_command',side_effect=run),mock.patch.object(campaign,'checkpoint_info',side_effect=peek), \
                 mock.patch.object(campaign,'validate_job',return_value={}):
                for job in jobs:campaign.execute(job,plan,root,None,float('inf'))
            self.assertEqual([peek(j['checkpoint'])['step'] for j in jobs],[200,2000,10000])


@unittest.skipUnless(HAS_RUNTIME,'Requires PyTorch and flow_matching; enforced on KTH')
class FollowupRuntimeTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1);torch.manual_seed(2445)

    def test_rk4_known_solution_nfe_and_reverse_direction(self):
        import torch
        from followup04.runtime import solve
        class Linear(torch.nn.Module):
            def forward(self,x,t,c,sigma):return -x
        initial=torch.ones(1,3,16,16)
        result,calls=solve(Linear(),initial,torch.zeros_like(initial),.2,'rk4',8)
        self.assertEqual(calls,32);torch.testing.assert_close(result,initial*math.exp(-1),rtol=1e-5,atol=1e-6)
        restored,calls=solve(Linear(),result,torch.zeros_like(initial),.2,'rk4',8,reverse=True)
        torch.testing.assert_close(restored,initial,rtol=1e-5,atol=1e-6)

    def test_jittered_integration_preserves_constant_field_and_does_not_clip(self):
        import torch
        from followup04.runtime import solve
        class Constant(torch.nn.Module):
            def forward(self,x,t,c,sigma):return torch.ones_like(x)*2
        initial=torch.ones(1,3,16,16)*4
        result,calls=solve(Constant(),initial,initial,.2,'euler',17,'jittered')
        torch.testing.assert_close(result,initial+2);self.assertEqual(calls,17)

    def test_observed_jitter_path_has_correct_source_and_target(self):
        import torch
        from followup04.runtime import jitter_pair
        clean=torch.randn(4,3,16,16);path,condition,sigma=jitter_pair(clean,.05,.4)
        self.assertGreater(float((path.x_0-condition).abs().sum()),0)
        torch.testing.assert_close(path.dx_t,clean-path.x_0)

    def test_code_controls_separate_clipping_from_rounding_and_fixed_noise(self):
        import torch
        from followup04.runtime import change_code
        x=torch.tensor([-8.,-.1,0.,.1,8.])
        clipped,info=change_code(x,dict(kind='clip',radius=6.),'sample')
        self.assertAlmostEqual(info['code_clipped_fraction'],.4,places=6)
        quantized,info=change_code(x,dict(kind='quantize',radius=6.,bits=8),'sample')
        self.assertFalse(torch.equal(clipped,quantized))
        _,info=change_code(x,dict(kind='quantize',radius='maxabs',bits=8),'sample')
        self.assertEqual(info['code_clipped_fraction'],0.)
        self.assertEqual(info['scale_side_information_bits'],32)
        spec=dict(kind='perturb',epsilon=.001,seed=0)
        a,_=change_code(x,spec,'sample');b,_=change_code(x,spec,'sample')
        torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_prefix_comparison_flags_weight_drift_and_rejects_recipe_changes(self):
        import torch
        from copy import deepcopy
        from followup04.compare_prefix import compare_states
        state=dict(step=2000,source_sha256='s',manifest_sha256='m',config={'seed':2445},
                   model={'w':torch.tensor([1.,2.])},rng_cpu=torch.tensor([1]),stream={'order':torch.tensor([0,1]),'cursor':1})
        self.assertTrue(compare_states(state,deepcopy(state))['bit_exact_model'])
        other=deepcopy(state);other['model']['w']+=.1
        self.assertFalse(compare_states(other,state)['weights_close'])
        other=deepcopy(state);other['config']['seed']=9
        with self.assertRaises(ValueError):compare_states(other,state)

    def test_jitter_checkpoint_resume_and_grouped_evaluation_cli(self):
        import torch
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            def run(*args):
                p=subprocess.run([sys.executable,'-m',*map(str,args)],capture_output=True,text=True,env=env,timeout=120)
                self.assertEqual(p.returncode,0,p.stdout+p.stderr)
            run('scripts.make_smoke_data','--out',root/'images','--count',12)
            run('scripts.prepare_data','--root',root/'images','--output',root/'splits.json')
            cfg=json.loads(Path('configs/smoke_cpu.json').read_text())
            cfg.update(data_root=str(root/'images'),manifest=str(root/'splits.json'),max_steps=3,max_seconds=120,
                       research=dict(mode='conditional_observed',zero_probability=0.),followup04=dict(source_jitter=.1))
            path=root/'config.json';path.write_text(json.dumps(cfg))
            run('followup04.train','--config',path,'--out',root/'full')
            cfg['max_steps']=1;path.write_text(json.dumps(cfg));run('followup04.train','--config',path,'--out',root/'split')
            cfg['max_steps']=3;path.write_text(json.dumps(cfg));run('followup04.train','--config',path,'--out',root/'split','--resume',root/'split/latest.pt')
            a=torch.load(root/'full/latest.pt',weights_only=True);b=torch.load(root/'split/latest.pt',weights_only=True)
            for name,value in a['model'].items():torch.testing.assert_close(value,b['model'][name],rtol=0,atol=0)
            spec=dict(family='generation',variants=[dict(id='e2',method='euler',ode_steps=2,grid='uniform',observation_seed=0,latent_seed=0)],
                      sigmas=[0.,.2],limit=1,balanced=False,diagnostic_solver=dict(method='midpoint',ode_steps=2))
            path=root/'spec.json';path.write_text(json.dumps(spec))
            run('followup04.evaluate','--checkpoint',root/'full/latest.pt','--spec',path,'--out',root/'gen','--device','cpu','--psnr-only')
            meta=json.loads((root/'gen/summary.json').read_text());self.assertEqual(meta['optimizer_updates'],3);self.assertEqual(meta['initial_jitter'],.1)
            spec.update(family='code_sensitivity',sigmas=[.2],variants=code_variants()[:2])
            path.write_text(json.dumps(spec))
            run('followup04.evaluate','--checkpoint',root/'full/latest.pt','--spec',path,'--out',root/'code','--device','cpu','--psnr-only')
            meta=json.loads((root/'code/summary.json').read_text());self.assertTrue(meta['encoder_consumes_original']);self.assertEqual(len(meta['results']),2)


if __name__=='__main__':unittest.main()
