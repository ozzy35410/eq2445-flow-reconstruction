import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

HAS_RUNTIME=all(importlib.util.find_spec(n) is not None for n in ('torch','flow_matching'))


@unittest.skipUnless(HAS_RUNTIME,'Requires PyTorch/flow_matching; enforced on KTH before the campaign')
class Followup06RuntimeTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)

    def test_new_latent_sampler_exactly_matches_archived_observation_and_target(self):
        import torch
        from eq2445.flow import training_pair as old_pair
        from followup06.runtime import training_pair
        x=torch.randn(2,3,16,16)
        torch.manual_seed(42); old,y,s=old_pair(x,.05,.4); old_rng=torch.get_rng_state()
        torch.manual_seed(42); new,y2,s2=training_pair(x,.05,.4,dict(source='latent'))
        for a,b in [(old.x_t,new.x_t),(old.dx_t,new.dx_t),(y,y2),(s,s2)]: torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertTrue(torch.equal(old_rng,torch.get_rng_state()))

    def test_relative_source_scale_and_frozen_denoiser_source_have_declared_mean(self):
        import torch
        from followup06.runtime import initial
        y=torch.ones(2,3,16,16); z=torch.full_like(y,2.); sigma=torch.tensor([.1,.4])
        value,extra=initial(dict(source='observed',tau=.5,relative_tau=True),y,z,sigma)
        torch.testing.assert_close(value-y,sigma[:,None,None,None].expand_as(y)); self.assertEqual(extra,0)
        class Direct(torch.nn.Module):
            def forward(self,x,t,y,s): return torch.full_like(x,.25)
        value,extra=initial(dict(source='denoiser',tau=.1),y,z,sigma,Direct())
        torch.testing.assert_close(value,y+.45); self.assertEqual(extra,1)

    def test_endpoint_atom_changes_time_but_preserves_clean_endpoint_and_target(self):
        import torch
        from followup06.runtime import training_pair
        x=torch.randn(4,3,16,16); path,y,s=training_pair(x,.05,.4,dict(source='latent',endpoint_mass=1.))
        self.assertTrue(torch.equal(path.t,torch.zeros_like(path.t)))
        torch.testing.assert_close(path.x_t+path.dx_t,x)

    def test_inpainting_has_an_explicit_known_mask_and_zero_noise_label(self):
        import torch
        from followup06.runtime import training_pair,hole_mask
        x=torch.randn(2,3,16,16); path,y,s=training_pair(x,.05,.4,dict(source='latent',observation='inpaint',task='direct'))
        torch.testing.assert_close(y,x*hole_mask(x)); torch.testing.assert_close(path.dx_t,x-y)
        self.assertTrue(torch.equal(s,torch.zeros_like(s)))

    def test_colour_noise_is_rms_normalised_without_clipping_observations(self):
        import torch
        from followup06.runtime import observation
        x=torch.zeros(2,3,16,16); noise=torch.randn_like(x); y=observation(x,.2,noise,'coloured')
        torch.testing.assert_close(y.square().flatten(1).mean(1).sqrt(),torch.full((2,),.2),rtol=1e-5,atol=1e-6)

    def test_time_condition_is_transformed_consistently_and_converges_to_original(self):
        import torch
        from followup06.runtime import condition_representation,blur
        y=torch.randn(2,3,16,16); spec=dict(condition='time_blur')
        torch.testing.assert_close(condition_representation(y,0.,spec),.6*y+.4*blur(y))
        torch.testing.assert_close(condition_representation(y,1.,spec),y)
        torch.testing.assert_close(condition_representation(y,.5,dict(condition='static_blur')),.6*y+.4*blur(y))

    def test_reflow_regresses_teacher_transport_without_a_clean_endpoint(self):
        import torch
        from followup06.runtime import training_pair
        packed=torch.randn(2,10,16,16); path,y,s=training_pair(packed,.05,.4,dict(task='reflow'))
        torch.testing.assert_close(path.dx_t,packed[:,6:9]-packed[:,:3]); torch.testing.assert_close(y,packed[:,3:6])
        torch.testing.assert_close(s,packed[:,9,0,0])

    def test_integration_reverse_time_geometry_and_network_calls_match_analytic_field(self):
        import torch
        from followup06.runtime import integrate
        class Constant(torch.nn.Module):
            def forward(self,x,t,y,s): return torch.ones_like(x)*2
        y=torch.zeros(2,3,16,16); geom={}
        result,calls=integrate(Constant(),y,y,.2,{},8,'midpoint',.25,.75,geometry=geom)
        torch.testing.assert_close(result,torch.ones_like(y)); self.assertEqual(calls,16); self.assertAlmostEqual(geom['path_length_ratio'],1.)
        back,calls=integrate(Constant(),result,y,.2,{},8,'euler',.75,.25)
        torch.testing.assert_close(back,y); self.assertEqual(calls,8)

    def test_time_window_intervention_does_not_change_every_condition_call(self):
        import torch
        from followup06.runtime import integrate
        calls=[]
        class Spy(torch.nn.Module):
            def forward(self,x,t,y,s): calls.append((t,float(y.abs().sum()))); return torch.zeros_like(x)
        y=torch.ones(1,3,16,16)
        integrate(Spy(),y,y,.2,{},4,'euler',intervention=dict(condition_window=(0.,.5),condition_kind='zero'))
        self.assertEqual([v for t,v in calls[:2]],[0.,0.]); self.assertTrue(all(v>0 for t,v in calls[2:]))

    def test_predict_counts_the_extra_frozen_source_network(self):
        import torch
        from followup06.runtime import predict
        class Zero(torch.nn.Module):
            def forward(self,x,t,y,s): return torch.zeros_like(x)
        y=torch.zeros(1,3,16,16); z=torch.ones_like(y)
        state=dict(config=dict(followup06=dict(source='denoiser',tau=.1)))
        pred,nfe=predict(Zero(),state,y,z,.2,8,direct=Zero())
        self.assertEqual(nfe,9); torch.testing.assert_close(pred,z*.1)

    def test_training_resume_and_all_diagnostic_families_run_on_tiny_real_checkpoint(self):
        import torch
        from test_followup05 import fixture
        from followup06.evaluate import Evaluation
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as t:
            work=Path(t); photos,manifest,_=fixture(t)
            cfg=json.loads((root/'configs/smoke_cpu.json').read_text())
            cfg.update(data_root=str(photos),manifest=str(manifest),image_size=16,base_channels=8,
                batch_size=2,accumulation=1,max_steps=1,max_seconds=60,checkpoint_every=1,keep_every=100,
                followup06=dict(source='latent',endpoint_mass=.1,arm='fixture'))
            config=work/'config.json'; config.write_text(json.dumps(cfg))
            command=[sys.executable,'-m','followup06.train','--config',str(config)]
            def run(extra):
                result=subprocess.run(command+extra,cwd=root,capture_output=True,text=True,timeout=120)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            run(['--out',str(work/'resumed')]); cfg['max_steps']=2; config.write_text(json.dumps(cfg))
            run(['--out',str(work/'resumed'),'--resume',str(work/'resumed/latest.pt')])
            run(['--out',str(work/'continuous')])
            a=torch.load(work/'resumed/latest.pt',weights_only=True); b=torch.load(work/'continuous/latest.pt',weights_only=True)
            for key in a['model']: torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)
            for family in ('generation','sampling','code','condition','precision','controls'):
                out=work/('eval_'+family)
                result=Evaluation(work/'resumed/latest.pt',dict(family=family,limit=2),out,'cpu',True).run()
                self.assertEqual(len(result['images']),2); self.assertFalse(result['final_test_used'])
                self.assertTrue((out/'per_image.csv').is_file())
                self.assertTrue(result['results'])


if __name__=='__main__': unittest.main()
