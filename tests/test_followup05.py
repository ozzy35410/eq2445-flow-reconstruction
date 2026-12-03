from collections import Counter
from copy import deepcopy
import csv
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from unittest import mock
import zipfile
import numpy as np
from PIL import Image
from eq2445.data import read_manifest
from followup04.protocol import build_plan as previous_plan
from followup05.protocol import build_plan,aggregate,validation_signature,file_hash,verify_installation,implementation_hash,CORE_HASH,RESEARCH_HASH,FOLLOWUP04_HASH
from followup05 import data,campaign

HAS_RUNTIME=all(importlib.util.find_spec(n) is not None for n in ('torch','flow_matching'))


def image(root,name,seed,size=32):
    path=Path(root)/name;path.parent.mkdir(parents=True,exist_ok=True)
    array=np.random.RandomState(seed).randint(0,256,(size,size,3),dtype=np.uint8)
    Image.fromarray(array).save(path);return path


def fixture(root):
    photos=Path(root)/'photos';rows=[]
    for i in range(12):
        relative='class%d/img%02d.png'%(i%2,i);image(photos,relative,i)
        hashes,_=data.fingerprint(photos,relative)
        if i<8:rows.append(dict(path=relative,group=relative,split='train' if i<4 else 'val' if i<6 else 'test',**hashes))
    manifest=dict(version=1,seed=2445,grouped=False,images=rows,source_root=str(photos),existing_splits=False)
    path=Path(root)/'original.json';path.write_text(json.dumps(manifest));return photos,path,manifest


class Followup05PlanTests(unittest.TestCase):
    def plan(self):
        base=json.loads(Path('configs/baseline64.json').read_text())
        old=previous_plan(Path('/project'),Path('/project/runs/followup04'),base,True)
        return build_plan(Path('/project'),Path('/experiment'),base,old)

    def test_replication_has_three_seeds_and_reuses_existing_pilot(self):
        p=self.plan();models=p['models'].values()
        target=[m for m in models if m['label']=='observed_jitter01' and m['optimizer_updates']==10000]
        self.assertEqual({m['seed'] for m in target},{2445,2446,2447})
        self.assertEqual(sum(m['origin']=='new' for m in target),2)
        self.assertFalse(any(j['kind']=='train' and p['models'][j['model']]['seed']==2445 and p['models'][j['model']]['label']=='observed_jitter01' for j in p['jobs']))

    def test_capacity_noise_range_and_effective_batch_are_controlled(self):
        p=self.plan()
        for j in p['jobs']:
            if j['kind']!='train':continue
            c=j['config'];self.assertEqual(c['batch_size']*c['accumulation'],32)
            self.assertEqual(c['base_channels'],32);self.assertEqual((c['sigma_min'],c['sigma_max']),(.05,.4))
        direct=[m for m in p['models'].values() if m['label']=='direct' and m['dataset']=='original']
        self.assertEqual({m['seed'] for m in direct},{2445,2446,2447})
        self.assertEqual({m['optimizer_updates'] for m in direct},{200,2000,10000})

    def test_data_and_resolution_are_distinct_controls(self):
        p=self.plan()
        expanded=[m for m in p['models'].values() if m['dataset']=='expanded']
        self.assertEqual({m['image_size'] for m in expanded},{64})
        self.assertEqual({m['label'] for m in expanded},{'baseline','direct'})
        resolution=[m for m in p['models'].values() if m['dataset']=='source320']
        self.assertEqual({m['image_size'] for m in resolution},{64,128,256})
        self.assertEqual({m['optimizer_updates'] for m in resolution},{200,2000})
        self.assertEqual({m['config']['data_root'] for m in resolution},{'/project/data/imagenette2-320/train'})
        self.assertEqual({m['config']['followup05']['training_samples'] for m in resolution},{2000})

    def test_dependencies_precede_work_and_old_outputs_are_read_only(self):
        p=self.plan();seen=set()
        for j in p['jobs']:
            self.assertTrue(set(j['depends_on']).issubset(seen));seen.add(j['id'])
            self.assertTrue(j['output'].startswith('/experiment/'))
        stages=[j['stage'] for j in p['jobs']]
        self.assertEqual(stages,sorted(stages,key=['core','data','resolution'].index))
        self.assertFalse(p['reserved_test_used'])

    def test_code_replication_contains_rounding_clipping_and_perturbation_controls(self):
        jobs=[j for j in self.plan()['jobs'] if j['kind']=='evaluate' and j['spec']['family']=='code_sensitivity']
        self.assertEqual(len(jobs),2)
        for j in jobs:
            self.assertEqual(j['spec']['limit'],40);self.assertEqual(j['spec']['variants'][0]['id'],'float')
            self.assertEqual({v['id'] for v in j['spec']['variants']},{'float','clip_r6','q8_r6','q12_r6','q16_r6','q8_maxabs','noise_0.001_s0','noise_0.001_s1'})

    def test_all_three_frozen_model_fingerprints_remain_unchanged(self):
        from scripts.run_campaign import source_hash
        from research.protocol import research_hash
        from followup04.protocol import implementation_hash as old_hash
        self.assertEqual(source_hash(),CORE_HASH);self.assertEqual(research_hash(),RESEARCH_HASH);self.assertEqual(old_hash(),FOLLOWUP04_HASH)


class Followup05DataTests(unittest.TestCase):
    def test_expansion_preserves_every_old_record_and_excludes_duplicate_content(self):
        with tempfile.TemporaryDirectory() as t:
            root,path,old=fixture(t)
            # A duplicate of a held-out photo must never become a new training example.
            duplicate=root/'class0/duplicate.png';duplicate.write_bytes((root/old['images'][4]['path']).read_bytes())
            new,receipt=data.expanded_manifest(root,old,8)
            again,_=data.expanded_manifest(root,old,8)
            self.assertEqual(new,again)
            mapping={r['path']:r for r in new['images']}
            self.assertTrue(all(mapping[r['path']]==r for r in old['images']))
            self.assertNotIn('class0/duplicate.png',mapping)
            self.assertEqual(Counter(r['split'] for r in new['images']),dict(train=8,val=2,test=2))
            self.assertEqual(validation_signature(old,64),validation_signature(new,64))
            self.assertEqual(set(receipt['train_class_counts'].values()),{4})

    def test_grouped_data_and_unattainable_training_target_are_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root,path,old=fixture(t);grouped=dict(old,grouped=True)
            with self.assertRaises(ValueError):data.expanded_manifest(root,grouped,8)
            with self.assertRaises(ValueError):data.expanded_manifest(root,old,100)

    def test_changed_original_file_and_external_symlink_are_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root,path,old=fixture(t)
            (root/old['images'][0]['path']).write_bytes(b'changed')
            with self.assertRaises(ValueError):data.validate_original(root,path)
            outside=image(Path(t),'outside.png',80);(root/'class0/external.png').symlink_to(outside)
            with self.assertRaises(ValueError):data.fingerprint(root,'class0/external.png')

    def test_source_remapping_preserves_splits_and_records_new_pixel_fingerprints(self):
        with tempfile.TemporaryDirectory() as t:
            root,path,old=fixture(t);higher=Path(t)/'higher'
            for row in old['images']:
                out=higher/row['path'];out.parent.mkdir(parents=True,exist_ok=True)
                with Image.open(root/row['path']) as im:im.resize((64,64),Image.BICUBIC).save(out)
            new,receipt=data.remapped_manifest(higher,old,root,minimum_side=64)
            self.assertEqual([r['path'] for r in new['images']],[r['path'] for r in old['images']])
            self.assertEqual([r['split'] for r in new['images']],[r['split'] for r in old['images']])
            self.assertTrue(all(a['sha256']!=b['sha256'] for a,b in zip(new['images'],old['images'])))
            self.assertNotEqual(validation_signature(old,64),validation_signature(new,64))
            self.assertEqual(receipt['minimum_selected_side'],64)
            with self.assertRaises(ValueError):data.remapped_manifest(higher,old,root,minimum_side=256)

    def test_selected_archive_extraction_rejects_traversal_and_link_members(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for kind in ('regular','traversal','symlink'):
                archive=root/(kind+'.tgz');dest=root/kind
                with tarfile.open(archive,'w:gz') as tar:
                    info=tarfile.TarInfo('imagenette2-320/train/class/a.png' if kind!='traversal' else 'imagenette2-320/../escape')
                    if kind=='symlink':info.type=tarfile.SYMTYPE;info.linkname='/outside';tar.addfile(info)
                    else:info.size=3;tar.addfile(info,BytesIO(b'abc'))
                if kind=='regular':
                    data.extract_selected(archive,dest,{'class/a.png'});self.assertEqual((dest/'class/a.png').read_bytes(),b'abc')
                else:
                    with self.assertRaises(ValueError):data.extract_selected(archive,dest,{'class/a.png'})
            self.assertFalse((root/'escape').exists())

    def test_existing_images_are_not_overwritten_by_an_archive(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);downloads=root/'downloads';downloads.mkdir();source=root/'source';source.mkdir()
            (source/'class').mkdir();(source/'class/a.png').write_bytes(b'original')
            with tarfile.open(downloads/'imagenette2-320.tgz','w:gz') as tar:
                for name in ('class/a.png','class/b.png'):
                    info=tarfile.TarInfo('imagenette2-320/train/'+name);info.size=3;tar.addfile(info,BytesIO(b'new'))
            with self.assertRaises(ValueError):data.ensure_source320(source,{'class/a.png','class/b.png'},downloads)
            self.assertEqual((source/'class/a.png').read_bytes(),b'original')

    def test_dataset_receipt_cannot_reassign_a_held_out_identity(self):
        with tempfile.TemporaryDirectory() as t:
            root,path,old=fixture(t);new,details=data.expanded_manifest(root,old,8)
            out=Path(t)/'expanded';out.mkdir();details['kind']='expanded'
            data.publish(new,out/'manifest.json',out/'receipt.json',details,path)
            plan=dict(original_manifest_sha256=file_hash(path),datasets=dict(original=dict(manifest=str(path)),expanded=dict(manifest=str(out/'manifest.json'),train=8)))
            job=dict(dataset='expanded',output=str(out))
            self.assertIn('receipt_sha256',campaign.validate_dataset(job,plan))
            new['images'][0]['split']='test';(out/'manifest.json').write_text(json.dumps(new))
            with self.assertRaises(ValueError):campaign.validate_dataset(job,plan)


class Followup05ControllerTests(unittest.TestCase):
    def test_failure_blocks_its_dependents_and_resume_reuses_independent_work(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);jobs=[dict(id='a',depends_on=[]),dict(id='a2',depends_on=['a']),dict(id='b',depends_on=[])]
            plan=dict(jobs=jobs);state=dict(jobs={});calls=[];fail=[True]
            def execute(j,*args):
                calls.append(j['id'])
                if j['id']=='a' and fail[0]:raise ValueError('fixture failure')
                (root/j['id']).write_text('complete');return dict(sha=file_hash(root/j['id']))
            def validate(j,*args):return dict(sha=file_hash(root/j['id']))
            with mock.patch.object(campaign,'execute',side_effect=execute),mock.patch.object(campaign,'validate_job',side_effect=validate):
                campaign.run_jobs(plan,state,root,{},None,time.monotonic()+30)
                self.assertEqual(state['state'],'partial_failure');self.assertEqual(state['jobs']['a2']['state'],'blocked')
                fail[0]=False;calls.clear();campaign.run_jobs(plan,state,root,{},None,time.monotonic()+30)
                self.assertEqual(calls,['a','a2']);self.assertEqual(state['state'],'completed')
                (root/'b').write_text('altered')
                with self.assertRaises(ValueError):campaign.run_jobs(plan,state,root,{},None,time.monotonic()+30)
                self.assertEqual(state['jobs']['b']['state'],'invalid')

    def test_budget_does_not_launch_new_work(self):
        from scripts.run_campaign import BudgetReached
        with tempfile.TemporaryDirectory() as t,mock.patch.object(campaign,'execute') as execute:
            with self.assertRaises(BudgetReached):campaign.run_jobs(dict(jobs=[dict(id='a',depends_on=[])]),dict(jobs={}),Path(t),{},None,time.monotonic()-1)
            execute.assert_not_called()

    def test_early_snapshots_survive_continued_training(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/'configs').mkdir();folder=root/'training/model';jobs=[]
            for n in (200,2000,10000):jobs.append(dict(id='t%d'%n,kind='train',output=str(folder),target=n,checkpoint=str(folder/('step_%06d.pt'%n)),config=dict(max_steps=n),module='fixture'))
            def run(cmd,*args):
                cfg=json.loads(Path(cmd[cmd.index('--config')+1]).read_text());folder.mkdir(parents=True,exist_ok=True)
                (folder/'latest.pt').write_text(json.dumps(dict(step=cfg['max_steps'])))
            with mock.patch.object(campaign,'run_command',side_effect=run),mock.patch.object(campaign,'checkpoint_info',side_effect=lambda p:json.loads(Path(p).read_text())),mock.patch.object(campaign,'validate_job',return_value={}):
                for j in jobs:campaign.execute(j,{},root,{},None,float('inf'))
            self.assertEqual([json.loads(Path(j['checkpoint']).read_text())['step'] for j in jobs],[200,2000,10000])

    def test_installation_guard_requires_all_research_test_modules(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);names=['tests/test_research.py','tests/test_followup04.py','tests/test_followup05.py','scripts/run_tests.py']
            for name in names:
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('fixture')
            (root/'FOLLOWUP05_UPDATE_MANIFEST.json').write_text(json.dumps(dict(files=[dict(path=n,sha256=file_hash(root/n)) for n in names])))
            self.assertEqual(verify_installation(root)['files_verified'],4)
            (root/names[2]).unlink()
            with self.assertRaises(ValueError):verify_installation(root)

    def test_bundle_excludes_checkpoints_downloads_and_private_files(self):
        from followup05.report import package
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'run';(root/'training/m').mkdir(parents=True);(root/'datasets/expanded').mkdir(parents=True)
            (root/'status.json').write_text('{}');(root/'training/m/latest.pt').write_bytes(b'weights')
            (root/'datasets/expanded/receipt.json').write_text('{}');(root/'dataset.tgz').write_bytes(b'dataset');(root/'.env').write_text('fixture')
            with zipfile.ZipFile(package(root)) as z:
                self.assertIn('datasets/expanded/receipt.json',z.namelist())
                self.assertFalse(any(n.endswith(('.pt','.tgz','.env')) for n in z.namelist()))

    def test_identity_psnr_is_explicit_and_nan_is_rejected(self):
        rows=[dict(variant='direct',sigma=0,psnr=float('inf'),input_psnr=float('inf'),mse=0)]
        self.assertEqual(aggregate(rows)[0]['scores']['psnr'],dict(mean=None,positive_infinity_count=1))
        rows[0]['mse']=float('nan')
        with self.assertRaises(ValueError):aggregate(rows)

    def test_direct_evaluation_rejects_an_inflated_network_call_count(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);photos,path,manifest=fixture(t);folder=root/'eval';folder.mkdir();checkpoint=root/'weights.pt';checkpoint.write_bytes(b'fixture')
            ids=[r['path'] for r in manifest['images'] if r['split']=='val']
            spec=dict(family='generation',variants=[dict(id='direct',method='direct',ode_steps=0)],sigmas=[.2],limit=2)
            model=dict(id='direct',checkpoint=str(checkpoint),source='followup05',optimizer_updates=200,seed=2445,dataset='original',image_size=64)
            meta=dict(spec=spec,checkpoint_sha256=file_hash(checkpoint),optimizer_updates=200,training_seed=2445,model_source_sha256=implementation_hash(),
                evaluation_source_sha256=implementation_hash(),manifest_sha256=file_hash(path),image_size=64,split='val',metrics='psnr_dists_lpips_alex',images=ids,
                validation_signature=validation_signature(manifest,64))
            (folder/'summary.json').write_text(json.dumps(meta))
            rows=[dict(image=i,variant='direct',sigma=.2,optimizer_updates=200,training_seed=2445,observation_seed=0,latent_seed=0,method='direct',ode_steps=0,
                nfe_decode=1,nfe_encode=0,nfe_total=1,mse=.01,raw_output_mse=.04,psnr=20,input_psnr=15,dists=.1,lpips=.2,input_dists=.3,input_lpips=.4) for i in ids]
            def write():
                with (folder/'per_image.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            plan=dict(models={'m':model},datasets=dict(original=dict(manifest=str(path))),validation_images=ids)
            job=dict(id='e',model='m',output=str(folder),module='followup05.evaluate',spec=spec)
            write();self.assertIn('csv_sha256',campaign.validate_evaluation(job,plan))
            rows[0]['nfe_decode']=2;rows[0]['nfe_total']=2;write()
            with self.assertRaises(ValueError):campaign.validate_evaluation(job,plan)

    def test_report_keeps_dataset_and_resolution_groups_separate(self):
        from followup05.report import build_report
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);jobs=[];models={};status=dict(state='completed',jobs={})
            for n,(dataset,size) in enumerate([('original',64),('expanded',64),('source320',128),('source320',256)]):
                name='j%d'%n;folder=root/name;folder.mkdir()
                models[name]=dict(id=name,label='baseline',seed=2445,optimizer_updates=2000,dataset=dataset,image_size=size,origin='new')
                jobs.append(dict(id=name,kind='evaluate',model=name,output=str(folder),spec=dict(family='generation')));status['jobs'][name]=dict(state='completed')
                rows=[dict(image='class/'+str(i),variant='e8',sigma=.2,observation_seed=0,latent_seed=0,
                    psnr=25+n,input_psnr=20,dists=.1,lpips=.2,input_dists=.3,input_lpips=.4) for i in range(2)]
                with (folder/'per_image.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
                (folder/'summary.json').write_text(json.dumps(dict(checkpoint_sha256='fixture',manifest_sha256='fixture',evaluation_source_sha256='fixture',results=aggregate(rows))))
            (root/'plan.json').write_text(json.dumps(dict(jobs=jobs,models=models)));(root/'status.json').write_text(json.dumps(status))
            r=build_report(root)
            self.assertEqual(len(r['training_seed_summary']),4)
            self.assertEqual(sum(c['kind']=='training_data' for c in r['comparisons']),1)
            self.assertTrue(all(s['training_seeds']==[2445] for s in r['training_seed_summary']))


@unittest.skipUnless(HAS_RUNTIME,'Requires PyTorch/flow_matching; enforced on KTH before training')
class Followup05RuntimeTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)

    def test_direct_target_sign_and_observation_rng_match_the_flow_baseline(self):
        import torch
        from eq2445.flow import training_pair
        from followup05.runtime import direct_pair
        clean=torch.randn(3,3,16,16)
        torch.manual_seed(7);_,observed,sigma=training_pair(clean,.05,.4);rng=torch.get_rng_state()
        torch.manual_seed(7);path,y,s=direct_pair(clean,.05,.4)
        torch.testing.assert_close(y,observed,rtol=0,atol=0);torch.testing.assert_close(s,sigma,rtol=0,atol=0)
        torch.testing.assert_close(path.dx_t,clean-y);torch.testing.assert_close(path.x_t,y)
        self.assertTrue(torch.equal(torch.get_rng_state(),rng));self.assertTrue(torch.equal(path.t,torch.zeros_like(path.t)))

    def test_direct_inference_is_one_residual_call_without_a_clean_target(self):
        import torch
        from followup05.runtime import predict
        class Constant(torch.nn.Module):
            def forward(self,x,t,y,s):
                torch.testing.assert_close(x,y);return torch.ones_like(x)*.1
        y=torch.randn(1,3,16,16);state=dict(config=dict(followup05=dict(task='direct')))
        result,calls=predict(Constant(),state,y,torch.randn_like(y),.2,dict(method='direct',ode_steps=0))
        torch.testing.assert_close(result,y+.1);self.assertEqual(calls,1)
        with self.assertRaises(ValueError):predict(Constant(),state,y,y,.2,dict(method='euler',ode_steps=8))

    def test_fresh_latent_flow_has_the_declared_source_and_nfe(self):
        import torch
        from followup05.runtime import predict
        class Constant(torch.nn.Module):
            def forward(self,x,t,y,s):return torch.ones_like(x)*2
        y=torch.randn(1,3,16,16);z=torch.randn_like(y);state=dict(config=dict(followup05=dict(task='latent_flow')))
        result,calls=predict(Constant(),state,y,z,.2,dict(method='euler',ode_steps=8))
        torch.testing.assert_close(result,z+2);self.assertEqual(calls,8)

    def test_same_network_handles_256_pixels_with_gradients(self):
        import torch
        from eq2445.model import ConditionalUNet
        model=ConditionalUNet(8);x=torch.randn(1,3,256,256)
        result=model(x,.5,x,.2);self.assertEqual(result.shape,x.shape)
        result.square().mean().backward();self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_direct_and_latent_training_resume_and_evaluation_cli(self):
        import os,torch
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            def run(*args):
                r=subprocess.run([sys.executable,'-m',*map(str,args)],env=env,capture_output=True,text=True,timeout=120)
                self.assertEqual(r.returncode,0,r.stdout+r.stderr)
            run('scripts.make_smoke_data','--out',root/'images','--count',12)
            run('scripts.prepare_data','--root',root/'images','--output',root/'splits.json')
            count=sum(r['split']=='train' for r in read_manifest(root/'splits.json')['images'])
            for task in ('direct','latent_flow'):
                cfg=json.loads(Path('configs/smoke_cpu.json').read_text());cfg.update(data_root=str(root/'images'),manifest=str(root/'splits.json'),max_steps=3,max_seconds=120,
                    followup05=dict(task=task,dataset='original',training_samples=count))
                path=root/'config.json';path.write_text(json.dumps(cfg));run('followup05.train','--config',path,'--out',root/(task+'_full'))
                cfg['max_steps']=1;path.write_text(json.dumps(cfg));run('followup05.train','--config',path,'--out',root/(task+'_split'))
                cfg['max_steps']=3;path.write_text(json.dumps(cfg));run('followup05.train','--config',path,'--out',root/(task+'_split'),'--resume',root/(task+'_split/latest.pt'))
                a=torch.load(root/(task+'_full/latest.pt'),weights_only=True);b=torch.load(root/(task+'_split/latest.pt'),weights_only=True)
                for k,v in a['model'].items():torch.testing.assert_close(v,b['model'][k],rtol=0,atol=0)
                v=dict(id='direct' if task=='direct' else 'e2',method='direct' if task=='direct' else 'euler',ode_steps=0 if task=='direct' else 2)
                spec=dict(family='generation',variants=[v],sigmas=[0.,.2],limit=1,balanced=False)
                path=root/'spec.json';path.write_text(json.dumps(spec));run('followup05.evaluate','--checkpoint',root/(task+'_full/latest.pt'),'--spec',path,'--out',root/(task+'_eval'),'--device','cpu','--psnr-only')
                meta=json.loads((root/(task+'_eval/summary.json')).read_text());self.assertEqual(meta['task'],task);self.assertEqual(meta['optimizer_updates'],3)


if __name__=='__main__':unittest.main()
