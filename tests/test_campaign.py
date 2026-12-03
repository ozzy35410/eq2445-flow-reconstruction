import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile

from scripts import run_campaign as campaign
from scripts.campaign_report import seed_summary, selected_examples


class CampaignTests(unittest.TestCase):
    def test_plan_has_no_duplicate_cases_or_test_split_jobs(self):
        jobs=campaign.make_jobs(Path('/base'),Path('/out'),dict(max_steps=2000,seed=2445))
        self.assertEqual(len(jobs),17)
        signatures=[];settings=0
        for job in jobs:
            if job['kind']=='evaluate':
                self.assertEqual(job['limit'],200)
                for sigma in job['sigmas']:
                    signatures.append((job['model'],sigma,job['method'],job['steps'],job['latent_seed'],job['observation_seed']))
                settings+=job['limit']*len(job['sigmas'])
        self.assertEqual(len(signatures),len(set(signatures)))
        self.assertEqual(settings,4600)
        train=[job for job in jobs if job['kind']=='train']
        self.assertEqual([job['target'] for job in train],[10000,2000,2000])
        self.assertEqual([job['config']['seed'] for job in train],[2445,2446,2447])
        self.assertTrue(all(not job['output'].startswith('/base') for job in train))

    def test_seed_statistics_count_seeds_separately_from_images(self):
        rows=[]
        for seed,value in [(2445,24.),(2446,25.),(2447,26.)]:
            rows.append(dict(training_steps=2000,method='euler',steps=32,latent_seed=0,sigma=.2,
                             training_seed=seed,n_images=200,psnr=value,dists=.25,lpips=.2))
        summary=seed_summary(rows)[0]
        self.assertEqual(summary['n_training_seeds'],3)
        self.assertEqual(summary['images_per_seed'],200)
        self.assertEqual(summary['psnr_seed_sd'],1.)
        with self.assertRaises(ValueError):seed_summary(rows+[rows[0]])

    def test_confirmation_plan_reuses_reference_and_extends_existing_seeds(self):
        previous=dict(jobs=campaign.make_jobs(Path('/base'),Path('/previous'),dict(max_steps=2000,seed=2445)))
        jobs=campaign.make_confirmation_jobs(previous,Path('/confirmation'))
        self.assertEqual(len(jobs),21)
        evaluations=[j for j in jobs if j['kind']=='evaluate']
        signatures=[(j['model'],sigma,j['method'],j['steps'],j['latent_seed'],j['observation_seed'])
                    for j in evaluations for sigma in j['sigmas']]
        self.assertEqual(len(signatures),len(set(signatures)))
        self.assertEqual(len(signatures),31)
        self.assertEqual(sum(200*len(j['sigmas']) for j in evaluations if 'reuse_from' not in j),5400)
        reference=next(j for j in jobs if j['id']=='base_noise')
        self.assertEqual(reference['reuse_from'],'/previous/evaluations/long_10000_noise')
        train=[j for j in jobs if j['kind']=='train']
        self.assertEqual([j['config']['seed'] for j in train],[2446,2447])
        self.assertTrue(all(j['target']==10000 and j['resume'].startswith('/previous/training/') for j in train))
        self.assertTrue(all(j['training_steps']==10000 for j in evaluations))

    def test_seed_summary_separates_training_lengths_and_observation_repeats(self):
        common=dict(method='euler',steps=32,latent_seed=0,sigma=.2,n_images=200,dists=.2,lpips=.1)
        rows=[dict(common,training_steps=steps,training_seed=seed,observation_seed=0,psnr=float(seed))
              for steps in (2000,10000) for seed in (2445,2446,2447)]
        rows.append(dict(rows[0],observation_seed=1,psnr=1.))
        result=seed_summary(rows)
        self.assertEqual([r['training_steps'] for r in result],[2000,10000])
        self.assertEqual([r['n_training_seeds'] for r in result],[3,3])
        self.assertTrue(all(r['psnr_seed_sd']==1. for r in result))

    def test_partial_evaluation_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);partial=root/'partial';partial.mkdir()
            (partial/'marker.txt').write_text('partial fixture')
            campaign.preserve_partial(partial,root,'evaluation')
            self.assertFalse(partial.exists())
            self.assertEqual(len(list((root/'attempts').glob('*/marker.txt'))),1)

    def test_expired_budget_does_not_launch_a_process(self):
        with tempfile.TemporaryDirectory() as temp:
            with (Path(temp)/'log').open('w') as log, mock.patch.object(campaign.subprocess,'Popen') as process:
                with self.assertRaises(campaign.BudgetReached):campaign.run_command(['never_run'],log,0)
                process.assert_not_called()

    def test_failed_job_continues_and_resume_skips_completed_gpu_work(self):
        """Exercise the full scheduler with deterministic fake child jobs, no GPU."""
        with tempfile.TemporaryDirectory() as temp:
            parent=Path(temp);base=parent/'base';root=parent/'campaign'
            (base/'train').mkdir(parents=True);(base/'val').mkdir()
            manifest=parent/'splits.json'
            names=['class%d/image%03d.jpg'%(i%10,i) for i in range(200)]
            manifest.write_text(json.dumps(dict(images=[dict(path=name,split='val') for name in names])))
            config=dict(max_steps=2000,seed=2445,manifest=str(manifest),data_root=str(parent/'images'),
                        image_size=64,base_channels=32,batch_size=8,accumulation=4,max_seconds=1800)
            model_source=campaign.source_hash();manifest_sha=campaign.sha256(manifest)
            def checkpoint(path,cfg):
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(json.dumps(dict(step=cfg['max_steps'],config=cfg,source_sha256=model_source,manifest_sha256=manifest_sha)))
            checkpoint(base/'train/latest.pt',config)
            (base/'train/config.json').write_text(json.dumps(config))
            meta=dict(checkpoint_step=2000,checkpoint_sha256=campaign.sha256(base/'train/latest.pt'),
                      source_sha256=model_source,manifest_sha256=manifest_sha,
                      split='val',method='euler',steps=32,observation_seed=0,latent_seed=0)
            (base/'val/summary.json').write_text(json.dumps(meta))
            def rows_for(job):
                rows=[]
                for i,name in enumerate(names):
                    for sigma in job['sigmas']:
                        row=dict(image=name,sigma=sigma,method=job['method'],steps=job['steps'],
                                 latent_seed=job['latent_seed'],observation_seed=job.get('observation_seed',0),
                                 nfe=job['steps']*(1 if job['method']=='euler' else 2),sampling_seconds=.01,cfm_target_mse=.1,
                                 psnr=25+i*.0001-sigma,input_psnr=20+i*.0001-sigma,
                                 dists=.25+sigma*.1,input_dists=.3+sigma*.1,lpips=.2,input_lpips=.3)
                        rows.append(row)
                return rows
            def write_csv(path,rows):
                with path.open('w',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            write_csv(base/'val/per_image.csv',rows_for(dict(sigmas=[.2],method='euler',steps=32,latent_seed=0)))
            called=[];failure=[True]
            original_execute=campaign.execute_job
            def fake_job(job,plan,output,log,deadline):
                called.append(job['id'])
                if job['id']=='solver_euler_8' and failure[0]:raise RuntimeError('deliberate fixture failure')
                if job['kind']=='setup':
                    if 'output' in job:(output/job['output']).write_text(json.dumps(dict(packages={'torch':'fixture'})))
                    return {}
                if 'reuse_from' in job:return original_execute(job,plan,output,log,deadline)
                if job['kind']=='train':
                    folder=Path(job['output']);checkpoint(folder/'latest.pt',job['config'])
                    (folder/'config.json').write_text(json.dumps(job['config']))
                    return campaign.validate_training(job,plan)
                folder=Path(job['output']);folder.mkdir(parents=True)
                checkpoint_meta=dict(checkpoint_step=job['training_steps'],checkpoint_sha256=campaign.sha256(job['checkpoint']),
                                     source_sha256=model_source,manifest_sha256=manifest_sha,split='val',method=job['method'],
                                     steps=job['steps'],latent_seed=job['latent_seed'],observation_seed=job['observation_seed'],lpips=True)
                (folder/'summary.json').write_text(json.dumps(checkpoint_meta))
                write_csv(folder/'per_image.csv',rows_for(job))
                return campaign.validate_evaluation(job,plan)
            argv=['campaign','--base-run',str(base),'--out',str(root)]
            old_handler=campaign.signal.getsignal(campaign.signal.SIGTERM)
            try:
                with mock.patch.object(campaign,'execute_job',side_effect=fake_job),mock.patch.object(campaign,'checkpoint_info',side_effect=lambda p:json.loads(Path(p).read_text())):
                    with mock.patch.object(sys,'argv',argv):self.assertEqual(campaign.main(),1)
                    state=json.loads((root/'campaign_status.json').read_text())
                    self.assertEqual(state['jobs']['solver_euler_8']['state'],'failed')
                    self.assertEqual(state['jobs']['train_seed2447_2000']['state'],'completed')
                    self.assertTrue(root.with_name('campaign_results.zip').is_file())
                    called.clear();failure[0]=False
                    with mock.patch.object(sys,'argv',argv+['--resume']):self.assertEqual(campaign.main(),0)
                    self.assertEqual(called,['dependencies','preflight','tests','solver_euler_8'])
                    confirmed=parent/'confirmation'
                    confirm_argv=['campaign','--base-run',str(base),'--previous-campaign',str(root),'--out',str(confirmed)]
                    called.clear()
                    with mock.patch.object(sys,'argv',confirm_argv):self.assertEqual(campaign.main(),0)
                    confirmed_report=json.loads((confirmed/'report.json').read_text())
                    self.assertEqual(confirmed_report['completed_cases'],31)
                    self.assertEqual(confirmed_report['training_seed_summary'][0]['n_training_seeds'],3)
                    self.assertEqual(confirmed_report['latent_metric_variability']['repetitions_per_image'],[3])
                    self.assertEqual(confirmed_report['baseline_reproduction']['psnr']['max_absolute_change'],0.)
                    self.assertEqual(confirmed_report['baseline_reproduction']['dists']['max_absolute_change'],0.)
                    self.assertEqual((confirmed/'evaluations/base_noise/per_image.csv').read_bytes(),
                                     (root/'evaluations/long_10000_noise/per_image.csv').read_bytes())
                    called.clear()
                    with mock.patch.object(sys,'argv',confirm_argv+['--resume']):self.assertEqual(campaign.main(),0)
                    self.assertEqual(called,['dependencies','preflight','tests'])
                    previous_csv=root/'evaluations/long_10000_noise/per_image.csv'
                    original_payload=previous_csv.read_bytes()
                    previous_csv.write_bytes(original_payload+b'\n')
                    try:
                        with mock.patch.object(sys,'argv',confirm_argv),self.assertRaisesRegex(ValueError,'Previous campaign output changed'):
                            campaign.main()
                    finally:previous_csv.write_bytes(original_payload)
            finally:campaign.signal.signal(campaign.signal.SIGTERM,old_handler)
            report=json.loads((root/'report.json').read_text())
            self.assertEqual(report['completed_cases'],23)
            self.assertEqual(report['training_seed_summary'][0]['n_training_seeds'],3)
            with zipfile.ZipFile(root.with_name('campaign_results.zip')) as archive:
                self.assertIn('cases.csv',archive.namelist())
                self.assertFalse(any(name.endswith('.pt') for name in archive.namelist()))
            plan=json.loads((root/'plan.json').read_text());job=next(j for j in plan['jobs'] if j['id']=='base_noise')
            csv_path=Path(job['output'])/'per_image.csv';bad=rows_for(job);bad[0]['latent_seed']=999;write_csv(csv_path,bad)
            with self.assertRaises(ValueError):campaign.validate_evaluation(job,plan)

    def test_partial_training_resumes_its_own_latest_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);folder=root/'training/long';folder.mkdir(parents=True)
            latest=folder/'latest.pt';config=dict(max_steps=10000,seed=2445,max_seconds=1800)
            plan=dict(source_sha256='source',manifest_sha256='manifest')
            def save(step):latest.write_text(json.dumps(dict(step=step,config=config,source_sha256='source',manifest_sha256='manifest')))
            save(5000)
            job=dict(id='long',kind='train',model='long',target=10000,output=str(folder),
                     resume=str(root/'original_2000.pt'),config=config)
            def advance(command,log,deadline):
                position=command.index('--resume')
                self.assertEqual(command[position+1],str(latest))
                save(10000)
            with mock.patch.object(campaign,'checkpoint_info',side_effect=lambda p:json.loads(Path(p).read_text())),mock.patch.object(campaign,'run_command',side_effect=advance) as runner:
                with (root/'log').open('w') as log:result=campaign.execute_job(job,plan,root,log,float('inf'))
                self.assertEqual(runner.call_count,1)
                self.assertEqual(result['step'],10000)


if __name__=='__main__':unittest.main()
