"""Independently audit Followup06 results without executing received code/weights."""
import argparse
from collections import Counter,defaultdict
import csv
from datetime import datetime
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path,PurePosixPath
import stat
import statistics
import zipfile
import numpy as np
from PIL import Image
from eq2445.data import read_manifest
from followup06.protocol import build_plan,implementation_hash,FROZEN
from scripts.analyze_followup05 import balanced_ids


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''): h.update(block)
    return h.hexdigest()


def close(a,b,atol=1e-11,rtol=1e-9):
    return math.isclose(float(a),float(b),abs_tol=atol,rel_tol=rtol)


def value(row,key):
    return float(row[key])


def sel(rows,variant,sigma=None,images=None):
    return [r for r in rows if r['variant']==variant and (sigma is None or float(r['sigma'])==sigma)
            and (images is None or r['image'] in images)]


def case_stats(rows,meta,job,model):
    assert {(r['variant'],float(r['sigma'])) for r in rows}=={(c['variant'],c['sigma']) for c in meta['results']}
    result=[]
    for case in meta['results']:
        selected=sel(rows,case['variant'],case['sigma']); assert len(selected)==case['n_images']
        record=dict(job=job['id'],family=job['spec'].get('family',job['kind']),label=model.get('label','metric_control'),
            training_seed=model.get('seed'),updates=model.get('optimizer_updates'),variant=case['variant'],sigma=case['sigma'],n_images=len(selected))
        for key,stats in case['scores'].items():
            a=np.array([float(r[key]) for r in selected if r.get(key) not in ('',None)])
            assert len(a)==stats['n'] and not np.isnan(a).any() and not np.isneginf(a).any()
            assert int(np.isposinf(a).sum())==stats['positive_infinity_count']
            if np.isposinf(a).any():
                assert stats['mean'] is None and stats['std'] is None
                record[key]=None;record[key+'_infinity_count']=int(np.isposinf(a).sum())
            else:
                mean=float(a.mean()); sd=float(a.std(ddof=1)) if len(a)>1 else None
                assert close(mean,stats['mean']),(job['id'],case['variant'],key,mean,stats)
                assert (sd is None and stats['std'] is None) or close(sd,stats['std'])
                record[key]=mean
        result.append(record)
    return result


def compare(left,right,name,metrics=('psnr','dists','lpips','raw_mse'),require_input=True):
    a={(r['image'],float(r['sigma'])):r for r in left};b={(r['image'],float(r['sigma'])):r for r in right}
    assert len(a)==len(left) and len(b)==len(right) and set(a)==set(b),(name,'unmatched pair')
    result=[]
    for sigma in sorted({k[1] for k in a}):
        keys=sorted(k for k in a if k[1]==sigma); indices=np.random.RandomState(2445).randint(0,len(keys),(5000,len(keys)))
        if require_input:
            for k in keys:
                for metric in ('input_psnr','input_dists','input_lpips'):
                    av,bv=float(a[k][metric]),float(b[k][metric])
                    assert av==bv or close(av,bv,atol=2e-6,rtol=1e-5),(name,'observation differs',k,metric,av,bv)
        for metric in metrics:
            if any(r.get(metric) in ('',None) for r in list(a.values())+list(b.values())):continue
            av=np.array([float(a[k][metric]) for k in keys]);bv=np.array([float(b[k][metric]) for k in keys])
            if not (np.isfinite(av).all() and np.isfinite(bv).all()):continue
            delta=av-bv; boot=delta[indices].mean(1)
            result.append(dict(comparison=name,sigma=sigma,metric=metric,n_images=len(keys),delta=float(delta.mean()),
                median=float(np.median(delta)),ci95=np.quantile(boot,[.025,.975]).tolist(),
                lower_value_count=int((delta<0).sum()),higher_value_count=int((delta>0).sum())))
    return result


def audit_archive(archive,out):
    metadata=out/'received_metadata';metadata.mkdir(parents=True,exist_ok=True)
    hashes={}; tables={};summaries={};cases=[];audit={}; packet_count=0; cache_count=0
    previous=json.loads(Path('artifacts/followup05_review/received_metadata/plan.json').read_text())
    old_inventory=json.loads(Path('artifacts/followup05_review/file_hash_inventory.json').read_text())
    with zipfile.ZipFile(archive) as z:
        infos=z.infolist();names=[i.filename for i in infos]; assert len(names)==len(set(names))
        for info in infos:
            name=PurePosixPath(info.filename)
            assert not name.is_absolute() and '..' not in name.parts and not stat.S_ISLNK(info.external_attr>>16)
            if info.is_dir():continue
            target=metadata/info.filename
            save=target.suffix in ('.json','.csv','.jsonl','.txt','.log','.md','.npz','.bin')
            if save:target.parent.mkdir(parents=True,exist_ok=True)
            stream=target.open('wb') if save else None; h=hashlib.sha256()
            try:
                with z.open(info) as source:
                    for block in iter(lambda:source.read(1024**2),b''):
                        h.update(block)
                        if stream:stream.write(block)
            finally:
                if stream:stream.close()
            hashes[info.filename]=h.hexdigest()
        def read(name):return json.loads((metadata/name).read_text())
        bundle=read('bundle_manifest.json'); inventory={r['path']:r for r in bundle['files']}
        assert len(inventory)==len(bundle['files'])
        assert set(hashes)-{'bundle_manifest.json','README_RESULTS.txt'}==set(inventory)
        for name,row in inventory.items():
            assert row['sha256']==hashes[name] and row['bytes']==z.getinfo(name).file_size
        plan,state,report=read('plan.json'),read('status.json'),read('report.json')
        assert state['state']==report['state']=='completed' and len(plan['jobs'])==261
        assert set(state['jobs'])=={j['id'] for j in plan['jobs']} and all(r['state']=='completed' for r in state['jobs'].values())
        assert plan['evaluation_source_sha256']==implementation_hash() and not plan['final_test_used'] and not report['final_test_used']
        assert plan['previous_plan_sha256']==old_inventory['plan.json'] and plan['previous_status_sha256']==old_inventory['status.json']
        assert plan['manifest_sha256']==previous['original_manifest_sha256']
        remote=PurePosixPath(plan['jobs'][0]['output']).parent.parent;project=remote.parent.parent
        expected=build_plan(Path(str(project)),Path(str(remote)),plan['base_configuration'],previous)
        for model in expected['models'].values():
            if model['origin']=='new':
                model['config']['followup06']['direct_checkpoint_sha256']=plan['references']['direct_s2445']['checkpoint_sha256']
                model['config']['followup06']['teacher_checkpoint_sha256']=plan['references']['baseline_s2445']['checkpoint_sha256']
        assert all(plan[k]==v for k,v in expected.items()),'Experiment plan changed'
        folders=('eq2445','research','followup04','followup05','followup06')
        expected_hashes=list(FROZEN.values())+[implementation_hash()]
        for count,expected_hash in enumerate(expected_hashes,1):
            h=hashlib.sha256()
            for folder in folders[:count]:
                paths=sorted(n for n in names if n.startswith('source/'+folder+'/') and n.endswith('.py'))
                for path in paths:
                    label=PurePosixPath(path).name if count==1 else folder+'/'+PurePosixPath(path).name
                    h.update(label.encode());h.update(z.read(path))
            assert h.hexdigest()==expected_hash
        update=read('source/FOLLOWUP06_UPDATE_MANIFEST.json')
        assert hashes['source/FOLLOWUP06_UPDATE_MANIFEST.json']==plan['installation']['manifest_sha256']
        installed={r['path']:r['sha256'] for r in update['files']};verified_sources=[]
        for name in names:
            if name.startswith('source/') and name.endswith('.py'):
                rel=name[len('source/'):]
                if rel=='scripts/followup06_recover.py':
                    assert hashes[name]==digest(Path('recovery/followup06_recover.py'))
                else:
                    assert installed[rel]==hashes[name]==digest(Path(rel))
                verified_sources.append(rel)
        tests=read('preflight/tests.json');local_tests=json.loads(Path('artifacts/followup06/export_tests.json').read_text())
        assert tests['tests_run']==len(tests['tests_discovered'])==131 and not tests['skipped'] and tests['failures']==tests['errors']==0
        assert set(tests['tests_discovered'])==set(local_tests['tests_discovered'])
        gpu=read('preflight/gpu.json'); assert gpu['ready'] and gpu['cuda_available'] and not gpu['errors']
        assert read('preflight/dependencies.json')['packages']==state['dependency_packages']
        original=read_manifest(metadata/'training/tau003_s2445/manifest.json')
        assert hashes['training/tau003_s2445/manifest.json']==plan['manifest_sha256']
        for name in names:
            if name.startswith('training/') and name.endswith('/manifest.json'):assert hashes[name]==plan['manifest_sha256']
        counts=Counter(r['split'] for r in original['images']);assert counts==dict(train=2000,val=200,test=200)
        val_records=[r for r in original['images'] if r['split']=='val'];val_ids={r['path'] for r in val_records}
        assert set(plan['validation_images'])==val_ids
        weights={}
        for name,model in plan['models'].items():
            weights[name]=(plan['references'][name]['checkpoint_sha256'] if model['origin']=='archived' else state['jobs']['train_'+name]['outputs']['checkpoint_sha256'])
        # Recovery receipts prove that completed work was retained, with only the metadata omission repaired.
        receipts=[n for n in names if n.startswith('preflight/recovery_') and n.endswith('.json') and not n.endswith(('_before.json','_pid.json'))]
        assert len(receipts)==1
        receipt=read(receipts[0]);before=read('preflight/'+receipt['state_backup']);old_teacher=read('preflight/'+receipt['teacher_summary_backup'])
        after_teacher=read('jobs/teacher_pairs/summary.json')
        assert receipt['plan_sha256']==hashes['plan.json'] and receipt['summary_after_sha256']==hashes['jobs/teacher_pairs/summary.json']
        assert receipt['summary_before_sha256']==hashes['preflight/'+receipt['teacher_summary_backup']]
        assert receipt['helper_sha256']==hashes['source/scripts/followup06_recover.py']
        assert set(after_teacher)-set(old_teacher)=={'evaluation_source_sha256','final_test_used'}
        assert all(after_teacher[k]==v for k,v in old_teacher.items())
        old_done={k:v for k,v in before['jobs'].items() if v['state']=='completed'}
        assert len(old_done)==receipt['completed_jobs_preserved']==186
        assert all(state['jobs'][k]==v for k,v in old_done.items())
        teacher_index=read('teacher_cache/index.json'); assert teacher_index==after_teacher['cache_index']
        assert hashes['teacher_cache/index.json']==receipt['cache_index_sha256']==after_teacher['cache_index_sha256']
        train_ids={r['path'] for r in original['images'] if r['split']=='train'}
        teacher_keys=[(r['image'],r['noise_seed']) for r in teacher_index['files']]
        assert len(teacher_keys)==len(set(teacher_keys))==4000 and set(teacher_keys)=={(i,s) for i in train_ids for s in (0,1)}
        assert teacher_index['split']=='train' and teacher_index['final_test_used'] is False
        assert teacher_index['teacher_checkpoint_sha256']==weights['baseline_s2445'] and teacher_index['manifest_sha256']==plan['manifest_sha256']
        print('Inventory, five source hashes, complete plan, recovery, tests and splits verified.',flush=True)
        psnr_errors=[];row_count=0;raw_decompositions=0;decomposition_max=0.;masked_checks=0;mean_rounding_differences=[]
        for job in plan['jobs']:
            folder='jobs/'+job['id'];meta=read(folder+'/summary.json');record=state['jobs'][job['id']]
            summaries[job['id']]=meta
            assert meta['evaluation_source_sha256']==implementation_hash() and meta['final_test_used'] is False
            if job['kind']=='train':
                model=plan['models'][job['spec']['model']]
                assert meta['checkpoint_sha256']==record['outputs']['checkpoint_sha256']
                assert meta['optimizer_updates']==model['optimizer_updates'] and meta['training_seed']==model['seed']
                continue
            for filename,h in record['outputs'].items():assert hashes[folder+'/'+filename]==h
            if job['kind'] not in ('evaluate','metrics'):continue
            with (metadata/folder/'per_image.csv').open() as stream:rows=list(csv.DictReader(stream))
            tables[job['id']]=rows;row_count+=len(rows)
            expected_images=balanced_ids(val_records,job['spec']['limit'])
            assert meta['images']==expected_images
            if job['kind']=='evaluate':
                model=plan['models'][job['spec']['model']]
                assert meta['spec']==job['spec'] and meta['checkpoint_sha256']==weights[model['id']]
                assert meta['training_seed']==model['seed'] and meta['optimizer_updates']==model['optimizer_updates'] and meta['split']=='val'
                assert meta['model_source_sha256']==(implementation_hash() if model['source']=='followup06' else model['source'])
                assert meta['manifest_sha256']==plan['manifest_sha256'] and meta['image_size']==64 and meta['metrics']=='psnr_dists_lpips_alex'
                objective=meta['objective']
                keys=[(r['image'],float(r['sigma']),r['variant']) for r in rows];assert len(keys)==len(set(keys))
                assert {r['image'] for r in rows}==set(expected_images)
                grids=[{(r['sigma'],r['variant']) for r in rows if r['image']==i} for i in expected_images]
                assert all(g==grids[0] for g in grids)
                for row in rows:
                    mse=float(row['mse']);p=float(row['psnr']);target_p=-10*math.log10(mse) if mse else math.inf
                    assert p==target_p or close(p,target_p,atol=1e-10,rtol=0)
                    if math.isfinite(p):psnr_errors.append(abs(p-target_p))
                    for metric in ('raw_mse','dists','lpips','input_dists','input_lpips'):assert math.isfinite(float(row[metric]))
                    if row.get('method'):
                        calls=int(row['steps'])*{'euler':1,'midpoint':2,'rk4':4}[row['method']]+int(objective.get('source')=='denoiser')
                        assert int(row['nfe_per_output'])==calls and int(row['nfe_total'])==calls*int(row['k'])
                    if row.get('sample_variation'):
                        mean=float(row['mean_image_mse']);var=float(row['sample_variation']);total=float(row['mean_individual_mse'])
                        residual=total-mean-var;decomposition_max=max(decomposition_max,abs(residual));raw_decompositions+=1
                        assert abs(residual)<1e-12 and close(residual,row['identity_residual'],atol=1e-14)
                        k=int(row['sample_count_for_decomposition']); assert k in (4,16)
                        row['population_variance_estimate']=var*k/(k-1)
                        row['population_mean_risk_estimate']=mean-var/(k-1)
                        if int(row['k'])==k and not row['variant'].endswith('_projected'):
                            # Scored means were reduced in Torch FP32; decomposition
                            # uses the exact mean of stored FP32 draws in NumPy FP64.
                            mean_rounding_differences.append(abs(float(row['raw_mse'])-mean))
                            assert close(row['raw_mse'],mean,atol=5e-10)
                    if row.get('masked_mse'):
                        assert close(row['raw_mse'],float(row['masked_mse'])/16+float(row['observed_region_mse'])*15/16,atol=1e-12)
                        masked_checks+=1
                    if row.get('rms_amplification'):
                        assert close(row['rms_amplification'],math.sqrt(float(row['output_change_mse'])/max(float(row['code_error_mse']),1e-30)))
            else:model={}
            cases.extend(case_stats(rows,meta,job,model))
        received_cases={(c['job'],c['variant'],c['sigma']):c for c in report['cases']}
        assert len(cases)==len(received_cases)==5602
        for case in cases:
            rc=received_cases[(case['job'],case['variant'],case['sigma'])]
            assert case['n_images']==rc['n_images']
            for key,stats in rc['scores'].items():assert case[key]==stats['mean'] or (case[key] is not None and close(case[key],stats['mean']))
        raw_cache_checks=[]
        for name in names:
            if not name.endswith('/audit_cache.npz'):continue
            jobname=PurePosixPath(name).parts[1]
            with np.load(metadata/name,allow_pickle=False) as data:
                x=data['clean'][0].astype(np.float64);draws=data['draws'].astype(np.float64)
                image=data['image'].item();sigma=float(data['sigma']);k=len(draws)
                mean=draws.mean(0);var=float(np.mean((draws-mean)**2));total=float(np.mean((draws-x)**2));mean_mse=float(np.mean((mean-x)**2))
                row=next(r for r in tables[jobname] if r['image']==image and float(r['sigma'])==sigma and r['variant']=='e8_mean%d'%k)
                assert close(var,row['sample_variation']) and close(total,row['mean_individual_mse']) and close(mean_mse,row['mean_image_mse'])
                clipped_mse=float(np.mean(((np.clip(mean,-1,1)+1)/2-(x+1)/2)**2))
                assert close(clipped_mse,row['mse'],atol=5e-10)
                raw_cache_checks.append(dict(job=jobname,image=image,sigma=sigma,k=k,mean_mse=mean_mse,variation=var))
                cache_count+=1
        # Check every transmitted scalar packet against its own recorded byte count and scale.
        import zlib
        for name in names:
            if not name.endswith('.bin') or '/packets/' not in name:continue
            packet=z.read(name);n=int.from_bytes(packet[:4],'big');h=json.loads(packet[4:4+n]);stream=zlib.decompress(packet[4+n:])
            assert h['bits']==8 and h['shape']==[1,3,64,64] and h['radius']>0 and h['scale']>0
            assert len(stream)==int(np.prod(h['shape']))
            jobname=PurePosixPath(name).parts[1];basename=PurePosixPath(name).name
            matches=[]
            for row in tables[jobname]:
                if not row['variant'].endswith(h['coordinate']+'_q8') or 't0.0_' not in row['variant']:continue
                prefix='untrained_' if row['variant'].startswith('untrained_') else 'simple_' if row['variant'].startswith('simple_') else ''
                expected=Path(row['image']).stem+'_sigma_'+str(float(row['sigma']))+'_'+prefix+h['coordinate']+'.bin'
                if basename==expected: matches.append(row)
            assert len(matches)==1 and int(matches[0]['packet_bytes'])==len(packet)
            assert close(matches[0]['coordinate_scale'],h['scale'])
            assert np.max(np.frombuffer(stream,dtype=np.uint8))<=254
            packet_count+=1
        # Visual checks are bounded by 8-bit display quantisation, not a float metric rerun.
        references={};observations={};png_checks=0;rmse_max=0.;png_seen=set()
        for job in plan['jobs']:
            if job['kind']!='evaluate':continue
            meta=summaries[job['id']]; index={(r['image'],float(r['sigma']),r['variant']):r for r in tables[job['id']]}
            for example in meta['examples']:
                name='jobs/'+job['id']+'/'+example['path']
                if name not in hashes:continue
                assert name not in png_seen;png_seen.add(name)
                with Image.open(BytesIO(z.read(name))) as im:panel=np.asarray(im.convert('RGB'))
                assert panel.shape==(64,192,3)
                clean,observed,pred=np.split(panel,3,axis=1);image=example['image'];sigma=float(example['sigma'])
                ref_hash=hashlib.sha256(clean.tobytes()).hexdigest()
                assert references.setdefault(image,ref_hash)==ref_hash
                row=index.get((image,sigma,example['variant']))
                if row:
                    process=row.get('observation_process') or meta['objective'].get('observation','iid')
                    actual=float(row.get('actual_sigma') or sigma)
                    expected_mse=float(row['mse']);input_psnr=float(row['input_psnr'])
                else:
                    assert example['variant'].startswith('e8_draw')
                    process=meta['objective'].get('observation','iid');actual=sigma
                    expected_mse=10**(-example['scores']['psnr']/10)
                    any_row=next(r for r in tables[job['id']] if r['image']==image and float(r['sigma'])==sigma)
                    input_psnr=float(any_row['input_psnr'])
                key=(image,process,actual)
                obs_hash=hashlib.sha256(observed.tobytes()).hexdigest();assert observations.setdefault(key,obs_hash)==obs_hash
                rmse=float(np.sqrt(np.mean(((clean.astype(float)-pred)/255)**2)))
                delta=abs(rmse-math.sqrt(expected_mse));rmse_max=max(rmse_max,delta)
                assert delta<=1/510+2e-6,(name,delta)
                input_mse=0. if math.isinf(input_psnr) else 10**(-input_psnr/10)
                measured=float(np.sqrt(np.mean(((clean.astype(float)-observed)/255)**2)))
                delta=abs(measured-math.sqrt(input_mse));rmse_max=max(rmse_max,delta)
                assert delta<=1/510+2e-6,(name,'input',delta)
                png_checks+=2
        # Validate physical versus logical training progress after the one checkpoint replay.
        resources=[];physical=0;logical=0
        received_resources={PurePosixPath(r['folder']).name:r for r in report['training_resources']}
        for folder in sorted({PurePosixPath(j['spec']['folder']).name for j in plan['jobs'] if j['kind']=='train'}):
            prefix='training/'+folder
            cfg=read(prefix+'/config.json');lines=(metadata/prefix/'train.jsonl').read_text().splitlines()
            logs=[json.loads(line) for line in lines if line.strip()];steps=[r['step'] for r in logs]
            assert set(steps)==set(range(1,10001)) and max(steps)==10000
            received=received_resources[folder]
            seconds=sum(r['seconds'] for r in logs);peak=max(r['peak_vram_bytes'] for r in logs)
            assert received['logged_optimizer_iterations']==len(logs) and received['maximum_step']==max(steps)
            assert close(seconds,received['logged_loop_seconds']) and peak==received['peak_torch_allocated_bytes']
            assert cfg['batch_size']*cfg['accumulation']==32 and cfg['base_channels']==32 and cfg['image_size']==64
            assert cfg==plan['models'][folder+'_u010000']['config']
            resources.append(dict(folder=folder,physical_iterations=len(logs),logical_updates=max(steps),replayed_updates=len(logs)-len(set(steps)),
                loop_seconds=seconds,mean_update_seconds=seconds/len(logs),peak_torch_allocated_bytes=peak))
            physical+=len(logs);logical+=max(steps)
        assert physical==330013 and logical==330000
        audit.update(archive=str(archive),archive_sha256=digest(archive),files_read_crc_sha256=len(hashes),
            inventory_files=len(inventory),uncompressed_bytes=sum(i.file_size for i in infos),jobs_completed=len(plan['jobs']),
            recomputed_cases=len(cases),image_metric_rows=row_count,max_psnr_mse_difference=max(psnr_errors),
            raw_decomposition_rows=raw_decompositions,max_decomposition_residual=decomposition_max,masked_mse_checks=masked_checks,
            max_fp32_mean_vs_fp64_mean_mse_difference=max(mean_rounding_differences),
            verified_raw_caches=cache_count,verified_packets=packet_count,display_rmse_checks=png_checks,
            max_display_float_rmse_difference=rmse_max,reference_images_checked=len(references),observation_groups_checked=len(observations),
            included_example_pngs=sum('/examples/' in n and n.endswith('.png') for n in names),
            omitted_examples=len(bundle['omitted_examples']),verified_model_source_files=len(verified_sources),tests_run=tests['tests_run'],tests_skipped=0,
            physical_training_iterations=physical,logical_training_updates=logical,recovery=receipt,final_test_used=False,
            limitations=['Model weights and teacher tensors absent; their recorded hashes/links were checked, not absent bytes.',
                'DISTS/LPIPS were not rerun locally; CSV aggregation, source, pairing and PNG-RMSE bounds were checked.',
                'Code precision uses midpoint32 per direction; float roundtrip floors differ by model.',
                'Pixel coverage, raw variance and mean-draw metrics on projected inpainting rows refer to unprojected draws.'])
        audit['wall_hours']=(datetime.fromisoformat(state['updated_utc'])-datetime.fromisoformat(state['started_utc'])).total_seconds()/3600
        audit['recorded_job_hours']=sum(r.get('seconds',0) for r in state['jobs'].values())/3600
        audit['training_loop_hours']=sum(r['loop_seconds'] for r in resources)/3600
    (out/'file_hash_inventory.json').write_text(json.dumps(hashes,indent=2)+'\n')
    (out/'audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
    print('Audited %d image rows, %d cases, %d raw caches, %d packets, %d PNG checks.'%(row_count,len(cases),cache_count,packet_count,png_checks),flush=True)
    return plan,state,tables,summaries,cases,audit,resources


def analyse(plan,tables,summaries,cases,audit,resources):
    comparisons=[]
    def add(a,b,name,metrics=None,require_input=True):
        comparisons.extend(compare(a,b,name,metrics or ('psnr','dists','lpips','raw_mse'),require_input))
    confirm={}
    for seed in (2445,2446,2447):
        for label in ('baseline','observed_jitter01','direct','endpoint_mass','mean_start','reflow'):
            name='confirm_'+label+'_s%d'%seed+('' if label in ('baseline','observed_jitter01','direct') else '_u010000')
            confirm[(label,seed)]=tables[name]
        base=confirm[('baseline',seed)];direct=confirm[('direct',seed)]
        for label in ('baseline','observed_jitter01','endpoint_mass','mean_start','reflow'):
            rows=confirm[(label,seed)]
            for variant in ('e1_mean1','e8_mean1','e8_mean4','e32_mean1','e32_mean4'):
                add(sel(rows,variant),sel(direct,'direct'),'%s/%s_vs_direct_s%d'%(label,variant,seed))
            add(sel(rows,'e8_mean4'),sel(rows,'e8_mean1'),'%s/mean4_vs_single_s%d'%(label,seed))
            add(sel(rows,'e32_mean4'),sel(rows,'e8_mean4'),'%s/e32_vs_e8_corrected_s%d'%(label,seed),
                ('population_mean_risk_estimate','population_variance_estimate','mean_individual_mse','mean_image_mse'))
        add(sel(confirm[('endpoint_mass',seed)],'e1_mean1'),sel(base,'e1_mean1'),'endpoint_supervision_e1_vs_baseline_s%d'%seed)
        # Compare all IID source/condition arms on the same 40 identities; coloured noise is a separate operator.
        for arm in ('tau003','tau030','tau_sigma05','mean_start','endpoint_mass','time_condition','static_condition','reflow'):
            rows=tables['eval_%s_s%d_u010000'%(arm,seed)];ids={r['image'] for r in rows}
            for variant in ('e1_mean1','e8_mean1','e8_mean4'):
                add(sel(rows,variant),sel(base,variant,images=ids),'broad40/%s_%s_vs_baseline_s%d'%(arm,variant,seed))
        flow=tables['eval_inpaint_flow_s%d_u010000'%seed];point=tables['eval_inpaint_direct_s%d_u010000'%seed]
        for variant in ('e8_mean1','e8_mean16','e8_mean1_projected','e8_mean16_projected'):
            add(sel(flow,variant),sel(point,'direct'),'inpaint/%s_vs_direct_s%d'%(variant,seed),('psnr','dists','lpips','masked_mse','observed_region_mse'))
        colour=tables['condition_coloured_noise_s%d_u010000'%seed];base_condition=tables['condition_baseline'];ids={r['image'] for r in colour}
        for kind in ('iid','coloured'):
            add(sel(colour,'observation_'+kind,.2),sel(base_condition,'observation_'+kind,.2,ids),
                'noise_shift/colour_model_vs_iid_model_%s_s%d'%(kind,seed))
        for label in ('baseline','observed_jitter01'):
            key=('sampling_'+label if label!='observed_jitter01' else 'sampling_observed_jitter01') if seed==2445 else 'sampling_%s_s%d'%(label,seed)
            rows=tables[key]
            add(sel(rows,'e8_mean16'),sel(rows,'e8_mean1'),'sampling40/%s_mean16_vs_single_s%d'%(label,seed))
            add(sel(rows,'e32_mean16'),sel(rows,'e8_mean16'),'sampling40/%s_e32_vs_e8_s%d'%(label,seed),
                ('psnr','dists','lpips','population_mean_risk_estimate','population_variance_estimate','mean_individual_mse'))
    for job in ('code_observed','code_jitter','code_baseline'):
        rows=tables[job]
        add(sel(rows,'t0.0_normalised_q8'),sel(rows,'t0.0_raw_q8'),job+'/normalised_vs_raw')
        add(sel(rows,'t0.0_centred_q8'),sel(rows,'t0.0_raw_q8'),job+'/centred_vs_raw')
    rows=tables['condition_baseline']
    for variant in sorted({r['variant'] for r in rows}-{'matched'}):
        add(sel(rows,variant),sel(rows,'matched'),'condition/'+variant,require_input=not variant.startswith('observation_'))
    rows=tables['precision_baseline']
    for variant in sorted({r['variant'] for r in rows}-{'fp32'}):
        add(sel(rows,variant),sel(rows,'fp32'),'precision/'+variant)
    # Separate seed SD from image variability; never count repeated model seeds as additional photographs.
    groups=defaultdict(list)
    for c in cases:
        groups[(c['family'],c['label'],c['updates'],c['variant'],c['sigma'],c['n_images'])].append(c)
    seed_summary=[]
    for key,items in sorted(groups.items(),key=lambda kv:str(kv[0])):
        family,label,updates,variant,sigma,n=key
        seeds=[r['training_seed'] for r in items]
        if None in seeds:continue
        assert len(seeds)==len(set(seeds)),('Duplicated seed grouping',key)
        result=dict(family=family,label=label,updates=updates,variant=variant,sigma=sigma,n_images=n,seeds=sorted(seeds),scores={})
        for metric in ('psnr','dists','lpips','raw_mse','masked_mse','sample_variation','mean_image_mse','mean_individual_mse',
                       'incremental_bpp','total_with_condition_bytes','rms_amplification','path_length_ratio'):
            if not all(r.get(metric) is not None for r in items):continue
            vals=[r[metric] for r in items]
            result['scores'][metric]=dict(mean=statistics.mean(vals),seed_sd=statistics.stdev(vals) if len(vals)>1 else None)
        seed_summary.append(result)
    risk=[]
    for seed in (2445,2446,2447):
        for label in ('baseline','observed_jitter01','endpoint_mass','mean_start','reflow'):
            for variant in ('e1_mean1','e8_mean4','e32_mean4'):
                rows=sel(confirm[(label,seed)],variant,.2)
                risk.append(dict(label=label,seed=seed,variant=variant,n_images=len(rows),k=4,
                    estimated_mean_risk=np.mean([float(r['population_mean_risk_estimate']) for r in rows]).item(),
                    estimated_output_variance=np.mean([float(r['population_variance_estimate']) for r in rows]).item(),
                    average_single_draw_mse=np.mean([float(r['mean_individual_mse']) for r in rows]).item(),
                    direct_raw_mse=np.mean([float(r['raw_mse']) for r in sel(confirm[('direct',seed)],'direct',.2)]).item()))
    toy=summaries['toy_posteriors']
    return dict(audit=audit,cases=cases,seed_summary=seed_summary,comparisons=comparisons,risk_decomposition=risk,
        toy=toy,training_resources=resources,questions=plan['questions'],
        inference_scope='Raw population-mean-risk estimator m_K - v_K/(K-1) assumes independent latent draws; image bootstrap fixes the latent set/model. Not a posterior-calibration proof.',
        final_test_used=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--zip',type=Path,default=Path('server_files/followup06_results.zip'))
    p.add_argument('--out',type=Path,default=Path('artifacts/followup06_review'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    plan,state,tables,summaries,cases,audit,resources=audit_archive(a.zip,a.out)
    result=analyse(plan,tables,summaries,cases,audit,resources)
    (a.out/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    columns=sorted(set().union(*(set(r) for r in cases)))
    with (a.out/'verified_cases.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(cases)
    print('Independent analysis complete:',a.out,flush=True)


if __name__=='__main__':main()
