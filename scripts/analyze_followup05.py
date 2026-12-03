"""Independent compact-bundle audit; received code and checkpoints are never executed."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime
import csv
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
from followup05.protocol import build_plan,validation_signature,implementation_hash,CORE_HASH,RESEARCH_HASH,FOLLOWUP04_HASH
from scripts.analyze_followup04 import file_digest,assert_stats,selection,compare


def balanced_ids(records,limit):
    groups=defaultdict(list)
    for r in records:groups[Path(r['path']).parent.as_posix()].append(r['path'])
    result=[]
    for index in range(max(map(len,groups.values()))):
        for name in sorted(groups):
            if index<len(groups[name]):result.append(groups[name][index])
            if len(result)==limit:return result
    return result


def close(a,b):return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--zip',type=Path,default=Path('server_files/followup05_results.zip'))
    p.add_argument('--out',type=Path,default=Path('artifacts/followup05_review'));a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);metadata=a.out/'received_metadata';metadata.mkdir(exist_ok=True)
    hashes={};tables={};summaries={};cases=[];effects=[];resource_rows=[];psnr_errors=[]
    previous_root=Path('artifacts/followup04_review');previous=json.loads((previous_root/'received_metadata/plan.json').read_text())
    previous_hashes=json.loads((previous_root/'file_hash_inventory.json').read_text())
    with zipfile.ZipFile(a.zip) as z:
        entries=z.infolist();names=[i.filename for i in entries];assert len(names)==len(set(names))
        for info in entries:
            name=PurePosixPath(info.filename)
            assert not name.is_absolute() and '..' not in name.parts and not stat.S_ISLNK(info.external_attr>>16)
            if info.is_dir():continue
            h=hashlib.sha256();save=Path(info.filename).suffix in ('.json','.csv','.jsonl','.txt','.log')
            target=metadata/info.filename
            if save:target.parent.mkdir(parents=True,exist_ok=True)
            stream=target.open('wb') if save else None
            try:
                with z.open(info) as f:
                    for chunk in iter(lambda:f.read(1024**2),b''):
                        h.update(chunk)
                        if stream:stream.write(chunk)
            finally:
                if stream:stream.close()
            hashes[info.filename]=h.hexdigest()
        def read(name):return json.loads((metadata/name).read_text())
        bundle=read('bundle_manifest.json');inventory={r['path']:r['sha256'] for r in bundle['files']}
        assert len(inventory)==len(bundle['files'])
        assert set(hashes)-{'bundle_manifest.json','README_RESULTS.txt'}==set(inventory)
        assert all(hashes[n]==h for n,h in inventory.items())
        plan=read('plan.json');state=read('status.json');received=read('report.json')
        assert state['state']==received['state']=='completed'
        assert len(plan['jobs'])==76 and set(state['jobs'])=={j['id'] for j in plan['jobs']}
        assert all(r['state']=='completed' for r in state['jobs'].values())
        assert plan['previous_plan_sha256']==previous_hashes['plan.json'] and plan['previous_status_sha256']==previous_hashes['status.json']
        assert plan['original_manifest_sha256']==previous['manifest_sha256']
        assert plan['evaluation_source_sha256']==implementation_hash()
        remote=PurePosixPath(next(j for j in plan['jobs'] if j['kind']=='train')['output']).parent.parent
        expected=build_plan(Path(str(remote.parent.parent)),Path(str(remote)),plan['base_configuration'],previous)
        assert all(plan[k]==v for k,v in expected.items()),'Changed experiment plan'
        assert plan['reserved_test_used'] is False and received['final_test_used'] is False
        for folders,expected_hash in [(('eq2445',),CORE_HASH),(('eq2445','research'),RESEARCH_HASH),
            (('eq2445','research','followup04'),FOLLOWUP04_HASH),(('eq2445','research','followup04','followup05'),implementation_hash())]:
            h=hashlib.sha256()
            for folder in folders:
                for name in sorted(n for n in names if n.startswith('source/'+folder+'/') and n.endswith('.py')):
                    label=PurePosixPath(name).name if len(folders)==1 else folder+'/'+PurePosixPath(name).name
                    h.update(label.encode());h.update(z.read(name))
            assert h.hexdigest()==expected_hash
        update=read('source/FOLLOWUP05_UPDATE_MANIFEST.json')
        assert hashes['source/FOLLOWUP05_UPDATE_MANIFEST.json']==plan['installation']['manifest_sha256']
        source_inventory={r['path']:r['sha256'] for r in update['files']};verified_sources=[]
        for name in names:
            if name.startswith('source/') and name.endswith(('.py','.sh')):
                relative=name[len('source/'):]
                assert source_inventory[relative]==hashes[name]==file_digest(Path(relative))
                verified_sources.append(relative)
        tests=read('preflight/tests.json');local_tests=json.loads(Path('artifacts/followup05/export_tests.json').read_text())
        assert tests['tests_run']==len(tests['tests_discovered'])==102 and not tests['skipped']
        assert tests['failures']==tests['errors']==0 and set(tests['tests_discovered'])==set(local_tests['tests_discovered'])
        gpu=read('preflight/gpu.json');assert gpu['ready'] and gpu['cuda_available'] and not gpu['errors']
        original_path=metadata/'training/direct_original_64_s2445/manifest.json'
        original=read_manifest(original_path);assert file_digest(original_path)==plan['original_manifest_sha256']
        manifests={'original':original};dataset_audit={}
        for key in ('expanded','source320'):
            folder='datasets/'+key;manifest=read_manifest(metadata/folder/'manifest.json');receipt=read(folder+'/receipt.json')
            recorded=state['jobs']['prepare_'+key]['outputs']
            assert hashes[folder+'/manifest.json']==recorded['manifest_sha256']==receipt['manifest_sha256']
            assert hashes[folder+'/receipt.json']==recorded['receipt_sha256']
            assert receipt['source_sha256']==implementation_hash() and receipt['original_manifest_sha256']==plan['original_manifest_sha256']
            assert receipt['kind']==key and receipt['final_test_scored'] is False
            before={r['path']:r for r in original['images']};after={r['path']:r for r in manifest['images']}
            assert set(before).issubset(after)
            for name,row in before.items():
                assert row['split']==after[name]['split'] and row['group']==after[name]['group']
                if key=='expanded':assert row==after[name]
            for split in ('val','test'):
                assert {r['path'] for r in original['images'] if r['split']==split}=={r['path'] for r in manifest['images'] if r['split']==split}
            counts=dict(Counter(r['split'] for r in manifest['images']))
            assert counts==receipt['split_counts']==dict(train=6000 if key=='expanded' else 2000,val=200,test=200)
            assert validation_signature(manifest,64)==receipt['validation_signature_64']
            if key=='expanded':
                assert validation_signature(manifest,64)==validation_signature(original,64)
                assert dict(Counter(Path(r['path']).parent.as_posix() for r in manifest['images'] if r['split']=='train'))==receipt['train_class_counts']
            else:assert set(after)==set(before) and receipt['minimum_selected_side']>=256
            manifests[key]=manifest;dataset_audit[key]=dict(counts=counts,manifest_sha256=receipt['manifest_sha256'],
                validation_signature_64=receipt['validation_signature_64'],source_details=receipt)
        assert set(plan['validation_images'])=={r['path'] for r in original['images'] if r['split']=='val'}
        print('Bundle inventory, source fingerprints, plan, tests and dataset identities verified.',flush=True)
        expected_weights={}
        for name,m in plan['models'].items():
            expected_weights[name]=(plan['references'][name]['checkpoint_sha256'] if m['origin']=='archived' else state['jobs']['train_'+name]['outputs']['checkpoint_sha256'])
        reused_rows=0;new_rows=0
        for job in plan['jobs']:
            outputs=state['jobs'][job['id']]['outputs']
            if job['kind'] not in ('reuse','evaluate'):continue
            folder='evaluations/'+job['id'];meta=read(folder+'/summary.json')
            assert hashes[folder+'/summary.json']==outputs['summary_sha256'] and hashes[folder+'/per_image.csv']==outputs['csv_sha256']
            model=plan['models'][job['model']];manifest=manifests[model['dataset']]
            assert meta['checkpoint_sha256']==expected_weights[model['id']]
            assert meta['optimizer_updates']==model['optimizer_updates'] and meta['training_seed']==model['seed'] and meta['image_size']==model['image_size']
            assert meta['spec']==job['spec'] and meta['split']=='val' and meta['metrics']=='psnr_dists_lpips_alex'
            expected_source=implementation_hash() if model['source']=='followup05' else model['source']
            expected_evaluation=FOLLOWUP04_HASH if job['kind']=='reuse' or job.get('module')=='followup04.evaluate' else implementation_hash()
            assert meta['model_source_sha256']==expected_source and meta['evaluation_source_sha256']==expected_evaluation
            manifest_hash=plan['original_manifest_sha256'] if model['dataset']=='original' else hashes['datasets/'+model['dataset']+'/manifest.json']
            assert meta['manifest_sha256']==manifest_hash
            records=[r for r in manifest['images'] if r['split']=='val']
            expected_images=balanced_ids(records,job['spec']['limit']) if job['spec']['balanced'] else [r['path'] for r in records[:job['spec']['limit']]]
            assert meta['images']==expected_images
            if expected_evaluation==implementation_hash():assert meta['validation_signature']==validation_signature(manifest,model['image_size'])
            with (metadata/folder/'per_image.csv').open() as f:rows=list(csv.DictReader(f))
            if job['kind']=='reuse':
                receipt=read(folder+'/reuse_receipt.json');old_job=next(j for j in previous['jobs'] if j['id']==job['previous_job'])
                assert receipt['previous_job']==job['previous_job'] and receipt['previous_output']==old_job['output']
                assert hashes[folder+'/reuse_receipt.json']==outputs['reuse_receipt_sha256']
                for suffix in ('summary.json','per_image.csv'):
                    assert hashes[folder+'/'+suffix]==previous_hashes['evaluations/'+job['previous_job']+'/'+suffix]
                assert receipt['outputs']=={k:outputs[k] for k in ('summary_sha256','csv_sha256')};reused_rows+=len(rows)
            else:new_rows+=len(rows)
            variants={v['id']:v for v in job['spec']['variants']}
            wanted={(i,float(s),v) for i in expected_images for s in job['spec']['sigmas'] for v in variants}
            keys=[(r['image'],float(r['sigma']),r['variant']) for r in rows]
            assert len(keys)==len(wanted) and set(keys)==wanted
            for row in rows:
                v=variants[row['variant']]
                assert int(row['optimizer_updates'])==model['optimizer_updates'] and int(row['training_seed'])==model['seed']
                assert int(row['observation_seed'])==v.get('observation_seed',0) and int(row['latent_seed'])==v.get('latent_seed',0)
                solver=job['spec']['diagnostic_solver'] if job['spec']['family']=='code_sensitivity' else v
                calls=1 if solver['method']=='direct' else solver['ode_steps']*{'euler':1,'midpoint':2}[solver['method']]
                encoding=calls if job['spec']['family']=='code_sensitivity' and row['variant']==job['spec']['variants'][0]['id'] else 0
                assert row['method']==solver['method'] and int(row['ode_steps'])==solver['ode_steps']
                assert (int(row['nfe_decode']),int(row['nfe_encode']),int(row['nfe_total']))==(calls,encoding,calls+encoding)
                for metric in ('mse','raw_output_mse','dists','lpips','input_dists','input_lpips'):assert math.isfinite(float(row[metric]))
                mse=float(row['mse']);expected_psnr=-10*math.log10(mse) if mse else math.inf
                # The CSV MSE subtracts FP32 tensors before casting, while the
                # metric casts each image first. Permit their last-bit difference.
                assert math.isclose(float(row['psnr']),expected_psnr,rel_tol=0.,abs_tol=1e-7)
                if math.isfinite(expected_psnr):psnr_errors.append(abs(float(row['psnr'])-expected_psnr))
                if row.get('rms_amplification'):
                    assert close(float(row['rms_amplification']),math.sqrt(float(row['decode_change_mse_raw'])/float(row['code_error_mse'])))
            for c in assert_stats(rows,meta['results'],job):
                c.update(label=model['label'],dataset=model['dataset'],image_size=model['image_size'],training_seed=model['seed'],optimizer_updates=model['optimizer_updates'],family=job['spec']['family'],origin=model['origin'])
                cases.append(c)
            tables[job['id']]=rows;summaries[job['id']]=meta
        assert (new_rows,reused_rows,len(cases))==(26560,30960,382)
        for case in cases:
            rec=next(r for r in received['cases'] if (r['job'],r['variant'],r['sigma'])==(case['job'],case['variant'],case['sigma']))
            for metric,scores in rec['scores'].items():assert case[metric] is None and scores['mean'] is None or close(case[metric],scores['mean'])
        for folder in sorted({str(PurePosixPath(j['output']).relative_to(remote)) for j in plan['jobs'] if j['kind']=='train'}):
            config=read(folder+'/config.json');target=max(j['target'] for j in plan['jobs'] if str(PurePosixPath(j['output']).relative_to(remote))==folder and j['kind']=='train')
            last=next(j for j in plan['jobs'] if j['kind']=='train' and j['target']==target and str(PurePosixPath(j['output']).relative_to(remote))==folder)
            assert config==last['config'] and config['batch_size']*config['accumulation']==32
            key=plan['models'][last['model']]['dataset'];manifest_hash=plan['original_manifest_sha256'] if key=='original' else hashes['datasets/'+key+'/manifest.json']
            assert hashes[folder+'/manifest.json']==manifest_hash
            lines=[json.loads(line) for line in (metadata/folder/'train.jsonl').read_text().splitlines()]
            assert [r['step'] for r in lines]==list(range(1,target+1)) and all(math.isfinite(r['loss']) and math.isfinite(r['seconds']) for r in lines)
            env=read(folder+'/environment_step_000000.json')
            model_source=FOLLOWUP04_HASH if last['module']=='followup04.train' else implementation_hash()
            assert env['source_sha256']==model_source and env['parameters']==821987 and env['device']=='cuda'
            rec=next(r for r in received['training_resources'] if str(PurePosixPath(r['folder']).relative_to(remote))==folder)
            seconds=sum(r['seconds'] for r in lines);peak=max(r['peak_vram_bytes'] for r in lines)
            assert close(rec['logged_loop_seconds'],seconds) and close(rec['mean_iteration_seconds'],seconds/len(lines)) and rec['peak_torch_allocated_bytes']==peak
            resource_rows.append(dict(folder=folder,label=plan['models'][last['model']]['label'],dataset=key,image_size=config['image_size'],seed=config['seed'],updates=target,
                loop_seconds=seconds,mean_update_seconds=seconds/len(lines),peak_allocated_mib=peak/1024**2,microbatch=config['batch_size'],accumulation=config['accumulation']))
        assert sum(r['updates'] for r in resource_rows)==76000
        latency=read('benchmark/latency.json');assert hashes['benchmark/latency.json']==state['jobs']['matched_latency']['outputs']['latency_sha256']
        assert latency['source_sha256']==implementation_hash() and latency==received['latency']
        expected_groups={(m,v) for m in next(j for j in plan['jobs'] if j['kind']=='benchmark')['models'] for v in (('direct',) if plan['models'][m]['label']=='direct' else ('e8','e32'))}
        assert len(latency['groups'])==len(expected_groups)==9 and len(latency['rows'])==900
        group_images=[];latency_stats=[]
        for group in latency['groups']:
            name,v=group['model'],group['variant'];assert (name,v) in expected_groups
            rows=[r for r in latency['rows'] if r['model']==name and r['variant']==v]
            images={r['image'] for r in rows};group_images.append(images)
            assert len(rows)==group['n']==100 and len(images)==20 and images.issubset(plan['validation_images'])
            assert all({r['repeat'] for r in rows if r['image']==i}==set(range(5)) for i in images)
            assert all(r['nfe']==dict(direct=1,e8=8,e32=32)[v] and math.isfinite(r['seconds']) and r['seconds']>0 for r in rows)
            values=sorted(r['seconds'] for r in rows)
            assert close(group['mean_seconds'],statistics.mean(values)) and close(group['median_seconds'],statistics.median(values)) and close(group['p95_seconds'],values[94])
            assert group['parameters']==821987 and group['checkpoint_sha256']==expected_weights[name]
            latency_stats.append(dict(label=plan['models'][name]['label'],variant=v,n=100,mean_ms=statistics.mean(values)*1000,median_ms=statistics.median(values)*1000,p95_ms=values[94]*1000))
        assert all(s==group_images[0] for s in group_images)
        omitted=set(bundle['omitted_example_images']);assert len(omitted)==len(bundle['omitted_example_images'])
        requested_images=set();panels=0;clean_hashes={};observed_hashes={};photo_groups=set();image_coverage=[]
        for job in plan['jobs']:
            if job['kind'] not in ('reuse','evaluate'):continue
            folder='evaluations/'+job['id'];items=read(folder+'/example_selection.json');kept=0;model=plan['models'][job['model']]
            for item in items:
                name=folder+'/'+item['path'];requested_images.add(name)
                if name not in hashes:
                    assert name in omitted;continue
                assert name not in omitted;kept+=1;panels+=1
                array=np.asarray(Image.open(BytesIO(z.read(name))).convert('RGB'));size=model['image_size']
                assert array.shape==(size,size*3,3)
                source='source320' if model['dataset']=='source320' else 'original'
                ck=(source,size,item['image']);ch=hashlib.sha256(array[:,:size].tobytes()).hexdigest()
                assert clean_hashes.setdefault(ck,ch)==ch;photo_groups.add(ck)
                variants={v['id']:v for v in job['spec']['variants']};obs=variants[item['variant']].get('observation_seed',0)
                ok=ck+(item['sigma'],obs);oh=hashlib.sha256(array[:,size:2*size].tobytes()).hexdigest()
                assert observed_hashes.setdefault(ok,oh)==oh
            image_coverage.append(dict(job=job['id'],selected=len(items),included=kept,omitted=len(items)-kept))
        actual_images={n for n in names if n.endswith('.png')}
        assert actual_images|omitted==requested_images and not actual_images&omitted
        print('57,520 rows, 382 aggregates, training logs, latency repeats and image omissions verified.',flush=True)
    # Recompute all paired results with 5,000 image bootstraps and the fixed models.
    def effect(kind,left,right,aa,bb,**meta):
        def key(r):return (r['image'],float(r['sigma']),int(r['observation_seed']),int(r['latent_seed']))
        a_by_key={key(r):r for r in aa};b_by_key={key(r):r for r in bb}
        assert set(a_by_key)==set(b_by_key)
        for k in a_by_key:
            for metric in ('input_psnr','input_dists','input_lpips'):
                assert math.isclose(float(a_by_key[k][metric]),float(b_by_key[k][metric]),rel_tol=1e-8,abs_tol=1e-7),('Different noisy input',left,right,k,metric)
        effects.append(dict(kind=kind,left=left,right=right,**meta,results=compare(aa,bb)))
    lookup={}
    for job in plan['jobs']:
        if job['id'] not in tables:continue
        model=plan['models'][job['model']];rows=tables[job['id']]
        if job['spec']['family']=='generation':
            key=(model['label'],model['dataset'],model['image_size'],model['seed'],model['optimizer_updates']);assert key not in lookup;lookup[key]=rows
            for v in sorted({r['variant'] for r in rows}):
                ss=selection(rows,v);inputs=[dict(r,**{m:r['input_'+m] for m in ('psnr','dists','lpips')},mse=10**(-float(r['input_psnr'])/10),raw_output_mse=None) for r in ss]
                effect('vs_input',job['id']+':'+v,'own_input',ss,inputs)
            if {'e8','e32'}.issubset({r['variant'] for r in rows}):effect('solver',job['id']+':e8',job['id']+':e32',selection(rows,'e8'),selection(rows,'e32'))
        else:
            for v in sorted({r['variant'] for r in rows}-{'float'}):effect('code',job['id']+':'+v,'float',selection(rows,v),selection(rows,'float'),training_seed=model['seed'])
    for key,rows in lookup.items():
        label,dataset,size,seed,updates=key
        for n in (200,2000):
            old=lookup.get((label,dataset,size,seed,n)) if n<updates else None
            if old:
                for v in sorted({r['variant'] for r in rows}&{r['variant'] for r in old}):effect('training_progress',str(key)+':'+v,str(n),selection(rows,v),selection(old,v))
        if dataset=='expanded':
            old=lookup.get((label,'original',size,seed,updates))
            if old:
                for v in sorted({r['variant'] for r in rows}&{r['variant'] for r in old}):effect('training_data',label+':'+v+':6000',label+':'+v+':2000',selection(rows,v),selection(old,v),optimizer_updates=updates,training_seed=seed)
        if dataset=='original' and label in ('direct','observed_jitter01'):
            references=['baseline','zero_mixture','observed']+(['observed_jitter01'] if label=='direct' else [])
            for reference in references:
                other=lookup.get((reference,dataset,size,seed,updates))
                if other:
                    for v in ('e8','e32'):
                        left_v='direct' if label=='direct' else v
                        effect('model',label+':'+left_v,reference+':'+v,selection(rows,left_v),selection(other,v),training_seed=seed,optimizer_updates=updates)
    seeds=[]
    for item in received['training_seed_summary']:
        ss=[r for r in cases if all(r[k]==item[k] for k in ('label','dataset','image_size','family','optimizer_updates','variant','sigma'))]
        assert sorted(r['training_seed'] for r in ss)==item['training_seeds']
        rec={k:v for k,v in item.items() if k!='scores'};rec['scores']={}
        for metric,expected in item['scores'].items():
            values=[r[metric] for r in ss];avg=None if None in values else statistics.mean(values);sd=statistics.stdev(values) if len(values)>1 and None not in values else None
            assert avg is None and expected['mean'] is None or close(avg,expected['mean'])
            assert sd is None and expected.get('seed_sd') is None or close(sd,expected['seed_sd'])
            rec['scores'][metric]=dict(mean=avg,seed_sd=sd)
        seeds.append(rec)
    audit=dict(archive=str(a.zip),archive_sha256=file_digest(a.zip),files=len(hashes),bundle_inventory_files=len(inventory),expanded_bytes=sum(i.file_size for i in entries),
        crc_sha_all_files_verified=True,source_hashes_verified=True,source_files_matched_to_update=len(verified_sources),planned_jobs_exactly_reproduced=True,
        completed_jobs=76,job_kinds=dict(Counter(j['kind'] for j in plan['jobs'])),runtime_tests=102,runtime_skips=0,
        new_metric_rows=new_rows,reused_metric_rows=reused_rows,aggregate_cases=len(cases),unique_validation_images=200,reserved_test_used=False,paired_noisy_inputs_matched=True,
        dataset_audit=dataset_audit,training_updates=76000,training_resources=resource_rows,
        wall_seconds=(datetime.fromisoformat(state['updated_utc'])-datetime.fromisoformat(state['started_utc'])).total_seconds(),
        psnr_recomputed_from_recorded_mse_rows=new_rows+reused_rows,max_psnr_mse_recompute_difference_db=max(psnr_errors),checkpoint_files_in_bundle=False,checkpoint_lineage_verified_from_recorded_hashes=True,
        available_example_panels=panels,omitted_example_panels=len(omitted),example_coverage=image_coverage,source_size_image_groups=len(photo_groups),gpu=gpu['gpu'])
    output=dict(audit=audit,cases=cases,comparisons=effects,training_seed_summary=seeds,latency=latency_stats,
        bootstrap=dict(draws=5000,seed=2445,unit='image identity at fixed training model and noise',direction='left minus right'),
        limitations=['DISTS/LPIPS networks were not rerun locally; recorded rows and aggregation were audited.',
            'PSNR was recomputed from recorded float MSE; full float outputs were not saved.',
            'Checkpoints remain on KTH; their recorded linkage was verified, not their absent bytes.',
            'Data expansion and resolution pilots use one training seed; native metrics differ in resolution and noise dimension.',
            'The image cap kept files in alphabetical order; direct outputs and final 256-pixel examples are absent. Numerical records are complete.',
            'Validation has been used repeatedly for model selection. No final test or posterior-calibration result is claimed.'])
    (a.out/'analysis.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    (a.out/'file_hash_inventory.json').write_text(json.dumps(hashes,indent=2)+'\n')
    with (a.out/'verified_cases.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(c.keys() for c in cases))));w.writeheader();w.writerows(cases)
    print(json.dumps({k:v for k,v in audit.items() if k not in ('dataset_audit','example_coverage','training_resources')},indent=2),flush=True)


if __name__=='__main__':main()
