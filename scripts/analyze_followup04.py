"""Independently audit Followup04, without importing received code or loading weights."""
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
from followup04.protocol import build_plan,CORE_HASH,RESEARCH_HASH,implementation_hash


def file_digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
    return h.hexdigest()


def selection(rows,variant=None,sigma=None):
    return [r for r in rows if (variant is None or r['variant']==variant) and (sigma is None or float(r['sigma'])==sigma)]


def compare(left,right):
    def key(r):return (r['image'],float(r['sigma']),int(r['observation_seed']),int(r['latent_seed']))
    a={key(r):r for r in left};b={key(r):r for r in right}
    assert len(a)==len(left) and len(b)==len(right),'Repeated paired condition'
    assert set(a)==set(b),'Unmatched image/noise conditions'
    result=[]
    for sigma in sorted({k[1] for k in a}):
        keys=sorted(k for k in a if k[1]==sigma)
        indices=np.random.RandomState(2445).randint(0,len(keys),(5000,len(keys)))
        for metric in ('psnr','dists','lpips','mse','raw_output_mse'):
            if any(a[k].get(metric) in (None,'') or b[k].get(metric) in (None,'') for k in keys):continue
            av=np.array([float(a[k][metric]) for k in keys]);bv=np.array([float(b[k][metric]) for k in keys])
            item=dict(sigma=sigma,metric=metric,n_images=len(keys))
            if not(np.isfinite(av).all() and np.isfinite(bv).all()):
                item['note']='Infinite identity PSNR; compare MSE instead.'
            else:
                d=av-bv;means=d[indices].mean(axis=1)
                item.update(delta=float(d.mean()),median=float(np.median(d)),
                    ci95=list(map(float,np.percentile(means,[2.5,97.5]))),
                    improved=int(np.sum(d>0 if metric=='psnr' else d<0)),equal=int(np.sum(d==0)))
            result.append(item)
    return result


def assert_stats(rows,results,job):
    computed=[]
    assert {(r['variant'],float(r['sigma'])) for r in rows}=={(r['variant'],r['sigma']) for r in results}
    for item in results:
        selected=selection(rows,item['variant'],item['sigma'])
        assert len(selected)==item['n_images']
        flat=dict(job=job['id'],variant=item['variant'],sigma=item['sigma'],n_images=len(selected))
        for col,stats in item['scores'].items():
            vals=[float(r[col]) for r in selected if r.get(col) not in (None,'')]
            if any(not math.isfinite(x) for x in vals):
                assert col in ('psnr','input_psnr') and stats['mean'] is None
                assert sum(x==math.inf for x in vals)==stats['positive_infinity_count']
                flat[col]=None
            else:
                assert vals
                avg=statistics.mean(vals);sd=statistics.stdev(vals) if len(vals)>1 else 0.
                assert math.isclose(avg,stats['mean'],rel_tol=1e-10,abs_tol=1e-12),(job['id'],col)
                assert math.isclose(sd,stats['std'],rel_tol=1e-9,abs_tol=1e-12)
                flat[col]=avg
        computed.append(flat)
    return computed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip',type=Path,default=Path('server_files/followup04.zip'))
    parser.add_argument('--out',type=Path,default=Path('artifacts/followup04_review'))
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    metadata=args.out/'received_metadata';metadata.mkdir(exist_ok=True)
    prefix='followup04/';hashes={};tables={};summaries={};cases=[];effects=[]
    with zipfile.ZipFile(args.zip) as z:
        entries=z.infolist();names=[i.filename for i in entries]
        assert len(names)==len(set(names))
        for info in entries:
            path=PurePosixPath(info.filename)
            assert not path.is_absolute() and '..' not in path.parts and info.filename.startswith(prefix)
            assert not stat.S_ISLNK(info.external_attr>>16)
        for info in entries:
            if info.is_dir():continue
            rel=str(PurePosixPath(info.filename).relative_to('followup04'));h=hashlib.sha256()
            save=Path(rel).suffix in ('.json','.csv','.jsonl','.log')
            dest=metadata/rel
            if save:dest.parent.mkdir(parents=True,exist_ok=True)
            output=dest.open('wb') if save else None
            try:
                with z.open(info) as f:
                    for chunk in iter(lambda:f.read(1024**2),b''):
                        h.update(chunk)
                        if output:output.write(chunk)
            finally:
                if output:output.close()
            hashes[rel]=h.hexdigest()
        print('All ZIP entries read, CRC-checked and SHA256 inventoried.',flush=True)
        def read(name):return json.loads((metadata/name).read_text())
        plan=read('plan.json');status=read('status.json');report=read('report.json')
        assert status['state']==report['state']=='completed'
        assert set(status['jobs'])=={j['id'] for j in plan['jobs']}
        assert all(j['state']=='completed' for j in status['jobs'].values())
        assert len(plan['jobs'])==61 and plan['training_update_targets']==[200,2000,10000]
        assert plan['reserved_test_used'] is False and len(set(plan['validation_images']))==200
        assert plan['evaluation_source_sha256']==implementation_hash()
        previous=Path('artifacts/postmeeting03_review')
        old_plan=json.loads((previous/'received_metadata/plan.json').read_text())
        old_hashes=json.loads((previous/'file_hash_inventory.json').read_text())
        assert plan['manifest_sha256']==old_plan['manifest_sha256']
        assert plan['previous_plan_sha256']==old_hashes['plan.json']
        remote_out=PurePosixPath(next(j for j in plan['jobs'] if j['kind']=='train')['output']).parent.parent
        remote_project=remote_out.parent.parent
        base=dict(plan['models']['observed_s2445_u000200']['config'])
        base.pop('research');base.update(checkpoint_every=25,keep_every=100,max_steps=2000)
        expected_plan=build_plan(Path(str(remote_project)),Path(str(remote_out)),base,True)
        for key,val in expected_plan.items():assert plan[key]==val,('Changed planned experiment',key)
        for folders,expected in [(('eq2445',),CORE_HASH),(('eq2445','research'),RESEARCH_HASH),
                                  (('eq2445','research','followup04'),plan['evaluation_source_sha256'])]:
            h=hashlib.sha256()
            for folder in folders:
                for name in sorted(n for n in names if n.startswith(prefix+'source/'+folder+'/') and n.endswith('.py')):
                    label=PurePosixPath(name).name if len(folders)==1 else folder+'/'+PurePosixPath(name).name
                    h.update(label.encode());h.update(z.read(name))
            assert h.hexdigest()==expected
        installation=read('source/FOLLOWUP04_UPDATE_MANIFEST.json')
        assert hashes['source/FOLLOWUP04_UPDATE_MANIFEST.json']==plan['installation']['manifest_sha256']
        verified_source=[]
        for row in installation['files']:
            name='source/'+row['path']
            if name in hashes:
                assert hashes[name]==row['sha256'];verified_source.append(row['path'])
        for name in names:
            if name.startswith(prefix+'source/') and name.endswith('.py'):
                rel=name[len(prefix+'source/'):]
                assert rel in verified_source
                assert file_digest(Path(rel))==hashes['source/'+rel]
        assert all(n in verified_source for n in ('tests/test_research.py','tests/test_followup04.py'))
        tests=read('preflight/tests.json')
        local_tests=json.loads(Path('artifacts/followup04/export_tests.json').read_text())
        assert tests['tests_run']==len(tests['tests_discovered'])==76
        assert tests['failures']==tests['errors']==0 and not tests['skipped']
        assert set(tests['tests_discovered'])==set(local_tests['tests_discovered'])
        gpu=read('preflight/gpu.json');assert gpu['ready'] and gpu['cuda_available'] and not gpu['errors']
        old_remote=PurePosixPath(next(j for j in old_plan['jobs'] if j['kind']=='train')['output']).parent.parent
        for job in plan['jobs']:
            recorded=status['jobs'][job['id']]['outputs']
            if job['kind']=='train':
                rel=str(PurePosixPath(job['checkpoint']).relative_to(remote_out))
                assert hashes[rel]==recorded['checkpoint_sha256'];continue
            if job['kind']=='compare_prefix':
                assert hashes['prefix/'+job['id']+'.json']==recorded['receipt_sha256']
                assert hashes[str(PurePosixPath(plan['models'][job['model']]['checkpoint']).relative_to(remote_out))]==recorded['replay_sha256']
                reference=str(PurePosixPath(job['reference']).relative_to(old_remote))
                assert old_hashes[reference]==recorded['reference_sha256']
                receipt=read('prefix/'+job['id']+'.json')
                assert receipt['bit_exact_model'] and receipt['weights_close'] and receipt['weight_mse']==0
                assert all(receipt[k] for k in ('cpu_rng_equal','cuda_rng_equal','batch_rng_equal','batch_order_equal','batch_cursor_equal'))
                continue
            folder='evaluations/'+job['id'];m=read(folder+'/summary.json')
            assert hashes[folder+'/summary.json']==recorded['summary_sha256']
            assert hashes[folder+'/per_image.csv']==recorded['csv_sha256']
            rows=list(csv.DictReader((metadata/folder/'per_image.csv').open()))
            model=plan['models'][job['model']]
            model_hash=hashes[str(PurePosixPath(model['checkpoint']).relative_to(remote_out))] if model['origin']!='archived' else plan['references'][model['id']]['checkpoint_sha256']
            expected_source=implementation_hash() if model['expected_model_source']=='followup04' else model['expected_model_source']
            assert m['checkpoint_sha256']==model_hash and m['optimizer_updates']==model['optimizer_updates']
            assert m['training_seed']==model['seed'] and m['spec']==job['spec']
            assert m['manifest_sha256']==plan['manifest_sha256'] and m['evaluation_source_sha256']==implementation_hash()
            assert m['model_source_sha256']==expected_source and m['split']=='val' and m['image_size']==64
            assert m['metrics']=='psnr_dists_lpips_alex'
            assert len(m['images'])==len(set(m['images']))==job['spec']['limit']
            assert set(m['images']).issubset(plan['validation_images'])
            variants={v['id']:v for v in job['spec']['variants']}
            wanted={(image,float(sigma),v) for image in m['images'] for sigma in job['spec']['sigmas'] for v in variants}
            keys=[(r['image'],float(r['sigma']),r['variant']) for r in rows]
            assert len(keys)==len(wanted) and set(keys)==wanted
            for row in rows:
                variant=variants[row['variant']]
                assert int(row['optimizer_updates'])==model['optimizer_updates'] and int(row['training_seed'])==model['seed']
                assert int(row['observation_seed'])==variant.get('observation_seed',0) and int(row['latent_seed'])==variant.get('latent_seed',0)
                solver=job['spec']['diagnostic_solver'] if job['spec']['family']=='code_sensitivity' else variant
                calls=solver['ode_steps']*{'euler':1,'midpoint':2,'rk4':4}[solver['method']]
                assert row['method']==solver['method'] and int(row['ode_steps'])==solver['ode_steps']
                assert int(row['nfe_decode'])==calls
                encoding=calls if job['spec']['family']=='code_sensitivity' and row['variant']==job['spec']['variants'][0]['id'] else 0
                assert int(row['nfe_encode'])==encoding and int(row['nfe_total'])==encoding+calls
                for col in ('mse','raw_output_mse','dists','lpips','input_dists','input_lpips'):
                    assert math.isfinite(float(row[col]))
                mse=float(row['mse']);expected_psnr=-10*math.log10(mse) if mse else math.inf
                assert math.isclose(float(row['psnr']),expected_psnr,abs_tol=1e-9)
                if row['rms_amplification']:
                    assert math.isclose(float(row['rms_amplification']),math.sqrt(float(row['decode_change_mse_raw'])/float(row['code_error_mse'])),rel_tol=1e-10)
            for case in assert_stats(rows,m['results'],job):
                case.update(label=model['label'],training_seed=model['seed'],optimizer_updates=model['optimizer_updates'],family=job['spec']['family'])
                cases.append(case)
            tables[job['id']]=rows;summaries[job['id']]=m
        assert len(cases)==len(report['cases'])==331
        assert sum(map(len,tables.values()))==48800
        for case in cases:
            recorded=next(r for r in report['cases'] if r['job']==case['job'] and r['variant']==case['variant'] and r['sigma']==case['sigma'])
            for name,stats in recorded['scores'].items():assert case[name]==stats['mean']
        # Validate all recorded training iterations; retained stage snapshots were
        # hashed above, and checkpoints are deliberately never deserialized here.
        training={}
        for folder in sorted({str(PurePosixPath(j['output']).relative_to(remote_out)) for j in plan['jobs'] if j['kind']=='train'}):
            lines=[json.loads(line) for line in (metadata/folder/'train.jsonl').read_text().splitlines()]
            target=max(j['target'] for j in plan['jobs'] if j['kind']=='train' and str(PurePosixPath(j['output']).relative_to(remote_out))==folder)
            assert [r['step'] for r in lines]==list(range(1,target+1))
            assert hashes[folder+'/manifest.json']==plan['manifest_sha256']
            assert all(math.isfinite(r['loss']) and math.isfinite(r['seconds']) for r in lines)
            training[folder]=dict(updates=target,loop_seconds=sum(r['seconds'] for r in lines),
                peak_allocated_mib=max(r['peak_vram_bytes'] for r in lines)/1024**2,
                mean_final100_loss=statistics.mean(r['loss'] for r in lines[-100:]))
        assert sum(v['updates'] for v in training.values())==56000
        # Every example carries clean | observed | output. Check the clean pixels
        # across every condition, and the observation pixels at matched noise.
        clean={};observations={};examples=0
        old_clean={}
        with zipfile.ZipFile('server_files/postmeeting03.zip') as old_z:
            ref=json.loads((previous/'received_metadata/evaluations/solver_euler_32/summary.json').read_text())
            for i,image in enumerate(ref['images']):
                name='postmeeting03/evaluations/solver_euler_32/examples/%04d_sigma_0.2_model.png'%i
                a=np.asarray(Image.open(BytesIO(old_z.read(name))).convert('RGB'))
                old_clean[image]=hashlib.sha256(a[:,:64].tobytes()).hexdigest()
        for job in plan['jobs']:
            if job['kind']!='evaluate':continue
            folder='evaluations/'+job['id'];selected=read(folder+'/example_selection.json')
            actual={n[len(prefix+folder+'/'):] for n in names if n.startswith(prefix+folder+'/examples/') and n.endswith('.png')}
            assert actual=={e['path'] for e in selected}
            variants={v['id']:v for v in job['spec']['variants']}
            for item in selected:
                a=np.asarray(Image.open(BytesIO(z.read(prefix+folder+'/'+item['path']))).convert('RGB'))
                assert a.shape==(64,192,3)
                image=item['image'];ch=hashlib.sha256(a[:,:64].tobytes()).hexdigest()
                assert ch==old_clean[image]
                assert clean.setdefault(image,ch)==ch
                key=(image,item['sigma'],variants[item['variant']].get('observation_seed',0))
                oh=hashlib.sha256(a[:,64:128].tobytes()).hexdigest()
                assert observations.setdefault(key,oh)==oh
                examples+=1
        print('All 48,800 rows, 331 aggregates and example references verified.',flush=True)

    # Explicit paired comparisons: never count training/noise repeats as new images.
    def effect(kind,left_name,right_name,left,right,**meta):
        effects.append(dict(kind=kind,left=left_name,right=right_name,**meta,results=compare(left,right)))
    for name,rows in tables.items():
        job=next(j for j in plan['jobs'] if j['id']==name);model=plan['models'][job['model']]
        if job['spec']['family']=='generation':
            for variant in sorted({r['variant'] for r in rows}):
                selected=selection(rows,variant)
                own=[dict(r,**{m:r['input_'+m] for m in ('psnr','dists','lpips')},
                          mse=10**(-float(r['input_psnr'])/10),raw_output_mse=None) for r in selected]
                effect('vs_input',name+':'+variant,'own_input',selected,own)
            if {'e8','e32'}.issubset({r['variant'] for r in rows}):effect('solver',name+':e8',name+':e32',selection(rows,'e8'),selection(rows,'e32'))
            for m,e in [('m4','e8'),('m16','e32')]:
                if any(r['variant']==m for r in rows):effect('matched_nfe',name+':'+m,name+':'+e,selection(rows,m),selection(rows,e))
        elif job['spec']['family']=='code_sensitivity':
            for variant in sorted({r['variant'] for r in rows}-{'float'}):
                effect('code_intervention',name+':'+variant,name+':float',selection(rows,variant),selection(rows,'float'))
    for label in ('baseline','observed','zero_mixture','observed_jitter01'):
        for seed in (2445,2446,2447):
            name_prefix='progress_' if seed==2445 else 'replication_'
            for early,later in ((200,2000),(2000,10000),(200,10000)):
                a=name_prefix+'%s_s%d_u%06d'%(label,seed,later);b=name_prefix+'%s_s%d_u%06d'%(label,seed,early)
                if a in tables and b in tables:effect('training_progress',a,b,selection(tables[a],'e32'),selection(tables[b],'e32'),training_seed=seed)
    def generation(label,seed):
        name=('progress_' if seed==2445 else 'replication_')+'%s_s%d_u010000'%(label,seed)
        return tables[name]
    for label in ('observed','zero_mixture','observed_jitter01'):
        for seed in ((2445,) if label=='observed_jitter01' else (2445,2446,2447)):
            for variant in ('e8','e32'):
                effect('model',label+':'+variant,'baseline:'+variant,selection(generation(label,seed),variant),selection(generation('baseline',seed),variant),training_seed=seed)
    dense=tables['dense_reference'];dense_images={r['image'] for r in dense}
    dense_references={}
    for variant in sorted({r['variant'] for r in dense}-{'rk4_1600'}):
        effect('numerical',variant,'rk4_1600',selection(dense,variant),selection(dense,'rk4_1600'))
    for variant in ('e8','e32','m4','m16'):
        selected=[r for r in selection(tables['progress_baseline_s2445_u010000'],variant) if r['image'] in dense_images and float(r['sigma']) in (.05,.2)]
        dense_references[variant]=selected
        effect('numerical_matched_subset',variant,'rk4_1600',selected,selection(dense,'rk4_1600'))
    # Training seed means/SDs are independent of image-bootstrap uncertainty.
    seed_summary=[]
    for item in report['training_seed_summary']:
        selected=[c for c in cases if c['family']=='generation' and not c['job'].startswith('noise_repeats_') and
                  c['label']==item['label'] and c['optimizer_updates']==item['optimizer_updates'] and c['variant']==item['variant'] and c['sigma']==item['sigma']]
        assert sorted(r['training_seed'] for r in selected)==sorted(item['training_seeds'])
        out={k:v for k,v in item.items() if k!='scores'};out['scores']={}
        for metric in ('psnr','dists','lpips'):
            values=[r[metric] for r in selected]
            avg=None if None in values else statistics.mean(values)
            sd=statistics.stdev(values) if len(values)>1 and None not in values else None
            expected=item['scores'][metric]
            assert (avg is None and expected['mean'] is None) or math.isclose(avg,expected['mean'],rel_tol=1e-12,abs_tol=1e-12)
            assert (sd is None and expected.get('seed_sd') is None) or math.isclose(sd,expected['seed_sd'],rel_tol=1e-10,abs_tol=1e-12)
            out['scores'][metric]=dict(mean=avg,seed_sd=sd)
        seed_summary.append(out)
    started=datetime.fromisoformat(status['started_utc']);ended=datetime.fromisoformat(status['updated_utc'])
    audit=dict(archive=str(args.zip),archive_sha256=file_digest(args.zip),entries=len(entries),files=len(hashes),
        expanded_bytes=sum(i.file_size for i in entries),crc_all_entries_valid=True,source_hashes_verified=True,
        source_files_matched_to_update=len(verified_source),planned_jobs_exactly_reproduced=True,
        completed_jobs=len(plan['jobs']),job_kinds=dict(Counter(j['kind'] for j in plan['jobs'])),
        metric_rows=sum(map(len,tables.values())),aggregate_cases=len(cases),unique_validation_images=200,reserved_test_used=False,
        checkpoint_hashes_verified=True,checkpoints_deserialized=False,prefix_replay_bit_exact_on_kth=True,
        training=training,training_updates=56000,wall_seconds=(ended-started).total_seconds(),
        test_count=76,test_skips=0,psnr_recomputed_from_recorded_mse_rows=48800,
        float_predictions_present=False,all_aggregate_means_and_sds_recomputed=True,
        example_panels_checked=examples,unique_example_images=len(clean),observation_groups_checked=len(observations),
        example_reference_matches_previous_campaign=True,gpu=gpu['gpu'])
    output=dict(audit=audit,cases=cases,comparisons=effects,training_seed_summary=seed_summary,
        bootstrap=dict(draws=5000,seed=2445,unit='image identity at fixed training model and noise',direction='left minus right'),
        limitations=['DISTS/LPIPS networks were not rerun locally; their recorded rows and aggregation were audited.',
            'PSNR was independently recomputed from recorded float MSE, not from full float predictions (not saved).',
            'Checkpoints were hashed, never deserialized locally; bit-exact prefix comparison is recorded KTH evidence.',
            'Three training seeds for baseline/observed/zero-mixture at 10k; jitter pilot and code diagnostics use one seed.',
            'Code diagnostics use 40 images and numerical diagnostics 20; no direct mean comparison to all 200 images.',
            'RK4-1600 is a finite reference, not a proven exact solution.','Validation selection only; final test remains reserved.'])
    (args.out/'analysis.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    (args.out/'file_hash_inventory.json').write_text(json.dumps(hashes,indent=2)+'\n')
    columns=sorted(set().union(*(c.keys() for c in cases)))
    with (args.out/'verified_cases.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(cases)
    print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__':main()
