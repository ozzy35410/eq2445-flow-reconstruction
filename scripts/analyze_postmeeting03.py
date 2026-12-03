"""Audit the received campaign ZIP and recompute results without loading weights.

Archived Python files are read/hashed, never imported. Checkpoints are hashed,
never deserialized. Numerical caches are loaded with allow_pickle=False.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import BytesIO, StringIO
import json
import math
from pathlib import Path, PurePosixPath
import re
import stat
import statistics
import zipfile

import numpy as np
from PIL import Image


def digest_file(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):value.update(block)
    return value.hexdigest()


def key(row, include_label=True):
    result=(row['image'],float(row['sigma']),int(row['observation_seed']),int(row['latent_seed']),row['distortion'])
    return result+(float(row['model_sigma']),) if include_label else result


def compare(left,right,draws=5000,include_label=True):
    a={key(r,include_label):r for r in left};b={key(r,include_label):r for r in right}
    assert len(a)==len(left) and len(b)==len(right),'Duplicated observation condition'
    common=sorted(set(a)&set(b));result=[]
    for sigma in sorted({k[1] for k in common}):
        selected=[k for k in common if k[1]==sigma]
        for metric in ('psnr','dists','lpips','mse','raw_output_mse'):
            av=np.array([float(a[k][metric]) for k in selected]);bv=np.array([float(b[k][metric]) for k in selected])
            item=dict(sigma=sigma,metric=metric,n=len(selected))
            if not (np.isfinite(av).all() and np.isfinite(bv).all()):
                item['note']='Infinite identity PSNR: do not subtract; use MSE.'
            else:
                delta=av-bv
                rng=np.random.RandomState(2445)
                boot=rng.choice(delta,size=(draws,len(delta)),replace=True).mean(axis=1)
                item.update(delta=float(delta.mean()),median=float(np.median(delta)),
                            ci95=list(map(float,np.percentile(boot,[2.5,97.5]))),
                            improved=int(np.sum(delta>0 if metric=='psnr' else delta<0)),
                            equal=int(np.sum(delta==0)))
            result.append(item)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip',type=Path,default=Path('server_files/postmeeting03.zip'))
    parser.add_argument('--out',type=Path,default=Path('artifacts/postmeeting03_review'))
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    prefix='postmeeting03/'
    hashes={};summaries={};tables={};audit={};csv_cases=[]
    with zipfile.ZipFile(args.zip) as archive:
        entries=archive.infolist();names=[i.filename for i in entries]
        assert len(names)==len(set(names)),'Duplicate ZIP paths'
        for item in entries:
            path=PurePosixPath(item.filename)
            assert not path.is_absolute() and '..' not in path.parts and item.filename.startswith(prefix)
            assert not stat.S_ISLNK(item.external_attr>>16),'Unexpected symlink'
        plan=json.loads(archive.read(prefix+'plan.json'))
        status=json.loads(archive.read(prefix+'campaign_status.json'))
        received_report=json.loads(archive.read(prefix+'report.json'))
        assert status['state']=='completed' and len(plan['jobs'])==51
        assert set(status['jobs'])=={j['id'] for j in plan['jobs']}
        assert all(j['state']=='completed' for j in status['jobs'].values())
        audit.update(archive=str(args.zip),entries=len(entries),expanded_bytes=sum(i.file_size for i in entries),
                     jobs=51,evaluation_jobs=45,training_jobs=6,validation_identities=len(plan['validation_images']))
        assert len(set(plan['validation_images']))==200
        assert plan['research_source_sha256']=='5f25d78e64af014a57419d2dcf9d5ee5204a0fa77277c983a757b064587f7e13'
        metadata=args.out/'received_metadata'
        for number,item in enumerate(entries,1):
            digest=hashlib.sha256()
            rel=PurePosixPath(item.filename).relative_to('postmeeting03')
            cache_match=re.fullmatch(r'evaluations/([^/]+)/outputs_float32\.npy',str(rel))
            save=rel.suffix in ('.json','.csv','.jsonl','.log') or cache_match
            target=(args.out/'cache'/(cache_match[1]+'.npy')) if cache_match else metadata/str(rel)
            if save:target.parent.mkdir(parents=True,exist_ok=True)
            output=target.open('wb') if save else None
            try:
                with archive.open(item) as stream:
                    for block in iter(lambda:stream.read(1024**2),b''):
                        digest.update(block)
                        if output:output.write(block)
            finally:
                if output:output.close()
            hashes[str(rel)]=digest.hexdigest()
            if number%2500==0:print('CRC/SHA verified %d/%d archive entries'%(number,len(entries)),flush=True)
        audit['zip_crc_all_entries_valid']=True
        audit['sha256']=digest_file(args.zip)
        for folders,expected in [(('eq2445',),'37c9a2e009b99f9f50a7291858d99fca2369f1e2b5ee68f9449d2bb27ba396c1'),
                                  (('eq2445','research'),plan['research_source_sha256'])]:
            digest=hashlib.sha256()
            for folder in folders:
                files=sorted(n for n in names if n.startswith(prefix+'source/'+folder+'/') and n.endswith('.py'))
                for name in files:
                    label=PurePosixPath(name).name
                    if len(folders)>1:label=folder+'/'+label
                    digest.update(label.encode());digest.update(archive.read(name))
            assert digest.hexdigest()==expected,(folders,digest.hexdigest())
        audit['source_fingerprints_verified']=True
        changed_control_sources=[]
        for name in names:
            if name.startswith(prefix+'source/') and name.endswith(('.py','.sh')):
                rel=name[len(prefix+'source/'):]
                local=Path(rel)
                same=local.is_file() and hashlib.sha256(archive.read(name)).hexdigest()==digest_file(local)
                if not same:
                    if rel.startswith(('eq2445/','research/')):raise ValueError('Frozen model implementation changed: '+rel)
                    changed_control_sources.append(rel)
        audit['received_source_matches_local']=not changed_control_sources
        audit['control_sources_updated_since_recording']=changed_control_sources
        remote_root=str(PurePosixPath(plan['jobs'][0]['output']).parent.parent)
        def local_name(remote):
            return str(PurePosixPath(remote).relative_to(remote_root))
        for job in plan['jobs']:
            outputs=status['jobs'][job['id']]['outputs']
            if job['kind']=='train':
                assert hashes[local_name(job['checkpoint'])]==outputs['checkpoint_sha256']
                continue
            folder='evaluations/'+job['id']
            assert hashes[folder+'/summary.json']==outputs['summary_sha256']
            assert hashes[folder+'/per_image.csv']==outputs['csv_sha256']
            m=json.loads((metadata/folder/'summary.json').read_text())
            rows=list(csv.DictReader((metadata/folder/'per_image.csv').open()))
            assert m['case']==job['case'] and m['split']=='val' and m['image_size']==64
            assert m['manifest_sha256']==plan['manifest_sha256'] and m['research_source_sha256']==plan['research_source_sha256']
            assert m['metrics']=='psnr_dists_lpips_alex' and m['tf32_enabled'] is False
            assert len(m['images'])==job['case']['limit'] and len(set(m['images']))==len(m['images'])
            assert set(m['images']).issubset(plan['validation_images'])
            if str(job['checkpoint']).startswith(remote_root+'/'):
                expected_checkpoint=hashes[local_name(job['checkpoint'])]
                expected_step=int(PurePosixPath(job['checkpoint']).stem.split('_')[-1])
            else:
                short=job['id']=='short_low_noise'
                expected_checkpoint=plan['short_checkpoint_sha256'] if short else plan['long_checkpoint_sha256']
                expected_step=2000 if short else 10000
            assert m['checkpoint_sha256']==expected_checkpoint and m['checkpoint_step']==expected_step
            if job['case'].get('keep_float'):
                assert hashes[folder+'/outputs_float32.npy']==outputs['outputs_float32_sha256']==m['outputs_float32_sha256']
            assert len({key(r) for r in rows})==len(rows)
            distortions={r['distortion'] for r in rows}
            assert len(distortions)==(13 if job['case']['family']=='calibration' else 1)
            expected={(image,float(sigma),dist) for image in m['images'] for sigma in job['case']['sigmas'] for dist in distortions}
            assert {(r['image'],float(r['sigma']),r['distortion']) for r in rows}==expected
            expected_nfe=0 if job['case']['family']=='calibration' else job['case']['steps']*(1 if job['case']['method']=='euler' else 2)
            for row in rows:
                assert row['method']==job['case']['method'] and int(row['steps'])==job['case']['steps']
                assert int(row['nfe_decode'])==expected_nfe
                assert int(row['nfe_encode'])==(expected_nfe if job['case']['family']=='roundtrip' else 0)
                assert int(row['nfe_total'])==int(row['nfe_encode'])+int(row['nfe_decode'])
                assert int(row['latent_seed'])==int(row['observation_seed'])==0
                for metric in ('dists','lpips','mse','raw_output_mse','input_dists','input_lpips'):
                    assert math.isfinite(float(row[metric]))
            for item in m['results']:
                selected=[r for r in rows if float(r['sigma'])==item['sigma'] and r['distortion']==item['distortion']]
                assert len(selected)==item['images']
                flat=dict(job=job['id'],sigma=item['sigma'],distortion=item['distortion'],n=len(selected),
                          family=job['case']['family'],mode=m['mode'],checkpoint_step=m['checkpoint_step'],
                          precision=job['case']['precision'],method=job['case']['method'],steps=job['case']['steps'])
                for column,stats in item['scores'].items():
                    values=[float(r[column]) for r in selected if r.get(column)]
                    assert values
                    if any(not math.isfinite(v) for v in values):
                        assert column in ('psnr','input_psnr') and stats['mean'] is None
                        assert sum(v==math.inf for v in values)==stats['positive_infinity_count']
                        flat[column]=None
                    else:
                        actual=statistics.mean(values)
                        assert math.isclose(actual,stats['mean'],rel_tol=1e-10,abs_tol=1e-10),(job['id'],column,actual,stats['mean'])
                        sd=statistics.stdev(values) if len(values)>1 else 0.
                        assert math.isclose(sd,stats['std'],rel_tol=1e-9,abs_tol=1e-10)
                        flat[column]=actual
                csv_cases.append(flat)
            summaries[job['id']]=m;tables[job['id']]=rows
        audit['completed_output_hashes_verified']=True
        audit['all_aggregate_means_and_sds_recomputed']=True
        audit['per_image_rows']=sum(map(len,tables.values()))
        assert audit['per_image_rows']==15120
        logs={}
        for label in ('observed','zero_mixture','unconditional'):
            manifest=metadata/'training'/label/'manifest.json'
            assert digest_file(manifest)==plan['manifest_sha256']
            data=json.loads(manifest.read_text())
            assert {r['path'] for r in data['images'] if r['split']=='val'}==set(plan['validation_images'])
            records=[json.loads(line) for line in (metadata/'training'/label/'train.jsonl').read_text().splitlines()]
            steps=[r['step'] for r in records]
            assert steps==list(range(1,10001))
            logs[label]=dict(updates=len(steps),loop_seconds=sum(r['seconds'] for r in records),
                             peak_allocated_mib=max(r['peak_vram_bytes'] for r in records)/1024**2,
                             mean_last100_loss=statistics.mean(r['loss'] for r in records[-100:]))
        audit['training']=logs
        console=(metadata/'console.log').read_text()
        tests=re.findall(r'Ran (\d+) tests in ([0-9.]+)s\s+([^\n]+)',console)
        audit['recorded_runtime_test_runs']=tests
        audit['new_research_tests_seen_in_log']='test_research.' in console
        audit['test_coverage_gap']='Log contains 38 legacy tests, not the 57 expected tests; new research runtime tests were not observed.' if not audit['new_research_tests_seen_in_log'] else None
        (args.out/'file_hash_inventory.json').write_text(json.dumps(hashes,indent=2)+'\n')
        print('Metadata, source and all 15120 rows verified.',flush=True)

        # Independently reconstruct float targets from their recorded clean PNGs.
        clean={};clean_bytes={}
        reference=summaries['solver_euler_32']
        for index,image in enumerate(reference['images']):
            path=prefix+'evaluations/solver_euler_32/examples/%04d_sigma_0.2_model.png'%index
            panel=np.asarray(Image.open(BytesIO(archive.read(path))).convert('RGB'))
            assert panel.shape==(64,192,3)
            raw=panel[:,:64].copy();clean_bytes[image]=raw.tobytes()
            clean[image]=(raw.astype(np.float32)/np.float32(127.5)-np.float32(1)).transpose(2,0,1)
        pngs=0
        for name in names:
            match=re.fullmatch(prefix+r'evaluations/([^/]+)/examples/(\d+)_sigma_.+\.png',name)
            if not match:continue
            job,index=match[1],int(match[2]);image=summaries[job]['images'][index]
            panel=np.asarray(Image.open(BytesIO(archive.read(name))).convert('RGB'))
            assert panel.shape==(64,192,3) and panel[:,:64].tobytes()==clean_bytes[image]
            pngs+=1
        audit['reference_pngs_verified']=pngs
        audit['original_jpeg_bytes_available']=False
        numerical=[];float_verifications=0;max_psnr_delta=0.;max_raw_delta=0.
        arrays={}
        for name,m in summaries.items():
            if not m['case'].get('keep_float'):continue
            values=np.load(args.out/'cache'/(name+'.npy'),mmap_mode='r',allow_pickle=False)
            assert values.dtype==np.float32 and values.shape==(len(tables[name]),3,64,64)
            arrays[name]=values
            for i,row in enumerate(tables[name]):
                original=clean[row['image']]
                t01=(original+np.float32(1))/np.float32(2)
                p01=(values[i].clip(-1,1)+np.float32(1))/np.float32(2)
                error=np.mean((t01.astype(np.float64)-p01.astype(np.float64))**2)
                score=-10*math.log10(float(error))
                delta=abs(score-float(row['psnr']));max_psnr_delta=max(max_psnr_delta,delta)
                assert delta<1e-8,(name,row['image'],delta)
                raw=float(np.mean((original-values[i]).astype(np.float64)**2))
                delta=abs(raw-float(row['raw_output_mse']));max_raw_delta=max(max_raw_delta,delta)
                assert delta<1e-10
                float_verifications+=1
        ref=arrays['solver_euler_400'];ref_rows=tables['solver_euler_400']
        ref_index={key(r):i for i,r in enumerate(ref_rows)}
        for name,array in arrays.items():
            if name=='solver_euler_400':continue
            groups=defaultdict(list)
            for i,row in enumerate(tables[name]):
                k=key(row)
                if k in ref_index:
                    groups[float(row['sigma'])].append(float(np.mean((array[i].astype(np.float64)-ref[ref_index[k]])**2)))
            for sigma,values in groups.items():
                value=statistics.mean(values)
                received=next(r['raw_state_mse'] for r in received_report['numerical_consistency'] if r['job']==name and r['sigma']==sigma)
                assert math.isclose(value,received,abs_tol=1e-14)
                numerical.append(dict(job=name,sigma=sigma,reference='solver_euler_400',raw_state_mse=value))
        audit.update(float_rows_recomputed=float_verifications,max_float_psnr_discrepancy=max_psnr_delta,
                     max_float_raw_mse_discrepancy=max_raw_delta,numerical_consistency_recomputed=True)
        pairs=[('solver_euler_8','solver_euler_32'),('solver_euler_200','solver_euler_32'),
               ('solver_euler_400','solver_euler_8'),('solver_midpoint_4','solver_euler_8'),
               ('solver_midpoint_16','solver_euler_32'),('solver_midpoint_100','solver_euler_200'),
               ('solver_midpoint_200','solver_euler_400'),('short_low_noise','solver_euler_32'),
               ('observed_10000_noise','solver_euler_32'),('zero_mixture_10000_noise','solver_euler_32'),
               ('observed_10000_noise','clean_sigma0'),('zero_mixture_10000_noise','clean_sigma0'),
               ('warm_start_diagnostic','solver_euler_32'),('blank_condition_diagnostic','solver_euler_32')]
        for label in ('observed','zero_mixture'):
            pairs.append((label+'_10000_noise',label+'_2000_noise'))
        for bits in (8,12,16):
            pairs.extend([('weight_%dbit'%bits,'solver_euler_32'),('code_%dbit'%bits,'roundtrip_midpoint_100')])
        for label in ('observed','zero_mixture','unconditional'):
            pairs.append((label+'_code8',label+'_10000_roundtrip'))
        for method,count in [('euler',8),('euler',32),('euler',200),('midpoint',100)]:
            pairs.append(('bf16_%s_%d'%(method,count),'solver_%s_%d'%(method,count)))
        effects=[dict(left=a,right=b,results=compare(tables[a],tables[b])) for a,b in pairs]
        effects.append(dict(left='clean_label005',right='clean_sigma0',changed_factor='model_sigma label',
                            results=compare(tables['clean_label005'],tables['clean_sigma0'],include_label=False)))
        for name in ['solver_euler_8','solver_euler_32','short_low_noise','observed_10000_noise','zero_mixture_10000_noise']:
            baseline=[dict(r,**{metric:r['input_'+metric] for metric in ('psnr','dists','lpips')},mse='0',raw_output_mse='0') for r in tables[name]]
            result=[r for r in compare(tables[name],baseline) if r['metric'] in ('psnr','dists','lpips')]
            effects.append(dict(left=name,right='its_observed_input',results=result))
        output=dict(audit=audit,cases=csv_cases,comparisons=effects,numerical_consistency=numerical,
                    bootstrap=dict(draws=5000,seed=2445,unit='image identity, fixed model and observation/latent',direction='left minus right'),
                    limitations=['One training seed for new paths.','Finite Euler-400 reference is not an exact ODE solution.',
                                 'DISTS/LPIPS are recomputed from CSV aggregation, not rerun locally; PyTorch is unavailable.',
                                 'Original photo bytes are not present. Clean PNG consistency and all float-cache PSNRs were verified.',
                                 'Archived checkpoints are hashed, never deserialized.','Metric calibration uses 40 images; model evaluations use 200.'])
        (args.out/'analysis.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
        columns=sorted(set().union(*(row.keys() for row in csv_cases)))
        with (args.out/'verified_cases.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(csv_cases)
        print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__':main()
