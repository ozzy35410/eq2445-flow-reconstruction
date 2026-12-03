"""Verify and render the fixed-example supplement; imports no model framework."""
import argparse
from collections import Counter
import csv
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path,PurePosixPath
import stat
import zipfile
import numpy as np
from PIL import Image
from scripts.bundle_followup05_examples import FIXED_IMAGES,CODE_VARIANTS


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(supplement_path,original_path,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    base_hashes=json.loads(Path('artifacts/followup05_review/file_hash_inventory.json').read_text())
    metadata=Path('artifacts/followup05_review/received_metadata')
    numeric_audit=json.loads(Path('artifacts/followup05_review/analysis.json').read_text())['audit']
    assert digest(original_path)==numeric_audit['archive_sha256']
    assert digest(metadata/'plan.json')==base_hashes['plan.json'] and digest(metadata/'status.json')==base_hashes['status.json']
    plan=json.loads((metadata/'plan.json').read_text());jobs={j['id']:j for j in plan['jobs'] if j['kind']=='evaluate'}
    expected={};rows={}
    for job_id,job in jobs.items():
        folder=metadata/'evaluations'/job_id
        assert digest(folder/'per_image.csv')==base_hashes['evaluations/'+job_id+'/per_image.csv']
        with (folder/'per_image.csv').open() as f:
            rows[job_id]={(r['image'],float(r['sigma']),r['variant']):r for r in csv.DictReader(f)}
        for item in json.loads((folder/'example_selection.json').read_text()):
            if item['image'] not in FIXED_IMAGES or item['sigma'] not in (0.,.05,.2):continue
            if job['spec']['family']=='code_sensitivity' and item['variant'] not in CODE_VARIANTS:continue
            path='evaluations/'+job_id+'/'+item['path'];expected[path]=dict(item,job=job_id,model=job['model'],path=path)
    clean={};observed={};hashes={};quant_errors=[];frames={};coverage=Counter();overlap=0
    with zipfile.ZipFile(supplement_path) as z:
        entries=z.infolist();names=[i.filename for i in entries]
        assert len(names)==len(set(names)) and sum(i.file_size for i in entries)<30*1024**2
        for info in entries:
            path=PurePosixPath(info.filename)
            assert not path.is_absolute() and '..' not in path.parts and not stat.S_ISLNK(info.external_attr>>16)
            hashes[info.filename]=hashlib.sha256(z.read(info)).hexdigest()
        manifest=json.loads(z.read('bundle_manifest.json'));supplement=json.loads(z.read('supplement.json'))
        inventory={r['path']:r['sha256'] for r in manifest['files']}
        assert len(inventory)==len(manifest['files']) and set(names)==set(inventory)|{'supplement.json','bundle_manifest.json'}
        assert all(hashes[n]==h for n,h in inventory.items())
        assert supplement['plan_sha256']==hashes['plan.json']==base_hashes['plan.json']
        assert supplement['status_sha256']==hashes['status.json']==base_hashes['status.json']
        assert supplement['model_inference_rerun'] is False and not supplement['omitted']
        actual={e['path']:e for e in supplement['examples']}
        assert len(actual)==len(supplement['examples'])==supplement['requested']==len(expected)==268
        assert actual==expected and {n for n in names if n.endswith('.png')}==set(expected)
        for name in inventory:
            if name in base_hashes:assert hashes[name]==base_hashes[name]
        for name,item in actual.items():
            model=plan['models'][item['model']];size=model['image_size']
            frame=np.asarray(Image.open(BytesIO(z.read(name))).convert('RGB'));assert frame.shape==(size,3*size,3)
            source='source320' if model['dataset']=='source320' else 'original'
            key=(source,size,item['image']);ref=hashlib.sha256(frame[:,:size].tobytes()).hexdigest()
            assert clean.setdefault(key,ref)==ref
            obs_key=key+(item['sigma'],);obs=hashlib.sha256(frame[:,size:2*size].tobytes()).hexdigest()
            assert observed.setdefault(obs_key,obs)==obs
            row=rows[item['job']][(item['image'],item['sigma'],item['variant'])]
            target=frame[:,:size].astype(np.float64)/255
            for panel,metric in [(frame[:,size:2*size],'input_psnr'),(frame[:,2*size:],'psnr')]:
                png_rmse=float(np.mean((panel.astype(np.float64)/255-target)**2))**.5
                score=float(row[metric]);float_rmse=0. if score==math.inf else 10**(-score/20)
                difference=abs(png_rmse-float_rmse)
                assert difference<=1/(2*255)+2e-6,(name,metric,difference)
                quant_errors.append(difference)
            coverage[item['job']]+=1;frames[name]=frame
            if name in base_hashes:overlap+=1
    # Compare original-source clean pixels with the independently audited prior run.
    old_meta=Path('artifacts/postmeeting03_review/received_metadata/evaluations/solver_euler_32/summary.json')
    old_images=json.loads(old_meta.read_text())['images']
    with zipfile.ZipFile('server_files/postmeeting03.zip') as old:
        for image in FIXED_IMAGES:
            index=old_images.index(image)
            name='postmeeting03/evaluations/solver_euler_32/examples/%04d_sigma_0.2_model.png'%index
            rgb=np.asarray(Image.open(BytesIO(old.read(name))).convert('RGB'))
            assert clean[('original',64,image)]==hashlib.sha256(rgb[:,:64].tobytes()).hexdigest()
    assert set(coverage)==set(jobs) and len(jobs)==29
    original_pngs=sum(n.endswith('.png') for n in base_hashes)
    result=dict(archive=str(supplement_path),archive_sha256=digest(supplement_path),original_results_archive_sha256=numeric_audit['archive_sha256'],files=len(hashes),
        crc_sha_all_files_verified=True,same_plan_and_status_as_numerical_results=True,
        selected_examples=len(frames),selected_jobs=len(coverage),omitted_selected_examples=0,
        original_bundle_png_overlap=overlap,combined_unique_pngs=original_pngs+len(frames)-overlap,
        sizes=dict(Counter(plan['models'][e['model']]['image_size'] for e in actual.values())),
        job_coverage=dict(sorted(coverage.items())),clean_reference_groups=len(clean),observation_groups=len(observed),
        original_source_references_match_previous_campaign=True,
        png_float_rmse_checks=len(quant_errors),maximum_png_float_rmse_difference=max(quant_errors),
        permitted_rmse_difference=1/(2*255)+2e-6,
        metric_interpretation='RMSE agrees within display quantization; float CSV scores remain authoritative, particularly for high-PSNR roundtrips.',
        model_inference_rerun=False,numerical_results_changed=False)
    (out/'examples_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    (out/'examples_hash_inventory.json').write_text(json.dumps(hashes,indent=2)+'\n')
    return result,frames,actual,plan


def render(frames,entries,plan,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    metadata=Path('artifacts/followup05_review/received_metadata');selection=[];row_cache={}
    fixed=sorted(FIXED_IMAGES)
    def scores(job,image,sigma,variant):
        if job not in row_cache:
            with (metadata/'evaluations'/job/'per_image.csv').open() as f:row_cache[job]=list(csv.DictReader(f))
        return next(r for r in row_cache[job] if r['image']==image and float(r['sigma'])==sigma and r['variant']==variant)
    def panel(job,image,sigma,variant):
        name=next(n for n,e in entries.items() if e['job']==job and e['image']==image and e['sigma']==sigma and e['variant']==variant)
        selection.append(dict(source='followup05_examples.zip',**entries[name]));return frames[name]
    old=zipfile.ZipFile('server_files/followup04.zip');old_hashes=json.loads(Path('artifacts/followup04_review/file_hash_inventory.json').read_text())
    def archived(job,image,sigma,variant):
        folder='evaluations/'+job+'/'
        items=json.loads(old.read('followup04/'+folder+'example_selection.json'))
        entry=next(e for e in items if e['image']==image and e['sigma']==sigma and e['variant']==variant)
        name=folder+entry['path'];payload=old.read('followup04/'+name);assert hashlib.sha256(payload).hexdigest()==old_hashes[name]
        selection.append(dict(source='followup04.zip',job=job,**entry))
        return np.asarray(Image.open(BytesIO(payload)).convert('RGB'))
    def draw(ax,image,title=None,score=None):
        ax.imshow(image,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values():spine.set_visible(False)
        if title:ax.set_title(title,fontsize=10)
        if score:ax.set_xlabel('PSNR %.2f dB | LPIPS %.4f'%(float(score['psnr']),float(score['lpips'])),fontsize=8)
    def save(fig,name):
        for ext in ('png','pdf'):fig.savefig(out/(name+'.'+ext),bbox_inches='tight')
        plt.close(fig)
    for sigma,label in [(.2,'denoising_examples'),(.05,'low_noise_comparison')]:
        fig,axes=plt.subplots(2,5,figsize=(13,6.8))
        job='eval_direct_original_64_s2445_u010000'
        for row,image in enumerate(fixed):
            direct=panel(job,image,sigma,'direct')
            fm=archived('progress_baseline_s2445_u010000',image,sigma,'e8')
            jitter=archived('progress_observed_jitter01_s2445_u010000',image,sigma,'e8')
            assert np.array_equal(direct[:,:128],fm[:,:128]) and np.array_equal(direct[:,:128],jitter[:,:128])
            views=[direct[:,:64],direct[:,64:128],fm[:,128:],jitter[:,128:],direct[:,128:]]
            score_rows=[None,None,scores('reuse_progress_baseline_s2445_u010000',image,sigma,'e8'),
                scores('reuse_progress_observed_jitter01_s2445_u010000',image,sigma,'e8'),scores(job,image,sigma,'direct')]
            for col,v in enumerate(views):draw(axes[row,col],v,['Reference','Observed','FM z / Euler 8','FM y+0.1z / Euler 8','Direct / 1 call'][col] if row==0 else None,score_rows[col])
        fig.suptitle('Fixed examples at sigma %g: 10k updates, 2k training images, 64x64, seed 2445'%sigma)
        fig.subplots_adjust(left=.015,right=.995,bottom=.09,top=.90,wspace=.05,hspace=.25)
        fig.text(.5,.015,'Same images and observations; native pixels enlarged. Labels use float CSV scores. Two representatives do not replace the full 200-image evaluation.',ha='center',fontsize=8)
        save(fig,label)
    fig,axes=plt.subplots(2,4,figsize=(13,8.2))
    for row,image in enumerate(fixed):
        early_job='eval_baseline_source320_256_s2445_u000200';late_job='eval_baseline_source320_256_s2445_u002000'
        early=panel(early_job,image,.2,'e8');late=panel(late_job,image,.2,'e8')
        assert np.array_equal(early[:,:512],late[:,:512])
        for col,v in enumerate([early[:,:256],early[:,256:512],early[:,512:],late[:,512:]]):
            score=None if col<2 else scores(early_job if col==2 else late_job,image,.2,'e8')
            draw(axes[row,col],v,['Reference 256','Observed','200 updates','2,000 updates'][col] if row==0 else None,score)
    fig.suptitle('Native-256 FM pilot: sigma .2, Euler 8, common 320-pixel source, seed 2445')
    fig.subplots_adjust(left=.015,right=.995,bottom=.08,top=.90,wspace=.05,hspace=.25)
    fig.text(.5,.015,'Same fixed photo identities as the meeting deck. This is a one-seed 2k-update pilot; the direct denoiser was not trained at 256.',ha='center',fontsize=9)
    save(fig,'native256_examples')
    fig,axes=plt.subplots(2,5,figsize=(13,6.8))
    for row,image in enumerate(fixed):
        observed=archived('code_observed',image,.2,'q8_r6')
        jitter0=archived('code_observed_jitter01',image,.2,'q8_r6')
        job1='eval_observed_jitter01_original_64_s2446_u010000_code';job2='eval_observed_jitter01_original_64_s2447_u010000_code'
        j1=panel(job1,image,.2,'q8_r6');j2=panel(job2,image,.2,'q8_r6')
        assert np.array_equal(observed[:,:128],jitter0[:,:128]) and np.array_equal(observed[:,:128],j1[:,:128]) and np.array_equal(observed[:,:128],j2[:,:128])
        ss=[None,scores('reuse_code_observed',image,.2,'q8_r6'),scores('reuse_code_observed_jitter01',image,.2,'q8_r6'),scores(job1,image,.2,'q8_r6'),scores(job2,image,.2,'q8_r6')]
        for col,v in enumerate([observed[:,:64],observed[:,128:],jitter0[:,128:],j1[:,128:],j2[:,128:]]):
            draw(axes[row,col],v,['Reference','y code / seed 2445','y+0.1z / seed 2445','y+0.1z / seed 2446','y+0.1z / seed 2447'][col] if row==0 else None,ss[col])
    fig.suptitle('Analysis/synthesis: fixed +/-6 8-bit code, midpoint 100 each direction, sigma .2')
    fig.subplots_adjust(left=.015,right=.995,bottom=.09,top=.90,wspace=.05,hspace=.25)
    fig.text(.5,.015,'Encoder sees the clean original; conditional decoder also needs y. These are roundtrip results. Native 64x64 pixels enlarged.',ha='center',fontsize=9)
    save(fig,'code_examples_three_seeds');old.close()
    (out.parent/'visual_supplement_selection.json').write_text(json.dumps(selection,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--zip',type=Path,default=Path('server_files/followup05_examples.zip'))
    p.add_argument('--out',type=Path,default=Path('artifacts/followup05_review'))
    p.add_argument('--figures',type=Path,default=Path('reports/followup05/figures'));a=p.parse_args()
    result,frames,entries,plan=audit(a.zip,Path('server_files/followup05_results.zip'),a.out)
    render(frames,entries,plan,a.figures)
    print(json.dumps({k:v for k,v in result.items() if k!='job_coverage'},indent=2))


if __name__=='__main__':main()
