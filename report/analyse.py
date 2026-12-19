"""Recompute every number in the final report from the result archives of the release, without loading checkpoints.

    python report/analyse.py

Reads server_files/ (see "Result archives" in docs/DETAILS.md) and writes report/numbers/. Needs Python 3.8+ and NumPy.
It also checks the archives: split sizes, file hashes, per-image means against the stored summaries.
"""
import csv
import hashlib
import io
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DATA = HERE / 'numbers'
DATA.mkdir(exist_ok=True)
SERVER = BASE/'server_files'
MANIFEST = SERVER/'final01_results/final01/datasets/full/manifest.json'
V = SERVER/'final02_results/final02'
T = SERVER/'final03_results/final03'
PROTOCOL = BASE/'docs/FINAL03_TEST_PROTOCOL.md'
RZ = SERVER/'recon01_results.zip'
JZ = SERVER/'d5_256px_results.zip'
PZ = SERVER/'pilots64_results.zip'
SEEDS = (2445,2446,2447)
S = (0.,.05,.1,.2,.3,.4)
SC = ('psnr','dists','lpips')
report = {}
def js(f):
    return json.loads(f.read_text())
def digest(f):
    h = hashlib.sha256()
    with f.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()
def write(f, rows):
    with (DATA/f).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader()
        w.writerows(rows)
def read(f):
    with f.open(newline='') as in_file:
        return list(csv.DictReader(in_file))
def avg(rows,key):
    return float(np.mean([float(r[key]) for r in rows]))
def vals(rows,key):
    return np.array([float(r[key]) for r in rows])
def keyed(rows,key):
    a=sorted(rows,key=lambda r:r['image'])
    assert len(set(r['image'] for r in a)) == len(a)
    return vals(a,key)
def interval(d):
    # Same percentile bootstrap and ordering of image paths as the frozen analysis.
    rng=np.random.default_rng(0)
    ind=rng.integers(0,len(d),size=(4000,len(d)))
    q=np.percentile(d[ind].mean(axis=-1),[2.5,97.5])
    return float(d.mean()), float(q[0]), float(q[1])
def group(rows,func):
    out=defaultdict(list)
    for r in rows: out[func(r)].append(r)
    return out
def compare(a,b,tol=2e-10):
    assert math.isclose(a,b,abs_tol=tol,rel_tol=tol), (a,b)
def psnr(mse):
    return -10*math.log10(mse) if mse else math.inf
def mean_p(rows):
    return float(np.mean([psnr(float(r['mse01_clipped'])) for r in rows]))
def srank(x,y):
    # No ties in these data.
    assert len(set(x))==len(x)==len(set(y))
    return float(np.corrcoef(np.argsort(np.argsort(x)),np.argsort(np.argsort(y)))[0,1])

def checks():
    manifest=js(MANIFEST)
    records=manifest['images']
    counts=Counter(r['split'] for r in records)
    assert counts=={'train':12994,'val':200,'test':200}
    assert len({r['path'] for r in records})==len({r['pixel_sha256'] for r in records})==len(records)
    groups=defaultdict(set)
    for r in records: groups[r['group']].add(r['split'])
    assert all(len(splits)==1 for splits in groups.values())
    plan=js(T/'plan.json')
    assert plan['full_manifest_sha256']==digest(MANIFEST)
    assert plan['protocol_document_sha256']==digest(PROTOCOL)
    for what in ('plan','status'):
        assert plan['final02_'+what+'_sha256']==digest(V/(what+'.json'))
    images={k:{r['path'] for r in records if r['split']==k} for k in counts}
    assert images['test']==set(plan['test_images'])
    source_folders=Counter((r['split'],r['path'].split('/')[0]) for r in records)
    job_hours={}
    for root in (V,T):
        status=js(root/'status.json')
        assert status['state']=='completed'
        jobs=status['jobs']
        for job,j in jobs.items():
            assert j['state']=='completed'
            for f,h in j['outputs'].items():
                if f in ('per_image.csv','summary.json','field_loss.csv','train.jsonl'):
                    assert digest(root/'jobs'/job/f)==h
        job_hours[root.name]=sum(v['seconds'] for v in jobs.values())/3600
    report['audit']=dict(hashes={str(f.relative_to(BASE)):digest(f) for f in (PROTOCOL,MANIFEST,V/'plan.json',T/'plan.json',T/'status.json',RZ,JZ,PZ)},counts=dict(counts), source_folders={str(k):v for k,v in source_folders.items()}, job_hours=job_hours)
    tr=[]
    for f in sorted((V/'jobs').glob('train_*/summary.json')):
        r=js(f)
        assert r['updates']==30000 and r['bf16']
        tr.append(dict(model=r['model']['id'],updates=r['updates'],parameters=r['parameters'],size=r['model']['image_size'],training_images=r['training_images'],hours=r['training_hours'],peak_GB=r['peak_vram_bytes']/1e9,seconds_per_update=r['median_seconds_per_update']))
    write('training.csv',tr)
    report['training']={'total_hours':sum(r['hours'] for r in tr),'epochs':30000*32/12994}
    for size in (128,256):
        a=[r for r in tr if r['size']==size and r['training_images']==12994 and r['parameters']>7000000 and 'm2_' not in r['model']]
        assert len(a)==(9 if size==128 else 3)
        report['training'][size] = {k:[min(v[k] for v in a), max(v[k] for v in a)] for k in ('hours','peak_GB','parameters','seconds_per_update')}
    return images, plan

def get_measured(p, split, images, plan=None):
    info=js(p/'summary.json')
    man = MANIFEST
    if '_d2k_' in p.name:
        man=V/'datasets/d2k/manifest.json'
        rec=js(man)['images']
        train={r['path'] for r in rec if r['split']=='train'}
        assert len(train)==2000 and train < images['train']
        assert all({r['path'] for r in rec if r['split']==k}==images[k] for k in ('val','test'))
    assert info['split']==split and info['manifest_sha256']==digest(man)
    if plan:
        assert info['protocol_document_sha256']==digest(PROTOCOL)
        assert info['checkpoint_sha256']==plan['models'][info['spec']['model']]['checkpoint_sha256']
        assert info['optimizer_updates']==30000 and info['weights']=='ema' and info['fp32'] and not info['tf32']
    rows=read(p/'per_image.csv')
    g=group(rows,lambda r:(r['variant'],float(r['sigma'])))
    assert len(g)==len(info['results'])
    for s in info['results']:
        key=s['variant'],s['sigma']
        part=g[key]
        assert len(part)==len(images[split])==s['n_images']==200 and {r['image'] for r in part}==images[split]
        for metric in SC+('mse','raw_mse','mean_individual_mse','mean_image_mse','sample_variation','solver_mse_to_reference'):
            if metric in s['scores']:
                value=s['scores'][metric]['mean']
                if value is not None: compare(avg(part,metric),value)
        for r in part:
            compare(psnr(float(r['mse'])),float(r['psnr']))
            if r.get('identity_residual'): assert abs(float(r['identity_residual']))<1e-12
    return g,info

def test(images,plan):
    cells, full, ct, nrows = {},[],[],0
    for model,d in plan['models'].items():
        met,info=get_measured(T/'jobs'/('test_'+model),'test',images,plan)
        assert set(info['images'])==images['test']
        v,vi=get_measured(V/'jobs'/('eval_'+model+'_ema'),'val',images)
        assert vi['checkpoint_sha256']==info['checkpoint_sha256']
        assert set(met)==set(v)
        m=d['method']; size=d['image_size'];seed=d['seed']
        for (variant,sigma),r in met.items():
            nrows+=len(r)
            calls={int(x['nfe_total']) for x in r}
            assert len(calls)==1
            cases=(('test',r),('val',v[variant,sigma]))
            for split,rows in cases:
                row=dict(split=split,method=m,variant=variant,size=size,seed=seed,sigma=sigma,nfe=calls.pop() if split=='test' else int(rows[0]['nfe_total']))
                for metric in SC+('raw_mse','mse','input_psnr','input_lpips','input_dists'):
                    a=keyed(rows,metric)
                    cells[split,m,variant,size,seed,sigma,metric]=a
                    row[metric]=float(a.mean())
                    if metric.startswith('input_'):
                        old=cells.setdefault((split,'in','obs',size,seed,sigma,metric[6:]),a)
                        assert np.allclose(old,a,atol=1e-7)
                full.append(row)
    report['audit'].update(test_rows=nrows,test_jobs=len(plan['models']))
    write('all_scores.csv',full)
    def cell(m,v,sg,metric='psnr',split='test',size=128,seeds=SEEDS):
        a=[cells[split,m,v,size,i,sg,metric].mean() for i in seeds]
        return [float(np.mean(a)),float(np.std(a,ddof=1)) if len(a)>1 and np.all(np.isfinite(a)) else None]
    core=[('in','obs'),('m3','direct'),('m1','e2_mean8'),('m2j','e2_mean8'),('m1','e1_mean1'),('m2j','e1_mean1'),('m2j','z0_e2'),('m1','e32_mean1'),('m2j','e32_mean1')]
    scores=[]
    for m,v in core+[(m,'e%d_mean1'%n) for m in ['m1','m2j'] for n in (2,4,8)]:
        for sg in S:
            row=dict(model=m,variant=v,sigma=sg)
            for metric in SC:
                row[metric],row[metric+'_sd']=cell(m,v,sg,metric)
                row[metric+'_val']=cell(m,v,sg,metric,split='val')[0]
            scores.append(row)
    write('core.csv',scores)
    for no,c in enumerate(plan['contrasts']+[dict(a=['m2j','e2_mean8'],b=['m1','e2_mean8'],metric='psnr')],1):
        m,v=c['b'];ma,va=c['a']; metric=c['metric']
        for sg in S if no<5 else (0.,):
            for seed in SEEDS:
                def diff(split):
                    return cells[split,m,v,128,seed,sg,metric]-cells[split,ma,va,128,seed,sg,metric]
                d=diff('test')
                mu,lo,hi=interval(d)
                ct.append(dict(no=no,metric=metric,b=m+' '+v,a=ma+' '+va,seed=seed,sigma=sg,delta=mu,lo=lo,hi=hi,validation=diff('val').mean(),below=int((d<0).sum()),above=int((d>0).sum())))
    write('contrasts.csv',ct)
    supplementary=[]
    for m,v in core+[('m2','e1_mean1')]:
        size=128 if m=='m2' else 256
        for sg in S if size==128 else (0.,.1,.2,.4):
            row=dict(model=m,variant=v,sigma=sg,size=size)
            for metric in SC:
                a=cells['test',m,v,size,2445,sg,metric]
                d=a-cells['test','m3','direct',size,2445,sg,metric]
                row[metric]=a.mean()
                row['delta_'+metric],row['lo_'+metric],row['hi_'+metric]=interval(d)
            supplementary.append(row)
    write('supplementary.csv',supplementary)
    # Descriptive, paired, per-image agreement for the plotted sample vs. direct comparison.
    # Average three seeds per image before counting. No model selection or additional inference.
    agreement=[]
    for sg in S:
        d=[]
        for metric in ['lpips','dists']:
            d.append(np.mean([cells['test','m2j','e32_mean1',128,i,sg,metric]-cells['test','m3','direct',128,i,sg,metric] for i in SEEDS],axis=0))
        lp,di=d
        agreement.append(dict(sigma=sg,both_sample=int(((lp<0)&(di<0)).sum()),both_direct=int(((lp>0)&(di>0)).sum()),lp_sample_di_direct=int(((lp<0)&(di>0)).sum()),lp_direct_di_sample=int(((lp>0)&(di<0)).sum())))
    write('agreement.csv',agreement)
    return cells

def diagnostics(images,cells):
    dec=[]
    for m in ('m1','m2j'):
        grid,info=get_measured(V/'jobs'/('deep_'+m+'_s2445'),'val',images)
        for sg in (0.,.2):
            B=cells['val','m3','direct',128,2445,sg,'raw_mse'].mean()
            for n in [1,2,3,4,6,8,12,16,32,64,'RK4']:
                label=('e'+str(n)) if n!='RK4' else 'rk4_32'
                q=grid[label+'_mean1',sg]; q8=grid[label+'_mean8',sg]
                aa,mm,ss=[avg(q,k) for k in ('mean_individual_mse','mean_image_mse','sample_variation')]
                compare(aa,mm+ss)
                r=dict(model=m,sigma=sg,n=n,direct_raw_mse=B,single=aa/B,mean8=mm/B,spread8=ss/B,centre=(mm-ss/7)/B,variance=(ss*8/7)/B,
                       solver_mse=avg(q,'solver_mse_to_reference') if n!='RK4' else 0.,psnr1=avg(q,'psnr'),psnr8=avg(q8,'psnr'),lpips=avg(q,'lpips'),dists=avg(q,'dists'))
                dec.append(r)
    write('decomposition.csv',dec)
    points=[]
    for p in sorted((V/'jobs').glob('loss_m1_*')):
        grid,info=get_measured(p,'val',images)
        field=[r for r in read(p/'field_loss.csv') if float(r['sigma'])==.2]
        strat=[r for r in field if float(r['t'])>0]
        at_zero=[r for r in field if float(r['t'])==0]
        assert len(strat)==6400 and len(at_zero)==200 and set(r['image'] for r in field)==images['val']
        assert set(float(r['t']) for r in strat)=={(j+.5)/32 for j in range(32)}
        loss=avg(strat,'loss')
        compare(loss,info['field_loss']['0.2']['stratified_mean'])
        arm=info['spec']['model'][3:]
        points.append(dict(model=arm,weight=info['weights'],updates=info['optimizer_updates'],loss=loss,
                           psnr=avg(grid['e8_mean4',.2],'psnr'),sample_psnr=avg(grid['e32_mean1',.2],'psnr'),t0=avg(at_zero,'loss'),step1=avg(grid['e1_mean1',.2],'mean_individual_mse')))
    assert len(points)==21 and len(set(a['model'] for a in points))==5
    write('field.csv',points)
    x=vals(points,'loss');y=vals(points,'psnr')
    p=np.polyfit(x,y,1)
    report['field_fit']=dict(n=len(points),spearman=srank(x,y),spearman_one=srank(x,vals(points,'sample_psnr')),slope=p[0],intercept=p[1],R2=1-((np.polyval(p,x)-y)**2).sum()/((y-y.mean())**2).sum())
    for arm,a in group([r for r in points if r['weight']=='raw'],lambda r:r['model']).items():
        if len(a)>1:report['field_fit'][arm]=srank(vals(a,'loss'),vals(a,'psnr'))
    cal=group(read(V/'jobs/calibration/per_image.csv'),lambda r:r['variant'])
    write('calibration.csv',[dict(variant=k,n=len(a),psnr=avg(a,'psnr'),lpips=avg(a,'lpips'),dists=avg(a,'dists')) for k,a in sorted(cal.items())])
    ema=[]
    for m,variant in [('m3','direct'),('m1','e2_mean8'),('m2j','e2_mean8'),('m2j','e1_mean1'),('m1','e32_mean1')]:
        raw,_=get_measured(V/'jobs'/('eval_'+m+'_s2445_raw'),'val',images)
        r=dict(model=m,variant=variant)
        for metric in SC:
            d=cells['val',m,variant,128,2445,.2,metric]-keyed(raw[variant,.2],metric)
            r[metric],r['lo_'+metric],r['hi_'+metric]=interval(d)
        ema.append(r)
    write('ema.csv',ema)

def readz(z,path):
    with z.open(path) as f:
        return list(csv.DictReader(io.TextIOWrapper(f)))

def recon(images):
    z=zipfile.ZipFile(RZ)
    assert json.loads(z.read('recon01/status.json'))['state']=='completed'
    assert z.testzip() is None
    paths=[k for k in z.namelist() if k.endswith('/summary.json') and k.startswith('recon01/jobs/')]
    assert len(paths)==17
    def meta(job):
        info=json.loads(z.read('recon01/jobs/'+job+'/summary.json'))
        assert info['split']=='val' and not info['final_test_used']
        assert info['manifest_sha256']==digest(MANIFEST)
        return info
    def rows(job,file='per_image.csv'):
        r=readz(z,'recon01/jobs/'+job+'/'+file)
        assert set(k['image'] for k in r)<=images['val']
        assert len(set(k['image'] for k in r))==meta(job)['job']['limit']
        return r
    report['audit'].update(recon_jobs=len(paths),recon_hours=sum(json.loads(z.read(k))['seconds'] for k in paths)/3600)
    grids=[]; ratios=[]
    for job in ['grid_A_128','grid_C_m1_128','grid_A_64','grid_B_m1_128','grid_C_m2j_128','grid_B_m2j_128','untrained_128']:
        g=group(rows(job),lambda v:(v['method'],int(v['encoder_steps']),int(v['decoder_steps'])))
        assert len(g)==128
        for (m,e,d),v in sorted(g.items()):
            assert len(v)==len(set(r['image'] for r in v))==meta(job)['job']['limit']
            assert {int(r['nfe']) for r in v}=={(e+d)*(1 if m=='euler' else 2)}
            grids.append(dict(job=job,method=m,encode=e,decode=d,images=len(v),nfe=int(v[0]['nfe']),mse=avg(v,'mse'),median=float(np.median(vals(v,'mse'))),psnr=mean_p(v),identical=int(sum(vals(v,'identical'))),identical8=int(sum(vals(v,'exact8_image'))),fraction8=avg(v,'exact8_fraction')))
        for m in ['euler','midpoint']:
            for e,d in [(8,128),(128,8),(64,128),(128,64)]:
                q=np.log(keyed(g[m,e,d],'mse')/keyed(g[m,64,64],'mse'))
                mu,lo,hi=interval(q)
                ratios.append(dict(job=job,method=m,encode=e,decode=d,images=len(q),ratio=math.exp(mu),lo=math.exp(lo),hi=math.exp(hi),worse=int((q>0).sum())))
    write('roundtrip.csv',grids);write('asymmetry.csv',ratios)
    codes=[r for r in rows('grid_A_128','codes.csv') if r['method']=='midpoint' and r['encoder_steps']=='128']
    report['code']={k:avg(codes,k) for k in ['code_std','code_mean','code_kurtosis','code_lag1']}
    qresults=[]
    for job in ['bits_A_128','bits_C_m1_128']:
        info=meta(job)
        assert len(info['calibration_images'])==100 and set(info['calibration_images'])<=images['train']
        g=group(rows(job),lambda v:(v['representation'],int(v['bits']),float(v['sigma'])))
        for (rep,b,sg),v in sorted(g.items()):
            assert len(v)==len(set(r['image'] for r in v))==100
            l,h=info['calibration_ranges'][str(sg)][rep]
            step=(h-l)/(2**b-1) if b<32 else None
            x=keyed(v,'mse')
            if rep=='x' and b==8: assert sum(vals(v,'exact8_image'))==100
            qresults.append(dict(job=job,rep=rep,b=b,sigma=sg,lo=l,hi=h,step=step,high_rate_raw_mse=step**2/12 if step else '',mse=x.mean(),psnr=mean_p(v),exact8=int(sum(vals(v,'exact8_image'))),clip=avg(v,'clipping')))
    write('quantization.csv',qresults)
    controls=[]
    for job,keys in [('precision_A_128',['method','steps','precision']),('updates_A_128',['method','steps','updates']),('exact_A_128',['scheme','steps','precision'])]:
        b=group(rows(job),lambda v:tuple(v[k] for k in keys))
        for (scheme,n,setting),v in sorted(b.items()):
            controls.append(dict(job=job,scheme=scheme,n=n,setting=setting,images=len(v),mse=avg(v,'mse'),identical=int(sum(vals(v,'identical'))),identical8=int(sum(vals(v,'exact8_image')))))
    write('controls.csv',controls)
    z.close()

def independent(images):
    z=zipfile.ZipFile(JZ)
    root='d5_256px_results/'
    hashes=z.read(root+'SHA256SUMS.txt').decode().splitlines()
    for line in hashes:
        if not line.strip():continue
        sha,f=line.split(maxsplit=1)
        assert hashlib.sha256(z.read(root+f)).hexdigest()==sha
    report['audit'].update(secondary_files=len(hashes))
    base=root+'results/repo/experiments/'
    jobs=['2026-11-21_D5_256_10k_val200','2026-11-21_D5_256_30k_val200','2026-11-22_D5_10k_midpoint128_val200','2026-11-22_D5_30k_midpoint128_val200','2026-11-23_D5_256_30k_Q6_midpoint128_val200']
    def fetch(job,name='per_image.csv'):
        rows=readz(z,base+job+'/'+name)
        assert {'train/'+r['image'] for r in rows}<=images['val']
        return rows
    quant=[]
    for job in jobs:
        info=json.loads(z.read(base+job+'/metadata.json'))
        if 'checkpoint_step' not in info:
            later=json.loads(z.read(base+jobs[2]+'/metadata.json'))
            assert info['model']=='isolated_256px_Method1_10k' and info['checkpoint_sha256']==later['checkpoint_sha256']
            info['checkpoint_step']=later['checkpoint_step']
        assert info['image_size']==256 and info['sigma']==.2
        # This experiment merged the two official source folders before loading.
        ids=set(info['calibration_train_ids'])
        assert len(ids)==20 and ids<={q.split('/',1)[1] for q in images['train']}
        assert not ids & {q.split('/',1)[1] for q in images['val']|images['test']}
        g=group(fetch(job),lambda r:(r['code'],int(r['bits'])))
        for (code,b),v in sorted(g.items()):
            assert len(v)==len({r['image'] for r in v})==200
            a=keyed(v,'total_reconstruction_mse')
            r=keyed(g['residual_x_minus_y',b],'total_reconstruction_mse')
            x=keyed(g['identity_x',b],'total_reconstruction_mse')
            def component(key):
                return avg(v,key) if code.startswith('FM_') else ''
            quant.append(dict(updates=info['checkpoint_step'],n=info['encode_steps'],code=code,bits=b,mse=float(a.mean()),wins_vs_res=int((a<r).sum()),wins_vs_x=int((a<x).sum()),unquant=component('baseline_unquant_mse'),quant_shift=component('quant_output_shift_mse'),cross=component('cross_term')))
    write('independent256.csv',quant)
    paired=fetch('2026-11-20_D5_z_control_val200','paired_per_image.csv')
    assert len(paired)==200
    report['control64']={k:avg(paired,k) for k in ['random_z_mse','FM_r_Q4_mse','FM_r_Q8_mse']}
    report['control64']['wins']=int((vals(paired,'random_z_mse')>vals(paired,'FM_r_Q4_mse')).sum())
    # Check that both fixed-code runs use the same test case and agree on the overlap.
    a=fetch('2026-11-22_D5_fixed_code2048_1')
    b=fetch('2026-11-22_D5_offgrid4096_1')
    fixed=[]
    for ck in ('10000','30000'):
        i,j=[next(r for r in q if r['checkpoint_step']==ck) for q in (a,b)]
        assert i['image']==j['image'] and i['fixed_encoder_steps']==j['fixed_encoder_steps']=='512'
        for n in (1024,2048):
            k='decoder_%d_recon_mse'%n
            assert i[k]==j[k]
        for n in (256,512,1024,1536,2048,3072,4096):
            row=dict(updates=ck,decode=n,to_original=float(dict(i,**j)['decoder_%d_recon_mse'%n]),to_reference=j.get('decoder_%d_vs_4096_mse'%n,''))
            fixed.append(row)
    write('fixed_code.csv',fixed)
    factorial=group(fetch('2026-11-22_D5_factorial20'),lambda r:tuple(r[k] for k in ('checkpoint_step','range_mode','bits','encoder_steps','decoder_steps')))
    controls=[]
    for (ck,mode,bits,e,d),v in sorted(factorial.items()):
        assert len(v)==20 and len(set(k['image'] for k in v))==20
        controls.append(dict(updates=ck,range=mode,bits=bits,encode=e,decode=d,mse=avg(v,'total_reconstruction_mse'),unquant=avg(v,'baseline_unquant_mse'),shift=avg(v,'quant_output_shift_mse'),cross=avg(v,'cross_term')))
    write('factorial.csv',controls)
    z.close()

def pilots():
    """Recheck the limited 64-pixel pilot comparisons discussed in Sec. 3."""
    valid={r['path'].split('/',1)[1] for r in js(MANIFEST)['images'] if r['split']=='val'}
    selected=[]
    for campaign,arms in [('followup04',('baseline','zero_mixture')),('followup06_results',('observed_jitter01',))]:
        early=campaign=='followup04'
        with zipfile.ZipFile(PZ) as z:
            for arm in arms:
                for seed in SEEDS:
                    if early:
                        prefix='progress' if seed==2445 else 'replication'
                        name='pilots64/followup04/evaluations/%s_%s_s%d_u010000/per_image.csv'%(prefix,arm,seed)
                    else:
                        name='pilots64/followup06/jobs/confirm_%s_s%d/per_image.csv'%(arm,seed)
                    block=list(csv.DictReader(io.StringIO(z.read(name).decode())))
                    for sigma,variant in ([(0.,'e8'),(.2,'e8')] if early else [(.2,'e1_mean1'),(.2,'e8_mean1')]):
                        rows=[r for r in block if r['variant']==variant and float(r['sigma'])==sigma]
                        assert len(rows)==len(valid)==200 and {r['image'] for r in rows}==valid
                        for row in rows:
                            compare(psnr(float(row['mse'])),float(row['psnr']))
                        selected.append(dict(campaign=campaign,model=arm,seed=seed,variant=variant,sigma=sigma,n=len(rows),psnr=avg(rows,'psnr')))
    write('pilots.csv',selected)
    return {str(k):avg(v,'psnr') for k,v in group(selected,lambda r:(r['model'],r['variant'],r['sigma'])).items()}

def run():
    images,plan=checks()
    report['pilots']=pilots()
    cells=test(images,plan)
    diagnostics(images,cells)
    recon(images)
    independent(images)
    (DATA/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    run()
