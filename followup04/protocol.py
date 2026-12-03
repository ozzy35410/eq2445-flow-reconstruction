"""Pure planning and installation checks; safe to import without PyTorch."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CORE_HASH='37c9a2e009b99f9f50a7291858d99fca2369f1e2b5ee68f9449d2bb27ba396c1'
RESEARCH_HASH='5f25d78e64af014a57419d2dcf9d5ee5204a0fa77277c983a757b064587f7e13'


def file_hash(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):value.update(block)
    return value.hexdigest()


def implementation_hash():
    value=hashlib.sha256()
    for folder in ('eq2445','research','followup04'):
        for path in sorted((ROOT/folder).glob('*.py')):
            value.update((folder+'/'+path.name).encode());value.update(path.read_bytes())
    return value.hexdigest()


def verify_installation(root=ROOT):
    root=Path(root).resolve()
    manifest=json.loads((root/'FOLLOWUP04_UPDATE_MANIFEST.json').read_text())
    paths=[r['path'] for r in manifest['files']]
    if len(paths)!=len(set(paths)):
        raise ValueError('Duplicated installation inventory')
    for row in manifest['files']:
        relative=Path(row['path'])
        path=root/relative
        if relative.is_absolute() or '..' in relative.parts or path.is_symlink() or root not in path.resolve().parents:
            raise ValueError('Invalid update path')
        if not path.is_file() or file_hash(path)!=row['sha256']:
            raise ValueError('Incomplete/changed update file: '+row['path']+'; extract the complete update ZIP into the project root')
    for name in ('tests/test_research.py','tests/test_followup04.py','scripts/run_tests.py'):
        if name not in paths:
            raise ValueError('Required test coverage missing from installation inventory')
    return dict(files_verified=len(paths),manifest_sha256=file_hash(root/'FOLLOWUP04_UPDATE_MANIFEST.json'))


def variant(name,method='euler',ode_steps=32,**options):
    if method not in ('euler','midpoint','rk4') or not isinstance(ode_steps,int) or ode_steps<1:
        raise ValueError('Invalid integration method/budget')
    return dict(id=name,method=method,ode_steps=ode_steps,grid='uniform',observation_seed=0,latent_seed=0,**options)


def integration_grid(steps,kind='uniform'):
    import numpy as np
    if not isinstance(steps,int) or steps<1 or kind not in ('uniform','jittered'):raise ValueError('Invalid time grid')
    result=np.linspace(0.,1.,steps+1)
    if kind=='jittered' and steps>1:result[1:-1]+=np.random.RandomState(2445).uniform(-.35,.35,steps-1)/steps
    assert result[0]==0 and result[-1]==1 and np.all(np.diff(result)>0)
    return result


def code_variants():
    result=[dict(id='float',kind='float')]
    result += [dict(id='clip_r%d'%r,kind='clip',radius=float(r)) for r in (2,6,12)]
    result += [dict(id='q%d_r%d'%(bits,r),kind='quantize',bits=bits,radius=float(r))
               for bits in (8,12,16) for r in (2,6,12)]
    result.append(dict(id='q8_maxabs',kind='quantize',bits=8,radius='maxabs'))
    result += [dict(id='noise_%g_s0'%eps,kind='perturb',epsilon=eps,seed=0) for eps in (1e-4,1e-3,1e-2)]
    result.append(dict(id='noise_0.001_s1',kind='perturb',epsilon=.001,seed=1))
    return result


def build_plan(project,out,base_config,reuse_base200=False,limit=200,diagnostic_limit=40):
    """200 always means optimizer updates; ODE counts are explicit variant fields."""
    project,out=Path(project),Path(out)
    previous=project/'runs/postmeeting03'
    models={};training=[];evaluations=[]
    def model(label,seed,updates,checkpoint,config=None,origin='archived',source=None):
        name='%s_s%d_u%06d'%(label,seed,updates)
        item=dict(id=name,label=label,seed=seed,optimizer_updates=updates,checkpoint=str(checkpoint),origin=origin,
                  expected_model_source=source or (CORE_HASH if label=='baseline' else RESEARCH_HASH))
        if config is not None:item['config']=config
        models[name]=item
        return name
    def train_chain(label,seed,targets,spec=None,jitter=None):
        folder=out/'training'/('%s_s%d'%(label,seed))
        for target in targets:
            config=dict(base_config,seed=seed,max_steps=target)
            if spec is not None:config['research']=spec
            if jitter is not None:config['followup04']=dict(source_jitter=jitter)
            # Keep the archived seed-2445 prefix recipe exactly; save the final
            # 200-update checkpoint separately even if its keep interval is 2000.
            if label!='baseline':config.update(checkpoint_every=250,keep_every=2000)
            checkpoint=folder/('step_%06d.pt'%target)
            name=model(label,seed,target,checkpoint,config,'replayed_prefix' if seed==2445 and jitter is None else 'new_training',
                       'followup04' if jitter is not None else None)
            module='followup04.train' if jitter is not None else ('research.train' if spec else 'eq2445.train')
            training.append(dict(id='train_'+name,kind='train',model=name,module=module,config=config,
                                 target=target,output=str(folder),checkpoint=str(checkpoint)))
        return folder
    def evaluate(name,model_name,family='generation',variants=None,sigmas=None,subset=None):
        spec=dict(family=family,variants=variants or [variant('e32')],sigmas=sigmas or [0.,.05,.2,.4],
                  limit=limit if subset is None else subset,balanced=subset is not None,
                  diagnostic_solver=dict(method='midpoint',ode_steps=100))
        evaluations.append(dict(id=name,kind='evaluate',model=model_name,spec=spec,output=str(out/'evaluations'/name)))

    base_short=project/'runs/imagenette_2000_02/train'
    if reuse_base200:model('baseline',2445,200,base_short/'step_000200.pt')
    else:
        train_chain('baseline',2445,(200,2000))
        training.append(dict(id='prefix_baseline',kind='compare_prefix',model='baseline_s2445_u002000',reference=str(base_short/'latest.pt')))
    model('baseline',2445,2000,base_short/'latest.pt')
    model('baseline',2445,10000,project/'runs/eq2445_batch01/training/long_10000/latest.pt')
    for label,mode,pzero in [('observed','conditional_observed',0.),('zero_mixture','conditional_latent',.1),('unconditional','unconditional_latent',0.)]:
        train_chain(label,2445,(200,2000),dict(mode=mode,zero_probability=pzero))
        reference=previous/'training'/label/'step_002000.pt'
        training.append(dict(id='prefix_'+label,kind='compare_prefix',model='%s_s2445_u002000'%label,reference=str(reference)))
        # Retain the replayed 2k model under a distinct key for the prefix check.
        old_key='%s_s2445_u002000'%label
        replay_key=old_key+'_replay';models[replay_key]=dict(models[old_key],id=replay_key)
        next(j for j in training if j['kind']=='train' and j['model']==old_key)['model']=replay_key
        training[-1]['model']=replay_key
        model(label,2445,2000,reference)
        model(label,2445,10000,previous/'training'/label/'step_010000.pt')
    if not reuse_base200:
        replay='baseline_s2445_u002000_replay'
        cfg=dict(base_config,max_steps=2000)
        models[replay]=dict(id=replay,label='baseline',seed=2445,optimizer_updates=2000,
                            checkpoint=str(out/'training/baseline_s2445/step_002000.pt'),origin='replayed_prefix',
                            config=cfg,expected_model_source=CORE_HASH)
        next(j for j in training if j['id']=='prefix_baseline')['model']=replay
        next(j for j in training if j['kind']=='train' and j['target']==2000 and j['model']=='baseline_s2445_u002000')['model']=replay

    train_chain('observed_jitter01',2445,(200,2000,10000),dict(mode='conditional_observed',zero_probability=0.),jitter=.1)
    for label in ('baseline','observed','zero_mixture','observed_jitter01'):
        for updates in (200,2000,10000):
            name='%s_s2445_u%06d'%(label,updates)
            variants=[variant('e8',ode_steps=8),variant('e32')]
            if updates==10000:variants += [variant('m4','midpoint',4),variant('m16','midpoint',16)]
            evaluate('progress_'+name,name,variants=variants)
    for updates in (200,2000,10000):
        name='unconditional_s2445_u%06d'%updates
        evaluate('roundtrip_'+name,name,'code_sensitivity',[dict(id='float',kind='float')],[.2],diagnostic_limit)
    for seed in (2446,2447):
        base=model('baseline',seed,10000,project/('runs/eq2445_batch02/training/seed%d_10000/latest.pt'%seed))
        evaluate('replication_'+base,base,variants=[variant('e8',ode_steps=8),variant('e32')])
        for label,mode,pzero in [('observed','conditional_observed',0.),('zero_mixture','conditional_latent',.1)]:
            train_chain(label,seed,(200,2000,10000),dict(mode=mode,zero_probability=pzero))
            for updates in (200,2000,10000):
                name='%s_s%d_u%06d'%(label,seed,updates)
                vs=[variant('e32')]
                if updates==10000:vs.insert(0,variant('e8',ode_steps=8))
                evaluate('replication_'+name,name,variants=vs)
    for label in ('baseline','observed','zero_mixture','unconditional','observed_jitter01'):
        name='%s_s2445_u010000'%label
        evaluate('code_'+label,name,'code_sensitivity',code_variants(),[.2],diagnostic_limit)
    dense=[variant('e400',ode_steps=400),variant('e401',ode_steps=401),variant('e1600',ode_steps=1600),
           variant('e3200',ode_steps=3200),variant('e400_jitter',ode_steps=400),
           variant('m1600','midpoint',1600),variant('rk4_1600','rk4',1600)]
    dense[4]['grid']='jittered'
    evaluate('dense_reference','baseline_s2445_u010000','numerical',dense,[.05,.2],min(20,diagnostic_limit))
    for label in ('baseline','zero_mixture'):
        vs=[variant('e8_obs%d'%s,ode_steps=8) for s in (1,2)]+[variant('e8_latent%d'%s,ode_steps=8) for s in (1,2)]
        for i,s in enumerate((1,2)):vs[i]['observation_seed']=s;vs[i+2]['latent_seed']=s
        evaluate('noise_repeats_'+label,label+'_s2445_u010000',variants=vs,sigmas=[.05,.2])
    jobs=training+evaluations
    if len({j['id'] for j in jobs})!=len(jobs):raise ValueError('Duplicate job identifiers')
    for job in evaluations:
        if len({v['id'] for v in job['spec']['variants']})!=len(job['spec']['variants']):raise ValueError('Duplicate variants')
    return dict(version=1,models=models,jobs=jobs,meaning_of_200='optimizer updates, not ODE integration steps',
                training_update_targets=[200,2000,10000],reserved_test_used=False)
