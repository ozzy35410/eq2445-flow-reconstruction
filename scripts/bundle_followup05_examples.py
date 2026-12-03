"""Collect fixed examples from the completed run; no training or Torch required."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import zipfile

FIXED_IMAGES={'n03000684/n03000684_10248.JPEG','n03417042/n03417042_10108.JPEG'}
CODE_VARIANTS={'float','clip_r6','q8_r6','q12_r6','q16_r6','q8_maxabs','noise_0.001_s0'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collect(run,out,max_mb=24):
    run,out=Path(run).resolve(),Path(out).resolve()
    if out.exists():raise FileExistsError('Choose a new output ZIP path')
    plan=json.loads((run/'plan.json').read_text());state=json.loads((run/'status.json').read_text())
    if state['state']!='completed':raise ValueError('Use the completed Followup05 run')
    groups=defaultdict(list);metadata={run/'plan.json',run/'status.json'};requested=0
    for job in plan['jobs']:
        if job['kind']!='evaluate':continue
        folder=Path(job['output']).resolve()
        if run not in folder.parents:raise ValueError('Evaluation is outside this run')
        status=state['jobs'][job['id']]
        if status['state']!='completed':raise ValueError('Evaluation incomplete')
        if sha(folder/'summary.json')!=status['outputs']['summary_sha256'] or sha(folder/'per_image.csv')!=status['outputs']['csv_sha256']:
            raise ValueError('Measurement changed: '+job['id'])
        metadata.update([folder/'summary.json',folder/'example_selection.json'])
        entries=json.loads((folder/'example_selection.json').read_text())
        for row in entries:
            if row['image'] not in FIXED_IMAGES or row['sigma'] not in (0.,.05,.2):continue
            if job['spec']['family']=='code_sensitivity' and row['variant'] not in CODE_VARIANTS:continue
            path=folder/row['path'];relative=Path(row['path'])
            if relative.is_absolute() or '..' in relative.parts or path.is_symlink() or run not in path.resolve().parents:
                raise ValueError('Invalid example path')
            if not path.is_file() or path.read_bytes()[:8]!=b'\x89PNG\r\n\x1a\n':raise ValueError('Missing/invalid PNG: '+str(path))
            groups[job['id']].append((path,dict(job=job['id'],model=job['model'],**row)));requested+=1
        if not groups[job['id']]:raise ValueError('Fixed examples missing for '+job['id'])
    for group in groups.values():group.sort(key=lambda x:(x[1]['sigma'],x[1]['variant'],x[1]['image']))
    size=sum(p.stat().st_size for p in metadata);chosen=[];omitted=[]
    # Round-robin across jobs protects later models/resolutions from starvation.
    for index in range(max(map(len,groups.values()))):
        for job_id in sorted(groups):
            if index>=len(groups[job_id]):continue
            path,row=groups[job_id][index]
            if size+path.stat().st_size>max_mb*1024**2:omitted.append(dict(row,path=path.relative_to(run).as_posix()));continue
            size+=path.stat().st_size;chosen.append((path,row))
    files=metadata|{p for p,_ in chosen};inventory=[]
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(files):
            if path.is_symlink() or run not in path.resolve().parents:raise ValueError('Invalid bundle path')
            name=path.relative_to(run).as_posix();inventory.append(dict(path=name,sha256=sha(path)));z.write(path,name)
        selection=[dict(row,path=path.relative_to(run).as_posix()) for path,row in chosen]
        z.writestr('supplement.json',json.dumps(dict(plan_sha256=sha(run/'plan.json'),status_sha256=sha(run/'status.json'),
            selection='Two fixed representatives used in the meeting deck; sigma 0/.05/.2; all new evaluation jobs, round-robin budget.',
            examples=selection,omitted=omitted,requested=requested,model_inference_rerun=False),indent=2))
        z.writestr('bundle_manifest.json',json.dumps(dict(files=inventory),indent=2))
    with zipfile.ZipFile(out) as z:assert z.testzip() is None
    return dict(zip=str(out),bytes=out.stat().st_size,examples=len(chosen),omitted=len(omitted),jobs=len(groups))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,default=Path('runs/followup05'))
    p.add_argument('--out',type=Path,default=Path('runs/followup05_examples.zip'));a=p.parse_args()
    print(json.dumps(collect(a.run,a.out),indent=2))


if __name__=='__main__':main()
