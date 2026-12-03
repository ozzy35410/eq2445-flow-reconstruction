from load import *
import glob
print('model                 upd  inv  train_h  wall_h  s/upd   peakVRAM_GB  loss_first  loss_last   loss@1k   loss@5k  loss@30k')
for path in sorted(glob.glob(f'{R}/train_*/summary.json')):
    s = json.load(open(path)); m = s['model']['id']
    k = s['loss_by_keep']
    print(f"{m:20s} {s['updates']:5d} {s['invocations']:3d} {s['training_hours']:8.2f} {s['controller_wall_hours']:7.2f} {s['median_seconds_per_update']:6.3f} "
          f"{s['peak_vram_bytes']/1e9:9.2f}  {s['loss_first']:10.4f} {s['loss_last']:10.5f} {k['1000']:9.5f} {k['5000']:9.5f} {k['30000']:9.5f}")
st = json.load(open(f'{R}/../status.json'))
tot = sum(v.get('seconds', 0) for v in st['jobs'].values())
tr = sum(v.get('seconds', 0) for k, v in st['jobs'].items() if k.startswith('train_'))
ev = {fam: sum(v.get('seconds', 0) for k, v in st['jobs'].items() if k.startswith(fam)) for fam in ('eval_', 'deep_', 'loss_', 'calibration', 'prepare')}
print('job hours total %.1f, training %.1f' % (tot/3600, tr/3600), {k: round(v/3600, 2) for k, v in ev.items()})
