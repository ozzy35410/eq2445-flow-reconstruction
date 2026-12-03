"""Recompute received bootstrap summaries and scalar-posterior diagnostics."""
import csv
import json
import math
from pathlib import Path
import numpy as np
from scripts.analyze_followup06 import close,digest


def main():
    out=Path('artifacts/followup06_review');root=out/'received_metadata'
    plan=json.loads((root/'plan.json').read_text());report=json.loads((root/'report.json').read_text())
    inventory=json.loads((out/'file_hash_inventory.json').read_text())
    expected=report['paired_effects'];rng=np.random.RandomState(2445);index=0;max_ci=0.;max_mean=0.
    pairs=[('e8_mean4','e8_mean1'),('e8_mean16','e8_mean1'),('e32_mean16','e8_mean16'),
           ('e1_mean1','e8_mean1'),('t0.0_centred_q8','t0.0_raw_q8'),('t0.0_normalised_q8','t0.0_raw_q8')]
    for job in plan['jobs']:
        path=root/'jobs'/job['id']/'per_image.csv'
        if not path.is_file():continue
        assert digest(path)==inventory[path.relative_to(root).as_posix()]
        with path.open() as stream:rows=list(csv.DictReader(stream))
        variants={r['variant'] for r in rows}
        for left,right in pairs:
            if left not in variants or right not in variants:continue
            a={(r['image'],r['sigma']):r for r in rows if r['variant']==left}
            b={(r['image'],r['sigma']):r for r in rows if r['variant']==right}
            assert set(a)==set(b)
            for sigma in sorted({k[1] for k in a},key=float):
                keys=sorted(k for k in a if k[1]==sigma)
                for metric in ('psnr','dists','lpips','raw_mse'):
                    delta=np.array([float(a[k][metric])-float(b[k][metric]) for k in keys])
                    if not np.isfinite(delta).all():continue
                    means=delta[rng.randint(0,len(keys),(2000,len(keys)))].mean(axis=1)
                    ci=np.quantile(means,[.025,.975]);received=expected[index]
                    assert (received['job'],received['left'],received['right'],received['sigma'],received['metric'],received['n_images'])==(job['id'],left,right,float(sigma),metric,len(keys))
                    max_ci=max(max_ci,float(np.max(np.abs(ci-received['ci95']))));max_mean=max(max_mean,abs(float(delta.mean())-received['mean_difference']))
                    assert close(delta.mean(),received['mean_difference']) and np.allclose(ci,received['ci95'],atol=1e-12,rtol=1e-10)
                    index+=1
    assert index==len(expected)==4216
    toy=root/'jobs/toy_posteriors';meta=json.loads((toy/'summary.json').read_text())
    assert meta['steps']==6000 and meta['seeds']==[2445,2446]
    cases={(r['kind'],r['seed'],r['sigma'],r['y'],r['steps']):r for r in meta['cases']}
    with (toy/'per_case.csv').open() as stream:csvcases=list(csv.DictReader(stream))
    assert len(csvcases)==len(cases)
    for row in csvcases:
        key=(row['kind'],int(row['seed']),float(row['sigma']),float(row['y']),int(row['steps']));received=cases[key]
        for col,val in received.items():
            if isinstance(val,(int,float)):assert close(row[col],val)
        sigma,y=key[2:4];prior=np.array([-.7,.7]);noise_var=.04+sigma*sigma
        w=np.exp(-.5*(y-prior)**2/noise_var-np.max(-.5*(y-prior)**2/noise_var));w/=w.sum()
        means=(sigma*sigma*prior+.04*y)/noise_var;v=.04*sigma*sigma/noise_var
        mean=float(w@means);variance=float(v+w@((means-mean)**2))
        positive=sum(wi*.5*(1+math.erf(mi/math.sqrt(2*v))) for wi,mi in zip(w,means))
        assert close(mean,received['true_mean']) and close(variance,received['true_variance'])
        assert close(positive,received['true_positive_probability'])
        assert close(received['variance']-variance,received['variance_error'])
        assert close((received['mean']-mean)**2,received['mean_error'])
    saved_draws=0;max_cdf_error=0.
    with np.load(toy/'illustrative_draws.npz',allow_pickle=False) as data:
        for name in data.files:
            kind,rest=name.rsplit('_s',1);seed,steps=rest.split('_e');row=cases[(kind,int(seed),.4,0.,int(steps))]
            values=data[name].astype(np.float64);assert len(values)==1024 and np.isfinite(values).all()
            assert close(values.mean(),row['mean']) and close(values.var(),row['variance'])
            ordered=np.sort(values)
            # Independent closed-form CDF at y=0, sigma=.4: means +/- .56, component variance .032.
            cdf=np.array([.25*(2+math.erf((x+.56)/math.sqrt(.064))+math.erf((x-.56)/math.sqrt(.064))) for x in ordered])
            ks=max(np.max(np.arange(1,1025)/1024-cdf),np.max(cdf-np.arange(1024)/1024))
            max_cdf_error=max(max_cdf_error,abs(float(ks)-row['cdf_sup_error']))
            assert close(ks,row['cdf_sup_error']) and close(np.mean(values>0),row['positive_fraction'])
            saved_draws+=1
    with (toy/'coverage.csv').open() as stream:coverage=list(csv.DictReader(stream))
    assert len(coverage)==len(meta['coverage'])
    for row,received in zip(coverage,meta['coverage']):
        assert row['kind']==received['kind']
        for key,val in received.items():
            if isinstance(val,(int,float)): assert close(row[key],val)
        assert 0<=received['coverage90']<=1 and received['interval_width90']>=0 and received['mean_crps']>=0
    analytic=json.loads((root/'jobs/analytic_reference/summary.json').read_text())
    for row in analytic['rows']:
        sigma=row['sigma'];mu=.4/(1+sigma*sigma);variance=sigma*sigma/(1+sigma*sigma);a,b=1.,0.;n=row['steps']
        for k in range(n):
            t=k/n;vt=(1-t)**2+t*t*variance;slope=(t*(1+variance)-1)/vt
            a,b=a*(1+slope/n),b*(1+slope/n)+(mu-slope*t*mu)/n
        assert close(row['mean'],b) and close(row['output_variance'],a*a)
        assert close(row['expected_single_sample_mse'],variance+(b-mu)**2+a*a)
        if n==1:assert a==0 and close(b,mu)
    result=dict(received_bootstrap_effects_recomputed=index,max_bootstrap_ci_difference=max_ci,max_bootstrap_mean_difference=max_mean,
        toy_case_records_checked=len(csvcases),toy_saved_draw_sets_checked=saved_draws,max_toy_cdf_recalculation_difference=max_cdf_error,
        toy_coverage_records_consistent=len(coverage),analytic_gaussian_cases_checked=len(analytic['rows']),
        limitations='Joint toy truth/draw arrays were not retained, so coverage/CRPS CSV-to-summary consistency was checked but those joint scores were not independently rerun.')
    (out/'statistics_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
