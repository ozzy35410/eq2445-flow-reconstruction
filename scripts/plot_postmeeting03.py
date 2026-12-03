"""Plot independently audited campaign results and recorded, unmodified pixels."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis',type=Path,default=Path('artifacts/postmeeting03_review/analysis.json'))
    parser.add_argument('--zip',type=Path,default=Path('server_files/postmeeting03.zip'))
    parser.add_argument('--out',type=Path,default=Path('reports/postmeeting03/figures'))
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    data=json.loads(args.analysis.read_text());cases=data['cases']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    navy,teal,orange,red='#172d49','#00877e','#c58328','#bb4b47'
    def rows(job):return [r for r in cases if r['job']==job]
    def case(job,sigma):return next(r for r in rows(job) if r['sigma']==sigma)
    def save(fig,name):
        fig.tight_layout(rect=(0,.03,1,.94))
        for suffix in ('png','pdf'):fig.savefig(args.out/(name+'.'+suffix),dpi=180)
        plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for ax,metric in zip(axes[0],('psnr','dists','lpips')):
        for method,color in [('euler',teal),('midpoint',orange)]:
            selected=sorted([r for r in cases if r['job'].startswith('solver_'+method+'_') and r['sigma']==.2],key=lambda r:r['steps'])
            ax.plot([r['steps']*(1 if method=='euler' else 2) for r in selected],[r[metric] for r in selected],'o-',label=method,color=color)
        ax.set(xscale='log',xlabel='Actual field calls (NFE)',ylabel=metric.upper(),title='Image fidelity, sigma=0.2')
        ax.grid(alpha=.2);ax.legend()
    ax=axes[1,0]
    for method,color in [('euler',teal),('midpoint',orange)]:
        selected=sorted([r for r in data['numerical_consistency'] if r['sigma']==.2 and r['job'].startswith('solver_'+method+'_')],key=lambda r:case(r['job'],.2)['steps'])
        ax.loglog([case(r['job'],.2)['steps']*(1 if method=='euler' else 2) for r in selected],[r['raw_state_mse'] for r in selected],'o-',color=color,label=method)
    ax.set(xlabel='Actual field calls (NFE)',ylabel='Raw-state MSE to FP32 Euler 400',title='Finite-reference consistency, not exact ODE error')
    ax.grid(alpha=.2);ax.legend()
    ax=axes[1,1]
    labels=['Euler 8','Euler 32','Euler 200','Midpoint 100']
    ids=['euler_8','euler_32','euler_200','midpoint_100']
    differences=[case('bf16_'+s,.2)['psnr']-case('solver_'+s,.2)['psnr'] for s in ids]
    ax.bar(range(4),differences,color=navy);ax.axhline(0,color='gray',lw=1)
    ax.set(xticks=range(4),xticklabels=labels,ylabel='PSNR delta, dB',title='BF16 minus FP32 at fixed solver')
    ax.tick_params(axis='x',labelrotation=22);ax.grid(axis='y',alpha=.2)
    ax=axes[1,2]
    selected=['roundtrip_euler_8','roundtrip_euler_32','roundtrip_euler_200','roundtrip_midpoint_4','roundtrip_midpoint_16','roundtrip_midpoint_100']
    ax.bar(range(6),[case(j,.2)['psnr'] for j in selected],color=[teal]*3+[orange]*3)
    ax.set(xticks=range(6),xticklabels=['E8','E32','E200','M4','M16','M100'],ylabel='Roundtrip PSNR, dB',title='Roundtrip: encoder has the original image')
    ax.grid(axis='y',alpha=.2)
    fig.suptitle('Post-meeting campaign: fidelity and ODE consistency are different objectives')
    fig.text(.5,.005,'200 validation identities; training seed 2445. Top curves FP32; no exact ODE solution is available.',ha='center',fontsize=9)
    save(fig,'solver_and_roundtrip')

    fig,axes=plt.subplots(1,3,figsize=(14,4.6))
    for ax,metric in zip(axes,('psnr','dists','lpips')):
        for label,job,color in [('Independent z','solver_euler_32',navy),('Observed y','observed_10000_noise',orange),('z + clean mixture','zero_mixture_10000_noise',teal)]:
            selected=rows(job)
            if job=='solver_euler_32':selected=selected+rows('clean_sigma0')
            selected=sorted(selected,key=lambda r:r['sigma'])
            ax.plot([r['sigma'] for r in selected],[r[metric] for r in selected],'o-',label=label,color=color)
        reference=sorted(rows('observed_10000_noise'),key=lambda r:r['sigma'])
        valid=[r for r in reference if r.get('input_'+metric) is not None]
        ax.plot([r['sigma'] for r in valid],[r['input_'+metric] for r in valid],'k--',label='Input identity/noisy input')
        ax.set(xlabel='Actual observation sigma',ylabel=metric.upper());ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('Same 10k-update budget, same 200 images: all three trained models use Euler 32 / FP32')
    fig.text(.5,.005,'Sigma zero is outside the original/observed model training noise range; clean-mixture model trains on an atom at zero.',ha='center',fontsize=9)
    save(fig,'path_and_clean_comparison')

    selection=[]
    with zipfile.ZipFile(args.zip) as archive:
        base='postmeeting03/evaluations/'
        meta=json.loads(archive.read(base+'solver_euler_32/summary.json'))
        indices=[71,111]
        def panel(job,index,sigma,column):
            name=base+job+'/examples/%04d_sigma_%s_model.png'%(index,sigma)
            image=np.asarray(Image.open(BytesIO(archive.read(name))).convert('RGB'))
            return image[:,column*64:(column+1)*64]
        columns=[('Clean reference','solver_euler_32',0),('Noisy input','solver_euler_32',1),
                 ('2k z / Euler 32','short_low_noise',2),('10k z / Euler 32','solver_euler_32',2),
                 ('10k z / Euler 8','solver_euler_8',2),('10k clean mixture / E32','zero_mixture_10000_noise',2)]
        fig,axes=plt.subplots(2,6,figsize=(14,5.3))
        for r,index in enumerate(indices):
            for c,(label,job,col) in enumerate(columns):
                axes[r,c].imshow(panel(job,index,.05,col),interpolation='nearest');axes[r,c].axis('off')
                if r==0:axes[r,c].set_title(label,fontsize=9)
            selection.append(dict(figure='low_noise_examples',index=index,image=meta['images'][index],reason='same fixed class representatives as the meeting deck',sigma=.05))
        fig.suptitle('Low observation noise: matching 2k and 10k examples, native 64 x 64 pixels')
        fig.text(.5,.005,'Recorded pixels enlarged for inspection. Fixed examples are not a substitute for the full paired distribution.',ha='center',fontsize=9)
        save(fig,'low_noise_examples')
        columns=[('Clean reference','roundtrip_midpoint_100',0),('z: float code','roundtrip_midpoint_100',2),
                 ('z: 8-bit code','code_8bit',2),('y: float code','observed_10000_roundtrip',2),
                 ('y: 8-bit code','observed_code8',2),('Unconditional: 8-bit code','unconditional_code8',2)]
        fig,axes=plt.subplots(2,6,figsize=(14,5.3))
        for r,index in enumerate(indices):
            for c,(label,job,col) in enumerate(columns):
                axes[r,c].imshow(panel(job,index,.2,col),interpolation='nearest');axes[r,c].axis('off')
                if r==0:axes[r,c].set_title(label,fontsize=9)
            selection.append(dict(figure='code_quantization_examples',index=index,image=meta['images'][index],reason='same fixed class representatives',sigma=.2))
        fig.suptitle('Analysis/synthesis: 8-bit code sensitivity depends strongly on the trained path')
        fig.text(.5,.005,'Encoder receives the original. Midpoint 100 each direction; code range [-6,6]. Conditional decoders also receive y.',ha='center',fontsize=9)
        save(fig,'code_quantization_examples')
    (args.out.parent/'figure_selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    print('Saved four figure sets to',args.out)


if __name__=='__main__':main()
