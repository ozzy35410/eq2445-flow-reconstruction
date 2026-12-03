"""Analytical teaching figures, not measurements from a trained image model."""
import argparse
import json
from pathlib import Path
import math
import numpy as np
from eq2445.protocol import integrate_reference


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    navy,teal,orange='#172d49','#00877e','#c47b28'
    fig,axes=plt.subplots(1,2,figsize=(12,4.7))
    ax=axes[0];t=np.linspace(0,1,200)
    ax.plot(t,np.exp(-t),color=navy,label='Exact solution')
    ax.plot([0,1],[1,0],color=orange,label='Euler: one step, one call')
    ax.plot([0,1],[1,.5],color=teal,label='Midpoint update: two calls')
    ax.plot([0,.5],[1,.5],'--',color='gray',lw=1)
    ax.scatter([.5],[.5],color=teal,zorder=5)
    ax.annotate('Half-step predictor\nk2 = -0.5',(.5,.5),xytext=(.12,.16),arrowprops={'arrowstyle':'->'})
    ax.scatter([1,1,1],[0,.5,np.exp(-1)],c=[orange,teal,navy])
    ax.set(xlabel='Time t',ylabel='State u(t)',title="One step for u′ = −u, u(0)=1, h=1")
    ax.legend(fontsize=8);ax.grid(alpha=.15)
    records=[]
    for method,color in [('euler',orange),('midpoint',teal)]:
        counts=[4,8,16,32,64,100,200]
        errors=[];calls=[]
        for count in counts:
            value=integrate_reference(lambda u,t:-u,np.ones(1),count,method)[0]
            error=float(abs(value-np.exp(-1)));nf=count*(1 if method=='euler' else 2)
            errors.append(error);calls.append(nf)
            records.append(dict(method=method,steps=count,nfe=nf,absolute_error=error))
        axes[1].loglog(calls,errors,'o-',label=method,color=color)
    axes[1].set(xlabel='Actual field evaluations (NFE)',ylabel='Absolute endpoint error',title='Known ODE error, not photograph fidelity')
    axes[1].grid(alpha=.2);axes[1].legend()
    fig.tight_layout()
    for suffix in ('png','pdf'):fig.savefig(args.out/('euler_midpoint_geometry.'+suffix),dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4.8))
    points=np.linspace(-2.5,2.5,500)
    def posterior(y,sigma):return y/(1+sigma*sigma),sigma/math.sqrt(1+sigma*sigma)
    for y in (-1.,1.):
        m,s=posterior(y,.4)
        axes[0].plot(points,np.exp(-.5*((points-m)/s)**2)/(s*np.sqrt(2*np.pi)),label='y=%g'%y)
    axes[0].set(title='Condition shifts the posterior',xlabel='Possible original X',ylabel='Conditional density');axes[0].legend()
    for sigma in (.1,.4,.8):
        m,s=posterior(1.,sigma)
        axes[1].plot(points,np.exp(-.5*((points-m)/s)**2)/(s*np.sqrt(2*np.pi)),label='sigma=%g'%sigma)
    axes[1].set(title='Observation noise changes\nuncertainty',xlabel='Possible original X');axes[1].legend()
    m,s=posterior(1.,.4)
    for z in (-2.,-1.,0.,1.,2.):
        q=(1-t)**2+t*t*s*s
        axes[2].plot(t,t*m+np.sqrt(q)*z,label='z=%g'%z)
    axes[2].set(title='Independent z selects\na conditional sample',xlabel='Flow time',ylabel='ODE state');axes[2].legend(fontsize=8)
    fig.suptitle('Analytic Gaussian example — no trained image network')
    fig.tight_layout(rect=(0,0,1,.88))
    for suffix in ('png','pdf'):fig.savefig(args.out/('conditional_gaussian_example.'+suffix),dpi=180)
    plt.close(fig)
    (args.out/'analytic_reference.json').write_text(json.dumps(dict(
        kind='analytic_math_check_not_trained_image_results',ode="u′=-u, u(0)=1",results=records,
        conditional_model='X~N(0,1), Y=X+sigma*eta; X|y~N(y/(1+sigma²),sigma²/(1+sigma²))'),indent=2)+'\n')
    print('Saved analytical figures and checks to',args.out)


if __name__=='__main__':
    main()
