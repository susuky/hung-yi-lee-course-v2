"""Replot EBGAN lesson examples from actual values. Training has separate outputs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from numerics import all_examples
BASE=Path(__file__).resolve().parent
BLUE='#176b93';ORANGE='#d65c27';GREEN='#208266';GRAY='#65758b'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.dpi':150})
def finish(fig,name,publish=True):
    out=BASE/'outputs';out.mkdir(exist_ok=True)
    path=out/f'numerical-{name}.png'
    fig.savefig(path,bbox_inches='tight',facecolor='white')
    if publish:
        dest=BASE.parents[1]/'assets/figures/gan-energy-based-2017';dest.mkdir(parents=True,exist_ok=True)
        Image.open(path).convert('RGB').save(dest/f'numerical-{name}.webp',quality=90)
    plt.close(fig)
    return path
def grid(ax):ax.grid(alpha=.18);ax.set_axisbelow(True)
def classifier_energy(v,publish=True):
    d=v['pointwise'];x=np.arange(len(d['p']))
    fig,axes=plt.subplots(2,1,figsize=(7.6,6),layout='constrained')
    axes[0].bar(x-.18,d['p'],.36,label='Real probability p',color=GREEN)
    axes[0].bar(x+.18,d['q'],.36,label='Generated probability q',color=ORANGE)
    axes[0].set(title=f"Two distributions on {len(x)} locations",ylabel='Probability',xticks=x,xticklabels=[chr(65+i) for i in x]);axes[0].legend()
    axes[1].plot(x,d['classic_optimal_d'],'o-',color=BLUE,label='Classic D*: p / (p + q)')
    axes[1].plot(x,d['ebgan_optimal_d'],'s-',color=ORANGE,label='EBGAN: m if q > p; 0 otherwise (chosen optimum)')
    axes[1].set(ylabel='Output',xlabel='Location',xticks=x,xticklabels=[chr(65+i) for i in x]);axes[1].legend(fontsize=9)
    for ax in axes:grid(ax)
    return finish(fig,'classifier-energy',publish)
def energy_norms(v,publish=True):
    d=v['energy'];names=['L2 norm','L1 norm','Squared sum','Squared mean','Absolute mean']
    vals=[d[k] for k in ['l2_norm','l1_norm','squared_sum','squared_mean','absolute_mean']]
    fig,ax=plt.subplots(figsize=(8,4.2),layout='constrained')
    bars=ax.barh(names,vals,color=[BLUE,GREEN,ORANGE,GRAY,'#825a9b']);ax.bar_label(bars,fmt='%.1f',padding=4)
    ax.set(xlim=(0,max(vals)*1.16),xlabel='Energy under the named convention',title=f"Residual {tuple(d['residual'])}: five energy scales");grid(ax)
    return finish(fig,'energy-scales',publish)
def hinge(v,publish=True):
    m=v['one_step']['margin'];e=np.linspace(0,2*m,500)
    fig,axes=plt.subplots(2,1,figsize=(7.3,6),layout='constrained')
    axes[0].plot(e,np.maximum(0,m-e),label='D fake term: max(0, m - energy)',color=BLUE)
    axes[0].plot(e,e,label='G loss: energy',color=ORANGE)
    axes[0].axvline(m,color=GRAY,ls='--');axes[0].set(ylabel='Loss',title=f'Hinge margin m = {m:g}');axes[0].legend()
    axes[1].plot([0,m],[-1,-1],color=BLUE,label='Derivative of D fake term');axes[1].plot([m,2*m],[0,0],color=BLUE)
    axes[1].plot([0,2*m],[1,1],color=ORANGE,label='Derivative of G loss')
    axes[1].scatter([m],[-1],facecolors='white',edgecolors=BLUE,zorder=3);axes[1].scatter([m],[0],color=BLUE,zorder=3)
    axes[1].set(xlabel='Fake energy',ylabel='Derivative with respect to energy',ylim=(-1.4,1.4));axes[1].legend(loc='center right')
    for ax in axes:grid(ax)
    return finish(fig,'hinge-and-generator',publish)
def scalar_step(v,publish=True):
    d=v['one_step'];lo=min(0.,d['real'],d['fake'],d['fake_after_g']);hi=max(0.,d['real'],d['fake'],d['fake_after_g']);pad=max(.2,.12*(hi-lo));x=np.linspace(lo-pad,hi+pad,200)
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    axes[0].plot(x,d['a']*x,color=GRAY,label=f"Before: R(v) = {d['a']:.3g}v")
    axes[0].plot(x,d['a_after_d']*x,color=BLUE,label=f"After D: R(v) = {d['a_after_d']:.3g}v")
    axes[0].plot(x,x,ls=':',color='#aaaaaa',label='Perfect reconstruction')
    axes[0].set(xlabel='Input v',ylabel='Reconstruction R(v)',title='One shared AE parameter changes');axes[0].legend(fontsize=9)
    axes[1].plot(x,np.abs((1-d['a_after_d'])*x),color=BLUE)
    for xx,label,col in [(d['real'],'Real',GREEN),(d['fake'],'Fake before G',ORANGE),(d['fake_after_g'],'Fake after G',GRAY)]:
        yy=abs((1-d['a_after_d'])*xx);axes[1].scatter(xx,yy,color=col,label=f'{label}: {xx:g}',zorder=3)
    axes[1].axhline(d['margin'],color=GRAY,ls='--',label='Margin')
    axes[1].annotate('',(d['fake_after_g'],d['g_loss_after_g']),(d['fake'],d['fake_energy_after_d']),arrowprops={'arrowstyle':'->','color':ORANGE})
    axes[1].set(xlabel='Input v',ylabel='L2 reconstruction energy',title='G follows the updated energy');axes[1].legend(fontsize=9,loc='upper left')
    for ax in axes:grid(ax)
    return finish(fig,'one-update',publish)
def pointwise(v,publish=True):
    m=v['pointwise']['margin'];y=np.linspace(0,1.5*m,400)
    fig,ax=plt.subplots(figsize=(7.5,4.5),layout='constrained')
    for a,b,col in [(.1,.4,ORANGE),(.4,.1,BLUE),(.2,.2,GREEN)]:
        ax.plot(y,a*y+b*np.maximum(0,m-y),label=f'p = {a:g}, q = {b:g}',color=col)
    ax.axvline(m,ls='--',color=GRAY);ax.set(xlabel='Chosen energy D(x)',ylabel='p D(x) + q max(0, m - D(x))',title='Choose the energy at one fixed location');ax.legend();grid(ax)
    return finish(fig,'pointwise-optimum',publish)
def unbounded(v,publish=True):
    a=np.linspace(-10,.9,400);er=np.abs(1-a);ef=3*er;m=v['one_step']['margin']
    fig,ax=plt.subplots(figsize=(7.5,4.4),layout='constrained')
    ax.plot(a,er-ef,color=ORANGE,label='Real energy - fake energy');ax.plot(a,er+np.maximum(0,m-ef),color=BLUE,label='Real energy + hinge')
    ax.axhline(0,color=GRAY,lw=.7);ax.set(xlabel='AE parameter a in R(v) = a v',ylabel='Discriminator loss',title='Increasing all errors can reward the unbounded objective');ax.legend();grid(ax)
    return finish(fig,'unbounded-vs-hinge',publish)
def pt_angles(v,publish=True):
    a=np.linspace(0,np.pi,361);degrees=a*180/np.pi
    fig,ax=plt.subplots(figsize=(7.5,4.5),layout='constrained')
    ax.plot(degrees,np.cos(a),color=GRAY,label='Mean cosine');ax.plot(degrees,np.cos(a)**2,color=BLUE,label='Paper pull-away: cosine squared')
    ax.scatter([0,90,180],[1,0,1],color=BLUE,zorder=4)
    ax.set(xlabel='Angle between two nonzero embeddings (degrees)',ylabel='Penalty',title='Opposite directions still receive PT = 1',xticks=[0,45,90,135,180]);ax.axhline(0,color=GRAY,lw=.6);ax.legend();grid(ax)
    return finish(fig,'pt-angle',publish)
def pt_vectors(v,publish=True):
    fig,axes=plt.subplots(1,3,figsize=(9,3.5),layout='constrained')
    for ax,name in zip(axes,['parallel','opposite','orthogonal']):
        case=v['pull_away_cases'][name]
        for i,e in enumerate(case['embeddings']):
            off=(i-.5)*.04
            ax.annotate('',xy=(e[0],e[1]+off),xytext=(0,off),arrowprops={'arrowstyle':'->','lw':2,'color':[BLUE,ORANGE][i]})
        ax.set(xlim=(-1.2,1.2),ylim=(-1.2,1.2),aspect='equal',title=f"{name.title()}\nPT = {case['paper_pt']:.0f}",xticks=[-1,0,1],yticks=[-1,0,1])
        ax.axhline(0,color=GRAY,lw=.5);ax.axvline(0,color=GRAY,lw=.5);grid(ax)
    return finish(fig,'pt-vectors',publish)
def magan(v,publish=True):
    rows=v['magan_v3']['epochs'];x=[r['epoch'] for r in rows]
    fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
    ax.plot(x,[r['real'] for r in rows],'o-',color=GREEN,label='Epoch mean real energy')
    ax.plot(x,[r['fake'] for r in rows],'o-',color=ORANGE,label='Epoch mean fake energy')
    ax.step(x,[r['margin_after'] for r in rows],where='post',color=BLUE,lw=2,label='Margin after each epoch (v3)')
    changed=[r for r in rows if r['updated']]
    ax.scatter([r['epoch'] for r in changed],[r['margin_after'] for r in changed],s=100,facecolors='none',edgecolors='red',label='All three conditions hold',zorder=4)
    ax.step(x,[r['margin_after'] for r in v['magan_v1']['epochs']],where='post',ls=':',color=GRAY,label='v1: strict increase required')
    ax.set(xlabel='Epoch',ylabel='Energy / margin',title='Margin updates follow the three conditions',xticks=x);ax.legend(fontsize=9);grid(ax)
    return finish(fig,'magan-epochs',publish)
def boxes(v,publish=True):
    d=v['boxes'];fig,ax=plt.subplots(figsize=(5.5,5),layout='constrained')
    for key,col,label in [('a',GREEN,'True box'),('b',ORANGE,'Candidate box')]:
        a=d[key];ax.add_patch(Rectangle(a[:2],a[2]-a[0],a[3]-a[1],fill=False,lw=2.5,color=col,label=label))
    aa=np.array(d['a']);bb=np.array(d['b']);corner=np.maximum(aa[:2],bb[:2]);sides=np.maximum(0.,np.minimum(aa[2:],bb[2:])-corner)
    ax.add_patch(Rectangle(corner,*sides,facecolor=BLUE,alpha=.16))
    ax.set(xlim=(min(aa[0],bb[0])-.3,max(aa[2],bb[2])+.4),ylim=(min(aa[1],bb[1])-.3,max(aa[3],bb[3])+.4),aspect='equal',xlabel='x',ylabel='y',title=f"IoU = {d['intersection']:g} / {d['union']:g} = {d['iou']:.4f}");ax.legend();grid(ax)
    return finish(fig,'structured-boxes',publish)
def ls_margin(v,publish=True):
    d=v['loss_sensitive_far'];dist=np.linspace(0,1.3,200)
    loss=d['real_energy']+d['weight']*np.maximum(0,dist+d['real_energy']-d['fake_energy'])
    fig,ax=plt.subplots(figsize=(7.3,4.3),layout='constrained');ax.plot(dist,loss,color=BLUE)
    for key,col in [('loss_sensitive_near',GREEN),('loss_sensitive_far',ORANGE)]:
        r=v[key];ax.scatter(r['distance'],r['d_loss'],color=col,zorder=3);ax.annotate(f"distance {r['distance']:g}\nloss {r['d_loss']:g}",(r['distance'],r['d_loss']),xytext=(8,8),textcoords='offset points',bbox={'facecolor':'white','edgecolor':'none','pad':1,'alpha':.94})
    ax.set(xlabel='Pairwise distance Delta(real, fake)',ylabel='Discriminator loss',title='The required loss gap grows with distance',ylim=(0,2.8));grid(ax)
    return finish(fig,'loss-sensitive-margin',publish)
def began(v,publish=True):
    d=v['began'];rows=d['steps'];x=[r['step'] for r in rows]
    fig,axes=plt.subplots(3,1,figsize=(7.8,8),layout='constrained')
    axes[0].plot(x,[r['real'] for r in rows],'o-',color=GREEN,label='Real energy');axes[0].plot(x,[r['fake'] for r in rows],'o-',color=ORANGE,label='Fake energy')
    axes[0].plot(x,[d['gamma']*r['real'] for r in rows],':',color=BLUE,label='Target gamma * real')
    axes[0].set(ylabel='Energy',title=f"BEGAN feedback: gamma={d['gamma']:g}, gain={d['gain']:g}");axes[0].legend(fontsize=9)
    axes[1].plot([0]+x,[d['k0']]+[r['k_after'] for r in rows],'o-',color=BLUE);axes[1].set(ylabel='k after update')
    axes[2].plot(x,[r['global_measure'] for r in rows],'s-',color=GRAY);axes[2].set(ylabel='M global',xlabel='Step')
    for ax in axes:
        ax.set_xlim(-.25,max(x)+.25);ax.set_xticks(range(max(x)+1));grid(ax)
    return finish(fig,'began-controller',publish)
def mean_distribution(v,publish=True):
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    x=np.array([0,1,2]);axes[0].bar(x-.15,[.5,0,.5],.3,color=GREEN,label='Real energy');axes[0].bar(x+.15,[0,1,0],.3,color=ORANGE,label='Generated energy')
    axes[0].set(xlabel='Energy value',ylabel='Probability',xticks=x,title='Mean gap = 0; W1 = 1')
    x=np.array([-1,1]);axes[1].bar(x-.15,[.5,.5],.3,color=GREEN,label='Real data');axes[1].bar(x+.15,[0,1],.3,color=ORANGE,label='Generated data')
    axes[1].set(xlabel='Data location',xticks=x,title='Energy x squared: both are always 1')
    for ax in axes:ax.legend(fontsize=9);grid(ax)
    return finish(fig,'energy-statistics',publish)
def interpolation(v,publish=True):
    d=v['interpolation'];a=np.array(d['generated_points']);b=np.array(d['direct_output_interpolation'])
    fig,ax=plt.subplots(figsize=(6.6,5),layout='constrained')
    z=np.linspace(d['z'][0],d['z'][-1],200);ax.plot(z,z*z,color=BLUE,label='Decode linearly interpolated z')
    ax.plot(b[:,0],b[:,1],'s--',color=ORANGE,label='Linearly interpolate outputs');ax.scatter(a[:,0],a[:,1],color=BLUE,zorder=4)
    for alpha,(xx,yy) in zip(d['alpha'],a):ax.annotate(f'{alpha:g}',(xx,yy),xytext=(7,-13),textcoords='offset points',fontsize=9,bbox={'facecolor':'white','edgecolor':'none','pad':1,'alpha':.94})
    ax.set(xlabel='First output coordinate',ylabel='Second output coordinate',title='G(z) = (z, z squared); labels show alpha',ylim=(min(float((z*z).min()),float(b[:,1].min()))-.15,max(float((z*z).max()),float(b[:,1].max()))+.3));ax.legend(loc='upper center',fontsize=9);grid(ax)
    return finish(fig,'latent-interpolation',publish)
def moving_d(v,publish=True):
    d=v['moving_d'];fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained');x=np.arange(2)
    axes[0].bar(x-.18,d['q_before'],.36,color=GRAY,label='q before');axes[0].bar(x+.18,d['q_after'],.36,color=ORANGE,label='q after')
    axes[0].axhline(.5,color=GREEN,ls='--',label='Real p');axes[0].set(xticks=x,xticklabels=['A','B'],ylabel='Probability',title='Move generated probability');axes[0].legend(fontsize=9)
    vals=[d[k] for k in ['old_generator_old_d','new_generator_old_d','new_generator_new_d']]
    bars=axes[1].bar(['Old G\nold D','New G\nold D','New G\nnew D'],vals,color=[GRAY,BLUE,ORANGE]);axes[1].bar_label(bars,fmt='%.2f',padding=3)
    axes[1].set(ylabel='Expected fake energy',ylim=(0,max(vals)*1.25),title='Reoptimizing D changes the score')
    for ax in axes:grid(ax)
    return finish(fig,'moving-discriminator',publish)
PLOTS=[classifier_energy,energy_norms,hinge,scalar_step,pointwise,unbounded,pt_angles,pt_vectors,magan,boxes,ls_margin,began,mean_distribution,interpolation,moving_d]
if __name__=='__main__':
    v=all_examples();paths=[str(f(v,publish=False)).replace('\\','/') for f in PLOTS]
    (BASE/'outputs/numerical-figures.json').write_text(json.dumps(paths,indent=2),encoding='utf-8')
    print(json.dumps({'figures':len(paths),'paths':paths}))
