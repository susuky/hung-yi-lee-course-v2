"""Rebuild the lesson's figures from explicit examples and saved training outputs."""
from pathlib import Path
import argparse,json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image
import numerics
import train_unrolled as train
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs'
WEB=ROOT.parents[1]/'assets/figures/gan-ensemble-2017'
COLORS=['#176e9e','#c24f36','#5a854b']
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white','axes.titlepad':12})
def save(fig,name):
    OUT.mkdir(exist_ok=True);fig.savefig(OUT/(name+'.png'),dpi=150,bbox_inches='tight')
    if (ROOT.parents[1]/'assets').exists():
        WEB.mkdir(parents=True,exist_ok=True)
        Image.open(OUT/(name+'.png')).convert('RGB').save(WEB/(name+'.webp'),quality=89)
    plt.close(fig)
def examples(params=None):
    r=numerics.report(params);names=[]
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    ax[0].bar([-2,2],[.5,.5],width=.6,color=COLORS[:2]);ax[0].set(title='Select one generator per sample',xlabel='Generated value',ylabel='Probability',xticks=[-2,0,2],ylim=(0,1.1))
    ax[1].bar([0],[1],width=.6,color=COLORS[2]);ax[1].set(title='Average the two outputs',xlabel='Generated value',xticks=[-2,0,2],xlim=(-2.7,2.7),ylim=(0,1.1))
    name='example-mixture-vs-average';save(fig,name);names.append(name)
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    x=np.array([-1,0,1]);ax[0].bar(x-.15,[.5,0,.5],width=.3,label='Real');ax[0].bar(x+.15,[0,1,0],width=.3,label='Generated')
    ax[0].set(xticks=x,ylim=(0,1.2),xlabel='x',ylabel='Probability',title='Same mean, different support');ax[0].legend()
    ax[1].bar(['Linear tests','Add |x| test','JS divergence'],[0,1,math.log(2)],color=COLORS)
    ax[1].set(ylim=(0,1.2),ylabel='Distance',title='The permitted tests change the answer')
    for i,v in enumerate([0,1,math.log(2)]):ax[1].text(i,v+.04,f'{v:.4f}',ha='center')
    name='example-bounded-tests';save(fig,name);names.append(name)
    p=r['parameters'];a=np.array(p['mix_weights']);b=np.array(p['discriminator_weights']);F=np.array(p['payoff'])
    fig,ax=plt.subplots(1,3,figsize=(13,3.6),layout='constrained')
    for axis,matrix,title in [(ax[0],F,'Payoff F (D maximizes)'),(ax[1],a[:,None]*F*b[None,:],f'Weighted terms; total = {r["mix"]["value"]:.4f}')]:
        axis.imshow(matrix,cmap='RdBu_r',vmin=-3,vmax=3)
        for (i,j),v in np.ndenumerate(matrix):axis.text(j,i,f'{v:.3f}',ha='center',va='center',bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
        axis.set(xticks=[0,1],xticklabels=['D1','D2'],yticks=[0,1],yticklabels=['G1','G2'],title=title)
    ax[2].bar(['G logit 1','G logit 2','D logit 1','D logit 2'],r['mix']['generator_logit_gradient']+r['mix']['discriminator_logit_gradient'],color=[COLORS[0]]*2+[COLORS[1]]*2)
    ax[2].axhline(0,color='#666',lw=.8);ax[2].tick_params(axis='x',rotation=30);ax[2].set(title='Derivatives of the same payoff',ylabel='Derivative')
    name='example-mix-payoff';save(fig,name);names.append(name)
    ada=r['adagan'];x=np.arange(len(p['data']))
    fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    ax[0].bar(x,ada['scaled_ratio'],color=COLORS[0]);ax[0].axhline(ada['lambda_star'],label=f'lambda = {ada["lambda_star"]:.5f}',color=COLORS[1],ls='--')
    ax[0].set(xticks=x,xlabel='Region',ylabel='(1-beta) q / p',title='Keep the mass below the threshold');ax[0].legend()
    for i,(name,values,color) in enumerate([('Data',p['data'],'#333'),('Old model',p['old_model'],COLORS[0]),('New component',ada['new_component'],COLORS[1]),('Combined',ada['mixture'],COLORS[2])]):
        ax[1].bar(x+(i-1.5)*.18,values,width=.17,label=name,color=color)
    ax[1].set(xticks=x,xlabel='Region',ylabel='Probability',ylim=(0,max(p['old_model'])*1.48),title=f'AdaGAN beta = {ada["beta"]}');ax[1].legend(ncol=2,fontsize=9)
    name='example-adagan-weights';save(fig,name);names.append(name)
    rows=[numerics.scalar_unroll(p['scalar_g'],p['scalar_d'],p['virtual_learning_rate'],k) for k in range(6)]
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    ax[0].plot(range(6),[v['virtual_d'] for v in rows],'o-',color=COLORS[0]);ax[0].axhline(p['scalar_g'],ls='--',color='#777',label='D best response = g')
    ax[0].set(xlabel='Virtual steps K',ylabel='Virtual discriminator value',title='Follow D through its updates',xticks=range(6));ax[0].legend()
    for key,color in [('direct',COLORS[0]),('response',COLORS[1]),('total',COLORS[2])]:ax[1].plot(range(6),[v[key] for v in rows],'o-',label=key,color=color)
    ax[1].axhline(0,color='#777',lw=.8);ax[1].set(xlabel='Virtual steps K',ylabel='d f_K / d g',title='Differentiate both paths',xticks=range(6));ax[1].legend()
    name='example-unrolled-gradient';save(fig,name);names.append(name)
    fig,ax=plt.subplots(figsize=(7.4,3.4),layout='constrained')
    e=np.array([[.05,.1,.3,.4],[.2,.25,.08,.12]])
    ax.imshow(e,cmap='Blues',vmin=0,vmax=.5,aspect='auto')
    for i in range(2):
        for j in range(4):
            seen=(i==0 and j<2) or (i==1 and j>=2)
            ax.text(j,i,f'{e[i,j]:.2f}'+('\nSeen: exclude' if seen else '\nEligible'),ha='center',va='center',bbox=dict(facecolor='white',alpha=.88,edgecolor='none'),fontsize=11)
    ax.set(xticks=range(4),xticklabels=['D0','D1','D2','D3'],yticks=[0,1],yticklabels=['G0','G1'],title='GAM-II: evaluate on discriminators not met during training')
    name='example-gam-ii';save(fig,name);names.append(name)
    fig,ax=plt.subplots(figsize=(7.2,3.8),layout='constrained')
    m=r['message'];ax.bar(['Base loss','Competing','Conceding'],[m['base'],m['competing'],m['conceding']],color=COLORS)
    for i,k in enumerate(['base','competing','conceding']):ax.text(i,m[k]-.04,f'{m[k]:.5f}',ha='center',va='top')
    ax.set(ylim=(min(m['base'],m['competing'],m['conceding'])-.3,0),ylabel='Generator loss (minimize)',title=f'Message-passing objectives: D1={p["message_scores"][0]}, D2={p["message_scores"][1]}')
    name='example-message-objectives';save(fig,name);names.append(name)
    return names
def training():
    j=json.loads((OUT/'training-summary.json').read_text(encoding='utf-8'))
    if j['status']!='complete':raise RuntimeError('Original training still in progress')
    cfg=j['config'];z=np.load(OUT/'training-snapshots.npz');steps=train.SNAPSHOTS;c=z['centers'];names=[];metrics={}
    def plot_points(ax,x,limits,subtitle='',alpha=.18):
        ax.scatter(x[:,0],x[:,1],s=3,alpha=alpha,color=COLORS[0],rasterized=True)
        for i,(cx,cy) in enumerate(c):
            ax.add_patch(Circle((cx,cy),3*cfg['sigma'],fill=False,color='#c63e34',lw=.9))
            ax.text(cx*1.1,cy*1.1,str(i),ha='center',va='center',fontsize=8,bbox=dict(facecolor='white',alpha=.75,edgecolor='none',pad=.4))
        ax.set(xlim=limits,ylim=limits,aspect='equal',title=subtitle);ax.tick_params(labelsize=8)
    fig,ax=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
    old=train.centers(cfg,True)
    ax[0].scatter(old[:,0],old[:,1],s=[150]+[70]*6+[150],color=COLORS[1])
    for i,(x,y) in enumerate(old[:-1]):ax[0].text(x*1.15,y*1.15,'0 + 7' if i==0 else str(i),ha='center')
    ax[0].set(aspect='equal',xlim=(-1.4,1.4),ylim=(-1.4,1.4),title='2017 notebook: 8 components, 7 locations')
    plot_points(ax[1],z['real_eval'],(-1.3,1.3),'This experiment: 8 distinct centers',.3)
    name='training-data-geometry';save(fig,name);names.append(name)
    bounds=max(float(abs(z[key]).max()) for key in z.files if key.startswith('k'))*1.05
    fig,ax=plt.subplots(1,4,figsize=(15,4.2),layout='constrained')
    plot_points(ax[0],z['k0_step0'],(-bounds,bounds),'Shared initialization')
    for k in [0,1,2]:plot_points(ax[k+1],z[f'k{k}_step25000'],(-bounds,bounds),f'K={k}; paired update 25,000')
    name='training-global-view';save(fig,name);names.append(name)
    for k in [0,1,2]:
        fig,axes=plt.subplots(2,3,figsize=(11,7.3),layout='constrained')
        for ax,step in zip(axes.flat,steps):
            m=j['runs'][str(k)]['snapshots'][str(step)]
            plot_points(ax,z[f'k{k}_step{step}'],(-1.3,1.3),f'{step:,}: near {m["within_3sigma_count"]}/4096\noutside window {m["outside_zoom"]}')
        fig.suptitle(f'K={k}: same 4,096 latent inputs at every snapshot',fontsize=14)
        name=f'training-k{k}-trajectory';save(fig,name);names.append(name)
    fig,ax=plt.subplots(3,2,figsize=(11,10),layout='constrained')
    for k in [0,1,2]:
        m=j['runs'][str(k)]['snapshots']['25000']
        for axis,key,title,color in [(ax[k,0],'nearest_counts','All points: nearest center',COLORS[0]),(ax[k,1],'within_3sigma_counts','Only distance <= 0.03',COLORS[1])]:
            counts=m[key];axis.bar(range(8),counts,color=color);axis.set(xticks=range(8),ylabel=f'K={k}: count',title=title,ylim=(0,max(counts)*1.27+1))
            for i,v in enumerate(counts):axis.text(i,v+max(counts)*.035,str(v),ha='center',fontsize=9)
    name='training-mode-counts';save(fig,name);names.append(name)
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for k in [0,1,2]:
        ms=j['runs'][str(k)]['snapshots']
        for axis,key,scale,label in [(ax[0,0],'within_3sigma_fraction',100,'Near-center samples (%)'),(ax[0,1],'distance_mean',1,'Mean nearest-center distance'),(ax[1,0],'nearest_mode_kl_to_uniform',1,'KL of nearest labels to uniform'),(ax[1,1],'modes_with_near_samples',1,'Modes with >= 1 near point')]:
            axis.plot(steps,[ms[str(s)][key]*scale for s in steps],'o-',label=f'K={k}',color=COLORS[k]);axis.set(xlabel='Paired updates',ylabel=label);axis.legend()
    ax[1,1].set(ylim=(0,8.5),yticks=range(9))
    name='training-measures';save(fig,name);names.append(name)
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for k in [0,1,2]:
        h=np.genfromtxt(OUT/f'training-k{k}-history.csv',delimiter=',',names=True)
        for axis,col in zip(ax,['d_loss','g_loss']):
            window=250;curve=np.convolve(h[col],np.ones(window)/window,mode='valid')
            axis.plot(h['step'][window-1:],curve,label=f'K={k}',color=COLORS[k]);axis.set(xlabel='Paired updates',ylabel=col,title='250-step trailing mean');axis.legend()
    for axis in ax:axis.ticklabel_format(axis='y',style='plain',useOffset=False)
    ax[0].axhline(math.log(4),color='#777',ls='--',lw=.8);ax[1].axhline(-math.log(4),color='#777',ls='--',lw=.8)
    name='training-objectives';save(fig,name);names.append(name)
    fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
    for label,samples,color in [('Real',z['real_eval'],'#222')]+[(f'K={k}',z[f'k{k}_step25000'],COLORS[k]) for k in [0,1,2]]:
        d=np.linalg.norm(samples[:,None,:]-c[None,:,:],axis=2).min(1);d.sort()
        ax.plot(d,np.arange(1,len(d)+1)/len(d),label=label,color=color)
    ax.axvline(.03,color='#777',ls='--',label='Radius 3 sigma = 0.03')
    ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='Distance to nearest true center',ylabel='Fraction of samples within distance',title='Concentration around the true modes');ax.legend()
    name='training-distance-cdf';save(fig,name);names.append(name)
    checkpoints=[15000,20000,25000];indices=np.array_split(np.arange(4096),3)
    self_mix=np.concatenate([z[f'k0_step{step}'][ix] for step,ix in zip(checkpoints,indices)])
    average=np.mean(np.stack([z[f'k0_step{s}'] for s in checkpoints]),axis=0)
    metrics['real']=train.measure(z['real_eval'],cfg);metrics['self_ensemble']=train.measure(self_mix,cfg);metrics['averaged_outputs']=train.measure(average,cfg)
    metrics['self_ensemble'].update(checkpoints=checkpoints,component_counts=[len(ix) for ix in indices],total=4096)
    fig,ax=plt.subplots(1,3,figsize=(12,4.5),layout='constrained')
    for axis,x,label in [(ax[0],z['k0_step25000'],'K=0 final'),(ax[1],self_mix,'Self-ensemble: choose checkpoint'),(ax[2],average,'Average 3 checkpoint outputs')]:
        m=train.measure(x,cfg);plot_points(axis,x,(-1.3,1.3),f'{label}\nnear {m["within_3sigma_count"]}/4096; outside {m["outside_zoom"]}')
    name='training-self-ensemble';save(fig,name);names.append(name)
    metrics['plot_bounds']=dict(global_bounds=[-bounds,bounds],zoom=[-1.3,1.3])
    metrics['figures']=names
    (OUT/'training-derived.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return names
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--examples',action='store_true');parser.add_argument('--training',action='store_true');args=parser.parse_args()
    names=[]
    if args.examples:names+=examples()
    if args.training:names+=training()
    print(json.dumps(dict(figures=names,count=len(names)),ensure_ascii=False))
