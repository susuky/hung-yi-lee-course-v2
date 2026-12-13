from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
COLORS=['#146b77','#b85734','#8060a5','#45804c','#bd8a21','#42588f']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
def save(fig,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=150,bbox_inches='tight');plt.close(fig)
    return path
def attention(c,r,path):
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.5),layout='constrained')
    for ax,(key,title) in zip(axes,[('bidirectional','Bidirectional'),('causal_control','Causal control')]):
        a=np.asarray(r['J02'][key]['forward_backward']['attention'])
        im=ax.imshow(a,vmin=0,vmax=1,cmap='Blues')
        for i in range(4):
            for j in range(4):
                ax.text(j,i,f'{a[i,j]:.3f}',ha='center',va='center',color='white' if a[i,j]>.55 else '#183442')
        ax.set(xticks=range(4),yticks=range(4),xlabel='Key / value position',ylabel='Query position',title=title)
        fig.colorbar(im,ax=ax,shrink=.8,label='Attention probability')
    fig.suptitle('J02 · Same initial parameters, different visible context')
    return save(fig,path)
def mixture(c,r,path):
    fig,axes=plt.subplots(1,2,figsize=(11.2,4.7),layout='constrained')
    x=np.arange(3);width=.24
    init=np.asarray(c['J03']['weights'])
    raw=np.asarray(r['J03']['raw_weights']['after']['weights'])
    norm=np.asarray(r['J03']['softmax_weights']['after']['weights'])
    for off,y,label,color in [(-width,init,'Before',COLORS[0]),(0,raw,'Raw after',COLORS[1]),(width,norm,'Softmax after',COLORS[2])]:
        bars=axes[0].bar(x+off,y,width,label=label,color=color)
        axes[0].bar_label(bars,fmt='%.3f',fontsize=8,padding=3)
    axes[0].set(xticks=x,xticklabels=['Layer 1','Layer 2','Layer 3'],ylabel='Mixture weight',title='Weights after one SGD update')
    axes[0].set_ylim(min(0,float(min(raw.min(),norm.min()))-.05),float(max(init.max(),raw.max(),norm.max()))*1.25)
    axes[0].legend(loc='upper right',fontsize=8)
    for mode,name,color in [('raw_weights','Raw',COLORS[1]),('softmax_weights','Softmax',COLORS[2])]:
        rr=r['J03'][mode];ys=[rr['forward_backward']['loss'],rr['after']['loss']]
        axes[1].plot([0,1],ys,'o-',label=name,color=color)
        axes[1].annotate(f'{ys[1]:.6f}',(1,ys[1]),xytext=(-5,5),textcoords='offset points',ha='right',fontsize=8)
    axes[1].set(xticks=[0,1],xticklabels=['Before','After'],ylabel='Mean binary cross-entropy',title='Same starting prediction')
    axes[1].legend()
    fig.suptitle('J03 · Raw weights and softmax parameterization')
    return save(fig,path)
def training(c,r,path):
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.6),layout='constrained')
    pre=r['J04']['pretrain'];vals=[pre[0]['forward_backward']['loss']]+[v['after_loss'] for v in pre]
    axes[0].plot(range(len(vals)),vals,'o-',color=COLORS[0])
    axes[0].set(xlabel='Completed updates',ylabel='Selected-coordinate mean L1',title='Acoustic reconstruction',xticks=range(len(vals)))
    names={'frozen':'Frozen pretrained encoder','fine_tune':'Fine-tune pretrained encoder','from_initial_encoder':'Initial encoder + new head'}
    for i,(mode,v) in enumerate(r['J04']['downstream'].items()):
        tr=v['updates'];ys=[tr[0]['forward_backward']['loss']]+[t['after_loss'] for t in tr]
        axes[1].plot(range(len(ys)),ys,'o-',color=COLORS[i],label=names[mode],markersize=4)
    axes[1].set(xlabel='Completed updates',ylabel='Mean binary cross-entropy',title='Same labels, head initialization and step size',xticks=range(c['J04']['downstream_steps']+1))
    axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle('J04 · Pretraining and three downstream paths')
    return save(fig,path)
def budgets(c,r,path):
    fig,axes=plt.subplots(1,2,figsize=(12.8,5.5),layout='constrained')
    orig=c['J06']['original'];x=np.asarray(orig['phone_hours']);base=c['J06']['baseline']
    for i,(name,y) in enumerate(orig['phone_accuracy'].items()):
        axes[0].plot(x,y,'o-',label=name,color=COLORS[i],markersize=4)
    for i,row in enumerate(r['J06']['phone_comparisons']):
        axes[1].plot(x,row['difference_pp'],'o-',label=row['method'],color=COLORS[i],markersize=4)
    for ax in axes:
        ax.set_xscale('log');ax.set_xticks(x,[str(v) for v in x],rotation=35)
        ax.set_xlabel('Labeled hours (log scale)');ax.grid(alpha=.2)
    axes[0].set(ylabel='Phone accuracy (%)',title='All 36 values from the original figure')
    axes[0].legend(fontsize=8,ncol=2,loc='lower right')
    axes[1].set(ylabel='Accuracy difference (percentage points)',title=f'Compared with {base} at the same budget')
    axes[1].axhline(0,color='#607078',linewidth=.8)
    fig.suptitle('J06 · 360 h unlabeled pretraining; varying downstream labels')
    return save(fig,path)
def all_plots(c,r,folder):
    folder=Path(folder)
    return [fn(c,r,folder/(name+'.png')) for name,fn in [('attention',attention),('layer-mixture',mixture),('training',training),('label-budgets',budgets)]]
