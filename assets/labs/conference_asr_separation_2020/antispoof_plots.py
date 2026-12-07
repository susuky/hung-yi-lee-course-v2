from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def make_plots(c,r,dest):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True);paths=[]
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#176a7b','#c56b34','#6b5599','#618342']
    def finish(fig,name):
        fig.savefig(dest/(name+'.png'),dpi=160,bbox_inches='tight',facecolor='white')
        plt.close(fig);paths.append(dest/(name+'.png'))

    a=r['D01']['targeted_descent'];steps=np.arange(len(a['trace'])+1)
    probs=[a['initial']['p_bonafide']]+[s['after']['p_bonafide'] for s in a['trace']]
    losses=[a['initial']['loss']]+[s['after']['loss'] for s in a['trace']]
    fig,axes=plt.subplots(1,3,figsize=(13,4.4),layout='constrained')
    axes[0].plot(steps,probs,'o-',color=colors[0],label='P(bona fide)')
    axes[0].axhline(.5,ls='--',color='#888',lw=1,label='decision threshold')
    axes[0].set(xlabel='PGD step',ylabel='Probability',ylim=(0,1),title='Target = '+str(c['D01']['target']))
    axes[0].legend(loc='best',fontsize=9)
    plus=[a['initial']['loss']]+[s['candidate']['loss'] for s in r['D01']['plus_with_decrease_test']]
    axes[1].plot(steps,losses,'o-',color=colors[0],label='Minus-sign updates')
    axes[1].plot(steps,plus,'s--',color=colors[1],label='Plus-sign proposals')
    axes[1].set(xlabel='PGD step',ylabel='Target binary cross-entropy',title='Choose the loss direction')
    axes[1].legend(fontsize=9)
    norms=[0]+[s['linf'] for s in a['trace']]
    axes[2].plot(steps,norms,'o-',color=colors[2])
    axes[2].axhline(c['D01']['epsilon'],ls='--',color='#888',label='epsilon')
    axes[2].set(xlabel='PGD step',ylabel='Maximum absolute perturbation',title='Projection around original x')
    axes[2].set_ylim(0,c['D01']['epsilon']*1.2);axes[2].legend(fontsize=9)
    for ax in axes:ax.set_xticks(steps);ax.grid(alpha=.2)
    finish(fig,'pgd-direction')

    arrays=[np.asarray(c['D02']['spectrogram'])]+[np.asarray(r['D02']['outputs'][k]) for k in ['mean','gaussian','median']]
    names=['Input (5 x 5)','Mean (valid)','Gaussian (valid)','Median (valid)']
    low=min(float(a.min()) for a in arrays);high=max(float(a.max()) for a in arrays)
    fig,axes=plt.subplots(1,4,figsize=(13.8,4.5),layout='constrained')
    for ax,a,name in zip(axes,arrays,names):
        im=ax.imshow(a,cmap='viridis',vmin=low,vmax=high)
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                ax.text(j,i,format(a[i,j],'.3g'),ha='center',va='center',color='white' if (a[i,j]-low)/(high-low)<.55 else 'black',fontsize=10)
        ax.set(xticks=range(a.shape[1]),yticks=range(a.shape[0]),xlabel='Column',ylabel='Row',title=name)
    fig.colorbar(im,ax=axes,shrink=.76,label='Feature value (shared scale)')
    finish(fig,'three-filters')

    e=r['D03']['evaluations'];x=np.arange(3)
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.8),layout='constrained')
    b1=axes[0].bar(x-.18,[v['unfiltered']['p_bonafide'] for v in e],.36,color=colors[0],label='Classifier')
    b2=axes[0].bar(x+.18,[v['filtered']['p_bonafide'] for v in e],.36,color=colors[1],label='Mean filter + classifier')
    for bars in [b1,b2]:
        for bar in bars:
            height=bar.get_height()
            near_threshold=abs(height-.5)<.065
            axes[0].text(bar.get_x()+bar.get_width()/2,height-.035 if near_threshold else height+.013,
                         f'{height:.3f}',ha='center',va='top' if near_threshold else 'bottom',
                         color='white' if near_threshold else 'black',fontsize=9)
    axes[0].axhline(.5,color='#888',ls='--',lw=1)
    axes[0].set(xticks=x,xticklabels=['Original','Base attack','Filter-aware attack'],ylim=(0,1.08),yticks=np.linspace(0,1,6),ylabel='P(bona fide)',title='The attack objective includes a pipeline')
    axes[0].legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=2,fontsize=9)
    idx=np.arange(9)
    axes[1].bar(idx-.18,c['D03']['w'],.36,label='w',color=colors[0])
    axes[1].bar(idx+.18,r['D03']['effective_weight'],.36,label='S transpose @ w',color=colors[1])
    axes[1].axhline(0,color='#555',lw=.8)
    axes[1].set(xticks=idx,xlabel='Input coordinate',ylabel='Effective linear weight',title='The gradient changes through smoothing')
    axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=2,fontsize=9)
    finish(fig,'filter-aware-gradient')

    trace=r['D04']['trace'];k=np.arange(1,len(trace)+1)
    fig,axes=plt.subplots(1,2,figsize=(12.8,5),layout='constrained')
    for key,label,col,style in [('clean','Clean mean BCE',colors[0],'o-'),('adversarial','Adversarial mean BCE',colors[1],'s-')]:
        axes[0].plot(k,[s[key]['loss'] for s in trace],style,color=col,label=label)
    axes[0].plot(k,[s['loss'] for s in trace],'o--',color=colors[2],label='Mixed, before update')
    axes[0].plot(k,[s['after_fixed_batch_loss'] for s in trace],'s--',color=colors[3],label='Mixed, after fixed-batch update')
    axes[0].set(xticks=k,xlabel='Outer training step',ylabel='Binary cross-entropy',title='Generate attacks, then update parameters')
    axes[0].legend(loc='upper center',bbox_to_anchor=(.5,-.16),fontsize=9,ncol=2)
    params=np.asarray([c['D04']['w']+[c['D04']['b']]]+[s['after_w']+[s['after_b']] for s in trace])
    for i in range(4):axes[1].plot(range(len(params)),params[:,i],'o-',color=colors[i],label=['w0','w1','w2','b'][i])
    axes[1].set(xticks=range(len(params)),xlabel='Completed outer updates',ylabel='Parameter value',title='All four trainable parameters')
    axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=4,fontsize=9)
    for ax in axes:ax.grid(alpha=.2)
    finish(fig,'adversarial-training')
    return paths
