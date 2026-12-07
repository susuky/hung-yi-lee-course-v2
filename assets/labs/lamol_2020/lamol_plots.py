from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

COLORS=['#3869a6','#a36529','#17876f']
LABELS={'qa_only':'QA only','qa_plus_lm':'QA + LM','lamol':'LAMOL replay'}


def plot_all(config,result,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    paths=[]
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'figure.facecolor':'white','axes.facecolor':'white'})
    fig,axes=plt.subplots(3,1,figsize=(10.5,10),sharex=True,constrained_layout=True)
    for bi,branch in enumerate(result['Q04']['branches']):
        for ti,ax in enumerate(axes):
            ys=[branch['stages'][0]['before'][ti]['target_probability']]+[r['evaluation_after'][ti]['target_probability'] for r in branch['updates']]
            ax.plot(range(len(ys)),ys,label=LABELS[branch['mode']],color=COLORS[bi],linewidth=2)
            ax.set_ylabel('P(target token)');ax.set_ylim(0,1);ax.set_title('Task '+config['tasks'][ti]['name']+' · target '+config['tasks'][ti]['example']['answer'][0],loc='left')
            ax.grid(axis='y',alpha=.25)
    boundaries=np.cumsum(config['steps_per_task'])
    for ax in axes:
        for b in boundaries[:-1]:ax.axvline(b,color='#777777',linestyle=':',linewidth=1)
    axes[0].legend(loc='lower left');axes[-1].set_xlabel('SGD updates · A, then B, then C')
    path=folder/'training-probabilities.png';fig.savefig(path,dpi=150,bbox_inches='tight');paths.append(path);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    q=result['Q05'];rows=q['rows'];x=[r['task'] for r in rows]
    axes[0].semilogy(x,[r['shared'][0] for r in rows],'o-',label='Shared GEN',color=COLORS[0])
    axes[0].semilogy(x,[r['task_specific'][0] for r in rows],'s-',label='Task-specific GEN',color=COLORS[2])
    axes[0].set(xlabel='Number of tasks learned',ylabel='Share of first task (log scale)',title='First-task share, gamma='+str(q['gamma']))
    axes[0].set_xticks(x);axes[0].grid(alpha=.25);axes[0].legend()
    last=rows[-1];xs=np.arange(len(last['shared']))
    axes[1].bar(xs-.18,last['shared'],.36,label='Shared GEN',color=COLORS[0]);axes[1].bar(xs+.18,last['task_specific'],.36,label='Task-specific GEN',color=COLORS[2])
    axes[1].set_xticks(xs,[str(i+1) for i in xs]);axes[1].set(xlabel='Task',ylabel='Share of combined training data',title='Final mixture');axes[1].legend()
    path=folder/'replay-distribution.png';fig.savefig(path,dpi=150,bbox_inches='tight');paths.append(path);plt.close(fig)

    fig,ax=plt.subplots(figsize=(11.5,6),constrained_layout=True)
    rows=result['Q06']['five_tasks'];ys=np.arange(len(rows))
    ax.barh(ys-.17,[r['forward'] for r in rows],.34,label='Large to small',color=COLORS[0])
    ax.barh(ys+.17,[r['reverse'] for r in rows],.34,label='Small to large',color=COLORS[2])
    ax.set_yticks(ys,[r['method'] for r in rows]);ax.invert_yaxis();ax.set_xlim(0,85)
    ax.set_xlabel('Mean score across five tasks');ax.set_title('Original paper Tables 4 and 6',loc='left');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2,frameon=False);ax.grid(axis='x',alpha=.2)
    for i,r in enumerate(rows):
        ax.text(r['forward']+.5,i-.17,str(r['forward']),va='center',fontsize=9)
        ax.text(r['reverse']+.5,i+.17,str(r['reverse']),va='center',fontsize=9)
    path=folder/'paper-order-comparison.png';fig.savefig(path,dpi=150,bbox_inches='tight');paths.append(path);plt.close(fig)

    q=result['Q02'];m=config['model'];arrs=[np.asarray(q['qa']['gradient']),config['lm_lambda']*np.asarray(q['lm']['gradient']),np.asarray(q['gradient'])]
    vmax=max(float(np.abs(a).max()) for a in arrs)
    fig,axes=plt.subplots(1,3,figsize=(15,8.5),sharey=True,constrained_layout=True)
    for ax,a,title in zip(axes,arrs,['QA gradient','lambda × LM gradient','Sum gradient']):
        im=ax.imshow(a,cmap='RdBu_r',vmin=-vmax,vmax=vmax,aspect='auto');ax.set_title(title)
        ax.set_xticks(range(8),m['vocab'],rotation=45,ha='right');ax.set_yticks(range(15),m['feature_names'])
    fig.colorbar(im,ax=axes,shrink=.75,label='Derivative with respect to parameter')
    path=folder/'shared-gradients.png';fig.savefig(path,dpi=150,bbox_inches='tight');paths.append(path);plt.close(fig)
    return [str(p) for p in paths]
