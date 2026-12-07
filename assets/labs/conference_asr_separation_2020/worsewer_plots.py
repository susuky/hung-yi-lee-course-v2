from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def make_plots(config, results, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    paths=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    c,r=config['W03'],results['W03']
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.6),layout='constrained')
    E=np.asarray(c['embeddings']);ax=axes[0]
    ax.scatter(E[:,0],E[:,1],c='#8b5e3c',s=50,label='Fixed word vectors')
    for word,xy in zip(c['labels'],E):ax.annotate(word,xy,xytext=(6,8),textcoords='offset points')
    for label,xy,color in [('Initial e',r['projected'],'#273b53'),('After CD',r['methods']['CD']['updated_projected'],'#3478bb'),('After CS',r['methods']['CS']['updated_projected'],'#d17c19')]:
        ax.arrow(0,0,*xy,width=.008,head_width=.055,length_includes_head=True,color=color,label=label)
    ax.axhline(0,color='#ddd',lw=1);ax.axvline(0,color='#ddd',lw=1)
    ax.set(xlim=(-1.22,1.4),ylim=(-.45,1.35),xlabel='Dimension 0',ylabel='Dimension 1',title='Fixed vectors and head updates',aspect='equal')
    ax.legend(loc='lower left',fontsize=9)
    before=[r['methods'][m]['loss'] for m in ['CD','CS']]
    after=[r['methods'][m]['updated_loss'] for m in ['CD','CS']]
    axes[1].bar(np.arange(2)-.17,before,.32,label='Before',color='#a6b5c6')
    axes[1].bar(np.arange(2)+.17,after,.32,label='After one update',color='#23846b')
    axes[1].set(xticks=[0,1],xticklabels=['CD objective','CS objective'],ylabel='Objective value',title='Each objective before and after')
    axes[1].legend()
    for i,(a,b) in enumerate(zip(before,after)):
        axes[1].text(i-.17,a,f'{a:.4f}',ha='center',va='bottom',fontsize=9)
        axes[1].text(i+.17,b,f'{b:.4f}',ha='center',va='bottom',fontsize=9)
    axes[1].set_ylim(0,max(before+after)*1.22)
    path=output/'cosine-head.png';fig.savefig(path,dpi=160);plt.close(fig);paths.append(path)

    c,r=config['W04'],results['W04']
    fig,ax=plt.subplots(figsize=(9.5,4.7),layout='constrained')
    n=len(r['temperature_rows']);width=.75/n;x=np.arange(len(c['labels']))
    colors=['#367f9b','#d18a2a','#76609b']
    for i,row in enumerate(r['temperature_rows']):
        ax.bar(x+(i-(n-1)/2)*width,row['probabilities'],width,label=f"tau = {row['temperature']}",color=colors[i%len(colors)])
    ax.set(xticks=x,xticklabels=c['labels'],ylim=(0,1),ylabel='Probability',xlabel='Fixed vocabulary',title='Temperature changes confidence; rankings stay fixed')
    ax.legend();path=output/'temperature.png';fig.savefig(path,dpi=160);plt.close(fig);paths.append(path)

    c,r=config['W05'],results['W05'];b=r['before']
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for ax,key,title in [(axes[0,0],'speech_attention','Speech attention'),(axes[0,1],'source_attention','Source-state attention')]:
        vals=b[key];ax.bar(range(len(vals)),vals,color='#367f9b')
        ax.set(xticks=list(range(len(vals))),xlabel='Memory position',ylabel='Weight',ylim=(0,1),title=title)
        for i,v in enumerate(vals):ax.text(i,v,f'{v:.4f}',ha='center',va='bottom')
    values=[b['loss'],r['after']['loss']]
    axes[0,2].bar([0,1],values,color=['#a6b5c6','#23846b'])
    axes[0,2].set(xticks=[0,1],xticklabels=['Before','After'],ylabel='Total weighted loss',title='One joint update',ylim=(0,max(values)*1.22))
    for i,v in enumerate(values):axes[0,2].text(i,v,f'{v:.4f}',ha='center',va='bottom')
    keys=['source_states_source','source_states_target','source_states']
    vmax=max(abs(np.asarray(b['gradients'][key])).max() for key in keys)
    for ax,key,title in zip(axes[1],keys,['Source loss gradient','Translation loss gradient','Sum of both gradients']):
        a=np.asarray(b['gradients'][key]);im=ax.imshow(a,cmap='RdBu_r',vmin=-vmax,vmax=vmax,aspect='auto')
        ax.set(xticks=[0,1],yticks=[0,1],xlabel='State dimension',ylabel='Source position',title=title)
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):ax.text(j,i,f'{a[i,j]:.4f}',ha='center',va='center',color='white' if abs(a[i,j])>.55*vmax else '#1a2633')
        fig.colorbar(im,ax=ax,shrink=.85)
    path=output/'triangle-gradients.png';fig.savefig(path,dpi=160);plt.close(fig);paths.append(path)

    c,r=config['W06'],results['W06'];Y=np.asarray(r['target_normalized'])
    fig,axes=plt.subplots(1,2,figsize=(10.8,5.2),layout='constrained')
    for ax,X,title in [(axes[0],np.asarray(r['source_normalized']),'Before mapping'),(axes[1],np.asarray(r['mapped_source']),'After Procrustes mapping')]:
        ax.scatter(X[:,0],X[:,1],s=60,marker='o',facecolors='none',edgecolors='#367f9b',linewidths=2,label='Source')
        ax.scatter(Y[:,0],Y[:,1],s=55,marker='x',color='#b35b30',label='Target')
        for i,(x,y) in enumerate(zip(X,Y)):
            ax.plot([x[0],y[0]],[x[1],y[1]],color='#a5b4bf',lw=1,zorder=0)
            ax.annotate(str(i),y,xytext=(7,8),textcoords='offset points',color='#7b3a18')
        ax.add_patch(plt.Circle((0,0),1,fill=False,color='#ddd',linestyle='--'))
        ax.axhline(0,color='#eee');ax.axvline(0,color='#eee')
        ax.set(xlim=(-1.3,1.3),ylim=(-1.3,1.3),xlabel='Dimension 0',ylabel='Dimension 1',title=title,aspect='equal')
        ax.legend(loc='lower right',fontsize=9)
    fig.suptitle('Known pairs 0-2 fit the mapping; pairs 3-5 evaluate retrieval',fontsize=12)
    path=output/'procrustes.png';fig.savefig(path,dpi=160);plt.close(fig);paths.append(path)
    return paths
