from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def make_plots(c,r,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);paths=[]
    plt.rcParams.update({'font.size':11,'axes.titlesize':13,'axes.labelsize':11,
                         'figure.facecolor':'white','savefig.facecolor':'white'})
    def save(fig,name):
        path=out/(name+'.png')
        fig.savefig(path,dpi=150,bbox_inches='tight')
        plt.close(fig);paths.append(path)

    fig,axes=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    for ax,case in zip(axes,r['P01']['cases']):
        m=np.asarray(case['cost_matrix'])
        im=ax.imshow(m,cmap='Blues',vmin=0,vmax=float(m.max())*1.12)
        for (i,j),v in np.ndenumerate(m):
            ax.text(j,i,f'{v:.4f}',ha='center',va='center',
                    color='white' if v>float(m.max())*.65 else '#142b40')
        for i,j in enumerate(case['chosen']['permutation']):
            ax.scatter(j,i,s=1500,facecolors='none',edgecolors='#e67e22',linewidths=2.8)
        ax.set_xticks(range(m.shape[1]));ax.set_yticks(range(m.shape[0]))
        ax.set_xlabel('Source index');ax.set_ylabel('Output channel')
        ax.set_title(case['name']+'\nPIT mean MSE = '+format(case['chosen']['loss'],'.5f'))
        fig.colorbar(im,ax=ax,shrink=.78,label='Mean coordinate error')
    save(fig,'assignment-costs')

    fig,axes=plt.subplots(2,2,figsize=(11,6.7),constrained_layout=True)
    inputs=c['P02'];value=r['P02']
    for k,j in enumerate(value['chosen_permutation']):
        x=np.arange(len(inputs['sources'][j]))
        pair=value['all_pairs'][k][j]
        ax=axes[0,k]
        ax.plot(x,inputs['sources'][j],'o-',label='Source')
        ax.plot(x,inputs['predicted'][k],'s--',label='Prediction')
        ax.plot(x,pair['projection'],'d:',label='Projection onto source')
        ax.set_title(f'Output {k} -> source {j}\nScore = {pair["score_db"]:.3f} dB')
        ax.set_ylabel('Signal value');ax.set_xticks(x);ax.grid(alpha=.2)
        ax.legend(fontsize=9,loc='best')
        ax=axes[1,k]
        ax.axhline(0,color='#596b78',lw=1)
        ax.bar(x,pair['residual'],color='#d9773f',width=.55)
        for t,v in enumerate(pair['residual']):
            ax.annotate(f'{v:.4f}',(t,v),xytext=(0,5 if v>=0 else -5),
                        textcoords='offset points',ha='center',va='bottom' if v>=0 else 'top')
        span=max(abs(v) for v in pair['residual'])
        ax.set_ylim(-max(span*1.65,.1),max(span*1.65,.1))
        ax.set_xlabel('Coordinate');ax.set_ylabel('Residual')
        ax.set_xticks(x);ax.set_title('Residual energy = '+format(pair['residual_energy'],'.5f'))
    save(fig,'projection-waveforms')

    fig,axes=plt.subplots(1,2,figsize=(11.5,4.8),constrained_layout=True)
    rows=r['P04']['epochs'];ax=axes[0]
    ax.plot([z['epoch'] for z in rows[1:]],[z['adjacent_switches'] for z in rows[1:]],
            'o-',label='Different from previous epoch')
    ax.plot([z['epoch'] for z in rows],[z['reference_differences'] for z in rows],
            's--',label='Different from reference epoch '+str(r['P04']['reference_epoch']))
    ax.set_xticks([z['epoch'] for z in rows]);ax.set_yticks(range(len(rows[0]['labels'])+1))
    ax.set_ylim(-.2,len(rows[0]['labels'])+.4)
    ax.set_xlabel('Epoch');ax.set_ylabel('Mixtures with a changed assignment')
    ax.set_title('Two different comparisons');ax.grid(alpha=.2)
    ax.legend(loc='upper right',fontsize=9)
    ax=axes[1];x=np.linspace(-1.35,1.35,401)
    a=(x-1)**2;b=(x+1)**2
    ax.plot(x,a,'--',color='#457b9d',label='Identity: (t-1)^2')
    ax.plot(x,b,'--',color='#d88536',label='Swapped: (t+1)^2')
    ax.plot(x,np.minimum(a,b),color='#27313d',lw=2.5,label='PIT minimum')
    ax.scatter([0],[1],color='#a5323d',s=50,zorder=4)
    ax.annotate('Tie at t=0\nleft slope +2, right slope -2',(0,1),(.08,2.6),
                arrowprops={'arrowstyle':'->','color':'#a5323d'},fontsize=10)
    ax.set_xlabel('t');ax.set_ylabel('Mean squared error');ax.set_ylim(-.1,5.9)
    ax.set_title('The selected gradient changes branch')
    ax.legend(loc='upper right',fontsize=9);ax.grid(alpha=.2)
    save(fig,'switch-counts')

    fig,axes=plt.subplots(2,1,figsize=(11.8,7),sharex=True,constrained_layout=True)
    data=r['P05'];offset=0
    names=[('stage1','Stage 1: PIT','#386e9f'),('stage2','Stage 2: fixed, reset','#d07824'),
           ('stage3','Stage 3: PIT, continue','#26774b')]
    for key,label,color in names:
        phase=data[key];rows=phase['trace'];xx=np.arange(len(rows)+1)+offset
        yy=[rows[0]['before']['dynamic_pit_loss']]+[z['after']['dynamic_pit_loss'] for z in rows]
        axes[0].plot(xx,yy,'o-',label=label,color=color,markersize=4)
        valid=[z for z in rows if z['training_assignment_switches'] is not None]
        axes[1].plot([offset+z['step'] for z in valid],
                     [z['training_assignment_switches'] for z in valid],
                     'o-',color=color,label=label,markersize=5)
        if key=='stage2':
            axes[0].axvline(offset,color=color,linestyle=':',alpha=.7)
        offset+=len(rows)
    base=data['continuous_pit']['trace'];xx=np.arange(len(base)+1)
    yy=[base[0]['before']['dynamic_pit_loss']]+[z['after']['dynamic_pit_loss'] for z in base]
    axes[0].plot(xx,yy,'k--',label='Continuous PIT, same update budget',lw=1.8)
    axes[1].plot([z['step'] for z in base if z['training_assignment_switches'] is not None],
                 [z['training_assignment_switches'] for z in base if z['training_assignment_switches'] is not None],
                 'k--',lw=1.5,alpha=.75)
    axes[0].set_ylabel('Current dynamic PIT mean MSE')
    axes[0].set_title('Actual 18-parameter training: all updates')
    axes[0].legend(loc='upper right',fontsize=9);axes[0].grid(alpha=.2)
    axes[1].set_ylabel('Training-assignment switches')
    axes[1].set_xlabel('Completed full-batch GD updates')
    axes[1].set_yticks(range(len(c['P05']['sources'])+1))
    axes[1].set_ylim(-.2,len(c['P05']['sources'])+.2)
    axes[1].set_xticks(range(offset+1));axes[1].grid(alpha=.2)
    save(fig,'training-phases')
    return paths
