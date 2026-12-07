from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS={'maml':'#166b8f','fomaml':'#d17b23','multi':'#8658a6'}


def make_plots(c,r,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);paths=[]
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for ax,key,title in zip(axes,['probabilities','occupation_conditional'],['Model frame probabilities','Occupancy given target']):
        val=np.asarray(r['M01'][key]);im=ax.imshow(val,vmin=0,vmax=1,cmap='Blues',aspect='auto')
        ax.set_xticks(range(3),['blank','A','B']);ax.set_yticks(range(len(val)),range(len(val)));ax.set_xlabel('Symbol');ax.set_ylabel('Time index');ax.set_title(title)
        for i,row in enumerate(val):
            for j,v in enumerate(row):ax.text(j,i,f'{v:.3f}',ha='center',va='center',color='white' if v>.65 else '#162c3e')
        fig.colorbar(im,ax=ax,label='Probability',shrink=.85)
    fig.suptitle('CTC: all valid alignments contribute to the target',fontsize=14)
    path=out/'ctc-occupancy.png';fig.savefig(path,dpi=120);plt.close(fig);paths.append(path)

    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for ax,t in zip(axes,r['M03']['episode']['tasks']):
        x=np.arange(3);w=.2
        for dx,key,label,color in [(-1.5,'maml_encoder_via_encoder','Via adapted encoder','#166b8f'),(-.5,'maml_encoder_via_head','Via adapted head','#d17b23'),(.5,'maml_encoder_gradient','Full MAML','#3c8b64'),(1.5,'fomaml_encoder_gradient','FOMAML','#8658a6')]:
            ax.bar(x+dx*w,t[key],w,label=label,color=color)
        ax.axhline(0,color='#303b44',lw=.7);ax.set_xticks(x,['u0','u1','bias']);ax.set_ylabel('Gradient at the shared initial encoder');ax.set_title(t['name']);ax.legend(fontsize=9)
    fig.suptitle('The head adaptation contributes to the encoder meta-gradient',fontsize=14)
    path=out/'meta-gradients.png';fig.savefig(path,dpi=120);plt.close(fig);paths.append(path)

    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for method,z in r['M04']['methods'].items():
        x=[d['checkpoint'] for d in z['checkpoints']]
        axes[0].plot(x,[d['episode']['mean_train_loss'] for d in z['checkpoints']],'-o',color=COLORS[method],label=method)
        axes[1].plot(x,[d['target_adaptation']['final_loss'] for d in z['checkpoints']],'-o',color=COLORS[method],label=method)
    for ax,title in zip(axes,['Source support loss before adaptation','Target loss after fresh adaptation']):
        ax.set_xlabel('Pretraining updates');ax.set_ylabel('Quadratic loss');ax.set_title(title);ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Each checkpoint starts a separate target adaptation',fontsize=14)
    path=out/'checkpoint-transfer.png';fig.savefig(path,dpi=120);plt.close(fig);paths.append(path)

    fig,axes=plt.subplots(3,4,figsize=(14,9),layout='constrained')
    labels=['Video FLP','arXiv v1 FLP','arXiv v1 LLP']
    for row,(name,t) in enumerate(c['M06']['tables'].items()):
        m=np.asarray(t['multi']);q=np.asarray(t['meta']);x=np.arange(3)
        for col,lang in enumerate(t['targets']):
            ax=axes[row,col];ax.bar(x-.18,m[:,col],.36,label='Multi',color='#8658a6');ax.bar(x+.18,q[:,col],.36,label='Meta',color='#166b8f');ax.axhline(t['random'][col],color='#333',ls='--',label='Random')
            ax.set_xticks(x,['group 1','group 2','all six']);ax.set_ylim(0,85);ax.set_title(labels[row]+' / '+lang)
            if col==0:ax.set_ylabel('CER (%)')
            if row==0 and col==0:ax.legend(fontsize=8,loc='lower right')
            for j in range(3):
                ax.text(x[j]-.18,m[j,col]+1,f'{m[j,col]:.1f}',ha='center',fontsize=8,rotation=90)
                ax.text(x[j]+.18,q[j,col]+1,f'{q[j,col]:.1f}',ha='center',fontsize=8,rotation=90)
    fig.suptitle('Three original result tables, each with its own baseline',fontsize=15)
    path=out/'cer-originals.png';fig.savefig(path,dpi=120);plt.close(fig);paths.append(path)
    return paths


if __name__=='__main__':
    import json
    base=Path(__file__).resolve().parent/'meta_asr'
    for mode in ['default','custom']:
        c=json.loads((base/f'inputs-{mode}.json').read_text());r=json.loads((base/f'results-{mode}.json').read_text())
        print([str(p) for p in make_plots(c,r,base/'figures'/mode)])
