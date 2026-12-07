from pathlib import Path
import json,runpy
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def draw(result,variant,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);files={}
    f=result['frozen_attention'];fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for ax,key,title in zip(axes,['before','after'],['Before input-adapter update','After input-adapter update']):
        a=np.array(f[key]['attention']);im=ax.imshow(a,vmin=0,vmax=1,cmap='Blues')
        for i in range(len(a)):
            for j in range(len(a)):ax.text(j,i,f'{a[i,j]:.4f}',ha='center',va='center',color='white' if a[i,j]>.7 else 'black')
        ax.set(title=title,xlabel='Key position',ylabel='Query position',xticks=range(3),yticks=range(3))
    fig.colorbar(im,ax=axes,shrink=.8,label='Attention probability')
    fig.suptitle('Fixed Q/K/V weights; train only B')
    p=out/f'{variant}-attention.png';fig.savefig(p,dpi=160);plt.close(fig);files['attention']=str(p)
    c=result['speech_contrastive'];fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    losses=[r['loss'] for r in c['rows']];bars=ax.bar(range(4),losses,color=['#276fa6','#e29030','#e29030','#276fa6'])
    ax.bar_label(bars,fmt='%.4f');ax.axhline(c['contrastive_loss'],color='#222',linestyle='--',label=f'Mean = {c["contrastive_loss"]:.4f}')
    ax.set(xlabel='Anchor index',ylabel='NT-Xent loss',xticks=range(4),ylim=(0,max(losses)*1.3));ax.legend()
    ax.set_title('All four anchors; each denominator includes its positive')
    p=out/f'{variant}-contrastive.png';fig.savefig(p,dpi=160);plt.close(fig);files['contrastive']=str(p)
    return files
if __name__=='__main__':
    lab=Path(__file__).parent
    for v in ['default','custom']:
        r=json.loads((lab/'data'/f'output-{v}.json').read_text(encoding='utf-8'))
        print(draw(r,v,lab/'figures'))
