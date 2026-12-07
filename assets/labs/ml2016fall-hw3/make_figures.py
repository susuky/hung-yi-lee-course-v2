"""Plots derived from each current HW3 example result."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

COLORS=['#2467a7','#df8a2f','#38836d','#9b4e83','#747b86']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,
                     'figure.facecolor':'white','savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})

def matrix(ax,a,title,cmap='Blues',fmt='.3f',symmetric=False,limits=None):
    a=np.asarray(a);kw={}
    if limits is not None:kw.update(vmin=limits[0],vmax=limits[1])
    if symmetric and np.max(np.abs(a))>0:
        limit=float(np.max(np.abs(a)));kw['norm']=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
    im=ax.imshow(a,cmap=cmap,aspect='auto',**kw);ax.set_title(title)
    ax.set_xticks(range(a.shape[1]));ax.set_yticks(range(a.shape[0]))
    for r in range(a.shape[0]):
        for c in range(a.shape[1]):
            rgba=im.cmap(im.norm(a[r,c]));lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
            ax.text(c,r,format(a[r,c],fmt),ha='center',va='center',color='black' if lum>.55 else 'white',fontsize=9)
    return im

def save(fig,out,name,files):
    fig.savefig(out/name,dpi=140,bbox_inches='tight',pad_inches=.18);plt.close(fig);files.append(str(out/name))

def make_figures(results,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);files=[]
    r=results['rgb_layout'];chw=np.asarray(r['chw']);hwc=np.asarray(r['hwc'])
    f,axs=plt.subplots(1,4,figsize=(11,3.1),layout='constrained')
    for ax,a,title,cmap in zip(axs[:3],chw,['R plane','G plane','B plane'],['Reds','Greens','Blues']):
        matrix(ax,a,title,cmap,fmt='.0f',limits=(0,255))
    axs[3].imshow(hwc.astype(np.uint8));axs[3].set_title('Reconstructed RGB')
    axs[3].set_xticks([0,1]);axs[3].set_yticks([0,1])
    for rr in range(2):
        for cc in range(2):
            axs[3].text(cc,rr,'\n'.join(map(str,hwc[rr,cc])),ha='center',va='center',
                        bbox={'facecolor':'white','edgecolor':'none','alpha':.8},fontsize=9)
    f.suptitle('Flat values -> channel planes -> RGB pixels',fontsize=14)
    save(f,out,'01-rgb-layout.png',files)

    r=results['softmax'];p=np.asarray(r['probability']);q=np.asarray(r['new_probability']);g=np.asarray(r['gradient'])
    f,axs=plt.subplots(1,2,figsize=(9,3.6),layout='constrained');xx=np.arange(len(p));w=.34
    axs[0].bar(xx-w/2,p,w,label='Before',color=COLORS[0]);axs[0].bar(xx+w/2,q,w,label='After',color=COLORS[1])
    axs[0].set(xticks=xx,xlabel='Class',ylabel='Probability',ylim=(0,1),title=f"Target class {r['target']}; eta={r['eta']:g}")
    axs[0].legend(frameon=False)
    for x,v in zip(xx-w/2,p):axs[0].text(x,v+.02,f'{v:.3f}',ha='center',fontsize=8)
    for x,v in zip(xx+w/2,q):axs[0].text(x,v+.02,f'{v:.3f}',ha='center',fontsize=8)
    axs[1].bar(xx,g,color=[COLORS[2] if v<0 else COLORS[0] for v in g]);axs[1].axhline(0,color='#666',lw=.8)
    axs[1].set(xticks=xx,xlabel='Class',ylabel='d loss / d logit',title='Softmax cross-entropy gradient')
    for x,v in zip(xx,g):axs[1].annotate(f'{v:+.4f}',(x,v),xytext=(0,5 if v>=0 else -13),textcoords='offset points',ha='center')
    axs[1].margins(y=.3)
    f.suptitle(f"Cross entropy: {r['loss']:.6f} -> {r['new_loss']:.6f}",fontsize=14)
    save(f,out,'02-softmax-update.png',files)

    r=results['pseudo_selection'];c=np.asarray(r['confidence']);loss=np.asarray(r['per_example_loss']);sel=set(r['selected'])
    f,axs=plt.subplots(1,3,figsize=(12,3.8),layout='constrained');xx=np.arange(len(c))
    axs[0].bar(xx,c,color=[COLORS[2] if i in sel else '#b7c0cb' for i in xx])
    axs[0].axhline(r['threshold'],color=COLORS[1],ls='--',label=f"threshold={r['threshold']:g}")
    axs[0].set(xticks=xx,xlabel='Unlabelled example',ylabel='Teacher confidence',ylim=(0,1.08),title=f'Selected: {len(sel)} / {len(c)}');axs[0].legend(frameon=False,fontsize=8)
    axs[1].bar(xx,loss,color=COLORS[0]);axs[1].set(xticks=xx,xlabel='Unlabelled example',ylabel='Student cross entropy',title='Teacher label is held fixed')
    vals=[r['all_mean_loss'],r['selected_mean_loss'],r['confidence_weighted_mean']]
    axs[2].bar(range(3),[np.nan if v is None else v for v in vals],color=[COLORS[0],COLORS[2],COLORS[1]])
    axs[2].set(xticks=range(3),xticklabels=['All mean','Selected\nmean','Confidence\nweighted'],ylabel='Mean loss',title=f"Total confidence weight = {r['weight_sum']:.3f}")
    value_max=max(v for v in vals if v is not None)
    for x,v in enumerate(vals):
        if v is None:axs[2].text(x,.08*value_max,'No selected\nexamples',ha='center',va='bottom',fontsize=9)
        else:axs[2].text(x,v+.025*value_max,f'{v:.4f}',ha='center')
    axs[2].margins(y=.2);f.suptitle('Three pseudo-label policies',fontsize=14)
    save(f,out,'03-pseudo-label-policies.png',files)

    r=results['wrong_pseudo_label'];p=np.asarray(r['before_probability']);q=np.asarray(r['after_probability'])
    f,axs=plt.subplots(1,2,figsize=(9,3.8),layout='constrained');xx=np.arange(len(p));w=.34
    axs[0].bar(xx-w/2,p,w,label='Before',color=COLORS[0]);axs[0].bar(xx+w/2,q,w,label='After',color=COLORS[1])
    axs[0].set(xticks=xx,xlabel='Class',ylabel='Probability',ylim=(0,1),title=f"Pseudo={r['pseudo_label']}, true={r['true_label']}");axs[0].legend(frameon=False)
    before=[r['pseudo_loss_before'],r['true_loss_before']];after=[r['pseudo_loss_after'],r['true_loss_after']]
    axs[1].bar(np.arange(2)-w/2,before,w,color=COLORS[0],label='Before')
    axs[1].bar(np.arange(2)+w/2,after,w,color=COLORS[1],label='After')
    axs[1].set(xticks=[0,1],xticklabels=['Pseudo-label loss','True-label loss'],ylabel='Cross entropy',title=f"One update, eta={r['eta']:g}")
    for i,(a,b) in enumerate(zip(before,after)):
        axs[1].text(i-w/2,a+.03,f'{a:.3f}',ha='center',fontsize=9);axs[1].text(i+w/2,b+.03,f'{b:.3f}',ha='center',fontsize=9)
    axs[1].margins(y=.18);f.suptitle('A wrong target can reinforce its own prediction',fontsize=14)
    save(f,out,'04-wrong-pseudo-label.png',files)

    r=results['conv_pool'];b=r['before'];g=np.asarray(b['gradient'])
    f,axs=plt.subplots(2,3,figsize=(10,6.4),layout='constrained')
    matrix(axs[0,0],r['input'],'Input, 4 x 4')
    matrix(axs[0,1],b['preactivation'],'Valid convolution + bias','RdBu_r',symmetric=True)
    matrix(axs[0,2],b['relu'],'ReLU')
    matrix(axs[1,0],b['pooled'],'2 x 2 max-pool, stride 1')
    matrix(axs[1,1],b['preactivation_gradient'],'Gradient at convolution output','RdBu_r',symmetric=True)
    matrix(axs[1,2],g[:4].reshape(2,2),'Shared kernel gradient','RdBu_r',symmetric=True)
    f.suptitle(f"20 parameters; CE {b['loss']:.6f} -> {r['after']['loss']:.6f}",fontsize=14)
    save(f,out,'05-convolution-backward.png',files)

    r=results['autoencoder'];b=r['before'];a=r['after'];g=np.asarray(b['gradient'])
    f,axs=plt.subplots(2,3,figsize=(10,6.2),layout='constrained')
    matrix(axs[0,0],r['input'],'Input: rows are examples',limits=(0,1))
    code_limit=float(max(np.max(np.abs(b['code'])),np.max(np.abs(a['code']))))
    matrix(axs[0,1],b['code'],'Code before update','RdBu_r',limits=(-code_limit,code_limit))
    matrix(axs[0,2],b['reconstruction'],'Reconstruction before update',limits=(0,1))
    matrix(axs[1,0],a['code'],'Code after update','RdBu_r',limits=(-code_limit,code_limit))
    matrix(axs[1,1],a['reconstruction'],'Reconstruction after update',limits=(0,1))
    axs[1,2].bar(range(12),g,color=[COLORS[0]]*6+[COLORS[1]]*6);axs[1,2].axhline(0,color='#666',lw=.7)
    axs[1,2].set(xticks=range(12),xlabel='Parameter index',ylabel='Gradient',title='Encoder 0-5; decoder 6-11')
    axs[1,2].tick_params(axis='x',labelsize=8)
    f.suptitle(f"Half MSE: {b['loss']:.7f} -> {a['loss']:.7f}; eta={r['eta']:g}",fontsize=14)
    save(f,out,'06-autoencoder-update.png',files)

    r=results['transfer'];g=np.asarray(r['before']['gradient']);gm=np.asarray(r['frozen_encoder_gradient'])
    f,axs=plt.subplots(1,2,figsize=(10,3.9),layout='constrained')
    vals=[r['before']['loss'],r['head_only']['loss'],r['finetuned']['loss']]
    axs[0].bar(range(3),vals,color=[COLORS[4],COLORS[1],COLORS[2]])
    axs[0].set(xticks=range(3),xticklabels=['Before','Head only','All parameters'],ylabel='Mean cross entropy',title='Same initial encoder and head')
    for i,v in enumerate(vals):axs[0].text(i,v+.02*max(vals),f'{v:.6f}',ha='center',fontsize=9)
    axs[0].margins(y=.15)
    xx=np.arange(len(g));axs[1].bar(xx-.18,g,.36,color=COLORS[0],label='Raw gradient')
    axs[1].bar(xx+.18,gm,.36,color=COLORS[1],label='Head-only update gradient')
    axs[1].axvline(5.5,color='#777',ls='--',lw=1);axs[1].axhline(0,color='#777',lw=.7)
    axs[1].set(xticks=range(0,15,2),xlabel='Parameter index',ylabel='Gradient',title='Encoder 0-5; classifier 6-14');axs[1].legend(fontsize=8,frameon=False)
    f.suptitle(f"Copy six encoder parameters; finetune eta={r['finetune_eta']:g}",fontsize=14)
    save(f,out,'07-encoder-transfer.png',files)

    r=results['code_geometry'];codes=np.asarray(r['codes']);lab=np.asarray(r['labels']);centers=np.asarray(r['kmeans_history'][-1]['centers_after'])
    f,axs=plt.subplots(1,2,figsize=(9.6,4.2),layout='constrained')
    ax=axs[0]
    for c in [0,1]:
        ids=np.asarray(r['labelled_ids'])[lab==c];ax.scatter(codes[ids,0],codes[ids,1],s=75,color=COLORS[c],label=f'Class {c}',zorder=3)
    ax.scatter(codes[4:,0],codes[4:,1],s=85,facecolor='white',edgecolor='#666',lw=1.5,label='Unlabelled',zorder=3)
    for i,(x,y) in enumerate(codes):ax.annotate(str(i),(x,y),xytext=(6,6),textcoords='offset points')
    ax.scatter(centers[:,0],centers[:,1],marker='X',s=150,color=COLORS[2],label='K-means centers',zorder=3)
    ax.axhline(0,color='#ddd',zorder=0);ax.axvline(0,color='#ddd',zorder=0)
    ax.set(xlabel='Code coordinate 0',ylabel='Code coordinate 1',title='Seven saved code vectors');ax.margins(.18);ax.set_aspect('equal',adjustable='datalim');ax.legend(fontsize=8,loc='lower center',bbox_to_anchor=(.5,-.35),ncol=2)
    matrix(axs[1],r['cosine_similarity'],'Cosine to labelled class prototypes','RdBu_r',fmt='.4f',symmetric=True)
    axs[1].set_xticklabels(['Class 0','Class 1']);axs[1].set_yticklabels(['Query 4','Query 5','Query 6'])
    f.suptitle('Code geometry and class meaning',fontsize=14)
    save(f,out,'08-code-geometry.png',files)

    r=results['validation_submission'];bins=r['calibration_bins']
    f,axs=plt.subplots(1,2,figsize=(9,4.2),layout='constrained')
    ax=axs[0];ax.plot([0,1],[0,1],ls='--',color='#777',label='Confidence = accuracy')
    for i,b in enumerate(bins):
        if b['count']:
            ax.scatter(b['mean_confidence'],b['accuracy'],s=50+30*b['count'],color=COLORS[i],zorder=3)
            ax.annotate(f"bin {i}: n={b['count']}",(b['mean_confidence'],b['accuracy']),
                        xytext=(0,-22 if b['accuracy']>.8 else 12),textcoords='offset points',ha='center',fontsize=9)
    ax.set(xlim=(-.05,1.05),ylim=(-.08,1.08),xlabel='Mean confidence',ylabel='Observed accuracy',title=f"ECE = {r['ece']:.3f} with these bins")
    ax.legend(fontsize=8,loc='lower right',frameon=False)
    matrix(axs[1],r['confusion'],'Confusion matrix','Blues',fmt='.0f')
    axs[1].set(xlabel='Predicted class',ylabel='True class')
    selected_text='N/A (n=0)' if r['selected_accuracy'] is None else f"{r['selected_accuracy']:.3f}"
    f.suptitle(f"Accuracy {r['accuracy']:.3f}; threshold {r['threshold']:g}: coverage {r['coverage']:.3f}, selected accuracy {selected_text}",fontsize=13)
    save(f,out,'09-validation-calibration.png',files)
    return files

if __name__=='__main__':
    root=Path(__file__).parent
    result=json.loads((root/'results.json').read_text(encoding='utf-8'))
    print(json.dumps(make_figures(result,root/'figures'),indent=2))
