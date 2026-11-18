"""Figures drawn only from saved HW4 experiment outputs."""
from pathlib import Path
import json, math
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
import bert_workshop2020 as w
import bert_workshop2020_geometry as g
ASSETS=w.ROOT/'assets/experiments/bert-workshop-2020'
font_manager.fontManager.addfont('C:/Windows/Fonts/msjh.ttc')
plt.rcParams.update({'font.family':['Microsoft JhengHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
PURPLE='#7657aa';GREEN='#238463';BLUE='#357abd';ORANGE='#d77930'
def save(fig,name,paths):
    ASSETS.mkdir(parents=True,exist_ok=True);p=ASSETS/name
    fig.savefig(p,dpi=150,bbox_inches='tight',facecolor='white');plt.close(fig);paths.append(p.relative_to(w.ROOT).as_posix())
def lines(ax,rows,xkey,items,title):
    for key,label,color in items:ax.plot([r[xkey] for r in rows],[r[key] for r in rows],marker='o',ms=3,label=label,color=color)
    ax.set_title(title);ax.grid(alpha=.2);ax.legend(frameon=False)
def tree(ax,words,edges,title,color=BLUE):
    n=len(words)
    for i,word in enumerate(words):ax.text(i,0,word,ha='center',va='top',fontsize=11,rotation=45 if n>16 else 0)
    height=1
    for i,j in edges:
        i,j=sorted((i,j));h=.35+.30*(j-i);height=max(height,h)
        p=MPath([(i,.14),((i+j)/2,h),(j,.14)],[MPath.MOVETO,MPath.CURVE3,MPath.CURVE3])
        ax.add_patch(PathPatch(p,fill=False,color=color,lw=1.5,alpha=.8))
    ax.set_xlim(-.6,n-.4);ax.set_ylim(-.85,height+.35);ax.axis('off');ax.set_title(title,loc='left')
def make_all():
    paths=[]
    nh=w.load('nli-history.json');nr=w.load('nli-results.json')
    fig,ax=plt.subplots(1,2,figsize=(11,4.3),constrained_layout=True)
    ax[0].plot([r['step'] for r in nh],[r['train_batch_loss'] for r in nh],'-o',label='Current training batch',color=BLUE)
    ax[0].plot([r['step'] for r in nh],[r['dev']['loss'] for r in nh],'-o',label='96 development examples',color=ORANGE);ax[0].set(xlabel='Update',ylabel='Cross-entropy',title='NLI: batch loss and development loss');ax[0].legend(frameon=False)
    ax[1].plot([r['step'] for r in nh],[r['dev']['accuracy']*100 for r in nh],'-o',color=GREEN);ax[1].axvline(nr['selected_step'],ls=':',color='gray',label='Selected checkpoint');ax[1].set(xlabel='Update',ylabel='Accuracy (%)',title='Selection uses the development set');ax[1].legend(frameon=False)
    save(fig,'01-nli.png',paths)
    geo=w.load('geometry-results.json')
    fig,axs=plt.subplots(3,1,figsize=(9,10),constrained_layout=True)
    for ax,key,title in zip(axs,['anisotropy','self_similarity','intra_pair_similarity'],['Random-occurrence cosine','Same-token cosine','Token-to-paired-input mean cosine']):
        for route,color in [('pretrained',PURPLE),('nli',GREEN)]:ax.plot(range(13),[r[key] for r in geo[route]['layers']],'-o',label=route,color=color)
        ax.set(title=title,xlabel='Layer',ylabel='Cosine');ax.legend(frameon=False);ax.grid(alpha=.2)
    save(fig,'02-geometry-raw.png',paths)
    fig,axs=plt.subplots(2,1,figsize=(9,7.5),constrained_layout=True)
    for ax,key,title in zip(axs,['adjusted_self','adjusted_intra'],['Self similarity minus random cosine','Intra-pair similarity minus random cosine']):
        for route,color in [('pretrained',PURPLE),('nli',GREEN)]:ax.plot(range(13),[r[key] for r in geo[route]['layers']],'-o',label=route,color=color)
        ax.set(title=title,xlabel='Layer',ylabel='Difference');ax.legend(frameon=False);ax.grid(alpha=.2)
    save(fig,'03-geometry-adjusted.png',paths)
    fig,axs=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    keys=['raw_baseline','raw_energy_mev','adjusted_raw_mev','centered_baseline','centered_pca_mev','adjusted_centered_mev']
    titles=['Uncentered: random baseline','Uncentered: same-token ratio','Uncentered: difference','Centered PCA: random baseline','Centered PCA: same-token ratio','Centered PCA: difference']
    for ax,key,title in zip(axs.flat,keys,titles):
        for route,color in [('pretrained',PURPLE),('nli',GREEN)]:
            values=[np.nan if r[key] is None else r[key] for r in geo[route]['layers']];ax.plot(range(13),values,'-o',label=route,color=color,ms=3)
        ax.set(title=title,xlabel='Layer');ax.grid(alpha=.2)
    axs[0,0].legend(frameon=False);axs[1,1].text(.02,.03,'Layer 0: zero centered variance',transform=axs[1,1].transAxes,fontsize=9)
    save(fig,'04-mev.png',paths)
    ch=w.load('cws-history.json');cr=w.load('cws-results.json')
    fig,axs=plt.subplots(1,2,figsize=(11,4.4),constrained_layout=True)
    axs[0].plot([r['step'] for r in ch],[r['train_batch_loss'] for r in ch],'-o',label='Current training batch')
    axs[0].plot([r['step'] for r in ch],[r['dev']['loss'] for r in ch],'-o',label='Development');axs[0].set(title='BMES cross-entropy',xlabel='Update');axs[0].legend(frameon=False)
    for key,color in [('argmax',ORANGE),('viterbi',GREEN)]:axs[1].plot([r['step'] for r in ch],[r['dev'][key]['f1']*100 for r in ch],'-o',label=key,color=color)
    axs[1].set(title='Same emissions, different decoding',xlabel='Update',ylabel='Word-span F1 (%)');axs[1].legend(frameon=False)
    save(fig,'05-cws.png',paths)
    p=w.load('probe-results.json')
    fig,axs=plt.subplots(2,1,figsize=(9,7.4),constrained_layout=True)
    for key,label,color in [('uuas_original','Original code: includes CTB PU',ORANGE),('uuas_no_pu','Exclude CTB PU',GREEN)]:
        axs[0].plot(range(13),[r['dev'][key]*100 for r in p['distance']],'-o',label=label,color=color)
    axs[0].set(title='Distance probes: development UUAS',ylabel='UUAS (%)');axs[0].legend(frameon=False)
    for split,color in [('dev',BLUE),('test',PURPLE)]:axs[1].plot(range(13),[r[split]['spearman_length_macro'] for r in p['distance']],'-o',label=split,color=color)
    axs[1].set(title='Distance Spearman: equal weight per observed length',xlabel='Layer',ylabel='Correlation');axs[1].legend(frameon=False)
    save(fig,'06-distance-probes.png',paths)
    fig,axs=plt.subplots(2,1,figsize=(9,7.4))
    fig.subplots_adjust(left=.14,right=.98,top=.95,bottom=.08,hspace=.32)
    for kind,label,color in [('depth','Squared norm + L1',BLUE),('rank','Squared norm + ranking',ORANGE),('depth-norm','Norm + L1',GREEN)]:
        axs[0].plot(range(13),[r['dev']['root_accuracy_no_pu']*100 for r in p[kind]],'-o',label=label,color=color)
        axs[1].plot(range(13),[r['dev']['spearman_length_macro'] for r in p[kind]],'-o',label=label,color=color)
    axs[0].set(title='Depth probes: development root accuracy',ylabel='Accuracy (%)');axs[0].legend(frameon=False)
    axs[1].set(title='Depth Spearman: equal weight per observed length',xlabel='Layer',ylabel='Correlation');axs[1].legend(frameon=False,loc='upper left')
    save(fig,'07-depth-probes.png',paths)
    layer=p['selection']['distance_layer_by_dev_uuas_no_pu'];data=torch.load(w.OUT/'ctb-features.pt',weights_only=True)['dev'];pred=w.load(f'probe-distance-l{layer}-dev.json')
    selected=next(i for i,r in enumerate(data) if 8<=len(r['words'])<=14);row=data[selected];pr=pred[selected]
    fig,axs=plt.subplots(2,1,figsize=(12,6.5),constrained_layout=True)
    tree(axs[0],row['words'],pr['gold_edges'],'Gold distances → MST',GREEN);tree(axs[1],row['words'],pr['predicted_edges'],f'Layer {layer} predicted distances → MST',ORANGE)
    save(fig,'08-ctb-tree.png',paths);w.dump('figure-tree-case.json',dict(dev_list_index=selected,source_index=row['index'],layer=layer,words=row['words'],gold=pr['gold_edges'],prediction=pr['predicted_edges']))
    fig,axs=plt.subplots(1,2,figsize=(12,4.7),constrained_layout=True)
    metrics={}
    for route,label,color in [('default','Base learning rate',BLUE),('half-lr','Half learning rate',ORANGE)]:
        h=w.load(f'qa-{route}-history.json');r=w.load(f'qa-{route}-results.json');metrics[route]=r
        axs[0].plot([x['step'] for x in h],[x['train_batch_loss'] for x in h],'-o',label=label,color=color)
    axs[0].set(title='QA: sampled training-batch loss',xlabel='Update',ylabel='Mean of start/end CE');axs[0].legend(frameon=False)
    x=np.arange(3)
    for shift,route,label,color in [(-.18,'default','Base learning rate',BLUE),(.18,'half-lr','Half learning rate',ORANGE)]:
        vals=[metrics[route]['dev'][k]*100 for k in ['exact','original_word_f1','character_f1']];b=axs[1].bar(x+shift,vals,.34,label=label,color=color);axs[1].bar_label(b,fmt='%.1f',padding=3)
    axs[1].set_xticks(x,['EM','Original word F1','Character F1']);axs[1].set(title='Selected checkpoints: 48 development questions',ylabel='Score (%)');axs[1].set_ylim(0,max(20,max(b.get_height() for b in axs[1].patches)*1.3));axs[1].legend(frameon=False,loc='upper left')
    save(fig,'09-qa-results.png',paths)
    import bert_workshop2020_qa as qa
    arrays=np.load(w.OUT/'qa-default-best-dev-logits.npz');u,e,examples,fs=qa.restore_features('dev')
    choices=[]
    for k,f in enumerate(fs):
        if f.example_index!=0:continue
        a,b=arrays['start'][k],arrays['end'][k]
        for i in u._get_best_indexes(a,20):
            for j in u._get_best_indexes(b,20):
                if i in f.token_to_orig_map and j in f.token_to_orig_map and f.token_is_max_context.get(i,False) and i<=j<i+30:choices.append((float(a[i]+b[j]),k,i,j))
    score,k,i,j=max(choices);f=fs[k];lo=max(min(f.token_to_orig_map),i-5);hi=min(max(f.token_to_orig_map)+1,j+6)
    fig,ax=plt.subplots(figsize=(12,4.8),constrained_layout=True)
    x=np.arange(lo,hi);ax.plot(x,arrays['start'][k,lo:hi],'-o',label='Start logit',color=BLUE);ax.plot(x,arrays['end'][k,lo:hi],'-o',label='End logit',color=ORANGE);ax.axvspan(i-.2,j+.2,alpha=.12,color=GREEN)
    ax.set_xticks(x,[f.tokens[z] for z in x],rotation=45,ha='right');ax.set(title='First development question: best legal candidate window',ylabel='Logit');ax.legend(frameon=False)
    save(fig,'10-qa-span.png',paths);w.dump('figure-qa-case.json',dict(question=examples[0].question_text,feature_index=k,start=i,end=j,score=score,tokens=f.tokens[lo:hi]))
    me=w.load('mechanisms.json')
    fig,axs=plt.subplots(1,2,figsize=(10,4.2),constrained_layout=True)
    x=np.array(me['mev']['vectors']);axs[0].scatter(x[:,0],x[:,1],s=60,color=PURPLE)
    for v in x:axs[0].plot([0,v[0]],[0,v[1]],color=PURPLE,alpha=.5)
    axs[0].set(xlim=(-1,11),ylim=(-2,2),xlabel='Dimension 1',ylabel='Dimension 2',title='Shared offset: [10, 1], [10, −1], [10, 0]')
    vals=[me['mev']['raw_energy_ratio'],me['mev']['centered_pca_ratio']]
    bars=axs[1].bar(['Raw energy','Centered PCA'],vals,color=[PURPLE,GREEN]);axs[1].bar_label(bars,fmt='%.6f',padding=3);axs[1].set(ylim=(0,1.12),title='Different matrices, different ratios')
    save(fig,'11-mev-calculation.png',paths)
    em=np.array(me['viterbi']['emissions']);fig,ax=plt.subplots(figsize=(7,4.5),constrained_layout=True)
    im=ax.imshow(em.T,cmap='YlGnBu',aspect='auto')
    for pos,tag in enumerate(me['viterbi']['best']):ax.scatter(pos,tag,s=160,facecolors='none',edgecolors='red',linewidths=2)
    for i in range(4):
        for j in range(4):ax.text(i,j,f'{em[i,j]:.0f}',ha='center',va='center',color='white' if em[i,j]>3 else 'black')
    ax.set_xticks(range(4),['字1','字2','字3','字4']);ax.set_yticks(range(4),w.TAGS);ax.set_title('BMES emissions; red circles mark best legal path');fig.colorbar(im,ax=ax,label='Emission score')
    save(fig,'12-viterbi-calculation.png',paths)
    reports=w.load('report-sentences.json')
    for i,r in enumerate(reports['probe'],1):
        fig,ax=plt.subplots(figsize=(max(8,len(r['words'])*.58),4.5),constrained_layout=True)
        tree(ax,r['words'],r['edges'],f'Report sentence {i} · predicted segmentation · layer {r["probe_layer"]}',BLUE)
        save(fig,f'report-tree-{i:02d}.png',paths)
    return paths
