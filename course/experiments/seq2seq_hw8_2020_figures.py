"""Figures from saved HW8 arrays; no training or optimizer updates."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
from PIL import Image
from seq2seq_hw8_2020 import ROOT, OUT, ROUTES, read_data

FIG=ROOT/'assets/figures/seq2seq-hw8-2020'
COLORS=['#2463a5','#d07925','#2c8b68','#aa4b73','#7657a4','#5e6a70']
LABELS=['Fixed + TF','Attention + TF','Attention + self','Linear','Exponential','Inverse sigmoid']
plt.rcParams.update({'font.family':['Microsoft JhengHei','DejaVu Sans'],'font.size':11,
    'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140,
    'axes.titleweight':'bold','savefig.facecolor':'white'})
manifest=[]

def save(fig,name):
    FIG.mkdir(parents=True,exist_ok=True)
    p=FIG/(name+'.png');fig.savefig(p,dpi=140,bbox_inches='tight');plt.close(fig)
    with Image.open(p) as im:w,h=im.size
    manifest.append({'path':p.relative_to(ROOT).as_posix(),'width':w,'height':h,'kind':'computed'})

def heat(ax,a,title,labels=None,vmin=None,vmax=None,cmap='coolwarm',numbers=True):
    a=np.atleast_2d(a)
    im=ax.imshow(a,aspect='auto',interpolation='nearest',vmin=vmin,vmax=vmax,cmap=cmap)
    ax.set_title(title)
    if labels is not None:ax.set_xticks(range(len(labels)),labels)
    else:ax.set_xticks(range(a.shape[1]))
    ax.set_yticks(range(a.shape[0]))
    if numbers:
        for (i,j),v in np.ndenumerate(a):
            rgba=im.cmap(im.norm(v));lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
            ax.text(j,i,f'{v:.3f}',ha='center',va='center',color='black' if lum>.55 else 'white',fontsize=10)
    return im

def mechanism_figures():
    d=json.loads((OUT/'data-analysis.json').read_text(encoding='utf-8'))
    z=np.load(OUT/'data.npz');m=json.loads((OUT/'mechanisms/mechanisms.json').read_text(encoding='utf-8'))
    a=np.load(OUT/'mechanisms/mechanisms.npz')
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for si,split in enumerate(['training','validation','testing']):
        for ax,key in zip(axs,['x','y']):
            lengths=(z[split+'_'+key]!=0).sum(1)
            hist=np.bincount(lengths,minlength=43)/len(lengths)
            ax.plot(range(43),hist,label=f'{split} (n={len(lengths):,})',color=COLORS[si],lw=2,ls=['-','--',':'][si])
    for ax,title in zip(axs,['Source length, including BOS/EOS','Target length, including BOS/EOS']):
        ax.set(title=title,xlabel='Tokens',ylabel='Fraction of sentences',xlim=(2,42));ax.legend(fontsize=9);ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.grid(alpha=.2)
    save(fig,'01-sentence-lengths')

    fig,axs=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    splits=['training','validation','testing'];x=np.arange(3)
    for j,(key,label) in enumerate([('source','English'),('target','Chinese')]):
        vals=[100*d['splits'][s][key+'_unk_tokens']/d['splits'][s][key+'_tokens'] for s in splits]
        bars=axs[0].bar(x+(j-.5)*.34,vals,.34,label=label,color=COLORS[j]);axs[0].bar_label(bars,fmt='%.2f%%',padding=3)
    axs[0].set(xticks=x,xticklabels=splits,ylabel='UNK / original tokens (%)',ylim=(0,7.5),title='Unknown tokens after dictionary lookup');axs[0].legend()
    axs[1].axis('off');rows=[['English',3922,12],['Chinese',3805,8]]
    t=axs[1].table(cellText=rows,colLabels=['Vocabulary','Entries','Absent from train'],loc='center',cellLoc='center',colWidths=[.28,.28,.42]);t.auto_set_font_size(False);t.set_fontsize(11);t.scale(1,2)
    axs[1].set_title('Published dictionaries');axs[1].text(.5,.12,'Counts exclude the four special tokens\nwhen checking absence from training.',transform=axs[1].transAxes,ha='center',fontsize=10)
    save(fig,'02-vocabulary-unknowns')

    fig,axs=plt.subplots(1,2,figsize=(12,5.2),layout='constrained')
    rows=[[i['iteration'],' + '.join(i['pair']),i['weighted_pair_count']] for i in m['bpe']]
    axs[0].axis('off');t=axs[0].table(cellText=rows,colLabels=['Merge','Pair','Weighted count'],loc='center',cellLoc='center',colWidths=[.18,.55,.27]);t.auto_set_font_size(False);t.set_fontsize(10);t.scale(1,1.6)
    axs[0].set_title('Ten learned merges')
    words=[['low',5],['lower',2],['newest',6],['widest',3]]
    for i,(word,freq) in enumerate(words):
        axs[1].text(0,3.6-i,f'{word}  × {freq}',fontsize=12,weight='bold')
        final=m['bpe'][-1]['vocabulary'][i]['tokens'];axs[1].text(.36,3.6-i,' | '.join(final),fontsize=11)
    axs[1].set(xlim=(0,1),ylim=(-.5,4.2),title='Weighted vocabulary → final tokens');axs[1].axis('off')
    save(fig,'03-bpe-merges')

    dictionaries,splits=read_data();rows=splits['training'][:2]
    fig,axs=plt.subplots(2,1,figsize=(13,5),layout='constrained')
    for ax,row in zip(axs,rows):
        inp=row['y'][:-1];target=row['y'][1:];ids=np.array([inp,target])
        im=ax.imshow(ids*0,aspect='auto',cmap='Blues',vmin=0,vmax=1)
        for i,vals in enumerate([inp,target]):
            for j,v in enumerate(vals):
                token=dictionaries['int2word_cn'][str(v)]
                ax.text(j,i,f'{token}\nID {v}',ha='center',va='center',fontsize=9)
        ax.set_yticks([0,1],['Decoder input','Target']);ax.set_xticks(range(len(inp)),range(1,len(inp)+1));ax.set_xlabel('Prediction step');ax.set_title(' '.join(row['source']),fontsize=11)
    save(fig,'04-target-shift')

    fig,axs=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    vals=[m['padding']['packed_hidden_max_abs_change'],m['padding']['unpacked_hidden_max_abs_change']]
    b=axs[0].bar(['Packed lengths','Process all PAD'],vals,color=COLORS[:2]);axs[0].bar_label(b,fmt='%.6f',padding=3);axs[0].set(title='Append seven zero-embedding PAD tokens',ylabel='Maximum final-hidden change',ylim=(0,.75))
    q=a['pad_extra_attention'];im=heat(axs[1],q,'Masked attention after appending PAD',cmap='Blues',vmin=0,vmax=float(q.max()),numbers=False)
    axs[1].axvline(a['pad_x'].shape[1]-.5,color='black',ls='--');axs[1].set(xlabel='Source position',ylabel='Example');fig.colorbar(im,ax=axs[1])
    save(fig,'05-padding-effects')

    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    v=float(max(abs(a['affine_chain']).max(),abs(a['affine_collapsed']).max()))
    for ax,key,title in zip(axs,['affine_chain','affine_collapsed'],['Three consecutive affine layers','One equivalent affine layer']):
        im=heat(ax,a[key],title,vmin=-v,vmax=v);ax.set(xlabel='Output coordinate',ylabel='Example')
    fig.colorbar(im,ax=axs);fig.suptitle(f"Maximum difference: {m['consecutive_affine']['max_abs_difference']:.2e}")
    save(fig,'06-affine-collapse')

    fig,axs=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    im=heat(axs[0],np.stack([a['attention_alpha'],a['attention_unmasked']]),'Softmax over source positions',['H1','H2','PAD'],vmin=0,vmax=1,cmap='Blues');axs[0].set_yticks([0,1],['With mask','Without mask'])
    ctxt=np.stack([m['attention']['masked_context'],m['attention']['unmasked_context']]);x=np.arange(2)
    for i in range(2):
        b=axs[1].bar(x+(i-.5)*.32,ctxt[i],.32,label=['With mask','Without mask'][i],color=COLORS[i]);axs[1].bar_label(b,fmt='%.3f',padding=3)
    axs[1].set(xticks=x,xticklabels=['Coordinate 1','Coordinate 2'],title='The weighted source vector',ylim=(0,5.8));axs[1].legend()
    save(fig,'07-attention-mask')

    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained');v=float(abs(a['attention_dh']).max())
    im=heat(axs[0],a['attention_dh'],'Gradient for source vectors',vmin=-v,vmax=v);axs[0].set_yticks([0,1,2],['H1','H2','PAD']);axs[0].set_xlabel('Coordinate')
    b=axs[1].bar(['q1','q2'],a['attention_dq'],color=COLORS[:2]);axs[1].bar_label(b,fmt='%.6f',padding=3);axs[1].axhline(0,color='black',lw=.8);axs[1].set(title='Gradient for the query',ylabel='dL / dq',ylim=(-.065,.065))
    save(fig,'08-attention-gradients')

    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained');x=np.arange(3)
    for i,key in enumerate(['teacher_target_probability','self_target_probability']):
        b=axs[0].bar(x+(i-.5)*.34,a[key],.34,color=COLORS[i],label=['True prefix','Own prefix'][i]);axs[0].bar_label(b,fmt='%.1f',padding=3)
    axs[0].set(xticks=x,xticklabels=['Target A','Target B','Target EOS'],ylim=(0,1.15),ylabel='Probability of the reference token',title='The same targets, different histories');axs[0].legend()
    vals=[m['history_loss']['teacher_mean_ce'],m['history_loss']['self_history_mean_ce']];b=axs[1].bar(['True prefix','Own prefix'],vals,color=COLORS[:2]);axs[1].bar_label(b,fmt='%.6f',padding=3);axs[1].set(title='Mean cross-entropy',ylabel='Nats per target token',ylim=(0,1.6))
    save(fig,'09-history-loss')

    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for i in range(3,6):axs[0].plot(np.arange(1128),a['schedule_probability'][i],label=LABELS[i],color=COLORS[i],lw=2,ls=['-','--',':'][i-3])
    axs[0].set(title='Probability of feeding the reference token',xlabel='Update index (0–1127)',ylabel='Teacher probability',ylim=(0,1.03));axs[0].legend();axs[0].grid(alpha=.2)
    means=a['schedule_probability'][3:].mean(1);b=axs[1].bar(LABELS[3:],means,color=COLORS[3:]);axs[1].bar_label(b,fmt='%.6f',padding=3);axs[1].set(title='Mean over the update schedule',ylabel='Mean probability',ylim=(0,.7))
    save(fig,'10-sampling-schedules')

    fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    axs[0].hist(a['teacher_shared_count'],bins=np.arange(-4,134,8),color=COLORS[0],alpha=.8,label='One coin for the batch')
    axs[1].hist(a['teacher_individual_count'],bins=np.arange(-4,134,8),color=COLORS[1],alpha=.8,label='One coin per example')
    for ax,title in zip(axs,['Shared coin: 0 or 128','Independent coins: around 51.2']):ax.set(title=title,xlabel='Reference-fed examples out of 128',ylabel='Count across 2,000 draws',xlim=(-4,132));ax.legend(fontsize=9)
    save(fig,'11-shared-teacher-coin')

    fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    rows=m['beam_toy']['complete'];b=axs[0].barh([' '.join(r['words'][:-1]) for r in rows[::-1]],[r['probability'] for r in rows[::-1]],color=[COLORS[0]]*6+[COLORS[1]])
    axs[0].bar_label(b,fmt='%.3f',padding=3);axs[0].set(xlim=(0,.24),xlabel='Complete-sequence probability',title='Rank the completed branches')
    for xval,yval,textval in [(0,1,'BOS'),(1,1.5,'little\n0.8'),(1,.5,'young\n0.2'),(2,1.5,'girl\n× 0.2 = 0.16'),(2,.5,'girl\n× 1.0 = 0.20')]:axs[1].text(xval,yval,textval,ha='center',va='center',bbox=dict(boxstyle='round,pad=.4',fc='#edf3f8',ec='#567'))
    for xy,xytext in [((.8,1.5),(.2,1)),((.8,.5),(.2,1)),((1.75,1.5),(1.25,1.5)),((1.75,.5),(1.25,.5))]:axs[1].annotate('',xy=xy,xytext=xytext,arrowprops={'arrowstyle':'->'})
    axs[1].set(xlim=(-.4,2.6),ylim=(0,2.1),title='Keep both first-step prefixes');axs[1].axis('off')
    save(fig,'12-beam-toy')

    fig,ax=plt.subplots(figsize=(11,4.8),layout='constrained');names=['Slide example','Exact order','Reversed order','Repeated 我','Only 我','Empty'];vals=[c['ours'] for c in m['bleu_cases']]
    b=ax.bar(names,vals,color=[COLORS[0],COLORS[2],COLORS[2],COLORS[1],COLORS[1],COLORS[5]]);ax.bar_label(b,fmt='%.4f',padding=3);ax.set(title='Sentence BLEU-1 under the homework scorer',ylabel='BLEU-1 (0–1)',ylim=(0,1.16));save(fig,'13-bleu-cases')
    fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained');b=ax.bar(['Mean of two sentence scores','One corpus score'],[m['macro_vs_corpus']['sentence_mean'],m['macro_vs_corpus']['corpus']],color=COLORS[:2]);ax.bar_label(b,fmt='%.6f',padding=4);ax.set(ylim=(0,.62),ylabel='BLEU-1 (0–1)',title='Reference lengths 1 and 9; two one-token predictions');save(fig,'14-sentence-corpus-bleu')
    return manifest

if __name__=='__main__':
    mechanism_figures()
    (OUT/'mechanism-figure-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'figures':len(manifest),'paths':[i['path'] for i in manifest]}))

