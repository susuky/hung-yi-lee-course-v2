"""Figures from saved QA calculations and trained predictions."""
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parent.parent;OUT=ROOT/'experiments/output/finalqa2017'
F=ROOT/'assets/images/finalqa2017';F.mkdir(parents=True,exist_ok=True)
available_fonts={f.name for f in font_manager.fontManager.ttflist}
chosen_font=next((f for f in ['Microsoft JhengHei','Noto Sans CJK TC','Noto Sans CJK JP','DejaVu Sans'] if f in available_fonts),'DejaVu Sans')
plt.rcParams.update({'font.family':chosen_font,'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
G=json.loads((OUT/'numeric.json').read_text(encoding='utf-8'))['groups']
D=json.loads((OUT/'data.json').read_text(encoding='utf-8'));H=json.loads((OUT/'history.json').read_text(encoding='utf-8'))
R=json.loads((OUT/'training-summary.json').read_text(encoding='utf-8'))
P=json.loads((OUT/'pointer-best-holdout-predictions.json').read_text(encoding='utf-8'))
Q=json.loads((OUT/'sequence-best-holdout-predictions.json').read_text(encoding='utf-8'))
S=json.loads((OUT/'pointer-question-shuffle-predictions.json').read_text(encoding='utf-8'))
rows={x['id']:x for x in D['splits']['holdout']};manifest=[]
def save(name,fig,description):
    p=F/name;fig.savefig(p,dpi=150,facecolor='white');plt.close(fig)
    manifest.append({'path':p.relative_to(ROOT).as_posix(),'description':description,'bytes':p.stat().st_size})
# Original coordinates, including the newline and space.
ex=G['offsets'];fig,ax=plt.subplots(figsize=(12,3.2),layout='constrained');ax.set_xlim(0,17);ax.set_ylim(-.5,2.4);ax.axis('off')
for i,c in enumerate(ex['context'][:17]):
    selected=ex['start_inclusive']<=i<=ex['end_inclusive']
    ax.add_patch(Rectangle((i+.04,.4),.92,.9,facecolor='#d3efe3' if selected else '#eef1f6',edgecolor='white'))
    ax.text(i+.5,.88,'換行' if c=='\n' else '空白' if c==' ' else c,ha='center',va='center',fontsize=11 if c in '\n ' else 15)
    ax.text(i+.5,.04,str(i),ha='center',color='#394c64')
ax.text(0,1.85,'原文位置從 0 開始；答案保留英文字母與空白',fontsize=15,weight='bold')
ax.text(0,-.4,f"start = {ex['start_inclusive']}，end = {ex['end_inclusive']}；Python slice [{ex['start_inclusive']}:{ex['end_exclusive']}]",fontsize=12)
save('offsets.png',fig,'Toy original code-point offsets, with highlighted answer [7,16].')
# Legal span matrix.
z=G['span_decoding']['invalid_independent_argmax'];m=np.full((3,3),np.nan)
for x in z['all_legal_spans']:m[x['start'],x['end']]=x['probability']
fig,ax=plt.subplots(figsize=(5,4.7),layout='constrained');im=ax.imshow(m,cmap='Blues',vmin=0,vmax=np.nanmax(m))
for i in range(3):
    for j in range(3):ax.text(j,i,'非法' if np.isnan(m[i,j]) else f'{m[i,j]:.3f}',ha='center',va='center',color='white' if np.isfinite(m[i,j]) and m[i,j]>.12 else '#152e45')
a=z['best_legal'];ax.add_patch(Rectangle((a['end']-.45,a['start']-.45),.9,.9,fill=False,edgecolor='#e36e1c',lw=3))
ax.set(xticks=range(3),yticks=range(3),xlabel='end',ylabel='start',title='在合法區間裡比較整對端點')
fig.colorbar(im,ax=ax,label='p(start) × p(end)')
save('legal-spans.png',fig,'Six legal span products; orange outline marks maximum [0,0].')
# AoA: both normalizations and final document weights.
a=G['attention_over_attention'];fig,axes=plt.subplots(1,3,figsize=(11,4.5),layout='constrained')
for ax,key,title in zip(axes[:2],['document_attention_per_query','query_attention_per_document'],['每欄：沿文章 softmax','每列：沿問題 softmax']):
    ar=np.array(a[key]);ax.imshow(ar,cmap='Blues',vmin=0,vmax=1)
    for i in range(3):
        for j in range(2):ax.text(j,i,f'{ar[i,j]:.3f}',ha='center',va='center',color='white' if ar[i,j]>.55 else '#183247')
    ax.set(xticks=[0,1],xticklabels=['Q0','Q1'],yticks=[0,1,2],yticklabels=['英國@0','法國@1','英國@2'],title=title)
axes[2].barh(range(3),a['attended_document_attention'],color='#23847c');axes[2].invert_yaxis()
axes[2].set(yticks=range(3),yticklabels=['英國@0','法國@1','英國@2'],xlim=(0,1),title='用平均 query 權重合併')
for i,v in enumerate(a['attended_document_attention']):axes[2].text(v+.02,i,f'{v:.3f}',va='center')
save('aoa.png',fig,'AoA row/column softmax and final weighted document attention.')
# Training histories: every point is a saved evaluation.
fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
for ax,kind,label in zip(axes,['pointer','sequence'],['端點模型：每題 start+end NLL','生成模型：每個有效 target 的 NLL']):
    hist=H['evaluations'][kind];steps=[r['step'] for r in hist]
    ax.plot(steps,[r['valid']['mean_NLL'] for r in hist],'-o',label=f"驗證 {len(D['splits']['valid'])} 題",color='#b34d4c')
    ax.plot(steps,[r.get('train_first64',{}).get('mean_NLL',np.nan) for r in hist],'-o',label='固定訓練前 64 題',color='#24747a')
    ax.axvline(R['models'][kind]['best_step'],ls='--',color='#606d7c',label='最低驗證 NLL')
    ax.set(xlabel='更新步數',ylabel='NLL',title=label);ax.legend(fontsize=9);ax.grid(alpha=.2)
save('training.png',fig,'Validation NLL includes step zero; fixed training subset curve starts at saved evaluation step 100.')
# Comparable metric, same 96 held-out questions.
fig,ax=plt.subplots(figsize=(9,4.7),layout='constrained')
labels=[f"隨機{R['random_span_baseline']['length_from_training_median']}字區間",'Pointer best','Pointer last','Sequence best','Sequence last']
values=[R['random_span_baseline']['holdout_character_F1']]+[R['models'][k]['evaluations'][c]['holdout']['character_F1'] for k in ['pointer','sequence'] for c in ['best','last']]
bars=ax.barh(labels,np.array(values)*100,color=['#9aa6b5','#24747a','#86b6b5','#a35471','#cfa2b2']);ax.invert_yaxis()
for bar,value in zip(bars,values):ax.text(bar.get_width()+.15,bar.get_y()+bar.get_height()/2,f'{value*100:.2f}%',va='center')
ax.set(xlabel='Raw-character macro F1 (%)',xlim=(0,max(values)*100*1.25),title=f"同一批保留資料：{len(P)} 題")
save('comparison.png',fig,'Best and last checkpoint raw-character F1, with a seeded random-span baseline.')

correct=next(x for x in P if x['position_EM'])
partial=max((x for x in P if 0<x['position_F1']<1),key=lambda x:x['position_F1'])
fig,axes=plt.subplots(2,1,figsize=(12,7.5),layout='constrained')
for ax,p in zip(axes,[correct,partial]):
    r=rows[p['id']];lo=max(0,min(p['start'],r['start'])-4);hi=min(len(r['context']),max(p['end'],r['end'])+5)
    pos=np.arange(lo,hi)
    ax.axvspan(r['start']-.45,r['end']+.45,color='#b5e1cd',alpha=.8,label='正確區間')
    ax.axvspan(p['start']-.4,p['end']+.4,color='#f8d8b4',alpha=.45,label='模型區間')
    ax.plot(pos,np.array(p['start_probabilities'])[lo:hi],'-o',ms=3,label='start 機率',color='#246e8a')
    ax.plot(pos,np.array(p['end_probabilities'])[lo:hi],'-o',ms=3,label='end 機率',color='#ab4f65')
    labels=[r['context'][i].replace('\n','換行').replace(' ','空白')+'\n'+str(i) for i in pos]
    ax.set(xticks=pos,xticklabels=labels,ylabel='機率',
       title=f"{r['question']}\nGold：{r['answer']}　Prediction：{p['prediction']}")
    ax.tick_params(axis='x',labelsize=9);ax.legend(fontsize=9,loc='upper right')
save('boundaries.png',fig,'Two observed held-out cases: exact answer and overlong boundaries, with start/end probabilities.')
# A window of the first saved passage-to-question attention; each row sums across the entire question.
p=P[0];r=rows[p['id']];a=np.array(p['question_attention']);lo=max(0,min(p['start'],r['start']));hi=min(len(r['context']),max(p['end'],r['end'])+1)
fig,ax=plt.subplots(figsize=(13,8.5),layout='constrained')
im=ax.imshow(a[lo:hi],cmap='Blues',aspect='auto',vmin=0,vmax=float(a[lo:hi].max()))
ax.set(xticks=range(len(r['question'])),xticklabels=list(r['question']),
       yticks=range(hi-lo),yticklabels=[str(i)+' '+r['context'][i] for i in range(lo,hi)],
       xlabel='問題字元',ylabel='原文位置＋字元',title=f"文章位置 {lo}–{hi-1} 對問題的 attention")
ax.tick_params(axis='x',labelsize=9);ax.tick_params(axis='y',labelsize=9)
for tick,i in zip(ax.get_yticklabels(),range(lo,hi)):
    if r['start']<=i<=r['end']:tick.set_color('#16754f');tick.set_weight('bold')
fig.colorbar(im,ax=ax,label='權重（深色較高）')
save('question-attention.png',fig,'First held-out example. Cropped passage rows, all question columns; green row labels mark gold answer.')
# Generated token trace; EOS is included in saved selected log probabilities.
s=Q[0];labels=[D['vocab'][i] for i in s['generated_ids']]+(['EOS'] if s['EOS_emitted'] else [])
probs=np.exp(s['selected_log_probabilities'])
fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained');ax.bar(range(len(labels)),probs,color='#a35471')
for i,v in enumerate(probs):ax.text(i,v+.015,f'{v:.3f}',ha='center')
ax.set(xticks=range(len(labels)),xticklabels=labels,ylim=(0,1.15),xlabel='依序生成的 token',ylabel='選字機率',
       title=f"生成：{s['prediction']}　／　正解：{s['gold']}")
ax.text(.01,.97,'排除 PAD、BOS 後的 greedy 分布；最後一格是 EOS',transform=ax.transAxes,va='top',fontsize=10)
save('sequence-tokens.png',fig,'Saved first held-out greedy trace, including EOS and the allowed-output normalization.')
same=[i for i,(p,q) in enumerate(zip(P,S)) if (p['start'],p['end'])==(q['start'],q['end'])]
same_correct=[i for i in same if P[i]['position_EM']]
i=same_correct[0] if same_correct else same[0]
j=next(k for k in range(len(P)) if (P[k]['start'],P[k]['end'])!=(S[k]['start'],S[k]['end']))
examples={
 'correct':{'row':rows[correct['id']],'prediction':{k:v for k,v in correct.items() if k not in ['start_probabilities','end_probabilities','question_attention']}},
 'partial':{'row':rows[partial['id']],'prediction':{k:v for k,v in partial.items() if k not in ['start_probabilities','end_probabilities','question_attention']}},
 'question_rotation':{'unchanged_count':len(same),'total':len(P),
   'unchanged_example':{'original':D['splits']['holdout'][i],'replacement_question':D['splits']['holdout'][(i+1)%len(P)]['question'],'answer_before':P[i]['prediction'],'answer_after':S[i]['prediction']},
   'changed_example':{'original':D['splits']['holdout'][j],'replacement_question':D['splits']['holdout'][(j+1)%len(P)]['question'],'answer_before':P[j]['prediction'],'answer_after':S[j]['prediction']}},
 'sequence_first':{'row':D['splits']['holdout'][0],'prediction':{k:v for k,v in Q[0].items() if k!='decoder_attention'}}
}
(OUT/'illustrated-cases.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(OUT/'figures.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'figures':manifest,'question_rotation':examples['question_rotation']},ensure_ascii=False))
