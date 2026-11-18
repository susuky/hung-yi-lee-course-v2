"""Plots for the QA foundations lab, drawn from saved outputs."""
from pathlib import Path
import json,textwrap,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import question_answering_foundations2020 as q

BLUE='#2a6b94';RED='#b84a4b';GOLD='#d19b36';GREEN='#388471'
def load(name):return json.loads((q.OUT/name).read_text(encoding='utf-8'))
def save(fig,name):
 q.FIG.mkdir(parents=True,exist_ok=True)
 fig.savefig(q.FIG/(name+'.png'),dpi=145,bbox_inches='tight',facecolor='white')
 Image.open(q.FIG/(name+'.png')).convert('RGB').save(q.FIG/(name+'.webp'),'WEBP',quality=92)
 plt.close(fig)

def plot_mechanisms():
 d=load('mechanisms.json')['null_without_individual_maxima']
 fig,ax=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
 x=np.arange(3);w=.34
 ax[0].bar(x-w/2,d['start_logits'],w,label='Start',color=BLUE)
 ax[0].bar(x+w/2,d['end_logits'],w,label='End',color=GOLD)
 ax[0].set(xticks=x,xticklabels=d['positions'],ylabel='Logit',title='Separate maxima would point backward')
 ax[0].legend();ax[0].set_ylim(0,5)
 vals=[d['null_score']]+[r['score'] for r in d['legal_pairs']]
 labels=['CLS + CLS']+[f"w{r['start']} to w{r['end']}" for r in d['legal_pairs']]
 ax[1].bar(labels,vals,color=[RED]+[BLUE]*3)
 for i,v in enumerate(vals):ax[1].text(i,v+.1,f'{v:g}',ha='center')
 ax[1].set(ylabel='Start + end score',title='Compare null with the best legal span',ylim=(0,7.3))
 fig.suptitle(f"Null minus span = {d['null_minus_span']:g}: abstain at threshold 0",fontsize=15)
 save(fig,'01-null-vs-span')

def plot_training():
 d=load('training.json');r=d['trace']
 y=np.array([a['batch_loss'] for a in r]);x=np.arange(1,len(y)+1)
 fig,ax=plt.subplots(figsize=(11,4.5),layout='constrained')
 ax.plot(x,y,color=BLUE,alpha=.23,lw=.7,label='Batch loss')
 if len(y)>=25:ax.plot(x[24:],np.convolve(y,np.ones(25)/25,mode='valid'),color=BLUE,lw=2,label='25-update mean')
 ax.set(xlabel='Optimizer update',ylabel='Mean of start/end cross-entropy',
        title=f"Real SQuAD 2.0, {d['steps']} fixed updates, {d['parameters']:,} parameters")
 ax.legend();save(fig,'02-training')

def plot_oracle_results():
 d=load('oracle-results.json');final=d['final']['splits']['heldout']
 keys=['always_abstain','always_answer','threshold_zero','calibrated']
 labels=['Always abstain','Always answer','Threshold 0','Calibrated']
 fig,ax=plt.subplots(1,2,figsize=(13,4.5),layout='constrained')
 x=np.arange(4);w=.34
 ax[0].bar(x-w/2,[100*final[k]['em'] for k in keys],w,color=BLUE,label='EM')
 ax[0].bar(x+w/2,[100*final[k]['f1'] for k in keys],w,color=GREEN,label='Token F1')
 ax[0].set(xticks=x,xticklabels=labels,ylabel='Percent',ylim=(0,100),title='Heldout answer scoring')
 ax[0].tick_params(axis='x',rotation=12);ax[0].legend()
 cm=np.array(final['calibrated']['confusion_actual_pred_no_yes'])
 ax[1].imshow(cm,cmap='Blues',vmin=0,vmax=max(1,cm.max()))
 for i in range(2):
  for j in range(2):ax[1].text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=20,color='white' if cm[i,j]>.6*cm.max() else '#142533')
 ax[1].set(xticks=[0,1],xticklabels=['Abstain','Answer'],yticks=[0,1],yticklabels=['No answer','Answer exists'],
           xlabel='Prediction',ylabel='Official paragraph label',title='Calibrated answerability counts')
 save(fig,'03-oracle-decisions')

def plot_thresholds():
 curve=load('final-calibration-curve.json')
 rows=load('final-heldout-predictions.json');tau=load('oracle-results.json')['final']['calibration_choice']['threshold']
 fig,ax=plt.subplots(1,2,figsize=(13,4.5),layout='constrained')
 x=[r['threshold'] for r in curve]
 for key,color,label in [('f1',BLUE,'Calibration F1'),('coverage',GOLD,'Calibration answer rate')]:
  ax[0].plot(x,[100*r[key] for r in curve],label=label,color=color)
 ax[0].axvline(tau,color=RED,ls='--',label=f'Selected {tau:.3f}')
 ax[0].set(xlabel='Null-minus-span threshold',ylabel='Percent',title='Choose the threshold on calibration only',ylim=(0,102));ax[0].legend()
 for flag,color,label in [(False,BLUE,'Answer exists'),(True,RED,'No answer')]:
  ax[1].hist([r['null_minus_span'] for r in rows if r['is_impossible']==flag],bins=24,histtype='step',lw=2,color=color,label=label)
 ax[1].axvline(tau,color='#333333',ls='--')
 ax[1].set(xlabel='Null score minus best span score',ylabel='Heldout questions',title='Overlap between the two heldout groups');ax[1].legend()
 save(fig,'04-threshold-and-scores')

def plot_answer_scores():
 cases=load('selected-examples.json')
 key=next(k for k in ('false_answer','threshold_zero_false_answer','wrong_span','correct_answer','false_abstention','correct_abstention') if k in cases)
 row=cases[key];idx=row['index']
 import torch
 batch=torch.load(q.OUT/'tokenized-data.pt',map_location='cpu',weights_only=True)['heldout']
 z=np.load(q.OUT/'final-heldout-logits.npy')[idx]
 start=row['start_token'];end=row['end_token']
 valid=np.flatnonzero(batch['context_mask'][idx].numpy())
 a=max(int(valid[0]),start-8);b=min(int(valid[-1])+1,max(end+9,start+18))
 positions=[0]+list(range(a,b))
 tok=q.tokenizer();names=tok.convert_ids_to_tokens(batch['input_ids'][idx,positions].tolist())
 fig,ax=plt.subplots(figsize=(14,5.8),layout='constrained')
 xs=np.arange(len(positions));w=.35
 ax.bar(xs-w/2,z[positions,0],w,label='Start logit',color=BLUE)
 ax.bar(xs+w/2,z[positions,1],w,label='End logit',color=GOLD)
 for i,p in enumerate(positions):
  if start<=p<=end:ax.axvspan(i-.48,i+.48,color=RED,alpha=.10)
 ax.set(xticks=xs,xticklabels=names,ylabel='Logit',title=textwrap.fill(row['question'],110))
 ax.tick_params(axis='x',rotation=55);ax.legend()
 fig.suptitle(textwrap.fill(f"{key.replace('_',' ')} | prediction: {row['prediction']} | null - span: {row['null_minus_span']:.3f}",110),fontsize=13)
 save(fig,'05-one-question-logits')

def plot_retrieval():
 d=load('retrieval-results.json');ks=[1,3,5];x=np.arange(3);w=.22
 fig,ax=plt.subplots(1,2,figsize=(13,4.7),layout='constrained')
 ax[0].bar(x-w,[100*d['top_k'][str(k)]['gold_passage_recall'] for k in ks],w,color=BLUE,label='Annotated paragraph found')
 ax[0].bar(x,[100*d['top_k'][str(k)]['gold_answer_substring_recall'] for k in ks],w,color=GOLD,label='Gold answer text found')
 ax[0].bar(x+w,[100*d['top_k'][str(k)]['forced_answer']['em'] for k in ks],w,color=GREEN,label='Final answer EM')
 ax[0].set(xticks=x,xticklabels=[f'top {k}' for k in ks],ylim=(0,100),ylabel='Percent',title=f"{d['n_questions']} answerable questions / {d['bank_size']} passages")
 ax[0].legend(fontsize=9)
 ax[1].plot(ks,[100*d['top_k'][str(k)]['forced_answer']['em'] for k in ks],'o-',color=GREEN,label='Always return the chosen span')
 ax[1].plot(ks,[100*d['top_k'][str(k)]['transferred_oracle_threshold']['em'] for k in ks],'s-',color=RED,label='Apply provided-paragraph threshold')
 ax[1].set(xticks=ks,xlabel='Retrieved passages per question',ylabel='Exact match (%)',ylim=(0,100),title='Same reader; a different evidence selection step')
 ax[1].legend(fontsize=9)
 save(fig,'06-retrieval-results')

def plot_retrieval_case():
 d=load('retrieval-candidates.json');rows=load('retrieval-predictions.json')
 possibilities=[r for r in rows if r['retrieval_k']==5 and r['gold_passage_found'] and not r['exact']]
 if not possibilities:possibilities=[r for r in rows if r['retrieval_k']==5]
 row=possibilities[0];i=row['source_question_index'];source=d['questions'][i]
 candidates=d['candidates'][i*5:(i+1)*5];banks=d['top5_bank_indices'][i]
 chosen=[source['pid']==d['bank'][int(j)]['pid'] for j in banks]
 fig=plt.figure(figsize=(14,8.6),layout='constrained');grid=fig.add_gridspec(2,1,height_ratios=[1,1.8])
 ax=fig.add_subplot(grid[0]);labels=[f"Rank {j+1}"+(' (annotated)' if chosen[j] else '') for j in range(5)]
 margins=[-r['null_minus_span'] for r in candidates]
 ax.barh(labels,margins,color=[GREEN if h else BLUE for h in chosen]);ax.invert_yaxis();ax.axvline(0,color='gray',lw=.8)
 ax.set(xlabel='Best span score minus that passage null score',title=textwrap.fill(source['question'],115))
 ax2=fig.add_subplot(grid[1]);ax2.axis('off')
 text=[]
 for j,c in enumerate(candidates):
  text.append(f"{labels[j]}: {c['title']}\n  predicted span: {c['span']}\n")
 body='\n'.join(textwrap.fill(line,125,replace_whitespace=False) for line in text)
 ax2.text(0,1,body,va='top',fontsize=11,fontfamily='DejaVu Sans')
 fig.suptitle(f"Gold answers: "+' / '.join(a['text'] for a in source['answers']),fontsize=13)
 save(fig,'07-retrieval-case')

def plot_followup():
 d=load('cost-sensitive-followup.json')['rows']
 fig,ax=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
 for a,row in zip(ax,d):
  cm=np.array(row['heldout']['confusion_actual_pred_no_yes'])
  a.imshow(cm,cmap='Blues',vmin=0,vmax=192)
  for i in range(2):
   for j in range(2):a.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=20,color='white' if cm[i,j]>115 else '#142533')
  a.set(xticks=[0,1],xticklabels=['Abstain','Answer'],yticks=[0,1],yticklabels=['No answer','Answer exists'],
        title=f"False-answer cost {row['false_answer_cost']:g}\nthreshold {row['calibration']['threshold']:.3f}")
 fig.suptitle('Change the calibration objective; keep the model and heldout questions fixed',fontsize=13)
 save(fig,'08-cost-followup')

def run():
 for fn in (plot_mechanisms,plot_training,plot_oracle_results,plot_thresholds,plot_answer_scores,plot_retrieval,plot_retrieval_case,plot_followup):fn()
 return [p.as_posix() for p in sorted(q.FIG.glob('*.webp'))]

if __name__=='__main__':print(json.dumps(run(),indent=2))
