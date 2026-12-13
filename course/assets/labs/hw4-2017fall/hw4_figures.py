"""Figures and diagnostics from the fixed HW4 runs; no training."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
COLORS=['#2463a0','#dc7844','#41836c','#9a58a5','#a88b25']
NAMES=['rnn-keep','rnn-drop','bow','rnn-semi','rnn-control']
LABELS=['RNN keep','RNN drop','BoW','RNN semi','RNN control']
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def save(fig,path):
 fig.savefig(path,dpi=150,bbox_inches='tight',facecolor='white');plt.close(fig)
def make_all(out=None):
 out=Path(out or ROOT);out.mkdir(parents=True,exist_ok=True)
 tr=ROOT/'training';g=read(ROOT/'results.json')['groups'];sm=read(tr/'summary.json')
 m={x['model']:x for x in sm['models']};raw=read(tr/'raw-subsets.json')
 y=np.load(tr/'data.npz')['test_y'].astype(int)
 pred={n:np.load(tr/n/'best-predictions.npz') for n in NAMES}
 plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
 files=[]
 def done(fig,name):save(fig,out/name);files.append(name)
 # 1 order trace
 fig,ax=plt.subplots(figsize=(8,4))
 for i,t in enumerate(g['rnn_bptt']['traces'][:2]):
  ax.plot(range(4),t['hidden_including_h0'],'o-',color=COLORS[i],label=['good / but / hot','hot / but / good'][i]+f"  p={t['probability']:.4f}")
 ax.axhline(0,color='#aaa',lw=.8);ax.set(xlabel='Time step',ylabel='Hidden state',xticks=range(4),title='Same words, different recurrence');ax.legend()
 done(fig,'01-rnn-order.png')
 # 2 padding
 fig,ax=plt.subplots(figsize=(8,4))
 for i,key in enumerate(['real_only','pre_unmasked','post_unmasked','pre_masked','post_masked']):
  v=g['padding_mask'][key];ax.plot(range(1,len(v['states'])+1),v['states'],'o-',label=key.replace('_',' '),color=COLORS[i])
 ax.set(xlabel='Processed position',ylabel='Hidden state',title='A padding token changes an unmasked RNN');ax.legend(ncols=2,fontsize=9);done(fig,'02-padding.png')
 # 3 gates
 fig,ax=plt.subplots(figsize=(7,4));x=np.linspace(-5,5,501)
 ax.plot(x,np.clip(.2*x+.5,0,1),label='Keras 2.0.8 hard sigmoid')
 ax.plot(x,1/(1+np.exp(-x)),label='Sigmoid')
 ax.set(xlabel='Gate preactivation',ylabel='Gate value',title='Gate activation versions');ax.legend();done(fig,'03-gates.png')
 # 4 base learning
 fig,axs=plt.subplots(1,2,figsize=(10,4))
 for i,n in enumerate(NAMES[:3]):
  h=read(tr/n/'history.json');steps=[x['step'] for x in h]
  axs[0].plot(steps,[x['train']['accuracy'] for x in h],ls='--',color=COLORS[i],alpha=.65)
  axs[0].plot(steps,[x['valid']['accuracy'] for x in h],'-o',color=COLORS[i],label=LABELS[i])
  axs[1].plot(steps,[x['valid']['bce'] for x in h],'-o',color=COLORS[i],label=LABELS[i])
 axs[0].set(title='Train (dashed) / validation (solid)',xlabel='Update',ylabel='Accuracy')
 axs[1].set(title='Validation BCE',xlabel='Update',ylabel='BCE')
 axs[0].legend(fontsize=9);fig.tight_layout();done(fig,'04-base-learning.png')
 # 5 compare selected
 fig,axs=plt.subplots(1,2,figsize=(10,4));x=np.arange(5);width=.24
 for j,split in enumerate(['train','valid','test']):
  vals=[m[n]['best'][split]['accuracy'] for n in NAMES]
  axs[0].bar(x+(j-1)*width,vals,width,label={'train':'Train','valid':'Validation','test':'Heldout'}[split])
 axs[0].set(xticks=x,xticklabels=LABELS,ylim=(0,1),ylabel='Accuracy',title='Validation-selected checkpoints');axs[0].tick_params(axis='x',rotation=25);axs[0].legend(fontsize=9,loc='upper center',ncol=3)
 vals=[m[n]['best']['test']['bce'] for n in NAMES]
 bars=axs[1].bar(x,vals,color=COLORS)
 for b,v in zip(bars,vals):axs[1].text(b.get_x()+b.get_width()/2,v+.008,f'{v:.3f}',ha='center',fontsize=9)
 axs[1].set(xticks=x,xticklabels=LABELS,ylabel='Heldout BCE',ylim=(0,max(vals)*1.18),title='Probability quality');axs[1].tick_params(axis='x',rotation=25)
 fig.tight_layout();done(fig,'05-model-results.png')
 # 6 exact questions
 fig,ax=plt.subplots(figsize=(8,4));x=np.arange(5)
 for j in range(2):ax.bar(x+(j-.5)*.35,[m[n]['queries'][j]['probability'] for n in NAMES],.35,label=['good day, but hot','hot, but good day'][j])
 ax.axhline(.5,color='gray',ls='--');ax.set(xticks=x,xticklabels=LABELS,ylim=(0,1),ylabel='P(positive)',title='The two original Report sentences');ax.legend(fontsize=9);done(fig,'06-report-queries.png')
 # 7 punctuation
 fig,ax=plt.subplots(figsize=(8,4));x=np.arange(3)
 for i,n in enumerate(['rnn-keep','rnn-drop']):
  vals=[m[n]['queries'][j]['probability'] for j in [4,5,7]]
  bars=ax.bar(x+(i-.5)*.35,vals,.35,color=COLORS[i],label=LABELS[i])
  for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+.01,f'{v:.3f}',ha='center',fontsize=9)
 ax.set(xticks=x,xticklabels=['this is good !','this is good ?','this is good'],ylim=(0,1.08),ylabel='P(positive)',title='Changing only the punctuation');ax.legend(loc='lower right');fig.tight_layout();done(fig,'07-punctuation.png')
 # 8 pseudo
 rounds=read(tr/'rnn-semi/rounds.json')
 fig,axs=plt.subplots(1,2,figsize=(10,4));x=np.arange(1,4)
 neg=np.array([r['negative'] for r in rounds]);pos=np.array([r['positive'] for r in rounds])
 axs[0].bar(x,neg,label='Pseudo negative',color=COLORS[0]);axs[0].bar(x,pos,bottom=neg,label='Pseudo positive',color=COLORS[1])
 for a,r in zip(x,rounds):axs[0].text(a,r['selected']+150,str(r['selected']),ha='center')
 axs[0].set(xlabel='Round',xticks=x,ylabel='Selected sentences',title='A fresh selection from the same 20,000');axs[0].legend(fontsize=9)
 for i in range(1,4):
  pp=np.load(tr/'rnn-semi'/f'round-{i}-pseudo.npz')['probabilities']
  axs[1].hist(pp,bins=np.linspace(0,1,21),histtype='step',lw=1.8,label=f'Round {i}')
 for v in [.1,.9]:axs[1].axvline(v,color='gray',ls=':')
 axs[1].set(xlabel='P(positive)',ylabel='Sentences',title='Teacher probabilities');axs[1].legend();fig.tight_layout();done(fig,'08-pseudo-pool.png')
 # 9 extension
 fig,axs=plt.subplots(1,2,figsize=(10,4))
 for n,col,label in [('rnn-semi',COLORS[3],'With pseudo labels'),('rnn-control',COLORS[4],'Labeled only')]:
  h=read(tr/n/'history.json')
  for ax,key in zip(axs,['accuracy','bce']):ax.plot([r['step'] for r in h],[r['valid'][key] for r in h],'-o',color=col,label=label)
 for ax in axs:
  for step in [200,400]:ax.axvline(step,color='#ccc',ls=':')
  ax.set_xlabel('Additional update');ax.legend(fontsize=9)
 axs[0].set(title='Validation accuracy',ylabel='Accuracy');axs[1].set(title='Validation BCE',ylabel='BCE')
 fig.tight_layout();done(fig,'09-extension-learning.png')
 # diagnostics and confidence
 data={'rounds':[{**r,'pseudo_weight':r['selected']/r['training_population']} for r in rounds],'confidence':{},'confusion':{},'order_diagnostic':{},'error_examples':{}}
 diag=read(tr/'diagnostics.json')
 for n in NAMES:
  p=pred[n]['test_probabilities'];z=pred[n]['test_logits'];yp=(p>=.5).astype(int);conf=np.maximum(p,1-p);correct=yp==y
  bins=[]
  for lo,hi in zip([.5,.6,.7,.8,.9],[.6,.7,.8,.9,1.0000001]):
   ix=(conf>=lo)&(conf<hi);cnt=int(ix.sum())
   bins.append({'lower':lo,'upper':min(hi,1),'count':cnt,'mean_confidence':float(conf[ix].mean()) if cnt else None,'accuracy':float(correct[ix].mean()) if cnt else None})
  hc=(p<.1)|(p>.9)
  data['confidence'][n]={'bins':bins,'strict_90_count':int(hc.sum()),'strict_90_correct':int(correct[hc].sum()),'strict_90_accuracy':float(correct[hc].mean()) if hc.any() else None,'strict_90_mean_confidence':float(conf[hc].mean()) if hc.any() else None}
  cm=np.array([[np.sum((y==i)&(yp==j)) for j in range(2)] for i in range(2)])
  data['confusion'][n]=cm.tolist()
  orig=np.array(diag[n]['original']['probabilities']);r={}
  for key in ['word_order_reversed','punctuation_removed']:
   pp=np.array(diag[n][key]['probabilities'])
   r[key]={'n':len(pp),'mean_absolute_probability_change':float(np.mean(np.abs(pp-orig))),'maximum_absolute_probability_change':float(np.max(np.abs(pp-orig))),'label_changed':int(np.sum((pp>=.5)!=(orig>=.5)))}
  data['order_diagnostic'][n]=r
  ids=np.flatnonzero(~correct);ids=sorted(ids,key=lambda i:-conf[i])[:5]
  data['error_examples'][n]=[{'heldout_row':int(i),'original_index':int(raw['test']['original_indices'][i]),'text':raw['test']['text'][i],'label':int(y[i]),'probability':float(p[i]),'prediction':int(yp[i])} for i in ids]
 # 10 calibration
 fig,ax=plt.subplots(figsize=(7,4));ax.plot([.5,1],[.5,1],'--',color='gray',label='Confidence = accuracy')
 for n,col,label in [('rnn-keep',COLORS[0],'RNN keep'),('rnn-semi',COLORS[3],'RNN semi'),('bow',COLORS[2],'BoW')]:
  b=data['confidence'][n]['bins'];ax.plot([r['mean_confidence'] for r in b],[r['accuracy'] for r in b],'-o',color=col,label=label)
 ax.set(xlabel='Mean prediction confidence',ylabel='Observed accuracy',xlim=(.5,1),ylim=(.4,1),title='Heldout reliability by confidence bin');ax.legend();done(fig,'10-confidence.png')
 # 11 confusion
 fig,axs=plt.subplots(1,3,figsize=(10,3.7));mx=max(max(map(max,data['confusion'][n])) for n in ['rnn-keep','bow','rnn-semi'])
 for ax,n in zip(axs,['rnn-keep','bow','rnn-semi']):
  cm=np.array(data['confusion'][n]);ax.imshow(cm,cmap='Blues',vmin=0,vmax=mx)
  for i in range(2):
   for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>mx*.55 else '#122539',fontsize=13)
  ax.set(xticks=[0,1],yticks=[0,1],xlabel='Predicted label',ylabel='True label',title=n)
 fig.tight_layout();done(fig,'11-confusion.png')
 # 12 perturbation
 fig,axs=plt.subplots(1,2,figsize=(10,4));x=np.arange(5)
 for j,key in enumerate(['word_order_reversed','punctuation_removed']):
  vals=[data['order_diagnostic'][n][key]['mean_absolute_probability_change'] for n in NAMES]
  axs[0].bar(x+(j-.5)*.36,vals,.36,label=['Reverse token order','Remove punctuation'][j])
  vals=[data['order_diagnostic'][n][key]['label_changed'] for n in NAMES]
  axs[1].bar(x+(j-.5)*.36,vals,.36,label=['Reverse token order','Remove punctuation'][j])
 for ax in axs:ax.set_xticks(x,LABELS,rotation=25)
 axs[0].set(ylabel='Mean |change in P(positive)|',title='256 heldout texts');axs[0].legend(fontsize=8)
 axs[1].set(ylabel='Number of changed labels',title='Compare to each model on original text')
 fig.tight_layout();done(fig,'12-order-diagnostic.png')
 (out/'figure-data.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 (out/'figure-files.json').write_text(json.dumps(files,indent=2)+'\n',encoding='utf-8')
 return {'files':files,'confidence':{k:{a:b for a,b in v.items() if a!='bins'} for k,v in data['confidence'].items()},'order_diagnostic':data['order_diagnostic'],'error_examples':data['error_examples']}
if __name__=='__main__':print(json.dumps(make_all(),ensure_ascii=False,indent=2))
