"""Standalone PNG figures generated from saved, actually executed LM experiments."""
import json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/output/language-modeling-2017';FIG=ROOT/'assets/diagrams/language-modeling-2017';FIG.mkdir(parents=True,exist_ok=True)
A=json.loads((OUT/'analysis.json').read_text('utf-8'));D=json.loads((OUT/'data.json').read_text('utf-8'));M=json.loads((OUT/'mechanisms.json').read_text('utf-8'))
R=A['neural_results'];KINDS=['ff4','rnn','lstm'];SEEDS=[11,29,47];C={'ff4':'#2563b5','rnn':'#d47517','lstm':'#008678'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'savefig.facecolor':'white'})
meta=[]
def fig(nrows=1,ncols=1,**kwargs):return plt.subplots(nrows,ncols,figsize=(10,6.5),layout='constrained',**kwargs)
def save(f,name):
 p=FIG/(name+'.png');f.savefig(p,dpi=140);plt.close(f);meta.append({'path':str(p.relative_to(ROOT)).replace('\\','/'),'width':1400,'height':910,'kind':'computed','name':name,'data':'experiments/output/language-modeling-2017/analysis.json'})
def main():
 # Actual split sizes.
 f,ax=fig(1,3)
 for a,key,title in zip(ax,['books','sentences','target_tokens_including_eos'],['Book files','Selected sentences','Targets incl. EOS']):
  vals=[D['stats'][k][key] for k in ['train','validation','test']];bars=a.bar(['Train','Val','Test'],vals,color=['#2563b5','#8599b5','#b8c2cf'])
  a.bar_label(bars,labels=[f'{v:,}' for v in vals],padding=4,fontsize=10);a.set_title(title);a.set_ylim(0,max(vals)*1.2)
 f.suptitle('522 books split before sentence sampling',fontsize=16);save(f,'book-split')
 f,ax=fig(1,2);cats=A['test_categories']
 vals=[cats[k]['count'] for k in cats];b=ax[0].bar(list(cats),vals,color=['#64748b','#bd580f','#78917d','#2563b5']);ax[0].bar_label(b,padding=3);ax[0].set_title('10,166 held-out targets');ax[0].tick_params(axis='x',rotation=20)
 gs=A['unknown_groups'];b=ax[1].bar([g['unknown_options'] for g in gs],[g['questions'] for g in gs],color='#2563b5');ax[1].bar_label(b,padding=3);ax[1].set(xlabel='UNK options among the five',ylabel='Question count',title='1,040 completion questions')
 f.suptitle('What each evaluation is counting',fontsize=16);save(f,'token-coverage')
 f,ax=fig();bottom=np.zeros(3)
 for label,vals,col in [('Input embeddings',[384064]*3,'#90aad1'),('Core',[A['core_parameters'][k] for k in KINDS],'#dc9d58'),('Output + bias',[780000]*3,'#24718a')]:
  ax.bar(KINDS,vals,bottom=bottom,label=label,color=col);bottom+=vals
 ax.set(ylabel='Stored scalar parameters',title='Same 12,000-class output; 32-dimensional embeddings');ax.legend(loc='upper center',ncol=3,fontsize=10)
 for i,v in enumerate(bottom):ax.text(i,v+18000,f'{int(v):,}',ha='center')
 ax.set_ylim(0,bottom.max()*1.27);save(f,'parameter-budget')
 f,ax=fig(1,2)
 for i,r in enumerate(A['count_results']):
  t=r['validation_trials'];ax[0].plot([x['alpha'] for x in t],[x['validation_ce'] for x in t],'-o',label=r['kind'])
 ax[0].set(xscale='log',xlabel='Add-alpha',ylabel='Validation CE',title='Choose alpha on validation');ax[0].legend()
 mix=A['interpolated_counts'];w=mix['selected_weights_unigram_bigram_trigram'];b=ax[1].bar(['1-gram','2-gram','3-gram'],w,color=['#8599b5','#2563b5','#d47517']);ax[1].bar_label(b,fmt='%.1f',padding=3);ax[1].set(ylim=(0,1.05),ylabel='Mixture weight',title='Validation-selected interpolation\n66 candidates on a 0.1 grid')
 save(f,'ngram-smoothing')
 labels=['1-gram','2-gram','3-gram','Mix']+KINDS
 vals=[r['test']['ppl'] for r in A['count_results']]+[mix['test']['ppl']]+[np.mean([r['test']['ppl'] for r in R if r['kind']==k]) for k in KINDS]
 f,ax=fig();b=ax.bar(labels,vals,color=['#aeb8c5']*4+[C[k] for k in KINDS],alpha=.85);ax.bar_label(b,labels=[f'{v:.1f}' for v in vals],padding=6)
 for ki,k in enumerate(KINDS):
  for j,r in enumerate([r for r in R if r['kind']==k]):ax.scatter(4+ki+(j-1)*.13,r['test']['ppl'],color='black',s=22,zorder=4)
 ax.set(yscale='log',ylim=(min(vals)*.7,max(vals)*1.6),ylabel='Held-out PPL (log scale)',title='Same tokens, vocabulary and EOS rule\nNeural bars: mean of three seeds; black dots: each seed')
 save(f,'heldout-results')
 f,ax=fig(3,1,sharex=True)
 for ki,k in enumerate(KINDS):
  for si,seed in enumerate(SEEDS):
   r=next(r for r in R if r['kind']==k and r['seed']==seed);h=r['history'];col=['#2563b5','#008678','#d47517'][si]
   ax[ki].plot([x['epoch'] for x in h],[x['validation']['ce'] for x in h],'-o',color=col,label=f'seed {seed}')
   ax[ki].plot([x['epoch'] for x in h[1:]],[x['pre_update_training_ce'] for x in h[1:]],'--',color=col,alpha=.65)
  ax[ki].set(ylabel='CE',title=k.upper())
 ax[0].legend(ncol=3,loc='upper right');ax[2].set_xlabel('Epoch');f.suptitle('Solid: validation at epoch end | Dashed: training loss during updates',fontsize=13);save(f,'learning-curves')
 allmodels=A['count_results']+[mix]+[{'question_results':{key:np.mean([r['question_results'][key] for r in R if r['kind']==k]) for key in ['blank_accuracy','full_accuracy','known_blank_accuracy','known_full_accuracy']}} for k in KINDS]
 f,ax=fig(2,1,sharex=True);x=np.arange(7)
 for a,keys,title in [(ax[0],('blank_accuracy','full_accuracy'),'All 1,040 questions'),(ax[1],('known_blank_accuracy','known_full_accuracy'),'All five options in vocabulary: 238 questions')]:
  for j,(key,col,lab) in enumerate(zip(keys,['#86a8d3','#176d87'],['Blank only','Full sentence'])):
   y=np.array([r['question_results'][key] for r in allmodels])*100;a.bar(x+(j-.5)*.32,y,.3,color=col,label=lab)
  a.axhline(20,color='#9a6b3e',ls=':',label='Uniform choice: 20%');a.set(ylabel='Accuracy (%)',title=title);a.set_ylim(0,max(35,max(y)*1.2))
 ax[0].legend(ncol=3,fontsize=9);ax[1].set_xticks(x,labels);save(f,'sentence-accuracy')
 f,ax=fig(1,2)
 for k in KINDS:
  rr=[r for r in R if r['kind']==k]
  for a,key in zip(ax,['full_accuracy','known_full_accuracy']):
   a.scatter([r['test']['ppl'] for r in rr],[r['question_results'][key]*100 for r in rr],color=C[k],label=k,s=60)
   for r in rr:
    offset=(-5,8) if k=='ff4' and r['seed']==29 else ((5,-12) if k=='ff4' and r['seed']==47 else (4,4))
    a.annotate(str(r['seed']),(r['test']['ppl'],r['question_results'][key]*100),xytext=offset,ha='right' if offset[0]<0 else 'left',textcoords='offset points',fontsize=9)
 ax[0].set(title='All questions',xlabel='Novel test PPL',ylabel='Full-sentence accuracy (%)');ax[1].set(title='238 known-option questions',xlabel='Novel test PPL');ax[0].legend();f.suptitle('Each point is one trained model; labels are seeds',fontsize=15);save(f,'ppl-vs-fill')
 for label in ['success','regression']:
  c=A['cases'][label];f,ax=fig(2,1);x=np.arange(5);b=np.array([r['blank'] for r in c['scores']]);full=np.array([r['tail_total'] for r in c['scores']])
  ax[0].bar(x-.18,b-b.max(),.34,label='Blank only',color='#86a8d3');ax[0].bar(x+.18,full-full.max(),.34,label='Full sentence',color='#176d87');ax[0].set_xticks(x,c['choices']);ax[0].set(ylabel='Score minus method maximum',title=f'Question {c["question_id"]}: {label}');ax[0].legend()
  start=c['blank_position'];delta=np.array(c['full_minus_blank_by_token'][start:]);words=['[candidate]']+c['words_full_choice'][start+1:]
  ax[1].bar(np.arange(len(delta)),delta,color=['#d47517']+['#24718a' if v>=0 else '#a36d6d' for v in delta[1:]],label='Per-token delta');ax[1].plot(np.arange(len(delta)),np.cumsum(delta),'o-',color='#263547',markersize=3,label='Cumulative delta');ax[1].legend(fontsize=9);ax[1].axhline(0,color='black',lw=.8);ax[1].set_xticks(np.arange(len(delta)),words,rotation=55,ha='right',fontsize=9)
  old=c['choices'][c['blank_option']];new=c['choices'][c['full_option']];ax[1].set(ylabel='Delta log p',title=f'Full choice ({new}) minus blank choice ({old}); sum = {delta.sum():.4f}')
  save(f,'sentence-'+label)
 f,ax=fig(2,1);tail=A['context_influence']
 for k in KINDS:
  delta=tail[k]['delta_from_blank'];ax[0].plot(range(len(delta)),delta,'-o',markersize=3,color=C[k],label=k)
 ax[0].axvline(4.5,color='#666',ls=':');ax[0].axhline(0,color='black',lw=.8);ax[0].set_yscale('symlog',linthresh=1e-4);ax[0].set(xlabel='Offset from candidate (0 = candidate)',ylabel='Delta log p, option b - a',title='A four-input FF model has no candidate input after offset4');ax[0].legend()
 maxv=[tail[k]['max_suffix_difference_beyond_4'] or 0 for k in KINDS];bars=ax[1].bar(KINDS,maxv,color=[C[k] for k in KINDS]);ax[1].bar_label(bars,labels=[f'{v:.7f}' for v in maxv],padding=4);ax[1].set(ylabel='Maximum absolute delta',title='Following-token offsets5 and later');save(f,'context-window')
 c=A['cases']['oov'];f,ax=fig(1,2);raw=[r['blank'] for r in c['scores']];bars=ax[0].bar(range(5),raw,color=['#bd580f' if r['id']==0 else '#2563b5' for r in c['scores']]);ax[0].set_xticks(range(5),c['choices'],rotation=40,ha='right');ax[0].set(ylabel='Blank log p',title=f'Question {c["question_id"]}: shared UNK scores')
 ax[1].axis('off');tab=ax[1].table(cellText=[[r['option'],r['word'],r['represented_token'],f'{r["tail_total"]:.3f}'] for r in c['scores']],colLabels=['Choice','Original word','Model token','Tail score'],loc='center',cellLoc='center');tab.auto_set_font_size(False);tab.set_fontsize(9);tab.scale(1,1.8);save(f,'oov-collisions')
 f,ax=fig(2,1);x=np.arange(12)
 for j,r in enumerate(A['temperature_probabilities']):ax[0].bar(x+(j-1)*.25,r['top_probabilities'],.24,label=f'T={r["temperature"]}')
 ax[0].set_xticks(x,A['temperature_top_words'],rotation=30,ha='right');ax[0].set(ylabel='Next-token probability',title='Same frozen FF4 seed11, same prefix: <bos> the');ax[0].legend()
 tt=A['temperature_probabilities'];ax[1].plot([r['temperature'] for r in tt],[r['entropy'] for r in tt],'-o');ax[1].set(xlabel='Temperature',ylabel='Entropy (nats)',title='Entropy computed over all12,000 output classes');save(f,'temperature')
 delay=json.loads((OUT/'delay-results.json').read_text('utf-8'))
 f,ax=fig()
 for k in KINDS:
  rr=[r for r in delay if r['kind']==k];gaps=[x['gap'] for x in rr[0]['curves']];ys=np.array([[x['recall_accuracy'] for x in r['curves']] for r in rr])
  for y in ys:ax.plot(gaps,y,color=C[k],alpha=.3,lw=1)
  ax.plot(gaps,ys.mean(0),'-o',color=C[k],lw=2,label=k)
 ax.axvspan(1,12,color='#a5b7cd',alpha=.15);ax.axhline(.25,ls=':',color='#666');ax.set(xscale='log',xticks=gaps,xticklabels=gaps,ylim=(0,1.03),xlabel='Number of random filler tokens',ylabel='Recall accuracy',title='Train gaps1..12 (shaded); evaluate512examples per gap');ax.legend();save(f,'delay-curves')
 f,ax=fig(2,1,sharex=True)
 for k in KINDS:
  for r in [r for r in delay if r['kind']==k]:
   h=r['validation_history'];xx=[v['step'] for v in h];ax[0].plot(xx,[v['ce'] for v in h],color=C[k],alpha=.5);ax[1].plot(xx,[v['recall_accuracy'] for v in h],color=C[k],alpha=.5)
 ax[0].set(ylabel='Full-token validation CE',title='Checkpoint selection uses full-token CE');ax[1].set(xlabel='Updates',ylabel='Validation recall accuracy',ylim=(0,1.03));ax[0].legend(handles=[Line2D([0],[0],color=C[k],label=k) for k in KINDS]);save(f,'delay-learning')
 z=np.load(OUT/'delay-lstm-s11.npz');f,ax=fig(2,1)
 for a,key,title in zip(ax,['trace_hidden','trace_cell'],['Hidden h: cue0 minus cue1','Cell c: cue0 minus cue1']):
  diff=(z[key][0]-z[key][1]).T;v=max(np.abs(diff).max(),1e-8);im=a.imshow(diff,aspect='auto',cmap='RdBu_r',vmin=-v,vmax=v,interpolation='nearest');f.colorbar(im,ax=a);a.set(ylabel='State coordinate',title=title);a.grid(False)
 ax[1].set_xlabel('Input position: BOS, cue, same64fillers, separator');save(f,'delay-memory')

 pa=A['delay_position_analysis'];names=pa['groups'];short=['First cue','Fillers','SEP','Repeated cue','EOS'];f,axes=fig(3,1,sharex=True);x=np.arange(5)
 for ax,k in zip(axes,KINDS):
  rr=[r for r in pa['models'] if r['kind']==k]
  for j,(stage,col) in enumerate([('initial','#a7b4c5'),('selected',C[k])]):
   vals=[np.mean([r['stages'][stage]['groups'][g]['ce'] for r in rr]) for g in names]
   ax.bar(x+(j-.5)*.32,vals,.3,color=col,label=stage)
  ax.set(ylabel='CE per category',title=k.upper())
 axes[0].legend(ncol=2,fontsize=9);axes[-1].set_xticks(x,short)
 f.suptitle('Fixed validation sequences | Mean of three seeds\nInitial weights versus validation-selected weights',fontsize=14)
 save(f,'delay-position-loss')

 nce=[np.load(OUT/f'nce-s{s}.npz') for s in SEEDS];modes=['mle','nce','uncorrected'];co={'mle':'#2563b5','nce':'#008678','uncorrected':'#d47517'}
 f,ax=fig(1,2)
 for mode in modes:
  vals=np.stack([z[mode+'_metrics'] for z in nce]);x=np.arange(vals.shape[1])
  for y in vals:
   ax[0].plot(x,y[:,0],color=co[mode],alpha=.2,lw=.7);ax[1].plot(x,y[:,2],color=co[mode],alpha=.2,lw=.7)
  ax[0].plot(x,vals[:,:,0].mean(0),color=co[mode],label=mode);ax[1].plot(x,vals[:,:,2].mean(0),color=co[mode],label=mode)
 ax[0].axhline(M['nce_oracle']['oracle_ce'],ls=':',color='#444');ax[0].set(xlabel='Updates',ylabel='Expected normalized CE',title='Known true distribution');ax[1].set(xlabel='Updates',ylabel='Mean absolute probability error',title='4 histories x8words');ax[0].legend();save(f,'nce-objectives')
 f,ax=fig(3,1,sharex=True)
 for a,mode in zip(ax,modes):
  vals=np.stack([z[mode+'_metrics'][:,3:] for z in nce])
  for h in range(4):a.plot(np.arange(2401),vals[:,:,h].mean(0),label=f'history{h}')
  a.axhline(0,color='#333',ls=':');a.set(ylabel='log Z',title=mode)
 ax[0].legend(ncol=4,fontsize=9);ax[2].set_xlabel('Updates');save(f,'nce-normalization')
 f,ax=fig();x=np.arange(8);p=np.array(M['nce_oracle']['P'])[0];ax.bar(x-.3,p,.18,label='True distribution',color='#465568')
 for j,mode in enumerate(modes):
  logits=nce[0][mode+'_states'][-1,0];v=np.exp(logits-logits.max());v/=v.sum();ax.bar(x+(j-1)*.2+.1,v,.18,label=mode,color=co[mode])
 ax.set(xlabel='Word ID',ylabel='Probability',title='History0, seed11: all four distributions normalized');ax.set_xticks(x);ax.legend();save(f,'nce-distributions')
 f,ax=fig(1,2);sm=M['softmax'];b=ax[0].bar(['word1','word2','word3'],sm['probabilities'],color='#2563b5');ax[0].bar_label(b,fmt='%.5f',padding=3);ax[0].set(ylim=(0,1),title='Softmax of logits(1,2,-1)',ylabel='Probability')
 b=ax[1].bar(['word1','word2','word3'],sm['gradient_logits'],color=['#008678','#d47517','#d47517']);ax[1].bar_label(b,fmt='%.5f',padding=3);ax[1].axhline(0,color='black');ax[1].set(title='CE gradient when correct=word1',ylabel='p - onehot');save(f,'softmax-gradient')
 z=np.load(OUT/'glu-causality.npz');f,ax=fig(3,1,sharex=True)
 for a,k,kc,title in zip(ax,['input','output','second_output'],['changed_input','changed_output','second_changed_output'],['Input channel0','Layer1 feature0','Layer2 feature0']):
  a.plot(z[k][:,0],'-o',label='Original');a.plot(z[kc][:,0],'--x',label='Change inputs from position4');a.axvspan(3.5,8.5,color='#94a3b8',alpha=.16);a.set_title(title)
 ax[0].legend(fontsize=9);ax[2].set_xlabel('Zero-based input position');save(f,'glu-causality')
 f,ax=fig();v=M['greedy_counterexample']['global_probabilities'];b=ax.bar(['L1','L2','L3','L4','R1','R2'],v,color=['#90a5c2']*4+['#008678','#008678']);ax.bar_label(b,fmt='%.3f',padding=4);ax.set(ylim=(0,.48),ylabel='Full word probability',title='Left class=0.6 | Right class=0.4\nLargest leaf is R1=0.396');save(f,'greedy-counterexample')
 f,ax=fig(1,2);mm=M['memory'];old=np.array(mm['M_previous']);new=np.array(mm['M_after_write']);read=mm['read_with_previous_address']
 for i in range(3):ax[0].scatter(old[0,i],old[1,i],s=90);ax[0].annotate(f'slot{i+1}, weight={mm["omega_previous"][i]}',(old[0,i],old[1,i]),xytext=(4,6),textcoords='offset points',fontsize=9)
 ax[0].scatter(*read,marker='*',s=190,color='#a95514');ax[0].annotate(f'read=({read[0]:.1f},{read[1]:.1f})',read,xytext=(7,-16),textcoords='offset points');ax[0].set(xlim=(-.3,4.4),ylim=(-.3,2.6),title='Read with previous address',xlabel='Coordinate1',ylabel='Coordinate2')
 ax[1].axis('off');tab=ax[1].table(cellText=[[f'{x:.3f}' for x in row] for row in new],rowLabels=['coord1','coord2'],colLabels=['slot1','slot2','slot3'],cellLoc='center',loc='center');tab.scale(1,2);ax[1].set_title('After erase/add with current address\nomega=(0.6,0.3,0.1)');save(f,'external-memory')
 (OUT/'figures.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');print(json.dumps({'figures':len(meta),'paths':[r['path'] for r in meta]}),flush=True)
if __name__=='__main__':main()
