"""Derived frozen-model analyses. No main-model retraining."""
from language_model2017_model import *
import collections
KINDS=['ff4','rnn','lstm'];SEEDS=[11,29,47]
def count_interpolation(data):
 z=np.load(OUT/'count-baselines.npz');un=z['unigram_counts'];total_un=int(un.sum());counts={2:{},3:{}};totals={2:{},3:{}}
 for n,h1,h2,w,c in z['ngram_counts']:
  key=int(h2) if n==2 else (int(h1),int(h2));n=int(n);counts[n].setdefault(key,{})[int(w)]=int(c);totals[n][key]=totals[n].get(key,0)+int(c)
 settings=json.loads((OUT/'count-baselines.json').read_text('utf-8'))
 def all_logs(a):
  logs=np.zeros((3,*a.shape),np.float64)
  for i,row in enumerate(a):
   hist=[BOS,BOS]
   for t,w in enumerate(row):
    if w==PAD:break
    for ni,n in enumerate([1,2,3]):
     alpha=settings[ni]['alpha']
     if n==1:c=un[w];den=total_un
     else:
      key=hist[-1] if n==2 else tuple(hist[-2:]);c=counts[n].get(key,{}).get(int(w),0);den=totals[n].get(key,0)
     logs[ni,i,t]=np.log((c+alpha)/(den+alpha*V))
    hist.append(int(w))
  return logs
 valid=all_logs(data['validation']);mask=data['validation']!=PAD;grid=[]
 for third in range(11):
  for second in range(11-third):
   w=np.array([10-third-second,second,third],float)/10
   p=np.sum(w[:,None,None]*np.exp(valid),axis=0);ce=float(-np.log(p)[mask].mean())
   grid.append([*w,ce])
 selected=min(grid,key=lambda x:x[-1]);weights=np.array(selected[:3]);qa,_,answers=questions_data()
 tl0=all_logs(data['test']);ql0=all_logs(qa)
 tl=np.log(np.sum(weights[:,None,None]*np.exp(tl0),axis=0));ql=np.log(np.sum(weights[:,None,None]*np.exp(ql0),axis=0))
 tl[data['test']==PAD]=0;ql[qa==PAD]=0
 qs,qarr=question_summary(ql,answers);ce=float(-tl.sum()/(data['test']!=PAD).sum())
 result={'name':'interpolated-1/2/3-gram','grid_candidates':len(grid),'selected_weights_unigram_bigram_trigram':selected[:3],'validation_ce':selected[3],'test':{'ce':ce,'ppl':math.exp(ce)},'question_results':qs,'selection':'components use their previously selected alpha;66weights on0.1simplex selected by validation CE, test and question answers not used'}
 np.savez_compressed(OUT/'count-interpolation.npz',grid=np.array(grid),weights=weights,validation_component_logp=valid,test_logp=tl,question_logp=ql,**qarr)
 (OUT/'count-interpolation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 return result

def delay_position_analysis():
 from language_model2017_delay import metrics as delay_metrics
 data=np.load(OUT/'delay-data.npz')
 valid=data['validation'];cue=data['validation_cue'];gaps=data['validation_gap']
 names=['initial_cue','fillers','separator','repeated_cue','EOS']
 def masks(a,gg):
  masks={k:np.zeros(a.shape,bool) for k in names}
  for i,g in enumerate(gg):
   masks['initial_cue'][i,0]=True;masks['fillers'][i,1:g+1]=True
   masks['separator'][i,g+1]=True;masks['repeated_cue'][i,g+2]=True;masks['EOS'][i,g+3]=True
  return masks
 def grouped(a,gg,lp,pred):
  mm=masks(a,gg);total=int((a!=10).sum())
  return {k:{'tokens':int(m.sum()),'token_fraction':float(m.sum()/total),'ce':float(-lp[m].astype(np.float64).mean()),'accuracy':float((pred[m]==a[m]).mean())} for k,m in mm.items()}
 rows=[];arrays={}
 for seed in SEEDS:
  for kind in KINDS:
   name=kind+'-s'+str(seed);model=LanguageModel(kind,seed,vocabulary=10,embedding=12,hidden=24)
   z=np.load(OUT/f'delay-{name}.npz');row={'kind':kind,'seed':seed,'stages':{},'gaps':[]}
   for stage,prefix in [('initial','initial__'),('selected','selected__')]:
    loadstate(model,z,prefix);m,lp,pred,cp=delay_metrics(model,valid,cue,gaps)
    row['stages'][stage]={'full':m,'groups':grouped(valid,gaps,lp,pred)}
    arrays[name+'_'+stage+'_logp']=lp;arrays[name+'_'+stage+'_predictions']=pred
   for gap in [1,4,8,12,16,24,32,64]:
    a=data[f'gap{gap}'];row['gaps'].append({'gap':gap,'groups':grouped(a,np.full(len(a),gap),z[f'gap{gap}_logp'],z[f'gap{gap}_prediction'])})
   rows.append(row);z.close()
 np.savez_compressed(OUT/'delay-position-analysis.npz',**arrays)
 result={'groups':names,'validation_rows':len(valid),'selection':'initial and previously validation-selected saved weights; no training updates','models':rows}
 (OUT/'delay-position-analysis.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 return result

def main():
 data=np.load(OUT/'data.npz')
 records=[json.loads((OUT/f'{k}-s{s}.json').read_text('utf-8')) for s in SEEDS for k in KINDS]
 counts=json.loads((OUT/'count-baselines.json').read_text('utf-8'));mix=count_interpolation(data)
 qa,_,answers=questions_data();qs=D['questions']
 unknown=np.array([sum(w==0 for w in q['choice_ids']) for q in qs]);known=unknown==0
 distinct=np.array([len(set(q['choice_ids'])) for q in qs]);correct_unknown=np.array([q['choice_ids'][a]==0 for q,a in zip(qs,answers)])
 saved={}
 for r in records:
  z=np.load(OUT/(r['name']+'.npz'));saved[r['name']]={k:z[k] for k in ['blank_predictions','full_predictions','blank_scores','full_scores','prefix_scores','suffix_scores','question_logp','test_logp','test_prediction']};z.close()
 ref=saved['ff4-s11'];pb=ref['blank_predictions'];pf=ref['full_predictions']
 success=int(np.flatnonzero(known&(pb!=answers)&(pf==answers))[0])
 regression=int(np.flatnonzero(known&(pb==answers)&(pf!=answers))[0])
 candidates=np.flatnonzero((unknown>=2)&np.array([q['choice_ids'][p]==0 for q,p in zip(qs,pf)])&(~correct_unknown))
 oov=int(candidates[0])
 def case(i):
  q=qs[i];L=len(q['ids'][0]);rows=[]
  for j,w in enumerate(q['choices']):
   rows.append({'option':chr(97+j),'word':w,'id':q['choice_ids'][j],'represented_token':D['vocabulary'][q['choice_ids'][j]],'blank':float(ref['blank_scores'][i,j]),'suffix':float(ref['suffix_scores'][i,j]),'tail_total':float(ref['blank_scores'][i,j]+ref['suffix_scores'][i,j]),'full':float(ref['full_scores'][i,j])})
  pblank=int(pb[i]);pfull=int(pf[i]);difference=(ref['question_logp'][5*i+pfull,:L]-ref['question_logp'][5*i+pblank,:L]).astype(float)
  return {'question_index':i,'question_id':q['id'],'question':q['question'],'choices':q['choices'],'correct_option':int(answers[i]),'blank_option':pblank,'full_option':pfull,'blank_position':q['blank_index'],'words_full_choice':q['words'][pfull]+['<eos>'],'scores':rows,'full_minus_blank_by_token':difference.tolist(),'difference_sum':float(difference.sum()),'same_prefix_max_difference':float(np.abs(difference[:q['blank_index']]).max()) if q['blank_index'] else 0}
 cases={'success':case(success),'regression':case(regression),'oov':case(oov)}
 # Category contributions use exactly the same targets and masks as saved test evaluation.
 target=data['test'];categories={}
 for name,predicate in [
 ('EOS',lambda w:w==1),
 ('UNK',lambda w:w==0),
 ('punctuation',lambda w:D['vocabulary'][w] in ['.',',','!','?',';',':']),
 ('other_known',lambda w:w not in [0,1] and D['vocabulary'][w] not in ['.',',','!','?',';',':'])]:
  m=np.zeros(target.shape,bool)
  for i,row in enumerate(target):
   for t,w in enumerate(row):
    if w!=PAD:m[i,t]=predicate(int(w))
  categories[name]={'count':int(m.sum()),'fraction':float(m.sum()/(target!=PAD).sum()),'models':{r['name']:{'ce':float(-saved[r['name']]['test_logp'][m].astype(float).mean()),'accuracy':float((saved[r['name']]['test_prediction'][m]==target[m]).mean())} for r in records}}
 groups=[]
 for u in range(6):
  m=unknown==u
  groups.append({'unknown_options':u,'questions':int(m.sum()),'models':{r['name']:float((saved[r['name']]['full_predictions'][m]==answers[m]).mean()) if m.any() else None for r in records}})
 tail={}
 context_index=next(i for i,q0 in enumerate(qs) if known[i] and q0['choice_ids'][0]!=q0['choice_ids'][1] and len(q0['ids'][0])-q0['blank_index']>=12)
 q=qs[context_index];b=q['blank_index'];a=0;c=1;L=len(q['ids'][0])
 for k in KINDS:
  lp=saved[k+'-s11']['question_logp'];diff=(lp[5*context_index+c,b:L]-lp[5*context_index+a,b:L]).astype(float)
  tail[k]={'delta_from_blank':diff.tolist(),'max_suffix_difference_beyond_4':float(np.abs(diff[5:]).max()) if len(diff)>5 else None}
 # Same sampling seed at every temperature, using the frozen reference model.
 model=LanguageModel('ff4',11);z=np.load(OUT/'ff4-s11.npz');loadstate(model,z,'selected__');z.close()
 generation=[generate(model,7001,temp) for temp in [.7,1.,1.3]]
 with torch.no_grad():logits=model(torch.tensor([[BOS,D['vocabulary'].index('the')]]))[0,-1].numpy()
 p=np.exp(logits-logits.max());p/=p.sum();top=np.argsort(p)[-12:][::-1]
 temperatures=[]
 for temp in [.7,1.,1.3]:
  pt=np.exp(logits/temp-(logits/temp).max());pt/=pt.sum()
  temperatures.append({'temperature':temp,'entropy':float(-(pt*np.log(pt)).sum()),'top_probabilities':pt[top].tolist()})
 np.savez_compressed(OUT/'frozen-analyses.npz',unknown_options=unknown,known_mask=known,distinct_option_ids=distinct,correct_option_unknown=correct_unknown,generation_logits=logits,temperature_top_ids=top)
 results={'neural_results':records,'count_results':counts,'interpolated_counts':mix,'cases':cases,'case_selection':'referenceFF4seed11 fixed;lowest question ID with all5options known and blank-wrong/full-right or reverse;OOVcase lowest ID with>=2UNKchoices, fullchoiceUNK and goldknown','coverage':{'questions':1040,'all_five_options_known':int(known.sum()),'all_five_options_known_and_distinct':int((known&(distinct==5)).sum()),'unknown_options':int(unknown.sum()),'correct_option_unknown':int(correct_unknown.sum()),'known_but_collapsed_question_ids':[qs[i]['id'] for i in np.flatnonzero(known&(distinct<5))]},'unknown_groups':groups,'test_categories':categories,'context_influence':tail,'context_influence_case':{'question_id':q['id'],'question':q['question'],'option_a':q['choices'][a],'option_b':q['choices'][c],'blank_index':b,'words_from_blank':q['words'][c][b:]+['<eos>'],'selection':'lowest question ID, all five choices known, a/b have distinct IDs, at least12 targets from blank including EOS; compare option b minus a'},'temperature_samples_same_seed':generation,'temperature_probabilities':temperatures,'temperature_top_words':[D['vocabulary'][i] for i in top],'core_parameters':{'ff4':8256,'rnn':6272,'lstm':25088},'fixed_padding_scalars':32,'delay_position_analysis':delay_position_analysis()}
 (OUT/'analysis.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'models':len(records),'interpolation':mix,'coverage':results['coverage'],'case_ids':{k:v['question_id'] for k,v in cases.items()},'temperature_samples':generation},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
