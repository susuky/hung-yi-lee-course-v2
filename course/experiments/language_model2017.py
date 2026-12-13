"""Real full-softmax training: three architectures, three seeds, validation-selected frozen evaluation."""
import argparse,time,collections
from language_model2017_model import *
def run_one(kind,seed,train,valid,test,epochs=4,batch=64,tag=None):
 name=tag or f'{kind}-s{seed}';model=LanguageModel(kind,seed);opt=torch.optim.Adam(model.parameters(),lr=.002)
 rng=np.random.default_rng(seed+1000);arrays={};history=[];steps=[];orders=[]
 for k,v in state(model).items():arrays['epoch0__'+k]=v
 ev,_,_=evaluate(model,valid);history.append({'epoch':0,'validation':ev,'updates':0})
 best=ev['ce'];best_epoch=0;beststate=state(model);start=time.perf_counter();updates=0
 for epoch in range(1,epochs+1):
  order=rng.permutation(len(train));orders.append(order);sumloss=0.;sumtokens=0;model.train()
  for start_i in range(0,len(train),batch):
   indices=order[start_i:start_i+batch];x,y=xy(train[indices]);opt.zero_grad(set_to_none=True);z=model(x)
   loss=F.cross_entropy(z.reshape(-1,V),y.reshape(-1),ignore_index=-100)
   if updates==0:
    arrays.update(first_indices=indices,first_x=x.numpy(),first_y=y.numpy(),first_logits_first_two=z[:2].detach().numpy())
    for k,v in state(model).items():arrays['first_before__'+k]=v
   loss.backward()
   if updates==0:
    for k,p in model.named_parameters():arrays['first_raw_gradient__'+k]=p.grad.detach().numpy().copy()
   norm=float(nn.utils.clip_grad_norm_(model.parameters(),5.))
   if updates==0:
    for k,p in model.named_parameters():arrays['first_clipped_gradient__'+k]=p.grad.detach().numpy().copy()
   opt.step()
   if updates==0:
    for k,v in state(model).items():arrays['first_after__'+k]=v
   nt=int((y!=-100).sum());lv=float(loss.detach());steps.append([epoch,updates+1,lv,norm,nt])
   sumloss+=lv*nt;sumtokens+=nt;updates+=1
  ev,_,_=evaluate(model,valid);rec={'epoch':epoch,'updates':updates,'pre_update_training_ce':sumloss/sumtokens,'validation':ev,'seconds':time.perf_counter()-start};history.append(rec)
  for k,v in state(model).items():arrays[f'epoch{epoch}__'+k]=v
  if ev['ce']<best:best=ev['ce'];best_epoch=epoch;beststate=state(model)
  print(json.dumps({'run':name,**rec}),flush=True)
 for k,v in state(model).items():arrays['final__'+k]=v
 for k,v in beststate.items():arrays['selected__'+k]=v
 loadstate(model,beststate);vm,vlog,vpred=evaluate(model,valid);tm,tlog,tpred=evaluate(model,test)
 qa,_,answers=questions_data();_,qlog,qpred=evaluate(model,qa);qs,qarrays=question_summary(qlog,answers)
 arrays.update({'step_statistics':np.array(steps),'orders':np.stack(orders),'validation_logp':vlog,'validation_prediction':vpred,'test_logp':tlog,'test_prediction':tpred,'question_logp':qlog,'question_prediction':qpred,**qarrays})
 np.savez_compressed(OUT/(name+'.npz'),**arrays)
 result={'name':name,'kind':kind,'seed':seed,'parameters':sum(p.numel() for p in model.parameters()),'updates':updates,'epochs':epochs,'batch_size':batch,'lr':.002,'gradient_clip':5.,'selected_epoch':best_epoch,'selection':'minimum token-mean validation CE including EOS; epoch0 included','validation':vm,'test':tm,'question_results':qs,'history':history,'seconds':time.perf_counter()-start,'generation':[generate(model,7001+i,t) for i,t in enumerate([.7,1.,1.3])]}
 (OUT/(name+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 print('FINISHED',json.dumps(result,ensure_ascii=False),flush=True);return result
def count_baselines(train,valid,test):
 counters={1:collections.Counter(),2:collections.defaultdict(collections.Counter),3:collections.defaultdict(collections.Counter)}
 for row in train:
  past=[BOS,BOS]
  for y in row:
   if y==PAD:break
   y=int(y);counters[1][y]+=1;counters[2][past[-1]][y]+=1;counters[3][tuple(past[-2:])][y]+=1;past.append(y)
 den={1:sum(counters[1].values()),2:{k:sum(v.values()) for k,v in counters[2].items()},3:{k:sum(v.values()) for k,v in counters[3].items()}}
 def scores(a,n,alpha):
  logs=np.zeros(a.shape,np.float64)
  for i,row in enumerate(a):
   hist=[BOS,BOS]
   for t,y in enumerate(row):
    if y==PAD:break
    if n==1:c=counters[1][int(y)];total=den[1]
    else:
     key=hist[-1] if n==2 else tuple(hist[-2:]);c=counters[n].get(key,{}).get(int(y),0);total=den[n].get(key,0)
    logs[i,t]=math.log((c+alpha)/(total+alpha*V));hist.append(int(y))
  return logs
 results=[];qa,_,ans=questions_data();arrays={}
 for n in [1,2,3]:
  trials=[]
  for alpha in [.0001,.001,.01,.1,1.]:
   vl=scores(valid,n,alpha);trials.append({'alpha':alpha,'validation_ce':float(-vl.sum()/(valid!=PAD).sum())})
  best=min(trials,key=lambda r:r['validation_ce']);alpha=best['alpha'];tl=scores(test,n,alpha);ql=scores(qa,n,alpha);qs,qarrays=question_summary(ql,ans);ce=-tl.sum()/(test!=PAD).sum()
  results.append({'kind':f'{n}-gram','alpha':alpha,'validation_trials':trials,'test':{'ce':float(ce),'ppl':float(math.exp(ce))},'question_results':qs})
  arrays[f'n{n}_test_logp']=tl;arrays[f'n{n}_question_logp']=ql;arrays.update({f'n{n}_'+k:v for k,v in qarrays.items()})
 rows=[]
 for n in [2,3]:
  for context,co in counters[n].items():
   for word,count in co.items():
    h=[BOS,context] if n==2 else list(context);rows.append([n,*h,word,count])
 arrays['unigram_counts']=np.array([counters[1][i] for i in range(V)],np.int64);arrays['ngram_counts']=np.array(rows,np.int64)
 np.savez_compressed(OUT/'count-baselines.npz',**arrays);(OUT/'count-baselines.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
 print('COUNT_BASELINES',json.dumps(results),flush=True);return results
def main():
 p=argparse.ArgumentParser();p.add_argument('--runs',default='ff4:11,rnn:11,lstm:11,ff4:29,rnn:29,lstm:29,ff4:47,rnn:47,lstm:47');p.add_argument('--epochs',type=int,default=4);p.add_argument('--skip-counts',action='store_true');a=p.parse_args()
 data=np.load(OUT/'data.npz');train=data['train'];valid=data['validation'];test=data['test']
 if not a.skip_counts:count_baselines(train,valid,test)
 results=[]
 for run in a.runs.split(','):
  kind,seed=run.split(':');results.append(run_one(kind,int(seed),train,valid,test,a.epochs))
  (OUT/'neural-results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
 metadata={'runtime':torch.__version__,'device':'cpu','threads':1,'runs':len(results),'total_updates':sum(r['updates'] for r in results),'vocabulary':V,'embedding':EMBED,'hidden':HIDDEN,'parameters':{r['kind']:r['parameters'] for r in results},'same_seed_comparison':'same embedding/output initialization and minibatch order; architecture-specific core','state_reset':'every sentence','loss':'token mean CE including EOS; padding ignored','question_scoring':'blank-only versus full log-likelihood including suffix and EOS; common prefix saved separately'}
 (OUT/'training-metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8');print('ALL_DONE',json.dumps(metadata),flush=True)
if __name__=='__main__':main()
