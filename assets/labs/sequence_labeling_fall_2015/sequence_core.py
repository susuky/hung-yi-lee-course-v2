"""Small, editable sequence models used by the 2015 autumn lesson."""
from __future__ import annotations
import itertools,math
import numpy as np

def logsumexp(values):
 values=np.asarray(values,dtype=float);m=float(np.max(values))
 if m==-math.inf:return m
 return m+math.log(float(np.exp(values-m).sum()))

def exp_value(z):
 return math.exp(z) if z<709.7 else math.inf

def names(tags,vocab):
 return (['emit:'+a+':'+b for a in tags for b in vocab]
 +['trans:'+a+':'+b for a in tags for b in tags]
 +['start:'+a for a in tags]+['end:'+a for a in tags])

def features(obs,path,tags,vocab):
 K,V=len(tags),len(vocab);z=np.zeros(K*V+K*K+2*K)
 for word,tag in zip(obs,path):z[tags.index(tag)*V+vocab.index(word)]+=1
 offset=K*V
 for a,b in zip(path,path[1:]):z[offset+tags.index(a)*K+tags.index(b)]+=1
 z[offset+K*K+tags.index(path[0])]+=1
 z[offset+K*K+K+tags.index(path[-1])]+=1
 return z

def components(weights,obs,tags,vocab):
 w=np.asarray(weights,dtype=float);K,V=len(tags),len(vocab);offset=K*V
 emission=w[:offset].reshape(K,V)
 unary=np.array([[emission[k,vocab.index(word)] for k in range(K)] for word in obs])
 return unary,w[offset:offset+K*K].reshape(K,K),w[offset+K*K:offset+K*K+K],w[-K:]

def choose(values,paths,atol=1e-12):
 best=max(values)
 indices=[i for i,v in enumerate(values) if v==best or (math.isfinite(v) and best-v<=atol)]
 return min(indices,key=lambda i:tuple(paths[i]))

def chain(unary,transition,start,end,tags,forbidden=(),tie_atol=1e-12):
 u=np.asarray(unary,dtype=float);a=np.array(transition,dtype=float,copy=True)
 b=np.asarray(start,dtype=float);e=np.asarray(end,dtype=float);T,K=u.shape
 for left,right in forbidden:a[tags.index(left),tags.index(right)]=-math.inf
 la=np.full((T,K),-math.inf);lb=la.copy();delta=la.copy()
 la[0]=b+u[0];delta[0]=la[0];bp=np.full((T,K),-1,dtype=int)
 prefixes=[(k,) for k in range(K)];comparisons=[];forward_terms=[]
 for t in range(1,T):
  next_prefix=[]
  for k in range(K):
   forward=la[t-1]+a[:,k]
   la[t,k]=u[t,k]+logsumexp(forward)
   candidates=(delta[t-1]+a[:,k]).tolist()
   paths=[p+(k,) for p in prefixes]
   j=choose(candidates,paths,tie_atol)
   delta[t,k]=candidates[j]+u[t,k];bp[t,k]=j;next_prefix.append(paths[j])
   comparisons.append({'time':t+1,'to':tags[k],'from_scores':candidates,'unary':float(u[t,k]),'delta':float(delta[t,k]),'from':tags[j]})
   forward_terms.append({'time':t+1,'to':tags[k],'log_incoming':forward.tolist(),'log_unary':float(u[t,k]),'log_alpha':float(la[t,k])})
  prefixes=next_prefix
 lb[-1]=e;backward_terms=[]
 for t in range(T-2,-1,-1):
  for j in range(K):
   incoming=a[j]+u[t+1]+lb[t+1]
   lb[t,j]=logsumexp(incoming)
   backward_terms.append({'time':t+1,'from':tags[j],'log_outgoing':incoming.tolist(),'log_beta':float(lb[t,j])})
 final=(delta[-1]+e).tolist();last=choose(final,prefixes,tie_atol)
 path=[last]
 for t in range(T-1,0,-1):last=int(bp[t,last]);path.append(last)
 path=path[::-1];logZ=logsumexp(la[-1]+e)
 if not math.isfinite(logZ):raise ValueError('The given scores and constraints leave no positive-weight path.')
 node=np.exp(la+lb-logZ);edge=[]
 for t in range(T-1):edge.append(np.exp(la[t,:,None]+a+u[t+1,None,:]+lb[t+1,None,:]-logZ).tolist())
 return {'tags':tags,'unary':u.tolist(),'transition':a.tolist(),'start':b.tolist(),'end':e.tolist(),'log_alpha':la.tolist(),'log_beta_excludes_current':lb.tolist(),'alpha':[[exp_value(z) for z in row] for row in la],'beta_excludes_current':[[exp_value(z) for z in row] for row in lb],'delta':delta.tolist(),'backpointers':[[None if j<0 else tags[j] for j in row] for row in bp],'comparisons':comparisons,'forward_terms':forward_terms,'backward_terms':backward_terms,'final_scores':final,'MAP':[tags[k] for k in path],'max_score':max(final),'logZ':logZ,'Z':exp_value(logZ),'node_marginals':node.tolist(),'edge_marginals':edge}

def expected_features(obs,tags,vocab,dp):
 K,V=len(tags),len(vocab);out=np.zeros(K*V+K*K+2*K)
 for t,word in enumerate(obs):
  for k in range(K):out[k*V+vocab.index(word)]+=dp['node_marginals'][t][k]
 offset=K*V
 for edge in dp['edge_marginals']:out[offset:offset+K*K]+=np.asarray(edge).reshape(-1)
 out[offset+K*K:offset+K*K+K]=dp['node_marginals'][0]
 out[-K:]=dp['node_marginals'][-1]
 return out

def active_score(weights,feature):
 return sum(float(w)*float(c) for w,c in zip(weights,feature) if c)

def analyze(weights,obs,gold,tags,vocab,forbidden=(),enumerate_paths=True):
 w=np.asarray(weights,dtype=float);u,a,b,e=components(w,obs,tags,vocab)
 dp=chain(u,a,b,e,tags,forbidden)
 gp=features(obs,gold,tags,vocab);sg=active_score(w,gp)
 if any((p,q) in [tuple(z) for z in forbidden] for p,q in zip(gold,gold[1:])):raise ValueError('Gold sequence contains a forbidden edge.')
 expected=expected_features(obs,tags,vocab,dp)
 aug_u=u+np.array([[float(k!=gold[t])/len(obs) for k in tags] for t in range(len(obs))])
 aug=chain(aug_u,a,b,e,tags,forbidden)
 pred_phi=features(obs,dp['MAP'],tags,vocab);aug_phi=features(obs,aug['MAP'],tags,vocab)
 result={'observations':obs,'gold':gold,'feature_names':names(tags,vocab),'weights':w.tolist(),'gold_features':gp.tolist(),'gold_score':sg,'gold_probability':exp_value(sg-dp['logZ']),'NLL':dp['logZ']-sg,'expected_features':expected.tolist(),'gradient_NLL':(expected-gp).tolist(),'perceptron_ascent':(gp-pred_phi).tolist(),'hinge_subgradient':(aug_phi-gp).tolist(),'hinge':aug['max_score']-sg,'loss_augmented_MAP':aug['MAP'],'dynamic_programming':dp,'augmented_dynamic_programming':aug}
 if enumerate_paths:
  paths=[]
  for indices in itertools.product(range(len(tags)),repeat=len(obs)):
   path=[tags[i] for i in indices]
   if any((p,q) in [tuple(z) for z in forbidden] for p,q in zip(path,path[1:])):continue
   phi=features(obs,path,tags,vocab);score=active_score(w,phi);loss=sum(x!=y for x,y in zip(path,gold))/len(obs)
   paths.append({'path':path,'features':phi.tolist(),'score':score,'potential':exp_value(score),'posterior':exp_value(score-dp['logZ']),'hamming':loss,'augmented_score':score+loss})
  covariance=np.zeros((len(w),len(w)))
  for row in paths:
   v=np.asarray(row['features'])-expected;covariance+=row['posterior']*np.outer(v,v)
  result['paths']=paths;result['covariance_Hessian']=covariance.tolist()
 return result

def single_updates(weights,obs,gold,tags,vocab,eta,lam,forbidden=()):
 initial=analyze(weights,obs,gold,tags,vocab,forbidden);w=np.asarray(weights,dtype=float);updates={}
 for method,grad in [('CRF',np.asarray(initial['gradient_NLL'])+lam*w),('Perceptron',-np.asarray(initial['perceptron_ascent'])),('SSVM',np.asarray(initial['hinge_subgradient'])+lam*w)]:
  new=w-eta*grad
  updates[method]={'eta':eta,'lambda':0 if method=='Perceptron' else lam,'gradient':grad.tolist(),'weights_before':w.tolist(),'weights_after':new.tolist(),'after':analyze(new,obs,gold,tags,vocab,forbidden)}
 return {'initial':initial,'updates':updates}

def fit_hmm(corpus,tags,vocab,alpha):
 K,V=len(tags),len(vocab);start=np.zeros(K);trans=np.zeros((K,K+1));emission=np.zeros((K,V))
 for row in corpus:
  ids=[tags.index(t) for t in row['y']];start[ids[0]]+=1
  for k,word in zip(ids,row['x']):emission[k,vocab.index(word)]+=1
  for left,right in zip(ids,ids[1:]):trans[left,right]+=1
  trans[ids[-1],K]+=1
 def normalize(rows):
  rows=rows+alpha;return rows/rows.sum(axis=-1,keepdims=True)
 pstart=normalize(start);ptrans=normalize(trans);pemit=normalize(emission)
 probs=np.concatenate([pemit.reshape(-1),ptrans[:,:K].reshape(-1),pstart,ptrans[:,K]])
 with np.errstate(divide='ignore'):weights=np.log(probs)
 return {'alpha':alpha,'tags':tags,'vocabulary':vocab,'start_counts':start.tolist(),'transition_including_end_counts':trans.tolist(),'emission_counts':emission.tolist(),'start_probabilities':pstart.tolist(),'transition_including_end_probabilities':ptrans.tolist(),'emission_probabilities':pemit.tolist(),'weights':weights.tolist()}


def corpus_metrics(weights,corpus,tags,vocab):
 rows=[]
 for item in corpus:
  r=analyze(weights,item['x'],item['y'],tags,vocab,enumerate_paths=False)
  pred=r['dynamic_programming']['MAP'];wrong=sum(a!=b for a,b in zip(pred,item['y']))
  rows.append({'x':item['x'],'gold':item['y'],'prediction':pred,'wrong':wrong,'length':len(pred),'hamming':wrong/len(pred),'NLL':r['NLL'],'gold_probability':r['gold_probability']})
 return {'rows':rows,'mean_NLL':sum(r['NLL'] for r in rows)/len(rows),'sentence_average_error':sum(r['hamming'] for r in rows)/len(rows),'pooled_token_error':sum(r['wrong'] for r in rows)/sum(r['length'] for r in rows),'sequence_accuracy':sum(r['wrong']==0 for r in rows)/len(rows)}

def train_structured(weights,train,validation,focus,tags,vocab,method,epochs,eta,lam):
 w=np.asarray(weights,dtype=float).copy();lam=0. if method=='Perceptron' else lam;trace=[]
 history=[{'epoch':0,'train':corpus_metrics(w,train,tags,vocab),'validation':corpus_metrics(w,validation,tags,vocab)}]
 for epoch in range(1,epochs+1):
  gradients=[];losses=[];per_example=[]
  for item in train:
   r=analyze(w,item['x'],item['y'],tags,vocab,enumerate_paths=False)
   if method=='CRF':grad=np.asarray(r['gradient_NLL']);loss=r['NLL']
   elif method=='SSVM':grad=np.asarray(r['hinge_subgradient']);loss=r['hinge']
   else:grad=-np.asarray(r['perceptron_ascent']);loss=r['dynamic_programming']['max_score']-r['gold_score']
   gradients.append(grad);losses.append(loss)
   per_example.append({'x':item['x'],'gold':item['y'],'MAP':r['dynamic_programming']['MAP'],'loss_augmented_MAP':r['loss_augmented_MAP'],'gold_score':r['gold_score'],'logZ':r['dynamic_programming']['logZ'],'gold_probability':r['gold_probability'],'NLL':r['NLL'],'hinge':r['hinge'],'training_loss':loss,'expected_features':r['expected_features'],'gradient_loss':grad.tolist()})
  mean_grad=np.mean(gradients,axis=0);regularization=lam*w;grad=mean_grad+regularization;new=w-eta*grad
  focus_before=analyze(w,focus['x'],focus['y'],tags,vocab,enumerate_paths=False)
  focus_after=analyze(new,focus['x'],focus['y'],tags,vocab,enumerate_paths=False)
  trace.append({'epoch':epoch,'eta':eta,'lambda':lam,'objective_before':float(np.mean(losses)+lam/2*np.dot(w,w)),'per_example':per_example,'weights_before':w.tolist(),'mean_data_gradient':mean_grad.tolist(),'regularization_gradient':regularization.tolist(),'gradient':grad.tolist(),'weights_after':new.tolist(),'focus_before':{'prediction':focus_before['dynamic_programming']['MAP'],'P_gold':focus_before['gold_probability'],'NLL':focus_before['NLL']},'focus_after':{'prediction':focus_after['dynamic_programming']['MAP'],'P_gold':focus_after['gold_probability'],'NLL':focus_after['NLL']}})
  w=new;history.append({'epoch':epoch,'train':corpus_metrics(w,train,tags,vocab),'validation':corpus_metrics(w,validation,tags,vocab)})
 final=analyze(w,focus['x'],focus['y'],tags,vocab)
 return {'method':method,'eta':eta,'lambda':lam,'epochs':epochs,'weights':w.tolist(),'history':history,'trace':trace,'focus':final}

def neural_gradient(mini):
 tags=mini['tags'];vocab=mini['vocabulary'];obs=mini['observations'];gold=mini['gold'];w=mini['weights']
 result=analyze(w,obs,gold,tags,vocab)
 K,V=len(tags),len(vocab);W=np.array(w[:K*V]).reshape(K,V)
 H=np.array([[float(v==word) for v in vocab] for word in obs])
 dU=np.asarray(result['dynamic_programming']['node_marginals'])
 for t,tag in enumerate(gold):dU[t,tags.index(tag)]-=1
 return {'W':W.tolist(),'H':H.tolist(),'unary':(H@W.T).tolist(),'NLL_gradient_unary':dU.tolist(),'per_position_W_gradient':[np.outer(dU[t],H[t]).tolist() for t in range(len(obs))],'NLL_gradient_W':(dU.T@H).tolist(),'NLL_gradient_hidden':(dU@W).tolist()}

def collapse(path,blank):
 out=[];previous=None
 for symbol in path:
  if symbol!=previous and symbol!=blank:out.append(symbol)
  previous=symbol
 return out

def ctc_forward(probabilities,alphabet,blank,target):
 q=np.asarray(probabilities,dtype=float);T=len(q);ext=[blank]
 for symbol in target:ext.extend([symbol,blank])
 S=len(ext);la=np.full((T,S),-math.inf)
 def logq(t,s):
  value=q[t,alphabet.index(ext[s])]
  return math.log(value) if value>0 else -math.inf
 la[0,0]=logq(0,0)
 if S>1:la[0,1]=logq(0,1)
 transitions=[]
 for t in range(1,T):
  for s in range(S):
   previous=[s]
   if s>=1:previous.append(s-1)
   if s>=2 and ext[s]!=blank and ext[s]!=ext[s-2]:previous.append(s-2)
   incoming=[la[t-1,j] for j in previous];la[t,s]=logq(t,s)+logsumexp(incoming)
   transitions.append({'time':t+1,'state':s,'symbol':ext[s],'previous_states':previous,'incoming_log_values':incoming,'log_alpha':float(la[t,s])})
 final=[la[-1,-1]]+([la[-1,-2]] if S>1 else [])
 logp=logsumexp(final)
 return {'target':target,'extended_target':ext,'alpha':[[exp_value(z) for z in row] for row in la],'log_alpha':la.tolist(),'probability':exp_value(logp),'log_probability':logp,'transitions':transitions}

def ctc_analysis(config):
 alphabet=config['alphabet'];blank=config['blank'];q=np.asarray(config['probabilities'],dtype=float);T=len(q)
 if not np.allclose(q.sum(axis=1),1.,rtol=0,atol=1e-12):raise ValueError('Every frame probability row must sum to one.')
 paths=[];groups={}
 for path in itertools.product(alphabet,repeat=T):
  prob=math.prod(float(q[t,alphabet.index(s)]) for t,s in enumerate(path));label=tuple(collapse(path,blank))
  groups[label]=groups.get(label,0.)+prob
  paths.append({'path':list(path),'label':list(label),'probability':prob})
 best_path=max(paths,key=lambda r:r['probability']);best_label=max(groups,key=groups.get)
 targets=[]
 for target in config['targets']:
  forward=ctc_forward(q,alphabet,blank,target);matching=[r for r in paths if r['label']==target];total=sum(r['probability'] for r in matching)
  posterior=np.zeros_like(q)
  if total>0:
   for row in matching:
    for t,s in enumerate(row['path']):posterior[t,alphabet.index(s)]+=row['probability']/total
   forward['conditioned_frame_marginals']=posterior.tolist();forward['NLL_gradient_logits']=(q-posterior).tolist()
  else:
   forward['conditioned_frame_marginals']=None;forward['NLL_gradient_logits']=None
  forward['enumerated_probability']=total;targets.append(forward)
 return {'alphabet':alphabet,'blank':blank,'probabilities':q.tolist(),'paths':paths,'labels':[{'label':list(k),'probability':v} for k,v in sorted(groups.items())],'best_path':best_path,'best_label':list(best_label),'targets':targets}

def objective_examples(config):
 rows=[]
 for label,ps in config['probability_models'].items():
  rows.append({'model':label,'gold_probabilities':ps,'sum_probability':sum(ps),'product':math.prod(ps),'sum_log_probability':sum(math.log(x) for x in ps),'NLL':-sum(math.log(x) for x in ps)})
 metrics=[]
 for label,ps in config['binary_gold_A'].items():
  pred=['A' if p>=.5 else 'B' for p in ps]
  metrics.append({'model':label,'gold_probabilities':ps,'prediction':pred,'NLL':-sum(math.log(x) for x in ps),'errors':sum(s!='A' for s in pred)})
 lengths=config['lengths'];errors=config['errors'];alpha=config['alpha_course']
 return {'probability_models':rows,'binary_metrics':metrics,'sentence_average_error':sum(e/l for e,l in zip(errors,lengths))/len(lengths),'pooled_token_error':sum(errors)/sum(lengths),'alpha_course':alpha,'alpha_paper':1-alpha,'mixture':alpha*config['first_order']+(1-alpha)*config['second_order']}

def original_hmm(config):
 tags=config['tags'];vocab=config['vocabulary']
 values=[*np.array(config['emission']).reshape(-1),*np.array(config['transition']).reshape(-1),*config['start'],*config['end']]
 with np.errstate(divide='ignore'):w=np.log(values)
 result=analyze(w,config['observations'],config['gold'],tags,vocab)
 return {'parameters':config,'result':result}

def plain(value):
 if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
 if isinstance(value,(list,tuple)):return [plain(v) for v in value]
 if isinstance(value,np.ndarray):return plain(value.tolist())
 if isinstance(value,(np.integer,)):return int(value)
 if isinstance(value,(np.floating,float)):
  value=float(value)
  return value if math.isfinite(value) else ('-inf' if value<0 else 'inf' if value>0 else 'nan')
 return value
