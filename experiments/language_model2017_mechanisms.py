"""NCE/softmax experiments plus exact probability, GLU, hierarchy and external-memory calculations."""
import json,math,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/output/language-modeling-2017';OUT.mkdir(parents=True,exist_ok=True)
def softmax(s):
 e=np.exp(s-np.max(s,axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)
def sigmoid(x):return 1/(1+np.exp(-x))
P=np.array([[.5,.2,.1,.08,.05,.03,.02,.02],[.02,.03,.05,.1,.15,.2,.25,.2],[.1,.1,.1,.1,.1,.1,.2,.2],[.05,.05,.15,.35,.2,.1,.05,.05]],float)
Q=np.array([24,20,16,12,10,8,6,4],float);Q/=Q.sum()
def metrics(s):
 p=softmax(s);ce=-np.mean(np.sum(P*np.log(p),axis=1))
 z=np.log(np.exp(s).sum(1))
 return np.array([ce,math.exp(ce),np.abs(p-P).mean(),*z])
def train_nce(seed,steps=2400,batch=128,k=8):
 rng=np.random.default_rng(seed);contexts=rng.integers(0,4,size=(steps,batch))
 positive=np.stack([np.array([rng.choice(8,p=P[h]) for h in hs]) for hs in contexts])
 noise=rng.choice(8,size=(steps,batch,k),p=Q)
 initial=rng.normal(0,.03,(4,8))
 arrays={'contexts':contexts.astype(np.int16),'positive':positive.astype(np.int16),'noise':noise.astype(np.int16),'P':P,'Q':Q,'initial':initial}
 rows=[]
 for mode in ['mle','nce','uncorrected']:
  s=initial.copy();m=np.zeros_like(s);v=m.copy()
  states=[s.copy()];grads=[];diagnostics=[metrics(s)]
  for step,(hs,ys,ns) in enumerate(zip(contexts,positive,noise),1):
   g=np.zeros_like(s)
   if mode=='mle':
    prob=softmax(s[hs]);prob[np.arange(batch),ys]-=1
    np.add.at(g,hs,prob/batch)
   else:
    shift=np.log(k*Q) if mode=='nce' else np.zeros(8)
    pos=sigmoid(s[hs,ys]-shift[ys])-1
    neg=sigmoid(s[hs[:,None],ns]-shift[ns])
    np.add.at(g,(hs,ys),pos/batch)
    np.add.at(g,(np.repeat(hs,k),ns.ravel()),neg.ravel()/batch)
   m=.9*m+.1*g;v=.999*v+.001*g*g
   s-=.03*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
   states.append(s.copy());grads.append(g.copy());diagnostics.append(metrics(s))
  arrays[mode+'_states']=np.stack(states);arrays[mode+'_gradients']=np.stack(grads);arrays[mode+'_metrics']=np.stack(diagnostics)
  rows.append({'mode':mode,'seed':seed,'updates':steps,'expected_ce':float(metrics(s)[0]),'ppl':float(metrics(s)[1]),'probability_mae':float(metrics(s)[2]),'logZ':metrics(s)[3:].tolist(),'probabilities':softmax(s).tolist()})
 np.savez_compressed(OUT/f'nce-s{seed}.npz',**arrays)
 collisions=int((noise==positive[:,:,None]).sum())
 return {'seed':seed,'steps_per_mode':steps,'batch':batch,'noise_per_positive':k,'noise_equal_to_positive':collisions,'noise_samples':int(noise.size),'results':rows}
def causal_glu(x,W,b,G,c):
 T,C=x.shape;K,_,O=W.shape;out=np.empty((T,O));linear=[];gates=[]
 for t in range(T):
  a=b.copy();g=c.copy()
  for j in range(K):
   ti=t-j
   if ti>=0:a+=x[ti]@W[j];g+=x[ti]@G[j]
  linear.append(a);gates.append(sigmoid(g));out[t]=a*sigmoid(g)
 return out,np.array(linear),np.array(gates)
def mechanisms():
 h=np.array([1.,2.]);word=np.array([[1.,0.],[0.,1.],[-1.,0.]])
 score=word@h;prob=softmax(score);grad=prob.copy();grad[0]-=1
 rng=np.random.default_rng(311);x=rng.normal(size=(9,3))
 w=rng.normal(scale=.3,size=(3,3,2));g=rng.normal(scale=.3,size=(3,3,2));b=np.array([.2,-.1]);c=np.array([.3,-.2])
 y,a,gate=causal_glu(x,w,b,g,c)
 xchanged=x.copy();xchanged[4:]+=rng.normal(10,2,xchanged[4:].shape)
 ychanged,_,_=causal_glu(xchanged,w,b,g,c)
 w2=rng.normal(scale=.2,size=(3,2,2));g2=rng.normal(scale=.2,size=(3,2,2))
 y2,_,_=causal_glu(y,w2,b,g2,c);y2changed,_,_=causal_glu(ychanged,w2,b,g2,c)
 np.savez_compressed(OUT/'glu-causality.npz',input=x,changed_input=xchanged,W=w,G=g,b=b,c=c,output=y,changed_output=ychanged,linear=a,gates=gate,W2=w2,G2=g2,second_output=y2,second_changed_output=y2changed)
 M=np.array([[1.,0.,3.],[0.,2.,1.]])
 prev=np.array([.2,.5,.3]);now=np.array([.6,.3,.1]);erase=np.array([.5,.25]);add=np.array([.4,-.2])
 read=M@prev;new=M*(1-erase[:,None]*now[None,:])+add[:,None]*now[None,:]
 tree_right=np.array([.4,.2,.7,.1,.6,.3,.8])
 leaf=[]
 for n in range(8):
  path=[(n>>2)&1,(n>>1)&1,n&1];node=0;p=1.
  for bit in path:p*=tree_right[node] if bit else 1-tree_right[node];node=2*node+1+bit
  leaf.append(p)
 result={'softmax':{'history':h.tolist(),'word_vectors':word.tolist(),'scores':score.tolist(),'probabilities':prob.tolist(),'correct_class':0,'ce':float(-np.log(prob[0])),'gradient_logits':grad.tolist(),'gradient_history':(grad@word).tolist()},
 'chain':{'probabilities':[.5,.4,.2],'product':.04,'log_score':float(np.log(.5)+np.log(.4)+np.log(.2))},
 'class_softmax':{'class_probabilities':[.6,.4],'within':[[.5,.3,.2],[.75,.25]],'word_probabilities':[.3,.18,.12,.3,.1]},
 'tree':{'right_probabilities':tree_right.tolist(),'leaf_probabilities':leaf,'sum':sum(leaf)},
 'greedy_counterexample':{'class_probabilities':[.6,.4],'within':[[.25,.25,.25,.25],[.99,.01]],'global_probabilities':[.15,.15,.15,.15,.396,.004],'greedy_class':0,'global_best_class':1},
 'memory':{'M_previous':M.tolist(),'omega_previous':prev.tolist(),'omega_current':now.tolist(),'read_with_previous_address':read.tolist(),'erase':erase.tolist(),'add':add.tolist(),'M_after_write':new.tolist(),'if_current_address_were_used':(M@now).tolist()},
 'glu':{'scalar_A':2.,'scalar_B':0.,'output':1.,'derivative_A':.5,'derivative_B':.5,'unchanged_prefix_max_difference_layer1':float(np.abs(y[:4]-ychanged[:4]).max()),'unchanged_prefix_max_difference_layer2':float(np.abs(y2[:4]-y2changed[:4]).max()),'two_width3_stride1_layers_receptive_field':5},
 'nce_oracle':{'P':P.tolist(),'Q':Q.tolist(),'optimal_corrected_scores':np.log(P).tolist(),'optimal_uncorrected_scores':np.log(P/(8*Q)).tolist(),'uncorrected_normalized':softmax(np.log(P/(8*Q))).tolist(),'oracle_ce':float(-np.mean(np.sum(P*np.log(P),1))),'raw_objective_stationary_condition':'sigmoid(s)=P/(P+kQ); normalized exp(s) proportional P/Q; corrected uses sigmoid(s-log(kQ))'}}
 (OUT/'mechanisms.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 return result
def main():
 start=time.perf_counter();mechanisms();results=[]
 for seed in [11,29,47]:
  result=train_nce(seed);results.append(result);print(json.dumps(result),flush=True)
 (OUT/'nce-results.json').write_text(json.dumps({'runs':results,'updates':21600,'steps':2400,'learning_rate':.03,'adam_betas':[.9,.999],'adam_eps':1e-8,'dtype':'float64','seconds':time.perf_counter()-start,'sampling':'same contexts, positives and noise across objectives within each seed; sampled collisions retained','selection':'fixed2400steps, no validation selection','metrics':'expected normalized CE under specified known P, mean over four contexts'},ensure_ascii=False,indent=2),encoding='utf-8')
 print('DONE',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
