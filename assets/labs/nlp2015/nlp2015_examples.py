"""Numerical examples for Lee Hung-yi's 2015/05/01 language lecture.
The small weights/data below are explicit teaching constructions.
The formulas follow the original sources, with explicit small teaching weights.
"""
from pathlib import Path
from collections import Counter
import json
import numpy as np

BASE=Path(__file__).resolve().parent
def serial(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [serial(v) for v in x]
 return x
def softmax(z):
 a=np.asarray(z,float); e=np.exp(a-a.max(axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)
def ce(z,t):
 z=np.asarray(z,float);m=z.max();return float(m+np.log(np.exp(z-m).sum())-z[t])
def pack(P):return np.concatenate([v.ravel() for v in P.values()])
def unpack(a,P):
 out={};i=0
 for k,v in P.items():out[k]=np.asarray(a[i:i+v.size]).reshape(v.shape);i+=v.size
 return out
def finite(P,fn,eps=1e-5):
 a=pack(P);g=np.zeros_like(a)
 for j in range(len(a)):
  hi=a.copy();lo=a.copy();hi[j]+=eps;lo[j]-=eps
  g[j]=(fn(unpack(hi,P))-fn(unpack(lo,P)))/(2*eps)
 return unpack(g,P)
def step(P,G,eta):return {k:P[k]-eta*G[k] for k in P}

def lookup_trio(eta=.1):
 P={'E':np.array([[.2,-.1],[-.3,.4],[.5,.1],[-.2,-.4],[.1,.3]]),
 'U':np.array([[.1,.2],[-.2,.1],[.3,-.1],[-.1,.4],[.2,.2]]),
 'b':np.array([.01,-.02,0,.03,-.01])}
 windows=[(0,1,2),(1,2,3),(2,3,4)]
 def run(P):
  G={k:np.zeros_like(v) for k,v in P.items()}; rows=[]
  for i,j,t in windows:
   z=P['E'][i]+P['E'][j];s=P['U']@z+P['b'];p=softmax(s)
   e=p.copy();e[t]-=1;e/=len(windows);dz=P['U'].T@e
   G['U']+=np.outer(e,z);G['b']+=e;G['E'][i]+=dz;G['E'][j]+=dz
   rows.append({'context':[i,j],'target':t,'z':z,'logits':s,'p':p,'ce':ce(s,t),'mean_loss_logit_gradient':e,'each_context_use_gradient':dz})
  return float(np.mean([r['ce'] for r in rows])),G,rows
 loss,G,rows=run(P);after=step(P,G,eta)
 return {'origin':'Reuses the validated 2017 supplement numerical weights; token IDs are renamed to this lecture windows.','tokens':['這裡','是','八','仙','樂園'],'parameters':P,'eta':eta,'parameter_count':25,'windows':rows,'mean_ce':loss,'gradients':G,'central_difference':finite(P,lambda p:run(p)[0]),'updated':after,'updated_mean_ce':run(after)[0]}

def trigrams():
 def grams(w,boundary=False):
  s='#'+w+'#' if boundary else w
  return Counter(s[i:i+3] for i in range(len(s)-2))
 words=['apple','apply','aabaacaa','aacaabaa']
 return {'origin':'The lecture apple example uses no boundary; boundary counts are a separately labeled DSSM-style example.','alphabet_size':26,'plain_trigram_space':26**3,'plain':{w:dict(grams(w)) for w in words},'boundary':{w:dict(grams(w,True)) for w in words},'collision_words':words[2:],'collision_plain_equal':grams(words[2])==grams(words[3]),'collision_boundary_equal':grams(words[2],True)==grams(words[3],True)}

def bow_cosine():
 vocab=['this','is','a','an','apple','pen'];texts=[['this','is','an','apple'],['this','is','a','pen'],['apple','pen','pen']]
 X=np.array([[t.count(w) for w in vocab] for t in texts],float);q=np.array([0,0,0,0,1,0.])
 df=(X>0).sum(axis=0);idf=np.log(len(X)/df);Xw=X*idf;qw=q*idf
 def cos(a,b):return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
 roles=[['white','blood','cells','destroying','an','infection'],['an','infection','destroying','white','blood','cells']]
 return {'origin':'First two BoW documents match lecture p25; third document and idf=ln(N/df) are explicit teaching choices.','vocabulary':vocab,'documents':texts,'counts':X,'query':q,'document_frequency':df,'idf':idf,'weighted_documents':Xw,'raw_cosine':[cos(q,x) for x in X],'idf_cosine':[cos(qw,x) for x in Xw],'role_sentences':roles,'roles_same_counts':Counter(roles[0])==Counter(roles[1])}

def dssm_run(P,q,D,gamma=2.,target=0):
 H=np.tanh(np.vstack([q,D])@P['W'].T+P['b']);a=H[0];V=H[1:]
 an=np.linalg.norm(a);vn=np.linalg.norm(V,axis=1);r=(V@a)/(an*vn);p=softmax(gamma*r)
 scoregrad=gamma*(p-np.eye(len(D))[target]);dH=np.zeros_like(H)
 for i,v in enumerate(V):
  dH[0]+=scoregrad[i]*(v/(an*vn[i])-r[i]*a/(an*an))
  dH[i+1]=scoregrad[i]*(a/(an*vn[i])-r[i]*v/(vn[i]*vn[i]))
 dz=dH*(1-H*H);inputs=np.vstack([q,D])
 branches=[{'W':np.outer(z,x),'b':z.copy()} for z,x in zip(dz,inputs)]
 G={k:sum(x[k] for x in branches) for k in P}
 return ce(gamma*r,target),G,{'embeddings':H,'cosines':r,'rank_probabilities':p,'score_gradient':scoregrad,'embedding_gradients':dH,'preactivation_gradients':dz,'branch_gradients':branches}
def dssm_shared(eta=.1,gamma=2.):
 P={'W':np.array([[.3,-.2,.4],[-.1,.5,.2]]),'b':np.array([.05,-.03])}
 q=np.array([1.,1.,0.]);D=np.array([[1.,0.,1.],[0.,1.,1.],[1.,1.,1.]])
 L,G,S=dssm_run(P,q,D,gamma);after=step(P,G,eta)
 return {'origin':'A shared encoder teaching example matching the 2013/lecture parameter ownership, with three candidate documents.','query':q,'documents':D,'target_index':0,'gamma':gamma,'parameters':P,'eta':eta,'before':S,'loss':L,'gradients':G,'central_difference':finite(P,lambda p:dssm_run(p,q,D,gamma)[0]),'updated':after,'updated_loss':dssm_run(after,q,D,gamma)[0]}

def clsm_run(P,X,target):
 padded=np.pad(X,((1,1),(0,0)));windows=np.array([padded[i:i+3].ravel() for i in range(len(X))])
 z=windows@P['Wc'].T+P['bc'];h=np.tanh(z);win=h.argmax(axis=0);pool=h[win,np.arange(h.shape[1])]
 ztop=P['Ws']@pool+P['bs'];out=np.tanh(ztop);e=out-target;L=.5*float(e@e)
 dzout=e*(1-out*out);dpool=P['Ws'].T@dzout;dh=np.zeros_like(h);dh[win,np.arange(h.shape[1])]=dpool
 dz=dh*(1-h*h)
 G={'Wc':dz.T@windows,'bc':dz.sum(axis=0),'Ws':np.outer(dzout,pool),'bs':dzout}
 dwin=dz@P['Wc'];dpad=np.zeros_like(padded)
 for i in range(len(X)):dpad[i:i+3]+=dwin[i].reshape(3,2)
 return L,G,{'padded_input':padded,'windows':windows,'conv_preactivation':z,'conv_tanh':h,'winning_positions':win,'pool':pool,'semantic_preactivation':ztop,'semantic_vector':out,'pool_gradient':dpool,'post_max_gradient':dh,'conv_preactivation_gradient':dz,'input_gradient':dpad[1:-1]}
def clsm_windows(eta=.1):
 P={'Wc':np.array([[.3,-.1,.2,.4,-.2,.1],[-.2,.3,.1,-.4,.2,.5]]),'bc':np.array([.02,-.03]),'Ws':np.array([[.5,-.2],[.1,.4]]),'bs':np.array([.01,-.02])}
 X=np.array([[.2,-.1],[.4,.3],[-.2,.5],[.1,-.4]]);target=np.array([.4,-.3])
 L,G,S=clsm_run(P,X,target);after=step(P,G,eta)
 return {'origin':'A two-coordinate teaching input and zero padding replace the paper letter-trigram counts and <s>; half SSE is chosen only to trace the encoder gradient.','parameters':P,'input':X,'target':target,'eta':eta,'loss':L,'state':S,'gradients':G,'central_difference':finite(P,lambda p:clsm_run(p,X,target)[0]),'updated':after,'updated_loss':clsm_run(after,X,target)[0],'reverse_state':clsm_run(P,X[::-1],target)[2]}

def tree_parameters():
 return {'E':np.array([[.2,-.1],[.1,.3],[-.2,.4]]),
 'W':np.array([[.3,-.2,.4,.1],[-.1,.2,.3,-.4]]),'b':np.array([.02,-.03]),
 'V':np.array([[[.02,-.01,.03,0],[.01,.02,0,-.02],[-.01,.01,.02,.03],[0,-.01,.02,.01]],[[-.01,.02,0,.01],[.03,-.02,.01,0],[.02,0,.01,-.01],[-.02,.01,0,.02]]]),
 'U':np.array([[.2,-.1],[-.3,.2],[.1,.1],[.4,-.2],[-.1,.3]]),
 'c':np.array([.01,-.02,0,.02,-.01])}
def tree_run(P,root_only=False,tensor=True):
 h=[x.copy() for x in P['E']];children={3:(1,2),4:(0,3)};cache={}
 for j,(left,right) in children.items():
  u=np.r_[h[left],h[right]];bilinear=np.einsum('i,kij,j->k',u,P['V'],u) if tensor else np.zeros(2)
  z=P['W']@u+P['b']+bilinear;h.append(np.tanh(z));cache[j]={'u':u,'bilinear':bilinear,'z':z}
 H=np.array(h);logits=H@P['U'].T+P['c'];probs=softmax(logits);labels=np.array([2,2,3,4,1])
 losses=[ce(s,int(t)) for s,t in zip(logits,labels)];errors=probs-np.eye(5)[labels]
 if root_only:errors[:4]=0
 G={k:np.zeros_like(v) for k,v in P.items()};G['U']=errors.T@H;G['c']=errors.sum(axis=0);dh=errors@P['U'];steps=[]
 for j in [4,3]:
  u=cache[j]['u'];delta=dh[j]*(1-H[j]*H[j]);G['W']+=np.outer(delta,u);G['b']+=delta
  if tensor:G['V']+=delta[:,None,None]*np.outer(u,u)[None,:,:]
  du=P['W'].T@delta
  if tensor:du+=np.einsum('k,kij,j->i',delta,P['V']+P['V'].transpose(0,2,1),u)
  l,r=children[j];dh[l]+=du[:2];dh[r]+=du[2:];steps.append({'node':j,'delta':delta,'child_concat_gradient':du,'W_contribution':np.outer(delta,u)})
 G['E']=dh[:3].copy()
 L=float(losses[4] if root_only else sum(losses))
 return L,G,{'labels':labels,'representations':H,'composition_cache':cache,'logits':logits,'probabilities':probs,'node_losses':losses,'reverse_steps':steps,'final_representation_gradients':dh}
def recursive_tensor(eta=.02):
 P=tree_parameters();L,G,S=tree_run(P);after=step(P,G,eta);root=tree_run(P,root_only=True)
 return {'origin':'A fixed not (very good) tree, five sentiment labels and explicitly chosen 63 parameters; sums CE over all five nodes.','words':['not','very','good'],'node_names':['not','very','good','very good','not (very good)'],'children':{'3':[1,2],'4':[0,3]},'parameters':P,'eta':eta,'parameter_count':len(pack(P)),'loss':L,'state':S,'gradients':G,'central_difference':finite(P,lambda p:tree_run(p)[0]),'updated':after,'updated_loss':tree_run(after)[0],'root_only':{'loss':root[0],'gradients':root[1]},'affine_rnn_loss':tree_run(P,tensor=False)[0],'affine_rnn_state':tree_run(P,tensor=False)[2]}

def pv_forward(P):
 z=P['E'][0]+P['E'][1]+P['D'];logits=z@P['U'].T+P['b'];p=softmax(logits)
 target=np.array([2,3]);errors=(p-np.eye(4)[target])/2;dz=errors@P['U'];dE=np.zeros_like(P['E']);dE[0]=dz.sum(axis=0);dE[1]=dz.sum(axis=0)
 G={'E':dE,'D':dz,'U':errors.T@z,'b':errors.sum(axis=0)}
 return float(np.mean([ce(s,int(t)) for s,t in zip(logits,target)])),G,{'context_plus_document':z,'logits':logits,'probabilities':p,'logit_gradient':errors,'document_gradient':dz}
def paragraph_training(seed=17,steps=1000,eta=.2,inference_steps=200,inference_eta=.2):
 rng=np.random.default_rng(seed);P={'E':rng.normal(0,.1,(4,2)),'D':rng.normal(0,.1,(2,2)),'U':rng.normal(0,.1,(4,2)),'b':np.zeros(4)};initial={k:v.copy() for k,v in P.items()}
 L0,G0,S0=pv_forward(P);trace=[];snapshots={}
 for t in range(steps+1):
  L,G,S=pv_forward(P)
  trace.append({'step':t,'loss':L,'p_correct':[S['probabilities'][0,2],S['probabilities'][1,3]],'document_distance':float(np.linalg.norm(P['D'][0]-P['D'][1]))})
  if t in {0,1,10,100,500,steps}:snapshots[str(t)]={'parameters':{k:v.copy() for k,v in P.items()},'state':S,'gradients':G}
  if t<steps:P=step(P,G,eta)
 inference=[]
 for target in [2,3]:
  d=np.zeros(2);rows=[]
  for t in range(inference_steps+1):
   z=P['E'][0]+P['E'][1]+d;s=P['U']@z+P['b'];prob=softmax(s);e=prob.copy();e[target]-=1;gd=P['U'].T@e
   rows.append({'step':t,'document':d.copy(),'loss':ce(s,target),'probabilities':prob,'gradient':gd.copy()})
   if t<inference_steps:d-=inference_eta*gd
  inference.append({'observed_target':target,'rows':rows,'final_nearest_document':int(np.argmin(np.linalg.norm(P['D']-d,axis=1)))})
 return {'origin':'Actual full-batch GD on two explicitly constructed documents with one shared context. Document IDs supply the distinction; probabilities are evaluated on these observed training words.','tokens':['魔君','名叫','索倫','姜世離'],'contexts':[[0,1],[0,1]],'targets':[2,3],'seed':seed,'steps':steps,'eta':eta,'initial':initial,'first_forward':S0,'first_gradients':G0,'first_central_difference':finite(initial,lambda p:pv_forward(p)[0]),'history':trace,'snapshots':snapshots,'final_parameters':P,'final_loss':trace[-1]['loss'],'inference_steps':inference_steps,'inference_eta':inference_eta,'new_document_inference':inference}
def word_classes():
 pc=np.array([.6,.4]);pw=[np.array([.25,.75]),np.array([.5,.5])];joint=np.r_[pc[0]*pw[0],pc[1]*pw[1]]
 return {'origin':'A normalized teaching example for the class factorization on appendix p54.','words':['yellow','green','Italy','Germany'],'classes':['color','country'],'class_of_word':[0,0,1,1],'class_probabilities':pc,'within_class_probabilities':pw,'word_probabilities':joint,'sum':float(joint.sum())}
def evaluate():
 return serial({'scope':'MLDS 2015 NLP full-recording supplement','groups':{'lookup_trio':lookup_trio(),'trigrams':trigrams(),'bow_cosine':bow_cosine(),'dssm_shared':dssm_shared(),'clsm_windows':clsm_windows(),'recursive_tensor':recursive_tensor(),'paragraph_training':paragraph_training(),'word_classes':word_classes()}})
if __name__=='__main__':
 BASE.mkdir(parents=True,exist_ok=True)
 r=evaluate();(BASE/'results.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
 for k,v in r['groups'].items():
  print(k, {j:v[j] for j in ['parameter_count','mean_ce','updated_mean_ce','loss','updated_loss','final_loss','sum'] if j in v},flush=True)
