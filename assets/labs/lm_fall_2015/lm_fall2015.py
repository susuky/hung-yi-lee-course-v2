"""Fall 2015 language-model examples and trainable small RNNs.
All calculations use Python's standard library. Indices in arrays are zero based.
The source papers' experiments are kept separate from these teaching examples.
"""
from __future__ import annotations
import math, random, json, csv
from pathlib import Path
from fractions import Fraction
from collections import Counter

WORDS=['the','dog','cat','ran','jumped','EOS']
INPUTS=['START','the','dog','cat','ran','jumped']
CLASSES=['F','A','V','END']
MEMBERS={'F':['the'],'A':['dog','cat'],'V':['ran','jumped'],'END':['EOS']}
CLASS_OF={w:c for c,ws in MEMBERS.items() for w in ws}
CORPUS=[['the','dog','ran'],['the','cat','jumped']]
TOY_WORDS=['A','B','C','D','E']
DEFAULT_CONFIG={'alpha':0.25,'toy_h':[0.6,-0.4],'toy_eta':0.2,'toy_logC':1.0,
 'toy_noise':['A','C','C'],'toy_q':[0.4,0.25,0.15,0.1,0.1],
 'rnn_initial_state':[0.0,0.0],'rnn_example_eta':0.1,'shared_eta':0.3,'tree_eta':0.2,
 'projection_eta':0.2,'train_seed':20151204,'train_hidden':3,'train_updates':180,
 'train_eta':0.5,'train_noise_k':3,'train_logC':math.log(6.0)}
CUSTOM_CONFIG=dict(DEFAULT_CONFIG,alpha=0.5,toy_h=[0.2,0.7],toy_eta=0.1,
 toy_logC=0.7,toy_noise=['B','D','E'],rnn_initial_state=[0.1,-0.1],
 rnn_example_eta=0.07,shared_eta=0.2,tree_eta=0.1,projection_eta=0.1,
 train_seed=29,train_hidden=4,train_updates=120,train_eta=0.3,train_noise_k=5)

def dot(a,b):return sum(x*y for x,y in zip(a,b))
def sigmoid(x):
 if x>=0:return 1.0/(1.0+math.exp(-x))
 z=math.exp(x);return z/(1.0+z)
def softplus(x):return max(x,0.0)+math.log1p(math.exp(-abs(x)))
def logsumexp(a):
 m=max(a);return m+math.log(sum(math.exp(x-m) for x in a))
def softmax(a):
 z=logsumexp(a);return [math.exp(x-z) for x in a]
def zeros(p):return {k:0.0 for k in p}
def updated(p,g,eta):return {k:p[k]-eta*g[k] for k in p}
def parameter_table(p,g,eta):
 return [{'parameter':k,'before':v,'gradient':g[k],'step':-eta*g[k],
          'after':v-eta*g[k]} for k,v in p.items()]
def output_params(words,U,b):
 p={}
 for w,row,bias in zip(words,U,b):
  for j,x in enumerate(row):p[f'U.{w}.{j}']=float(x)
  p[f'b.{w}']=float(bias)
 return p
def logits(p,h,words):return [sum(p[f'U.{w}.{j}']*h[j] for j in range(len(h)))+p[f'b.{w}'] for w in words]
def output_gradient(p,h,words,ds):
 g=zeros(p);dh=[0.0]*len(h)
 for w,d in zip(words,ds):
  g[f'b.{w}']+=d
  for j in range(len(h)):
   g[f'U.{w}.{j}']+=d*h[j];dh[j]+=d*p[f'U.{w}.{j}']
 return g,dh
def toy_params():
 return output_params(TOY_WORDS,[[.2,-.1],[-.3,.4],[.1,.2],[.4,-.2],[-.2,-.1]],[.05,-.1,0,.1,-.05])

def nce_local(p,h,words,target,noise,q,logC):
 k=len(noise);s=logits(p,h,words);ell=[x-logC-math.log(k*a) for x,a in zip(s,q)]
 r=[sigmoid(x) for x in ell];ds=[0.0]*len(words);events=[];loss=0.0
 for label,w in [(1,target)]+[(0,w) for w in noise]:
  j=words.index(w);v=softplus(-ell[j]) if label else softplus(ell[j]);d=r[j]-label
  ds[j]+=d;loss+=v
  events.append({'source_label':label,'word':w,'score':s[j],'log_u':s[j]-logC,
   'q':q[j],'kq':k*q[j],'binary_logit':ell[j],'posterior_data':r[j],
   'loss':v,'gradient_score':d})
 g,dh=output_gradient(p,h,words,ds)
 return {'loss':loss,'scores':s,'logC':logC,'true_logZ':logsumexp(s),
  'sum_unnormalized':sum(math.exp(x-logC) for x in s),'full_softmax':softmax(s),
  'binary_logits':ell,'posterior_data':r,'events':events,'gradient_score':ds,'gradient':g,'dh':dh}
def class_local(p,h,words,members,target):
 cs=list(members);co={w:c for c,ww in members.items() for w in ww}
 s=logits(p,h,words);cl=[sum(p[f'X.{c}.{j}']*h[j] for j in range(len(h)))+p[f'd.{c}'] for c in cs]
 cp=softmax(cl);within={c:softmax([s[words.index(w)] for w in members[c]]) for c in cs}
 full=[cp[cs.index(co[w])]*within[co[w]][members[co[w]].index(w)] for w in words]
 ct=co[target];ci=cs.index(ct)
 loss=-math.log(cp[ci])-math.log(within[ct][members[ct].index(target)])
 ds=[0.0]*len(words);dc=cp[:];dc[ci]-=1.0
 for j,w in enumerate(members[ct]):ds[words.index(w)]=within[ct][j]-(w==target)
 g,dh_word=output_gradient(p,h,words,ds)
 dh_class=[0.0]*len(h)
 for c,d in zip(cs,dc):
  g[f'd.{c}']+=d
  for j in range(len(h)):
   g[f'X.{c}.{j}']+=d*h[j];dh_class[j]+=d*p[f'X.{c}.{j}']
 return {'loss':loss,'scores':s,'class_logits':cl,'class_probabilities':cp,
  'within_class':within,'full_probabilities':full,'gradient_score':ds,'gradient_class_logit':dc,
  'gradient':g,'dh_word':dh_word,'dh_class':dh_class,
  'dh':[x+y for x,y in zip(dh_word,dh_class)]}
def exact(x):return str(Fraction(x))
def count_examples(alpha):
 alpha=Fraction(str(alpha));contexts=INPUTS[:];counts={c:{w:0 for w in WORDS} for c in contexts}
 for sent in CORPUS:
  for x,y in zip(['START']+sent,sent+['EOS']):counts[x][y]+=1
 rows=[]
 for c in contexts:
  n=sum(counts[c].values())
  rows.append({'context':c,'total':n,'counts':[counts[c][w] for w in WORDS],
   'mle':[counts[c][w]/n for w in WORDS],
   'smoothed':[float((counts[c][w]+alpha)/(n+len(WORDS)*alpha)) for w in WORDS],
   'smoothed_exact':[str((counts[c][w]+alpha)/(n+len(WORDS)*alpha)) for w in WORDS]})
 sequences=[]
 for animal in ['dog','cat']:
  for verb in ['ran','jumped']:
   sent=['the',animal,verb];ms=[];ss=[]
   for x,y in zip(['START']+sent,sent+['EOS']):
    n=sum(counts[x].values());ms.append(Fraction(counts[x][y],n));ss.append((counts[x][y]+alpha)/(n+6*alpha))
   pm=math.prod(ms);ps=math.prod(ss)
   sequences.append({'words':sent,'mle_factors':list(map(float,ms)),'mle':float(pm),
    'smoothed_factors':list(map(float,ss)),'smoothed':float(ps),'smoothed_exact':str(ps)})
 class_counts={};word_counts={c:Counter() for c in CLASSES}
 for sent in CORPUS:
  prev='START'
  for w in sent+['EOS']:
   c=CLASS_OF[w];class_counts[(prev,c)]=class_counts.get((prev,c),0)+1
   word_counts[c][w]+=1;prev=c
 transitions=[{'from':a,'to':b,'count':n,'probability':1.0} for (a,b),n in class_counts.items()]
 emissions=[{'class':c,'word':w,'count':n,'probability':n/sum(word_counts[c].values())}
  for c in CLASSES for w,n in word_counts[c].items()]
 static=[]
 for q in sequences:
  ws=q['words']+['EOS'];ef=[word_counts[CLASS_OF[w]][w]/sum(word_counts[CLASS_OF[w]].values()) for w in ws]
  static.append({'words':q['words'],'class_path':['F','A','V','END'],'transition_factors':[1.0]*4,
   'emission_factors':ef,'probability':math.prod(ef)})
 return {'vocabulary':WORDS,'input_vocabulary':INPUTS,'corpus':CORPUS,'alpha':float(alpha),
  'rows':rows,'sequences':sequences,'class_transitions':transitions,'class_emissions':emissions,
  'class_sequences':static,'minimum_eos_probability':min(r['smoothed'][-1] for r in rows)}

def fixed_rnn_params():
 E=[[.1,-.2,.3,-.1,.2,0],[-.1,.2,0,.3,-.2,.1]]
 R=[[.2,-.1],[.05,.15]];bh=[.01,-.02]
 U=[[.2,-.1],[-.1,.3],[.15,.05],[-.2,.1],[.05,-.15],[.1,.2]]
 b=[.02,-.01,0,.03,-.02,.01];p={}
 for i in range(2):
  for j,w in enumerate(INPUTS):p[f'E.{i}.{w}']=E[i][j]
 for i in range(2):
  for j in range(2):p[f'R.{i}.{j}']=R[i][j]
 for i in range(2):p[f'bh.{i}']=bh[i]
 p.update(output_params(WORDS,U,b))
 return p
def random_rnn_params(H,seed,class_head=False):
 rng=random.Random(seed);p={}
 for i in range(H):
  for w in INPUTS:p[f'E.{i}.{w}']=rng.uniform(-.25,.25)
 for i in range(H):
  for j in range(H):p[f'R.{i}.{j}']=rng.uniform(-.25,.25)
 for i in range(H):p[f'bh.{i}']=0.0
 for w in WORDS:
  for j in range(H):p[f'U.{w}.{j}']=rng.uniform(-.25,.25)
  p[f'b.{w}']=0.0
 if class_head:
  for c in CLASSES:
   for j in range(H):p[f'X.{c}.{j}']=rng.uniform(-.25,.25)
   p[f'd.{c}']=0.0
 return p
def rnn_sequence(p,H,sentence,method='softmax',noise_draws=None,q=None,logC=0.0,h0=None):
 xs=['START']+list(sentence);ys=list(sentence)+['EOS'];h=[0.0]*H if h0 is None else list(h0)
 steps=[];loss=0.0;g=zeros(p)
 for t,(x,y) in enumerate(zip(xs,ys)):
  prev=h[:];a=[p[f'E.{i}.{x}']+p[f'bh.{i}']+sum(p[f'R.{i}.{j}']*prev[j] for j in range(H)) for i in range(H)]
  h=[sigmoid(v) for v in a];s=logits(p,h,WORDS);flat=softmax(s)
  if method=='softmax':
   ds=flat[:];ds[WORDS.index(y)]-=1
   local={'loss':-math.log(flat[WORDS.index(y)]),'gradient_score':ds,'full_probabilities':flat}
   og,dh=output_gradient(p,h,WORDS,ds);local['gradient']=og;local['dh']=dh
  elif method=='class':
   local=class_local(p,h,WORDS,MEMBERS,y)
  elif method=='nce':
   local=nce_local(p,h,WORDS,y,noise_draws[t],q,logC);local['full_probabilities']=flat
  else:raise ValueError(method)
  loss+=local['loss']
  steps.append({'t':t,'input':x,'target':y,'previous_hidden':prev,'preactivation':a,
   'hidden':h[:],'scores':s,'flat_probabilities':flat,'true_logZ':logsumexp(s),
   'target_probability':local['full_probabilities'][WORDS.index(y)],'local':local})
 future=[0.0]*H
 for step in reversed(steps):
  h=step['hidden'];prev=step['previous_hidden'];local=step['local'];out=local['dh']
  dh=[out[j]+future[j] for j in range(H)];da=[dh[j]*h[j]*(1-h[j]) for j in range(H)]
  contrib=dict(local['gradient'])
  for i in range(H):
   contrib[f'E.{i}.{step["input"]}']+=da[i];contrib[f'bh.{i}']+=da[i]
   for j in range(H):contrib[f'R.{i}.{j}']+=da[i]*prev[j]
  for key in g:g[key]+=contrib[key]
  step.update({'dh_output':out,'dh_future':future[:],'dh_total':dh,'da':da,
               'gradient_contribution':contrib})
  future=[sum(p[f'R.{i}.{j}']*da[i] for i in range(H)) for j in range(H)]
 return {'method':method,'sentence':sentence,'loss_sum':loss,'token_count':len(steps),
  'mean_nll':sum(-math.log(s['target_probability']) for s in steps)/len(steps),
  'probability':math.prod(s['target_probability'] for s in steps),
  'gradient':g,'gradient_initial_hidden':future,'steps':steps}

def shared_example(eta):
 words=['ran','jumped','slept'];p=output_params(words,[[.2,-.1],[-.2,.1],[.1,.3]],[.05,-.05,0])
 hs={'dog':[1.0,0.0],'cat':[.8,.2],'rabbit':[.9,.1],'opposite':[-2.0,0.0]}
 h=hs['dog'];probs=softmax(logits(p,h,words));ds=probs[:];ds[1]-=1
 g,dh=output_gradient(p,h,words,ds);after=updated(p,g,eta);tests=[]
 for name,x in hs.items():
  before_logits=logits(p,x,words);after_logits=logits(after,x,words)
  tests.append({'input':name,'hidden':x,'kernel_with_training':dot(h,x)+1,
   'before_logits':before_logits,'after_logits':after_logits,
   'before_probabilities':softmax(before_logits),'after_probabilities':softmax(after_logits),
   'target_gap_changes':[after_logits[1]-after_logits[j]-before_logits[1]+before_logits[j] for j in [0,2]]})
 return {'words':words,'training_input':'dog','target':'jumped','eta':eta,'gradient_hidden':dh,
  'parameters':parameter_table(p,g,eta),'test_inputs':tests}
def tree_example(eta):
 q=[.4,.5,.95,.5,.5,.5,.99];z=[math.log(x/(1-x)) for x in q];paths=[]
 for leaf in range(8):
  bits=[(leaf>>2)&1,(leaf>>1)&1,leaf&1];node=0;nodes=[];factors=[]
  for bit in bits:
   nodes.append(node);factors.append(q[node] if bit else 1-q[node]);node=2*node+1+bit
  paths.append({'word':chr(65+leaf),'bits':bits,'nodes':nodes,'factors':factors,'probability':math.prod(factors)})
 ds=[0.0]*7
 for node,bit in zip(paths[-1]['nodes'],paths[-1]['bits']):ds[node]=q[node]-bit
 za=[x-eta*d for x,d in zip(z,ds)];qa=[sigmoid(x) for x in za]
 after=[]
 for path in paths:
  after.append(math.prod(qa[n] if bit else 1-qa[n] for n,bit in zip(path['nodes'],path['bits'])))
 greedy=[];node=0
 for _ in range(3):
  bit=int(q[node]>.5);greedy.append(bit);node=2*node+1+bit
 leaf=4*greedy[0]+2*greedy[1]+greedy[2]
 return {'right_probabilities':q,'logits':z,'paths':paths,'target':'H','gradient_logits':ds,'eta':eta,
  'after_logits':za,'after_right_probabilities':qa,'after_leaf_probabilities':after,
  'loss_before':-math.log(paths[-1]['probability']),'loss_after':-math.log(after[-1]),
  'greedy_bits':greedy,'greedy_word':chr(65+leaf),'greedy_probability':paths[leaf]['probability'],
  'global_best_word':max(paths,key=lambda r:r['probability'])['word']}
def projection_example(h,eta):
 a=[.5,-.25];B=[.2,-.4,.1,.3,-.2];z=dot(a,h);s=[x*z for x in B];p=softmax(s)
 ds=p[:];ds[0]-=1;dz=dot(ds,B);ga=[dz*x for x in h];gB=[d*z for d in ds]
 aa=[x-eta*d for x,d in zip(a,ga)];Ba=[x-eta*d for x,d in zip(B,gB)]
 za=dot(aa,h);sa=[x*za for x in Ba]
 rows=[{'parameter':f'a.{j}','before':a[j],'gradient':ga[j],'after':aa[j]} for j in range(2)]
 rows += [{'parameter':f'B.{TOY_WORDS[j]}','before':B[j],'gradient':gB[j],'after':Ba[j]} for j in range(5)]
 return {'hidden':h,'a':a,'B':B,'projection':z,'scores':s,'probabilities':p,'gradient_score':ds,
  'gradient_projection':dz,'gradient_hidden':[dz*x for x in a],'parameters':rows,
  'effective_matrix':[[x*y for y in a] for x in B],'after_effective_matrix':[[x*y for y in aa] for x in Ba],
  'after_projection':za,'after_probabilities':softmax(sa),'loss_before':-math.log(p[0]),
  'loss_after':-math.log(softmax(sa)[0]),'eta':eta,
  'large_dimensions':{'H':512,'V':20000,'D':128,'full_parameters':512*20000,
   'factored_parameters':512*128+128*20000,'full_logits_multiplications':512*20000,
   'factored_logits_multiplications':512*128+128*20000,
   'input_full_lookup_scalars':512,'input_projected_lookup_scalars':128,
   'input_projection_multiplications':512*128}}

def run_examples(config=None):
 cfg=dict(DEFAULT_CONFIG);cfg.update(config or {});h=cfg['toy_h'];eta=cfg['toy_eta'];p=toy_params()
 n=nce_local(p,h,TOY_WORDS,'A',cfg['toy_noise'],cfg['toy_q'],cfg['toy_logC'])
 n['parameters']=parameter_table(p,n['gradient'],eta)
 n['after']=nce_local(updated(p,n['gradient'],eta),h,TOY_WORDS,'A',cfg['toy_noise'],cfg['toy_q'],cfg['toy_logC'])
 n.update({'hidden':h,'noise':cfg['toy_noise'],'noise_distribution':cfg['toy_q'],'target':'A','eta':eta})
 fs=logits(p,h,TOY_WORDS);fp=softmax(fs);fds=fp[:];fds[0]-=1
 fg,fdh=output_gradient(p,h,TOY_WORDS,fds);fpa=updated(p,fg,eta);fsa=logits(fpa,h,TOY_WORDS)
 dense={'hidden':h,'target':'A','eta':eta,'scores':fs,'probabilities':fp,'gradient_score':fds,
  'gradient_hidden':fdh,'parameters':parameter_table(p,fg,eta),'loss_before':-math.log(fp[0]),
  'after_scores':fsa,'after_probabilities':softmax(fsa),'loss_after':-math.log(softmax(fsa)[0])}
 pc=dict(p)
 for c,row,bias in zip(['ABC','DE'],[[.1,.3],[-.2,.2]],[.05,-.05]):
  for j,x in enumerate(row):pc[f'X.{c}.{j}']=x
  pc[f'd.{c}']=bias
 members={'ABC':['A','B','C'],'DE':['D','E']};class_examples={}
 for target in ['A','D']:
  v=class_local(pc,h,TOY_WORDS,members,target);v['parameters']=parameter_table(pc,v['gradient'],eta)
  v['after']=class_local(updated(pc,v['gradient'],eta),h,TOY_WORDS,members,target)
  v.update({'hidden':h,'target':target,'eta':eta,'members':members})
  class_examples[target]=v
 scores=logits(p,h,TOY_WORDS);group_lse=[logsumexp(scores[:3]),logsumexp(scores[3:])]
 pc_exact=dict(pc)
 for c,lz in zip(['ABC','DE'],group_lse):
  for j in range(len(h)):pc_exact[f'X.{c}.{j}']=0
  pc_exact[f'd.{c}']=lz
 equivalence=class_local(pc_exact,h,TOY_WORDS,members,'A')
 pdata=[.35,.25,.2,.15,.05];q=cfg['toy_q'];k=len(cfg['toy_noise']);u=[math.exp(x-cfg['toy_logC']) for x in scores]
 expected=[k*qj*(uj-pj)/(uj+k*qj) for uj,pj,qj in zip(u,pdata,q)]
 wrong_raw=[pj/(k*qj) for pj,qj in zip(pdata,q)];wrong=[x/sum(wrong_raw) for x in wrong_raw]
 expected_loss=sum(pj*softplus(-(math.log(uj)-math.log(k*qj)))+k*qj*softplus(math.log(uj)-math.log(k*qj)) for uj,pj,qj in zip(u,pdata,q))
 rparams=fixed_rnn_params();r=rnn_sequence(rparams,2,CORPUS[0],h0=cfg['rnn_initial_state'])
 re=cfg['rnn_example_eta'];r['parameters']=parameter_table(rparams,r['gradient'],re)
 r['after']=rnn_sequence(updated(rparams,r['gradient'],re),2,CORPUS[0],h0=cfg['rnn_initial_state'])
 r.update({'eta':re,'initial_hidden':cfg['rnn_initial_state']})
 completions=[]
 for w in ['dog','cat','the','ran','jumped']:
  a=rnn_sequence(rparams,2,['the',w,'ran'],h0=cfg['rnn_initial_state'])
  completions.append({'candidate':w,'blank_probability':a['steps'][1]['target_probability'],
   'suffix_factors':[x['target_probability'] for x in a['steps'][2:]],
   'full_probability':a['probability'],'steps':a['steps']})
 toy_completion=[]
 for w,bp,fp,ep in zip(['is','was','seems','feels','stays'],[.4,.25,.2,.1,.05],[.01,.9,.4,.2,.1],[.8,.7,.6,.9,.5]):
  toy_completion.append({'word':w,'prefix_probability':.12,'blank_probability':bp,
   'warm_probability':fp,'eos_probability':ep,'suffix_score':bp*fp*ep,'full_probability':.12*bp*fp*ep})
 seqprobs=[[.2,.5,.8],[.1,.4]];nll=[-sum(math.log(x) for x in row) for row in seqprobs]
 total=sum(nll);nt=sum(map(len,seqprobs))
 asr={'candidates':['recognize speech','wreck a nice beach'],'priors':[.8,.2],
      'acoustic_likelihoods':[.06,.09],'joint':[.048,.018],'evidence':.066,
      'posterior':[8/11,3/11],'lm_weight_switch':math.log(1.5)/math.log(4)}
 return {'config':cfg,'asr':asr,'counts_and_static_classes':count_examples(cfg['alpha']),
  'shared_representation':shared_example(cfg['shared_eta']),'rnn_forward_backward':r,
  'dense_softmax':dense,'nce_collision':n,'nce_expected':{'pdata':pdata,'q':q,'k':k,'u':u,'expected_loss':expected_loss,
   'gradient_logu':expected,'gradient_at_u_equals_p':[0.0]*5,'uncorrected_optimum':wrong_raw,
   'normalized_uncorrected_optimum':wrong},
  'class_A':class_examples['A'],'class_D':class_examples['D'],
  'class_flat_equivalence':{'scores':scores,'group_logsumexp':group_lse,'class_probabilities':softmax(group_lse),
   'factored_probabilities':equivalence['full_probabilities'],'flat_probabilities':softmax(scores)},
  'tree':tree_example(cfg['tree_eta']),'projection':projection_example(h,cfg['projection_eta']),
  'sentence_completion_given':toy_completion,'sentence_completion_rnn':completions,
  'ppl':{'sequence_token_probabilities':seqprobs,'sequence_nll':nll,'token_counts':list(map(len,seqprobs)),
   'sequence_ppl':[math.exp(a/len(b)) for a,b in zip(nll,seqprobs)],'total_nll':total,
   'total_tokens':nt,'cross_entropy_nats':total/nt,'cross_entropy_bits':total/nt/math.log(2),
   'corpus_ppl':math.exp(total/nt)},
  'paper_table_arithmetic':{'gpu_training_speed_ratio':19.7/10.1,'gpu_time_ratio':7.4/3.8,
   'cpu_evaluation_speed_ratio':7.9/.14,'output_only_ratio_20k_k10':20000/11,
   'ce_absolute_wer_reduction':16.68-15.22,'nce_absolute_wer_reduction':16.68-15.37,
   'ce_relative_wer_reduction':(16.68-15.22)/16.68,'nce_relative_wer_reduction':(16.68-15.37)/16.68}}

def evaluate_corpus(p,H,method,corpus=CORPUS):
 model='class' if method=='class' else 'softmax'
 results=[rnn_sequence(p,H,s,method=model) for s in corpus]
 loss=sum(r['loss_sum'] for r in results);nt=sum(r['token_count'] for r in results)
 return {'nll_sum':loss,'token_count':nt,'mean_nll':loss/nt,'ppl':math.exp(loss/nt),
  'sequence_probabilities':[r['probability'] for r in results],
  'mean_logZ':sum(t['true_logZ'] for r in results for t in r['steps'])/nt}
def train_one(config,method,outdir=None):
 cfg=dict(DEFAULT_CONFIG);cfg.update(config or {});H=cfg['train_hidden'];eta=cfg['train_eta']
 p=random_rnn_params(H,cfg['train_seed'],method=='class');initial=dict(p);rng=random.Random(cfg['train_seed']+701)
 frequencies=Counter(w for sent in CORPUS for w in sent+['EOS'])
 q=[frequencies[w]/sum(frequencies.values()) for w in WORDS];k=cfg['train_noise_k'];history=[]
 writer=None;fp=None
 if outdir is not None:
  outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
  fp=(outdir/f'{method}-all-updates.csv').open('w',newline='',encoding='utf-8')
  writer=csv.writer(fp);writer.writerow(['update','parameter','before','gradient_mean_per_token','learning_rate','after'])
 for update in range(cfg['train_updates']):
  g=zeros(p);loss=0.0;nt=0;draws=[]
  for sent in CORPUS:
   noise=[rng.choices(WORDS,weights=q,k=k) for _ in range(len(sent)+1)] if method=='nce' else None
   r=rnn_sequence(p,H,sent,method=method,noise_draws=noise,q=q,logC=cfg['train_logC'])
   if noise is not None:draws.append(noise)
   loss+=r['loss_sum'];nt+=r['token_count']
   for key in g:g[key]+=r['gradient'][key]
  for key in g:g[key]/=nt
  before=dict(p);p=updated(p,g,eta)
  if writer:
   for key in p:writer.writerow([update+1,key,before[key],g[key],eta,p[key]])
  row={'update':update+1,'training_objective_before_update':loss/nt,
   'gradient_l2':math.sqrt(sum(x*x for x in g.values())),'evaluation_after_update':evaluate_corpus(p,H,method)}
  if method=='nce':row['noise_draws']=draws
  history.append(row)
 if fp:fp.close()
 heldout=[['the','cat','ran'],['the','dog','jumped']]
 return {'method':method,'config':cfg,'objective_reduction':'sum real-token losses / 8; each NCE real-token loss includes k summed noise losses',
  'parameter_count':len(p),'initial_parameters':initial,'final_parameters':p,'q':q,'history':history,
  'initial_evaluation':evaluate_corpus(initial,H,method),'final_evaluation':evaluate_corpus(p,H,method),
  'heldout_evaluation':evaluate_corpus(p,H,method,heldout),
  'full_last_training_sequences':[rnn_sequence(p,H,s,method='class' if method=='class' else 'softmax') for s in CORPUS],
  'update_csv':str(Path(outdir)/f'{method}-all-updates.csv').replace('\\','/') if outdir else None}
def run_all(output_dir,config=None,train=True):
 folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True);cfg=dict(DEFAULT_CONFIG);cfg.update(config or {})
 examples=run_examples(cfg)
 (folder/'math-results.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2),'utf-8')
 if train:
  models={m:train_one(cfg,m,folder) for m in ['softmax','class','nce']}
  (folder/'training-results.json').write_text(json.dumps(models,ensure_ascii=False,indent=2),'utf-8')
  return examples,models
 return examples

if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--output',default='assets/labs/lm_fall_2015/results-default')
 parser.add_argument('--custom',action='store_true');parser.add_argument('--fixed-only',action='store_true')
 args=parser.parse_args();cfg=CUSTOM_CONFIG if args.custom else DEFAULT_CONFIG
 result=run_all(args.output,cfg,not args.fixed_only)
 print(json.dumps({'output':args.output,'custom':args.custom,'trained':not args.fixed_only,
  'groups':len(run_examples(cfg))-1},ensure_ascii=False))
