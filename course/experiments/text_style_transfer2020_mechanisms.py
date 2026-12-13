"""Exact small mechanism labs, saved arithmetic, and plots for the 2020 text lecture."""
from pathlib import Path
from collections import Counter
import csv,itertools,json,math
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/text-style-transfer-2020'
FIG=ROOT/'assets/diagrams/text-style-transfer-2020'
SEED=20261114
def dump(name,obj):
 (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def softmax(a):
 e=np.exp(a-np.max(a,axis=-1,keepdims=True));return e/e.sum(-1,keepdims=True)
def mechanisms():
 OUT.mkdir(parents=True,exist_ok=True)
 rng=np.random.default_rng(SEED+40)
 theta=np.array([.3,-.4,.7]);p=softmax(theta);w=np.array([-1.,.5,2.]);target=.3
 def value(y):return (y@w-target)**2+.15*(y*y).sum(-1)
 costs=value(np.eye(3));expected=float(p@costs);exact=p*(costs-expected)
 u=rng.random((30000,3));g=-np.log(-np.log(u))
 idx=(theta+g).argmax(-1);hard=np.eye(3)[idx]
 score_grad=(costs[idx]-expected)[:,None]*(hard-p)
 gumbel=[];arrays={'uniform':u,'noise':g,'hard':hard,'reinforce_gradients':score_grad}
 for tau in [2.,1.,.5,.2,.1,.05]:
  y=softmax((theta+g)/tau)
  local=2*(y@w-target)[:,None]*w+.3*y
  softgrad=y*(local-(y*local).sum(-1,keepdims=True))/tau
  hardlocal=2*(hard@w-target)[:,None]*w+.3*hard
  stgrad=y*(hardlocal-(y*hardlocal).sum(-1,keepdims=True))/tau
  arrays['soft_grad_'+str(tau)]=softgrad;arrays['st_grad_'+str(tau)]=stgrad
  row={'tau':tau,'soft_expected_loss':float(value(y).mean()),'hard_same_choices':bool(np.array_equal(y.argmax(-1),idx))}
  for name,grad in [('soft',softgrad),('straight_through',stgrad)]:
   row[name]={'mean':grad.mean(0).tolist(),'bias_norm':float(np.linalg.norm(grad.mean(0)-exact)),'component_std':grad.std(0).tolist(),'sample_gradient_std_norm':float(np.linalg.norm(grad.std(0)))}
  gumbel.append(row)
 # A small autograd trace is saved separately for independent reconstruction.
 z=torch.tensor(theta,dtype=torch.float64,requires_grad=True)
 noise=torch.tensor(g[:12],dtype=torch.float64);yt=torch.softmax((z+noise)/.5,-1)
 wt=torch.tensor(w,dtype=torch.float64)
 loss=((yt@wt-target)**2+.15*(yt*yt).sum(-1)).mean()
 loss.backward()
 fd=[]
 for j in range(3):
  delta=np.zeros(3);delta[j]=1e-5
  fd.append(float((softmax(theta+delta)@costs-softmax(theta-delta)@costs)/2e-5))
 shortcut=[]
 for tau in [2.,1.,.5,.2,.1]:
  q=softmax(np.array([-1.,.5,2.])/tau)
  shortcut.append({'tau':tau,'probabilities':q.tolist(),'word':int(q.argmax()),'entropy':float(-(q*np.log(q)).sum()),'norm_squared':float(q@q)})
 embedding=np.array([[1.,0.],[0.,2.],[-1.,1.]])
 # Seven conditional Bernoulli policies: prefixes "", 0,1,00,01,10,11.
 prefixes=['', '0','1','00','01','10','11'];index={s:i for i,s in enumerate(prefixes)}
 rtheta=np.array([.2,-.6,.5,.9,-.2,.7,-.8]);rp=1/(1+np.exp(-rtheta))
 sequences=np.array(list(itertools.product([0,1],repeat=3)),dtype=int)
 def enumerate_policy(th):
  pr=1/(1+np.exp(-th));prob=[];score=[]
  for seq in sequences:
   zprob=1.;sc=np.zeros(7);prefix=''
   for bit in seq:
    n=index[prefix];zprob*=pr[n] if bit else 1-pr[n];sc[n]=bit-pr[n];prefix+=str(bit)
   prob.append(zprob);score.append(sc)
  return np.array(prob),np.array(score)
 prob,scores=enumerate_policy(rtheta)
 rewards=np.array([4.*(a==1 and b==0 and c==1)+1.2*a-.5*b+.3*c for a,b,c in sequences])
 mean=float(prob@rewards);truegrad=(prob[:,None]*rewards[:,None]*scores).sum(0)
 qgrad=np.zeros_like(scores);qvalues={}
 for i,seq in enumerate(sequences):
  prefix=''
  for bit in seq:
   n=index[prefix];prefix+=str(bit)
   matches=np.array([''.join(map(str,s)).startswith(prefix) for s in sequences])
   q=float((prob[matches]*rewards[matches]).sum()/prob[matches].sum());qvalues[prefix]=q
   qgrad[i,n]=(q-mean)*scores[i,n]
 sampled=rng.choice(8,size=65536,p=prob)
 methods={'terminal':rewards[sampled,None]*scores[sampled],
          'terminal_fixed_baseline':(rewards[sampled,None]-mean)*scores[sampled],
          'prefix_exact_Q':qgrad[sampled]}
 variance={}
 for name,grad in methods.items():
  variance[name]={str(b):float(np.linalg.norm(grad.reshape(-1,b,7).mean(1).std(0))) for b in [1,8,64,512]}
 rfd=[]
 for j in range(7):
  delta=np.zeros(7);delta[j]=1e-5
  rfd.append(float((enumerate_policy(rtheta+delta)[0]@rewards-enumerate_policy(rtheta-delta)[0]@rewards)/2e-5))
 ds=np.array([.1,.45,.3,.8]);differences=np.diff(ds);dense=2*ds[1:]-1
 # ROUGE and phone edit examples.
 reference='ada shares fresh bread today'.split();candidate='today ada shares bread'.split()
 def ngrams(x,n):return Counter(tuple(x[i:i+n]) for i in range(len(x)-n+1))
 def overlap(n):
  a=ngrams(reference,n);b=ngrams(candidate,n);hit=sum((a&b).values());nr=sum(a.values());nc=sum(b.values())
  return {'overlap':hit,'reference_count':nr,'candidate_count':nc,'precision':hit/nc,'recall':hit/nr,'f1':2*hit/(nr+nc)}
 lcs=np.zeros((len(reference)+1,len(candidate)+1),dtype=int)
 for i,a in enumerate(reference,1):
  for j,b in enumerate(candidate,1):lcs[i,j]=lcs[i-1,j-1]+1 if a==b else max(lcs[i-1,j],lcs[i,j-1])
 ll=int(lcs[-1,-1]);rouge={'reference':reference,'candidate':candidate,'rouge1':overlap(1),'rouge2':overlap(2),'rougeL':{'lcs':ll,'precision':ll/len(candidate),'recall':ll/len(reference),'f1':2*ll/(len(candidate)+len(reference))},'lcs_matrix':lcs.tolist()}
 ref=['k','ae','t','s'];hyp=['k','ah','t','s','s']
 ed=np.zeros((len(ref)+1,len(hyp)+1),dtype=int);ed[:,0]=np.arange(len(ref)+1);ed[0]=np.arange(len(hyp)+1)
 for i,a in enumerate(ref,1):
  for j,b in enumerate(hyp,1):ed[i,j]=min(ed[i-1,j]+1,ed[i,j-1]+1,ed[i-1,j-1]+(a!=b))
 i,j=len(ref),len(hyp);ops=[]
 while i or j:
  if i and j and ed[i,j]==ed[i-1,j-1]+(ref[i-1]!=hyp[j-1]):
   ops.append(('M' if ref[i-1]==hyp[j-1] else 'S',ref[i-1],hyp[j-1]));i-=1;j-=1
  elif j and ed[i,j]==ed[i,j-1]+1:ops.append(('I','-',hyp[j-1]));j-=1
  else:ops.append(('D',ref[i-1],'-'));i-=1
 ops.reverse();ct=Counter(x[0] for x in ops)
 # Segment sampling keeps whole distributions and their differentiable route.
 speech_logits=torch.tensor([[2.,.2,-.6],[1.1,.8,-.5],[.7,1.2,-.2],[-.2,1.2,.9],[-.5,.5,1.8],[-.6,.7,1.3]],dtype=torch.float64,requires_grad=True)
 speech_p=speech_logits.softmax(-1);selected=[1,4]
 critic_weights=torch.tensor([[.8,-.3,.2],[-.1,.4,1.]],dtype=torch.float64)
 adv=-(speech_p[selected]*critic_weights).sum()
 smooth=.1*((speech_p[1:3]-speech_p[:2])**2).sum()+.1*((speech_p[4:6]-speech_p[3:5])**2).sum()
 ga=torch.autograd.grad(adv,speech_logits,retain_graph=True)[0]
 gs=torch.autograd.grad(smooth,speech_logits,retain_graph=True)[0]
 # Forced alignment for a fixed A,B,C transcript; only stay/advance allowed.
 emission=np.array([[.80,.15,.05],[.65,.25,.10],[.20,.70,.10],[.15,.75,.10],[.10,.55,.35],[.05,.25,.70],[.05,.15,.80],[.03,.12,.85]])
 candidates=[]
 for b1,b2 in itertools.combinations(range(1,8),2):
  path=[0]*b1+[1]*(b2-b1)+[2]*(8-b2)
  score=sum(math.log(emission[t,s]) for t,s in enumerate(path))+5*math.log(.65)+2*math.log(.35)
  candidates.append({'boundaries':[0,b1,b2,8],'path':path,'log_score':score})
 best=max(candidates,key=lambda x:x['log_score'])
 dp=np.full((8,3),-np.inf);back=np.zeros((8,3),dtype=int);dp[0,0]=math.log(emission[0,0])
 for t in range(1,8):
  for s in range(3):
   prev=[(dp[t-1,s]+math.log(.65),s)]
   if s>0:prev.append((dp[t-1,s-1]+math.log(.35),s-1))
   val,ind=max(prev);dp[t,s]=val+math.log(emission[t,s]);back[t,s]=ind
 state=2;path=[state]
 for t in range(7,0,-1):state=int(back[t,state]);path.append(state)
 path.reverse()
 arithmetic={
 'seed':SEED+40,
 'gumbel':{'logits':theta.tolist(),'probabilities':p.tolist(),'word_weights':w.tolist(),'target':target,'costs':costs.tolist(),'expected_discrete_loss':expected,'exact_gradient':exact.tolist(),'finite_difference':fd,'samples':len(g),'hard_counts':np.bincount(idx,minlength=3).tolist(),'reinforce_mean':score_grad.mean(0).tolist(),'reinforce_std':score_grad.std(0).tolist(),'temperatures':gumbel,'autograd_tau':.5,'autograd_first12_loss':float(loss.detach()),'autograd_first12_gradient':z.grad.tolist()},
 'soft_shortcut':{'conditions':shortcut,'embedding':embedding.tolist(),'input_distribution':[.2,.3,.5],'weighted_embedding':(np.array([.2,.3,.5])@embedding).tolist()},
 'policy':{'prefixes':prefixes,'logits':rtheta.tolist(),'conditional_probabilities':rp.tolist(),'sequences':sequences.tolist(),'sequence_probabilities':prob.tolist(),'rewards':rewards.tolist(),'expected_reward':mean,'exact_gradient':truegrad.tolist(),'finite_difference':rfd,'prefix_Q':qvalues,'exact_Q_expected_gradient':(prob[:,None]*qgrad).sum(0).tolist(),'sample_gradient_means':{k:v.mean(0).tolist() for k,v in methods.items()},'batch_std_norm':variance,'baseline':mean,'samples':len(sampled)},
 'prefix_credit':{'scores':ds.tolist(),'score_differences':differences.tolist(),'difference_sum':float(differences.sum()),'dense_prefix_rewards':dense.tolist(),'dense_sum':float(dense.sum()),'discount':.8,'discounted_differences':float(differences@(.8**np.arange(3))),'discounted_dense':float(dense@(.8**np.arange(3)))},
 'cycle':{'source':['cat','dog','bird'],'target':['gatto','cane','uccello'],'forward_permutation':[1,2,0],'inverse_permutation':[2,0,1],'cycle_correct':3,'semantic_correct':0,'n':3,'source_distribution':[1/3]*3,'target_distribution':[1/3]*3},
 'rouge':rouge,
 'per':{'reference':ref,'hypothesis':hyp,'matrix':ed.tolist(),'operations':ops,'counts':dict(ct),'per':int(ed[-1,-1])/len(ref)},
 'speech_sampling':{'logits':speech_logits.detach().tolist(),'probabilities':speech_p.detach().tolist(),'segments':[[0,1,2],[3,4,5]],'selected_frames':selected,'critic_weights':critic_weights.tolist(),'adversarial_loss':float(adv.detach()),'smooth_loss':float(smooth.detach()),'adversarial_gradient':ga.tolist(),'smooth_gradient':gs.tolist(),'total_gradient':(ga+gs).tolist()},
 'hmm':{'emissions':emission.tolist(),'initial_boundaries':[0,3,6,8],'stay_probability':.65,'advance_probability':.35,'candidates':candidates,'best':best,'viterbi_path':path,'viterbi_log_score':float(dp[-1,-1])}
 }
 np.savez(OUT/'mechanisms.npz',**arrays,policy_sampled_sequence_indices=sampled,policy_scores=scores,policy_q_grad=qgrad,**{'policy_grad_'+k:v for k,v in methods.items()})
 dump('arithmetic.json',arithmetic)
 print(json.dumps({'stage':'mechanisms','gumbel_exact':exact.tolist(),'policy_exact':truegrad.tolist(),'rouge':rouge,'per':arithmetic['per'],'hmm':best},ensure_ascii=False),flush=True)
 return arithmetic

def plot_translation_attention():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#f6f7fb','axes.facecolor':'white','axes.titleweight':'bold','savefig.facecolor':'#f6f7fb'})
 aa=np.load(OUT/'attention.npz')
 data=json.loads((OUT/'dataset.json').read_text(encoding='utf-8'))
 vocab=data['vocab']
 fig=plt.figure(figsize=(11,4.5),layout='constrained')
 grid=fig.add_gridspec(1,3,width_ratios=[1,1,.045])
 axes=[fig.add_subplot(grid[0,i]) for i in range(2)]
 color_axis=fig.add_subplot(grid[0,2])
 for q,i in zip(axes,[0,1]):
  src=aa['source'][i].tolist();pred=aa['predictions'][i].tolist();length=pred.index(1)+1 if 1 in pred else len(pred)
  heat=q.imshow(aa['attention'][i,:length,:len(src)],cmap='Blues',vmin=0,vmax=1,aspect='auto')
  q.set_xticks(range(len(src)),[vocab[t] for t in src],rotation=35,ha='right')
  q.set_yticks(range(length),[vocab[t] for t in pred[:length]])
  q.set_xlabel('Source A');q.set_ylabel('Generated B')
  q.set_title(f'Held-out meaning {data["split"]["test"][i]}')
 fig.colorbar(heat,cax=color_axis,ticks=np.linspace(0,1,6)).set_label('Attention weight')
 fig.suptitle('Attention from the saved final model',fontsize=16,fontweight='bold')
 filename='08-translation-attention.png'
 fig.savefig(FIG/filename,dpi=145);plt.close(fig)
 return filename

def _speech_plot_style():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#f6f7fb','axes.facecolor':'white','axes.titleweight':'bold','savefig.facecolor':'#f6f7fb'})
 return plt

def plot_speech_gradients():
 plt=_speech_plot_style()
 a=json.loads((OUT/'arithmetic.json').read_text(encoding='utf-8'))
 sp=a['speech_sampling'];pp=np.array(sp['probabilities']);ga=np.array(sp['adversarial_gradient']);gt=np.array(sp['total_gradient'])
 fig=plt.figure(figsize=(11,4.3),layout='constrained')
 grid=fig.add_gridspec(1,5,width_ratios=[1,.045,1,1,.045])
 axes=[fig.add_subplot(grid[0,i]) for i in [0,2,3]]
 pc=fig.add_subplot(grid[0,1]);gc=fig.add_subplot(grid[0,4])
 pmap=axes[0].imshow(pp,cmap='Blues',vmin=0,vmax=1,aspect='auto')
 axes[0].set_xticks(range(3),['A','B','C'])
 axes[0].set_yticks(range(6),[f'{i}' + (' *' if i in sp['selected_frames'] else '') for i in range(6)])
 axes[0].set_ylabel('Frame (* sampled)');axes[0].set_title('Full phoneme\ndistributions',fontsize=11)
 fig.colorbar(pmap,cax=pc,ticks=[0,.5,1]).set_label('Probability')
 bound=max(abs(ga).max(),abs(gt).max())
 for ax,v,title in [(axes[1],ga,'Critic gradient'),(axes[2],gt,'Critic +\nwithin-segment')]:
  gmap=ax.imshow(v,cmap='RdBu_r',vmin=-bound,vmax=bound,aspect='auto')
  ax.set_xticks(range(3),['A','B','C']);ax.set_yticks(range(6));ax.set_title(title,fontsize=11)
 fig.colorbar(gmap,cax=gc).set_label('Gradient')
 for ax in axes:ax.axhline(2.5,color='#c55',ls='--',lw=1)
 fig.suptitle('Sampling a frame preserves a path through its entire distribution',fontsize=15,fontweight='bold')
 name='09-segment-gradients.png';fig.savefig(FIG/name,dpi=145);plt.close(fig);return name

def plot_alignment_per():
 plt=_speech_plot_style()
 a=json.loads((OUT/'arithmetic.json').read_text(encoding='utf-8'))
 hh=a['hmm'];ee=np.array(hh['emissions'])
 fig=plt.figure(figsize=(11,4.3),layout='constrained')
 grid=fig.add_gridspec(1,3,width_ratios=[1,.045,1])
 left=fig.add_subplot(grid[0,0]);cax=fig.add_subplot(grid[0,1]);right=fig.add_subplot(grid[0,2])
 heat=left.imshow(ee.T,cmap='Blues',vmin=0,vmax=1,aspect='auto')
 left.plot(range(8),hh['viterbi_path'],'o-',color='#e67e45',label='Forced alignment')
 left.set_yticks(range(3),['A','B','C']);left.set_xlabel('Frame');left.legend(fontsize=9)
 for b in hh['initial_boundaries'][1:-1]:left.axvline(b-.5,color='#788',ls='--',lw=1)
 left.set_title('Fixed transcript, new boundaries',fontsize=11)
 fig.colorbar(heat,cax=cax,ticks=[0,.5,1]).set_label('Emission probability')
 right.axis('off');ops=a['per']['operations']
 cells=[['Reference']+[o[1] for o in ops],['Prediction']+[o[2] for o in ops],['Operation']+[o[0] for o in ops]]
 table=right.table(cellText=cells,loc='center',cellLoc='center');table.auto_set_font_size(False);table.set_fontsize(11);table.scale(1,1.9)
 right.text(.5,.12,'PER = (1 substitution + 1 insertion) / 4 = 50%',ha='center',transform=right.transAxes,fontsize=9)
 right.set_title('Count edits, including insertions',fontsize=11)
 fig.suptitle('The next segmentation comes from alignment to a fixed transcript',fontsize=15,fontweight='bold')
 name='10-alignment-and-per.png';fig.savefig(FIG/name,dpi=145);plt.close(fig);return name

def plots():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.patches import FancyArrowPatch
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#f6f7fb','axes.facecolor':'white','axes.titleweight':'bold','savefig.facecolor':'#f6f7fb'})
 FIG.mkdir(parents=True,exist_ok=True)
 a=json.loads((OUT/'arithmetic.json').read_text(encoding='utf-8'))
 r=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
 geo=json.loads((OUT/'geometry.json').read_text(encoding='utf-8'))
 data=json.loads((OUT/'dataset.json').read_text(encoding='utf-8'))
 palette=['#176b87','#e67e45','#7857a6','#2f8d70']
 made=[]
 def save(fig,name,title):
  fig.suptitle(title,fontsize=16,fontweight='bold');fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(FIG/(name+'.png'),dpi=145);plt.close(fig);made.append(name+'.png')
 g=a['gumbel'];x=[z['tau'] for z in g['temperatures']]
 fig,ax=plt.subplots(1,2,figsize=(10.5,4.2))
 for key,label,col in [('soft','Soft relaxation',palette[0]),('straight_through','Straight-through',palette[1])]:
  ax[0].plot(x,[z[key]['bias_norm'] for z in g['temperatures']],'o-',label=label,color=col)
  ax[1].plot(x,[z[key]['sample_gradient_std_norm'] for z in g['temperatures']],'o-',label=label,color=col)
 for q in ax:q.set_xscale('log');q.invert_xaxis();q.set_xlabel('Temperature');q.grid(alpha=.2);q.legend()
 ax[0].set_ylabel('Distance from exact discrete gradient');ax[1].set_ylabel('Norm of component standard deviations')
 save(fig,'01-gumbel-gradients','Lower temperature: estimated gradient error and sample variation')
 fig,ax=plt.subplots(1,2,figsize=(10.5,4.2));sc=a['soft_shortcut']['conditions'];xs=np.arange(len(sc));bt=np.zeros(len(sc))
 for j in range(3):
  vals=np.array([d['probabilities'][j] for d in sc]);ax[0].bar(xs,vals,bottom=bt,label=f'Word {j}',color=palette[j]);bt+=vals
 ax[0].set_xticks(xs,[str(d['tau']) for d in sc]);ax[0].set_xlabel('Temperature');ax[0].set_ylabel('Probability');ax[0].legend(loc='upper left')
 ax[1].plot(xs,[d['norm_squared'] for d in sc],'o-',color=palette[1],label='Sum of squared probabilities');ax[1].axhline(1,color='#778',ls='--',label='Any one-hot word')
 ax[1].set_xticks(xs,[str(d['tau']) for d in sc]);ax[1].set_xlabel('Temperature');ax[1].set_ylim(.2,1.05);ax[1].legend()
 save(fig,'02-soft-shortcut','The same selected word can look more like one-hot data')
 fig,ax=plt.subplots(1,2,figsize=(10.5,4.2))
 for (key,vals),col in zip(a['policy']['batch_std_norm'].items(),palette):
  ax[0].loglog([int(z) for z in vals],list(vals.values()),'o-',label=key.replace('_',' '),color=col)
 ax[0].set_xlabel('Independent samples per batch');ax[0].set_ylabel('Gradient standard deviation norm');ax[0].legend(fontsize=8);ax[0].grid(alpha=.2)
 c=a['prefix_credit'];xx=np.arange(3)
 ax[1].bar(xx-.18,c['score_differences'],width=.36,label='Score differences',color=palette[0]);ax[1].bar(xx+.18,c['dense_prefix_rewards'],width=.36,label='2D(prefix) - 1',color=palette[1]);ax[1].axhline(0,color='#778',lw=.8);ax[1].set_xticks(xx,['Token 1','Token 2','Token 3']);ax[1].legend(fontsize=9)
 save(fig,'03-policy-credit','Which reward reaches each word?')
 fig,ax=plt.subplots(1,2,figsize=(10.5,4.2))
 ax[0].set_xlim(0,1);ax[0].set_ylim(-.5,2.5);ax[0].axis('off')
 for i,(s,t) in enumerate(zip(a['cycle']['source'],a['cycle']['target'])):
  ax[0].text(.04,2-i,s,ha='left',va='center',fontsize=13);ax[0].text(.75,2-i,t,ha='left',va='center',fontsize=13)
  j=a['cycle']['forward_permutation'][i];ax[0].add_patch(FancyArrowPatch((.25,2-i),(.7,2-j),arrowstyle='->',mutation_scale=14,color=palette[i],lw=2))
 ax[0].set_title('A wrong, reversible dictionary')
 ax[1].bar(['Cycle reconstruction','Correct meaning'],[1,0],color=palette[:2]);ax[1].set_ylim(0,1.15);ax[1].set_ylabel('Fraction correct');ax[1].text(0,.5,'3 / 3',ha='center',color='white',fontsize=16);ax[1].text(1,.05,'0 / 3',ha='center',fontsize=16)
 save(fig,'04-cycle-permutation','Perfect round trips can keep a wrong dictionary')
 rr=a['rouge'];mat=np.array(rr['lcs_matrix'])
 fig,ax=plt.subplots(1,2,figsize=(11.5,4.7))
 ax[0].imshow(mat,cmap='Blues',vmin=0,vmax=3);ax[0].set_xticks(range(len(rr['candidate'])+1),['START']+rr['candidate'],rotation=40,ha='right');ax[0].set_yticks(range(len(rr['reference'])+1),['START']+rr['reference'])
 for (i,j),v in np.ndenumerate(mat):ax[0].text(j,i,str(v),ha='center',va='center',color='white' if v>=2 else '#223')
 ax[0].set_title('Longest common subsequence')
 vals=[rr[k]['f1'] for k in ['rouge1','rouge2','rougeL']]
 ax[1].bar(['ROUGE-1','ROUGE-2','ROUGE-L'],vals,color=palette[:3]);ax[1].set_ylim(0,1.1);ax[1].set_ylabel('F1, this single-sentence example')
 for i,v in enumerate(vals):ax[1].text(i,v+.03,f'{v:.3f}',ha='center')
 save(fig,'05-rouge','Keeping words and keeping their order receive different scores')
 fig,ax=plt.subplots(1,2,figsize=(10.5,4.4))
 for d,col in zip(geo['conditions'],palette):
  ax[0].plot([0]+[h['iteration'] for h in d['history']],[d['initial_correct']/d['n']]+[h['correct']/d['n'] for h in d['history']],'o-',label=f"Noise {d['noise']}",color=col,ms=3)
 ax[0].set_xlabel('Dictionary refinement');ax[0].set_ylabel('Correct dictionary fraction');ax[0].legend(fontsize=9);ax[0].grid(alpha=.2)
 gg=np.load(OUT/'geometry.npz');x=gg['x'];z=gg['z_0.04']@gg['w_0.04'].T
 _,_,vt=np.linalg.svd(np.vstack([x,z])-np.vstack([x,z]).mean(0),full_matrices=False);pc=vt[:2].T
 xp=x@pc;zp=z@pc;ax[1].scatter(xp[:,0],xp[:,1],s=15,alpha=.6,label='A',color=palette[0]);ax[1].scatter(zp[:,0],zp[:,1],s=20,marker='x',alpha=.7,label='B after alignment',color=palette[1])
 for i in range(0,128,9):
  j=gg['gold'][i];ax[1].plot([xp[i,0],zp[j,0]],[xp[i,1],zp[j,1]],color='#667',alpha=.4,lw=.7)
 ax[1].set_xlabel('Principal component 1');ax[1].set_ylabel('Principal component 2');ax[1].legend(fontsize=9)
 save(fig,'06-word-geometry','Unpaired word clouds: structure supplies the first dictionary')
 stages=['word-by-word','shared-dae-800','dae-control-1200','backtranslation-400','backtranslation-800','backtranslation-1200']
 labels=['Word\nlookup','DAE\n800','DAE\n2000','BT\n400','BT\n800','BT\n1200']
 fig,ax=plt.subplots(1,2,figsize=(12,4.4))
 for q,direction in zip(ax,['A-to-B','B-to-A']):
  exact=[r['metrics'][s][direction]['correct']/144 for s in stages];content=[r['metrics'][s][direction]['content_correct']/144 for s in stages];xx=np.arange(len(stages))
  q.bar(xx-.18,content,width=.36,color='#bad5dc',label='Content bag');q.bar(xx+.18,exact,width=.36,color=palette[0],label='Whole sequence')
  q.set_xticks(xx,labels,fontsize=8);q.set_ylim(0,1.15);q.set_title(direction);q.set_ylabel('Correct fraction / 144 held-out meanings')
  for i,v in enumerate(exact):q.text(i+.18,v+.025,str(round(v*144)),ha='center',fontsize=8)
  q.legend(fontsize=8,loc='upper left')
 save(fig,'07-translation-results','A dictionary gets the words; backtranslation learns the order')
 made.append(plot_translation_attention())
 made.append(plot_speech_gradients())
 made.append(plot_alignment_per())
 fig,ax=plt.subplots(1,2,figsize=(10.5,4.2))
 log=r['training_log']
 for branch,col in zip(['shared-dae','dae-control','backtranslation'],palette):
  rows=[q for q in log if q['branch']==branch]
  offset=0 if branch=='shared-dae' else 800
  ax[0].plot([q['step']+offset for q in rows],[q['loss'] for q in rows],label=branch,color=col)
 ax[0].set_xlabel('Updates from initial weights');ax[0].set_ylabel('Recorded training batch CE');ax[0].legend(fontsize=9);ax[0].grid(alpha=.2)
 for direction,col in zip(['A-to-B','B-to-A'],palette):
  ax[1].plot([400,800,1200],[r['metrics'][f'backtranslation-{n}'][direction]['correct'] for n in [400,800,1200]],'o-',label=direction,color=col)
 ax[1].set_xlabel('Updates in backtranslation branch');ax[1].set_ylabel('Exact held-out sequences / 144');ax[1].legend();ax[1].grid(alpha=.2)
 save(fig,'11-training-curves','More backtranslation changes the errors in both directions')
 dump('figures.json',{'figures':made,'count':len(made)})
 print(json.dumps({'figures':made}),flush=True)
if __name__=='__main__':
 mechanisms();plots()
