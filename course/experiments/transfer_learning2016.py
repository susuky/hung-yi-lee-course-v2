"""Transfer learning mechanisms on one fixed 2-D shift and unseen attribute combinations.

Run with Python + numpy + torch. Every optimizer update, final weight, prediction,
data split and minibatch plan is saved. The notebook calls the same functions.
"""
from pathlib import Path
import copy, json, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/transfer-learning-2016'
SEED=20261114
DTYPE=torch.float64
CONFIG={
 'seed':SEED,'dtype':'float64','device':'cpu','threads':2,
 'gaussian_sigma':0.7,'target_shift':[0.0,4.0],
 'source_train':1024,'source_dev':256,'source_test':1024,
 'target_unlabelled':1024,'target_support':16,'target_test':2048,
 'source_updates':1000,'adaptation_updates':600,'dann_updates':1000,
 'ae_updates':800,'zero_shot_updates':700,'probe_updates':300,
 'batch_size':128,'source_lr':0.01,'adaptation_lr':0.01,'dann_lr':0.01,
 'anchor_betas':[0.02,0.2],'distillation_alpha':0.5,
 'dann_lambda':'2/(1+exp(-10*p))-1, p=step/1000',
 'selection':'All fixed final-step models are reported. No target-test model selection.',
 'source_model':'Linear(2,1) -> Linear(1,1), binary cross-entropy logits',
 'domain_head':'Linear(1,16) -> Tanh -> Linear(16,1)',
 'target_labels_in_dann':False,
 'zero_shot_seen':[0,1,2,3,4,5],'zero_shot_unseen':[6,7],
 'zero_shot_input_dim':32,'zero_shot_noise_sigma':0.5,
 'zero_shot_train_per_seen':128,'zero_shot_test_per_class':128,
}
def js(x):
 if isinstance(x,dict): return {str(k):js(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)): return [js(v) for v in x]
 if isinstance(x,(np.ndarray,torch.Tensor)): return x.detach().cpu().tolist() if isinstance(x,torch.Tensor) else x.tolist()
 if isinstance(x,np.generic): return x.item()
 return x
def savej(name,obj):
 OUT.mkdir(parents=True,exist_ok=True)
 (OUT/name).write_text(json.dumps(js(obj),ensure_ascii=False,indent=2),encoding='utf-8')
def t(x): return torch.as_tensor(x,dtype=DTYPE)
def state(m): return {k:v.detach().clone() for k,v in m.state_dict().items()}
def weights(name,m):
 torch.save(state(m),OUT/(name+'-weights.pt'))
 savej(name+'-weights.json',state(m))
def setup():
 torch.set_num_threads(2); torch.set_default_dtype(DTYPE); torch.manual_seed(SEED)
 OUT.mkdir(parents=True,exist_ok=True); savej('config.json',CONFIG)
 rng=np.random.default_rng(SEED)
 def sample(n,shift):
  y=np.tile([0,1],n//2); rng.shuffle(y)
  x=np.repeat((2*y-1)[:,None],2,axis=1)+rng.normal(0,0.7,(n,2))+np.array(shift)
  return x.astype(np.float64),y.astype(np.float64)
 data={}
 for name,n,shift in [('source_train',1024,[0,0]),('source_dev',256,[0,0]),('source_test',1024,[0,0]),('target_unlabelled',1024,[0,4]),('target_support',16,[0,4]),('target_test',2048,[0,4])]:
  x,y=sample(n,shift); data[name+'_x']=x; data[name+'_y']=y
 u=rng.uniform(-3,3,2048)
 data['ae_source_x']=np.column_stack([u,u])+rng.normal(0,.7,(2048,2))
 v=rng.uniform(-3,3,256)
 data['ae_source_dev_x']=np.column_stack([v,v])+rng.normal(0,.7,(256,2))
 attrs=np.array([[a,b,c] for a in [-1,1] for b in [-1,1] for c in [-1,1]],dtype=np.float64)
 A=rng.normal(0,1/math.sqrt(3),(32,3))
 data['zsl_attributes']=attrs; data['zsl_A']=A
 for name,classes,n in [('train',range(6),128),('dev',range(6),32),('test',range(8),128)]:
  y=np.repeat(list(classes),n); rng.shuffle(y)
  data['zsl_'+name+'_x']=attrs[y]@A.T+rng.normal(0,.5,(len(y),32)); data['zsl_'+name+'_y']=y
 plans={}
 for name,steps,n in [('source',1000,1024),('adapt_source',600,1024),('dann_source',1000,1024),('dann_target',1000,1024),('ae',800,2048),('zsl',700,768),('probe_source',300,1024),('probe_target',300,1024)]:
  plans[name]=rng.integers(n,size=(steps,128))
 np.savez_compressed(OUT/'data.npz',**data); np.savez_compressed(OUT/'batch-plans.npz',**plans)
 gx,gy=np.meshgrid(np.linspace(-3.5,3.5,141),np.linspace(-3.5,7.5,181))
 data['grid']=np.column_stack([gx.ravel(),gy.ravel()])
 np.savez_compressed(OUT/'grid.npz',x=data['grid'],shape=[181,141])
 return data,plans

class Model(nn.Module):
 def __init__(self):
  super().__init__(); self.feature=nn.Linear(2,1); self.head=nn.Linear(1,1)
  with torch.no_grad():
   self.feature.weight.copy_(t([[.5,.5]])); self.feature.bias.zero_()
   self.head.weight.fill_(1); self.head.bias.zero_()
 def forward(self,x): return self.head(self.feature(x)).squeeze(-1)

class Multi(nn.Module):
 def __init__(self,base):
  super().__init__(); self.feature=copy.deepcopy(base.feature); self.source_head=copy.deepcopy(base.head); self.head=copy.deepcopy(base.head)
 def forward(self,x): return self.head(self.feature(x)).squeeze(-1)
 def source(self,x): return self.source_head(self.feature(x)).squeeze(-1)

class Progressive(nn.Module):
 def __init__(self,base):
  super().__init__(); self.old=copy.deepcopy(base); self.new=Model(); self.lateral=nn.Parameter(torch.zeros(1))
  for p in self.old.parameters(): p.requires_grad_(False)
 def feature(self,x): return self.new.feature(x)
 def forward(self,x):
  return self.new(x)+self.lateral*self.old.feature(x).squeeze(-1)
 def source(self,x): return self.old(x)

class Reverse(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,lam): ctx.lam=lam; return x.view_as(x)
 @staticmethod
 def backward(ctx,g): return -ctx.lam*g,None

class Domain(nn.Module):
 def __init__(self):
  super().__init__(); self.net=nn.Sequential(nn.Linear(1,16),nn.Tanh(),nn.Linear(16,1))
 def forward(self,z): return self.net(z).squeeze(-1)

def train_source(data,plans):
 m=Model(); weights('initial',m); opt=torch.optim.Adam(m.parameters(),lr=.01); hist=[]
 x,y=t(data['source_train_x']),t(data['source_train_y'])
 for i,idx in enumerate(plans['source'],1):
  opt.zero_grad(); loss=F.binary_cross_entropy_with_logits(m(x[idx]),y[idx]); loss.backward(); opt.step()
  if i==1 or i%25==0: hist.append({'step':i,'train_bce':float(loss.detach())})
 weights('source-only',m); savej('source-training.json',hist)
 return m,hist

def train_adaptations(base,data,plans):
 models={}; histories={}
 x,y=t(data['target_support_x']),t(data['target_support_y'])
 sx,sy=t(data['source_train_x']),t(data['source_train_y'])
 with torch.no_grad(): teacher=torch.sigmoid(base(x))
 for name in ['target-only','head-only','full-finetune','anchor-0p02','anchor-0p2','output-distill','multitask','progressive']:
  if name=='target-only': m=Model()
  elif name=='multitask': m=Multi(base)
  elif name=='progressive': m=Progressive(base)
  else: m=copy.deepcopy(base)
  if name=='head-only':
   for p in m.feature.parameters(): p.requires_grad_(False)
  weights(name+'-initial',m)
  opt=torch.optim.Adam([p for p in m.parameters() if p.requires_grad],lr=.01)
  anchor=state(base); hist=[]
  for i in range(600):
   opt.zero_grad(); logits=m(x); target_bce=F.binary_cross_entropy_with_logits(logits,y); loss=target_bce
   aux=torch.tensor(0.)
   if name.startswith('anchor'):
    beta=.02 if name=='anchor-0p02' else .2
    aux=beta/2*sum(((v-anchor[k])**2).sum() for k,v in m.named_parameters()); loss=loss+aux
   elif name=='output-distill':
    aux=.5*F.binary_cross_entropy_with_logits(logits,teacher); loss=loss+aux
   elif name=='multitask':
    idx=plans['adapt_source'][i]; aux=F.binary_cross_entropy_with_logits(m.source(sx[idx]),sy[idx]); loss=.5*loss+.5*aux
   loss.backward(); opt.step()
   if i==0 or (i+1)%25==0: hist.append({'step':i+1,'loss':float(loss.detach()),'target_support_bce':float(target_bce.detach()),'auxiliary':float(aux.detach())})
  weights(name,m); models[name]=m; histories[name]=hist
  print(name,'trained',flush=True)
 savej('adaptation-training.json',histories)
 return models,histories

def train_dann(base,data,plans):
 sx,sy=t(data['source_train_x']),t(data['source_train_y']); tx=t(data['target_unlabelled_x'])
 torch.manual_seed(SEED+42); initial=Domain(); weights('domain-initial',initial)
 models={}; domains={}; histories={}
 for name in ['source-continued','dann']:
  m=copy.deepcopy(base); d=copy.deepcopy(initial); hist=[]
  opt=torch.optim.Adam(list(m.parameters())+list(d.parameters()),lr=.01)
  for i,(si,ti) in enumerate(zip(plans['dann_source'],plans['dann_target']),1):
   lam=2/(1+math.exp(-10*i/1000))-1 if name=='dann' else 0.
   opt.zero_grad(); xs,xt=sx[si],tx[ti]
   z=m.feature(torch.cat([xs,xt])); yy=torch.cat([torch.zeros(128),torch.ones(128)])
   ly=F.binary_cross_entropy_with_logits(m(xs),sy[si]); ld=F.binary_cross_entropy_with_logits(d(Reverse.apply(z,lam)),yy)
   loss=ly+ld; loss.backward(); opt.step()
   if i==1 or i%25==0: hist.append({'step':i,'lambda':lam,'source_bce':float(ly.detach()),'domain_bce':float(ld.detach())})
  weights(name,m); weights(name+'-domain',d); models[name]=m; domains[name]=d; histories[name]=hist
  print(name,'trained',flush=True)
 savej('dann-training.json',histories)
 return models,domains,histories

def train_selftaught(data,plans):
 torch.manual_seed(SEED+43); enc=nn.Linear(2,1); dec=nn.Linear(1,2); ae=nn.Sequential(enc,dec); weights('autoencoder-initial',ae)
 x=t(data['ae_source_x']); opt=torch.optim.Adam(ae.parameters(),lr=.01); hist=[]
 for i,idx in enumerate(plans['ae'],1):
  opt.zero_grad(); loss=F.mse_loss(ae(x[idx]),x[idx]); loss.backward(); opt.step()
  if i==1 or i%25==0: hist.append({'step':i,'mse':float(loss.detach())})
 weights('autoencoder',ae); savej('autoencoder-training.json',hist)
 m=Model(); m.feature=copy.deepcopy(enc)
 for p in m.feature.parameters(): p.requires_grad_(False)
 weights('self-taught-initial',m); opt=torch.optim.Adam(m.head.parameters(),lr=.01); hx=[]
 x,y=t(data['target_support_x']),t(data['target_support_y'])
 for i in range(600):
  opt.zero_grad(); loss=F.binary_cross_entropy_with_logits(m(x),y); loss.backward(); opt.step()
  if i==0 or (i+1)%25==0: hx.append({'step':i+1,'target_support_bce':float(loss.detach())})
 weights('self-taught',m); savej('self-taught-training.json',hx)
 with torch.no_grad(): np.savez_compressed(OUT/'autoencoder-forward.npz',train_reconstruction=ae(t(data['ae_source_x'])).numpy(),dev_reconstruction=ae(t(data['ae_source_dev_x'])).numpy())
 return m,ae,{'autoencoder':hist,'self-taught':hx}

def evaluate(models,data,verbose=True):
 allresults={}
 for name,m in models.items():
  arrays={}; result={'parameters':sum(p.numel() for p in m.parameters()),'trained_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad)}
  with torch.no_grad():
   for split in ['source_train','source_dev','source_test','target_support','target_unlabelled','target_test']:
    x=t(data[split+'_x']); y=t(data[split+'_y']); z=m(x); pred=(z>=0).to(DTYPE)
    arrays[split+'_logits']=z.numpy(); arrays[split+'_probabilities']=torch.sigmoid(z).numpy(); arrays[split+'_features']=m.feature(x).numpy()
    result[split]={'accuracy':float((pred==y).double().mean()),'correct':int((pred==y).sum()),'n':len(y),'bce':float(F.binary_cross_entropy_with_logits(z,y))}
   arrays['grid_logits']=m(t(data['grid'])).numpy()
   if hasattr(m,'source'):
    z=m.source(t(data['source_test_x'])); arrays['old_source_logits']=z.numpy()
    result['old_source']={'accuracy':float(((z>=0).double()==t(data['source_test_y'])).double().mean())}
  np.savez_compressed(OUT/(name+'-forward.npz'),**arrays); allresults[name]=result
  if verbose: print(name,round(result.get('old_source',result['source_test'])['accuracy'],4),round(result['target_test']['accuracy'],4),flush=True)
 savej('classification-results.json',allresults)
 return allresults

def audit_domains(models,domains,data,plans):
 probes={}; results={}
 for name in ['source-only','source-continued','dann','head-only','full-finetune','multitask','self-taught']:
  m=models[name]; torch.manual_seed(SEED+44); probe=Domain(); weights(name+'-probe-initial',probe)
  with torch.no_grad(): zs=m.feature(t(data['source_train_x'])).detach(); zt=m.feature(t(data['target_unlabelled_x'])).detach()
  opt=torch.optim.Adam(probe.parameters(),lr=.03); hist=[]
  for i,(si,ti) in enumerate(zip(plans['probe_source'],plans['probe_target']),1):
   opt.zero_grad(); logits=probe(torch.cat([zs[si],zt[ti]])); labels=torch.cat([torch.zeros(128),torch.ones(128)])
   loss=F.binary_cross_entropy_with_logits(logits,labels); loss.backward(); opt.step()
   if i==1 or i%25==0: hist.append({'step':i,'bce':float(loss.detach())})
  arrays={}; rec={'history':hist}
  with torch.no_grad():
   for split,label in [('source_test',0),('target_test',1)]:
    zz=m.feature(t(data[split+'_x'])); logits=probe(zz); arrays[split+'_logits']=logits.numpy()
    rec[split+'_accuracy']=float(((logits>=0).double()==label).double().mean())
   rec['balanced_accuracy']=(rec['source_test_accuracy']+rec['target_test_accuracy'])/2
   if name in domains:
    scores=[]
    for split,label in [('source_test',0),('target_test',1)]:
     lg=domains[name](m.feature(t(data[split+'_x']))); arrays['training_domain_'+split+'_logits']=lg.numpy()
     scores.append(float(((lg>=0).double()==label).double().mean()))
    rec['training_domain_balanced_accuracy']=sum(scores)/2
  weights(name+'-probe',probe); np.savez_compressed(OUT/(name+'-domain-probe.npz'),**arrays); results[name]=rec; probes[name]=probe
 savej('domain-probes.json',results); return probes,results

def train_zero_shot(data,plans):
 torch.manual_seed(SEED+45); m=nn.Linear(32,3); weights('zero-shot-initial',m)
 x=t(data['zsl_train_x']); attrs=t(data['zsl_attributes']); y=torch.as_tensor(data['zsl_train_y'],dtype=torch.long)
 opt=torch.optim.Adam(m.parameters(),lr=.01); hist=[]
 for i,idx in enumerate(plans['zsl'],1):
  opt.zero_grad(); loss=F.mse_loss(m(x[idx]),attrs[y[idx]]); loss.backward(); opt.step()
  if i==1 or i%25==0: hist.append({'step':i,'mse':float(loss.detach())})
 weights('zero-shot',m); savej('zero-shot-training.json',hist)
 arrays={}; results={}
 with torch.no_grad():
  for split in ['train','dev','test']:
   pred=m(t(data['zsl_'+split+'_x'])); distances=((pred[:,None,:]-attrs[None,:,:])**2).sum(-1); labels=data['zsl_'+split+'_y']
   nearest=distances.argmin(-1).numpy(); arrays[split+'_embeddings']=pred.numpy(); arrays[split+'_distances']=distances.numpy(); arrays[split+'_predictions']=nearest
   results[split]={'generalized_accuracy':float(np.mean(nearest==labels)),'mse':float(F.mse_loss(pred,attrs[labels]))}
  labels=data['zsl_test_y']; novel=labels>=6; nearest=arrays['test_distances'][novel,6:].argmin(-1)+6
  arrays['unseen_only_predictions']=nearest
  results['unseen_only']={'correct':int((nearest==labels[novel]).sum()),'n':int(novel.sum()),'accuracy':float(np.mean(nearest==labels[novel]))}
  results['generalized_unseen']={'correct':int((arrays['test_predictions'][novel]==labels[novel]).sum()),'n':int(novel.sum()),'accuracy':float(np.mean(arrays['test_predictions'][novel]==labels[novel]))}
  results['generalized_seen']={'correct':int((arrays['test_predictions'][~novel]==labels[~novel]).sum()),'n':int((~novel).sum()),'accuracy':float(np.mean(arrays['test_predictions'][~novel]==labels[~novel]))}
 np.savez_compressed(OUT/'zero-shot-forward.npz',**arrays); savej('zero-shot-results.json',results)
 return m,hist,results

def mechanisms():
 xs=t([[-1,-1],[1,1]]); xt=t([[-1,3],[1,5]]); ys=t([0,1]); xd=torch.cat([xs,xt]); yd=t([0,0,1,1]); lam=.7
 m=Model(); d=nn.Linear(1,1)
 with torch.no_grad():
  m.feature.weight.copy_(t([[.4,.6]])); m.feature.bias.fill_(.1); m.head.weight.fill_(.9); m.head.bias.fill_(-.2)
  d.weight.fill_(-.5); d.bias.fill_(.3)
 initial={'model':state(m),'domain':state(d)}
 ly=F.binary_cross_entropy_with_logits(m(xs),ys); ld=F.binary_cross_entropy_with_logits(d(m.feature(xd)).squeeze(-1),yd)
 fy=torch.autograd.grad(ly,list(m.feature.parameters()),retain_graph=True)
 fd=torch.autograd.grad(ld,list(m.feature.parameters()),retain_graph=True)
 normal_head=torch.autograd.grad(ly,list(m.head.parameters()),retain_graph=True)
 normal_domain=torch.autograd.grad(ld,list(d.parameters()),retain_graph=True)
 m.zero_grad(); d.zero_grad()
 gy=F.binary_cross_entropy_with_logits(m(xs),ys)
 gd=F.binary_cross_entropy_with_logits(d(Reverse.apply(m.feature(xd),lam)).squeeze(-1),yd)
 (gy+gd).backward(); combined={'model':{k:p.grad.detach().clone() for k,p in m.named_parameters()},'domain':{k:p.grad.detach().clone() for k,p in d.named_parameters()}}
 forward={'source_logits':m(xs).detach(),'features':m.feature(xd).detach(),'domain_logits':d(m.feature(xd)).detach().squeeze(-1)}
 with torch.no_grad():
  for p in list(m.parameters())+list(d.parameters()): p-=.05*p.grad
 after={'model':state(m),'domain':state(d)}
 attrs=np.array([[1,0],[0,1],[-1,0]],float); posterior=np.array([.5,.3,.2]); direction=(posterior[:2,None]*attrs[:2]).sum(0)/posterior[:2].sum(); candidate=np.array([1,1],float)/math.sqrt(2)
 gaps=np.array([-.2,0,.2,.3,.5]); margin=.3; ranking=np.maximum(0,margin-gaps)
 score=np.array([[.8,.55,.2],[.15,.6,.5],[.4,.25,.7]])
 hard=score.copy(); np.fill_diagonal(hard,-np.inf); maxwrong=hard.max(1); hinge=np.maximum(0,.3-np.diag(score)+maxwrong)
 theta=np.array([0.,0.]); a=np.array([2.,1.]); b=np.array([-2.,1.]); ga=theta-a; gb=theta-b; weighted=.7*ga+.3*gb
 result={
  'grl':{'lambda':lam,'learning_rate':.05,'source_x':xs,'target_x':xt,'source_y':ys,'domain_y':yd,'initial':initial,'source_loss':ly.detach(),'domain_loss':ld.detach(),'feature_label_gradient':fy,'feature_domain_gradient':fd,'label_head_gradient':normal_head,'domain_head_gradient':normal_domain,'combined':combined,'forward':forward,'after_step':after},
  'anchoring':{'theta':.8,'theta0':1.2,'beta':.2,'anchor_loss':.2/2*(.8-1.2)**2,'anchor_gradient':.2*(.8-1.2),'zero_weight_decay_gradient':.2*.8},
  'multitask':{'theta':theta,'task_a_optimum':a,'task_b_optimum':b,'gradient_a':ga,'gradient_b':gb,'dot':ga@gb,'weights':[.7,.3],'combined_gradient':weighted,'after_step':theta-.1*weighted},
  'collapse':{'features':[0,0,0,0],'balanced_class_accuracy':.5,'balanced_domain_accuracy':.5,'both_free_embedding_sse':0.,'zero_scores_ranking_loss':.3},
  'label_swap':{'source_x':[-1,1],'source_y':[0,1],'target_x':[-1,1],'target_y':[1,0],'prediction':[0,1],'source_accuracy':1.,'target_accuracy':0.,'domain_balanced_accuracy':.5},
  'ranking':{'margin':margin,'gaps':gaps,'losses':ranking,'score_matrix':score,'max_wrong_scores':maxwrong,'hinge':hinge,'zero_loss_condition':'correct_score - maximum_wrong_score >= margin'},
  'conse':{'class_names':['lion','tiger','wolf'],'posterior':posterior,'seen_vectors':attrs,'T':2,'Z':posterior[:2].sum(),'top2_weights':posterior[:2]/posterior[:2].sum(),'embedding':direction,'unseen_liger_vector':candidate,'cosine_liger':float(direction@candidate/(np.linalg.norm(direction)*np.linalg.norm(candidate))),'top1_cosine_liger':float(attrs[0]@candidate)},
  'paper_tables':{'huang_chinese_hours':[3,9,36,139],'huang_chinese_baseline_cer':[45.1,40.3,31.7,29.0],'huang_chinese_transfer_cer':[35.6,33.9,28.4,26.6],'huang_english_hours':[3,9,36],'huang_english_baseline_wer':[38.9,30.9,23.0],'huang_english_head_wer':[28.0,25.3,22.4],'huang_english_all_wer':[33.4,28.9,21.6],'dann_mnist_m_accuracy':[52.25,76.66,95.96],'dann_mnist_m_gain_pp':76.66-52.25}
 }
 savej('mechanisms.json',result); return js(result)

def run_all():
 start=time.perf_counter(); data,plans=setup(); base,sh=train_source(data,plans)
 models={'source-only':base}; adapted,ah=train_adaptations(base,data,plans); models.update(adapted)
 dm,domains,dh=train_dann(base,data,plans); models.update(dm)
 st,ae,sth=train_selftaught(data,plans); models['self-taught']=st
 results=evaluate(models,data); probes,pr=audit_domains(models,domains,data,plans)
 zsl,zh,zr=train_zero_shot(data,plans); mech=mechanisms()
 agreement=np.max(np.abs(np.load(OUT/'source-only-forward.npz')['source_test_logits']-np.load(OUT/'progressive-forward.npz')['old_source_logits']))
 rec={'classification':results,'domain_probes':pr,'zero_shot':zr,'progressive_old_max_logit_difference':float(agreement),'seconds':time.perf_counter()-start,'updates':{'source':1000,'adaptation':8*600,'dann_and_control':2*1000,'autoencoder_and_head':800+600,'domain_probes':7*300,'zero_shot':700}}
 savej('results.json',rec); print(json.dumps({'seconds':rec['seconds'],'updates':rec['updates'],'old_max_difference':agreement,'zero_shot':zr}),flush=True)
 return rec
if __name__=='__main__': run_all()
