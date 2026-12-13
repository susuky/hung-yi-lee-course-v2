"""Small, fully recorded learned-optimizer experiments for the 2019 lecture."""
from pathlib import Path
import json, math, time, argparse, platform
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
OUT=Path('experiments/output/lstm-learned-optimizer-2019')
SEEDS=[11,29,47]
KINDS=['step','delta','gates']
HIDDEN=12
STEPS={'quadratic':20,'fewshot':10}
def savej(path,obj):
 Path(path).parent.mkdir(parents=True,exist_ok=True)
 Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def tensor(a): return torch.as_tensor(a,dtype=torch.float64)
def flat(model): return torch.cat([p.detach().reshape(-1) for p in model.parameters()]).numpy().copy()
def flatgrad(model): return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in model.parameters()]).numpy().copy()
def assign(model,v):
 with torch.no_grad():
  k=0
  for p in model.parameters(): p.copy_(tensor(v[k:k+p.numel()]).reshape(p.shape));k+=p.numel()
def preprocess(x,p=10.):
 a=x.abs(); cutoff=math.exp(-p)
 return torch.stack((torch.where(a>=cutoff,a.clamp_min(cutoff).log()/p,torch.full_like(x,-1)),torch.where(a>=cutoff,x.sign(),x*math.exp(p))),-1)
def make_tasks(family,count,seed,d=None,variant='iid'):
 r=np.random.default_rng(seed)
 if family=='quadratic':
  d=d or 10
  q=np.linalg.qr(r.normal(size=(count,d,d)))[0]
  lo,hi=(.1,10.) if variant!='hard' else (.01,30.)
  lam=np.exp(r.uniform(np.log(lo),np.log(hi),(count,d)))
  if variant=='diagonal': q=np.broadcast_to(np.eye(d),(count,d,d)).copy()
  H=np.einsum('bik,bk,bjk->bij',q,lam,q)
  center=r.normal(size=(count,d)); initial=r.normal(size=(count,d))
  return dict(H=H,center=center,initial=initial,eigenvalues=lam)
 d=d or 8
 mu=np.linspace(-.8,.8,d)
 beta=mu+r.normal(scale=.5,size=(count,d))
 sx=r.normal(size=(count,6,d)); qx=r.normal(size=(count,64,d))
 sy=np.einsum('bnd,bd->bn',sx,beta)+r.normal(scale=.1,size=(count,6))
 qy=np.einsum('bnd,bd->bn',qx,beta)+r.normal(scale=.1,size=(count,64))
 return dict(sx=sx,sy=sy,qx=qx,qy=qy,beta=beta,prior_mean=np.broadcast_to(mu,(count,d)).copy())
def as_torch(data): return {k:tensor(v) for k,v in data.items()}
def subset(data,ids): return {k:v[ids] for k,v in data.items()}
def support(family,theta,data,scale=1.):
 if family=='quadratic':
  e=theta-data['center'];g=torch.einsum('bij,bj->bi',data['H'],e)*scale
  return .5*(e*g).sum(1),g
 err=torch.einsum('bnd,bd->bn',data['sx'],theta)-data['sy']
 return .5*err.square().mean(1),torch.einsum('bnd,bn->bd',data['sx'],err)/data['sx'].shape[1]
def query(family,theta,data,scale=1.):
 if family=='quadratic': return support(family,theta,data,scale)[0]
 err=torch.einsum('bnd,bd->bn',data['qx'],theta)-data['qy']
 return .5*err.square().mean(1)
class LearnedOptimizer(nn.Module):
 def __init__(self,kind,family,seed=0,hidden=HIDDEN):
  super().__init__();self.kind=kind;self.family=family;self.hidden=hidden
  self.dimension=10 if family=='quadratic' else 8
  r=np.random.default_rng(seed+1709)
  def param(name,shape,scale=.06):
   self.register_parameter(name,nn.Parameter(tensor(r.normal(scale=scale,size=shape))))
  if kind=='step':
   maxlr=.2 if family=='quadratic' else 1.
   self.maxlr=maxlr; start=.05/maxlr
   self.logit_lr=nn.Parameter(tensor([math.log(start/(1-start))]))
  else:
   param('W1',(4+hidden,4*hidden));param('b1',(4*hidden,),0.)
   with torch.no_grad():self.b1[hidden:2*hidden]=1.
   if kind=='delta':
    param('W2',(2*hidden,4*hidden));param('b2',(4*hidden,),0.)
    with torch.no_grad():self.b2[hidden:2*hidden]=1.
    param('Wo',(hidden,1));param('bo',(1,),0.)
   else:
    param('WF',(hidden+2,1));param('WI',(hidden+2,1))
    self.bF=nn.Parameter(tensor([math.log(.995/.005)]))
    self.bI=nn.Parameter(tensor([math.log(.05/.95)]))
  if family=='fewshot': self.initial=nn.Parameter(torch.zeros(self.dimension))
 def initial_theta(self,data,override=None):
  if self.family=='quadratic': return data['initial'].clone()
  x=self.initial if override is None else tensor(override)
  return x[None,:].expand(data['sx'].shape[0],-1)
 def initial_state(self,theta):
  z=theta.new_zeros(*theta.shape,self.hidden)
  return {'h1':z,'c1':z.clone(),'h2':z.clone(),'c2':z.clone(),'fprev':torch.zeros_like(theta),'iprev':torch.zeros_like(theta)}
 def cell(self,x,h,c,W,b):
  d=torch.cat([x,h],-1)@W+b
  i,f,o,z=d.split(self.hidden,dim=-1)
  c=torch.sigmoid(f)*c+torch.sigmoid(i)*torch.tanh(z)
  return torch.sigmoid(o)*torch.tanh(c),c
 def update(self,theta,grad,loss,state):
  if self.kind=='step':
   eta=self.maxlr*torch.sigmoid(self.logit_lr)
   return theta-eta*grad,state,{'eta':eta.expand_as(theta),'forget':torch.ones_like(theta)}
  z=torch.cat([preprocess(grad),preprocess(loss[:,None].expand_as(grad))],-1)
  h,c=self.cell(z,state['h1'],state['c1'],self.W1,self.b1)
  new=dict(state,h1=h,c1=c)
  if self.kind=='delta':
   h2,c2=self.cell(h,state['h2'],state['c2'],self.W2,self.b2)
   delta=.1*(h2@self.Wo+self.bo).squeeze(-1)
   new.update(h2=h2,c2=c2)
   return theta+delta,new,{'delta':delta}
  fpre=torch.cat([h,theta[...,None],state['fprev'][...,None]],-1)@self.WF+self.bF
  ipre=torch.cat([h,theta[...,None],state['iprev'][...,None]],-1)@self.WI+self.bI
  fpre=fpre.squeeze(-1);ipre=ipre.squeeze(-1)
  f=torch.sigmoid(fpre);i=torch.sigmoid(ipre)
  new.update(fprev=fpre,iprev=ipre)
  return f*theta-i*grad,new,{'eta':i,'forget':f}
def rollout(model,data,steps,detach_inputs=True,reset_memory=False,initial_override=None,scale=1.,capture=False):
 theta=model.initial_theta(data,initial_override);state=model.initial_state(theta)
 sl=[];ql=[query(model.family,theta,data,scale)];ts=[theta];gs=[];extras=[]
 for t in range(steps):
  loss,grad=support(model.family,theta,data,scale)
  sl.append(loss);gs.append(grad)
  if reset_memory:state=model.initial_state(theta)
  gi,li=(grad.detach(),loss.detach()) if detach_inputs else (grad,loss)
  theta,state,info=model.update(theta,gi,li,state)
  ts.append(theta);ql.append(query(model.family,theta,data,scale));extras.append(info)
 objective=torch.stack(ql[1:]).mean() if model.family=='quadratic' else ql[-1].mean()
 if not capture:return objective
 result={'theta':torch.stack(ts),'query_losses':torch.stack(ql),'support_losses':torch.stack(sl),'gradients':torch.stack(gs)}
 for k in extras[0]:result[k]=torch.stack([a[k] for a in extras])
 result['final_h1']=state['h1'];result['final_c1']=state['c1']
 return objective,result
def np_trace(trace): return {k:v.detach().numpy() for k,v in trace.items()}
def prepare_data(out,outer=600,batch=4,seeds=SEEDS):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 for family in STEPS:
  for seed in seeds:
   dest=out/f'data-{family}-s{seed}.npz'
   if not dest.exists():
    d=make_tasks(family,outer*batch,seed*100+1)
    np.savez_compressed(dest,**d)
  for split,n,s in [('validation',64,84001),('test',128,84002)]:
   dest=out/f'data-{family}-{split}.npz'
   if not dest.exists():np.savez_compressed(dest,**make_tasks(family,n,s))
 for name,d,var,seed in [('dimension20',20,'iid',84003),('hard',10,'hard',84004),('diagonal',10,'diagonal',84005)]:
  dest=out/f'data-quadratic-{name}.npz'
  if not dest.exists():np.savez_compressed(dest,**make_tasks('quadratic',64,seed,d,var))
def load_np(path):return dict(np.load(path))
def train_one(out,kind,family,seed,outer=600,batch=4,lr=.003):
 out=Path(out);name=f'{family}-{kind}-s{seed}';dest=out/(name+'.npz')
 if dest.exists():
  print(json.dumps({'status':'reuse_completed','model':name}),flush=True);return
 started=time.perf_counter()
 train=as_torch(load_np(out/f'data-{family}-s{seed}.npz'));val=as_torch(load_np(out/f'data-{family}-validation.npz'))
 model=LearnedOptimizer(kind,family,seed);params=list(model.parameters())
 initial=flat(model);optimizer=torch.optim.Adam(params,lr=lr,betas=(.9,.999),eps=1e-8)
 checkpoints=[initial];epochs=[0];dev=[]
 with torch.no_grad():
  _,tr=rollout(model,val,STEPS[family],capture=True);dev.append(float(tr['query_losses'][-1].mean()))
 wb=[];gradrows=[];lossrows=[];norms=[];first={}
 for it in range(outer):
  d=subset(train,slice(it*batch,(it+1)*batch))
  optimizer.zero_grad(set_to_none=True);wb.append(flat(model))
  loss,trace=rollout(model,d,STEPS[family],capture=True)
  loss.backward();raw=flatgrad(model);norm=float(np.linalg.norm(raw))
  torch.nn.utils.clip_grad_norm_(params,1.)
  gradrows.append(raw);lossrows.append(float(loss.detach()));norms.append(norm)
  if it==0:
   first.update({'first_'+k:v for k,v in np_trace(trace).items()})
   first['first_grad_clipped']=flatgrad(model)
  optimizer.step()
  if it==0:
   first['first_weights_after']=flat(model)
   first['first_m']=torch.cat([optimizer.state[p]['exp_avg'].reshape(-1) for p in params]).numpy().copy()
   first['first_v']=torch.cat([optimizer.state[p]['exp_avg_sq'].reshape(-1) for p in params]).numpy().copy()
  if (it+1)%100==0 or it+1==outer:
   checkpoints.append(flat(model));epochs.append(it+1)
   with torch.no_grad():
    _,tracev=rollout(model,val,STEPS[family],capture=True);dev.append(float(tracev['query_losses'][-1].mean()))
   print(json.dumps({'model':name,'outer':it+1,'loss':lossrows[-1],'validation_final':dev[-1],'seconds':round(time.perf_counter()-started,1)}),flush=True)
 final=flat(model);selected=int(np.argmin(dev));assign(model,checkpoints[selected])
 test=as_torch(load_np(out/f'data-{family}-test.npz'))
 with torch.no_grad():
  _,ts=rollout(model,test,STEPS[family],capture=True);_,vs=rollout(model,val,STEPS[family],capture=True)
 arrays={'initial_weights':initial,'weights_before':np.array(wb),'outer_raw_grads':np.array(gradrows),'outer_losses':np.array(lossrows),'outer_grad_norms':np.array(norms),'checkpoint_weights':np.array(checkpoints),'checkpoint_steps':np.array(epochs),'validation_final_losses':np.array(dev),'selected_index':np.array(selected),'selected_weights':np.array(checkpoints[selected]),'final_weights':final,
 'final_m':torch.cat([optimizer.state[p]['exp_avg'].reshape(-1) for p in params]).numpy().copy(),'final_v':torch.cat([optimizer.state[p]['exp_avg_sq'].reshape(-1) for p in params]).numpy().copy(),**first,
 **{'test_'+k:v for k,v in np_trace(ts).items()},**{'validation_'+k:v for k,v in np_trace(vs).items()}}
 np.savez_compressed(dest,**arrays)
 meta={'name':name,'kind':kind,'family':family,'seed':seed,'hidden':HIDDEN,'parameter_count':len(initial),'parameter_layout':[{'name':n,'shape':list(p.shape),'count':p.numel()} for n,p in model.named_parameters()],'outer_updates':outer,'tasks_per_outer':batch,'inner_steps_per_task':STEPS[family],'train_tasks':outer*batch,'outer_objective':'mean post-update support loss over all steps' if family=='quadratic' else 'mean query loss at final step','selected_outer_step':epochs[selected],'selected_validation':dev[selected],'test_final_mean':float(ts['query_losses'][-1].mean()),'test_final_std':float(ts['query_losses'][-1].std(unbiased=True)),'optimizer':'Adam','learning_rate':lr,'betas':[.9,.999],'epsilon':1e-8,'gradient_clip_norm':1.,'detach_gradient_and_loss_inputs':True,'dtype':'float64','runtime_seconds':time.perf_counter()-started,'npz':dest.as_posix()}
 savej(out/(name+'.json'),meta)
 print(json.dumps({'status':'completed',**meta}),flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',default=str(OUT));ap.add_argument('--outer',type=int,default=600);ap.add_argument('--batch',type=int,default=4);ap.add_argument('--seeds',nargs='+',type=int,default=SEEDS);ap.add_argument('--kinds',nargs='+',default=KINDS);ap.add_argument('--families',nargs='+',default=list(STEPS));a=ap.parse_args()
 out=Path(a.out);prepare_data(out,a.outer,a.batch,a.seeds)
 spec={'families':a.families,'seeds':a.seeds,'kinds':a.kinds,'outer_updates_per_model':a.outer,'task_batch':a.batch,'steps':STEPS,'torch_version':torch.__version__,'numpy_version':np.__version__,'python':platform.python_version(),'device':'cpu','threads':1,'dtype':'float64','new_training':True}
 savej(out/'spec.json',spec)
 for family in a.families:
  for seed in a.seeds:
   for kind in a.kinds:train_one(out,kind,family,seed,a.outer,a.batch)
 records=[json.loads(p.read_text(encoding='utf8')) for p in out.glob('*-s*.json')]
 savej(out/'training-summary.json',{'models':records,'outer_updates':sum(j['outer_updates'] for j in records),'task_inner_updates':sum(j['outer_updates']*j['tasks_per_outer']*j['inner_steps_per_task'] for j in records),'count':len(records),'complete':True})
if __name__=='__main__':main()
