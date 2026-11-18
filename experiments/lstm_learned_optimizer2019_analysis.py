"""Evaluate fixed learned optimizers; no training."""
from pathlib import Path
import json,math
import numpy as np
import torch
from lstm_learned_optimizer2019 import *
GRID=[.001,.003,.01,.03,.05,.1,.15,.2,.3,.5,1.]
def fixed_run(family,data,kind,lr,steps,initial=None,scale=1.):
 if family=='quadratic':theta=data['initial'].clone()
 else:theta=torch.zeros(data['sx'].shape[0],data['sx'].shape[-1]) if initial is None else tensor(initial)[None,:].expand(data['sx'].shape[0],-1).clone()
 m=torch.zeros_like(theta);v=m.clone();theta_trace=[theta];losses=[query(family,theta,data,scale)]
 for t in range(1,steps+1):
  _,g=support(family,theta,data,scale)
  if kind=='sgd':delta=-lr*g
  elif kind=='momentum':
   m=.9*m+g;delta=-lr*m
  else:
   m=.9*m+.1*g;v=.999*v+.001*g*g
   delta=-lr*(m/(1-.9**t))/((v/(1-.999**t)).sqrt()+1e-8)
  theta=theta+delta;theta_trace.append(theta);losses.append(query(family,theta,data,scale))
 return {'theta':torch.stack(theta_trace).numpy(),'query_losses':torch.stack(losses).numpy()}
def loaded(out,family,kind,seed):
 name=f'{family}-{kind}-s{seed}';a=load_np(Path(out)/(name+'.npz'))
 model=LearnedOptimizer(kind,family,seed);assign(model,a['selected_weights']);return model,a
def task_summary(losses,step):
 v=losses[step]
 spread_scale=max(float(np.max(np.abs(v))),1e-300)
 return {'step':step,'mean':float(v.mean()),'median':float(np.median(v)),'min':float(v.min()),'max':float(v.max()),'std_across_tasks':float((v/spread_scale).std(ddof=1)*spread_scale),'fraction_above_initial':float(np.mean(v>losses[0])),'fraction_above_million':float(np.mean(v>1e6))}
def evaluate(out=OUT,seeds=SEEDS):
 out=Path(out);records=[];tuning=[];initials={}
 for family in STEPS:
  val=as_torch(load_np(out/f'data-{family}-validation.npz'));test=as_torch(load_np(out/f'data-{family}-test.npz'))
  horizon=100 if family=='quadratic' else 50
  for seed in seeds:
   stepmodel,_=loaded(out,family,'step',seed)
   if family=='fewshot':initials[seed]=stepmodel.initial.detach().numpy()
   for kind in KINDS:
    model,a=loaded(out,family,kind,seed)
    arrays={}
    with torch.no_grad():
     for mode,reset,override in [('ordinary',False,None),('reset-memory',True,None),('common-initial',False,initials.get(seed))]:
      _,trace=rollout(model,test,horizon,reset_memory=reset,initial_override=override,capture=True)
      tr=np_trace(trace)
      arrays.update({mode+'_'+k:v for k,v in tr.items()})
      rec={'name':f'{family}-{kind}-s{seed}','family':family,'kind':kind,'seed':seed,'mode':mode,'summaries':[task_summary(tr['query_losses'],s) for s in ([20,40,100] if family=='quadratic' else [10,20,50])]}
      records.append(rec)
     if family=='quadratic':
      for variant,scale in [('dimension20',1.),('hard',1.),('diagonal',1.),('scale0.1',.1),('scale10',10.)]:
       dd=test if variant.startswith('scale') else as_torch(load_np(out/f'data-quadratic-{variant}.npz'))
       _,trace=rollout(model,dd,60,scale=scale,capture=True);tr=np_trace(trace)
       arrays.update({variant+'_'+k:v for k,v in tr.items()})
       records.append({'name':f'{family}-{kind}-s{seed}','family':family,'kind':kind,'seed':seed,'mode':variant,'summaries':[task_summary(tr['query_losses'],s) for s in [20,60]]})
    np.savez_compressed(out/f'eval-{family}-{kind}-s{seed}.npz',**arrays)
  # Zero-initial baselines; quadratic initial always comes from each task.
  baseline_initials=[('zero',None)]
  if family=='fewshot':baseline_initials += [('step-init-s'+str(s),initials[s]) for s in seeds]
  for ini_name,ini in baseline_initials:
   for method in ['sgd','momentum','adam']:
    vals=[]
    for lr in GRID:
     curve=fixed_run(family,val,method,lr,STEPS[family],ini)['query_losses']
     vals.append(float(curve[-1].mean()))
    chosen=int(np.argmin(vals));lr=GRID[chosen]
    tuning.append({'family':family,'kind':method,'initial':ini_name,'learning_rates':GRID,'validation_losses':vals,'selected_index':chosen,'selected_learning_rate':lr})
    arrays=fixed_run(family,test,method,lr,horizon,ini)
    records.append({'name':f'{family}-{method}-{ini_name}','family':family,'kind':method,'initial':ini_name,'mode':'baseline','learning_rate':lr,'summaries':[task_summary(arrays['query_losses'],s) for s in ([20,40,100] if family=='quadratic' else [10,20,50])]})
    if family=='quadratic':
     for variant,scale in [('dimension20',1.),('hard',1.),('diagonal',1.),('scale0.1',.1),('scale10',10.)]:
      dd=test if variant.startswith('scale') else as_torch(load_np(out/f'data-quadratic-{variant}.npz'))
      tr=fixed_run(family,dd,method,lr,60,scale=scale)
      arrays.update({variant+'_'+k:v for k,v in tr.items()})
      records.append({'name':f'{family}-{method}-{ini_name}','family':family,'kind':method,'initial':ini_name,'mode':variant,'learning_rate':lr,'summaries':[task_summary(tr['query_losses'],s) for s in [20,60]]})
    np.savez_compressed(out/f'baseline-{family}-{method}-{ini_name}.npz',**arrays)
 # Analytic reference using the known generating prior.
 d=load_np(out/'data-fewshot-test.npz');X=d['sx'];mu=d['prior_mean'];y=d['sy']
 beta=mu+np.einsum('bnd,bn->bd',X,np.linalg.solve(X@np.swapaxes(X,1,2)+.04*np.eye(6),(y-np.einsum('bnd,bd->bn',X,mu))[...,None])[...,0])
 pred=np.einsum('bnd,bd->bn',d['qx'],beta);loss=.5*np.mean((pred-d['qy'])**2,axis=1)
 ols=np.einsum('bdn,bn->bd',np.linalg.pinv(X),y)
 olsloss=.5*np.mean((np.einsum('bnd,bd->bn',d['qx'],ols)-d['qy'])**2,axis=1)
 np.savez_compressed(out/'analytic-fewshot-reference.npz',posterior_beta=beta,posterior_prediction=pred,posterior_query_loss=loss,minimum_norm_beta=ols,minimum_norm_query_loss=olsloss)
 savej(out/'evaluation.json',{'records':records,'baseline_tuning':tuning,'known_prior_reference':{'noise_variance':.01,'prior_variance':.25,'ridge':.04,'posterior_mean_loss':float(loss.mean()),'minimum_norm_mean_loss':float(olsloss.mean())},'training_updates_added':0})
 print(json.dumps({'stage':'evaluation_complete','records':len(records),'baselines_tuned':len(tuning),'posterior_loss':float(loss.mean())}),flush=True)
def mechanisms(out=OUT):
 out=Path(out);res={};arrays={}
 xs=np.array([-100.,-1.,-math.exp(-10),-1e-6,0.,1e-6,math.exp(-10),1.,100.])
 res['preprocessing']={'inputs':xs.tolist(),'outputs':preprocess(tensor(xs)).numpy().tolist(),'p':10.}
 res['gate_weight_decay']={'theta':[2.,-1.5],'gradient':[.3,-.4],'forget':[.98,.95],'input':[.1,.2],'next':[(.98*2-.1*.3),(.95*-1.5-.2*-.4)],'effective_l2':[(1-.98)/.1,(1-.95)/.2],'zero_gradient_at_nonzero_minimum':{'theta_before':2.,'theta_after':1.8,'objective_before':0.,'objective_after':.5*(1.8-2.)**2}}
 # 3-step differentiation at fixed selected weights: normal finite differences and frozen-input surrogate.
 for family in STEPS:
  d=as_torch(subset(load_np(out/f'data-{family}-test.npz'),slice(0,2)))
  for kind in ['delta','gates']:
   model,a=loaded(out,family,kind,11);w=flat(model)
   model.zero_grad(set_to_none=True);full,tr=rollout(model,d,3,detach_inputs=False,capture=True);full.backward();fg=flatgrad(model)
   model.zero_grad(set_to_none=True);proxy,base=rollout(model,d,3,detach_inputs=True,capture=True);proxy.backward();pg=flatgrad(model)
   frozen_g=base['gradients'].detach();frozen_l=base['support_losses'].detach()
   def frozen_objective():
    theta=model.initial_theta(d);state=model.initial_state(theta);qs=[]
    for t in range(3):
     theta,state,_=model.update(theta,frozen_g[t],frozen_l[t],state);qs.append(query(family,theta,d))
    return torch.stack(qs).mean() if family=='quadratic' else qs[-1].mean()
   coords=np.unique(np.array([0,19,100,len(w)//2,len(w)-3,len(w)-2,len(w)-1]))
   fd=[];pd=[]
   with torch.no_grad():
    for ix in coords:
     z=w.copy();z[ix]+=1e-5;assign(model,z);fp=float(rollout(model,d,3,detach_inputs=False));pp=float(frozen_objective())
     z=w.copy();z[ix]-=1e-5;assign(model,z);fm=float(rollout(model,d,3,detach_inputs=False));pm=float(frozen_objective())
     fd.append((fp-fm)/2e-5);pd.append((pp-pm)/2e-5)
   assign(model,w)
   key=family+'-'+kind
   arrays.update({key+'_full_gradient':fg,key+'_detached_gradient':pg,key+'_coords':coords,key+'_full_finite_difference':np.array(fd),key+'_frozen_finite_difference':np.array(pd),key+'_base_gradients':frozen_g.numpy(),key+'_base_losses':frozen_l.numpy()})
   res[key+'-differentiation']={'value':float(full.detach()),'same_forward_value':float(proxy.detach()),'gradient_l2_difference':float(np.linalg.norm(fg-pg)),'full_fd_max_abs':float(np.max(np.abs(fg[coords]-fd))),'frozen_fd_max_abs':float(np.max(np.abs(pg[coords]-pd))),'coordinates':coords.tolist()}
 # Symmetries of coordinatewise models; transform both task and initial parameters.
 d=load_np(out/'data-quadratic-test.npz');d=subset(d,slice(0,4));rng=np.random.default_rng(994)
 perm=rng.permutation(10);rot=np.linalg.qr(rng.normal(size=(10,10)))[0]
 dp={'H':d['H'][:,perm][:,:,perm],'center':d['center'][:,perm],'initial':d['initial'][:,perm]}
 dr={'H':np.einsum('ij,bjk,lk->bil',rot,d['H'],rot),'center':d['center']@rot.T,'initial':d['initial']@rot.T}
 arrays['symmetry_permutation']=perm;arrays['symmetry_rotation']=rot
 with torch.no_grad():
  for kind in KINDS:
   model,_=loaded(out,'quadratic',kind,11)
   _,tr=rollout(model,as_torch(d),20,capture=True);_,tp=rollout(model,as_torch(dp),20,capture=True);_,tt=rollout(model,as_torch(dr),20,capture=True)
   base=tr['theta'].numpy();p=tp['theta'].numpy();r=tt['theta'].numpy()
   res[kind+'-symmetry']={'permutation_max_abs':float(np.max(np.abs(p-base[:,:,perm]))),'rotation_max_abs':float(np.max(np.abs(r-base@rot.T)))}
   arrays[kind+'_symmetry_original']=base;arrays[kind+'_symmetry_permuted']=p;arrays[kind+'_symmetry_rotated']=r
 # Replay two histories, then present the same current gradient / loss / theta.
 for kind in ['delta','gates']:
  model,_=loaded(out,'quadratic',kind,11);dd=as_torch(subset(d,slice(0,1)))
  theta=model.initial_theta(dd);state=model.initial_state(theta);states=[]
  with torch.no_grad():
   for t in range(12):
    if t in [0,4,11]:states.append({k:v.clone() for k,v in state.items()})
    l,g=support('quadratic',theta,dd);theta,state,_=model.update(theta,g,l,state)
   grid=np.linspace(-5,5,201);updates=[]
   for s in states:
    vals=[]
    for g in grid:
     th=torch.full_like(theta,.4);gg=torch.full_like(theta,float(g));loss=torch.ones(theta.shape[0])
     nex,_,_=model.update(th,gg,loss,s);vals.append(float(nex[0,0]-.4))
    updates.append(vals)
  arrays[kind+'_history_probe_gradient']=grid;arrays[kind+'_history_probe_updates']=np.array(updates)
  res[kind+'-history-probe']={'state_steps':[0,4,11],'current_theta':.4,'current_loss':1.,'coordinate':0,'gradient_zero_updates':[float(v[100]) for v in updates]}
 np.savez_compressed(out/'mechanisms.npz',**arrays);savej(out/'mechanisms.json',res)
 print(json.dumps({'stage':'mechanisms_complete','checks':res},ensure_ascii=False),flush=True)
if __name__=='__main__':
 evaluate();mechanisms()
