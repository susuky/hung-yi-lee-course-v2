"""Saved, rerunnable recurrent-memory experiments for the Fall 2015 lessons.

Explicit Torch equations match the column-vector definitions in rnn_core.py;
batch execution uses transposed matrices. Every optimizer update is saved.
"""
from pathlib import Path
from collections import OrderedDict
import argparse,copy,json,math,time
import numpy as np
import torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
LAB=Path(__file__).resolve().parent
DEFAULT_CONFIG={
 'seed':20151030,'tasks':['recall','adding'],
 'families':['tanh','lstm','gru','scrn','irnn','irnn_small'],
 'hidden':8,'context':4,'train_size':512,'valid_size':128,'test_size':256,
 'long_size':128,'recall_length':24,'adding_length':32,'long_multiplier':3,
 'steps':1200,'batch_size':32,'checkpoint_every':60,'optimizer':'rmsprop',
 'learning_rate':.003,'rho':.9,'momentum':.8,'adam_beta1':.9,'adam_beta2':.999,
 'epsilon':1e-8,'clip_norm':1.,'scrn_alpha':.95,'forget_bias':1.,'gru_keep_bias':1.,
 'prediction_tie_atol':1e-10,'probe_indices':[0,1],
 'dtype':'float64'
}
def jsonable(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {str(k):jsonable(v)for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [jsonable(v)for v in x]
 return x
def write_json(path,d):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(jsonable(d),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def tensor(v,requires_grad=False):return torch.tensor(v,dtype=torch.float64,requires_grad=requires_grad)
def parameter_layout(params):
 rows=[];start=0
 for k,v in params.items():
  shape=list(v.shape);size=int(np.prod(shape));rows.append({'name':k,'shape':shape,'start':start,'stop':start+size});start+=size
 return rows
def pack(params):return np.concatenate([p.detach().numpy().ravel()if isinstance(p,torch.Tensor)else np.asarray(p).ravel()for p in params.values()])
def unpack(vector,layout,requires_grad=True):
 return OrderedDict((r['name'],tensor(np.asarray(vector)[r['start']:r['stop']].reshape(r['shape']),requires_grad))for r in layout)
def assign(params,vector,layout):
 with torch.no_grad():
  for r in layout:params[r['name']].copy_(tensor(vector[r['start']:r['stop']].reshape(r['shape'])))

def generate(task,n,length,seed):
 rng=np.random.default_rng(seed)
 if task=='recall':
  symbols=rng.integers(0,3,(n,length));commands=rng.random((n,length));X=np.zeros((n,length,6))
  Y=np.zeros((n,length),dtype=np.int64);mask=np.zeros((n,length),dtype=bool)
  command_ids=np.zeros((n,length),dtype=np.int64)
  for b in range(n):
   state=0
   for t in range(length):
    k=int(symbols[b,t]);X[b,t,k]=1.
    if t==0:command=1
    elif t==length-1:command=2
    elif commands[b,t]<.10:command=1
    elif commands[b,t]<.14:command=3
    elif commands[b,t]<.35:command=2
    else:command=0
    if command:X[b,t,2+command]=1.
    if command==1:state=k
    elif command==3:state=0
    Y[b,t]=state;mask[b,t]=command==2;command_ids[b,t]=command
  return {'X':X,'Y':Y,'loss_mask':mask,'commands':command_ids,'symbols':symbols}
 values=rng.random((n,length));mask=np.zeros((n,length),dtype=bool)
 first=rng.integers(0,length//2,n);second=rng.integers(length//2,length,n)
 mask[np.arange(n),first]=True;mask[np.arange(n),second]=True
 X=np.stack([values,mask.astype(float)],axis=-1);Y=(values*mask).sum(1,keepdims=True)
 loss_mask=np.zeros_like(mask);loss_mask[:,-1]=True
 return {'X':X,'Y':Y,'loss_mask':loss_mask,'selected_mask':mask,'selected_positions':np.column_stack([first,second])}

def make_datasets(task,cfg,seed):
 length=cfg[task+'_length'];sizes={'train':cfg['train_size'],'valid':cfg['valid_size'],'test':cfg['test_size'],'longer_delay':cfg['long_size']}
 splits={}
 for i,(name,n)in enumerate(sizes.items()):
  T=length*cfg['long_multiplier']if name=='longer_delay'else length
  splits[name]=generate(task,n,T,seed+101*i)
 # Paired stress test: exactly the same commands/marked values/targets as test.
 stress={k:v.copy()for k,v in splits['test'].items()};rng=np.random.default_rng(seed+991)
 if task=='recall':
  nonwrite=stress['commands']!=1
  extra=rng.integers(0,3,nonwrite.shape)
  for b,t in zip(*np.nonzero(nonwrite)):stress['X'][b,t,extra[b,t]]+=2.
 else:
  unmarked=~stress['selected_mask'];stress['X'][:,:,0][unmarked]*=3.
 splits['extra_distractors']=stress
 return splits

def initialize(task,family,cfg,seed):
 rng=np.random.default_rng(seed);H=cfg['hidden'];S=cfg['context'];D=6 if task=='recall'else 2;K=3 if task=='recall'else 1
 def normal(shape,scale):return rng.normal(0,scale,shape)
 if family=='scrn':
  p=OrderedDict(B=normal((S,D),.2/math.sqrt(D)),A=normal((H,D),.2/math.sqrt(D)),
   R=normal((H,H),.6/math.sqrt(H)),P=normal((H,S),.2/math.sqrt(S)),
   U=normal((K,H),.2/math.sqrt(H)),V=normal((K,S),.2/math.sqrt(S)),bh=np.zeros(H),by=np.zeros(K))
 else:
  gates=4 if family=='lstm'else 3 if family=='gru'else 1
  p=OrderedDict(Wx=normal((gates*H,D),.2/math.sqrt(D)),Wh=normal((gates*H,H),.6/math.sqrt(H)),
   b=np.zeros(gates*H),Wy=normal((K,H),.2/math.sqrt(H)),by=np.zeros(K))
  if family=='lstm':p['b'][H:2*H]=cfg['forget_bias']
  if family=='gru':p['b'][H:2*H]=cfg['gru_keep_bias']
  if family.startswith('irnn'):p['Wh']=np.eye(H)*(1. if family=='irnn'else .01)
 return p

def forward(X,params,family,cfg,collect=False,initial_requires_grad=False):
 batch,T,_=X.shape;H=cfg['hidden'];S=cfg['context']
 h=torch.zeros((batch,H),dtype=torch.float64,requires_grad=initial_requires_grad)
 initial={'h':h};cell=None;slow=None;history=[];logits=[]
 if family=='lstm':
  cell=torch.zeros((batch,H),dtype=torch.float64,requires_grad=initial_requires_grad);initial['c']=cell
 if family=='scrn':
  slow=torch.zeros((batch,S),dtype=torch.float64,requires_grad=initial_requires_grad);initial['s']=slow
 p=params
 for t in range(T):
  x=X[:,t,:];hp=h;trace={'x':x,'h_previous':hp}
  if family=='lstm':
   cp=cell;aff=x@p['Wx'].T+hp@p['Wh'].T+p['b']
   zi,zf,zg,zo=aff.split(H,dim=1);i=torch.sigmoid(zi);f=torch.sigmoid(zf);g=torch.tanh(zg);o=torch.sigmoid(zo)
   old=f*cp;new=i*g;cell=old+new;h=o*torch.tanh(cell)
   trace.update(c_previous=cp,affine=aff,i=i,f=f,g=g,o=o,old_cell_term=old,new_cell_term=new,c=cell,h=h)
   z=h@p['Wy'].T+p['by']
  elif family=='gru':
   zr=x@p['Wx'][:H].T+hp@p['Wh'][:H].T+p['b'][:H]
   zz=x@p['Wx'][H:2*H].T+hp@p['Wh'][H:2*H].T+p['b'][H:2*H]
   r=torch.sigmoid(zr);keep=torch.sigmoid(zz);reset=r*hp
   zn=x@p['Wx'][2*H:].T+reset@p['Wh'][2*H:].T+p['b'][2*H:]
   candidate=torch.tanh(zn);old=keep*hp;new=(1-keep)*candidate;h=old+new
   trace.update(zr=zr,zz=zz,r=r,z_keep=keep,reset_input=reset,candidate_preactivation=zn,
    candidate=candidate,old_term=old,new_term=new,h=h)
   z=h@p['Wy'].T+p['by']
  elif family=='scrn':
   sp=slow;projected=x@p['B'].T;slow=cfg['scrn_alpha']*sp+(1-cfg['scrn_alpha'])*projected
   aff=x@p['A'].T+hp@p['R'].T+slow@p['P'].T+p['bh'];h=torch.sigmoid(aff)
   trace.update(s_previous=sp,input_context=projected,s=slow,affine=aff,h=h)
   z=h@p['U'].T+slow@p['V'].T+p['by']
  else:
   aff=x@p['Wx'].T+hp@p['Wh'].T+p['b'];h=torch.relu(aff)if family.startswith('irnn')else torch.tanh(aff)
   trace.update(affine=aff,h=h);z=h@p['Wy'].T+p['by']
  logits.append(z);trace['logits']=z
  if collect:
   for node in trace.values():
    if node.requires_grad:node.retain_grad()
   history.append(trace)
 return torch.stack(logits,dim=1),history,initial

def objective(logits,Y,mask,task):
 if task=='recall':
  logp=torch.log_softmax(logits,dim=-1);selected=logp.gather(2,Y.long().unsqueeze(-1)).squeeze(-1)
  return -(selected*mask).sum()/mask.sum()
 return ((logits[:,-1,0]-Y[:,0])**2).mean()

def predictions(params,family,cfg,dataset,task):
 with torch.no_grad():
  logits,_,_=forward(tensor(dataset['X']),params,family,cfg)
  y=tensor(dataset['Y']);mask=tensor(dataset['loss_mask'].astype(float));loss=objective(logits,y,mask,task).item()
  z=logits.numpy()
  if task=='recall':
   p=torch.softmax(logits,dim=-1).numpy()
   pred=(z>=z.max(axis=-1,keepdims=True)-cfg['prediction_tie_atol']).argmax(-1)
   errors=(pred!=dataset['Y'])&dataset['loss_mask'];counts=errors.sum(1);queries=dataset['loss_mask'].sum(1)
   metrics={'objective':loss,'query_count':int(queries.sum()),'query_errors':int(errors.sum()),'query_accuracy':float(1-errors.sum()/queries.sum()),
    'sequence_count':len(pred),'sequence_errors':int(np.sum(counts>0)),'sequence_exact':float(np.mean(counts==0))}
   arrays={'logits':z,'probabilities':p,'prediction':pred,'target':dataset['Y'],'loss_mask':dataset['loss_mask'],
    'errors_per_sequence':counts,'queries_per_sequence':queries}
  else:
   pred=z[:,-1,0];target=dataset['Y'][:,0];err=pred-target
   metrics={'objective':loss,'mse':float(np.mean(err**2)),'mae':float(np.mean(abs(err))),'sequence_count':len(pred)}
   arrays={'logits_all_times':z,'prediction':pred,'target':target,'error':err,'squared_error':err**2}
 return metrics,arrays

def optimizer_update(theta,gradient,m,v,step,cfg):
 eta=cfg['learning_rate'];eps=cfg['epsilon'];kind=cfg['optimizer']
 if kind=='sgd':delta=-eta*gradient
 elif kind in ['momentum','nesterov']:
  m=cfg['momentum']*m-eta*gradient;delta=m.copy()
 elif kind=='rmsprop':
  v=cfg['rho']*v+(1-cfg['rho'])*gradient**2;delta=-eta*gradient/(np.sqrt(v)+eps)
 elif kind=='adagrad':
  v=v+gradient**2;delta=-eta*gradient/(np.sqrt(v)+eps)
 elif kind=='adam':
  b1,b2=cfg['adam_beta1'],cfg['adam_beta2'];m=b1*m+(1-b1)*gradient;v=b2*v+(1-b2)*gradient**2
  delta=-eta*(m/(1-b1**step))/(np.sqrt(v/(1-b2**step))+eps)
 else:raise ValueError(kind)
 return theta+delta,m,v,delta

def save_probe(path,params,family,cfg,dataset,task,index):
 X=tensor(dataset['X'][index:index+1],True);Y=tensor(dataset['Y'][index:index+1]);mask=tensor(dataset['loss_mask'][index:index+1].astype(float))
 logits,history,initial=forward(X,params,family,cfg,collect=True,initial_requires_grad=True)
 loss=objective(logits,Y,mask,task);loss.backward()
 arrays={'input':X.detach().numpy()[0],'target':dataset['Y'][index],'loss_mask':dataset['loss_mask'][index],
  'logits':logits.detach().numpy()[0],'loss':np.array(loss.item()),'input_gradient':X.grad.numpy()[0]}
 for key,node in initial.items():arrays['initial_'+key]=node.detach().numpy()[0];arrays['initial_gradient_'+key]=node.grad.numpy()[0]
 for key in history[0]:
  arrays['forward_'+key]=np.stack([s[key].detach().numpy()[0]for s in history])
  arrays['gradient_'+key]=np.stack([np.zeros_like(s[key].detach().numpy()[0])if s[key].grad is None else s[key].grad.numpy()[0]for s in history])
 for key,node in params.items():arrays['parameter_'+key]=node.detach().numpy();arrays['parameter_gradient_'+key]=node.grad.numpy()
 np.savez_compressed(path,**arrays)
 for node in params.values():node.grad=None
 return {'path':path.as_posix(),'index':index,'loss':loss.item(),'time_steps':X.shape[1]}

def run_training(output_dir,config=None):
 cfg=copy.deepcopy(DEFAULT_CONFIG);cfg.update(config or {})
 out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);write_json(out/'config.json',cfg)
 start=time.time();results={'config':cfg,'models':[],'datasets':{},'selection':'minimum full-validation objective, then earlier step; initial step0 included',
  'prediction_rule':'first declared class within prediction_tie_atol of maximum logit',
  'source_scope':'New synthetic experiments with explicitly saved generation and optimizer state. Original papers keep their separate task/table values.'}
 all_data={};batches={}
 for ti,task in enumerate(cfg['tasks']):
  dsseed=cfg['seed']+ti*10000;sets=make_datasets(task,cfg,dsseed);all_data[task]=sets
  data_dir=out/'data'/task;data_dir.mkdir(parents=True,exist_ok=True);info={}
  for split,dataset in sets.items():
   np.savez_compressed(data_dir/(split+'.npz'),**dataset);record={'path':(data_dir/(split+'.npz')).relative_to(out).as_posix(),
    'count':len(dataset['X']),'length':dataset['X'].shape[1],'input_dimensions':dataset['X'].shape[2]}
   if task=='recall':
    labels=dataset['Y'][dataset['loss_mask']];counts=np.bincount(labels,minlength=3)
    record['active_query_class_counts']=counts;record['always_zero_accuracy']=float(np.mean(labels==0))
   else:record['constant_one_mse']=float(np.mean((dataset['Y'][:,0]-1)**2))
   info[split]=record
  brng=np.random.default_rng(cfg['seed']+50000+ti);batch=brng.integers(0,cfg['train_size'],(cfg['steps'],cfg['batch_size']))
  np.save(data_dir/'batch_indices.npy',batch);batches[task]=batch
  results['datasets'][task]={'generation_seed':dsseed,'batch_seed':cfg['seed']+50000+ti,'splits':info,
    'paired_test_and_extra_distractors':True,'batch_indices':(data_dir/'batch_indices.npy').relative_to(out).as_posix()}
 for ti,task in enumerate(cfg['tasks']):
  sets=all_data[task];train=sets['train'];batch_indices=batches[task]
  Xall=tensor(train['X']);Yall=tensor(train['Y']);Mall=tensor(train['loss_mask'].astype(float))
  for fi,family in enumerate(cfg['families']):
   name=task+'--'+family;seed=cfg['seed']+100000+ti*1000+fi
   model_dir=out/'models'/name;model_dir.mkdir(parents=True,exist_ok=True)
   init=initialize(task,family,cfg,seed);layout=parameter_layout(init);theta=pack(init);Psize=len(theta)
   params=unpack(theta,layout);np.savez_compressed(model_dir/'initial.npz',**init)
   write_json(model_dir/'layout.json',layout)
   trace_names=['theta_before','gradient_point','gradient_raw','gradient_used','change','theta_after',
     'state_m_before','state_m_after','state_v_before','state_v_after']
   traces={k:np.zeros((cfg['steps'],Psize))for k in trace_names};history=[];checkpoints=[];checkpoint_vectors={}
   m=np.zeros_like(theta);v=np.zeros_like(theta)
   def checkpoint(step):
    train_metric,_=predictions(params,family,cfg,sets['train'],task);valid_metric,_=predictions(params,family,cfg,sets['valid'],task)
    checkpoint_vectors[step]=theta.copy();cpname=f'checkpoint-{step:06d}.npz'
    np.savez_compressed(model_dir/cpname,theta=theta,m=m,v=v)
    record={'step':step,'train':train_metric,'valid':valid_metric,'path':cpname};checkpoints.append(record)
    print(json.dumps({'model':name,'step':step,'train':train_metric['objective'],'valid':valid_metric['objective']},ensure_ascii=False),flush=True)
   checkpoint(0)
   for step in range(1,cfg['steps']+1):
    ids=batch_indices[step-1];before=theta.copy();mb=m.copy();vb=v.copy()
    gradient_point=theta+cfg['momentum']*m if cfg['optimizer']=='nesterov'else theta.copy()
    assign(params,gradient_point,layout)
    logits,_,_=forward(Xall[ids],params,family,cfg)
    loss=objective(logits,Yall[ids],Mall[ids],task)
    gradients=torch.autograd.grad(loss,list(params.values()))
    raw=np.concatenate([g.detach().numpy().ravel()for g in gradients]);norm=float(np.linalg.norm(raw))
    factor=min(1.,cfg['clip_norm']/norm)if norm else 1.;used=raw*factor
    theta,m,v,delta=optimizer_update(before,used,m,v,step,cfg);assign(params,theta,layout)
    values=[before,gradient_point,raw,used,delta,theta,mb,m,vb,v]
    for key,value in zip(trace_names,values):traces[key][step-1]=value
    history.append({'step':step,'batch_loss':loss.item(),'gradient_norm':norm,'clip_factor':factor,
     'used_gradient_norm':float(np.linalg.norm(used)),'parameter_norm':float(np.linalg.norm(theta))})
    if step%cfg['checkpoint_every']==0 or step==cfg['steps']:checkpoint(step)
   np.savez_compressed(model_dir/'updates.npz',**traces)
   write_json(model_dir/'history.json',history);write_json(model_dir/'checkpoints.json',checkpoints)
   best=min(checkpoints,key=lambda q:(q['valid']['objective'],q['step']))['step']
   stages={};probes=[];pred_dir=model_dir/'predictions';pred_dir.mkdir(exist_ok=True);probe_dir=model_dir/'probes';probe_dir.mkdir(exist_ok=True)
   for stage,step in [('initial',0),('best',best),('last',cfg['steps'])]:
    params=unpack(checkpoint_vectors[step],layout);stage_metrics={}
    for split,dataset in sets.items():
     metric,arrays=predictions(params,family,cfg,dataset,task);filename=f'{stage}--{split}.npz';np.savez_compressed(pred_dir/filename,**arrays)
     stage_metrics[split]={'metrics':metric,'predictions':'predictions/'+filename}
    for split in ['test','longer_delay','extra_distractors']:
     for idx in cfg['probe_indices']:
      if idx>=len(sets[split]['X']):continue
      path=probe_dir/f'{stage}--{split}--{idx:03d}.npz'
      record=save_probe(path,params,family,cfg,sets[split],task,idx);record.update(stage=stage,step=step,split=split,path=path.relative_to(out).as_posix());probes.append(record)
    stages[stage]={'step':step,'splits':stage_metrics}
   model={'id':name,'task':task,'family':family,'initialization_seed':seed,'parameters':Psize,
    'directory':model_dir.relative_to(out).as_posix(),'layout':layout,'updates':cfg['steps'],
    'best_step':best,'checkpoints':checkpoints,'stages':stages,'probes':probes}
   results['models'].append(model);results['elapsed_seconds']=time.time()-start
   write_json(model_dir/'model.json',model);write_json(out/'results.json',results)
   print(json.dumps({'complete':name,'best_step':best,'test':stages['best']['splits']['test']['metrics']},ensure_ascii=False),flush=True)
 results['status']='complete';results['elapsed_seconds']=time.time()-start
 results['totals']={'models':len(results['models']),'updates':sum(m['updates']for m in results['models']),
  'checkpoints':sum(len(m['checkpoints'])for m in results['models']),'stage_split_files':sum(len(s['splits'])for m in results['models']for s in m['stages'].values()),
  'probes':sum(len(m['probes'])for m in results['models'])}
 write_json(out/'results.json',results)
 return results

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--output',default=str(LAB/'training'));parser.add_argument('--config')
 args=parser.parse_args();conf=json.loads(Path(args.config).read_text(encoding='utf-8'))if args.config else None
 result=run_training(args.output,conf);print(json.dumps(result['totals'],ensure_ascii=False))
