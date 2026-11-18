"""Small reproducible loss-geometry laboratory; all training uses CPU float64."""
import copy,json,time,sys,platform,os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
BASE='20261114-twentyfirst-loss-surface2018'
OUT=Path(os.environ.get('LOSS_GEOMETRY_OUTPUT','sources/experiments/'+BASE));OUT.mkdir(parents=True,exist_ok=True)
started=time.perf_counter()
def savej(name,x):
 (OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
rng=np.random.default_rng(20261115)
def moons(n):
 n0=n//2
 a=rng.uniform(0,np.pi,n0); b=rng.uniform(0,np.pi,n-n0)
 x=np.concatenate([np.c_[np.cos(a),np.sin(a)],np.c_[1-np.cos(b),.5-np.sin(b)]])
 y=np.r_[np.zeros(n0),np.ones(n-n0)]
 x+=rng.normal(0,.15,x.shape)
 order=rng.permutation(n)
 return x[order],y[order]
raw={k:moons(n) for k,n in [('train',512),('validation',256),('test',2048)]}
mean=raw['train'][0].mean(0);std=raw['train'][0].std(0)
data={k:(torch.from_numpy((x-mean)/std),torch.from_numpy(y)) for k,(x,y) in raw.items()}
np.savez_compressed(OUT/'dataset.npz',**{k+'_'+a:v.numpy() for k,xy in data.items() for a,v in zip(('x','y'),xy)},mean=mean,std=std)
def unpack(t):
 return t[:16].reshape(8,2),t[16:24],t[24:88].reshape(8,8),t[88:96],t[96:104].reshape(1,8),t[104:]
def forward(t,x):
 w1,b1,w2,b2,w3,b3=unpack(t)
 return (F.relu(F.relu(x@w1.T+b1)@w2.T+b2)@w3.T+b3).flatten()
def initialize(seed):
 gen=torch.Generator().manual_seed(seed)
 return torch.cat([torch.randn(8,2,generator=gen).flatten()*np.sqrt(2/2),torch.zeros(8),
                   torch.randn(8,8,generator=gen).flatten()*np.sqrt(2/8),torch.zeros(8),
                   torch.randn(1,8,generator=gen).flatten()*np.sqrt(1/8),torch.zeros(1)])
def optimizer(name,t,lr):
 return torch.optim.SGD([t],lr=lr,momentum=.9) if name=='SGD' else torch.optim.Adam([t],lr=lr)
def metrics(t):
 out={}
 with torch.no_grad():
  for k,(x,y) in data.items():
   z=forward(t,x)
   out[k+'_loss']=float(F.binary_cross_entropy_with_logits(z,y))
   out[k+'_accuracy']=float(((z>=0)==(y==1)).double().mean())
 return out
def full_gradient(t):
 z=t.detach().clone().requires_grad_(True)
 x,y=data['train']
 return torch.autograd.grad(F.binary_cross_entropy_with_logits(forward(z,x),y),z)[0]
def schedule(seed):
 return np.random.default_rng(seed+10000).integers(0,512,(2000,64))
physical_updates=0
def train(name,seed,lr,steps=2000,start=0,initial=None,prefix=None):
 global physical_updates
 t=torch.nn.Parameter(initialize(seed) if initial is None else initial.clone().detach())
 opt=optimizer(name,t,lr); batches=schedule(seed)
 snapshots=[];rows=[]
 if prefix is not None:
  snapshots=[x.copy() for x in prefix['weights'][prefix['steps']<start]]
  rows=[copy.deepcopy(r) for r in prefix['metrics'] if r['step']<start]
 def capture(step):
  row={'step':int(step),**metrics(t),'gradient_norm':float(torch.linalg.vector_norm(full_gradient(t)))}
  rows.append(row);snapshots.append(t.detach().numpy().copy())
 capture(start)
 x,y=data['train']
 for step in range(start,steps):
  idx=batches[step]
  opt.zero_grad(set_to_none=True)
  loss=F.binary_cross_entropy_with_logits(forward(t,x[idx]),y[idx])
  loss.backward();opt.step();physical_updates+=1
  if (step+1)%25==0 or step+1==steps:capture(step+1)
 return {'weights':np.stack(snapshots),'steps':np.array([r['step'] for r in rows]),'metrics':rows,
         'final':t.detach().clone(),'optimizer_state':copy.deepcopy(opt.state_dict())}
pilot=[]
for name,lrs in [('SGD',[.01,.03,.1]),('Adam',[.001,.003,.01])]:
 for lr in lrs:
  run=train(name,13,lr,400)
  pilot.append({'optimizer':name,'seed':13,'learning_rate':lr,'steps':400,
    'validation_loss':run['metrics'][-1]['validation_loss'],'train_loss':run['metrics'][-1]['train_loss']})
selected={name:min((r for r in pilot if r['optimizer']==name),key=lambda r:r['validation_loss'])['learning_rate'] for name in ('SGD','Adam')}
savej('pilot.json',{'selection':'final validation BCE after 400 updates; test scores not used','runs':pilot,'selected_learning_rates':selected})
print(json.dumps({'pilot':pilot,'selected':selected}),flush=True)
runs={};summary=[]
def persist(key,run,meta):
 np.savez_compressed(OUT/(key+'.npz'),weights=run['weights'],steps=run['steps'])
 savej(key+'-metrics.json',{'metadata':meta,'metrics':run['metrics']})
 torch.save(run['optimizer_state'],OUT/(key+'-optimizer.pt'))
 runs[key]=run
 row={'run':key,**meta,**run['metrics'][-1]}
 summary.append(row);print(json.dumps(row),flush=True)
for seed in [17,29,43,71]:
 for name in ('SGD','Adam'):
  key=f'{name.lower()}-seed{seed}'
  run=train(name,seed,selected[name])
  persist(key,run,{'kind':'main','seed':seed,'optimizer':name,'learning_rate':selected[name],
                  'updates_performed':2000,'checkpoint_selection':'final step 2000'})
for first,second in [('SGD','Adam'),('Adam','SGD')]:
 parent=runs[f'{first.lower()}-seed17']
 for switch in [500,1000,1500]:
  pos=int(np.flatnonzero(parent['steps']==switch)[0]);initial=torch.from_numpy(parent['weights'][pos])
  key=f'{first.lower()}-to-{second.lower()}-at{switch}'
  run=train(second,17,selected[second],start=switch,initial=initial,prefix=parent)
  persist(key,run,{'kind':'switch','seed':17,'first_optimizer':first,'second_optimizer':second,
      'switch_at':switch,'optimizer_state':'new optimizer state reset at switch','updates_performed':2000-switch,
      'prefix_reused':f'{first.lower()}-seed17','checkpoint_selection':'final step 2000'})
for name in ('SGD','Adam'):
 parent=runs[f'{name.lower()}-seed17'];switch=1000
 pos=int(np.flatnonzero(parent['steps']==switch)[0]);initial=torch.from_numpy(parent['weights'][pos])
 key=f'{name.lower()}-reset-at1000'
 run=train(name,17,selected[name],start=switch,initial=initial,prefix=parent)
 persist(key,run,{'kind':'same_optimizer_reset_control','seed':17,'optimizer':name,'reset_at':switch,
                 'updates_performed':1000,'prefix_reused':f'{name.lower()}-seed17','checkpoint_selection':'final step 2000'})
config={'dataset':'independent noisy two-moons splits','data_seed':20261115,'noise_sd':.15,
        'train_count':512,'validation_count':256,'test_count':2048,'standardization':'training mean and population SD',
        'architecture':[2,8,8,1],'activations':['ReLU','ReLU','linear logit'],'parameter_count':105,
        'loss':'mean binary cross entropy with logits','dtype':'float64','device':'cpu','threads':1,
        'minibatch_size':64,'minibatch_sampling':'with replacement; identical precomputed schedule for paired runs',
        'main_seeds':[17,29,43,71],'main_steps':2000,'snapshot_interval':25,'learning_rates':selected,
        'physical_optimizer_updates':physical_updates,'elapsed_seconds':time.perf_counter()-started,
        'python':sys.version,'torch':torch.__version__,'numpy':np.__version__}
assert physical_updates==26400
savej('config.json',config)
savej('training-summary.json',{'config':config,'runs':summary})
print(json.dumps({'complete':True,'updates':physical_updates,'elapsed_seconds':config['elapsed_seconds']}),flush=True)
