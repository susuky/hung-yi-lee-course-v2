"""Constructive ReLU approximation and HW1-1 matched-parameter experiments."""
from pathlib import Path
import json, math, time
import numpy as np

OUT=Path('experiments/output/universal-approximation-2018')
OUT.mkdir(parents=True,exist_ok=True)
ARCHS={'shallow':[1,190,1],'two_hidden':[1,12,39,1],'three_hidden':[1,10,20,15,1]}
def save(name,d):
 (OUT/name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def target(name,x):
 if name=='square':return x*x
 if name=='cos4pi':return np.cos(4*np.pi*x)
 if name=='abs037':return np.abs(x-.37)
 raise KeyError(name)
def literal_parameters(knots,values):
 slopes=np.diff(values)/np.diff(knots)
 return np.ones(2*len(slopes)), -np.column_stack([knots[:-1],knots[1:]]).reshape(-1), np.column_stack([slopes,-slopes]).reshape(-1),float(values[0])
def compact_parameters(knots,values):
 slopes=np.diff(values)/np.diff(knots)
 return np.ones(len(slopes)), -knots[:-1],np.r_[slopes[0],np.diff(slopes)],float(values[0])
def forward(x,w,b,a,c):
 return np.maximum(np.asarray(x)[...,None]*w+b,0)@a+c
def constructions():
 grid=np.linspace(0,1,16385)
 arrays={'grid':grid};rows=[]
 for name,L in [('square',2.),('cos4pi',4*np.pi),('abs037',1.)]:
  for m in [1,2,4,8,16,32,64,128]:
   knots=np.linspace(0,1,m+1);values=target(name,knots)
   p=literal_parameters(knots,values);q=compact_parameters(knots,values)
   y=forward(grid,*p);z=forward(grid,*q);truth=target(name,grid)
   row=dict(function=name,segments=m,lipschitz=L,literal_neurons=2*m,compact_neurons=m,max_error_grid=float(np.max(abs(y-truth))),l2_error_grid=float(np.sqrt(np.trapezoid((y-truth)**2,grid))),lecture_bound=L/m,endpoint_bound=L/(2*m),representations_max_difference=float(np.max(abs(y-z))))
   if name=='square':row.update(exact_max_error=1/(4*m*m),exact_l2_error=1/(math.sqrt(30)*m*m))
   rows.append(row)
   for tag,par in [('literal',p),('compact',q)]:
    for key,val in zip(['w','b','a','c'],par):arrays[f'{name}_{m}_{tag}_{key}']=np.asarray(val)
   arrays[f'{name}_{m}_prediction']=y
 sqrt_rows=[]
 for m in [2,4,8,16,32,64,128]:
  uniform=np.linspace(0,1,m+1);adaptive=uniform**2
  for label,k in [('uniform',uniform),('adaptive',adaptive)]:
   A=np.sqrt(k[:-1]);B=np.sqrt(k[1:])
   exact=(B-A)**2/(4*(A+B));where=((A+B)/2)**2
   par=compact_parameters(k,np.sqrt(k))
   measured=np.sqrt(where)-forward(where,*par)
   sqrt_rows.append(dict(segments=m,knots=label,exact_max_error=float(max(exact)),at_x=float(where[np.argmax(exact)]),numeric_exact_points_max_difference=float(max(abs(measured-exact))),formula=1/(4*np.sqrt(m)) if label=='uniform'else 1/(4*m)))
   if m==16:
    arrays['sqrt_'+label+'_knots']=k;arrays['sqrt_'+label+'_prediction']=forward(grid,*par)
 x=np.array([0,1/3,.5,2/3,1.])
 arrays['ramp_x']=x;arrays['ramp_original']=np.maximum(9*x-3,0)-np.maximum(9*x-6,0)
 arrays['ramp_height2']=np.maximum(6*x-2,0)-np.maximum(6*x-4,0)
 arrays['triangle_x']=grid
 arrays['triangle_y']=np.maximum(grid,0)-2*np.maximum(grid-.5,0)+np.maximum(grid-1,0)
 norm_rows=[]
 for width in [.5,.2,.05,.01]:
  bump=np.maximum(1-2*np.abs(grid-.5)/width,0)
  norm_rows.append(dict(width=width,linf=1.,squared_l2_exact=width/3,l2_exact=math.sqrt(width/3),l2_grid=float(np.sqrt(np.trapezoid(bump*bump,grid)))))
  arrays['bump_'+str(width)]=bump
 save('constructions.json',dict(rows=rows,sqrt_rows=sqrt_rows,norm_rows=norm_rows,example_ramp={'x':x.tolist(),'original_weights_output':arrays['ramp_original'].tolist(),'height2_weights_output':arrays['ramp_height2'].tolist()},parameter_counts={n:sum((a+1)*b for a,b in zip(v[:-1],v[1:]))for n,v in ARCHS.items()},domain=[0,1]))
 np.savez_compressed(OUT/'constructions.npz',**arrays)
 print('CONSTRUCTIONS',json.dumps({'rows':len(rows),'sqrt_rows':len(sqrt_rows),'equivalence_max':max(r['representations_max_difference']for r in rows)}),flush=True)

def model_for(name,seed):
 import torch
 torch.manual_seed(seed);parts=[]
 for k,(a,b)in enumerate(zip(ARCHS[name][:-1],ARCHS[name][1:])):
  parts.append(torch.nn.Linear(a,b))
  if k<len(ARCHS[name])-2:parts.append(torch.nn.ReLU())
 return torch.nn.Sequential(*parts)

def train_one(function,arch,seed,rate,epochs,tag,save_weights=True):
 import torch
 torch.set_num_threads(2)
 x=torch.linspace(0,1,257).reshape(-1,1)
 xv=((torch.arange(256,dtype=torch.float32)+.5)/256).reshape(-1,1)
 y=torch.from_numpy(target(function,x.numpy())).float()
 yv=torch.from_numpy(target(function,xv.numpy())).float()
 xt=torch.linspace(0,1,4097).reshape(-1,1)
 yt=target(function,xt.numpy()).astype(np.float64)
 model=model_for(arch,seed)
 count=sum(p.numel()for p in model.parameters());assert count==571
 optimizer=torch.optim.Adam(model.parameters(),lr=rate)
 initial={n:p.detach().numpy().copy()for n,p in model.named_parameters()}
 losses=np.empty(epochs+1);valid=np.empty(epochs+1);best=float('inf');best_epoch=0;best_state=None
 started=time.monotonic()
 for epoch in range(epochs+1):
  model.eval()
  with torch.no_grad():
   loss=float(((model(x)-y)**2).mean());vl=float(((model(xv)-yv)**2).mean())
  losses[epoch]=loss;valid[epoch]=vl
  if vl<best:
   best=vl;best_epoch=epoch;best_state={n:p.detach().clone()for n,p in model.state_dict().items()}
  if epoch==epochs:break
  optimizer.param_groups[0]['lr']=rate*(1 if epoch<epochs*.6 else .2 if epoch<epochs*.85 else .04)
  model.train();optimizer.zero_grad(set_to_none=True)
  ((model(x)-y)**2).mean().backward();optimizer.step()
 model.load_state_dict(best_state)
 with torch.no_grad():
  prediction=model(xt).numpy().astype(np.float64)
  train_prediction=model(x).numpy().astype(np.float64)
  dev_prediction=model(xv).numpy().astype(np.float64)
 err=prediction-yt;mask=np.ones(len(xt),dtype=bool);mask[::8]=False
 last_window=max(100,epochs//6)
 early=float(valid[epochs-last_window]);late=float(valid[-1])
 row=dict(function=function,architecture=arch,widths=ARCHS[arch],seed=seed,initial_lr=rate,epochs=epochs,parameters=count,best_epoch=best_epoch,best_validation_mse=best,final_train_mse=float(losses[-1]),final_validation_mse=float(valid[-1]),dense_grid_mse=float(np.mean(err**2)),held_out_grid_mse=float(np.mean(err[mask]**2)),dense_grid_max_error=float(np.max(abs(err))),final_window_epochs=last_window,final_window_start_validation=early,final_window_end_validation=late,final_window_relative_improvement=(early-late)/max(early,1e-30),seconds=time.monotonic()-started,learning_rate_schedule={'fractions':[0,.6,.85],'multipliers':[1,.2,.04]},optimizer='Adam',batch_size=257,train_points=257,validation_points=256,held_out_grid_points=int(mask.sum()),domain=[0,1],tag=tag)
 filename=f'{tag}-{function}-{arch}-seed-{seed}-lr-{rate:g}'
 save(filename+'.json',row)
 data={'train_x':x.numpy(),'train_y':y.numpy(),'validation_x':xv.numpy(),'validation_y':yv.numpy(),'test_x':xt.numpy(),'test_y':yt,'test_prediction':prediction,'train_prediction':train_prediction,'validation_prediction':dev_prediction,'train_loss':losses,'validation_loss':valid}
 if save_weights:
  for n,a in initial.items():data['initial_'+n]=a
  for n,p in model.state_dict().items():data['best_'+n]=p.numpy()
 np.savez_compressed(OUT/(filename+'.npz'),**data)
 print('RUN',json.dumps(row),flush=True)
 return row

def training():
 import torch
 torch.set_num_threads(2)
 pilots=[]
 for fn in ['square','cos4pi']:
  for arch in ARCHS:
   for rate in [.003,.01]:
    pilots.append(train_one(fn,arch,101,rate,1500,'pilot'))
 selected=[]
 for fn in ['square','cos4pi']:
  for arch in ARCHS:
   pool=[r for r in pilots if r['function']==fn and r['architecture']==arch]
   winner=min(pool,key=lambda r:r['best_validation_mse'])
   selected.append(dict(function=fn,architecture=arch,lr=winner['initial_lr'],selection_seed=101,selection_validation_mse=winner['best_validation_mse']))
 save('pilot-selection.json',dict(pilots=pilots,selected=selected,criterion='Lowest midpoint-validation MSE after 1500 Adam epochs, same 2 learning-rate candidates per architecture. Final seeds are disjoint from pilot seed.'))
 results=[]
 for s in selected:
  for seed in [11,29,47]:
   results.append(train_one(s['function'],s['architecture'],seed,s['lr'],12000,'final'))
 save('training-summary.json',dict(complete=True,architecture_parameters=571,architectures=ARCHS,functions=['square','cos4pi'],seeds=[11,29,47],pilot_seed=101,pilot_runs=len(pilots),main_runs=len(results),pilot_updates=sum(r['epochs']for r in pilots),main_updates=sum(r['epochs']for r in results),selected=selected,results=results,torch_version=torch.__version__,numpy_version=np.__version__,device='cpu',threads=2))

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--part',choices=['constructions','training','all'],default='all');a=p.parse_args()
 if a.part in ['constructions','all']:constructions()
 if a.part in ['training','all']:training()
