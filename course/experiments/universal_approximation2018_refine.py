"""Continue the 18 saved HW1-1 fits with full-batch L-BFGS."""
from pathlib import Path
import json, sys, time
import numpy as np
import torch
sys.path.insert(0,str(Path('experiments').resolve()))
from universal_approximation2018 import ARCHS,model_for,OUT,save
torch.set_num_threads(2)
summary=json.loads((OUT/'training-summary.json').read_text(encoding='utf-8'))
pilot=json.loads((OUT/'pilot-selection.json').read_text(encoding='utf-8'))
# Recompute the evaluation subset from predictions: every eighth dense-grid
# point belongs to either train or validation, and is excluded from test.
for p in sorted(OUT.glob('*-seed-*-lr-*.json')):
 d=json.loads(p.read_text(encoding='utf-8'));z=np.load(p.with_suffix('.npz'))
 e=z['test_prediction']-z['test_y'];mask=np.ones(len(e),bool);mask[::8]=False
 d.pop('off_training_grid_mse',None)
 d.update(held_out_grid_mse=float(np.mean(e[mask]**2)),held_out_grid_points=int(mask.sum()),test_grid_rule='j/4096, 0<=j<=4096, excluding j divisible by 8; train j divisible by16, validation j congruent8 mod16')
 p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def refreshed(d):
 name=f"{d['tag']}-{d['function']}-{d['architecture']}-seed-{d['seed']}-lr-{d['initial_lr']:g}.json"
 return json.loads((OUT/name).read_text(encoding='utf-8'))
summary['results']=[refreshed(d)for d in summary['results']]
pilot['pilots']=[refreshed(d)for d in pilot['pilots']]
save('training-summary.json',summary);save('pilot-selection.json',pilot)
results=[]
for parent in summary['results']:
 stem=f"final-{parent['function']}-{parent['architecture']}-seed-{parent['seed']}-lr-{parent['initial_lr']:g}"
 z=np.load(OUT/(stem+'.npz'));model=model_for(parent['architecture'],parent['seed']).double()
 state={n:torch.from_numpy(z['best_'+n]).double()for n in model.state_dict()};model.load_state_dict(state)
 x=torch.from_numpy(z['train_x']).double();y=torch.from_numpy(z['train_y']).double()
 xv=torch.from_numpy(z['validation_x']).double();yv=torch.from_numpy(z['validation_y']).double()
 xt=torch.from_numpy(z['test_x']).double();yt=z['test_y']
 opt=torch.optim.LBFGS(model.parameters(),lr=1.,max_iter=50,max_eval=80,tolerance_grad=1e-10,tolerance_change=1e-12,history_size=50,line_search_fn='strong_wolfe')
 trace=[];accepted=[];best=float('inf');best_state=None;stale=0;prev=None;started=time.monotonic()
 def evaluate(outer):
  global best,best_state
  with torch.no_grad():
   tr=float(((model(x)-y)**2).mean());va=float(((model(xv)-yv)**2).mean())
  accepted.append({'outer_step':outer,'train_mse':tr,'validation_mse':va,'closure_evaluations':len(trace)})
  if va<best:best=va;best_state={n:p.detach().clone()for n,p in model.state_dict().items()}
  return tr
 prev=evaluate(0);reason='20 outer steps reached'
 for outer in range(1,21):
  def closure():
   opt.zero_grad(set_to_none=True);loss=((model(x)-y)**2).mean();loss.backward();trace.append(float(loss.detach()));return loss
  opt.step(closure)
  current=evaluate(outer);relative=(prev-current)/max(abs(prev),1e-30)
  stale=stale+1 if abs(prev-current)<1e-12 or abs(relative)<1e-4 else 0
  prev=current
  if outer>=5 and stale>=3:
   reason='Accepted full-batch loss changed by less than 0.01% or 1e-12 for 3 consecutive outer steps';break
 last_state={n:p.detach().clone()for n,p in model.state_dict().items()}
 opt.zero_grad(set_to_none=True);last_loss=((model(x)-y)**2).mean();last_loss.backward()
 gradinf=max(float(p.grad.detach().abs().max())for p in model.parameters())
 iterations=int(next(iter(opt.state.values())).get('n_iter',0))
 model.load_state_dict(best_state)
 with torch.no_grad():
  pred=model(xt).numpy();trpred=model(x).numpy();vapred=model(xv).numpy()
 e=pred-yt;mask=np.ones(len(e),bool);mask[::8]=False
 row={'function':parent['function'],'architecture':parent['architecture'],'widths':ARCHS[parent['architecture']],'seed':parent['seed'],'parameters':571,'parent':stem,'parent_epochs':12000,'optimizer':'L-BFGS strong_wolfe','dtype':'float64','outer_steps':outer,'optimizer_iterations':iterations,'closure_evaluations':len(trace),'stopping_reason':reason,'final_gradient_inf_norm':gradinf,'best_validation_mse':best,'held_out_grid_mse':float(np.mean(e[mask]**2)),'held_out_grid_points':int(mask.sum()),'dense_grid_mse':float(np.mean(e*e)),'dense_grid_max_error':float(np.max(abs(e))),'selected_outer_step':min(accepted,key=lambda a:a['validation_mse'])['outer_step'],'train_mse':float(np.mean((trpred-y.numpy())**2)),'seconds':time.monotonic()-started,'accepted':accepted}
 name=f"refined-{parent['function']}-{parent['architecture']}-seed-{parent['seed']}"
 save(name+'.json',row)
 data={'train_x':x.numpy(),'train_y':y.numpy(),'validation_x':xv.numpy(),'validation_y':yv.numpy(),'test_x':xt.numpy(),'test_y':yt,'test_prediction':pred,'train_prediction':trpred,'validation_prediction':vapred,'closure_loss':np.asarray(trace)}
 for n,p in state.items():data['initial_'+n]=p.numpy()
 for n,p in best_state.items():data['best_'+n]=p.numpy()
 for n,p in last_state.items():data['last_'+n]=p.numpy()
 np.savez_compressed(OUT/(name+'.npz'),**data)
 results.append(row)
 print('REFINED',json.dumps({k:v for k,v in row.items()if k!='accepted'}),flush=True)
save('refinement-summary.json',{'complete':True,'runs':results,'configuration':{'max_outer_steps':20,'max_iter_each':50,'max_eval_each':80,'history_size':50,'tolerance_grad':1e-10,'tolerance_change':1e-12,'line_search_fn':'strong_wolfe','data':'same 257 training,256 validation,3584 disjoint held-out grid inputs','selection':'minimum validation MSE among accepted outer-step checkpoints','parent':'best midpoint-validation checkpoints after 12000 Adam epochs'},'total_optimizer_iterations':sum(r['optimizer_iterations']for r in results),'total_closure_evaluations':sum(r['closure_evaluations']for r in results)})
