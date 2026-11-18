"""Why Deep? Same-parameter training, folding, and shallow mimic learning."""
from pathlib import Path
import copy,json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/why-deep-2016'
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
CONFIG={'seeds':[17,29,43],'sizes':[128,512,2048],'steps':3000,'batch_size':128,'learning_rate':0.01,'check_every':100,'selection':'minimum validation objective at checked steps','architectures':{'shallow':[2,152,1],'deep':[2,16,16,16,1]},'parameters_each':609,'diamond_folds':2,'validation_size':2048,'test_size':4096,'extra_unlabeled':2048,'dtype':'float64','device':'cpu'}
def save(name,data):
 (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def tent(x):
 return 2*np.maximum(x,0)-4*np.maximum(x-.5,0)+2*np.maximum(x-1,0)
def target(x,task):
 if task=='line':return(x[:,0]+.7*x[:,1]>.1).astype(np.float64)
 z=(x+1)/2
 for _ in range(CONFIG['diamond_folds']):z=tent(z)
 return(z.sum(axis=1)>1).astype(np.float64)
def net(kind,seed):
 torch.manual_seed(seed);layers=[];dims=CONFIG['architectures'][kind]
 for i,(a,b)in enumerate(zip(dims[:-1],dims[1:])):
  layers.append(nn.Linear(a,b))
  if i<len(dims)-2:layers.append(nn.ReLU())
 model=nn.Sequential(*layers)
 assert sum(p.numel()for p in model.parameters())==609
 return model
def array(t):return t.detach().cpu().numpy()
def weights(model):return{k:array(v).copy()for k,v in model.state_dict().items()}
def setweights(model,path):
 state=np.load(path)
 model.load_state_dict({k:torch.from_numpy(state[k])for k in model.state_dict()})
 return model
def evaluate(model,x,y):
 with torch.no_grad():logits=model(torch.from_numpy(x)).ravel();labels=torch.from_numpy(y)
 return {'bce':float(F.binary_cross_entropy_with_logits(logits,labels)),'accuracy':float(((logits>=0)==(labels>=.5)).double().mean())},array(logits)
def run(name,kind,seed,x,y,devx,devy,testx,testy,plan,teacher=None):
 model=net(kind,seed);initial=weights(model);np.savez_compressed(OUT/(name+'-initial.npz'),**initial)
 inputs=torch.from_numpy(x);labels=torch.from_numpy(y)
 train_targets=teacher['train']if teacher else y
 dev_targets=teacher['dev']if teacher else devy
 target_scale=float(np.std(train_targets))if teacher else 1.
 target_shift=float(np.mean(train_targets))if teacher else 0.
 if teacher:
  with torch.no_grad():
   model[-1].weight.div_(target_scale)
   model[-1].bias.sub_(target_shift).div_(target_scale)
 start=weights(model);np.savez_compressed(OUT/(name+'-start.npz'),**start)
 train_t=torch.from_numpy((train_targets-target_shift)/target_scale if teacher else train_targets)
 dev_t=torch.from_numpy((dev_targets-target_shift)/target_scale if teacher else dev_targets)
 def objective(pred,truth):return .5*F.mse_loss(pred,truth)if teacher else F.binary_cross_entropy_with_logits(pred,truth)
 def observed(model,xx,yy):
  with torch.no_grad():pred=model(torch.from_numpy(xx)).ravel()*target_scale+target_shift
  return {'bce':float(F.binary_cross_entropy_with_logits(pred,torch.from_numpy(yy))),'accuracy':float(((pred>=0)==torch.from_numpy(yy>=.5)).double().mean())},array(pred)
 optimizer=torch.optim.Adam(model.parameters(),lr=CONFIG['learning_rate'])
 history=[];best=float('inf');best_state=None;best_step=0;t0=time.perf_counter()
 for step in range(CONFIG['steps']+1):
  if step%CONFIG['check_every']==0:
   with torch.no_grad():
    train_obj=float(objective(model(inputs).ravel(),train_t))
    dev_obj=float(objective(model(torch.from_numpy(devx)).ravel(),dev_t))
   tr,_=observed(model,x,y);dv,_=observed(model,devx,devy)
   history.append({'step':step,'train_objective':train_obj,'dev_objective':dev_obj,'train_bce':tr['bce'],'train_accuracy':tr['accuracy'],'dev_bce':dv['bce'],'dev_accuracy':dv['accuracy']})
   if dev_obj<best:
    best=dev_obj;best_step=step;best_state=copy.deepcopy(model.state_dict())
  if step==CONFIG['steps']:break
  ix=plan[step];optimizer.zero_grad(set_to_none=True);pred=model(inputs[ix]).ravel();loss=objective(pred,train_t[ix]);loss.backward();optimizer.step()
 final_weights=weights(model);np.savez_compressed(OUT/(name+'-last.npz'),**final_weights)
 model.load_state_dict(best_state)
 if teacher:
  with torch.no_grad():
   model[-1].weight.mul_(target_scale);model[-1].bias.mul_(target_scale).add_(target_shift)
 np.savez_compressed(OUT/(name+'-weights.npz'),**weights(model))
 metrics={};preds={}
 for split,xx,yy in [('train',x,y),('dev',devx,devy),('test',testx,testy)]:
  metrics[split],preds[split]=evaluate(model,xx,yy)
  if teacher:metrics[split]['teacher_logit_mse']=float(np.mean((preds[split]-teacher[split])**2))
 _,grid_pred=evaluate(model,GRID,GRID_LABELS)
 np.savez_compressed(OUT/(name+'-predictions.npz'),**preds,grid=grid_pred)
 elapsed=time.perf_counter()-t0
 result={'name':name,'kind':kind,'seed':seed,'training_size':len(x),'parameters':609,'steps':CONFIG['steps'],'best_step':best_step,'best_validation_objective':best,'objective':'half_mse_standardized_teacher_logits'if teacher else'bce','target_shift':target_shift,'target_scale':target_scale,'metrics':metrics,'history':history,'elapsed_seconds':elapsed}
 print('TRAINED',json.dumps({k:result[k]for k in['name','best_step','metrics','elapsed_seconds']}),flush=True)
 return result,model
GRID_AXIS=np.linspace(-1,1,161)
gx,gy=np.meshgrid(GRID_AXIS,GRID_AXIS)
GRID=np.column_stack([gx.ravel(),gy.ravel()])
GRID_LABELS=target(GRID,'diamond')
def main():
 started=time.perf_counter();save('config.json',CONFIG)
 datasets={};plans={};report={'config':CONFIG,'runs':[],'mimic_runs':[]}
 rng=np.random.default_rng(9033);testx=rng.uniform(-1,1,(CONFIG['test_size'],2))
 np.savez_compressed(OUT/'grid.npz',axis=GRID_AXIS,x=GRID,diamond_y=GRID_LABELS,line_y=target(GRID,'line'))
 all_models={}
 for task in ['diamond','line']:
  sizes=CONFIG['sizes']if task=='diamond'else[128]
  for seed in CONFIG['seeds']:
   r=np.random.default_rng(seed+7100);pool=r.uniform(-1,1,(2048,2));devx=r.uniform(-1,1,(CONFIG['validation_size'],2))
   extra=r.uniform(-1,1,(CONFIG['extra_unlabeled'],2))
   datasets[f'{task}_{seed}_pool']=pool;datasets[f'{task}_{seed}_dev_x']=devx;datasets[f'{task}_{seed}_extra_x']=extra
   datasets[f'{task}_{seed}_dev_y']=target(devx,task)
   for n in sizes:
    x=pool[:n].copy();y=target(x,task);devy=target(devx,task);testy=target(testx,task)
    key=f'{task}-{seed}-n{n}'
    plan=np.random.default_rng(seed+8100+n).integers(0,n,(CONFIG['steps'],CONFIG['batch_size']))
    plans[key]=plan;datasets[key+'_x']=x;datasets[key+'_y']=y
    for kind in ['shallow','deep']:
     name=key+'-'+kind;res,model=run(name,kind,seed,x,y,devx,devy,testx,testy,plan)
     report['runs'].append(res);all_models[name]=model;save('results.json',report)
 datasets['test_x']=testx;datasets['test_diamond_y']=target(testx,'diamond');datasets['test_line_y']=target(testx,'line')
 np.savez_compressed(OUT/'data.npz',**datasets);np.savez_compressed(OUT/'batch-plans.npz',**plans)
 for seed in CONFIG['seeds']:
  key=f'diamond-{seed}-n512';teacher=all_models[key+'-deep']
  devx=datasets[f'diamond_{seed}_dev_x'];devy=datasets[f'diamond_{seed}_dev_y'];testy=datasets['test_diamond_y']
  for mode in ['same-inputs','plus-unlabeled']:
   x=datasets[key+'_x'].copy()
   if mode=='plus-unlabeled':x=np.concatenate([x,datasets[f'diamond_{seed}_extra_x']])
   y=target(x,'diamond')
   teacher_targets={}
   for split,xx,yy in [('train',x,y),('dev',devx,devy),('test',testx,testy)]:
    _,teacher_targets[split]=evaluate(teacher,xx,yy)
   plan=plans[key]if mode=='same-inputs'else np.random.default_rng(seed+9100).integers(0,len(x),(CONFIG['steps'],CONFIG['batch_size']))
   name=f'mimic-{seed}-{mode}';plans[name]=plan
   datasets[name+'_x']=x;datasets[name+'_y']=y
   np.savez_compressed(OUT/(name+'-teacher-targets.npz'),**teacher_targets)
   res,model=run(name,'shallow',seed,x,y,devx,devy,testx,testy,plan,teacher_targets)
   res.update(teacher=key+'-deep',labeled_teacher_training_points=512,student_original_labels_used=0,student_teacher_labeled_inputs=len(x),extra_unlabeled_inputs=len(x)-512)
   report['mimic_runs'].append(res);save('results.json',report)
 np.savez_compressed(OUT/'data.npz',**datasets);np.savez_compressed(OUT/'batch-plans.npz',**plans)
 report['executed_training_updates']=(len(report['runs'])+len(report['mimic_runs']))*CONFIG['steps']
 report['elapsed_seconds']=time.perf_counter()-started;save('results.json',report)
 print('FINISHED',json.dumps({'runs':len(report['runs']),'mimic_runs':len(report['mimic_runs']),'updates':report['executed_training_updates'],'seconds':report['elapsed_seconds']}),flush=True)
if __name__=='__main__':main()
