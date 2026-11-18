"""Exact-budget MNIST comparison for MLDS 2018 HW1-1.
Run from the project root with .qa/torch-env/Scripts/python.exe.
"""
from pathlib import Path
import argparse,copy,json,time,datetime
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARCHITECTURES={"one_hidden":[119],"two_hidden":[105,105],"four_hidden":[88,92,91,87]}
def save_json(path,obj):
 Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def prepare_data(out,train_per_class=None,dev_per_class=500):
 raw=np.load("sources/data/keras-mnist-2017/mnist.npz")
 rng=np.random.default_rng(20261115);train_ids=[];dev_ids=[]
 for label in range(10):
  ids=rng.permutation(np.flatnonzero(raw["y_train"]==label))
  dev_ids.extend(ids[:dev_per_class]);rest=ids[dev_per_class:]
  train_ids.extend(rest if train_per_class is None else rest[:train_per_class])
 train_ids=np.asarray(train_ids,dtype=np.int32);dev_ids=np.asarray(dev_ids,dtype=np.int32)
 np.savez_compressed(out/"split.npz",train_indices=train_ids,validation_indices=dev_ids,test_indices=np.arange(len(raw["y_test"]),dtype=np.int32))
 x=torch.from_numpy(raw["x_train"].reshape(-1,784).astype(np.float32)/255.)
 y=torch.from_numpy(raw["y_train"].astype(np.int64))
 xt=torch.from_numpy(raw["x_test"].reshape(-1,784).astype(np.float32)/255.)
 yt=torch.from_numpy(raw["y_test"].astype(np.int64))
 return (x[train_ids],y[train_ids],x[dev_ids],y[dev_ids],xt,yt),train_ids,dev_ids
def make_model(widths,seed):
 torch.manual_seed(seed);layers=[];previous=784
 for h in widths:
  layer=nn.Linear(previous,h);nn.init.kaiming_normal_(layer.weight,nonlinearity="relu");nn.init.zeros_(layer.bias)
  layers.extend([layer,nn.ReLU()]);previous=h
 final=nn.Linear(previous,10);nn.init.xavier_normal_(final.weight);nn.init.zeros_(final.bias);layers.append(final)
 return nn.Sequential(*layers)
def state_arrays(model):
 return {k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}
@torch.no_grad()
def measure(model,x,y,keep_logits=False):
 model.eval();loss=0.;correct=0;outputs=[]
 for start in range(0,len(x),1024):
  z=model(x[start:start+1024]);target=y[start:start+1024]
  loss+=F.cross_entropy(z,target,reduction="sum").item();correct+=(z.argmax(1)==target).sum().item()
  if keep_logits:outputs.append(z.numpy())
 return {"ce":loss/len(x),"accuracy":correct/len(x),"correct":correct,"n":len(x)},np.concatenate(outputs) if keep_logits else None
def run_suite(output="experiments/output/deep-expressivity-2018",epochs=20,seeds=(17,29,43),train_per_class=None,dev_per_class=500,architectures=None):
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 out=Path(output);out.mkdir(parents=True,exist_ok=True)
 data,train_ids,dev_ids=prepare_data(out,train_per_class,dev_per_class);x,y,xv,yv,xt,yt=data
 arch=ARCHITECTURES if architectures is None else architectures
 protocol={"dataset":"MNIST","source":"sources/data/keras-mnist-2017/mnist.npz","normalization":"float32 pixels divided by255","train":len(x),"validation":len(xv),"test":len(xt),"stratified_split_seed":20261115,"validation_per_class":dev_per_class,"architectures":arch,"seeds":list(seeds),"epochs":epochs,"batch_size":256,"batches_per_epoch":int(np.ceil(len(x)/256)),"optimizer":{"name":"Adam","learning_rate":0.001,"betas":[0.9,0.999],"eps":1e-8,"weight_decay":0.0},"initialization":{"hidden":"Kaiming normal for ReLU; bias0","output":"Xavier normal; bias0"},"checkpoint_selection":"lowest validation cross entropy over epochs0..N, strict lower; test evaluated after selection","training_metrics":"full training set evaluated after each epoch; online batch CE is stored separately","batch_order":"one saved permutation per seed/epoch, shared by all architectures","device":"cpu","precision":"float32","parameter_count":94615,"started_at":datetime.datetime.now(datetime.timezone.utc).isoformat()}
 save_json(out/"protocol.json",protocol);runs=[]
 for seed in seeds:
  order_rng=np.random.default_rng(seed+1000);orders=np.stack([order_rng.permutation(len(x)) for _ in range(epochs)]).astype(np.int32)
  np.savez_compressed(out/f"orders-seed-{seed}.npz",orders=orders)
  for name,widths in arch.items():
   start_time=time.perf_counter();model=make_model(widths,seed);count=sum(p.numel() for p in model.parameters())
   assert count==94615,(name,count)
   folder=out/f"{name}-seed-{seed}";folder.mkdir(exist_ok=True)
   optim=torch.optim.Adam(model.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0.)
   history=[];best_ce=float("inf");best_epoch=None;best_state=None;global_step=0;first_step=None
   for epoch in range(epochs+1):
    online_sum=0.;online_n=0
    if epoch:
     model.train()
     for offset in range(0,len(x),256):
      ids=orders[epoch-1,offset:offset+256].astype(np.int64);bx=x[ids];by=y[ids]
      before=state_arrays(model) if global_step==0 else None
      optim.zero_grad(set_to_none=True);logits=model(bx);loss=F.cross_entropy(logits,by);loss.backward()
      if global_step==0:
       first_step={"indices_in_train":ids.copy(),"original_indices":train_ids[ids],"x":bx.numpy().copy(),"y":by.numpy().copy(),"logits":logits.detach().numpy().copy(),"loss":np.array(loss.item()),**{"before_"+k:v for k,v in before.items()},**{"gradient_"+k:p.grad.detach().numpy().copy() for k,p in model.named_parameters()}}
      optim.step();global_step+=1;online_sum+=loss.item()*len(ids);online_n+=len(ids)
      if global_step==1:
       first_step.update({"after_"+k:v for k,v in state_arrays(model).items()})
       for k,p in model.named_parameters():
        first_step["adam_m_"+k]=optim.state[p]["exp_avg"].detach().numpy().copy()
        first_step["adam_v_"+k]=optim.state[p]["exp_avg_sq"].detach().numpy().copy()
       np.savez_compressed(folder/"first-step.npz",**first_step)
    tr,_=measure(model,x,y);dv,_=measure(model,xv,yv)
    row={"epoch":epoch,"updates":global_step,"train":tr,"validation":dv,"online_batch_ce":online_sum/online_n if online_n else None,"elapsed_seconds":time.perf_counter()-start_time};history.append(row)
    np.savez_compressed(folder/f"epoch-{epoch:02d}.npz",**state_arrays(model))
    if dv["ce"]<best_ce:
     best_ce=dv["ce"];best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
    save_json(folder/"history.json",history)
    print(json.dumps({"model":name,"seed":seed,"epoch":epoch,"updates":global_step,"train_ce":tr["ce"],"train_accuracy":tr["accuracy"],"validation_ce":dv["ce"],"validation_accuracy":dv["accuracy"]}),flush=True)
   last_state=copy.deepcopy(model.state_dict());final_val,final_val_logits=measure(model,xv,yv,True);final_test,final_test_logits=measure(model,xt,yt,True)
   model.load_state_dict(best_state);best_train,_=measure(model,x,y);best_val,best_val_logits=measure(model,xv,yv,True);best_test,best_test_logits=measure(model,xt,yt,True)
   np.savez_compressed(folder/"selected.npz",**state_arrays(model));model.load_state_dict(last_state);np.savez_compressed(folder/"last.npz",**state_arrays(model))
   np.savez_compressed(folder/"predictions.npz",validation_labels=yv.numpy(),test_labels=yt.numpy(),selected_validation_logits=best_val_logits,selected_test_logits=best_test_logits,final_validation_logits=final_val_logits,final_test_logits=final_test_logits)
   result={"model":name,"widths":widths,"seed":seed,"parameters":count,"epochs":epochs,"updates":global_step,"selected_epoch":best_epoch,"selected_train":best_train,"selected_validation":best_val,"selected_test":best_test,"final_validation":final_val,"final_test":final_test,"elapsed_seconds":time.perf_counter()-start_time,"folder":folder.as_posix()}
   save_json(folder/"result.json",result);runs.append(result);save_json(out/"results.json",{"protocol":protocol,"runs":runs,"complete":len(runs)==len(seeds)*len(arch)})
 result={"protocol":protocol,"runs":runs,"complete":True,"total_updates":sum(r["updates"] for r in runs),"total_training_examples":len(x)*epochs*len(runs),"completed_at":datetime.datetime.now(datetime.timezone.utc).isoformat()}
 save_json(out/"results.json",result);print(json.dumps({"complete":True,"runs":len(runs),"total_updates":result["total_updates"]}),flush=True);return result
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--output",default="experiments/output/deep-expressivity-2018");p.add_argument("--epochs",type=int,default=20);p.add_argument("--seeds",default="17,29,43");p.add_argument("--train-per-class",type=int);p.add_argument("--dev-per-class",type=int,default=500);a=p.parse_args()
 run_suite(a.output,a.epochs,tuple(map(int,a.seeds.split(","))),a.train_per_class,a.dev_per_class)
