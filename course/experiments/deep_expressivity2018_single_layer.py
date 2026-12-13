"""MNIST single-trainable-layer study, matching trainable parameter budgets."""
from pathlib import Path
import os
os.environ["OMP_NUM_THREADS"]="1";os.environ["MKL_NUM_THREADS"]="1";os.environ["OPENBLAS_NUM_THREADS"]="1"
import json,copy,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1);torch.set_num_interop_threads(1)
OUT=Path("experiments/output/deep-expressivity-2018/single-layer");OUT.mkdir(parents=True,exist_ok=True)
def save(path,data):Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
raw=np.load("sources/data/keras-mnist-2017/mnist.npz");split=np.load("experiments/output/deep-expressivity-2018/split.npz")
train_ids=np.concatenate([split["train_indices"][raw["y_train"][split["train_indices"]]==k][:1200] for k in range(10)])
dev_ids=split["validation_indices"];np.savez_compressed(OUT/"split.npz",train_indices=train_ids,validation_indices=dev_ids)
x=torch.tensor(raw["x_train"].reshape(-1,784)/255.,dtype=torch.float32);y=torch.tensor(raw["y_train"],dtype=torch.long)
xt=torch.tensor(raw["x_test"].reshape(-1,784)/255.,dtype=torch.float32);yt=torch.tensor(raw["y_test"],dtype=torch.long)
xv,yv=x[dev_ids],y[dev_ids];x,y=x[train_ids],y[train_ids]
def model(seed):
 torch.manual_seed(seed);layers=[];previous=784
 for _ in range(6):
  a=nn.Linear(previous,100);nn.init.normal_(a.weight,std=1/np.sqrt(previous));nn.init.zeros_(a.bias);layers += [a,nn.Hardtanh(-1,1)];previous=100
 a=nn.Linear(100,10);nn.init.normal_(a.weight,std=.1);nn.init.zeros_(a.bias);layers.append(a)
 return nn.Sequential(*layers)
def state(m):return {k:v.detach().numpy().copy() for k,v in m.state_dict().items()}
@torch.no_grad()
def measure(m,x,y,logits=False):
 zz=torch.cat([m(b) for b in x.split(1024)]);ce=F.cross_entropy(zz,y).item();correct=(zz.argmax(1)==y).sum().item()
 return {"ce":ce,"accuracy":correct/len(y),"correct":correct,"n":len(y)},zz.numpy() if logits else None
protocol={"source":"Raghu2017 Fig7; original hard-tanh experiment trains one hidden layer, starting from layer2 to equalize parameter count","our_architecture":[784,100,100,100,100,100,100,10],"activation":"hardtanh [-1,1]","initialization":"iid normal variance 1/fan_in; bias0","trainable_layers":[2,4,6],"trainable_parameters":10100,"seeds":[17,29],"train":len(x),"validation":len(xv),"test":len(xt),"epochs":12,"batch_size":256,"optimizer":"Adam lr.001 beta(.9,.999) eps1e-8 wd0","selection":"strict minimum validation CE epochs0..12","frozen":"all other affine layers including output; gradients still pass through frozen layers","purpose":"our smaller actual run inspired by Fig7; six hidden layers and12epochs"}
save(OUT/"protocol.json",protocol);runs=[]
for seed in [17,29]:
 orders=np.stack([np.random.default_rng(seed+4000+ep).permutation(len(x)) for ep in range(12)]);np.savez_compressed(OUT/f"orders-seed-{seed}.npz",orders=orders)
 initial=state(model(seed));np.savez_compressed(OUT/f"initial-seed-{seed}.npz",**initial)
 for layer in [2,4,6]:
  start=time.monotonic();m=model(seed)
  for p in m.parameters():p.requires_grad_(False)
  target=m[2*(layer-1)]
  for p in target.parameters():p.requires_grad_(True)
  count=sum(p.numel() for p in m.parameters() if p.requires_grad);assert count==10100
  opt=torch.optim.Adam(target.parameters(),lr=.001);folder=OUT/f"layer-{layer}-seed-{seed}";folder.mkdir(exist_ok=True)
  hist=[];best=float("inf");best_state=None;updates=0
  for epoch in range(13):
   if epoch:
    for start_batch in range(0,len(x),256):
     ids=orders[epoch-1,start_batch:start_batch+256];opt.zero_grad(set_to_none=True);zz=m(x[ids]);loss=F.cross_entropy(zz,y[ids]);loss.backward()
     if updates==0:
      first={"x":x[ids].numpy(),"y":y[ids].numpy(),"indices":train_ids[ids],"logits":zz.detach().numpy(),"loss":np.array(loss.item()),**{"before_"+k:v for k,v in state(m).items()},**{"gradient_"+k:p.grad.numpy().copy() for k,p in m.named_parameters() if p.requires_grad}}
     opt.step();updates+=1
     if updates==1:
      first.update({"after_"+k:v for k,v in state(m).items()});np.savez_compressed(folder/"first-step.npz",**first)
   tr,_=measure(m,x,y);dv,_=measure(m,xv,yv);hist.append({"epoch":epoch,"updates":updates,"train":tr,"validation":dv})
   if dv["ce"]<best:best=dv["ce"];best_epoch=epoch;best_state=copy.deepcopy(m.state_dict())
  np.savez_compressed(folder/"last.npz",**state(m));m.load_state_dict(best_state);np.savez_compressed(folder/"selected.npz",**state(m));tr,_=measure(m,x,y);dv,zv=measure(m,xv,yv,True);te,zt=measure(m,xt,yt,True)
  np.savez_compressed(folder/"predictions.npz",validation_logits=zv,test_logits=zt,validation_labels=yv.numpy(),test_labels=yt.numpy())
  result={"seed":seed,"trainable_layer":layer,"trainable_parameters":count,"selected_epoch":best_epoch,"updates":updates,"train":tr,"validation":dv,"test":te,"elapsed_seconds":time.monotonic()-start,"folder":folder.as_posix()}
  save(folder/"history.json",hist);save(folder/"result.json",result);runs.append(result);save(OUT/"results.json",{"protocol":protocol,"runs":runs,"complete":len(runs)==6});print(json.dumps(result),flush=True)
d={"protocol":protocol,"runs":runs,"complete":True,"total_updates":sum(r["updates"] for r in runs)};save(OUT/"results.json",d);print(json.dumps({"complete":True,"updates":d["total_updates"]}),flush=True)
