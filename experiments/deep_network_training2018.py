"""MLDS 2018 ForDeep: nine controlled deep-network training routes.
Execute from the project root. Each saved checkpoint is an actual CPU float32 run.
"""
from pathlib import Path
import os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
import argparse, copy, datetime, json, math, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OUT=Path("experiments/results/deep-network-training2018")
ROUTES=["relu_he","relu_bn","selu_lecun","selu_smallinit","selu_dropout",
        "selu_alphadropout","highway_carry","highway_neutral","residual_bn"]
SEEDS=[17,29,43]
ALPHA=1.6732632423543772
SCALE=1.0507009873554805
ALPHA_NEG=-ALPHA*SCALE

def save_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def state(model):
    return {k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}

def restore(model, values):
    model.load_state_dict({k:torch.from_numpy(np.array(values[k],copy=True)) for k in model.state_dict()})

def prepare_data(out,train_per_class=600,val_per_class=100):
    raw=np.load("sources/data/keras-mnist-2017/mnist.npz")
    rng=np.random.default_rng(2026111522)
    tri=[];vai=[]
    for label in range(10):
        ids=rng.permutation(np.flatnonzero(raw["y_train"]==label))
        tri.extend(ids[:train_per_class]);vai.extend(ids[train_per_class:train_per_class+val_per_class])
    tri=np.array(tri,dtype=np.int32);vai=np.array(vai,dtype=np.int32)
    train_raw=raw["x_train"][tri].astype(np.float64)/255.
    mean=float(train_raw.mean());std=float(train_raw.std())
    probe=np.random.default_rng(2026111523).permutation(len(tri))[:256].astype(np.int32)
    np.savez_compressed(out/"inputs.npz",train_images=raw["x_train"][tri],train_labels=raw["y_train"][tri],
        validation_images=raw["x_train"][vai],validation_labels=raw["y_train"][vai],
        test_images=raw["x_test"],test_labels=raw["y_test"],train_indices=tri,validation_indices=vai,
        train_pixel_mean=mean,train_pixel_std=std,probe_indices=probe)
    return mean,std

def load_data(out):
    a=np.load(Path(out)/"inputs.npz");data={}
    mean=float(a["train_pixel_mean"]);std=float(a["train_pixel_std"])
    for split in ["train","validation","test"]:
        x=(a[split+"_images"].reshape(-1,784).astype(np.float64)/255.-mean)/std
        data[split]=(torch.from_numpy(x.astype(np.float32)),torch.from_numpy(a[split+"_labels"].astype(np.int64)))
    return data,a["probe_indices"]

class DeepNetwork(nn.Module):
    def __init__(self,route,seed,width=48,depth=31):
        super().__init__()
        self.route=route;self.width=width;self.depth=depth;self.drop_p=.1
        rng=np.random.default_rng(seed)
        dims=[784]+[width]*depth
        self.layers=nn.ModuleList([nn.Linear(a,b) for a,b in zip(dims[:-1],dims[1:])])
        for layer in self.layers:
            unit=rng.normal(size=tuple(layer.weight.shape))
            scale=.05 if route=="selu_smallinit" else math.sqrt((1. if route.startswith("selu") else 2.)/layer.in_features)
            with torch.no_grad():
                layer.weight.copy_(torch.from_numpy((unit*scale).astype(np.float32)));layer.bias.zero_()
        self.output=nn.Linear(width,10)
        with torch.no_grad():
            self.output.weight.copy_(torch.from_numpy((rng.normal(size=(10,width))/math.sqrt(width)).astype(np.float32)))
            self.output.bias.zero_()
        self.norms=nn.ModuleList([nn.BatchNorm1d(width,eps=1e-5,momentum=.1) for _ in range(depth)]) if route in ["relu_bn","residual_bn"] else nn.ModuleList()
        self.gates=nn.ModuleList()
        if route.startswith("highway"):
            grng=np.random.default_rng(seed+2000)
            self.gates=nn.ModuleList([nn.Linear(width,width) for _ in range(depth-1)])
            for gate in self.gates:
                with torch.no_grad():
                    gate.weight.copy_(torch.from_numpy((grng.normal(size=(width,width))/math.sqrt(width)).astype(np.float32)))
                    gate.bias.fill_(-3. if route=="highway_carry" else 0.)
        self.dropout_rng=torch.Generator().manual_seed(seed+8000)

    def forward(self,x,trace=False,lesion=None):
        tr={}
        def keep(name,t):
            if trace:
                tr[name]=t
                if t.requires_grad:t.retain_grad()
            return t
        if self.route=="residual_bn":
            z=keep("z_00",self.layers[0](x))
            a=keep("a_00",F.relu(self.norms[0](z)))
            for j in range(1,self.depth,2):
                old=a
                z=keep(f"z_{j:02}",self.layers[j](a))
                a=keep(f"a_{j:02}",F.relu(self.norms[j](z)))
                z=keep(f"z_{j+1:02}",self.layers[j+1](a))
                a=keep(f"a_{j+1:02}",F.relu(old+self.norms[j+1](z)))
        else:
            a=x
            for j,layer in enumerate(self.layers):
                old=a
                z=keep(f"z_{j:02}",layer(a))
                if self.route.startswith("selu"):a=F.selu(z)
                else:a=F.relu(self.norms[j](z) if len(self.norms) else z)
                if self.route.startswith("highway") and j>0:
                    t=keep(f"gate_{j:02}",torch.sigmoid(self.gates[j-1](old)))
                    if lesion==j:t=torch.zeros_like(t)
                    a=t*a+(1-t)*old
                if self.training and self.route in ["selu_dropout","selu_alphadropout"]:
                    mask=torch.rand(a.shape,generator=self.dropout_rng)>=self.drop_p
                    if trace:tr[f"mask_{j:02}"]=mask
                    if self.route=="selu_dropout":a=a*mask/(1-self.drop_p)
                    else:
                        q=1-self.drop_p
                        aa=1/math.sqrt(q+q*(1-q)*ALPHA_NEG**2)
                        bb=-aa*(1-q)*ALPHA_NEG
                        a=aa*torch.where(mask,a,torch.full_like(a,ALPHA_NEG))+bb
                a=keep(f"a_{j:02}",a)
        logits=self.output(a)
        return (logits,tr) if trace else logits

def metrics_from_logits(z,y):
    zz=z.astype(np.float64);zz-=zz.max(1,keepdims=True)
    ce=np.log(np.exp(zz).sum(1))-zz[np.arange(len(y)),y]
    correct=int((z.argmax(1)==y).sum())
    return {"ce":float(ce.mean()),"accuracy":correct/len(y),"correct":correct,"n":len(y)}

@torch.no_grad()
def evaluate(model,x,y,keep=False,lesion=None):
    model.eval()
    z=torch.cat([model(b,lesion=lesion) for b in x.split(512)]).numpy()
    return metrics_from_logits(z,y.numpy()),z if keep else None

def diagnostics(model,data,probe):
    model.eval();model.zero_grad(set_to_none=True)
    x,y=data["train"];z,tr=model(x[probe],trace=True)
    loss=F.cross_entropy(z,y[probe]);loss.backward()
    arrays={"indices_in_train":probe,"logits":z.detach().numpy(),"loss":np.array(loss.item())}
    for k,v in tr.items():
        a=v.detach().numpy()
        arrays[k]=a
        arrays[k+"_mean"]=a.mean(axis=0)
        arrays[k+"_variance"]=a.var(axis=0)
        if v.grad is not None:arrays[k+"_gradient"]=v.grad.detach().numpy().copy()
    arrays.update({"parameter_gradient_"+k:p.grad.detach().numpy().copy() for k,p in model.named_parameters() if p.grad is not None})
    model.zero_grad(set_to_none=True)
    return arrays

def train_one(route,seed,out,data,probe,orders,epochs,width,depth):
    folder=out/f"{route}-s{seed}";folder.mkdir(parents=True,exist_ok=True)
    model=DeepNetwork(route,seed,width,depth)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0,amsgrad=False,foreach=False)
    x,y=data["train"];history=[];states=[];losses=[];gradnorms=[];updates=0
    best=math.inf;best_state=None;best_epoch=None;started=time.perf_counter()
    np.savez_compressed(folder/"initial.npz",**state(model))
    for epoch in range(epochs+1):
        if epoch:
            model.train()
            for start in range(0,len(x),64):
                ids=orders[epoch-1,start:start+64].astype(np.int64)
                optimizer.zero_grad(set_to_none=True)
                before=state(model) if updates==0 else None
                if updates==0:logits,tr=model(x[ids],trace=True)
                else:logits=model(x[ids])
                loss=F.cross_entropy(logits,y[ids]);loss.backward()
                losses.append(float(loss.item()))
                gradnorms.append(math.sqrt(sum(float((p.grad.double()**2).sum()) for p in model.parameters() if p.grad is not None)))
                if updates==0:
                    first={"indices_in_train":ids,"inputs":x[ids].numpy(),"labels":y[ids].numpy(),"logits":logits.detach().numpy(),
                        "loss":np.array(loss.item()),**{"before_"+k:v for k,v in before.items()},
                        **{"gradient_"+k:p.grad.detach().numpy().copy() for k,p in model.named_parameters() if p.grad is not None}}
                    for k,v in tr.items():
                        first["trace_"+k]=v.detach().numpy()
                        if v.grad is not None:first["trace_gradient_"+k]=v.grad.detach().numpy().copy()
                optimizer.step();updates+=1
                if updates==1:
                    first.update({"after_"+k:v for k,v in state(model).items()})
                    for k,p in model.named_parameters():
                        first["adam_m_"+k]=optimizer.state[p]["exp_avg"].detach().numpy().copy()
                        first["adam_v_"+k]=optimizer.state[p]["exp_avg_sq"].detach().numpy().copy()
                    np.savez_compressed(folder/"first-step.npz",**first)
        train_metric,_=evaluate(model,*data["train"]);val_metric,_=evaluate(model,*data["validation"])
        row={"epoch":epoch,"updates":updates,"train":train_metric,"validation":val_metric}
        history.append(row);states.append(state(model))
        if val_metric["ce"]<best:
            best=val_metric["ce"];best_state=state(model);best_epoch=epoch
        save_json(folder/"history.json",history)
        if epoch in [0,4,epochs]:
            print(json.dumps({"route":route,"seed":seed,"epoch":epoch,"updates":updates,
                              "train_ce":train_metric["ce"],"validation_accuracy":val_metric["accuracy"]}),flush=True)
    np.savez_compressed(folder/"epochs.npz",**{k:np.stack([s[k] for s in states]) for k in states[0]})
    np.savez_compressed(folder/"final.npz",**state(model))
    adam={}
    for k,p in model.named_parameters():
        adam["m_"+k]=optimizer.state[p]["exp_avg"].detach().numpy()
        adam["v_"+k]=optimizer.state[p]["exp_avg_sq"].detach().numpy()
    np.savez_compressed(folder/"adam-final.npz",**adam)
    np.savez_compressed(folder/"steps.npz",loss=np.array(losses),gradient_norm=np.array(gradnorms))
    report={"route":route,"seed":seed,"width":width,"hidden_affine_layers":depth,
        "parameters":sum(p.numel() for p in model.parameters()),"epochs":epochs,"updates":updates,
        "examples_seen":epochs*len(x),"selected_epoch":best_epoch,"folder":folder.as_posix()}
    for label,values in [("final",state(model)),("selected",best_state)]:
        restore(model,values)
        scores={};zs={}
        for split,(xx,yy) in data.items():
            scores[split],zs[split+"_logits"]=evaluate(model,xx,yy,True)
        np.savez_compressed(folder/f"predictions-{label}.npz",**zs)
        np.savez_compressed(folder/f"{label}.npz",**state(model))
        report[label]=scores
    np.savez_compressed(folder/"selected-diagnostics.npz",**diagnostics(model,data,probe))
    if route.startswith("highway"):
        lesions=[]
        for layer in range(1,depth):
            met,_=evaluate(model,*data["validation"],lesion=layer)
            lesions.append({"layer":layer,**met,"ce_difference":met["ce"]-report["selected"]["validation"]["ce"]})
        save_json(folder/"lesions-validation.json",lesions)
    report["elapsed_seconds"]=time.perf_counter()-started
    save_json(folder/"result.json",report)
    return report

def seed_worker(seed,out,epochs,width,depth,routes):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    out=Path(out);data,probe=load_data(out)
    rng=np.random.default_rng(seed+7000)
    orders=np.stack([rng.permutation(len(data["train"][0])) for _ in range(epochs)]).astype(np.int32)
    np.savez_compressed(out/f"orders-s{seed}.npz",orders=orders)
    runs=[]
    for route in routes:
        runs.append(train_one(route,seed,out,data,probe,orders,epochs,width,depth))
        save_json(out/f"results-s{seed}.json",{"runs":runs,"complete":len(runs)==len(routes)})
    return runs

def run(out=OUT,epochs=8,width=48,depth=31,seeds=SEEDS,routes=ROUTES,workers=3,train_per_class=600,val_per_class=100):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    mean,std=prepare_data(out,train_per_class,val_per_class)
    protocol={"dataset":"MNIST","source":"sources/data/keras-mnist-2017/mnist.npz","split_seed":2026111522,
        "train":train_per_class*10,"validation":val_per_class*10,"test":10000,
        "preprocessing":"uint8 /255 then subtract scalar train-pixel mean and divide scalar train-pixel population std; float64 preprocessing cast to float32",
        "train_pixel_mean":mean,"train_pixel_std":std,
        "architecture":{"input":784,"hidden_width":width,"hidden_affine_layers":depth,"classes":10,
            "highway_blocks":depth-1,"residual_blocks":(depth-1)//2,
            "residual":"plain affine+BN+ReLU input, then two-affine BN blocks with ReLU after first affine and after addition"},
        "routes":routes,"seeds":seeds,"epochs":epochs,"batch_size":64,
        "optimizer":{"name":"Adam","lr":.001,"betas":[.9,.999],"eps":1e-8,"weight_decay":0,"amsgrad":False,"foreach":False},
        "initialization":"same normal variates for corresponding affine/output weights within seed; He std sqrt(2/fan_in) for ReLU/BN/Highway/Residual, LeCun std sqrt(1/fan_in) for SELU except fixed std .05 route; zero affine bias",
        "gate_initialization":"separate shared normal tape std sqrt(1/width), transform bias -3 for carry and 0 for neutral",
        "dropout":"p=.1 after every SELU hidden layer; same saved-seed uniform tape for inverted and alpha dropout; generator seed+8000",
        "batch_normalization":{"eps":1e-5,"momentum":.1,"gamma_init":1,"beta_init":0,"running_mean_init":0,"running_var_init":1},
        "orders":"per-seed RNG(seed+7000), shared across routes; last batch retained",
        "selection":"strict minimum validation cross-entropy including epoch0; main results use selected checkpoints and explicitly show final",
        "training_statistics":"per-update actual train-mode minibatch CE; each epoch training/validation metrics use eval mode; test only after training",
        "diagnostics":"fixed 256 training examples, selected checkpoint eval mode, retained activations and gradients; highway lesions force one entire transform gate to zero and evaluate all validation examples",
        "precision":"CPU float32 forward/backward, float64 metrics from saved float32 logits",
        "torch_version":torch.__version__,"workers":workers,"threads_per_worker":1,"started_at":datetime.datetime.now(datetime.timezone.utc).isoformat()}
    save_json(out/"protocol.json",protocol)
    results=[]
    if workers==1:
        for seed in seeds:results.extend(seed_worker(seed,out,epochs,width,depth,routes))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs=[pool.submit(seed_worker,s,out,epochs,width,depth,routes) for s in seeds]
            for future in as_completed(jobs):
                results.extend(future.result())
                save_json(out/"results.json",{"protocol":protocol,"runs":results,"complete":len(results)==len(seeds)*len(routes),"total_updates":sum(r["updates"] for r in results)})
    results.sort(key=lambda r:(r["seed"],routes.index(r["route"])))
    summary={"protocol":protocol,"runs":results,"complete":True,"total_updates":sum(r["updates"] for r in results)}
    save_json(out/"results.json",summary)
    print(json.dumps({"stage":"complete","runs":len(results),"updates":summary["total_updates"]}),flush=True)
    return summary

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--out",default=str(OUT));parser.add_argument("--epochs",type=int,default=8)
    parser.add_argument("--width",type=int,default=48);parser.add_argument("--depth",type=int,default=31)
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS);parser.add_argument("--routes",nargs="+",default=ROUTES)
    parser.add_argument("--workers",type=int,default=3);parser.add_argument("--train-per-class",type=int,default=600);parser.add_argument("--val-per-class",type=int,default=100)
    args=parser.parse_args()
    run(Path(args.out),args.epochs,args.width,args.depth,args.seeds,args.routes,args.workers,args.train_per_class,args.val_per_class)
