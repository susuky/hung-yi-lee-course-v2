"""Batch size, input sensitivity, and flatness for MLDS2018 Theory3-2.
Run from project root. Training is CPU float32, one thread.
"""
from pathlib import Path
import argparse,copy,json,time,datetime,os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_OUT=Path("experiments/results/generalization-indicator2018")
SIZES=[32,64,128,512,1024]
RATES=[.03,.1]
SEEDS=[17,29,43]
WIDTHS=[784,32,16,10]

def save_json(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def make_model(seed):
    torch.manual_seed(int(seed))
    layers=[]
    for i,(a,b) in enumerate(zip(WIDTHS[:-1],WIDTHS[1:])):
        linear=nn.Linear(a,b)
        if i<2:nn.init.kaiming_normal_(linear.weight,nonlinearity="relu")
        else:nn.init.xavier_normal_(linear.weight)
        nn.init.zeros_(linear.bias);layers.append(linear)
        if i<2:layers.append(nn.ReLU())
    return nn.Sequential(*layers)

def state(m):return {k:v.detach().cpu().numpy().copy() for k,v in m.state_dict().items()}

def load_state(m,path):
    a=np.load(path)
    m.load_state_dict({k:torch.from_numpy(a[k]) for k in m.state_dict()})

def prepare_data(out,train_per_class=600,validation_per_class=100,split_seed=2026111503):
    raw=np.load("sources/data/keras-mnist-2017/mnist.npz")
    rng=np.random.default_rng(split_seed);train=[];val=[]
    for label in range(10):
        ids=rng.permutation(np.flatnonzero(raw["y_train"]==label))
        train.extend(ids[:train_per_class]);val.extend(ids[train_per_class:train_per_class+validation_per_class])
    train=np.array(train,dtype=np.int32);val=np.array(val,dtype=np.int32)
    np.savez_compressed(out/"inputs.npz",train_images=raw["x_train"][train],train_labels=raw["y_train"][train],
        validation_images=raw["x_train"][val],validation_labels=raw["y_train"][val],
        test_images=raw["x_test"],test_labels=raw["y_test"],train_indices=train,validation_indices=val,
        test_indices=np.arange(len(raw["y_test"]),dtype=np.int32))
    return load_data(out)

def load_data(out):
    a=np.load(Path(out)/"inputs.npz")
    result={}
    for name in ["train","validation","test"]:
        x=torch.from_numpy(a[name+"_images"].reshape(-1,784).astype(np.float32)/255.)
        y=torch.from_numpy(a[name+"_labels"].astype(np.int64))
        result[name]=(x,y)
    return result

@torch.no_grad()
def measure(m,x,y,keep=False):
    m.eval();zs=torch.cat([m(b) for b in x.split(1024)])
    # Metrics in float64, from the actual float32 network outputs.
    z=zs.numpy();zd=z.astype(np.float64);zz=zd-zd.max(1,keepdims=True)
    lognorm=np.log(np.exp(zz).sum(1));ce=lognorm-zz[np.arange(len(y)),y.numpy()]
    pred=z.argmax(1);correct=int((pred==y.numpy()).sum())
    return {"ce":float(ce.mean()),"accuracy":correct/len(y),"correct":correct,"n":len(y)},z if keep else None

def checkpoint_measure(m,data,keep=False):
    metrics={};arrays={}
    for name,(x,y) in data.items():
        metrics[name],z=measure(m,x,y,keep)
        if keep:arrays[name+"_logits"]=z
    return metrics,arrays

def config_name(batch,rate,seed):
    return f"b{batch}-lr{str(rate).replace('.','p')}-s{seed}"

def one_training(out,data,batch,rate,seed,epochs,orders):
    name=config_name(batch,rate,seed);folder=out/name;folder.mkdir(parents=True,exist_ok=True)
    m=make_model(seed);opt=torch.optim.SGD(m.parameters(),lr=rate,momentum=.9,dampening=0,weight_decay=0,nesterov=False)
    x,y=data["train"];history=[];states=[];step_losses=[];step_gradient_norms=[];best=float("inf")
    best_state=None;best_epoch=None;updates=0;started=time.perf_counter()
    for epoch in range(epochs+1):
        if epoch:
            m.train()
            for offset in range(0,len(x),batch):
                ids=orders[epoch-1,offset:offset+batch].astype(np.int64)
                opt.zero_grad(set_to_none=True);z=m(x[ids]);loss=F.cross_entropy(z,y[ids]);loss.backward()
                step_losses.append(loss.item());step_gradient_norms.append(float(torch.sqrt(sum((p.grad*p.grad).sum() for p in m.parameters()))))
                if updates==0:
                    first={"indices_in_train":ids,"labels":y[ids].numpy(),"logits":z.detach().numpy(),
                        "loss":np.array(loss.item()),**{"before_"+k:v for k,v in state(m).items()},
                        **{"gradient_"+k:p.grad.detach().numpy().copy() for k,p in m.named_parameters()}}
                opt.step();updates+=1
                if updates==1:
                    first.update({"after_"+k:v for k,v in state(m).items()})
                    first.update({"momentum_"+k:opt.state[p]["momentum_buffer"].detach().numpy().copy() for k,p in m.named_parameters()})
                    np.savez_compressed(folder/"first-step.npz",**first)
        metrics,_=checkpoint_measure(m,data)
        history.append({"epoch":epoch,"updates":updates,**metrics})
        states.append(state(m))
        if metrics["validation"]["ce"]<best:
            best=metrics["validation"]["ce"];best_epoch=epoch;best_state=copy.deepcopy(m.state_dict())
        if epoch in [0,5,10,15,20,epochs]:
            print(json.dumps({"run":name,"epoch":epoch,"updates":updates,"train_ce":metrics["train"]["ce"],
                "train_accuracy":metrics["train"]["accuracy"],"validation_ce":metrics["validation"]["ce"]}),flush=True)
    np.savez_compressed(folder/"epochs.npz",**{k:np.stack([s[k] for s in states]) for k in states[0]})
    np.savez_compressed(folder/"final.npz",**state(m))
    np.savez_compressed(folder/"momentum-final.npz",**{k:opt.state[p]["momentum_buffer"].detach().numpy() for k,p in m.named_parameters()})
    final_metrics,final_arrays=checkpoint_measure(m,data,True)
    np.savez_compressed(folder/"predictions-final.npz",**final_arrays)
    m.load_state_dict(best_state);np.savez_compressed(folder/"selected.npz",**state(m))
    selected_metrics,selected_arrays=checkpoint_measure(m,data,True)
    np.savez_compressed(folder/"predictions-selected.npz",**selected_arrays)
    np.savez_compressed(folder/"steps.npz",loss=np.array(step_losses),gradient_norm=np.array(step_gradient_norms))
    result={"name":name,"batch_size":batch,"learning_rate":rate,"seed":seed,"epochs":epochs,"updates":updates,
        "examples_seen":epochs*len(x),"parameters":sum(p.numel() for p in m.parameters()),"selected_epoch":best_epoch,
        "final":final_metrics,"selected":selected_metrics,"folder":folder.as_posix(),"elapsed_seconds":time.perf_counter()-started}
    save_json(folder/"history.json",history);save_json(folder/"result.json",result);return result

def run_main(out=DEFAULT_OUT,epochs=25,seeds=SEEDS,sizes=SIZES,rates=RATES,train_per_class=600,validation_per_class=100):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    data=prepare_data(out,train_per_class,validation_per_class)
    protocol={"dataset":"MNIST","source":"sources/data/keras-mnist-2017/mnist.npz","input_pixels":"float32 raw uint8 /255, flattened28x28",
        "split_seed":2026111503,"train_per_class":train_per_class,"validation_per_class":validation_per_class,
        "train":len(data["train"][0]),"validation":len(data["validation"][0]),"test":len(data["test"][0]),
        "architecture":WIDTHS,"activation":"ReLU after first two affine layers; biases included","parameters":25818,
        "initialization":"Kaiming normal hidden, Xavier normal output, zero bias; identical within seed",
        "optimizer":{"name":"SGD","momentum":.9,"dampening":0,"weight_decay":0,"nesterov":False},
        "batch_sizes":list(sizes),"learning_rates":list(rates),"epochs":epochs,"seeds":list(seeds),
        "orders":"saved permutation for each seed/epoch, shared across all ten approaches; last partial batch retained",
        "selection":"strict minimum validation CE over every epoch0..N; test does not select settings/checkpoints",
        "analysis_checkpoint":"final epoch for primary batch/sensitivity/curvature comparison; selected also saved",
        "budget":"same epochs/examples; updates explicitly reported; matched-update continuation is separate",
        "device":"CPU","precision":"float32; metrics float64 from saved logits","threads":1,"torch_version":torch.__version__,
        "started_at":datetime.datetime.now(datetime.timezone.utc).isoformat()}
    save_json(out/"protocol.json",protocol);runs=[];expected=len(seeds)*len(sizes)*len(rates)
    for seed in seeds:
        rng=np.random.default_rng(seed+7000);orders=np.stack([rng.permutation(len(data["train"][0])) for _ in range(epochs)]).astype(np.int32)
        np.savez_compressed(out/f"orders-s{seed}.npz",orders=orders)
        for batch in sizes:
            for rate in rates:
                runs.append(one_training(out,data,batch,rate,seed,epochs,orders))
                save_json(out/"results.json",{"protocol":protocol,"runs":runs,"complete":len(runs)==expected,"total_updates":sum(x["updates"] for x in runs)})
    print(json.dumps({"stage":"main_complete","runs":len(runs),"updates":sum(x["updates"] for x in runs)}),flush=True)
    return {"protocol":protocol,"runs":runs}

def run_extended(out=DEFAULT_OUT,target_updates=2350):
    out=Path(out);main=json.loads((out/"results.json").read_text(encoding="utf-8"));data=load_data(out)
    x,y=data["train"];runs=[]
    for seed in SEEDS:
        original=next(r for r in main["runs"] if r["seed"]==seed and r["batch_size"]==1024 and r["learning_rate"]==.1)
        folder=out/("extended-"+config_name(1024,.1,seed));folder.mkdir(exist_ok=True)
        m=make_model(seed);load_state(m,Path(original["folder"])/"final.npz")
        opt=torch.optim.SGD(m.parameters(),lr=.1,momentum=.9,dampening=0,weight_decay=0,nesterov=False)
        buf=np.load(Path(original["folder"])/"momentum-final.npz")
        for k,p in m.named_parameters():opt.state[p]["momentum_buffer"]=torch.from_numpy(buf[k].copy())
        rng=np.random.default_rng(seed+7000);n_epochs=int(np.ceil(target_updates/int(np.ceil(len(x)/1024))))
        orders=np.stack([rng.permutation(len(x)) for _ in range(n_epochs)]).astype(np.int32)
        old_orders=np.load(out/f"orders-s{seed}.npz")["orders"]
        assert np.array_equal(orders[:len(old_orders)],old_orders)
        np.savez_compressed(folder/"orders.npz",orders=orders)
        history=json.loads((Path(original["folder"])/"history.json").read_text(encoding="utf-8"))
        updates=original["updates"];examples=original["examples_seen"];extra_losses=[];states=[];state_epochs=[]
        best=min(history,key=lambda h:h["validation"]["ce"]);best_ce=best["validation"]["ce"];best_epoch=best["epoch"]
        best_np=np.load(Path(original["folder"])/"selected.npz");best_state={k:torch.from_numpy(best_np[k].copy()) for k in m.state_dict()}
        for ep in range(original["epochs"],n_epochs):
            for offset in range(0,len(x),1024):
                if updates>=target_updates:break
                ids=orders[ep,offset:offset+1024].astype(np.int64)
                opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(x[ids]),y[ids]);loss.backward();opt.step()
                updates+=1;examples+=len(ids);extra_losses.append(loss.item())
            tr,_=measure(m,*data["train"]);dv,_=measure(m,*data["validation"])
            row={"epoch":ep+1,"updates":updates,"examples_seen":examples,"train":tr,"validation":dv}
            if (ep+1)%25==0 or updates==target_updates:
                row["test"],_=measure(m,*data["test"])
                print(json.dumps({"run":folder.name,"epoch":ep+1,"updates":updates,"train_ce":tr["ce"],"validation_ce":dv["ce"]}),flush=True)
            history.append(row);states.append(state(m));state_epochs.append(ep+1)
            if dv["ce"]<best_ce:best_ce=dv["ce"];best_epoch=ep+1;best_state=copy.deepcopy(m.state_dict())
        np.savez_compressed(folder/"epochs.npz",epoch=np.array(state_epochs),**{k:np.stack([s[k] for s in states]) for k in states[0]})
        np.savez_compressed(folder/"final.npz",**state(m));met,arr=checkpoint_measure(m,data,True)
        np.savez_compressed(folder/"predictions-final.npz",**arr);m.load_state_dict(best_state)
        np.savez_compressed(folder/"selected.npz",**state(m));sel,arr=checkpoint_measure(m,data,True)
        np.savez_compressed(folder/"predictions-selected.npz",**arr);np.savez_compressed(folder/"steps-extra.npz",loss=np.array(extra_losses))
        r={"seed":seed,"batch_size":1024,"learning_rate":.1,"updates":updates,"additional_updates":len(extra_losses),
            "examples_seen":examples,"effective_epochs":examples/len(x),"matched_small_batch":config_name(64,.1,seed),
            "start_from":original["folder"],"folder":folder.as_posix(),"selected_epoch":best_epoch,"final":met,"selected":sel}
        save_json(folder/"history.json",history);save_json(folder/"result.json",r);runs.append(r)
        save_json(out/"extended-results.json",{"runs":runs,"target_updates":target_updates,"complete":len(runs)==len(SEEDS),"total_additional_updates":sum(r["additional_updates"] for r in runs)})
    print(json.dumps({"stage":"extended_complete","runs":len(runs),"additional_updates":sum(r["additional_updates"] for r in runs)}),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--mode",choices=["main","extended"],default="main");ap.add_argument("--out",default=str(DEFAULT_OUT));args=ap.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if args.mode=="main":run_main(args.out)
    else:run_extended(args.out)
