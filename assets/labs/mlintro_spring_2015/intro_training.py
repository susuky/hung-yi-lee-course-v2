"""Paired width/depth experiments for the Spring 2015 introduction.
All inputs, batches, float64 parameters, gradients and Adam moments are saved.
"""
from pathlib import Path
import argparse
import json
import math
import time
import numpy as np
import torch

DEFAULT_CONFIG = {
    "seed": 20261122, "init_seed": 137, "batch_seed": 541,
    "train_sizes": [128,512,2048], "valid_n":1024, "test_n":1024, "grid_side":81,
    "steps":2000, "eval_every":50, "batch_size":64,
    "learning_rate":.01, "beta1":.9, "beta2":.999, "epsilon":1e-8,
    "threads":1,
    "architectures":[
        {"id":"linear","hidden":[]},
        {"id":"shallow35","hidden":[35]},
        {"id":"deep7","hidden":[7,7,7]},
        {"id":"shallow119","hidden":[119]},
        {"id":"deep14","hidden":[14,14,14]}],
    "probe_indices":list(range(8)),
}
def labels(X):
    X=np.asarray(X,dtype=np.float64)
    u=X[...,0]+X[...,1];v=X[...,0]-X[...,1]
    return (np.cos(2*np.pi*u)*np.cos(2*np.pi*v)<0).astype(np.int64)
def save_json(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
def make_data(config):
    seed=int(config["seed"]);out={}
    counts={"train_pool":max(config["train_sizes"]),"valid":config["valid_n"],"test":config["test_n"]}
    for j,(split,n) in enumerate(counts.items()):
        X=np.random.default_rng(seed+j).uniform(-1,1,(n,2))
        out[split+"_X"]=X;out[split+"_y"]=labels(X)
    axis=np.linspace(-1.,1.,config["grid_side"])
    xx,yy=np.meshgrid(axis,axis,indexing="xy")
    out["grid_X"]=np.column_stack([xx.ravel(),yy.ravel()])
    out["grid_y"]=labels(out["grid_X"]);out["grid_axis"]=axis
    return out
def make_specs(hidden):
    sizes=[2]+list(hidden)+[1];specs=[];start=0
    for i,(a,b) in enumerate(zip(sizes[:-1],sizes[1:])):
        specs.append({"name":f"W{i}","shape":[a,b],"start":start,"end":start+a*b});start+=a*b
        specs.append({"name":f"b{i}","shape":[b],"start":start,"end":start+b});start+=b
    return sizes,specs,start
def initial_parameters(specs,seed):
    rng=np.random.default_rng(seed);values=[]
    last_layer=len(specs)//2-1
    for spec in specs:
        shape=spec["shape"]
        if spec["name"].startswith("W"):
            layer=int(spec["name"][1:])
            scale=math.sqrt((2. if layer<last_layer else 1.)/shape[0])
            values.append(rng.normal(0,scale,shape).ravel())
        else:values.append(np.zeros(shape,dtype=np.float64))
    return np.concatenate(values)
def unpack(theta,specs):
    return [theta[s["start"]:s["end"]].reshape(s["shape"]) for s in specs]
def forward(theta,specs,X,all_layers=False):
    arr=unpack(theta,specs);a=X;acts=[a];zs=[]
    for i in range(0,len(arr),2):
        z=a@arr[i]+arr[i+1];zs.append(z)
        a=torch.relu(z) if i<len(arr)-2 else z
        acts.append(a)
    return (a[:,0],acts,zs) if all_layers else a[:,0]
def metrics(logits,y):
    z=np.asarray(logits,dtype=np.float64);y=np.asarray(y,dtype=np.int64)
    prediction=(z>=0).astype(np.int64);wrong=prediction!=y
    return {"bce":float(np.mean(np.logaddexp(0,z)-y*z)),
            "error_rate":float(np.mean(wrong)),"errors":int(wrong.sum()),
            "accuracy":float(np.mean(~wrong)),"n":len(y),
            "tp":int(((prediction==1)&(y==1)).sum()),
            "fp":int(((prediction==1)&(y==0)).sum()),
            "tn":int(((prediction==0)&(y==0)).sum()),
            "fn":int(((prediction==0)&(y==1)).sum())}
def evaluation(theta,specs,splits):
    out={};raw={}
    with torch.no_grad():
        for name,(X,y) in splits.items():
            logits=forward(theta,specs,X).numpy()
            raw[name]=logits;out[name]=metrics(logits,y)
    return out,raw
def probes(theta,specs,X,y):
    x=torch.tensor(X,dtype=torch.float64,requires_grad=True)
    z,acts,zs=forward(theta,specs,x,True);q=torch.sigmoid(z)
    gp=torch.autograd.grad(q.sum(),x,retain_graph=True)[0]
    loss=torch.nn.functional.binary_cross_entropy_with_logits(z,torch.tensor(y,dtype=torch.float64),reduction="sum")
    gl=torch.autograd.grad(loss,x)[0]
    out={"X":np.asarray(X),"y":np.asarray(y),"logits":z.detach().numpy(),
         "probability":q.detach().numpy(),"input_gradient_probability":gp.numpy(),
         "input_gradient_individual_bce":gl.numpy()}
    for i,a in enumerate(acts):out[f"activation_{i}"]=a.detach().numpy()
    for i,a in enumerate(zs):out[f"preactivation_{i}"]=a.detach().numpy()
    return out
def run_training(output_dir,config=None):
    cfg=json.loads(json.dumps(DEFAULT_CONFIG))
    if config:cfg.update(config)
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(int(cfg["threads"]));torch.set_default_dtype(torch.float64)
    cfg["dtype"]="float64"
    cfg["target"]="1[cos(2*pi*(x+y))*cos(2*pi*(x-y)) < 0], x,y independently Uniform[-1,1]"
    cfg["prediction"]="logit >= 0 means class 1"
    cfg["selection"]=f"minimum validation BCE at step0 and every {cfg['eval_every']} updates plus final step; earlier step on an exact tie"
    cfg["batch_sampling"]="with replacement; one saved batch index matrix per train size, shared by all architectures"
    cfg["initialization"]="NumPy normal weights, hidden std sqrt(2/fan_in), output sqrt(1/fan_in), zero biases; same architecture has identical initialization across train sizes"
    save_json(out/"config.json",cfg)
    dataset=make_data(cfg);np.savez_compressed(out/"data.npz",**dataset)
    batches={}
    for n in cfg["train_sizes"]:
        batches[f"n{n}"]=np.random.default_rng(cfg["batch_seed"]+n).integers(0,n,(cfg["steps"],cfg["batch_size"]),dtype=np.int64)
    np.savez_compressed(out/"batches.npz",**batches)
    records=[];start_all=time.perf_counter()
    for arch_index,arch in enumerate(cfg["architectures"]):
        sizes,specs,parameter_count=make_specs(arch["hidden"])
        init=initial_parameters(specs,cfg["init_seed"]+arch_index)
        for n in cfg["train_sizes"]:
            name=f"{arch['id']}-n{n}";folder=out/name;folder.mkdir(exist_ok=True)
            start=time.perf_counter();steps=cfg["steps"]
            theta=torch.tensor(init,dtype=torch.float64,requires_grad=True)
            moment=torch.zeros_like(theta);variance=torch.zeros_like(theta)
            trace_theta=np.empty((steps+1,parameter_count));trace_theta[0]=init
            trace_g=np.empty((steps,parameter_count));trace_m=np.zeros((steps+1,parameter_count));trace_v=np.zeros_like(trace_m)
            trace_loss=np.empty(steps);trace_update=np.empty_like(trace_g)
            splits={
                "train":(torch.tensor(dataset["train_pool_X"][:n]),dataset["train_pool_y"][:n]),
                "valid":(torch.tensor(dataset["valid_X"]),dataset["valid_y"]),
            }
            batch_y=torch.tensor(dataset["train_pool_y"][:n],dtype=torch.float64)
            history=[];checkpoint_steps=[];checkpoint_train=[];checkpoint_valid=[]
            initial_metric,raw=evaluation(theta,specs,splits)
            history.append({"step":0,**initial_metric});checkpoint_steps.append(0)
            checkpoint_train.append(raw["train"]);checkpoint_valid.append(raw["valid"])
            best_key=(initial_metric["valid"]["bce"],0);best_step=0
            for step,idx in enumerate(batches[f"n{n}"],start=1):
                z=forward(theta,specs,splits["train"][0][idx])
                loss=torch.nn.functional.binary_cross_entropy_with_logits(z,batch_y[idx])
                loss.backward();gradient=theta.grad.detach().clone()
                trace_loss[step-1]=float(loss.detach())
                with torch.no_grad():
                    moment.mul_(cfg["beta1"]).add_(gradient,alpha=1-cfg["beta1"])
                    variance.mul_(cfg["beta2"]).addcmul_(gradient,gradient,value=1-cfg["beta2"])
                    mhat=moment/(1-cfg["beta1"]**step)
                    vhat=variance/(1-cfg["beta2"]**step)
                    delta=-cfg["learning_rate"]*mhat/(torch.sqrt(vhat)+cfg["epsilon"])
                    theta.add_(delta)
                trace_g[step-1]=gradient.numpy();trace_theta[step]=theta.detach().numpy()
                trace_m[step]=moment.numpy();trace_v[step]=variance.numpy();trace_update[step-1]=delta.numpy()
                theta.grad=None
                if step%cfg["eval_every"]==0 or step==steps:
                    metric,raw=evaluation(theta,specs,splits)
                    history.append({"step":step,**metric});checkpoint_steps.append(step)
                    checkpoint_train.append(raw["train"]);checkpoint_valid.append(raw["valid"])
                    key=(metric["valid"]["bce"],step)
                    if key<best_key:best_key=key;best_step=step
            np.savez_compressed(folder/"trace.npz",theta=trace_theta,gradient=trace_g,moment=trace_m,variance=trace_v,
                                batch_loss=trace_loss,update=trace_update)
            np.savez_compressed(folder/"checkpoints.npz",steps=np.array(checkpoint_steps),
                                train_logits=np.stack(checkpoint_train),valid_logits=np.stack(checkpoint_valid))
            stage_arrays={};stage_metrics={};probe_arrays={}
            all_splits={**splits,"test":(torch.tensor(dataset["test_X"]),dataset["test_y"]),
                        "grid":(torch.tensor(dataset["grid_X"]),dataset["grid_y"])}
            valid_probes=[i for i in cfg["probe_indices"] if i<min(n,cfg["test_n"])]
            for stage,step in [("initial",0),("best",best_step),("last",steps)]:
                t=torch.tensor(trace_theta[step],requires_grad=True)
                metric,raw=evaluation(t,specs,all_splits);stage_metrics[stage]={"step":step,"metrics":metric}
                for split,logits in raw.items():
                    stage_arrays[f"{stage}__{split}__logits"]=logits
                    stage_arrays[f"{stage}__{split}__probability"]=np.exp(-np.logaddexp(0.,-logits))
                    stage_arrays[f"{stage}__{split}__prediction"]=(logits>=0).astype(np.int64)
                for split in ["train","test"]:
                    X,y=all_splits[split];p=probes(t,specs,X[valid_probes].numpy(),y[valid_probes])
                    for key,value in p.items():probe_arrays[f"{stage}__{split}__{key}"]=value
            np.savez_compressed(folder/"stages.npz",**stage_arrays)
            np.savez_compressed(folder/"probes.npz",indices=np.array(valid_probes),**probe_arrays)
            record={"id":name,"architecture":arch["id"],"sizes":sizes,"n_train":n,"parameters":parameter_count,
                    "parameter_layout":specs,"initial_seed":cfg["init_seed"]+arch_index,"batch_key":f"n{n}",
                    "best_step":best_step,"history":history,"stages":stage_metrics,"directory":name,
                    "elapsed_seconds":time.perf_counter()-start}
            save_json(folder/"results.json",record);records.append(record)
            print(json.dumps({"model":name,"parameters":parameter_count,"best_step":best_step,
                              "valid_bce":best_key[0],"test":stage_metrics["best"]["metrics"]["test"],
                              "seconds":record["elapsed_seconds"]}),flush=True)
    result={"schema":"mlintro_spring_2015_training_v1","config":cfg,
            "data":"data.npz","batches":"batches.npz","models":records,
            "model_count":len(records),"elapsed_seconds":time.perf_counter()-start_all}
    save_json(out/"results.json",result)
    print(json.dumps({"completed_models":len(records),"elapsed_seconds":result["elapsed_seconds"],"output":str(out)}),flush=True)
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default=str(Path(__file__).with_name("training")))
    parser.add_argument("--config")
    args=parser.parse_args()
    overrides=json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else None
    run_training(args.output,overrides)
