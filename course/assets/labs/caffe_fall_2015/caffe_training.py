"""Actual Caffe training: original LeNet, a fully traced smaller net, and transfer."""
from pathlib import Path
import argparse, gzip, json, os, struct, time
import numpy as np
import caffe
from caffe_support import lenet_text, params_dict, load_params, clear_diffs, save_json

LAB=Path(__file__).resolve().parent
DEFAULT_CONFIG={
 "seed":20151218,"split_seed":731,"batch_size":64,"eval_batch":128,
 "source_train":50000,"source_valid":10000,"target_train":1000,"target_valid":2000,"test_count":10000,
 "original_steps":10000,"compact_steps":1000,"target_steps":500,
 "original_eval_every":500,"compact_eval_every":100,"target_eval_every":50,
 "source_lr":0.01,"target_lr":0.005,"momentum":0.9,"weight_decay":0.0005,
 "gamma":0.0001,"power":0.75,"shift_xy":[3,2],"scale":1/256,
 "original_widths":[20,50,500],"compact_widths":[4,8,32],
 "full_trace_original_steps":20,"source_probe_indices":[0,1,2,3,4,5,6,7],
 "models":["original","compact","transfer_head","transfer_all","target_scratch"]}

def read_idx(path):
    with gzip.open(path,"rb") as f:
        z,dtype,ndim=struct.unpack(">HBB",f.read(4))
        shape=struct.unpack(">"+"I"*ndim,f.read(4*ndim))
        assert z==0 and dtype==8
        return np.frombuffer(f.read(),dtype=np.uint8).reshape(shape).copy()

def shift_images(x,dx,dy):
    out=np.zeros_like(x)
    h,w=x.shape[-2:]
    sx0=max(0,-dx);sx1=min(w,w-dx);sy0=max(0,-dy);sy1=min(h,h-dy)
    out[...,sy0+dy:sy1+dy,sx0+dx:sx1+dx]=x[...,sy0:sy1,sx0:sx1]
    return out

def load_data(out,cfg):
    root=LAB.parents[2]/"sources/data/mnist"
    # The offline package keeps the four original IDX archives beside this lab.
    if not root.exists(): root=LAB/"data/mnist"
    x=read_idx(root/"train-images-idx3-ubyte.gz")[:,None]
    y=read_idx(root/"train-labels-idx1-ubyte.gz")
    tx=read_idx(root/"t10k-images-idx3-ubyte.gz")[:,None]
    ty=read_idx(root/"t10k-labels-idx1-ubyte.gz")
    tx=tx[:cfg["test_count"]];ty=ty[:cfg["test_count"]]
    order=np.random.RandomState(cfg["split_seed"]).permutation(len(x))
    tr=order[:cfg["source_train"]];va=order[cfg["source_train"]:cfg["source_train"]+cfg["source_valid"]]
    ttr=tr[:cfg["target_train"]];tva=va[:cfg["target_valid"]]
    dx,dy=cfg["shift_xy"]
    data={
       "source_train":(x[tr],y[tr]),"source_valid":(x[va],y[va]),"source_test":(tx,ty),
       "target_train":(shift_images(x[ttr],dx,dy),y[ttr]%2),
       "target_valid":(shift_images(x[tva],dx,dy),y[tva]%2),
       "target_test":(shift_images(tx,dx,dy),ty%2)}
    np.savez_compressed(out/"data.npz",**{s+"_"+k:a for s,pair in data.items() for k,a in zip(("X","y"),pair)},
        source_train_ids=tr,source_valid_ids=va,target_train_ids=ttr,target_valid_ids=tva,source_test_ids=np.arange(len(tx)))
    save_json(out/"data-description.json",{
      "original_train_count":len(x),"original_test_count":len(tx),"source_split_rule":"RandomState(split_seed).permutation; training then validation",
      "target_rule":"first target_train/target_valid IDs from those disjoint source splits; shifted pixels; label digit % 2",
      "scale":cfg["scale"],"shift_xy":cfg["shift_xy"],"target_labels":{"0":"even","1":"odd"},
      "counts":{k:len(v[1]) for k,v in data.items()}})
    return data

def flat_params(net,diff=False):
    return np.concatenate([a.reshape(-1) for a in params_dict(net,diff).values()])

def metrics(prob,y):
    # Float32 runtime probabilities are promoted only for logarithms/aggregation.
    p=prob.astype(np.float64)
    # Caffe Accuracy sorts (score,index) descending, so exact ties prefer higher index.
    pred=p.shape[1]-1-np.argmax(p[:,::-1],axis=1)
    ce=-np.log(np.maximum(p[np.arange(len(y)),y],np.finfo(np.float32).tiny))
    return {"count":len(y),"errors":int(np.sum(pred!=y)),"accuracy":float(np.mean(pred==y)),
            "mean_ce":float(ce.mean()),"pred":pred,"per_sample_ce":ce}

def evaluator(folder,widths,classes,batch):
    p=folder/"evaluation.prototxt";p.write_text(lenet_text(batch,widths,classes=classes,head="parity" if classes==2 else "ip2",memory=False),encoding="utf-8")
    return caffe.Net(str(p),caffe.TEST)

def evaluate(net,values,data,scale,batch):
    load_params(net,values)
    prob=[]
    for start in range(0,len(data[1]),batch):
        xx,yy=data[0][start:start+batch],data[1][start:start+batch]
        bx=np.zeros((batch,1,28,28),np.float32);by=np.zeros(batch,np.float32)
        bx[:len(xx)]=xx.astype(np.float32)*np.float32(scale);by[:len(yy)]=yy
        net.blobs["data"].data[...] = bx;net.blobs["label"].data[...] = by
        net.forward();prob.append(net.blobs["prob"].data[:len(xx)].copy())
    p=np.concatenate(prob);m=metrics(p,data[1])
    return m,p

def solver_for(folder,cfg,widths,steps,kind):
    frozen=kind=="transfer_head"; classes=2 if kind.startswith("transfer") or kind=="target_scratch" else 10
    netp=folder/"network.prototxt";netp.write_text(lenet_text(cfg["batch_size"],widths,head="parity" if classes==2 else "ip2",classes=classes,frozen=frozen),encoding="utf-8")
    sp=folder/"solver.prototxt";prefix=folder/"snapshots"/"model";prefix.parent.mkdir(exist_ok=True)
    lr=cfg["target_lr"] if classes==2 else cfg["source_lr"]
    # Relative filenames preserve snapshot references when the lab is moved.
    sp.write_text('net: "%s"\ntype: "SGD"\nbase_lr: %.17g\nmomentum: %.17g\nweight_decay: %.17g\nlr_policy: "inv"\ngamma: %.17g\npower: %.17g\nmax_iter: %d\ndisplay: 0\nsnapshot: 0\nsnapshot_prefix: "%s"\nrandom_seed: %d\nsolver_mode: CPU\n'%(
        os.path.relpath(netp,LAB),lr,cfg["momentum"],cfg["weight_decay"],cfg["gamma"],cfg["power"],steps,os.path.relpath(prefix,LAB),cfg["seed"]),encoding="utf-8")
    return caffe.get_solver(str(sp)),classes

def train_one(out,cfg,data,kind,pretrained=None):
    original=kind=="original";target=kind in ("transfer_head","transfer_all","target_scratch")
    widths=cfg["original_widths"] if original else cfg["compact_widths"]
    steps=cfg["original_steps"] if original else cfg["target_steps"] if target else cfg["compact_steps"]
    interval=cfg["original_eval_every"] if original else cfg["target_eval_every"] if target else cfg["compact_eval_every"]
    folder=out/kind;folder.mkdir(parents=True,exist_ok=True)
    solver,classes=solver_for(folder,cfg,widths,steps,kind)
    if target:
        # All three variants get the same fresh two-class head.
        rng=np.random.RandomState(cfg["seed"]+31)
        solver.net.params["parity"][0].data[...] = rng.uniform(-np.sqrt(3/widths[-1]),np.sqrt(3/widths[-1]),(2,widths[-1])).astype(np.float32)
        solver.net.params["parity"][1].data[...] = 0
        if kind!="target_scratch":
            load_params(solver.net,{k:v for k,v in pretrained.items() if not k.startswith("ip2.")})
    shapes={k:list(v.shape) for k,v in params_dict(solver.net).items()}
    offsets={};n=0
    for k,shape in shapes.items(): q=int(np.prod(shape));offsets[k]=[n,n+q];n+=q
    save_json(folder/"parameter-layout.json",{"count":n,"shapes":shapes,"slices":offsets})
    prefix="target" if target else "source";train=data[prefix+"_train"];valid=data[prefix+"_valid"]
    batches=np.random.RandomState(cfg["seed"]+7 if target else cfg["seed"]+1).randint(0,len(train[1]),size=(steps,cfg["batch_size"]))
    np.save(folder/"batches.npy",batches)
    evalnet=evaluator(folder,widths,classes,cfg["eval_batch"])
    trace_steps=min(steps,cfg["full_trace_original_steps"]) if original else steps
    trace_before=[];trace_gradient=[];trace_update=[];trace_after=[]
    curve=[];selected=None;best=None;t0=time.perf_counter()
    def checkpoint(step):
        nonlocal selected,best
        values=params_dict(solver.net)
        # Validation chooses the model; test is evaluated after training.
        vm,vp=evaluate(evalnet,values,valid,cfg["scale"],cfg["eval_batch"])
        # The fixed first 1,024 training examples provide a stable training monitor.
        monitor=(train[0][:1024],train[1][:1024])
        tm,tp=evaluate(evalnet,values,monitor,cfg["scale"],cfg["eval_batch"])
        row={"step":step,"train_monitor_count":len(monitor[1]),"train_ce":tm["mean_ce"],"train_accuracy":tm["accuracy"],
             "validation_count":len(valid[1]),"validation_ce":vm["mean_ce"],"validation_accuracy":vm["accuracy"]}
        curve.append(row)
        np.savez_compressed(folder/("checkpoint-%05d.npz"%step),**values,validation_prob=vp,train_monitor_prob=tp)
        solver.snapshot()
        key=(vm["mean_ce"],step)
        if selected is None or key<selected: selected=key;best={k:v.copy() for k,v in values.items()}
        save_json(folder/"curve.json",curve)
        print(kind,step,"valid",round(vm["mean_ce"],6),round(vm["accuracy"],6),"seconds",round(time.perf_counter()-t0,2),flush=True)
    initial=params_dict(solver.net);np.savez_compressed(folder/"initial.npz",**initial);checkpoint(0)
    step_loss=[];probe_coordinates=np.unique(np.linspace(0,n-1,min(24,n),dtype=int))
    sampled_theta=[];sampled_update=[]
    for step,ids in enumerate(batches):
        bx=np.ascontiguousarray(train[0][ids].astype(np.float32)*np.float32(cfg["scale"]))
        by=np.ascontiguousarray(train[1][ids].astype(np.float32))
        solver.net.set_input_arrays(bx,by)
        if step<trace_steps:
            trace_before.append(flat_params(solver.net))
            clear_diffs(solver.net);solver.net.forward();solver.net.backward()
            trace_gradient.append(flat_params(solver.net,True))
        solver.step(1)
        step_loss.append(float(solver.net.blobs["loss"].data))
        sampled_theta.append(flat_params(solver.net)[probe_coordinates]);sampled_update.append(flat_params(solver.net,True)[probe_coordinates])
        if step<trace_steps:
            trace_update.append(flat_params(solver.net,True));trace_after.append(flat_params(solver.net))
        if (step+1)%interval==0 or step+1==steps: checkpoint(step+1)
    np.savez_compressed(folder/"updates.npz",steps=np.arange(1,trace_steps+1),theta_before=np.stack(trace_before),raw_gradient=np.stack(trace_gradient),
                        actual_update=np.stack(trace_update),theta_after=np.stack(trace_after),
                        all_step_loss=np.array(step_loss),probe_coordinates=probe_coordinates,all_probe_theta=np.stack(sampled_theta),all_probe_update=np.stack(sampled_update))
    last=params_dict(solver.net);np.savez_compressed(folder/"best.npz",**best);np.savez_compressed(folder/"last.npz",**last)
    evaluation={};probes={}
    for stage,values in (("initial",initial),("best",best),("last",last)):
        evaluation[stage]={}
        for split in (prefix+"_train",prefix+"_valid",prefix+"_test"):
            m,p=evaluate(evalnet,values,data[split],cfg["scale"],cfg["eval_batch"])
            np.savez_compressed(folder/(stage+"-"+split+"-predictions.npz"),prob=p,pred=m.pop("pred"),per_sample_ce=m.pop("per_sample_ce"),label=data[split][1])
            evaluation[stage][split]=m
        load_params(evalnet,values)
        for sample in cfg["source_probe_indices"]:
            split=prefix+"_test";xx=data[split][0][sample:sample+1]
            evalnet.blobs["data"].reshape(1,1,28,28);evalnet.blobs["label"].reshape(1);evalnet.reshape()
            evalnet.blobs["data"].data[...] = xx.astype(np.float32)*np.float32(cfg["scale"])
            evalnet.blobs["label"].data[...] = data[split][1][sample];evalnet.forward()
            probes[stage+"_"+str(sample)]={k:evalnet.blobs[k].data.copy() for k in ("data","conv1","pool1","conv2","pool2","ip1","scores","prob")}
        evalnet.blobs["data"].reshape(cfg["eval_batch"],1,28,28);evalnet.blobs["label"].reshape(cfg["eval_batch"]);evalnet.reshape()
    np.savez_compressed(folder/"probes.npz",**{s+"__"+k:v for s,d in probes.items() for k,v in d.items()})
    result={"model":kind,"widths":widths,"classes":classes,"steps":steps,"parameter_count":n,"trainable_parameter_count":sum(b.data.size for b in solver.net.params["parity"]) if kind=="transfer_head" else n,"selected_step":selected[1],
      "selection":"minimum validation mean CE, then earliest step; step 0 included",
      "curve":curve,"evaluation":evaluation,"full_gradient_update_trace_steps":trace_steps,
      "all_step_scalar_and_24_coordinate_trace":steps,"seconds":time.perf_counter()-t0}
    save_json(folder/"results.json",result)
    return result,best

def run_training(out,config=None):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    cfg=dict(DEFAULT_CONFIG);cfg.update(config or {})
    save_json(out/"config.json",cfg)
    old=Path.cwd();os.chdir(LAB);caffe.set_mode_cpu()
    try:
        data=load_data(out,cfg);results={};compact_best=None
        for kind in cfg["models"]:
            if kind in ("transfer_head","transfer_all") and compact_best is None:
                compact_best=dict(np.load(out/"compact/best.npz"))
            r,best=train_one(out,cfg,data,kind,compact_best);results[kind]=r
            if kind=="compact":compact_best=best
            save_json(out/"results.json",{"config":cfg,"models":results})
        return {"config":cfg,"models":results}
    finally:os.chdir(old)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",default="training");ap.add_argument("--config")
    a=ap.parse_args();cfg=json.loads(Path(a.config).read_text()) if a.config else {}
    run_training(a.out,cfg)
