"""Saved, reproducible experiments accompanying MLDS 2015 MRF (v6).

The finite model uses the lecture's four-spin graph. Larger images use row-major
pixels and open boundaries. These are new experiments, with every random input,
optimizer update, checkpoint and inference sweep saved in the selected run.
"""
from __future__ import annotations
import json, time, math
from pathlib import Path
import numpy as np
from scipy.special import logsumexp, expit
from mrf_core import states, grid_edges, jsonable

TIE = 1e-12
DEFAULT_CONFIG = {
    "seed": 20261124,
    "train_n": 256, "valid_n": 128, "test_n": 256,
    "steps": 400, "batch_size": 32, "evaluate_every": 20,
    "regularization": [0.0, 0.01, 0.1], "learning_rate": 0.04,
    "perceptron_epochs": 10,
    "teacher_weights": [0.8, 0.45],
    "sampling_sweeps": 100000, "sampling_burnin": 1000,
    "image_side": 24, "image_train_n": 12,
    "image_valid_n": 6, "image_test_n": 6,
    "image_steps": 300, "image_evaluate_every": 20,
    "image_learning_rate": 0.05,
    "inference_sweeps": 200, "inference_burnin": 50
}

def dump(path, value):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

def first_rows(scores):
    a=np.asarray(scores)
    return np.argmax(a >= a.max(axis=-1, keepdims=True)-TIE, axis=-1)

def adam(w, g, m, v, t, lr):
    m=.9*m+.1*g; v=.999*v+.001*g*g
    after=w-lr*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
    return after,m,v

def neighbor_sum(y, height, width):
    y=np.asarray(y).reshape(-1,height,width)
    n=np.zeros_like(y)
    n[:,1:]+=y[:,:-1]; n[:,:-1]+=y[:,1:]
    n[:,:,1:]+=y[:,:,:-1]; n[:,:,:-1]+=y[:,:,1:]
    return n.reshape(len(y),-1)

def finite_features(x, S, edges):
    unary=np.asarray(x,dtype=float)@S.T
    pair=np.asarray([sum(y[i]*y[j] for i,j in edges) for y in S],dtype=float)
    return np.stack([unary,np.broadcast_to(pair,unary.shape)],axis=-1)

def finite_metrics(phi, gold, S, w):
    scores=phi@w; lz=logsumexp(scores,axis=1)
    p=np.exp(scores-lz[:,None]); pred=first_rows(scores)
    wrong=S[pred]!=S[gold]
    return {
        "examples":len(gold), "pixels":int(wrong.size),
        "pixel_errors":int(wrong.sum()),
        "whole_image_errors":int(wrong.any(axis=1).sum()),
        "pixel_error_rate":float(wrong.mean()),
        "whole_image_error_rate":float(wrong.any(axis=1).mean()),
        "mean_nll":float(np.mean(lz-scores[np.arange(len(gold)),gold])),
        "mean_gold_probability":float(np.mean(p[np.arange(len(gold)),gold]))
    }, {"scores":scores,"probabilities":p,"prediction_indices":pred}

def finite_loss_gradient(kind, phi, x, y, gold, S, w, l2, edges):
    scores=phi@w
    if kind=="nll":
        lz=logsumexp(scores,axis=1); p=np.exp(scores-lz[:,None])
        g=np.mean(np.einsum("nk,nkd->nd",p,phi)-phi[np.arange(len(gold)),gold],axis=0)
        loss=float(np.mean(lz-scores[np.arange(len(gold)),gold]))
        aux=first_rows(scores)
    elif kind=="pseudolikelihood":
        n=np.zeros_like(y)
        for i,j in edges:n[:,i]+=y[:,j];n[:,j]+=y[:,i]
        z=np.stack([x,n],axis=-1).astype(float)
        margin=2*y*(z@w)
        g=np.mean(-2*y[:,:,None]*z*expit(-margin)[:,:,None],axis=(0,1))
        loss=float(np.logaddexp(0,-margin).mean())
        aux=first_rows(scores)
    elif kind=="svm":
        delta=np.sum(S[None,:,:]!=y[:,None,:],axis=2)
        augmented=scores+delta;aux=first_rows(augmented)
        g=np.mean(phi[np.arange(len(gold)),aux]-phi[np.arange(len(gold)),gold],axis=0)
        loss=float(np.mean(augmented.max(axis=1)-scores[np.arange(len(gold)),gold]))
    else:raise ValueError(kind)
    return loss+l2*float(w@w)/2,g+l2*w,aux

def finite_experiment(out,cfg):
    out.mkdir(parents=True,exist_ok=True)
    S=states(4); edges=[(0,1),(0,2),(1,3),(2,3)]
    splits={}; arrays={"states":S,"edges":np.asarray(edges)}
    definitions=[
        ("train",cfg["train_n"],cfg["teacher_weights"],0),
        ("valid",cfg["valid_n"],cfg["teacher_weights"],1),
        ("test",cfg["test_n"],cfg["teacher_weights"],2),
        ("weak_observation",cfg["test_n"],[.2,.45],3),
        ("antiferromagnetic",cfg["test_n"],[.8,-.35],4)
    ]
    for name,n,w,offset in definitions:
        rng=np.random.default_rng(cfg["seed"]+10+offset)
        xi=rng.integers(0,16,size=n);x=S[xi];phi=finite_features(x,S,edges)
        score=phi@np.asarray(w);p=np.exp(score-logsumexp(score,axis=1,keepdims=True))
        u=rng.random(n); gold=np.minimum((u[:,None]>=np.cumsum(p,axis=1)).sum(axis=1),15)
        y=S[gold]
        splits[name]={"x":x,"y":y,"gold":gold,"phi":phi}
        for k,v in {"x":x,"y":y,"gold_indices":gold,"features":phi,"teacher_probabilities":p,"label_uniforms":u,"observation_indices":xi,"teacher_weights":np.asarray(w)}.items():
            arrays[name+"_"+k]=v
    batches=np.random.default_rng(cfg["seed"]+30).integers(0,cfg["train_n"],size=(cfg["steps"],cfg["batch_size"]))
    arrays["shared_batches"]=batches
    orders=np.asarray([np.random.default_rng(cfg["seed"]+40+ep).permutation(cfg["train_n"]) for ep in range(cfg["perceptron_epochs"])])
    arrays["perceptron_orders"]=orders
    np.savez_compressed(out/"data.npz",**arrays)
    train=splits["train"]; models=[]
    def evaluate(w,step):
        return {"step":int(step),"weights":w.copy(),"metrics":{key:finite_metrics(s["phi"],s["gold"],S,w)[0] for key,s in splits.items() if key in ("train","valid")}}
    def select_key(c):
        v=c["metrics"]["valid"]
        return (v["pixel_errors"],v["whole_image_errors"],v["mean_nll"],c["step"])
    def finalize(name,kind,l2,records,checkpoints):
        model_dir=out/"models"/name;model_dir.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(model_dir/"updates.npz",**records)
        chosen=min(checkpoints,key=select_key)
        np.savez_compressed(model_dir/"checkpoints.npz",step=np.asarray([c["step"] for c in checkpoints]),weights=np.asarray([c["weights"] for c in checkpoints]))
        dump(model_dir/"checkpoints.json",checkpoints)
        stage_weights={"initial":np.zeros(2),"best":chosen["weights"],"last":checkpoints[-1]["weights"]}
        metrics={};saved={}
        for stage,w in stage_weights.items():
            saved[stage+"_weights"]=w;metrics[stage]={}
            for split,s in splits.items():
                mt,raw=finite_metrics(s["phi"],s["gold"],S,w);metrics[stage][split]=mt
                for k,v in raw.items():saved[stage+"_"+split+"_"+k]=v
        np.savez_compressed(model_dir/"stages.npz",**saved)
        item={"name":name,"kind":kind,"l2":l2,"best_step":chosen["step"],"best_weights":chosen["weights"],"last_weights":checkpoints[-1]["weights"],"selection_key":list(select_key(chosen)),"metrics":metrics,"directory":"finite/models/"+name,"updates":int(len(records["step"]))}
        dump(model_dir/"summary.json",item);models.append(item)
        print("finite",name,"best",item["best_step"],"test",metrics["best"]["test"]["pixel_errors"],flush=True)
    for kind in ["nll","pseudolikelihood","svm"]:
        for ri,l2 in enumerate(cfg["regularization"]):
            name=kind+"-l2-"+str(ri);w=np.zeros(2);m=np.zeros(2);v=np.zeros(2)
            records={k:[] for k in ["step","batch_indices","weights_before","objective_before","gradient","adam_m","adam_v","weights_after","oracle_before"]}
            checkpoints=[evaluate(w,0)]
            for t,batch in enumerate(batches,1):
                objective,g,oracle=finite_loss_gradient(kind,train["phi"][batch],train["x"][batch],train["y"][batch],train["gold"][batch],S,w,l2,edges)
                after,m,v=adam(w,g,m,v,t,cfg["learning_rate"])
                vals=[t,batch,w.copy(),objective,g,m.copy(),v.copy(),after.copy(),oracle]
                for k,value in zip(records,vals):records[k].append(value)
                w=after
                if t%cfg["evaluate_every"]==0 or t==cfg["steps"]:checkpoints.append(evaluate(w,t))
            finalize(name,kind,float(l2),{k:np.asarray(v) for k,v in records.items()},checkpoints)
    w=np.zeros(2);total=np.zeros(2);records={k:[] for k in ["step","example_index","weights_before","prediction_before","gradient","weights_after","averaged_weights"]}
    checkpoints=[evaluate(w,0)];step=0
    for order in orders:
        for i in order:
            step+=1;pred=int(first_rows(train["phi"][i]@w))
            g=train["phi"][i,pred]-train["phi"][i,train["gold"][i]]
            after=w-g;total+=after;average=total/step
            vals=[step,i,w.copy(),pred,g.copy(),after.copy(),average.copy()]
            for k,value in zip(records,vals):records[k].append(value)
            w=after
        checkpoints.append(evaluate(average,step))
    finalize("averaged-perceptron","averaged-perceptron",0.0,{k:np.asarray(v) for k,v in records.items()},checkpoints)
    selected={}
    for kind in ["nll","pseudolikelihood","svm","averaged-perceptron"]:
        candidates=[m for m in models if m["kind"]==kind]
        selected[kind]=min(candidates,key=lambda m:tuple(m["selection_key"]))["name"]
    result={"data":"finite/data.npz","models":models,"selected_by_family":selected,
            "selection":"min (validation integer pixel errors, validation integer whole-image errors, validation mean NLL, step); candidate order resolves an exact final tie",
            "teacher":"x uniform over all 16 four-spin observations; y sampled from exact P(y|x); each split has its saved independent seed and label uniforms",
            "loss_scaling":{"nll":"mean full-image NLL","pseudolikelihood":"mean over examples and four sites","svm":"mean margin-rescaled hinge with Hamming count in 0..4","regularizer":"lambda*||w||^2/2","averaged_perceptron":"unit update; average raw weights AFTER every presentation, including unchanged presentations"},
            "adam":{"beta1":.9,"beta2":.999,"epsilon":1e-8,"learning_rate":cfg["learning_rate"]}}
    dump(out/"results.json",result)
    return result

def sampling_experiment(out,cfg):
    out.mkdir(parents=True,exist_ok=True)
    S=states(4);x=np.asarray([-1,-1,-1,1]);edges=[(0,1),(0,2),(1,3),(2,3)]
    phi=finite_features(x[None,:],S,edges)[0];scores=phi@np.asarray([.1,.5])
    beta_values=np.asarray([.25,.5,1.,2.,5.,10.])
    tables=np.empty((len(beta_values),16,4))
    bits=np.asarray([8,4,2,1])
    for bi,beta in enumerate(beta_values):
        for si in range(16):
            for i,bit in enumerate(bits):
                minus=si & ~int(bit);plus=si | int(bit)
                tables[bi,si,i]=expit(beta*(scores[plus]-scores[minus]))
    n=cfg["sampling_sweeps"];definitions=[]
    for beta_index in [2,4,5]:
        for start_name,start_index in [("observation",1),("all-negative",0),("all-positive",15)]:
            definitions.append({"name":"beta-"+str(beta_values[beta_index])+"-"+start_name,"start":start_index,"fixed_beta_index":beta_index})
    for start_name,start_index in [("observation",1),("all-negative",0),("all-positive",15)]:
        definitions.append({"name":"annealed-"+start_name,"start":start_index,"fixed_beta_index":None})
    U=np.stack([np.random.default_rng(cfg["seed"]+1000+k).random((n,4)) for k in range(12)])
    schedule=np.empty((12,n),dtype=np.uint8)
    for k,d in enumerate(definitions):
        schedule[k]=d["fixed_beta_index"] if d["fixed_beta_index"] is not None else np.minimum(np.arange(n)*6//n,5)
    current=np.asarray([d["start"] for d in definitions]);trajectory=np.empty((12,n+1),dtype=np.uint8);trajectory[:,0]=current
    first_rows_saved=[]
    for sweep in range(n):
        for i,bit in enumerate(bits):
            before=current.copy();p=tables[schedule[:,sweep],current,i]
            current=np.where(U[:,sweep,i]<p,current|bit,current&~bit)
            if sweep<20:
                for k in range(12):first_rows_saved.append([k,sweep+1,i,int(before[k]),float(p[k]),float(U[k,sweep,i]),int(current[k])])
        trajectory[:,sweep+1]=current
    np.savez_compressed(out/"chains.npz",states=S,observation=x,features=phi,scores=scores,beta_values=beta_values,
                        p_plus_tables=tables,uniforms=U,beta_indices=schedule,state_indices=trajectory,
                        first_updates=np.asarray(first_rows_saved))
    checkpoints=sorted(set([i for i in [10,100,1000,10000,100000,n] if i<=n]));results=[]
    for k,d in enumerate(definitions):
        samples=trajectory[k,1:];beta=float(beta_values[schedule[k,-1]])
        target=np.exp(beta*scores-logsumexp(beta*scores));burn=min(cfg["sampling_burnin"],max(0,n-1))
        final_phase_start=int(np.flatnonzero(schedule[k]==schedule[k,-1])[0])
        kept_start=max(burn,final_phase_start) if d["fixed_beta_index"] is None else burn
        kept=samples[kept_start:];counts=np.bincount(kept,minlength=16);freq=counts/len(kept)
        first_best=int(np.flatnonzero(scores[samples]>=scores[samples].max()-TIE)[0])
        prefix=[]
        for m in checkpoints:
            c=np.bincount(samples[:m],minlength=16)
            prefix.append({"sweeps":m,"counts":c,"A_B_C_counts":c[[0,15,6]],"frequencies":c/m})
        results.append({**d,"final_beta":beta,"counts_at_prefix":prefix,"retained_from_sweep":kept_start+1,"retained_count":len(kept),
                        "retained_counts":counts,"target_probabilities":target,"retained_frequencies":freq,
                        "total_variation":float(np.abs(freq-target).sum()/2),
                        "mean_spins":freq@S,"target_mean_spins":target@S,
                        "modal_state_index":int(first_rows(counts)),
                        "last_state_index":int(samples[-1]),"best_visited_state_index":int(samples[first_best]),"best_first_sweep":first_best+1,
                        "end_of_sweep_state_changes":int(np.sum(trajectory[k,1:]!=trajectory[k,:-1])),
                        "target_scope":"fixed final-temperature segment only" if d["fixed_beta_index"] is None else "all retained sweeps at fixed beta"})
    result={"data":"sampling/chains.npz","chains":results,"uniforms":"independent PCG64 generator seed+1000+chain_index; all uniforms saved; +1 iff U<p_plus",
            "first_updates_columns":["chain","sweep","coordinate","before_index","p_plus","uniform","after_index"],
            "schedule":"annealed chains spend consecutive equal-length blocks at beta .25,.5,1,2,5,10; lengths differ by at most one sweep",
            "classroom_scope":"These are new seeded runs. Original classroom counts remain in frozen results.json."}
    dump(out/"results.json",result)
    print("sampling",12,n,"sweeps complete",flush=True)
    return result

def make_clean(rng,side,index,mode="regular"):
    y=-np.ones((side,side),dtype=np.int8);r,c=np.indices((side,side))
    if mode=="checkerboard":
        phase=int(rng.integers(0,2));y=((r+c+phase)%2*2-1).astype(np.int8);recipe={"type":"checkerboard","phase":phase}
    elif mode=="thin":
        row=int(rng.integers(1,side-1));col=int(rng.integers(1,side-1));y[row,:]=1;y[:,col]=1
        recipe={"type":"one-pixel-cross","row":row,"column":col}
    else:
        kind=index%4
        if kind==0:
            top=int(rng.integers(1,max(2,side//3)));left=int(rng.integers(1,max(2,side//3)))
            h=int(rng.integers(max(2,side//3),max(3,side//2+1)));w=int(rng.integers(max(2,side//3),max(3,side//2+1)))
            bottom=min(side-1,top+h);right=min(side-1,left+w);y[top:bottom,left:right]=1
            recipe={"type":"rectangle","top":top,"left":left,"bottom_exclusive":bottom,"right_exclusive":right}
        elif kind==1:
            cy=int(rng.integers(side//3,2*side//3+1));cx=int(rng.integers(side//3,2*side//3+1));radius=int(rng.integers(max(1,side//5),max(2,side//3+1)))
            y[(r-cy)**2+(c-cx)**2<=radius**2]=1
            recipe={"type":"disk","center_row":cy,"center_column":cx,"radius":radius}
        elif kind==2:
            size=max(2,side//4);top=int(rng.integers(1,max(2,side//3)));left=max(1,side//8);right=side-left-size
            y[top:top+size,left:left+size]=1;y[side-top-size:side-top,right:right+size]=1
            recipe={"type":"two-blocks","rectangles":[[top,left,top+size,left+size],[side-top-size,right,side-top,right+size]]}
        else:
            width=max(2,side//5);phase=int(rng.integers(0,2*width));y[((c+phase)%(2*width))<width]=1
            recipe={"type":"wide-stripes","width":width,"phase":phase}
    return y,recipe

def image_pl(x,y,w,l2=0):
    n=neighbor_sum(y,y.shape[-2],y.shape[-1])
    z=np.stack([x.reshape(len(x),-1),n],axis=-1).astype(float);gold=y.reshape(len(y),-1)
    margin=2*gold*(z@w);loss=float(np.logaddexp(0,-margin).mean())
    g=np.mean(-2*gold[:,:,None]*z*expit(-margin)[:,:,None],axis=(0,1))+l2*w
    return loss+l2*float(w@w)/2,g,loss

def image_score(x,y,w):
    x=np.asarray(x);y=np.asarray(y)
    return w[0]*np.sum(x*y,axis=(-2,-1))+w[1]*(np.sum(y[:,1:]*y[:,:-1],axis=(-2,-1))+np.sum(y[:,:,1:]*y[:,:,:-1],axis=(-2,-1)))

def image_metrics(pred,gold):
    wrong=pred!=gold;inter=np.sum((pred==1)&(gold==1),axis=(-2,-1));union=np.sum((pred==1)|(gold==1),axis=(-2,-1))
    iou=np.divide(inter,union,out=np.ones(len(gold),dtype=float),where=union>0)
    return {"images":len(gold),"pixels":int(wrong.size),"pixel_errors":int(wrong.sum()),"pixel_error_rate":float(wrong.mean()),
            "whole_image_errors":int(wrong.reshape(len(gold),-1).any(axis=1).sum()),"mean_foreground_iou":float(iou.mean()),
            "foreground_intersection":int(inter.sum()),"foreground_union":int(union.sum()),
            "micro_foreground_iou":float(inter.sum()/union.sum()) if union.sum() else 1.,
            "per_image_pixel_errors":wrong.reshape(len(gold),-1).sum(axis=1),"per_image_foreground_iou":iou}

def image_experiment(out,cfg,finite):
    out.mkdir(parents=True,exist_ok=True);side=cfg["image_side"]
    arrays={};recipes={};datasets={}
    for offset,(name,n,mode,noise) in enumerate([
        ("train",cfg["image_train_n"],"regular",.2),("valid",cfg["image_valid_n"],"regular",.2),
        ("test",cfg["image_test_n"],"regular",.2),("thin",cfg["image_test_n"],"thin",.2),
        ("checkerboard",cfg["image_test_n"],"checkerboard",.2)]):
        rng=np.random.default_rng(cfg["seed"]+2000+offset);ys=[];rec=[]
        for i in range(n):
            y,r=make_clean(rng,side,i,mode);ys.append(y);rec.append(r)
        y=np.stack(ys);u=rng.random(y.shape);mask=u<noise;x=np.where(mask,-y,y).astype(np.int8)
        datasets[name]={"x":x,"y":y};recipes[name]=rec
        for k,v in {"x":x,"y":y,"noise_uniforms":u,"noise_mask":mask,"noise_probability":np.asarray(noise)}.items():arrays[name+"_"+k]=v
    y=datasets["test"]["y"];u=arrays["test_noise_uniforms"];x=np.where(u<.35,-y,y).astype(np.int8)
    datasets["noisier"]={"x":x,"y":y};recipes["noisier"]=recipes["test"]
    for k,v in {"x":x,"y":y,"noise_uniforms":u,"noise_mask":u<.35,"noise_probability":np.asarray(.35)}.items():arrays["noisier_"+k]=v
    np.savez_compressed(out/"data.npz",**arrays);dump(out/"recipes.json",recipes)
    models=[]
    for ri,l2 in enumerate(cfg["regularization"]):
        name="image-pseudolikelihood-l2-"+str(ri);md=out/"models"/name;md.mkdir(parents=True,exist_ok=True)
        w=np.zeros(2);m=np.zeros(2);v=np.zeros(2);records={k:[] for k in ["step","weights_before","objective_before","gradient","adam_m","adam_v","weights_after"]}
        def checkpoint(step):
            return {"step":step,"weights":w.copy(),"train_mean_pl":image_pl(**datasets["train"],w=w)[2],"valid_mean_pl":image_pl(**datasets["valid"],w=w)[2]}
        cps=[checkpoint(0)]
        for step in range(1,cfg["image_steps"]+1):
            objective,g,_=image_pl(**datasets["train"],w=w,l2=l2)
            after,m,v=adam(w,g,m,v,step,cfg["image_learning_rate"])
            for k,value in zip(records,[step,w.copy(),objective,g,m.copy(),v.copy(),after.copy()]):records[k].append(value)
            w=after
            if step%cfg["image_evaluate_every"]==0 or step==cfg["image_steps"]:cps.append(checkpoint(step))
        best=min(cps,key=lambda q:(q["valid_mean_pl"],q["step"]))
        np.savez_compressed(md/"updates.npz",**{k:np.asarray(v) for k,v in records.items()})
        dump(md/"checkpoints.json",cps)
        summary={"name":name,"l2":l2,"best_step":best["step"],"best_weights":best["weights"],"last_weights":w.copy(),"best_valid_mean_pl":best["valid_mean_pl"],
                 "directory":"images/models/"+name,"stage_metrics":{}}
        for stage,ws in [("initial",np.zeros(2)),("best",best["weights"]),("last",w)]:
            summary["stage_metrics"][stage]={s:{"mean_pseudolikelihood_nll":image_pl(**d,w=ws)[2]} for s,d in datasets.items()}
        dump(md/"summary.json",summary);models.append(summary)
    best_model=min(models,key=lambda q:(q["best_valid_mean_pl"],q["best_step"]))
    finite_nll=next(m for m in finite["models"] if m["name"]==finite["selected_by_family"]["nll"])
    weight_sets=[("lecture",np.asarray([.1,.5])),("finite-nll",np.asarray(finite_nll["best_weights"])),("image-pseudolikelihood",np.asarray(best_model["best_weights"]))]
    names=["valid","test","noisier","thin","checkerboard"];slices={};xs=[];ys=[];offset=0
    for name in names:
        d=datasets[name];n=len(d["x"]);slices[name]=[offset,offset+n];offset+=n;xs.append(d["x"]);ys.append(d["y"])
    X=np.concatenate(xs);Y=np.concatenate(ys);n=len(X);pixels=side*side;steps=cfg["inference_sweeps"]
    U=np.random.default_rng(cfg["seed"]+3000).random((steps,n,pixels))
    neighbors=[]
    for i in range(pixels):
        r,c=divmod(i,side);neighbors.append([j for j in [i-side if r else -1,i+side if r<side-1 else -1,i-1 if c else -1,i+1 if c<side-1 else -1] if j>=0])
    coords=np.indices((side,side));parity=((coords[0]+coords[1])%2).ravel()
    anneal_beta=np.geomspace(.25,10,steps);burn=min(cfg["inference_burnin"],max(0,steps-1))
    np.savez_compressed(out/"inference-inputs.npz",x=X,y=Y,uniforms=U,annealing_beta=anneal_beta,parity=parity)
    inference=[]
    for weight_name,w in weight_sets:
        for method in ["systematic-gibbs","checkerboard-gibbs","icm","annealing"]:
            current=X.reshape(n,-1).copy();trajectory=np.empty((steps+1,n,side,side),dtype=np.int8);trajectory[0]=X
            scores=np.empty((steps+1,n));scores[0]=image_score(X,X,w);first_p=np.empty((n,pixels));first_after=np.empty((n,pixels),dtype=np.int8)
            for sweep in range(steps):
                beta=float(anneal_beta[sweep]) if method=="annealing" else 1.
                if method=="checkerboard-gibbs":
                    for color in [0,1]:
                        sites=np.flatnonzero(parity==color)
                        ns=neighbor_sum(current.reshape(n,side,side),side,side)
                        p=expit(2*beta*(w[0]*X.reshape(n,-1)[:,sites]+w[1]*ns[:,sites]))
                        current[:,sites]=np.where(U[sweep][:,sites]<p,1,-1)
                        if sweep==0:first_p[:,sites]=p;first_after[:,sites]=current[:,sites]
                else:
                    for i,neigh in enumerate(neighbors):
                        field=w[0]*X.reshape(n,-1)[:,i]+w[1]*current[:,neigh].sum(axis=1)
                        p=expit(2*beta*field)
                        current[:,i]=np.where(2*field>TIE,1,-1) if method=="icm" else np.where(U[sweep,:,i]<p,1,-1)
                        if sweep==0:first_p[:,i]=p;first_after[:,i]=current[:,i]
                trajectory[sweep+1]=current.reshape(n,side,side);scores[sweep+1]=image_score(X,trajectory[sweep+1],w)
            best_indices=first_rows(scores.T);best=trajectory[best_indices,np.arange(n)]
            majority=np.where(trajectory[burn+1:].mean(axis=0)>0,1,-1).astype(np.int8)
            predictions={"last":trajectory[-1],"best_visited":best,"retained_majority":majority}
            stem=weight_name+"--"+method
            np.savez_compressed(out/(stem+".npz"),weights=w,trajectory=trajectory,scores=scores,first_sweep_p_plus=first_p,
                                first_sweep_chosen=first_after,best_sweep_indices=best_indices,retained_majority=majority)
            item={"name":stem,"weights_source":weight_name,"method":method,"weights":w,"data":"images/"+stem+".npz",
                  "retained_from_sweep":burn+1,"sweeps":steps,
                  "majority_scope":"trajectory majority during a changing-temperature schedule" if method=="annealing" else ("majority of repeated deterministic states" if method=="icm" else "retained Gibbs sample majority"),
                  "metrics":{}}
            for split,(lo,hi) in slices.items():
                item["metrics"][split]={key:image_metrics(pred[lo:hi],Y[lo:hi]) for key,pred in predictions.items()}
            inference.append(item)
            print("images",stem,"test last",item["metrics"]["test"]["last"]["pixel_errors"],flush=True)
    result={"data":"images/data.npz","recipes":"images/recipes.json","models":models,"selected_image_model":best_model["name"],
            "selected_finite_model":finite_nll["name"],"selection":"image models: minimum validation mean pixel-conditional NLL, then earlier step; no inference test metric used",
            "evaluation_slices":slices,"inference_inputs":"images/inference-inputs.npz","inference":inference,
            "baseline_noisy":{s:image_metrics(datasets[s]["x"],datasets[s]["y"]) for s in names},
            "spatial_order":"row-major, open boundaries; systematic and ICM visit 0..H*W-1, checkerboard visits parity0 then parity1",
            "coupling":"All weights and inference methods use identical saved uniforms indexed by sweep/image/site; ICM uses deterministic local maximization.",
            "best_visited_scope":"highest score among the saved initial state and end-of-sweep states, with earliest score within1e-12 of maximum",
            "adam":{"beta1":.9,"beta2":.999,"epsilon":1e-8,"learning_rate":cfg["image_learning_rate"]}}
    dump(out/"results.json",result)
    return result

def run_training(out_dir, config=None):
    cfg=dict(DEFAULT_CONFIG);cfg.update(config or {})
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    dump(out/"config.json",cfg)
    started=time.perf_counter()
    finite=finite_experiment(out/"finite",cfg)
    sampling=sampling_experiment(out/"sampling",cfg)
    images=image_experiment(out/"images",cfg,finite)
    result={"schema":"mrf-gibbs-2015-training-v1","config":cfg,
            "scope":"New fully specified experiments accompanying the 2015 lecture.",
            "tie_rule":"Scores within1e-12 of maximum choose the first canonical candidate; ICM chooses -1 when its two local scores tie within1e-12.",
            "draw_rule":"+1 iff saved uniform < p_plus; equality chooses -1",
            "finite":finite,"sampling":sampling,"images":images,
            "elapsed_seconds":time.perf_counter()-started}
    dump(out/"results.json",result)
    print("COMPLETE",out,"seconds",result["elapsed_seconds"],flush=True)
    return result

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--out",default=str(Path(__file__).parent/"training"));ap.add_argument("--config")
    args=ap.parse_args();config=json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else None
    run_training(args.out,config)
