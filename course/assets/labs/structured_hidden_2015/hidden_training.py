"""Actual pixel-to-box training for the two MLDS2015 illustrated lessons.
run_training(output_dir, config) owns one self-contained saved experiment.
The fixed forty examples in hidden_examples.py are independent of these runs.
"""
from pathlib import Path
import itertools
import json
import time
import numpy as np
import scipy
from hidden_core import boxes,all_iou,integral_image,rectangle_sums,solve_qp,jsonable

DEFAULT_CONFIG={
    "seed":421,"side":8,"target_width":3,"target_height":3,
    "train_size":32,"valid_size":24,"test_size":48,
    "noise_std":.045,"background_gradient":.02,"target_amplitude":.24,
    "distractors":2,"C_values":[1.,10.,100.],"latent_seeds":[17,31],
    "latent_outer_rounds":6,"include_zero_initialization":True,
    "sampled_boxes":24,"cutting_plane_rounds":100,"oracle_tolerance":1e-7,
    "qp_ftol":1e-11,"qp_maxiter":3000
}
ARGMAX_ATOL=1e-10


def first_maximum(a,axis=-1):
    """Select the first candidate within 1e-10 of the row maximum."""
    a=np.asarray(a)
    return np.argmax(a>=np.max(a,axis=axis,keepdims=True)-ARGMAX_ATOL,axis=axis)


FEATURE_NAMES=[
    "right_mean_minus_left_mean","bottom_mean_minus_top_mean",
    "inside_mean_minus_outside_mean","horizontal_centered_moment",
    "vertical_centered_moment","width_over_side","height_over_side",
    "area_over_image_area","squared_size_distance_over_image_area","head_bias"
]


def feature_matrix(image,candidate_boxes,reference_width,reference_height):
    x=np.asarray(image,dtype=np.float64);H,W=x.shape;q=np.asarray(candidate_boxes,int)
    l,t,r,b=q.T;ww=r-l;hh=b-t;aa=ww*hh
    integral=integral_image(x);s=rectangle_sums(integral,q);total=x.sum()
    inside=s/aa;outside=np.full(len(q),total/(H*W))
    m=aa<H*W;outside[m]=(total-s[m])/(H*W-aa[m])
    midx=l+ww//2;midy=t+hh//2
    qleft=np.c_[l,t,midx,b];qtop=np.c_[l,t,r,midy]
    leftsum=rectangle_sums(integral,qleft);topsum=rectangle_sums(integral,qtop)
    lr=np.zeros(len(q));tb=np.zeros(len(q))
    m=ww>1;leftcount=(midx-l)*hh
    lr[m]=(s[m]-leftsum[m])/(aa[m]-leftcount[m])-leftsum[m]/leftcount[m]
    m=hh>1;topcount=(midy-t)*ww
    tb[m]=(s[m]-topsum[m])/(aa[m]-topcount[m])-topsum[m]/topcount[m]
    xx=np.arange(W)[None,:];yy=np.arange(H)[:,None]
    sx=rectangle_sums(integral_image(x*xx),q);sy=rectangle_sums(integral_image(x*yy),q)
    mx=(sx-((l+r-1)/2)*s)/(aa*np.maximum((ww-1)/2,.5))
    my=(sy-((t+b-1)/2)*s)/(aa*np.maximum((hh-1)/2,.5))
    return np.c_[lr,tb,inside-outside,mx,my,ww/W,hh/H,aa/(H*W),
                 ((ww-reference_width)**2+(hh-reference_height)**2)/(H*W),
                 np.ones(len(q))]


def make_split(config,seed,n,amplitude=None,brightness=0.,large=False):
    rng=np.random.default_rng(seed);S=int(config["side"])
    tw=int(config["target_width"])+(1 if large else 0)
    th=int(config["target_height"])+(1 if large else 0)
    if max(tw,th)>S:raise ValueError("Target must fit inside the image")
    amp=float(config["target_amplitude"] if amplitude is None else amplitude)
    heads=np.arange(n,dtype=int)%2;rng.shuffle(heads)
    images=[];gold=[];noise_all=[];distractors=[]
    background_x=config["background_gradient"]*np.linspace(-1,1,S)[None,:]
    for i in range(n):
        noise=rng.normal(0,config["noise_std"],size=(S,S))
        image=.5+brightness+np.repeat(background_x,S,axis=0)+noise
        l=int(rng.integers(0,S-tw+1));t=int(rng.integers(0,S-th+1));db=[]
        # Low-amplitude distractors are applied first; the object overwrites its region.
        for _ in range(int(config["distractors"])):
            dl=int(rng.integers(0,S));dt=int(rng.integers(0,S))
            value=float(rng.choice([-1,1])*.12);image[dt,dl]+=value;db.append([dl,dt,value])
        sign=1. if heads[i]==0 else -1.
        template=amp*sign*np.linspace(-1,1,tw)[None,:]
        image[t:t+th,l:l+tw]=.5+brightness+template+noise[t:t+th,l:l+tw]
        images.append(image);gold.append([l,t,l+tw,t+th]);noise_all.append(noise);distractors.append(db)
    q=boxes(S,S);lookup={tuple(b):j for j,b in enumerate(q)}
    features=np.stack([feature_matrix(x,q,config["target_width"],config["target_height"]) for x in images])
    overlaps=np.stack([all_iou(q,b) for b in gold]);goldidx=np.array([lookup[tuple(b)] for b in gold])
    return {"images":np.asarray(images),"gold_boxes":np.asarray(gold),"true_heads":heads,
            "noise":np.asarray(noise_all),"distractor_events":np.asarray(distractors),
            "features":features,"iou":overlaps,"losses":1-overlaps,
            "gold_indices":goldidx,"boxes":q,"seed":seed,
            "amplitude":amp,"brightness":brightness,"target_width":tw,"target_height":th}


def create_data(config):
    seed=int(config["seed"]);n=int(config["test_size"])
    return {
        "train":make_split(config,seed+100,int(config["train_size"])),
        "valid":make_split(config,seed+200,int(config["valid_size"])),
        "test":make_split(config,seed+300,n),
        "low_contrast_test":make_split(config,seed+300,n,amplitude=config["target_amplitude"]/2),
        "brightness_test":make_split(config,seed+300,n,brightness=.1),
        "larger_test":make_split(config,seed+300,n,large=True)
    }


def predict(features,w):
    weights=np.asarray(w,dtype=float).reshape(-1,features.shape[-1])
    scores=np.einsum("nmd,hd->nmh",features,weights)
    flat=first_maximum(scores.reshape(len(features),-1),axis=1)
    return scores,flat//len(weights),flat%len(weights)


def metrics(data,w):
    scores,idx,head=predict(data["features"],w)
    overlaps=data["iou"][np.arange(len(idx)),idx]
    return {"mean_iou":float(overlaps.mean()),"mean_loss":float((1-overlaps).mean()),
            "iou_gt_half_correct":int((overlaps>.5).sum()),
            "exact_box_correct":int((idx==data["gold_indices"]).sum()),
            "n":len(idx),"predicted_box_indices":idx,"predicted_heads":head,"selected_iou":overlaps}


def scalar_metrics(data,w):
    return {k:v for k,v in metrics(data,w).items() if k not in ["predicted_box_indices","predicted_heads","selected_iou"]}


def candidate_constraints(data,head_count,gold_heads,working):
    f=data["features"];N,M,D=f.shape;A=[];b=[];owners=[];ids=[]
    for i in range(N):
        for j,h in sorted(working[i]):
            if j==data["gold_indices"][i]:continue
            row=np.zeros(head_count*D)
            gh=int(gold_heads[i]);row[gh*D:(gh+1)*D]+=f[i,data["gold_indices"][i]]
            row[h*D:(h+1)*D]-=f[i,j]
            A.append(row);b.append(data["losses"][i,j]);owners.append(i);ids.append((i,j,h))
    return np.asarray(A).reshape(-1,head_count*D),np.asarray(b),np.asarray(owners,int),np.asarray(ids,int).reshape(-1,3)


def oracle(data,w,gold_heads,mode):
    scores,_,_=predict(data["features"],w);N,M,H=scores.shape
    aug=scores+data["losses"][:,:,None]
    aug[np.arange(N),data["gold_indices"],:]=-np.inf
    if mode=="independent":
        keep=np.zeros((N,1,H),bool);keep[np.arange(N),0,data["true_heads"]]=True
        aug=np.where(keep,aug,-np.inf)
    flat=first_maximum(aug.reshape(N,-1),axis=1);j=flat//H;h=flat%H
    goldscore=scores[np.arange(N),data["gold_indices"],gold_heads]
    required=np.maximum(0,aug[np.arange(N),j,h]-goldscore)
    return scores,aug,j,h,goldscore,required


def fit_convex(data,valid,head_count,gold_heads,mode,C,config,directory,
               initial_w=None,working=None,outer=0,step_offset=0):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    N,M,D=data["features"].shape
    w=np.zeros(head_count*D) if initial_w is None else np.asarray(initial_w).reshape(-1).copy()
    work=[set() for _ in range(N)] if working is None else [set(x) for x in working]
    if mode=="sampled" and not any(work):
        rng=np.random.default_rng(config["seed"]+900)
        for i in range(N):
            candidates=np.delete(np.arange(M),data["gold_indices"][i])
            picked=rng.choice(candidates,size=min(len(candidates),config["sampled_boxes"]),replace=False)
            work[i]={(int(j),h) for j in picked for h in range(head_count)}
    records=[];cc=float(C)/N
    for inner in range(config["cutting_plane_rounds"]):
        before=w.copy();A,b,owners,ids=candidate_constraints(data,head_count,gold_heads,work)
        q=solve_qp(A,b,owners,N,cc,initial=w,ftol=config["qp_ftol"],maxiter=config["qp_maxiter"])
        kkt_ok=(q.get("active_kkt_polished",False)
                and np.min(q["constraint_residual"],initial=0)>-1e-8
                and np.min(q["slack"],initial=0)>-1e-8
                and np.min(q["alpha"],initial=0)>-1e-8
                and np.min(q["slack_dual"],initial=0)>-1e-8
                and np.max(np.abs(q["stationarity"]),initial=0)<1e-8
                and abs(q["duality_gap"])<1e-8)
        if not q["success"] and not kkt_ok:
            raise RuntimeError(f"QP failed {mode} C={C}: {q['message']}")
        w=q["w"];scores,aug,js,hs,goldscore,required=oracle(data,w,gold_heads,mode)
        violations=required-q["slack"];added=[]
        if mode!="sampled":
            for i,(j,h) in enumerate(zip(js,hs)):
                if violations[i]>config["oracle_tolerance"] and (int(j),int(h)) not in work[i]:
                    work[i].add((int(j),int(h)));added.append([i,int(j),int(h)])
        step=step_offset+len(records);filename=f"step-{step:04d}.npz"
        np.savez_compressed(directory/filename,w_before=before,w=w,slack=q["slack"],
            alpha=q["alpha"],slack_dual=q["slack_dual"],A=A,b=b,owners=owners,
            constraint_ids=ids,gold_heads=gold_heads,training_scores=scores,
            training_augmented_scores=aug,oracle_box=js,oracle_head=hs,
            gold_scores=goldscore,required_slack=required,violation=violations,
            constraint_residual=q["constraint_residual"],stationarity=q["stationarity"])
        record={"step":step,"outer":outer,"inner":inner,"file":filename,
                "constraint_count":len(A),"C_per_example":cc,"primal":q["primal"],
                "dual":q["dual"],"duality_gap":q["duality_gap"],
                "kkt_polished":q.get("active_kkt_polished",True),
                "SLSQP_success":q["success"],"SLSQP_message":q.get("message","empty working set"),
                "final_KKT_accepted":bool(kkt_ok or len(A)==0),
                "max_violation":float(max(0,violations.max())),"added":added,
                "train":scalar_metrics(data,w),"valid":scalar_metrics(valid,w)}
        records.append(record)
        if mode=="sampled" or not added:break
    if mode!="sampled" and records[-1]["max_violation"]>max(config["oracle_tolerance"]*10,1e-6):
        raise RuntimeError(f"Unresolved oracle violation {records[-1]['max_violation']}")
    return {"w":w,"slack":q["slack"],"working":work,"records":records,
            "final":records[-1]}


def selection_key(metric,iteration=0):
    return (metric["mean_loss"],-metric["iou_gt_half_correct"],
            -metric["exact_box_correct"],iteration)


def fit_model(data,mode,C,config,directory,latent_seed=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    train=data["train"];N,M,D=train["features"].shape;H=1 if mode=="single" else 2
    if mode=="latent":
        w=np.zeros((H,D))
        if latent_seed is not None:
            rng=np.random.default_rng(latent_seed);w[:,:5]=rng.normal(0,.5,(H,5))
        w=w.ravel()
    else:w=np.zeros(H*D)
    initial=w.copy();records=[];outer_records=[];work=None;best=None
    limit=config["latent_outer_rounds"] if mode=="latent" else 1
    for outer in range(limit):
        if mode=="latent":
            gold_features=train["features"][np.arange(N),train["gold_indices"]]
            gold_heads=first_maximum(gold_features@w.reshape(H,D).T,axis=1)
        elif H==1:gold_heads=np.zeros(N,int)
        else:gold_heads=train["true_heads"].copy()
        before=w.copy()
        fitted=fit_convex(train,data["valid"],H,gold_heads,mode,C,config,directory,
                          initial_w=w,working=work,outer=outer,step_offset=len(records))
        w=fitted["w"];work=fitted["working"];records.extend(fitted["records"])
        after_heads=first_maximum(train["features"][np.arange(N),train["gold_indices"]]@w.reshape(H,D).T,axis=1)
        met=scalar_metrics(data["valid"],w)
        state={"outer":outer,"last_step":records[-1]["step"],"valid":met,
               "gold_heads":gold_heads,"gold_heads_after":after_heads,
               "completion_changes":int((gold_heads!=after_heads).sum()),
               "conditional_objective":records[-1]["primal"]}
        # Report the observed-box latent objective, using the best correct-box head.
        _,_,_,_,_,required=oracle(train,w,after_heads,"joint")
        state["observed_box_objective"]=float(.5*np.dot(w,w)+(C/N)*required.sum())
        outer_records.append(state)
        key=selection_key(met,outer)
        if best is None or key<best[0]:best=(key,w.copy(),outer,records[-1]["step"])
        print(directory.name,"outer",outer,"steps",len(fitted["records"]),
              "valid_iou",round(met["mean_iou"],6),
              "changed",state["completion_changes"],flush=True)
        if mode!="latent" or np.array_equal(gold_heads,after_heads):break
    result={"mode":mode,"C":float(C),"latent_seed":latent_seed,"head_count":H,
            "parameter_count":len(w),"initial_w":initial,"last_w":w,"best_w":best[1],
            "best_outer":best[2],"best_step":best[3],"trace":records,"outer_trace":outer_records,
            "validation_selection":"minimum mean IoU loss, then more IoU>.5 correct, then more exact boxes, then earlier outer iteration"}
    # Initial/best/last stages retain every split's complete candidate scores.
    stage_w={"initial":initial,"best":best[1],"last":w};stages={}
    written=[]
    for stage,sw in stage_w.items():
        reused=next((name for name,past in written if np.array_equal(past,sw)),None)
        if reused is not None:
            stages[stage]={"shared_stage":reused,**stages[reused]};continue
        arrays={"w":sw};summary={}
        for split,ds in data.items():
            score,idx,heads=predict(ds["features"],sw);met=metrics(ds,sw)
            arrays[split+"_scores"]=score;arrays[split+"_box_indices"]=idx
            arrays[split+"_heads"]=heads;arrays[split+"_iou"]=met["selected_iou"]
            summary[split]={k:v for k,v in met.items() if k not in ["predicted_box_indices","predicted_heads","selected_iou"]}
        filename=f"stage-{stage}.npz";np.savez_compressed(directory/filename,**arrays)
        stages[stage]={"file":filename,"metrics":summary};written.append((stage,sw.copy()))
    result["stages"]=stages
    (directory/"trace.json").write_text(json.dumps(jsonable(result),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result


def run_training(output_dir,config=None):
    cfg={**DEFAULT_CONFIG,**(config or {})};out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    cfg["feature_names"]=FEATURE_NAMES
    cfg["selection"]="Each convex fit uses the converged working-set solution. Latent models select outer iteration on validation. Each family then selects C/seed by validation mean IoU loss, IoU>.5 count, exact-box count, smaller C and seed."
    cfg["QP_objective"]=".5||w||^2 + (C/n_train) sum_i xi_i"
    cfg["box_convention"]="half-open (left,top,right,bottom)"
    cfg["argmax_tie_rule"]="Candidates within absolute 1e-10 of the maximum tie; choose the first in box-major, then head-major order. Gold completion uses increasing head index."
    cfg["software"]={"numpy":np.__version__,"scipy":scipy.__version__}
    (out/"config.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    start=time.time();data=create_data(cfg)
    datadir=out/"data";datadir.mkdir(exist_ok=True)
    for split,ds in data.items():
        arrays={k:v for k,v in ds.items() if isinstance(v,np.ndarray)}
        np.savez_compressed(datadir/(split+".npz"),**arrays)
    specs=[]
    for C in cfg["C_values"]:
        for mode in ["single","independent","joint","sampled"]:specs.append((mode,C,None))
        for seed in cfg["latent_seeds"]:specs.append(("latent",C,seed))
    if cfg["include_zero_initialization"]:specs.append(("latent",max(cfg["C_values"]),None))
    models=[]
    for mode,C,seed in specs:
        ctext=f"{float(C):g}".replace(".","p")
        name=f"{mode}-C{ctext}"+(f"-seed{seed}" if mode=="latent" and seed is not None else "-zero" if mode=="latent" else "")
        print("START",name,flush=True)
        res=fit_model(data,mode,C,cfg,out/"models"/name,latent_seed=seed)
        models.append({"id":name,"mode":mode,"C":float(C),"latent_seed":seed,
                       "path":"models/"+name+"/trace.json",
                       "best_outer":res["best_outer"],"best_step":res["best_step"],
                       "parameter_count":res["parameter_count"],
                       "steps":len(res["trace"]),
                       "stages":res["stages"]})
    selected={}
    for family in ["single","independent","joint","sampled","latent"]:
        choices=[m for m in models if m["mode"]==family]
        winner=min(choices,key=lambda m:(*selection_key(m["stages"]["best"]["metrics"]["valid"])[:3],
                                        m["C"],-1 if m["latent_seed"] is None else m["latent_seed"]))
        selected[family]=winner["id"]
    summary={"status":"complete","config":"config.json","data_files":{s:"data/"+s+".npz" for s in data},
             "models":models,"selected":selected,"elapsed_seconds":time.time()-start,
             "feature_names":FEATURE_NAMES,
             "paired_test_scope":"test/low_contrast_test/brightness_test share seed, heads, positions, noise and distractors; larger_test uses the same seed with enlarged target dimensions."}
    (out/"summary.json").write_text(json.dumps(jsonable(summary),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("COMPLETE",len(models),"models",round(summary["elapsed_seconds"],3),"seconds",flush=True)
    print("SELECTED",selected,flush=True)
    return summary


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default=str(Path(__file__).resolve().parent/"training"))
    parser.add_argument("--config",default=None)
    args=parser.parse_args()
    custom=json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else None
    run_training(args.output,custom)
