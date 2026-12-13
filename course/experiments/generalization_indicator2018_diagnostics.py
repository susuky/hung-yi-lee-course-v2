"""Exact input Jacobians and interpolation diagnostics for Indicator2018.
All computations use saved weights; no network training occurs here.
"""
from pathlib import Path
import os,json,argparse
os.environ["OMP_NUM_THREADS"]="1";os.environ["MKL_NUM_THREADS"]="1";os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import torch
from torch.nn import functional as F
from generalization_indicator2018 import DEFAULT_OUT,save_json,load_data,make_model,load_state,measure

def weights(folder,checkpoint="final"):
    z=np.load(Path(folder)/(checkpoint+".npz"))
    return {k:torch.from_numpy(z[k].astype(np.float64)) for k in z.files}

def forward(w,x):
    a=x@w["0.weight"].T+w["0.bias"];h=a.clamp(min=0)
    b=h@w["2.weight"].T+w["2.bias"];g=b.clamp(min=0)
    z=g@w["4.weight"].T+w["4.bias"]
    return z,a>0,b>0

@torch.no_grad()
def sensitivity(w,x,y=None,keep_jacobian=False):
    x=torch.as_tensor(x,dtype=torch.float64)
    z,d1,d2=forward(w,x);p=z.softmax(1)
    jh=torch.einsum("oi,bi,ij,bj,jk->bok",w["4.weight"],d2.double(),w["2.weight"],d1.double(),w["0.weight"])
    mean=(p[:,:,None]*jh).sum(1,keepdim=True)
    jp=p[:,:,None]*(jh-mean)
    out={"logits":z.numpy(),"probabilities":p.numpy(),"logit_norm":jh.square().sum((1,2)).sqrt().numpy(),
        "probability_norm":jp.square().sum((1,2)).sqrt().numpy(),"mask1":d1.numpy(),"mask2":d2.numpy()}
    if y is not None:
        y=np.asarray(y);delta=p.clone();delta[torch.arange(len(y)),torch.from_numpy(y.astype(np.int64))]-=1
        jloss=(delta[:,:,None]*jh).sum(1)
        ce=-z.log_softmax(1)[torch.arange(len(y)),torch.from_numpy(y.astype(np.int64))]
        out.update(loss_gradient_norm=jloss.square().sum(1).sqrt().numpy(),ce=ce.numpy(),correct=(z.argmax(1).numpy()==y))
        if keep_jacobian:out["loss_gradient"]=jloss.numpy()
    if keep_jacobian:out.update(logit_jacobian=jh.numpy(),probability_jacobian=jp.numpy())
    return out

def chunks(w,x,y=None,keep=False,size=96):
    parts=[]
    for start in range(0,len(x),size):
        parts.append(sensitivity(w,x[start:start+size],None if y is None else y[start:start+size],keep))
    return {k:np.concatenate([a[k] for a in parts]) for k in parts[0]}

def balanced(y,per,seed):
    rng=np.random.default_rng(seed)
    return np.concatenate([rng.permutation(np.flatnonzero(y==c))[:per] for c in range(10)]).astype(np.int32)

def ranking(a):
    order=np.argsort(a,kind="stable");r=np.empty(len(a),float);i=0
    while i<len(a):
        j=i+1
        while j<len(a) and a[order[j]]==a[order[i]]:j+=1
        r[order[i:j]]=(i+j-1)/2;i=j
    return r

def correlation(a,b):
    if np.std(a)==0 or np.std(b)==0:return None
    return float(np.corrcoef(a,b)[0,1])

def run_sensitivity(out=DEFAULT_OUT):
    out=Path(out);dest=out/"sensitivity";dest.mkdir(exist_ok=True);data=load_data(out)
    main=json.loads((out/"results.json").read_text(encoding="utf-8"))["runs"]
    ext=json.loads((out/"extended-results.json").read_text(encoding="utf-8"))["runs"]
    runs=main+[{**r,"name":Path(r["folder"]).name} for r in ext]
    ids={s:balanced(y.numpy(),100,2026111504+i) for i,(s,(x,y)) in enumerate(data.items()) if s in ["train","test"]}
    np.savez_compressed(dest/"sample-indices.npz",**ids)
    summaries=[]
    for r in runs:
        w=weights(r["folder"]);summary={"name":r["name"],"seed":r["seed"],"batch_size":r["batch_size"],
            "learning_rate":r["learning_rate"],"extended":r["name"].startswith("extended-"),
            "train_accuracy":r["final"]["train"]["accuracy"],"test_accuracy":r["final"]["test"]["accuracy"],
            "accuracy_gap":r["final"]["train"]["accuracy"]-r["final"]["test"]["accuracy"]}
        for split in ["train","test"]:
            x,y=data[split];a=chunks(w,x[ids[split]].numpy(),y[ids[split]].numpy())
            np.savez_compressed(dest/(r["name"]+"-"+split+".npz"),**a)
            summary[split]={k:{"mean":float(a[k].mean()),"median":float(np.median(a[k])),"q90":float(np.quantile(a[k],.9))}
                for k in ["probability_norm","logit_norm","loss_gradient_norm","ce"]}
        sample=chunks(w,data["test"][0][ids["test"][:12]].numpy(),data["test"][1][ids["test"][:12]].numpy(),True,size=12)
        np.savez_compressed(dest/(r["name"]+"-jacobian-sample.npz"),indices=ids["test"][:12],**sample)
        summaries.append(summary);print(json.dumps({"sensitivity_done":r["name"],"Jp":summary["test"]["probability_norm"]["mean"],
            "loss_gradient":summary["test"]["loss_gradient_norm"]["mean"]}),flush=True)
    associations=[]
    for group,rows in [("main30",summaries[:30]),("all33",summaries)]:
        for metric in ["probability_norm","logit_norm","loss_gradient_norm"]:
            a=np.array([r["test"][metric]["mean"] for r in rows])
            for target in ["accuracy_gap","test_accuracy"]:
                b=np.array([r[target] for r in rows]);associations.append({"group":group,"indicator":metric,"target":target,
                    "pearson":correlation(a,b),"spearman":correlation(ranking(a),ranking(b))})
    full=[]
    for name in ["b64-lr0p03-s17","extended-b1024-lr0p1-s17"]:
        w=weights(out/name);x,y=data["test"];a=chunks(w,x.numpy(),y.numpy())
        np.savez_compressed(dest/(name+"-test-full.npz"),**a)
        ordered=np.argsort(a["probability_norm"]);bins=[]
        for idx in np.array_split(ordered,10):
            bins.append({"n":len(idx),"Jp_mean":float(a["probability_norm"][idx].mean()),
                "error_rate":float(1-a["correct"][idx].mean()),"ce":float(a["ce"][idx].mean())})
        wrong=np.flatnonzero(~a["correct"]);chosen=wrong[np.argsort(a["probability_norm"][wrong])[:6]]
        full.append({"name":name,"deciles":bins,"low_sensitivity_errors":[{"test_index":int(i),"label":int(y[i]),
            "prediction":int(a["logits"][i].argmax()),"confidence":float(a["probabilities"][i].max()),
            "Jp":float(a["probability_norm"][i]),"loss_gradient":float(a["loss_gradient_norm"][i]),"ce":float(a["ce"][i])} for i in chosen]})
    protocol={"checkpoint":"final weights","arithmetic":"float64 exact chain rule from stored float32 weights",
        "samples":"fixed stratified 1000 train and 1000 test points, 100 per digit, shared across 33 runs",
        "probability":"Jp=(diag(p)-p p^T) Jlogit; report mean of per-example Frobenius norms",
        "loss":"per-example cross-entropy input gradient Jlogit^T(p-onehot(y)); no batch-average factor",
        "full_test":"two prespecified models on all10000 test examples","correlation":"descriptive across this fixed grid; grouped settings share seeds"}
    save_json(dest/"results.json",{"protocol":protocol,"runs":summaries,"associations":associations,"full_test":full})

def run_interpolation(out=DEFAULT_OUT):
    out=Path(out);dest=out/"interpolation";dest.mkdir(exist_ok=True);data=load_data(out)
    pairs=[("batch-same-epochs","b64-lr0p1-s17","b1024-lr0p1-s17"),
           ("batch-matched-updates","b64-lr0p1-s17","extended-b1024-lr0p1-s17"),
           ("learning-rate","b64-lr0p03-s17","b64-lr0p1-s17")]
    alpha=np.linspace(-1,2,61);summaries=[]
    for name,left,right in pairs:
        wa=weights(out/left);wb=weights(out/right);m=make_model(17).double();rows=[]
        for t in alpha:
            w={k:(1-t)*wa[k]+t*wb[k] for k in wa};m.load_state_dict(w);row={"alpha":float(t)}
            for split in ["train","test"]:
                x,y=data[split];row[split],_=measure(m,x.double(),y)
            rows.append(row)
        np.savez_compressed(dest/(name+".npz"),alpha=alpha,
            train_ce=np.array([r["train"]["ce"] for r in rows]),test_ce=np.array([r["test"]["ce"] for r in rows]),
            train_accuracy=np.array([r["train"]["accuracy"] for r in rows]),test_accuracy=np.array([r["test"]["accuracy"] for r in rows]))
        summaries.append({"name":name,"left_at_alpha0":left,"right_at_alpha1":right,"rows":rows,
            "distance":float(torch.sqrt(sum((wa[k]-wb[k]).square().sum() for k in wa)))})
    save_json(dest/"results.json",{"formula":"theta(alpha)=(1-alpha) theta_A+alpha theta_B","alpha_range":[-1,2],
        "grid_points":61,"precision":"float64 with saved endpoints","pairs":summaries})

def run_input_planes(out=DEFAULT_OUT):
    out=Path(out);dest=out/"input-planes";dest.mkdir(exist_ok=True);data=load_data(out)
    x,y=data["test"];x=x.double();yy=y.numpy();same=np.flatnonzero(yy==6)[:3];different=np.array([np.flatnonzero(yy==c)[0] for c in [1,6,9]])
    axes=np.linspace(-1.25,1.25,65);u,v=np.meshgrid(axes,axes)
    angles=2*np.pi*np.arange(720)/720;angles3=2*np.pi*np.arange(3)/3
    circle=np.column_stack((.8*np.cos(angles),.8*np.sin(angles)))
    checkpoints={"initial":{k:v.double() for k,v in make_model(17).state_dict().items()},"trained":weights(out/"b64-lr0p03-s17")}
    summaries=[]
    for name,ids in [("three-sixes",same),("three-digits",different)]:
        anchors=x[ids].numpy();center=anchors.mean(0)
        basis_a=(2/3)*(anchors*np.cos(angles3)[:,None]).sum(0)/.8
        basis_b=(2/3)*(anchors*np.sin(angles3)[:,None]).sum(0)/.8
        grid=center+u.ravel()[:,None]*basis_a+v.ravel()[:,None]*basis_b
        curve=center+circle[:,0,None]*basis_a+circle[:,1,None]*basis_b
        common={"ids":ids,"anchors":anchors,"labels":yy[ids],"axes":axes,"basis_a":basis_a,"basis_b":basis_b,
            "center":center,"circle":circle,"angles":angles}
        stats={"name":name,"test_indices":ids.tolist(),"labels":yy[ids].tolist(),
            "grid_pixel_outside01_fraction":float(((grid<0)|(grid>1)).mean()),"grid_min":float(grid.min()),"grid_max":float(grid.max())}
        for checkpoint,w in checkpoints.items():
            g=chunks(w,grid);c=chunks(w,curve)
            np.savez_compressed(dest/(name+"-"+checkpoint+".npz"),**common,
                grid_probability_norm=g["probability_norm"].reshape(u.shape),grid_prediction=g["logits"].argmax(1).reshape(u.shape),
                grid_mask1=g["mask1"].reshape((*u.shape,32)),grid_mask2=g["mask2"].reshape((*u.shape,16)),
                curve_probability_norm=c["probability_norm"],curve_prediction=c["logits"].argmax(1),
                curve_masks=np.concatenate([c["mask1"],c["mask2"]],1))
            masks=np.concatenate([c["mask1"],c["mask2"]],1)
            stats[checkpoint]={"probability_norm_mean":float(c["probability_norm"].mean()),
                "sampled_unit_switches_including_closure":int((masks!=np.roll(masks,-1,axis=0)).sum()),
                "sampled_class_changes_including_closure":int((c["logits"].argmax(1)!=np.roll(c["logits"].argmax(1),-1)).sum())}
        summaries.append(stats)
    save_json(dest/"results.json",{"grid":"65x65 coordinates on the affine plane through 3 held-out MNIST images",
        "ellipse":"image of radius0.8 circle through equilateral vertices; passes exactly through all3 images",
        "pixels":"affine image combinations are un-clipped and can leave[0,1]; labelled as synthetic probes",
        "switches":"counted from 720 consecutive samples including loop closure, not exact region count","runs":summaries})

def run_toys(out=DEFAULT_OUT):
    out=Path(out);dest=out/"sensitivity";dest.mkdir(exist_ok=True)
    examples=[]
    for s in [-8.,-4.,0.,4.,8.]:
        p=1/(1+np.exp(-s));examples.append({"x":s,"true_label":1,"prediction":0 if s>=0 else 1,
            "p_class0":p,"Jp_F":np.sqrt(2)*p*(1-p),"CE":np.logaddexp(0,s),"loss_input_gradient":p})
    save_json(out/"analytic-examples.json",{
        "lecture_jacobian":{"x":[1,2,3],"f":[7,6],"J":[[1,3,2],[0,0,2]],"frobenius":float(np.sqrt(18))},
        "cross_term_counterexample":{"logits":"(x,x)","logit_J":[[1],[1]],"probabilities":[.5,.5],
            "exact_Jp":[[0],[0]],"target_row_squared_norm_exact":0.,"squared_terms_without_cross_terms":.125},
        "confidence_examples":examples,
        "norm":{"A":[[3,0],[0,4]],"spectral":4.,"flattened_L2_Frobenius":5.},
        "hessian_blocks":{"H":[[1,.9],[.9,1]],"eigenvalues":[.1,1.9],"full_spectral":1.9,"max_diagonal_block_spectral":1.},
        "negative_curvature":{"H":[[-4,0],[0,1]],"spectral_norm":4.,"lambda_max":1.,
            "unit_ball_max_half_delta_H_delta":.5},
        "input_units":"x_pixel=255*x_01 so d p/d x_pixel=(1/255)*d p/d x_01"
    })

if __name__=="__main__":
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=["sensitivity","interpolation","planes","toys","all"],default="all");args=p.parse_args()
    for name,fun in [("sensitivity",run_sensitivity),("interpolation",run_interpolation),("planes",run_input_planes),("toys",run_toys)]:
        if args.mode in ["all",name]:fun();print(json.dumps({"stage":name,"complete":True}),flush=True)
