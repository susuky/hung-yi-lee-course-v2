"""Full-parameter curvature and two explicitly defined sharpness searches.
Uses saved networks and one fixed 500-example training subset. No retraining.
"""
from pathlib import Path
import os,json
os.environ["OMP_NUM_THREADS"]="1";os.environ["MKL_NUM_THREADS"]="1";os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import torch
from torch.nn import functional as F
from generalization_indicator2018 import DEFAULT_OUT,save_json,load_data
from generalization_indicator2018_diagnostics import weights,balanced,sensitivity

KEYS=["0.weight","0.bias","2.weight","2.bias","4.weight","4.bias"]
SHAPES=[(32,784),(32,),(16,32),(16,),(10,16),(10,)]
COUNTS=[int(np.prod(s)) for s in SHAPES]
def flatten(w):return torch.cat([w[k].reshape(-1) for k in KEYS])
def unpack(t):
    parts=torch.split(t,COUNTS)
    return {k:p.reshape(s) for k,p,s in zip(KEYS,parts,SHAPES)}
def logits(t,x):
    w=unpack(t);h=F.relu(F.linear(x,w["0.weight"],w["0.bias"]))
    h=F.relu(F.linear(h,w["2.weight"],w["2.bias"]))
    return F.linear(h,w["4.weight"],w["4.bias"])
def objective(t,x,y):return F.cross_entropy(logits(t,x),y,reduction="mean")
def loss_and_grad(t,x,y):
    t=t.detach().requires_grad_(True);loss=objective(t,x,y)
    g,=torch.autograd.grad(loss,t)
    return float(loss.detach()),g.detach()

def lanczos(theta,x,y,steps=32,seed=2026111509):
    t=theta.detach().requires_grad_(True);loss=objective(t,x,y)
    g,=torch.autograd.grad(loss,t,create_graph=True)
    def hvp(v):return torch.autograd.grad((g*v).sum(),t,retain_graph=True)[0].detach()
    gen=torch.Generator().manual_seed(seed);q=torch.randn(theta.numel(),generator=gen,dtype=torch.float64);q=q/q.norm()
    qs=[];hqs=[]
    for j in range(steps):
        qs.append(q);h=hvp(q);hqs.append(h);v=h.clone()
        Q=torch.stack(qs)
        for repeat in range(2):v=v-Q.T@(Q@v)
        if j==steps-1 or v.norm()<1e-12:break
        q=v/v.norm()
    Q=torch.stack(qs);HQ=torch.stack(hqs);small=(Q@HQ.T+HQ@Q.T)/2
    ev,V=torch.linalg.eigh(small);vmin=V[:,0]@Q;vmax=V[:,-1]@Q
    resmin=float((hvp(vmin)-ev[0]*vmin).norm());resmax=float((hvp(vmax)-ev[-1]*vmax).norm())
    # Three directional derivative comparisons, stored for a reviewer.
    checks=[]
    for k,v in enumerate([Q[0],vmin,vmax]):
        eps=1e-6;_,gp=loss_and_grad(theta+eps*v,x,y);_,gm=loss_and_grad(theta-eps*v,x,y)
        fd=(gp-gm)/(2*eps);h=hvp(v)
        checks.append({"direction":k,"epsilon":eps,"max_absolute_error":float((fd-h).abs().max()),
            "relative_l2":float((fd-h).norm()/h.norm().clamp(min=1e-15))})
    arrays={"theta":theta.numpy(),"gradient":g.detach().numpy(),"Q":Q.numpy(),"HQ":HQ.numpy(),
        "projected_H":small.numpy(),"ritz_values":ev.numpy(),"vmin":vmin.numpy(),"vmax":vmax.numpy()}
    result={"loss":float(loss.detach()),"gradient_norm":float(g.detach().norm()),"lambda_min_ritz":float(ev[0]),
        "lambda_max_ritz":float(ev[-1]),"residual_min":resmin,"residual_max":resmax,
        "projected_dimension":len(Q),"orthogonality_max_error":float((Q@Q.T-torch.eye(len(Q))).abs().max()),
        "directional_hvp_checks":checks}
    return result,arrays

def projected_search(theta,x,y,gradient,vmax,kind,epsilon,steps=16):
    base=float(objective(theta,x,y));n=theta.numel()
    # Three starts: first-order direction and both signs of the largest-curvature direction.
    directions=[gradient/gradient.norm().clamp(min=1e-15),vmax,-vmax]
    if kind=="ball":
        radius=torch.full_like(theta,epsilon)
        project=lambda d:d*torch.clamp(epsilon/d.norm().clamp(min=1e-30),max=1)
        starts=[epsilon*d for d in directions]
    else:
        radius=epsilon*(theta.abs()+1)
        project=lambda d:torch.minimum(torch.maximum(d,-radius),radius)
        starts=[radius*torch.sign(d) for d in directions]
    best=0.;best_delta=torch.zeros_like(theta);best_loss=base;traces=[]
    for start in starts:
        delta=project(start.clone());trace=[]
        for j in range(steps+1):
            val,grad=loss_and_grad(theta+delta,x,y);trace.append(val)
            if val>best_loss:best_loss=val;best_delta=delta.clone();best=val-base
            if j<steps:
                step=.25*epsilon*grad/grad.norm().clamp(min=1e-30) if kind=="ball" else .25*radius*torch.sign(grad)
                delta=project(delta+step)
        traces.append(trace)
    ratio=best/(1+base)
    return {"kind":kind,"epsilon":epsilon,"base_loss":base,"found_maximum_loss":best_loss,
        "found_loss_increase":best,"normalized_increase":ratio,"percent_increase":100*ratio,
        "delta_l2":float(best_delta.norm()),"max_constraint_ratio":float((best_delta.abs()/radius).max()) if kind=="scaled_box" else float(best_delta.norm()/epsilon),
        "starts":3,"steps_per_start":steps,"name":"projected gradient ascent estimate"},best_delta.numpy(),np.array(traces)

def run(out=DEFAULT_OUT):
    out=Path(out);dest=out/"curvature";dest.mkdir(exist_ok=True);data=load_data(out)
    xt,yt=data["train"];ids=balanced(yt.numpy(),50,2026111507);x=xt[ids].double();y=yt[ids]
    np.savez_compressed(dest/"subset.npz",indices=ids,images=x.numpy(),labels=y.numpy())
    main=json.loads((out/"results.json").read_text(encoding="utf-8"))["runs"]
    candidates=[(r["name"],r["folder"],1.) for r in main if r["seed"]==17]
    candidates.append(("extended-b1024-lr0p1-s17",str(out/"extended-b1024-lr0p1-s17"),1.))
    for c in [.1,10.]:candidates.append(("rescaled-c"+str(c).replace(".","p"),str(out/"b64-lr0p03-s17"),c))
    allrows=[]
    for name,folder,c in candidates:
        w=weights(folder)
        if c!=1:
            w["0.weight"]=c*w["0.weight"];w["0.bias"]=c*w["0.bias"];w["2.weight"]=w["2.weight"]/c
        theta=flatten(w);row,arrays=lanczos(theta,x,y);row.update(name=name,source=folder,scale_first_hidden=c)
        np.savez_compressed(dest/(name+"-lanczos.npz"),**arrays)
        g=torch.from_numpy(arrays["gradient"]);vmax=torch.from_numpy(arrays["vmax"]);searches=[];sa={}
        for kind,eps in [("ball",1e-4),("ball",.01),("scaled_box",.001)]:
            sr,delta,traces=projected_search(theta,x,y,g,vmax,kind,eps)
            sr["critical_point_quadratic_prediction"]=eps**2*max(row["lambda_max_ritz"],0)/(2*(1+row["loss"])) if kind=="ball" else None
            sr["first_order_scale"]=eps*row["gradient_norm"]/(1+row["loss"]) if kind=="ball" else None
            searches.append(sr);suffix=kind+"-"+str(eps).replace(".","p")
            sa[suffix+"-best_delta"]=delta;sa[suffix+"-traces"]=traces
        np.savez_compressed(dest/(name+"-search.npz"),**sa);row["searches"]=searches
        if c!=1:
            original=weights(folder);a=sensitivity(original,x[:25],y[:25].numpy(),True);b=sensitivity(w,x[:25],y[:25].numpy(),True)
            row["equivalence"]={k:float(np.max(np.abs(a[k]-b[k]))) for k in ["logits","probabilities","probability_jacobian","loss_gradient"]}
            np.savez_compressed(dest/(name+"-equivalence.npz"),**{"original_"+k:a[k] for k in ["logits","probability_jacobian"]},
                **{"rescaled_"+k:b[k] for k in ["logits","probability_jacobian"]})
        allrows.append(row);save_json(dest/"results.json",{"protocol":{
            "subset":"fixed stratified500 training points, 50 per digit","arithmetic":"float64 saved float32 weights",
            "Hessian":"full25818-parameter mean cross-entropy Hessian; all cross-layer blocks included using exact autodiff HVP",
            "eigenvalues":"32-dimensional Lanczos/Rayleigh-Ritz with twice full reorthogonalization; residuals retained",
            "search":"3 starts (gradient, +top Ritz vector, -top Ritz vector),16 projected ascent steps; include unperturbed point",
            "ball":"||delta||2<=epsilon, normalized rise/(1+L), no factor100 in HW formula",
            "scaled_box":"|delta_i|<=epsilon*(|theta_i|+1), percent rise=100*(maxfoundL-L)/(1+L), A=I",
            "selection":"all10 batch/lr settings at seed17 plus prespecified continuation and rescaling demonstration",
            "HVP":"ReLU autodiff convention at nondifferentiable zero is0; directional check step1e-6; Ritz values are estimates",
            "training":"none; original saved weights remain fixed"},"runs":allrows,"complete":len(allrows)==len(candidates)})
        print(json.dumps({"curvature_done":name,"lambda_max":row["lambda_max_ritz"],"gradient_norm":row["gradient_norm"],
            "residual_max":row["residual_max"],"box_percent":searches[-1]["percent_increase"]}),flush=True)
if __name__=="__main__":
    torch.set_num_threads(1);torch.set_num_interop_threads(1);run()
