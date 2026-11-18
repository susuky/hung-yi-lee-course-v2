"""Actual sine-task learning for the 2019 MAML illustrated lesson.
Four methods share each seed's initial parameters, task tape, and evaluation tasks.
No author evaluation uses a training-task query point to adapt at test time.
"""
from pathlib import Path
import argparse,json,time,math
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/maml-2019"
DTYPE=torch.float32
SHAPES=((40,1),(40,),(40,40),(40,),(1,40),(1,))
SIZES=tuple(int(np.prod(s)) for s in SHAPES)
P=sum(SIZES)
METHODS=("maml","fomaml","reptile2","pooled")
ALPHA=.01
META_LR=.001
ADAPT_STEPS=(0,1,5,10,32)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")

def array(x):
    return x.detach().cpu().numpy()

def tensor(x):
    return torch.as_tensor(x,dtype=DTYPE)

def initial(seed):
    # NumPy Generator gives the exact same initial vector to all four methods.
    r=np.random.default_rng(seed)
    vals=[]
    for shape in SHAPES:
        if len(shape)==2:
            lim=1/math.sqrt(shape[1])
        else:
            # fan-in of the corresponding weight matrix
            lim={40:1/math.sqrt(40),1:1/math.sqrt(40)}[shape[0]]
        vals.append(r.uniform(-lim,lim,size=shape).astype("float32").ravel())
    return np.concatenate(vals)

def forward(w,x):
    single=w.ndim==1
    if single:
        w=w[None,:]
        if x.ndim==2: x=x[None,:,:]
    z=torch.split(w,SIZES,dim=-1)
    W1,b1,W2,b2,W3,b3=[a.reshape(w.shape[0],*s) for a,s in zip(z,SHAPES)]
    h1=torch.relu(x@W1.transpose(1,2)+b1[:,None,:])
    h2=torch.relu(h1@W2.transpose(1,2)+b2[:,None,:])
    y=h2@W3.transpose(1,2)+b3[:,None,:]
    return y

def task_loss(w,x,y):
    return ((forward(w,x)-y)**2).mean(dim=(1,2))

def make_tasks(r,n,k=10):
    a=r.uniform(.1,5,n).astype("float32")
    b=r.uniform(0,2*np.pi,n).astype("float32")
    xs=r.uniform(-5,5,(n,k,1)).astype("float32")
    ys=a[:,None,None]*np.sin(xs+b[:,None,None])
    return a,b,xs,ys.astype("float32")

def prepare(steps=3000,batch=8,seeds=(17,29,43),out=OUT):
    out.mkdir(parents=True,exist_ok=True)
    protocol={"lesson":"maml-2019","source_problem":"sine amplitude/phase tasks",
      "architecture":[1,40,40,1],"activation":"ReLU","parameter_shapes":SHAPES,
      "parameter_count":P,"dtype":"float32","seeds":list(seeds),"methods":list(METHODS),
      "outer_updates":steps,"tasks_per_update":batch,"support_points":10,"query_points":10,
      "amplitude_range":[.1,5],"phase_range":[0,2*np.pi],"x_range":[-5,5],
      "target":"a*sin(x+b)","inner_sgd_lr":ALPHA,
      "outer_optimizer":"Adam","outer_lr":META_LR,"betas":[.9,.999],"eps":1e-8,
      "weight_decay":0,"gradient_clipping":None,
      "reptile2_gradient":"mean((theta-theta_after_support_then_query)/(2*inner_lr))",
      "pooled_objective":"mean MSE on concatenated support and query points",
      "selection":"lowest mean validation 101-point grid MSE after exactly one support SGD step; earliest checkpoint breaks equal values; includes step 0",
      "checkpoint_every":100,"dev_tasks":128,"test_tasks":256,"grid_points":101,
      "evaluation_adaptation_steps":list(ADAPT_STEPS),
      "evaluation_adaptation":"all methods use the same support set and plain SGD lr .01",
      "source_phase_note":"Original Finn code uses [0,pi] and sin(x-phase); this experiment follows Reptile/HW13 full-cycle tasks.",
      "initialization":"same saved NumPy Generator(seed) vector for all four methods; weight uniform +/-1/sqrt(fan_in), biases uniform +/-1/sqrt(40)",
      "saved_scope":"all outer parameter vectors and outer gradients; first task-level inner derivative/HVP; Adam final moments; all selected/final task predictions and adaptation parameters"}
    dump(out/"protocol.json",protocol)
    for seed in seeds:
        dest=out/f"seed-{seed}"
        dest.mkdir(parents=True,exist_ok=True)
        r=np.random.default_rng(seed+1000)
        a=r.uniform(.1,5,(steps,batch)).astype("float32")
        b=r.uniform(0,2*np.pi,(steps,batch)).astype("float32")
        xs=r.uniform(-5,5,(steps,batch,10,1)).astype("float32")
        xq=r.uniform(-5,5,(steps,batch,10,1)).astype("float32")
        np.savez_compressed(dest/"training-tape.npz",amplitude=a,phase=b,support_x=xs,query_x=xq,initial=initial(seed))
        ev={}
        for name,n,offset in (("dev",128,2000),("test",256,3000)):
            aa,bb,xx,yy=make_tasks(np.random.default_rng(seed+offset),n)
            grid=np.linspace(-5,5,101,dtype="float32")[None,:,None]
            gx=np.repeat(grid,n,axis=0)
            gy=aa[:,None,None]*np.sin(gx+bb[:,None,None])
            ev.update({name+"_amplitude":aa,name+"_phase":bb,name+"_support_x":xx,
                       name+"_support_y":yy,name+"_query_x":gx,name+"_query_y":gy.astype("float32")})
        np.savez_compressed(dest/"evaluation-tasks.npz",**ev)
    print(json.dumps({"prepared":str(out),"seeds":list(seeds),"steps":steps,"parameters":P}),flush=True)

def evaluate(theta,ev,split,steps=ADAPT_STEPS,keep=True):
    xs=tensor(ev[split+"_support_x"]);ys=tensor(ev[split+"_support_y"])
    xq=tensor(ev[split+"_query_x"]);yq=tensor(ev[split+"_query_y"])
    w=tensor(theta).detach()[None,:].repeat(len(xs),1).requires_grad_(True)
    pred=[];weights=[];loss=[];support_loss=[]
    for k in range(max(steps)+1):
        if k in steps:
            with torch.no_grad():
                pp=forward(w,xq)
                ll=((pp-yq)**2).mean(dim=(1,2))
                ss=task_loss(w,xs,ys)
            loss.append(array(ll));support_loss.append(array(ss))
            if keep: pred.append(array(pp).squeeze(-1));weights.append(array(w).copy())
        if k<max(steps):
            gs=torch.autograd.grad(task_loss(w,xs,ys).sum(),w)[0]
            w=(w-ALPHA*gs).detach().requires_grad_(True)
    out={"steps":np.asarray(steps),"mse":np.asarray(loss),"support_mse":np.asarray(support_loss)}
    if keep: out.update(predictions=np.asarray(pred),adapted_weights=np.asarray(weights))
    return out

def first_mechanism(theta,xs,ys,xq,yq):
    w=theta.detach()[None,:].repeat(len(xs),1).requires_grad_(True)
    ls=task_loss(w,xs,ys)
    gs=torch.autograd.grad(ls.sum(),w,create_graph=True)[0]
    w1=w-ALPHA*gs
    lq=task_loss(w1,xq,yq)
    gq=torch.autograd.grad(lq.sum(),w1,retain_graph=True)[0]
    hvp=torch.autograd.grad((gs*gq.detach()).sum(),w)[0]
    pooledw=w.detach().requires_grad_(True)
    gp=torch.autograd.grad(task_loss(pooledw,torch.cat([xs,xq],1),torch.cat([ys,yq],1)).sum(),pooledw)[0]
    out={"support_x":array(xs),"support_y":array(ys),"query_x":array(xq),"query_y":array(yq),
      "support_loss":array(ls),"query_after_one":array(lq),"support_gradient":array(gs),
      "adapted_once":array(w1),"query_gradient_at_adapted":array(gq),"support_hvp_query":array(hvp),
      "full_meta_gradient":array((gq-ALPHA*hvp).mean(0)),
      "first_order_meta_gradient":array(gq.mean(0)),
      "reptile2_meta_gradient":array((gs+gq).mean(0)/2),
      "pooled_meta_gradient":array(gp.mean(0))}
    return out

def run_seed(seed,steps=3000,batch=8,out=OUT,methods=METHODS):
    dest=out/f"seed-{seed}"
    tape=np.load(dest/"training-tape.npz")
    ev=np.load(dest/"evaluation-tasks.npz")
    init=tape["initial"].copy()
    initial_eval=evaluate(init,ev,"test")
    np.savez_compressed(dest/"random-initial-evaluation.npz",**initial_eval)
    initial_dev=float(evaluate(init,ev,"dev",steps=(1,),keep=False)["mse"].mean())
    seed_results=[]
    for method in methods:
        started=time.time()
        theta=torch.nn.Parameter(tensor(init).clone())
        opt=torch.optim.Adam([theta],lr=META_LR,betas=(.9,.999),eps=1e-8,weight_decay=0,foreach=False)
        hist=np.empty((steps+1,P),dtype="float32");hist[0]=init
        grads=np.empty((steps,P),dtype="float32")
        losses=np.empty((steps,3),dtype="float32")
        norms=np.empty(steps,dtype="float32")
        checkpoint_steps=[0];checkpoint_weights=[init.copy()];dev_values=[initial_dev]
        first=None
        for t in range(steps):
            aa=tensor(tape["amplitude"][t])[:,None,None]
            bb=tensor(tape["phase"][t])[:,None,None]
            xs=tensor(tape["support_x"][t]);xq=tensor(tape["query_x"][t])
            ys=aa*torch.sin(xs+bb);yq=aa*torch.sin(xq+bb)
            if t==0: first=first_mechanism(theta,xs,ys,xq,yq)
            opt.zero_grad(set_to_none=True)
            if method=="pooled":
                w=theta[None,:].expand(batch,-1)
                sl=task_loss(w,xs,ys)
                ql=task_loss(w,xq,yq)
                obj=(sl+ql).mean()/2
                grad=torch.autograd.grad(obj,theta)[0]
            else:
                w=theta[None,:].repeat(batch,1)
                sl=task_loss(w,xs,ys)
                gs=torch.autograd.grad(sl.sum(),w,create_graph=(method=="maml"))[0]
                w1=w-ALPHA*gs
                ql=task_loss(w1,xq,yq)
                obj=ql.mean()
                if method in ("maml","fomaml"):
                    grad=torch.autograd.grad(obj,theta)[0]
                else:
                    gq=torch.autograd.grad(ql.sum(),w1)[0]
                    w2=w1-ALPHA*gq
                    # Average of the two within-task gradients sets the outer scale.
                    grad=((theta[None,:]-w2)/(2*ALPHA)).mean(0).detach()
            theta.grad=grad.detach()
            grads[t]=array(grad)
            norms[t]=float(torch.linalg.vector_norm(grad).detach())
            losses[t]=[float(sl.mean().detach()),float(ql.mean().detach()),float(obj.detach())]
            opt.step()
            hist[t+1]=array(theta)
            if (t+1)%100==0 or t+1==steps:
                dd=float(evaluate(array(theta),ev,"dev",steps=(1,),keep=False)["mse"].mean())
                checkpoint_steps.append(t+1);checkpoint_weights.append(array(theta).copy());dev_values.append(dd)
                if (t+1)%500==0 or t+1==steps:
                    print(json.dumps({"seed":seed,"method":method,"step":t+1,"dev_after_one_mse":dd,"seconds":round(time.time()-started,2)}),flush=True)
        cp=np.asarray(checkpoint_weights)
        best=int(np.argmin(dev_values))
        chosen=cp[best]
        moment=opt.state[theta]
        np.savez_compressed(dest/(method+"-training.npz"),weights=hist,gradient=grads,losses=losses,gradient_norm=norms,
            checkpoint_steps=np.asarray(checkpoint_steps),checkpoint_weights=cp,dev_mse=np.asarray(dev_values),
            selected=chosen,final=array(theta),adam_first_m=.1*grads[0],adam_first_v=.001*grads[0]**2,
            adam_final_m=array(moment["exp_avg"]),adam_final_v=array(moment["exp_avg_sq"]))
        np.savez_compressed(dest/(method+"-first-step.npz"),**first,actual_outer_gradient=grads[0],after_outer=hist[1])
        metrics={}
        for stop,ww in (("selected",chosen),("final",hist[-1])):
            for split in ("dev","test"):
                ee=evaluate(ww,ev,split)
                np.savez_compressed(dest/(method+"-"+stop+"-"+split+".npz"),**ee)
                metrics[stop+"_"+split]={"steps":list(ADAPT_STEPS),"mean_mse":ee["mse"].mean(1).tolist(),
                    "median_mse":np.median(ee["mse"],axis=1).tolist(),
                    "task_sd":ee["mse"].std(1,ddof=1).tolist()}
        record={"seed":seed,"method":method,"outer_updates":steps,"selected_step":int(checkpoint_steps[best]),
            "selected_dev_after_one_mse":float(dev_values[best]),"seconds":time.time()-started,"metrics":metrics}
        dump(dest/(method+"-result.json"),record)
        seed_results.append(record)
        print(json.dumps({"completed":method,"seed":seed,"selected_step":record["selected_step"],"test_mse":metrics["selected_test"]["mean_mse"]}),flush=True)
    dump(dest/"results.json",seed_results)
    return seed_results

def summary(out=OUT):
    runs=[]
    for p in sorted(out.glob("seed-*/results.json")):runs.extend(json.loads(p.read_text()))
    means={}
    for method in METHODS:
        part=[x for x in runs if x["method"]==method]
        if not part:continue
        vals=np.asarray([x["metrics"]["selected_test"]["mean_mse"] for x in part])
        means[method]={"seeds":[x["seed"] for x in part],"steps":list(ADAPT_STEPS),"mean":vals.mean(0).tolist(),
                      "seed_sd":vals.std(0,ddof=1).tolist() if len(vals)>1 else [0]*len(ADAPT_STEPS)}
    obj={"run_count":len(runs),"outer_updates":sum(x["outer_updates"] for x in runs),"runs":runs,"aggregate":means}
    dump(out/"results.json",obj);print(json.dumps({"runs":len(runs),"aggregate":means}),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("action",choices=["prepare","run","summary"])
    ap.add_argument("--seed",type=int,default=17);ap.add_argument("--steps",type=int,default=3000)
    ap.add_argument("--batch",type=int,default=8);ap.add_argument("--out",default=str(OUT))
    ap.add_argument("--seeds",type=int,nargs="+",default=[17,29,43])
    args=ap.parse_args();out=Path(args.out)
    if args.action=="prepare":prepare(args.steps,args.batch,args.seeds,out)
    elif args.action=="run":run_seed(args.seed,args.steps,args.batch,out)
    else:summary(out)
