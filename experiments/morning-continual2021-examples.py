"""Small, repeatable CPU study for the 2021 continual-learning lecture."""
from pathlib import Path
import argparse, copy, itertools, json, math, platform, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/morning-continual2021"
FIG = ROOT / "assets/diagrams/morning-continual2021"
NAMES = ["A", "B", "C"]
COLORS = ["#2463a6", "#df7d28"]

class Net(nn.Module):
    def __init__(self, classes=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 32), nn.ReLU(),
                                 nn.Linear(32, 32), nn.ReLU(),
                                 nn.Linear(32, classes))
    def forward(self, x):
        return self.net(x)

def snap(model):
    return {k:p.detach().clone() for k,p in model.named_parameters()}

def data(seed):
    result = []
    for domain, center_x in enumerate([-3.0, 0.0, 3.0]):
        item = {}
        for split, offset in [("train", 0), ("test", 10000)]:
            rng = np.random.default_rng(seed + offset + domain*100)
            xs, ys = [], []
            for label in [0,1]:
                center_y = (2*label-1) * (-1 if domain==1 else 1)
                points = rng.normal(0,0.35,(200,2)) + [center_x,center_y]
                points[:,0] /= 3.0
                xs.append(points.astype("float32"))
                ys.append(np.full(200,label,dtype="int64"))
            item[split] = (torch.from_numpy(np.concatenate(xs)),
                           torch.from_numpy(np.concatenate(ys)))
        result.append(item)
    return result

@torch.no_grad()
def score(model, x, y, allowed=None):
    logits = model(x)
    if allowed is not None:
        logits = logits[:,allowed]
        predicted = torch.tensor(allowed)[logits.argmax(1)]
        lookup={label:i for i,label in enumerate(allowed)}
        target=torch.tensor([lookup[int(v)] for v in y])
    else:
        predicted = logits.argmax(1)
        target=y
    return {"correct":int((predicted==y).sum()), "count":len(y),
            "accuracy":float((predicted==y).float().mean()),
            "ce":float(F.cross_entropy(logits,target))}

def all_scores(model, tasks):
    return [score(model,*t["test"]) for t in tasks]

def metrics(rows):
    r=np.asarray(rows,dtype=float)
    t=r.shape[1]
    bwt=(r[t,:t-1]-np.diag(r[1:])[:t-1]).mean()
    fwt=np.mean([r[j-1,j-1]-r[0,j-1] for j in range(2,t+1)])
    # j is one-based task index; row j-1 is the checkpoint just before task j.
    return {"average":float(r[-1].mean()),"bwt":float(bwt),"fwt":float(fwt)}

def model_fisher(model, x):
    """Exact expectation over the two model labels; average over supplied inputs."""
    named=list(model.named_parameters())
    result={k:torch.zeros_like(p) for k,p in named}
    for xi in x:
        logp=F.log_softmax(model(xi[None]),dim=1)[0]
        probs=logp.detach().exp()
        for y in range(len(probs)):
            grad=torch.autograd.grad(logp[y],tuple(p for _,p in named),
                                     retain_graph=y+1<len(probs))
            for (k,_),g in zip(named,grad):
                result[k].add_(probs[y]*g.detach().square()/len(x))
    return result

def empirical_fisher(model,x,y):
    named=list(model.named_parameters())
    result={k:torch.zeros_like(p) for k,p in named}
    for xi,yi in zip(x,y):
        loss=F.cross_entropy(model(xi[None]),yi[None])
        gs=torch.autograd.grad(loss,tuple(p for _,p in named))
        for (k,_),g in zip(named,gs):
            result[k].add_(g.detach().square()/len(x))
    return result

def importance_summary(imp):
    a=torch.cat([x.flatten() for x in imp.values()])
    return {"min":float(a.min()),"median":float(a.median()),
            "max":float(a.max()),"mean":float(a.mean()),
            "nonzero":int((a>0).sum()),"count":a.numel()}

def choose_memory(tasks, seen, seed, limit=60):
    """Balance the fixed total budget across seen domains and labels."""
    groups=[]
    each=limit//(2*len(seen))
    for domain in seen:
        x,y=tasks[domain]["train"]
        gen=torch.Generator().manual_seed(seed+9000+domain)
        ids=[]
        for label in [0,1]:
            pool=torch.where(y==label)[0]
            ids.extend(pool[torch.randperm(len(pool),generator=gen)[:each]].tolist())
        idx=torch.tensor(ids)
        groups.append((x[idx].clone(), y[idx].clone()))
    return torch.cat([g[0] for g in groups]), torch.cat([g[1] for g in groups])

def train_arm(kind,tasks,initial,seed,order=(0,1,2),steps=150,trace=True):
    model=Net();model.load_state_dict(initial)
    opt=torch.optim.SGD(model.parameters(),lr=0.05)
    banks=[];anchor=snap(model);omega={k:torch.zeros_like(v) for k,v in anchor.items()}
    memory=None
    rows=[[s["accuracy"] for s in all_scores(model,tasks)]]
    details=[all_scores(model,tasks)]
    logs=[];states=[];importance=[];penalty_at_end=[];memory_history=[]
    began=time.perf_counter()
    for stage,domain in enumerate(order):
        x,y=tasks[domain]["train"]
        start=snap(model)
        path={k:torch.zeros_like(v) for k,v in start.items()}
        gen=torch.Generator().manual_seed(seed+1000+stage)
        replay_gen=torch.Generator().manual_seed(seed+2000+stage)
        for step in range(steps):
            ids=torch.randint(len(x),(64,),generator=gen)
            bx,by=x[ids],y[ids]
            if kind=="replay" and memory is not None:
                old_ids=torch.randint(len(memory[0]),(16,),generator=replay_gen)
                bx=torch.cat([bx[:48],memory[0][old_ids]])
                by=torch.cat([by[:48],memory[1][old_ids]])
            ce=F.cross_entropy(model(bx),by)
            penalty=torch.zeros((),dtype=ce.dtype)
            if stage and kind=="l2":
                penalty=0.1*sum((p-anchor[k]).square().sum() for k,p in model.named_parameters())
            if stage and kind=="ewc":
                penalty=20*sum((f[k]*(p-a[k]).square()).sum()
                    for a,f in banks for k,p in model.named_parameters())
            if stage and kind=="si":
                penalty=sum((omega[k]*(p-anchor[k]).square()).sum()
                            for k,p in model.named_parameters())
            before=snap(model) if kind=="si" else None
            if kind=="si":
                task_grads=torch.autograd.grad(ce,tuple(model.parameters()),retain_graph=True)
            opt.zero_grad(set_to_none=True)
            (ce+penalty).backward()
            opt.step()
            if kind=="si":
                with torch.no_grad():
                    for (k,p),g in zip(model.named_parameters(),task_grads):
                        path[k].add_(-g.detach()*(p-before[k]))
            if trace and ((step+1)%25==0 or step==0):
                logs.append({"stage":stage+1,"domain":NAMES[domain],"step":step+1,
                             "global_step":stage*steps+step+1,
                             "ce":float(ce.detach()),"weighted_penalty":float(penalty.detach()),
                             "test":[s["accuracy"] for s in all_scores(model,tasks)]})
        anchor=snap(model)
        penalty_at_end.append({"ce":float(ce.detach()),"weighted_penalty":float(penalty.detach())})
        if kind=="ewc" and stage<2:
            calib=torch.cat([torch.arange(32),torch.arange(200,232)])
            f=model_fisher(model,x[calib])
            e=empirical_fisher(model,x[calib],y[calib])
            banks.append((snap(model),f))
            importance.append({"domain":NAMES[domain],"model_fisher":importance_summary(f),
                               "empirical_fisher":importance_summary(e),"calibration_indices":calib.tolist()})
        if kind=="si":
            neg=sum(int((v<0).sum()) for v in path.values())
            for k in omega:
                omega[k].add_(path[k].clamp_min(0)/((anchor[k]-start[k]).square()+0.1))
            importance.append({"domain":NAMES[domain],"negative_path_entries":neg,
                               "omega":importance_summary(omega),"path":importance_summary(path)})
        if kind=="replay" and stage<2:
            memory=choose_memory(tasks,order[:stage+1],seed)
            memory_history.append({"after":NAMES[domain],"samples":len(memory[1]),
                                   "tensor_bytes":sum(t.numel()*t.element_size() for t in memory)})
        s=all_scores(model,tasks)
        details.append(s);rows.append([q["accuracy"] for q in s]);states.append(copy.deepcopy(model.state_dict()))
    ordered=[[row[i] for i in order] for row in rows]
    return {"kind":kind,"order":[NAMES[i] for i in order],"matrix":rows,
            "ordered_matrix":ordered,"scores":details,"metrics":metrics(ordered),
            "trace":logs,"importance":importance,"last_batches":penalty_at_end,
            "memory":memory_history,"seconds":time.perf_counter()-began},model,states

def train_joint(tasks,initial,seed,steps=450):
    model=Net();model.load_state_dict(initial)
    x=torch.cat([t["train"][0] for t in tasks]);y=torch.cat([t["train"][1] for t in tasks])
    opt=torch.optim.SGD(model.parameters(),lr=0.05)
    gen=torch.Generator().manual_seed(seed+31000)
    for _ in range(steps):
        ids=torch.randint(len(x),(64,),generator=gen)
        loss=F.cross_entropy(model(x[ids]),y[ids])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    s=all_scores(model,tasks)
    return {"scores":s,"average":sum(q["accuracy"] for q in s)/3,"updates":steps,
            "presentations":steps*64},model

def isolation(tasks,initial,seed):
    models=[];rows=[];scores=[]
    for domain in range(3):
        model=Net();model.load_state_dict(initial)
        x,y=tasks[domain]["train"]
        gen=torch.Generator().manual_seed(seed+1000+domain)
        opt=torch.optim.SGD(model.parameters(),lr=0.05)
        for _ in range(150):
            ids=torch.randint(len(x),(64,),generator=gen)
            loss=F.cross_entropy(model(x[ids]),y[ids])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        models.append(model)
        rows.append([score(models[j],*tasks[j]["test"])["accuracy"] for j in range(domain+1)])
    for i,m in enumerate(models):scores.append(score(m,*tasks[i]["test"]))
    return {"matrix":rows,"scores":scores,"average":sum(s["accuracy"] for s in scores)/3,
            "bwt":0.0,"parameter_count":sum(p.numel() for m in models for p in m.parameters()),
            "routing":"Provided task ID selects a separately trained frozen model.",
            "updates":450},models

def class_study(tasks,seed,replay):
    torch.manual_seed(seed)
    model=Net(6);opt=torch.optim.SGD(model.parameters(),lr=0.05)
    memory=None;rows=[]
    for domain in range(3):
        x,y=tasks[domain]["train"];y=y+2*domain
        gen=torch.Generator().manual_seed(seed+1000+domain)
        replay_gen=torch.Generator().manual_seed(seed+2000+domain)
        for _ in range(150):
            ids=torch.randint(len(x),(64,),generator=gen);bx,by=x[ids],y[ids]
            if replay and memory is not None:
                oi=torch.randint(len(memory[0]),(16,),generator=replay_gen)
                bx=torch.cat([bx[:48],memory[0][oi]])
                by=torch.cat([by[:48],memory[1][oi]])
            # All six logits are present from initialization; labels arrive in pairs.
            loss=F.cross_entropy(model(bx),by)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        rows.append([score(model,tasks[j]["test"][0],tasks[j]["test"][1]+2*j,
                           allowed=list(range(2*(domain+1))))["accuracy"]
                     for j in range(domain+1)])
        if replay and domain<2:
            xs=[];ys=[];each=60//((domain+1)*2)
            for j in range(domain+1):
                tx,ty=tasks[j]["train"]
                gr=torch.Generator().manual_seed(seed+9000+j)
                ids=[]
                for label in [0,1]:
                    pool=torch.where(ty==label)[0]
                    ids.extend(pool[torch.randperm(len(pool),generator=gr)[:each]].tolist())
                idx=torch.tensor(ids);xs.append(tx[idx].clone());ys.append(ty[idx].clone()+2*j)
            memory=(torch.cat(xs),torch.cat(ys))
    all_s=[];pair_s=[]
    for j in range(3):
        x,y=tasks[j]["test"];y=y+2*j
        all_s.append(score(model,x,y))
        pair_s.append(score(model,x,y,allowed=[2*j,2*j+1]))
    return {"replay":replay,"seen_class_matrix":rows,"all_six":all_s,"given_pair":pair_s,
            "parameter_count":sum(p.numel() for p in model.parameters())},model

def arithmetic():
    theta=[2/(1+b) for b in [0.1,10]]
    # A new two-coordinate SI path; follows the same actual SGD displacements.
    w=torch.tensor([0.,0.],dtype=torch.float64)
    target=torch.tensor([2.,-1.],dtype=torch.float64)
    weight=torch.tensor([1.,4.],dtype=torch.float64)
    path=torch.zeros_like(w);trace=[]
    for _ in range(3):
        before=w.clone();grad=weight*(w-target);w=w-0.1*grad
        contribution=-grad*(w-before);path+=contribution
        trace.append({"before":before.tolist(),"gradient":grad.tolist(),"after":w.tolist(),
                      "contribution":contribution.tolist(),"path_sum":path.tolist()})
    si={"trace":trace,"displacement":w.tolist(),"path":path.tolist(),
        "omega":(path/(w.square()+0.1)).tolist(),
        "initial_loss":float(0.5*(weight*target.square()).sum()),
        "final_loss":float(0.5*(weight*(w-target).square()).sum())}
    gp=torch.tensor([-2.,1.]);go=torch.tensor([1.,0.])
    projected=gp-(gp@go)/(go@go)*go
    # GEM's first-order constraint can be tight while curvature changes finite-step loss.
    old=lambda v:0.5*(v[0]-1)**2+0.5*v[1]**2
    start=torch.tensor([0.,0.])
    gem={"new_descent":gp.tolist(),"old_descent":go.tolist(),"projected":projected.tolist(),
         "dot_before":float(gp@go),"dot_after":float(projected@go),
         "old_loss_start":float(old(start)),
         "old_loss_raw_step":float(old(start+0.1*gp)),
         "old_loss_projected_step":float(old(start+0.1*projected))}
    return {"protected_optimum":theta,
            "fisher_at_p08":{"model_fisher":0.8*0.2,"empirical_one_y1":(1-0.8)**2,
                             "empirical_one_y0":0.8**2},
            "si":si,"gem_curvature":gem,
            "matrix_example":{"rows":[[0.1,0.1,0.1],[0.9,0.2,0.15],[0.8,0.88,0.3],[0.75,0.84,0.86]],
                              "metrics":metrics([[0.1,0.1,0.1],[0.9,0.2,0.15],[0.8,0.88,0.3],[0.75,0.84,0.86]])}}

def figures(tasks,results,models,states,class_results):
    FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
    cmap=ListedColormap(["#bed9ef","#f5d6ad"])
    mesh_x,mesh_y=np.meshgrid(np.linspace(-1.55,1.55,220),np.linspace(-2.2,2.2,180))
    grid=torch.tensor(np.stack([mesh_x.ravel(),mesh_y.ravel()],1),dtype=torch.float32)
    def points(ax,test=False):
        for j,t in enumerate(tasks):
            x,y=t["test" if test else "train"];x=x.numpy();y=y.numpy()
            for label in [0,1]:
                ids=np.where(y==label)[0][:40]
                ax.scatter(x[ids,0],x[ids,1],s=9,c=COLORS[label],alpha=.7)
            ax.text([-1,0,1][j],2.0,NAMES[j],ha="center",weight="bold")
        ax.set_xlim(-1.55,1.55);ax.set_ylim(-2.2,2.2)
        ax.set_xlabel("feature 1 (raw x / 3)");ax.set_ylabel("feature 2")
    fig,ax=plt.subplots(figsize=(9,4.7));points(ax)
    ax.set_title("Three domains; the same blue/orange answer space")
    fig.tight_layout();fig.savefig(FIG/"task-sequence.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(14,8))
    for ax,kind in zip(axs.flat,["naive","l2","ewc","si","replay","joint"]):
        m=models[kind]
        with torch.no_grad():z=m(grid).argmax(1).reshape(mesh_x.shape).numpy()
        ax.contourf(mesh_x,mesh_y,z,levels=[-.5,.5,1.5],cmap=cmap)
        points(ax);ax.set_title(kind+" after A, B, C" if kind!="joint" else "joint: all domains available")
    fig.tight_layout();fig.savefig(FIG/"final-boundaries.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,5,figsize=(16,4))
    for ax,kind in zip(axs,["naive","l2","ewc","si","replay"]):
        mat=np.asarray(results[kind]["matrix"])*100
        ax.imshow(mat,vmin=0,vmax=100,cmap="Blues")
        for i in range(4):
            for j in range(3):ax.text(j,i,f"{mat[i,j]:.1f}",ha="center",va="center",
                                    color="white" if mat[i,j]>65 else "black")
        ax.set_xticks(range(3),NAMES);ax.set_yticks(range(4),["init","after A","after B","after C"])
        ax.set_title(kind)
    fig.suptitle("Held-out accuracy (%) - every checkpoint tested on all three domains")
    fig.tight_layout();fig.savefig(FIG/"accuracy-matrices.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(14,4),sharey=True)
    for j,ax in enumerate(axs):
        for kind in ["naive","l2","ewc","si","replay"]:
            logs=results[kind]["trace"]
            ax.plot([0]+[r["global_step"] for r in logs],
                    [results[kind]["matrix"][0][j]*100]+[r["test"][j]*100 for r in logs],label=kind)
        ax.axvline(150,color=".6",ls="--");ax.axvline(300,color=".6",ls="--")
        ax.set_title("Test on domain "+NAMES[j]);ax.set_xlabel("optimizer updates");ax.set_ylim(-3,103)
    axs[0].set_ylabel("Accuracy (%)");axs[-1].legend()
    fig.tight_layout();fig.savefig(FIG/"retention-curves.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4.5))
    names=["naive","replay"];xx=np.arange(3);width=.35
    for ax,name in zip(axs,names):
        r=class_results[name]
        ax.bar(xx-width/2,[q["accuracy"]*100 for q in r["all_six"]],width,label="All six labels")
        ax.bar(xx+width/2,[q["accuracy"]*100 for q in r["given_pair"]],width,label="Task pair supplied")
        ax.set_xticks(xx,["0 / 1","2 / 3","4 / 5"]);ax.set_ylim(0,110)
        ax.set_title(name+": same checkpoint, different test information")
        ax.set_xlabel("Class pair learned in A, B, C")
    axs[0].set_ylabel("Accuracy (%)")
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(0.5,0.01),ncol=2,frameon=False)
    fig.tight_layout(rect=(0,0.12,1,1));fig.savefig(FIG/"class-vs-task.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.5))
    rows=results["orders"]
    labels=[" > ".join(r["order"]) for r in rows]
    ax.bar(labels,[r["metrics"]["average"]*100 for r in rows],color="#427a9e")
    ax.set_ylim(0,105);ax.set_ylabel("Final average accuracy (%)")
    ax.set_title("Naive sequential learning: all six task orders")
    for i,r in enumerate(rows):ax.text(i,r["metrics"]["average"]*100+2,f'{r["metrics"]["average"]*100:.1f}',ha="center")
    fig.tight_layout();fig.savefig(FIG/"task-orders.png",dpi=160);plt.close(fig)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=2021)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(args.seed)
    tasks=data(args.seed);initial=copy.deepcopy(Net().state_dict())
    began=time.perf_counter();result={};models={};states={}
    for kind in ["naive","l2","ewc","si","replay"]:
        r,m,s=train_arm(kind,tasks,initial,args.seed)
        result[kind]=r;models[kind]=m;states[kind]=s
        print(kind,json.dumps(r["metrics"]),flush=True)
    joint,jmodel=train_joint(tasks,initial,args.seed);result["joint"]=joint;models["joint"]=jmodel
    result["isolation"],_=isolation(tasks,initial,args.seed)
    class_results={}
    for kind in ["naive","replay"]:
        class_results[kind],_=class_study(tasks,args.seed,replay=kind=="replay")
    result["class_study"]=class_results
    result["orders"]=[]
    for order in itertools.permutations(range(3)):
        if order==(0,1,2):r=result["naive"]
        else:r,_,_=train_arm("naive",tasks,initial,args.seed,order=order,trace=False)
        result["orders"].append({k:r[k] for k in ["order","matrix","ordered_matrix","metrics","seconds"]})
    n=sum(v.numel() for v in initial.values())
    result["config"]={"seed":args.seed,"torch":torch.__version__,"python":platform.python_version(),
       "device":"cpu","threads":2,"architecture":[2,32,32,2],"parameters":n,
       "model_float32_bytes":4*n,"steps_per_task":150,"batch_size":64,"learning_rate":0.05,
       "optimizer":"SGD, no momentum, no weight decay","loss":"mean cross entropy",
       "l2_lambda":0.1,"ewc_lambda":20,"ewc_formula":"CE + lambda * sum_q,i F_q,i*(theta_i-anchor_q,i)^2",
       "ewc_estimator":"exact model-label expectation on 64 current training inputs; per-task anchors",
       "si_lambda":1,"si_epsilon":0.1,"si_rule":"task-only gradient times actual optimizer displacement, clamp negative path to zero at task boundary",
       "replay":{"total_buffer":60,"new_old_per_batch_after_A":[48,16],
                 "allocation":"equal domains and equal labels; from each domain training split"},
       "train_count_each_domain":400,"test_count_each_domain":400,"train_test_generation":"independent seeded draws",
       "checkpoint_selection":"fixed final step 150 in every task; no selection on held-out scores",
       "class_output_training":"six logits from initialization; stage evaluation restricts to seen labels",
       "sample_presentations":450*64,"replay_presentations":{"new":150*64+300*48,"old":300*16},
       "ewc_extra_backwards":2*64*2,"empirical_diagnostic_extra_backwards":2*64}
    result["arithmetic"]=arithmetic()
    result["stage_one_max_parameter_difference"]={
        k:max(float((states[k][0][n]-states["naive"][0][n]).abs().max()) for n in initial)
        for k in ["l2","ewc","si","replay"]}
    result["seconds_before_plots"]=time.perf_counter()-began
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    np.savez(OUT/"data.npz",**{f"{split}_{j}_{name}":t[split][i].numpy()
            for j,t in enumerate(tasks) for split in ["train","test"] for i,name in enumerate(["x","y"])})
    torch.save({"initial":initial,"final":{k:m.state_dict() for k,m in models.items()}},OUT/"models.pt")
    figures(tasks,result,models,states,class_results)
    result["total_seconds"]=time.perf_counter()-began
    result["figures"]=[str(p.relative_to(ROOT)).replace("\\","/") for p in sorted(FIG.glob("*.png"))]
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print("DONE",json.dumps({"seconds":result["total_seconds"],"joint":joint["average"],
      "isolated":result["isolation"]["average"],"figures":len(result["figures"])}),flush=True)

if __name__=="__main__":
    main()
