"""2023 HW15: real Omniglot task-pool experiments and multi-step MAML loss."""
from pathlib import Path
from collections import OrderedDict, Counter
from functools import lru_cache
import copy, csv, glob, json, math, random, time
import numpy as np
import torch
from torch.nn import functional as F
import meta_learning_workshop as core

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sources/data/root-ml2023-hw15/extracted"
DEFAULT = dict(seed=202315, split_seed=202315, updates=60, meta_batch=4,
               inner_lr=0.4, outer_lr=0.001, eval_steps=3, full_inner_steps=3,
               eval_tasks=40, checkpoint_every=15, pool_sizes=[20,80,320])
torch.set_num_threads(4)

def dump(path, obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def inventory(config):
    base=DATA/"Omniglot/images_background"
    native=glob.glob(str(base)+"/**/character*",recursive=True)
    classes=sorted(Path(p).relative_to(DATA).as_posix() for p in native)
    rng=random.Random(config["split_seed"]);rng.shuffle(classes)
    pools={"train":classes[:640],"valid":classes[640:802],"heldout":classes[802:]}
    native_rel=[Path(p).relative_to(DATA).as_posix() for p in native]
    prefix=[]
    for n in [20,80,320]:
        selected=native_rel[:n]
        prefix.append({"classes":n,"alphabets":dict(Counter(Path(p).parent.name for p in selected))})
    return {"classes":len(classes),"images":sum(len(list((DATA/p).glob("*.png"))) for p in classes),
            "pools":pools,"native_glob_prefix":prefix,
            "rotation_suffixes":dict(Counter(Path(p).parent.name.rsplit(".",1)[-1] for p in classes)),
            "official_test_tasks":len(list((DATA/"Omniglot-test/support").iterdir()))}

@lru_cache(maxsize=30000)
def read_image(path):
    return core.read_image(DATA/path)

def plan(classes,count,seed):
    rng=random.Random(seed);rows=[]
    for i in range(count):
        selected=rng.sample(classes,5);support=[];query=[]
        for label,cls in enumerate(selected):
            files=sorted(p.relative_to(DATA).as_posix() for p in (DATA/cls).glob("*.png"))
            a,b=rng.sample(files,2)
            support.append({"path":a,"label":label});query.append({"path":b,"label":label})
        rows.append({"episode":i,"classes":selected,"support":support,"query":query})
    return rows

def materialize(rows):
    return [(torch.stack([read_image(r["path"]) for r in x["support"]]),
             torch.tensor([r["label"] for r in x["support"]]),
             torch.stack([read_image(r["path"]) for r in x["query"]]),
             torch.tensor([r["label"] for r in x["query"]])) for x in rows]

def prepare(config, output):
    inv=inventory(config);count=config["updates"]*config["meta_batch"]
    plans={f"pool{n}":plan(inv["pools"]["train"][:n],count,config["seed"]+10) for n in config["pool_sizes"]}
    plans["valid"]=plan(inv["pools"]["valid"],config["eval_tasks"],config["seed"]+20)
    plans["heldout"]=plan(inv["pools"]["heldout"],config["eval_tasks"],config["seed"]+30)
    dump(Path(output)/"inventory.json",inv);dump(Path(output)/"episode-plans.json",plans)
    return inv,plans,{k:materialize(v) for k,v in plans.items()}

def source_budget():
    rows=[]
    for n in [20,25,80,160,320,640,964]:
        tr=int(.8*n);va=n-tr;tl=tr//5;vl=va//5
        steps=max(1,tl//32)
        rows.append({"total_class_folders":n,"train_classes":tr,"valid_classes":va,
                     "train_loader_batches":tl,"valid_loader_batches":vl,
                     "outer_updates_per_epoch":steps,"outer_updates_30_epochs":steps*30,
                     "training_episodes_30_epochs":steps*30*32,
                     "validation_can_form_5way_task":vl>0})
    short=torch.utils.data.DataLoader(list(range(4)),batch_size=5,drop_last=True)
    try:next(iter(short));empty="returned a batch"
    except StopIteration:empty="StopIteration"
    return {"rows":rows,"four_classes_drop_last":empty,
            "loader_batch_unit":"one five-class episode; meta-batch is32episodes"}

def scalar_chain():
    rows=[]
    for curvature in [1.,8.]:
        for steps in range(1,11):
            for objective in ["last","mean"]:
                theta=torch.tensor(0.,dtype=torch.float64,requires_grad=True);fast=theta;losses=[]
                trace=[]
                for step in range(1,steps+1):
                    support=.5*curvature*(fast-1)**2
                    grad=torch.autograd.grad(support,fast,create_graph=True)[0]
                    fast=fast-.4*grad
                    q=.5*(fast-2)**2;losses.append(q)
                    trace.append({"step":step,"theta":float(fast.detach()),"query_loss":float(q.detach()),
                                  "jacobian_to_start":(1-.4*curvature)**step})
                loss=losses[-1] if objective=="last" else torch.stack(losses).mean()
                outer=float(torch.autograd.grad(loss,theta)[0])
                factor=1-.4*curvature
                analytic=[(-1-factor**i)*factor**i for i in range(1,steps+1)]
                expected=analytic[-1] if objective=="last" else sum(analytic)/steps
                rows.append({"curvature":curvature,"steps":steps,"objective":objective,
                             "loss":float(loss.detach()),"outer_gradient":outer,"analytic_gradient":expected,
                             "fast":float(fast.detach()),"trace":trace})
    return {"theta0":0,"support_target":1,"query_target":2,"alpha":.4,"rows":rows}

def loss_weights(steps, update, total_updates, multistep):
    if not multistep:return [0.]*(steps-1)+[1.]
    fraction=min(1.,update/max(1,total_updates//2))
    weights=[(1-fraction)/steps]*steps;weights[-1]+=fraction
    return weights

def objective(model, episodes, method, steps, alpha, weights):
    tasks=[];last_losses=[]
    for sx,sy,qx,qy in episodes:
        fast=OrderedDict(model.named_parameters());parts=[]
        for j in range(steps):
            support=F.cross_entropy(model.functional_forward(sx,fast),sy)
            gradients=torch.autograd.grad(support,tuple(fast.values()),create_graph=method=="maml")
            fast=OrderedDict((name,p-alpha*g) for (name,p),g in zip(fast.items(),gradients))
            if weights[j]>0 or j==steps-1:
                q=F.cross_entropy(model.functional_forward(qx,fast),qy)
                if weights[j]>0:parts.append(weights[j]*q)
                if j==steps-1:last_losses.append(float(q.detach()))
        tasks.append(torch.stack(parts).sum())
    return torch.stack(tasks).mean(),sum(last_losses)/len(last_losses)

def evaluate(model, episodes, steps, alpha):
    correct=0;loss=0.;records=[]
    for i,(sx,sy,qx,qy) in enumerate(episodes):
        fast=core.adapt(model,sx,sy,steps=steps,alpha=alpha,track_outer=False)
        with torch.no_grad():
            logits=model.functional_forward(qx,fast)
            ce=F.cross_entropy(logits,qy,reduction="sum")
            pred=logits.argmax(1)
        correct+=int((pred==qy).sum());loss+=float(ce)
        records.append({"episode":i,"labels":qy.tolist(),"predictions":pred.tolist(),"loss_sum":float(ce)})
    total=sum(len(e[3]) for e in episodes)
    return {"correct":correct,"query_images":total,"accuracy":correct/total,"loss":loss/total,"records":records}

def train_arm(name, pool, method, steps, multistep, config, data, output):
    torch.manual_seed(config["seed"]);model=core.Classifier()
    optimizer=torch.optim.Adam(model.parameters(),lr=config["outer_lr"])
    train=data[f"pool{pool}"];valid=data["valid"];history=[]
    initial=evaluate(model,valid,config["eval_steps"],config["inner_lr"])
    validations=[{"update":0,**initial}];best=None;best_state=None
    training_seconds=0.;support_forwards=0;query_forwards=0
    for update in range(1,config["updates"]+1):
        offset=(update-1)*config["meta_batch"]
        episodes=train[offset:offset+config["meta_batch"]]
        weights=loss_weights(steps,update-1,config["updates"],multistep)
        begin=time.perf_counter();optimizer.zero_grad(set_to_none=True)
        loss,last_loss=objective(model,episodes,method,steps,config["inner_lr"],weights)
        loss.backward()
        gradient=torch.cat([p.grad.detach().flatten() for p in model.parameters()])
        norm=float(torch.linalg.vector_norm(gradient));optimizer.step()
        training_seconds+=time.perf_counter()-begin
        support_forwards+=len(episodes)*steps
        query_forwards+=len(episodes)*sum(w>0 for w in weights)
        history.append({"update":update,"training_objective":float(loss.detach()),
                        "last_query_loss":last_loss,"gradient_norm":norm,"step_weights":weights})
        if update%config["checkpoint_every"]==0 or update==config["updates"]:
            val=evaluate(model,valid,config["eval_steps"],config["inner_lr"])
            validations.append({"update":update,**val})
            if best is None or val["loss"]<best["loss"]:
                best={"update":update,**val};best_state=copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    heldout=evaluate(model,data["heldout"],config["eval_steps"],config["inner_lr"])
    checkpoint=Path(output)/(name+"-best.pt")
    torch.save({"model":best_state,"config":config,"name":name,"pool":pool,
                "method":method,"train_inner_steps":steps,"best_update":best["update"]},checkpoint)
    result={"name":name,"pool":pool,"method":method,"train_inner_steps":steps,
            "multistep":multistep,"updates":config["updates"],
            "training_episodes":config["updates"]*config["meta_batch"],
            "training_support_forwards":support_forwards,"training_query_forwards":query_forwards,
            "training_seconds":training_seconds,"parameter_count":sum(p.numel() for p in model.parameters()),
            "history":history,"validations":validations,"best":best,"heldout":heldout,
            "checkpoint":checkpoint.relative_to(ROOT).as_posix()}
    dump(Path(output)/(name+".json"),result)
    print(json.dumps({"arm":name,"best_update":best["update"],"valid_correct":best["correct"],
                      "heldout_correct":heldout["correct"],"queries":heldout["query_images"],
                      "training_seconds":round(training_seconds,3)},ensure_ascii=False),flush=True)
    return result

def gradient_paths(config, episode):
    sx,sy,qx,qy=episode;rows=[]
    for steps in [1,2,3,5]:
        gradients={};metrics={}
        for method in ["maml","fomaml"]:
            torch.manual_seed(config["seed"]);model=core.Classifier()
            fast=core.adapt(model,sx,sy,method,steps,config["inner_lr"])
            loss=F.cross_entropy(model.functional_forward(qx,fast),qy)
            grad=torch.autograd.grad(loss,tuple(model.parameters()))
            vector=torch.cat([g.flatten() for g in grad]).detach()
            gradients[method]=vector
            metrics[method]={"loss":float(loss.detach()),"gradient_norm":float(torch.linalg.vector_norm(vector)),
                             "max_absolute_gradient":float(vector.abs().max())}
        a,b=gradients["maml"],gradients["fomaml"]
        rows.append({"steps":steps,**metrics,"gradient_cosine":float(F.cosine_similarity(a,b,dim=0))})
    return rows

def official_predictions(arm,config,output):
    ckpt=torch.load(ROOT/arm["checkpoint"],map_location="cpu",weights_only=True)
    model=core.Classifier();model.load_state_dict(ckpt["model"])
    rows=[];hist=Counter();preview=[]
    for task in range(640):
        root=f"Omniglot-test/support/{task:04d}"
        sx=torch.stack([read_image(root+f"/image_{i}.png") for i in range(5)])
        qx=torch.stack([read_image(f"Omniglot-test/query/{task:04d}/image_{i}.png") for i in range(5)])
        fast=core.adapt(model,sx,torch.arange(5),steps=config["eval_steps"],alpha=config["inner_lr"],track_outer=False)
        with torch.no_grad():
            probabilities=model.functional_forward(qx,fast).softmax(1)
            predictions=probabilities.argmax(1).tolist()
        for j,pred in enumerate(predictions):
            rows.append({"id":5*task+j,"task_id":task,"query_index":j,"class":pred,
                         "probabilities":probabilities[j].tolist()});hist[pred]+=1
        if task<3:preview.append({"task_id":task,"predictions":predictions})
    path=Path(output)/"official-640-tasks.csv"
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["id","class"]);w.writerows((r["id"],r["class"]) for r in rows)
    record={"model_arm":arm["name"],"checkpoint_update":arm["best"]["update"],
            "support_steps":config["eval_steps"],"tasks":640,"rows":len(rows),
            "first_id":rows[0]["id"],"last_id":rows[-1]["id"],
            "class_counts":dict(sorted(hist.items())),"preview":preview,
            "csv":path.relative_to(ROOT).as_posix(),"predictions":rows}
    dump(Path(output)/"official-predictions.json",record)
    return record

def save_results(config,inv,plans,arms,budget,scalar,gradients,test,output):
    record={"config":config,"data":{"classes":inv["classes"],"images":inv["images"],
            "split_sizes":{k:len(v) for k,v in inv["pools"].items()},
            "official_test_tasks":inv["official_test_tasks"],
            "native_glob_prefix":inv["native_glob_prefix"]},
            "arms":arms,"source_budget":budget,"scalar":scalar,"gradient_paths":gradients,
            "official_test":{k:v for k,v in test.items() if k!="predictions"},
            "plans":(Path(output)/"episode-plans.json").relative_to(ROOT).as_posix(),
            "method_notes":{"pool_comparison":"FOMAML,1supportstep;20/80/320nestedtrainingclasses",
            "multistep_comparison":"MAML3supportsteps;lastquerylossvsannealedweightedlossaftersteps1/2/3",
            "weight_schedule":"linearuniform-to-finaloverfirsthalfofouterupdates",
            "BN":"homeworkfunctionalcurrentbatchstatistics,separatesupport/query,task-by-task",
            "checkpoint_selection":"lowestfixedvalidationCEafterevery15updatesorlastupdate",
            "official_output":"preselectedpool80FOMAMLarm;each640taskstartsfromselectedinitialization"}}
    dump(Path(output)/"results.json",record);return record
