"""Food-11 teacher pruning and two controlled student training runs for ML2023 HW13."""
from __future__ import annotations
import argparse, copy, csv, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import prune
import ml2023_hw13_models as M
from ml2023_hw13_mechanics import kd_loss, mask_rows

DEFAULT={"seed":202313,"threads":4,"side":224,"resize_short":256,"batch_size":20,
         "epochs":4,"learning_rate":.001,"weight_decay":1e-5,"grad_clip":10.,
         "temperature":4.,"alpha":.5,"prune_ratios":[0.,.2,.4,.6,.8,1.],
         "keep_fraction":.5,"latency_repeats":12}

@torch.no_grad()
def logits(model,x,batch_size=20):
    model.eval()
    return torch.cat([model(x[i:i+batch_size]).detach().cpu() for i in range(0,len(x),batch_size)])

def metrics(z,y):
    predictions=z.argmax(1);correct=predictions.eq(y)
    confusion=torch.zeros(11,11,dtype=torch.int64)
    for truth,pred in zip(y,predictions):confusion[truth,pred]+=1
    return {"correct":int(correct.sum()),"n":len(y),"accuracy":float(correct.float().mean()),
            "cross_entropy":float(F.cross_entropy(z,y)),"predictions":predictions.tolist(),
            "labels":y.tolist(),"confusion":confusion.tolist()}

def train_student(name,initial,data,teacher_logits,cfg,outdir):
    torch.manual_seed(cfg["seed"]);model=M.archived_student();model.load_state_dict(initial)
    opt=torch.optim.Adam(model.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    train=data["training"];valid=data["validation"]
    history=[];best_accuracy=-1.;best_epoch=0;best_state=None;updates=0
    for epoch in range(1,cfg["epochs"]+1):
        gen=torch.Generator().manual_seed(cfg["seed"]+epoch)
        order=torch.randperm(len(train["y"]),generator=gen);model.train()
        total_loss=total_ce=total_kl=0.;correct=0
        for start in range(0,len(order),cfg["batch_size"]):
            idx=order[start:start+cfg["batch_size"]];x=train["x"][idx];y=train["y"][idx]
            z=model(x)
            if name=="KD":
                loss,ce,kl=kd_loss(z,teacher_logits[idx],y,cfg["alpha"],cfg["temperature"])
            else:
                ce=F.cross_entropy(z,y);loss=ce;kl=torch.zeros(())
            opt.zero_grad();loss.backward()
            grad_norm=nn.utils.clip_grad_norm_(model.parameters(),cfg["grad_clip"])
            opt.step();updates+=1
            total_loss+=float(loss.detach())*len(idx);total_ce+=float(ce.detach())*len(idx)
            total_kl+=float(kl.detach())*len(idx);correct+=int(z.argmax(1).eq(y).sum())
        vm=metrics(logits(model,valid["x"],cfg["batch_size"]),valid["y"])
        row={"epoch":epoch,"updates":updates,"train_loss":total_loss/len(order),
             "train_ce":total_ce/len(order),"train_kl":total_kl/len(order),
             "train_correct":correct,"train_n":len(order),"validation":vm}
        history.append(row)
        if vm["accuracy"]>best_accuracy:
            best_accuracy=vm["accuracy"];best_epoch=epoch
            best_state=copy.deepcopy(model.state_dict())
        M.save_json(outdir/f"student-{name.lower()}-progress.json",history)
        print(f"{name} epoch {epoch}/{cfg['epochs']} validation {vm['correct']}/{vm['n']}",flush=True)
    model.load_state_dict(best_state);model.eval()
    torch.save(best_state,outdir/f"student-{name.lower()}-best.ckpt")
    return model,{"arm":name,"epochs":cfg["epochs"],"updates":updates,
                  "best_epoch":best_epoch,"history":history,
                  "best":metrics(logits(model,valid["x"],cfg["batch_size"]),valid["y"]),
                  "checkpoint":str(outdir/f"student-{name.lower()}-best.ckpt")}

def run(outdir,settings=None):
    cfg={**DEFAULT,**(settings or {})};torch.set_num_threads(cfg["threads"]);torch.manual_seed(cfg["seed"])
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();data=M.load_data(cfg["side"],cfg["resize_short"])
    teacher=M.teacher_model();teacher_cost=M.cost(teacher,cfg["side"])
    teacher_train=logits(teacher,data["training"]["x"],cfg["batch_size"])
    teacher_valid=logits(teacher,data["validation"]["x"],cfg["batch_size"])
    base=metrics(teacher_valid,data["validation"]["y"])
    print(f"Teacher validation {base['correct']}/{base['n']}",flush=True)
    result={"settings":cfg,"torch":torch.__version__,
            "data":{"manifest":str(M.MANIFEST.relative_to(M.ROOT)),
                    "counts":{k:len(v["rows"]) for k,v in data.items()},
                    "selection_seed":202313,"normalization_mean":[.485,.456,.406],
                    "normalization_std":[.229,.224,.225],
                    "training_views":"fixed center crops; teacher and student receive identical tensors",
                    "evaluation_ids":[Path(r["path"]).stem for r in data["evaluation"]["rows"]]},
            "teacher":{"baseline":base,"cost":teacher_cost,
                       "train_logits":teacher_train.tolist(),"validation_logits":teacher_valid.tolist()},
            "pruning":[],"students":{},"structured":{}}
    M.save_json(outdir/"local-results.json",result)
    for ratio in cfg["prune_ratios"]:
        pruned=copy.deepcopy(teacher)
        if ratio>0:
            for _,module in pruned.named_modules():
                if isinstance(module,nn.Conv2d):
                    prune.l1_unstructured(module,name="weight",amount=float(ratio))
        rows=mask_rows(pruned)
        zm=teacher_valid if ratio==0 else logits(pruned,data["validation"]["x"],cfg["batch_size"])
        measured=metrics(zm,data["validation"]["y"])
        row={"requested_ratio":ratio,"masked":sum(r["masked"] for r in rows),
             "conv_weights":sum(r["weights"] for r in rows),"layers":rows,
             "validation":measured,"cost":M.cost(pruned,cfg["side"]),
             "latency":M.latency(pruned,data["validation"]["x"][:1],repeats=cfg["latency_repeats"])}
        if ratio==max(r for r in cfg["prune_ratios"] if r<1):
            before=logits(pruned,data["validation"]["x"][:4],4)
            for _,module in pruned.named_modules():
                if isinstance(module,nn.Conv2d) and hasattr(module,"weight_mask"):
                    prune.remove(module,"weight")
            after=logits(pruned,data["validation"]["x"][:4],4)
            row["after_remove"]={"max_output_difference":float((before-after).abs().max()),
                                 "cost":M.cost(pruned,cfg["side"]),
                                 "latency":M.latency(pruned,data["validation"]["x"][:1],
                                                     repeats=cfg["latency_repeats"])}
        result["pruning"].append(row);M.save_json(outdir/"local-results.json",result)
        print(f"Prune {ratio:.2f}: {measured['correct']}/{measured['n']}; masked {row['masked']}",flush=True)
        del pruned

    torch.manual_seed(cfg["seed"]);initial=copy.deepcopy(M.archived_student().state_dict())
    trained={}
    for arm in ("CE","KD"):
        trained[arm],result["students"][arm]=train_student(arm,initial,data,teacher_train,cfg,outdir)
        result["students"][arm]["cost"]=M.cost(trained[arm],cfg["side"])
        result["students"][arm]["latency"]=M.latency(trained[arm],data["validation"]["x"][:1],
                                                    repeats=cfg["latency_repeats"])
        M.save_json(outdir/"local-results.json",result)
    model=trained["KD"];probe=data["validation"]["x"][:4]
    for location in ("early","late"):
        gated,slim,keep=M.slim_channels(model,location,cfg["keep_fraction"])
        zg=logits(gated,probe,4);zs=logits(slim,probe,4)
        measured=metrics(logits(slim,data["validation"]["x"],cfg["batch_size"]),data["validation"]["y"])
        result["structured"][location]={"keep":keep,"kept_channels":len(keep),
            "gate_slim_max_error":float((zg-zs).abs().max()),"validation":measured,
            "gated_cost":M.cost(gated,cfg["side"]),"slim_cost":M.cost(slim,cfg["side"]),
            "gated_latency":M.latency(gated,probe[:1],repeats=cfg["latency_repeats"]),
            "slim_latency":M.latency(slim,probe[:1],repeats=cfg["latency_repeats"])}
        torch.save(slim.state_dict(),outdir/f"student-kd-slim-{location}.ckpt")
        print(f"Physical {location}: {M.parameter_count(slim)} params, {measured['correct']}/{measured['n']}",flush=True)
        M.save_json(outdir/"local-results.json",result)

    pred=logits(model,data["evaluation"]["x"],cfg["batch_size"]).argmax(1).tolist()
    csv_rows=[{"Id":Path(row["path"]).stem.zfill(4),"Category":prediction}
              for row,prediction in zip(data["evaluation"]["rows"],pred)]
    with (outdir/"subset-predictions.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["Id","Category"]);writer.writeheader();writer.writerows(csv_rows)
    result["evaluation"]={"n":len(csv_rows),"predictions":csv_rows,
                          "scope":"selected 11 images; full competition evaluation set contains 2218 images",
                          "csv":str(outdir/"subset-predictions.csv")}
    result["elapsed_seconds"]=time.perf_counter()-start
    M.save_json(outdir/"local-results.json",result)
    print(f"Done in {result['elapsed_seconds']:.1f}s",flush=True)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--outdir",default="experiments/output/ml2023-hw13/default")
    p.add_argument("--variant",action="store_true");a=p.parse_args()
    settings={"temperature":1.,"keep_fraction":.75,"prune_ratios":[0.,.25,.5,.75,1.]} if a.variant else None
    run(a.outdir,settings)
