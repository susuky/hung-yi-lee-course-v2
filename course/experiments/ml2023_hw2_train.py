"""Train and compare small models on the 2023 public training split."""
from copy import deepcopy
from pathlib import Path
import argparse
import csv
import json
import time
import torch
from torch.nn import functional as F
import ml2023_hw2_mechanics as m

@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    total_loss = 0.0
    predictions = []
    for start in range(0, len(y), 2048):
        logits = model(x[start:start+2048])
        target = y[start:start+2048]
        total_loss += F.cross_entropy(logits, target, reduction="sum").item()
        predictions.extend(logits.argmax(1).tolist())
    correct = sum(int(a == b) for a, b in zip(predictions, y.tolist()))
    return dict(frames=len(y), correct=correct, accuracy=correct/len(y),
                mean_cross_entropy=total_loss/len(y)), predictions

def case_specs(cfg):
    left, right = cfg["base_context"]
    input_dim = 39*(left+right+1)
    wide = m.matched_width(input_dim, cfg["deep_extra_hidden"], cfg["extra_hidden"], cfg["width"])
    cases = [dict(name="context_base", context=[left,right], h=cfg["extra_hidden"], width=cfg["width"], dropout=0.0)]
    for i, ctx in enumerate(cfg["comparison_contexts"]):
        cases.append(dict(name=["context_balanced","context_asymmetric"][i],
                          context=ctx, h=cfg["extra_hidden"], width=cfg["width"], dropout=0.0))
    cases.extend([
        dict(name="depth_deep", context=[left,right], h=cfg["deep_extra_hidden"], width=cfg["width"], dropout=0.0),
        dict(name="depth_wide", context=[left,right], h=cfg["extra_hidden"], width=wide, dropout=0.0),
    ])
    for p in cfg["dropout_rates"]:
        cases.append(dict(name="dropout_"+str(p).replace(".","p"),
                          context=[left,right], h=cfg["extra_hidden"], width=wide, dropout=float(p)))
    return cases

def train_case(spec, cfg, x, y, vx, vy, indices, out):
    torch.manual_seed(cfg["train_seed"])
    model = m.model(x.shape[1], spec["h"], spec["width"], spec["dropout"])
    initial_logits = model.eval()(vx[:8]).detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    train0, _ = evaluate(model, x, y)
    valid0, _ = evaluate(model, vx, vy)
    history = [dict(step=0, train=train0, valid=valid0)]
    best_accuracy = -1.0
    best_state = None
    best_step = None
    start_time = time.perf_counter()
    for step, index in enumerate(indices, 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[index]), y[index])
        loss.backward()
        optimizer.step()
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            train_metrics, _ = evaluate(model, x, y)
            valid_metrics, _ = evaluate(model, vx, vy)
            history.append(dict(step=step, train=train_metrics, valid=valid_metrics))
            if valid_metrics["accuracy"] > best_accuracy:
                best_accuracy = valid_metrics["accuracy"]
                best_step = step
                best_state = deepcopy(model.state_dict())
    last_state = deepcopy(model.state_dict())
    last_train, last_train_pred = evaluate(model, x, y)
    last_valid, last_valid_pred = evaluate(model, vx, vy)
    model.load_state_dict(best_state)
    best_train, best_train_pred = evaluate(model, x, y)
    best_valid, best_valid_pred = evaluate(model, vx, vy)
    case_dir = out / spec["name"]
    case_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, case_dir/"best.pt")
    torch.save(last_state, case_dir/"last.pt")
    expected_logits = model(vx[:8]).detach().clone()
    reloaded = m.model(x.shape[1], spec["h"], spec["width"], spec["dropout"])
    reloaded.load_state_dict(torch.load(case_dir/"best.pt", map_location="cpu", weights_only=True))
    reloaded.eval()
    actual_logits = reloaded(vx[:8]).detach()
    checkpoint_difference = float((actual_logits-expected_logits).abs().max())
    result = dict(
        **spec, input_dim=int(x.shape[1]), hidden_blocks=spec["h"]+1,
        parameters=sum(p.numel() for p in model.parameters()),
        updates=cfg["steps"], sampled_frames=int(indices.numel()),
        batch_size=cfg["batch_size"], learning_rate=cfg["learning_rate"], optimizer="Adam",
        evaluation_mode="eval, full selected utterances; cross entropy summed then divided by frame count",
        checkpoint_rule="highest validation accuracy at positive evaluation steps; retain earlier on a tie",
        best_step=best_step, best_train=best_train, best_valid=best_valid,
        last_train=last_train, last_valid=last_valid, history=history,
        reload_logits_max_abs_difference=checkpoint_difference,
        initialization_to_best_logits_max_abs_difference=float((expected_logits-initial_logits).abs().max()),
        elapsed_seconds=time.perf_counter()-start_time)
    m.write_json(case_dir/"metrics.json", result)
    m.write_json(case_dir/"prediction-audit.json",
                 dict(train_target=y.tolist(), valid_target=vy.tolist(),
                      train_best=best_train_pred, valid_best=best_valid_pred,
                      train_last=last_train_pred, valid_last=last_valid_pred))
    print(json.dumps(dict(case=spec["name"], parameters=result["parameters"], best_step=best_step,
                          validation_accuracy=best_valid["accuracy"],
                          train_accuracy=best_train["accuracy"])), flush=True)
    return result

def run(config=None, output="experiments/output/ml2023-hw2/default"):
    cfg = {**m.DEFAULT, **(config or {})}
    torch.set_num_threads(cfg["threads"])
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    m.write_json(out/"configuration.json", cfg)
    mech = m.mechanics(cfg)
    subset = m.describe_subset(cfg)
    mech["subset"] = subset
    m.write_json(out/"mechanics.json", mech)
    tr, va, te, labels = m.labels_and_ids(cfg)
    txs = m.load_utterances(tr, "train")
    vxs = m.load_utterances(va, "train")
    y = torch.cat([labels[k] for k in tr])
    vy = torch.cat([labels[k] for k in va])
    specs = case_specs(cfg)
    cache = {}
    for spec in specs:
        key = tuple(spec["context"])
        if key not in cache:
            cache[key] = (torch.cat([m.context(x,*key) for x in txs]),
                          torch.cat([m.context(x,*key) for x in vxs]))
    generator = torch.Generator().manual_seed(cfg["train_seed"]+1000)
    indices = torch.randint(len(y), (cfg["steps"],cfg["batch_size"]), generator=generator)
    cases = []
    for spec in specs:
        x, vx = cache[tuple(spec["context"])]
        cases.append(train_case(spec,cfg,x,y,vx,vy,indices,out))
    selected = max(cases, key=lambda c:c["best_valid"]["accuracy"])
    spec = next(s for s in specs if s["name"]==selected["name"])
    model = m.model(selected["input_dim"],spec["h"],spec["width"],spec["dropout"])
    model.load_state_dict(torch.load(out/spec["name"]/"best.pt",map_location="cpu",weights_only=True))
    model.eval()
    predictions, bounds = [], []
    with torch.no_grad():
        for key,x in zip(te,m.load_utterances(te,"test")):
            start=len(predictions)
            z=m.context(x,*spec["context"])
            for i in range(0,len(z),2048):
                predictions.extend(model(z[i:i+2048]).argmax(1).tolist())
            bounds.append(dict(utterance=key,frames=len(x),first_id=start,last_id=len(predictions)-1))
    with (out/"prediction-mini.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["Id","Class"]);w.writerows(enumerate(predictions))
    majority=int(torch.bincount(y,minlength=41).argmax())
    result=dict(
        config=cfg,subset=subset,mechanics="mechanics.json",cases=cases,
        sampling=dict(scheme="uniform selected training frames with replacement",
                      same_indices_for_all_cases=True,draws=int(indices.numel()),
                      unique_frames=int(indices.unique().numel())),
        majority_baseline=dict(label=majority,train_correct=int((y==majority).sum()),
                               train_total=len(y),valid_correct=int((vy==majority).sum()),valid_total=len(vy)),
        selected_case=selected["name"], selection_rule="highest best-checkpoint accuracy on the fixed validation set",
        test=dict(utterances=te,boundaries=bounds,rows=len(predictions),
                  first_predictions=predictions[:20],label_min=min(predictions),label_max=max(predictions),
                  csv="prediction-mini.csv",labels_available=False),
        versions=dict(torch=torch.__version__),
    )
    m.write_json(out/"results.json",result)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="experiments/output/ml2023-hw2/default")
    p.add_argument("--config")
    a=p.parse_args()
    cfg=m.read_json(a.config) if a.config else {}
    r=run(cfg,a.output)
    print(json.dumps({"selected_case":r["selected_case"],"test_rows":r["test"]["rows"]}))
