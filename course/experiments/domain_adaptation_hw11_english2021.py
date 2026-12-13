"""ML2021 HW11 English: real-image DANN companion, CPU and editable notebook."""
from pathlib import Path
from copy import deepcopy
import argparse
import csv
import json
import math
import random
import time

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sources/data/hw11-real-or-drawing-2023-mirror/manifest.json"
OUT = ROOT / "experiments/output/domain-adaptation-hw11-english2021"
FIG = ROOT / "assets/figures/domain-adaptation-hw11-english2021"
NAMES = ["horse", "bed", "clock", "apple", "cat", "plane", "television", "dog", "dolphin", "spider"]


def load_rows(seed=2021):
    rows = json.loads(DATA.read_text(encoding="utf-8"))["selected_images"]
    rng = random.Random(seed)
    train, valid = [], []
    for label in range(10):
        group = sorted([r for r in rows if r["domain"] == "source" and r["label"] == label],
                       key=lambda r: r["id"])
        rng.shuffle(group)
        train.extend(group[:16])
        valid.extend(group[16:])
    target = sorted([r for r in rows if r["domain"] == "target"], key=lambda r: r["id"])
    return train, valid, target


def picture(row, thresholds=(170, 300), augment=False, generator=None):
    with Image.open(ROOT / row["path"]) as original:
        image = original.convert("L")
        if row["domain"] == "source":
            image = Image.fromarray(cv2.Canny(np.asarray(image), *thresholds))
        else:
            image = image.resize((32, 32), Image.Resampling.BILINEAR)
        if augment:
            if torch.rand((), generator=generator).item() < 0.5:
                image = ImageOps.mirror(image)
            angle = torch.empty(()).uniform_(-15, 15, generator=generator).item()
            image = image.rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0)
        array = np.asarray(image, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(array).unsqueeze(0)


class PictureDataset(Dataset):
    def __init__(self, rows, thresholds=(170, 300), augment=False, seed=2021):
        self.rows, self.thresholds, self.augment = rows, thresholds, augment
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        x = picture(row, self.thresholds, self.augment, self.generator)
        y = row["label"] if row["domain"] == "source" else -1
        return x, y, row["id"]


def make_loader(rows, batch_size=32, thresholds=(170, 300), augment=False, shuffle=False, seed=2021):
    data = PictureDataset(rows, thresholds, augment, seed)
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(seed + 100))


class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for ci, co in zip([1, 64, 128, 256, 256], [64, 128, 256, 256, 512]):
            layers.extend([nn.Conv2d(ci, co, 3, 1, 1), nn.BatchNorm2d(co),
                           nn.ReLU(), nn.MaxPool2d(2)])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x).flatten(1)


class LabelPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Sequential(nn.Linear(512, 512), nn.ReLU(),
                                   nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10))

    def forward(self, x):
        return self.layer(x)


class DomainClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for _ in range(4):
            layers.extend([nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU()])
        layers.append(nn.Linear(512, 1))
        self.layer = nn.Sequential(*layers)

    def forward(self, x):
        return self.layer(x)


def new_models():
    return FeatureExtractor(), LabelPredictor(), DomainClassifier()


def model_summary():
    torch.manual_seed(2021)
    models = new_models()
    for model in models:
        model.eval()
    stages = []
    with torch.no_grad():
        x = torch.zeros(4, 1, 32, 32)
        for layer in models[0].conv:
            x = layer(x)
            if isinstance(layer, nn.MaxPool2d):
                stages.append(list(x.shape))
        h = models[0](torch.zeros(4, 1, 32, 32))
        shapes = {"features": list(h.shape), "class_logits": list(models[1](h).shape),
                  "domain_logits": list(models[2](h).shape),
                  "one_image_features": list(models[0](torch.zeros(1, 1, 32, 32)).shape)}
    counts = {name: sum(p.numel() for p in model.parameters())
              for name, model in zip(["F", "C", "D"], models)}
    conv_rows = []
    for ci, co in zip([1, 64, 128, 256, 256], [64, 128, 256, 256, 512]):
        conv_rows.append({"in": ci, "out": co, "conv_weight": co * ci * 9,
                          "conv_bias": co, "bn_gamma_beta": 2 * co})
    return {"parameters": counts, "total_parameters": sum(counts.values()),
            "pool_shapes": stages, "outputs": shapes, "feature_parameter_rows": conv_rows,
            "C_linear_counts": [512*512+512, 512*512+512, 512*10+10],
            "D_block_counts": [512*512+512+2*512]*4 + [512+1]}


def scalar_alternating(lamb=0.1, learning_rate=0.1):
    # Source x=1, class y=1; target x=-1, no class label.
    theta, cw, cb, dw, db = [torch.tensor(x, dtype=torch.float64, requires_grad=True)
                             for x in [0.5, 0.8, -0.2, 0.6, 0.1]]
    inputs = torch.tensor([1.0, -1.0], dtype=torch.float64)
    domain_labels = torch.tensor([1.0, 0.0], dtype=torch.float64)
    h = theta * inputs
    z_before = dw * h.detach() + db
    ld_before = F.binary_cross_entropy_with_logits(z_before, domain_labels)
    gdw, gdb = torch.autograd.grad(ld_before, (dw, db))
    dw_after = (dw - learning_rate * gdw).detach()
    db_after = (db - learning_rate * gdb).detach()
    class_logit = cw * h[0] + cb
    ly = F.binary_cross_entropy_with_logits(class_logit, torch.ones_like(class_logit))
    z_after = dw_after * h + db_after
    ld_after = F.binary_cross_entropy_with_logits(z_after, domain_labels)
    gy = torch.autograd.grad(ly, theta, retain_graph=True)[0]
    gd = torch.autograd.grad(ld_after, theta, retain_graph=True)[0]
    objective = ly - lamb * ld_after
    gtheta, gcw, gcb = torch.autograd.grad(objective, (theta, cw, cb))
    after = {"theta": float(theta.detach()-learning_rate*gtheta),
             "class_weight": float(cw.detach()-learning_rate*gcw),
             "class_bias": float(cb.detach()-learning_rate*gcb),
             "domain_weight": float(dw_after), "domain_bias": float(db_after)}
    return {"lambda": lamb, "learning_rate": learning_rate, "inputs": inputs.tolist(),
            "domain_labels": domain_labels.tolist(), "feature_before": h.detach().tolist(),
            "domain_logits_before": z_before.detach().tolist(),
            "domain_probability_before": z_before.detach().sigmoid().tolist(),
            "domain_loss_before": float(ld_before.detach()),
            "D_gradients": {"weight": float(gdw), "bias": float(gdb)},
            "domain_logits_after_D": z_after.detach().tolist(),
            "domain_loss_after_D": float(ld_after.detach()), "class_logit": float(class_logit.detach()),
            "class_probability": float(class_logit.detach().sigmoid()), "class_loss": float(ly.detach()),
            "feature_objective": float(objective.detach()),
            "theta_gradient_class": float(gy), "theta_gradient_domain": float(gd),
            "theta_gradient_reversed_domain": float(-lamb*gd), "theta_gradient_total": float(gtheta),
            "C_gradients": {"weight": float(gcw), "bias": float(gcb)}, "parameters_after": after}


def lambda_at(progress, maximum=0.1, gamma=10.0):
    return maximum * (2.0 / (1.0 + math.exp(-gamma * progress)) - 1.0)


def epoch_accounting(source_count=5000, target_count=100000, batch_size=32, epochs=200):
    source_batches = math.ceil(source_count / batch_size)
    target_batches = math.ceil(target_count / batch_size)
    steps = min(source_batches, target_batches)
    source_seen = min(source_count, steps * batch_size)
    target_seen = min(target_count, steps * batch_size)
    fraction = target_seen / target_count
    return {"source_batches": source_batches, "target_batches": target_batches,
            "zip_steps_per_epoch": steps, "source_seen_per_epoch": source_seen,
            "target_seen_per_epoch": target_seen, "last_source_batch": min(batch_size, source_count-(steps-1)*batch_size),
            "last_target_batch": min(batch_size, target_count-(steps-1)*batch_size),
            "epochs": epochs, "optimizer_steps": steps*epochs,
            "target_visits": target_seen*epochs, "expected_visits_per_target": fraction*epochs,
            "expected_distinct_target_images": target_count * (1-(1-fraction)**epochs),
            "expectation_condition": "Each epoch independently shuffles the complete target dataset."}


def dann_step(models, optimizers, xs, ys, xt, lamb=0.1):
    feat, classifier, domain = models
    of, oc, od = optimizers
    for model in models:
        model.train()
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    ns = len(xs)
    h = feat(torch.cat([xs, xt], dim=0))
    labels = torch.zeros(len(h), 1)
    labels[:ns] = 1.0
    ld_before = F.binary_cross_entropy_with_logits(domain(h.detach()), labels)
    ld_before.backward()
    od.step()
    od.zero_grad(set_to_none=True)
    domain.requires_grad_(False)
    logits = classifier(h[:ns])
    ly = F.cross_entropy(logits, ys)
    ld_after = F.binary_cross_entropy_with_logits(domain(h), labels)
    objective = ly - lamb * ld_after
    objective.backward()
    of.step()
    oc.step()
    domain.requires_grad_(True)
    return {"source_count": ns, "target_count": len(xt), "lambda": lamb,
            "class_ce": float(ly.detach()), "domain_before": float(ld_before.detach()),
            "domain_after": float(ld_after.detach()), "feature_objective": float(objective.detach()),
            "source_hits": int((logits.argmax(1) == ys).sum())}


@torch.inference_mode()
def predict(models, rows, thresholds=(170, 300), batch_size=17):
    feat, classifier = models[:2]
    feat.eval()
    classifier.eval()
    logits, labels, ids = [], [], []
    for x, y, ident in make_loader(rows, batch_size, thresholds):
        logits.append(classifier(feat(x)))
        labels.extend(y.tolist())
        ids.extend(ident.tolist())
    logits = torch.cat(logits)
    probabilities = logits.softmax(1)
    counts = torch.bincount(probabilities.argmax(1), minlength=10).tolist()
    result = {"count": len(rows), "ids": ids, "predicted_counts": counts,
              "entropy_nats": float(-(probabilities*probabilities.log()).sum(1).mean()),
              "mean_confidence": float(probabilities.max(1).values.mean())}
    if rows[0]["domain"] == "source":
        y = torch.tensor(labels)
        result.update({"ce": float(F.cross_entropy(logits, y, reduction="sum")/len(y)),
                       "hits": int((logits.argmax(1) == y).sum())})
        result["accuracy"] = result["hits"] / len(y)
    return result, probabilities


@torch.inference_mode()
def domain_metrics(models, source_rows, target_rows, thresholds=(170, 300)):
    feat, _, domain = models
    feat.eval()
    domain.eval()
    logits = []
    for rows in [source_rows, target_rows]:
        batches = [domain(feat(x)) for x, _, _ in make_loader(rows, 32, thresholds)]
        logits.append(torch.cat(batches))
    zs, zt = logits
    source_acc = float((zs >= 0).float().mean())
    target_acc = float((zt < 0).float().mean())
    bce = (F.binary_cross_entropy_with_logits(zs, torch.ones_like(zs)) +
           F.binary_cross_entropy_with_logits(zt, torch.zeros_like(zt))) / 2
    return {"source_accuracy": source_acc, "target_accuracy": target_acc,
            "balanced_accuracy": (source_acc+target_acc)/2, "balanced_bce": float(bce)}


def train_cpu(lambda_max=0.1, epochs=6, batch_size=32, learning_rate=0.001,
              thresholds=(170, 300), seed=2021, output_dir=OUT):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train, valid, target = load_rows(seed)
    torch.manual_seed(seed)
    initial = [deepcopy(m.state_dict()) for m in new_models()]
    result, best_models = {}, {}
    for mode in ["constant", "ramp"]:
        models = new_models()
        for model, state in zip(models, initial):
            model.load_state_dict(state)
        optimizers = [torch.optim.Adam(m.parameters(), lr=learning_rate) for m in models]
        source_loader = make_loader(train, batch_size, thresholds, True, True, seed)
        target_loader = make_loader(target, batch_size, thresholds, True, True, seed+1)
        total_steps = epochs * len(source_loader)
        history, step_logs = [], []
        best_ce, best_epoch, best = float("inf"), 0, None
        for epoch in range(epochs+1):
            if epoch:
                target_iterator = iter(target_loader)
                for batch, (xs, ys, _) in enumerate(source_loader):
                    try:
                        xt, _, _ = next(target_iterator)
                    except StopIteration:
                        target_iterator = iter(target_loader)
                        xt, _, _ = next(target_iterator)
                    step = (epoch-1)*len(source_loader)+batch
                    progress = step/(total_steps-1)
                    lamb = lambda_max if mode == "constant" else lambda_at(progress, lambda_max)
                    row = dann_step(models, optimizers, xs, ys, xt, lamb)
                    row.update({"step": step+1, "epoch": epoch, "progress": progress})
                    step_logs.append(row)
            source_result, _ = predict(models, valid, thresholds)
            target_result, _ = predict(models, target, thresholds)
            dm = domain_metrics(models, train, target, thresholds)
            history.append({"epoch": epoch, "source_valid": source_result,
                            "target": target_result, "domain": dm})
            if source_result["ce"] < best_ce:
                best_ce, best_epoch = source_result["ce"], epoch
                best = [deepcopy(m.state_dict()) for m in models]
        chosen = new_models()
        for model, state in zip(chosen, best):
            model.load_state_dict(state)
        target_result, probabilities = predict(chosen, target, thresholds)
        checkpoint = output_dir/f"{mode}-inference.pt"
        torch.save({"F": best[0], "C": best[1], "epoch": best_epoch, "thresholds": list(thresholds),
                    "class_names": NAMES, "lambda_max": lambda_max, "schedule": mode}, checkpoint)
        restored = torch.load(checkpoint, map_location="cpu", weights_only=True)
        reloaded = new_models()
        reloaded[0].load_state_dict(restored["F"])
        reloaded[1].load_state_dict(restored["C"])
        _, reloaded_probabilities = predict(reloaded, target, thresholds)
        csv_path = output_dir/f"{mode}-predictions.csv"
        predicted = probabilities.argmax(1).tolist()
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "label"])
            writer.writerows(zip(target_result["ids"], predicted))
        result[mode] = {"history": history, "steps": step_logs, "best_epoch": best_epoch,
                        "best_source_ce": best_ce, "best_target": target_result,
                        "target_probabilities": probabilities.tolist(), "checkpoint": checkpoint.as_posix(),
                        "csv": csv_path.as_posix(), "csv_rows": len(predicted),
                        "reload_probability_max_difference": float((probabilities-reloaded_probabilities).abs().max()),
                        "F_bn_forward_count": int(models[0].conv[1].num_batches_tracked),
                        "D_bn_forward_count": int(models[2].layer[1].num_batches_tracked)}
        best_models[mode] = chosen
    config = {"seed": seed, "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
              "lambda_max": lambda_max, "thresholds": list(thresholds), "augmentation": "flip p=.5, rotation +/-15 degrees",
              "source_train": len(train), "source_valid": len(valid), "target_unlabeled": len(target),
              "target_pairing": "reshuffle and cycle target loader until each source epoch finishes",
              "validation": "fixed transforms; source CE weighted by example count; epoch 0 included",
              "updates_per_condition": epochs*math.ceil(len(train)/batch_size),
              "train_ids": [r["id"] for r in train], "valid_ids": [r["id"] for r in valid],
              "target_ids": [r["id"] for r in target]}
    return {"config": config, "conditions": result}, best_models


def balance_example():
    cases = {"uncertain": [[.5,.5]]*4,
             "sharp_balanced": [[.9,.1],[.9,.1],[.1,.9],[.1,.9]],
             "sharp_collapsed": [[.9,.1]]*4,
             "swapped_balanced": [[.1,.9],[.1,.9],[.9,.1],[.9,.1]]}
    rows = []
    true = torch.tensor([0,0,1,1])
    for name, values in cases.items():
        logits = torch.tensor(values, dtype=torch.float64).log().requires_grad_()
        probabilities = logits.softmax(1)
        marginal = probabilities.mean(0)
        uniform = torch.full((2,), .5, dtype=torch.float64)
        penalty = (uniform*(uniform.log()-marginal.log())).sum()
        gradient = torch.autograd.grad(penalty, logits)[0]
        rows.append({"name": name, "probabilities": values, "marginal": marginal.detach().tolist(),
                     "mean_individual_entropy": float(-(probabilities*probabilities.log()).sum(1).mean().detach()),
                     "marginal_entropy": float(-(marginal*marginal.log()).sum().detach()),
                     "KL_uniform_to_marginal": float(penalty.detach()),
                     "logit_gradient": gradient.tolist(),
                     "toy_accuracy": float((probabilities.argmax(1) == true).double().mean())})
    return rows


def pseudo_selection(probabilities, ids, keep_fraction=0.1, cap_per_class=2):
    p = torch.as_tensor(probabilities)
    confidence, labels = p.max(1)
    order = confidence.argsort(descending=True).tolist()
    k = int(len(ids)*keep_fraction)
    ranked, capped, counts = [], [], [0]*p.shape[1]
    for i in order[:k]:
        ranked.append({"index": i, "id": int(ids[i]), "label": int(labels[i]), "confidence": float(confidence[i])})
    for i in order:
        label = int(labels[i])
        if len(capped) == k:
            break
        if counts[label] < cap_per_class:
            capped.append({"index": i, "id": int(ids[i]), "label": label, "confidence": float(confidence[i])})
            counts[label] += 1
    return {"fraction": keep_fraction, "requested_count": k, "cap_per_class": cap_per_class,
            "global_top": ranked, "capped": capped, "capped_class_counts": counts}


def pseudo_step(models, selected, source_rows, target_rows, thresholds=(170, 300), weight=0.2):
    # Continue from a copy of the chosen model; keep its inference checkpoint unchanged.
    feat, classifier = deepcopy(models[0]), deepcopy(models[1])
    feat.train()
    classifier.train()
    order = torch.randperm(len(source_rows),generator=torch.Generator().manual_seed(2022))[:32].tolist()
    source_batch = [source_rows[i] for i in order]
    xs = torch.stack([picture(r, thresholds) for r in source_batch])
    ys = torch.tensor([r["label"] for r in source_batch])
    if not selected:
        return {"selected_count": 0, "updates": 0}
    xt = torch.stack([picture(target_rows[r["index"]], thresholds) for r in selected])
    yt = torch.tensor([r["label"] for r in selected])
    optimizer = torch.optim.SGD(list(feat.parameters())+list(classifier.parameters()), lr=0.001)
    optimizer.zero_grad(set_to_none=True)
    logits = classifier(feat(torch.cat([xs, xt])))
    source_ce = F.cross_entropy(logits[:len(xs)], ys)
    pseudo_ce = F.cross_entropy(logits[len(xs):], yt)
    loss = source_ce + weight*pseudo_ce
    loss.backward()
    fnorm = math.sqrt(sum(float(p.grad.square().sum()) for p in feat.parameters()))
    optimizer.step()
    return {"selected_count": len(selected), "updates": 1, "source_count": len(xs), "pseudo_weight": weight,
            "source_ce": float(source_ce.detach()), "pseudo_ce": float(pseudo_ce.detach()),
            "combined_loss": float(loss.detach()), "feature_gradient_norm": fnorm,
            "source_class_counts": torch.bincount(ys,minlength=10).tolist(),
            "source_ids": [r["id"] for r in source_batch],
            "pseudo_labels": yt.tolist(), "target_ids": [r["id"] for r in selected]}


def canny_summary(rows, pairs=((50,100),(150,200),(250,300),(170,300))):
    result = []
    for label in [0,4,9]:
        row = next(r for r in rows if r["label"] == label)
        with Image.open(ROOT/row["path"]) as image:
            gray = np.asarray(image.convert("L"))
        result.append({"source_id": row["id"], "class": NAMES[label],
                       "thresholds_and_edge_pixels": [{"low": a, "high": b,
                         "pixels": int(np.count_nonzero(cv2.Canny(gray,a,b)))} for a,b in pairs]})
    return result


def plot_canny(rows):
    pairs = [(50,100),(150,200),(250,300),(170,300)]
    fig, axes = plt.subplots(3,6,figsize=(12,6))
    for i,label in enumerate([0,4,9]):
        row = next(r for r in rows if r["label"] == label)
        with Image.open(ROOT/row["path"]) as im:
            rgb = np.asarray(im.convert("RGB"))
            gray = np.asarray(im.convert("L"))
        arrays = [rgb,gray]+[cv2.Canny(gray,a,b) for a,b in pairs]
        titles = [f"{NAMES[label]} ID {row['id']}","grayscale"]+[f"Canny({a},{b})" for a,b in pairs]
        for ax,array,title in zip(axes[i],arrays,titles):
            ax.imshow(array,cmap="gray",vmin=0,vmax=255,interpolation="nearest")
            ax.set_title(title,fontsize=9)
            ax.axis("off")
    fig.suptitle("The same source photo under four edge thresholds",fontsize=13)
    fig.tight_layout()
    return fig


def plot_augmentation(source_rows, target_rows, seed=2021):
    fig, axes = plt.subplots(2,5,figsize=(10,6.2))
    for row_axes,row in zip(axes,[source_rows[0],target_rows[0]]):
        gen = torch.Generator().manual_seed(seed)
        images = [picture(row)]+[picture(row,augment=True,generator=gen) for _ in range(4)]
        for j,(ax,im) in enumerate(zip(row_axes,images)):
            ax.imshow(im[0],cmap="gray",vmin=0,vmax=1,interpolation="nearest")
            ax.set_title(f"{row['domain']} ID {row['id']}\nfixed input" if j==0 else f"random view {j}",fontsize=10)
            ax.axis("off")
        row_axes[0].set_ylabel(f"{row['domain']} ID {row['id']}")
    fig.suptitle("Fixed evaluation input and four training views",fontsize=13)
    fig.tight_layout(h_pad=3.0)
    return fig


def plot_scalar(result):
    names = ["class gradient","reversed domain","total gradient"]
    values = [result["theta_gradient_class"],result["theta_gradient_reversed_domain"],result["theta_gradient_total"]]
    fig,axes = plt.subplots(1,2,figsize=(10,4.2))
    axes[0].bar(names,values,color=["#31688e","#e07a5f","#3b8d66"])
    axes[0].axhline(0,color="black",linewidth=.8)
    axes[0].set_ylim(min(0,*values)-.08,max(0,*values)+.08)
    axes[0].set_title(f"Gradient at theta; lambda={result['lambda']}",fontsize=12)
    for i,v in enumerate(values):
        axes[0].text(i,v-.015 if v<0 else v+.015,f"{v:.6f}",ha="center",
                     va="top" if v<0 else "bottom",fontsize=9)
    before = result["domain_probability_before"]
    after = torch.tensor(result["domain_logits_after_D"],dtype=torch.float64).sigmoid().tolist()
    for j,label in enumerate(["source (d=1)","target (d=0)"]):
        vals = [before[j],after[j]]
        axes[1].plot([0,1],vals,"o-",label=label)
        for i,v in enumerate(vals):
            axes[1].text(i+.02 if i==0 else i-.02,v+.008 if j==0 else v-.008,
                         f"{v:.6f}",ha="left" if i==0 else "right",
                         va="bottom" if j==0 else "top",fontsize=9)
    axes[1].set(xticks=[0,1],xticklabels=["before D step","after D step"],
                ylim=(.42,.63),ylabel="P(source)")
    axes[1].set_title("Source probability rises; target probability falls",fontsize=11)
    axes[1].legend(loc="center",fontsize=9)
    fig.tight_layout()
    return fig


def plot_schedule_and_coverage(maximum=0.1):
    p = np.linspace(0,1,201)
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    axes[0].plot(p,[maximum]*len(p),label="fixed lambda")
    axes[0].plot(p,[lambda_at(float(x),maximum) for x in p],label="scaled DANN schedule")
    axes[0].set(xlabel="Training progress p",ylabel="Lambda",title=f"Maximum scale {maximum}")
    axes[0].legend()
    epochs = np.arange(1,201)
    covered = 100000*(1-(1-5024/100000)**epochs)
    axes[1].plot(epochs,covered)
    axes[1].set(xlabel="Epoch",ylabel="Expected distinct target images",
                title="Shuffle 100,000; consume 5,024 per epoch")
    for ax in axes:
        ax.grid(alpha=.25)
    fig.tight_layout()
    return fig


def plot_training(result):
    fig,axes = plt.subplots(2,2,figsize=(11,7))
    for name,condition in result["conditions"].items():
        h = condition["history"]
        epochs = [r["epoch"] for r in h]
        axes[0,0].plot(epochs,[r["source_valid"]["ce"] for r in h],"o-",label=name)
        axes[0,1].plot(epochs,[r["source_valid"]["accuracy"] for r in h],"o-",label=name)
        axes[1,0].plot(epochs,[r["target"]["entropy_nats"] for r in h],"o-",label=name)
        axes[1,1].plot(epochs,[r["domain"]["balanced_accuracy"] for r in h],"o-",label=name)
    titles = ["Source validation CE (40 images)","Source validation accuracy",
              "Target mean prediction entropy (64 images)","Domain balanced accuracy (eval mode)"]
    for ax,title in zip(axes.ravel(),titles):
        ax.set(title=title,xlabel="Epoch")
        ax.grid(alpha=.25)
        ax.legend()
    fig.tight_layout()
    return fig


def plot_predictions(result, target_rows, mode="ramp"):
    probabilities = np.asarray(result["conditions"][mode]["target_probabilities"])
    fig,axes = plt.subplots(2,6,figsize=(12,6.5))
    for i,ax in enumerate(axes.ravel()):
        row = target_rows[i]
        predicted = int(probabilities[i].argmax())
        ax.imshow(picture(row)[0],cmap="gray",vmin=0,vmax=1,interpolation="nearest")
        ax.set_title(f"ID {row['id']}\npred {NAMES[predicted]}\np={probabilities[i,predicted]:.3f}",fontsize=9)
        ax.axis("off")
    best = result["conditions"][mode]["best_epoch"]
    fig.suptitle(f"{mode}: chosen epoch {best}; labels shown are model predictions",fontsize=12)
    fig.tight_layout(h_pad=3.0)
    return fig


def plot_balance(rows):
    fig,axes = plt.subplots(1,2,figsize=(11,4))
    names = [r["name"] for r in rows]
    x = np.arange(len(rows))
    axes[0].bar(x-.2,[r["mean_individual_entropy"] for r in rows],.4,label="mean image entropy")
    axes[0].bar(x+.2,[r["marginal_entropy"] for r in rows],.4,label="entropy of mean probabilities")
    axes[0].set(xticks=x,xticklabels=names,ylabel="Nats",title="Uncertainty within images and across the set")
    axes[0].tick_params(axis="x",rotation=20)
    axes[0].legend(fontsize=9)
    axes[1].bar(x,[r["KL_uniform_to_marginal"] for r in rows],color="#e07a5f")
    axes[1].set(xticks=x,xticklabels=names,ylabel="KL(U || mean p)",title="A class-balance penalty")
    axes[1].tick_params(axis="x",rotation=20)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lambda-max",type=float,default=.1)
    parser.add_argument("--epochs",type=int,default=6)
    parser.add_argument("--batch-size",type=int,default=32)
    parser.add_argument("--output-dir",type=Path,default=OUT)
    parser.add_argument("--figure-dir",type=Path,default=FIG)
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(2)
    train,valid,target = load_rows()
    result = {"environment":{"torch":torch.__version__,"opencv":cv2.__version__,"numpy":np.__version__,
                             "device":"cpu","threads":torch.get_num_threads()},
              "models":model_summary(),"scalar_step":scalar_alternating(args.lambda_max),
              "original_epoch":epoch_accounting(),"balance":balance_example(),"canny":canny_summary(train),
              "schedule":[{"progress":p,"lambda":lambda_at(p,args.lambda_max)} for p in [0,.1,.25,.5,.75,1]]}
    result["training"],models = train_cpu(args.lambda_max,args.epochs,args.batch_size,output_dir=args.output_dir)
    chosen = result["training"]["conditions"]["ramp"]
    result["pseudo_selection"] = pseudo_selection(chosen["target_probabilities"],chosen["best_target"]["ids"])
    result["pseudo_step"] = pseudo_step(models["ramp"],result["pseudo_selection"]["capped"],train,target)
    figures = {"canny-thresholds":plot_canny(train),"augmentation-views":plot_augmentation(train,target),
               "scalar-alternating":plot_scalar(result["scalar_step"]),
               "schedule-and-coverage":plot_schedule_and_coverage(args.lambda_max),
               "training-curves":plot_training(result["training"]),
               "target-predictions":plot_predictions(result["training"],target),
               "balance-and-entropy":plot_balance(result["balance"])}
    args.figure_dir.mkdir(parents=True,exist_ok=True)
    for name,fig in figures.items():
        fig.savefig(args.figure_dir/f"{name}.png",dpi=150)
        plt.close(fig)
    result["figures"] = [(args.figure_dir/f"{name}.png").as_posix() for name in figures]
    result["elapsed_seconds"] = time.perf_counter()-started
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"elapsed_seconds":result["elapsed_seconds"],"parameters":result["models"]["parameters"],
                      "conditions":{k:{"best_epoch":v["best_epoch"],"best_source_ce":v["best_source_ce"],
                                        "reload_difference":v["reload_probability_max_difference"]}
                                    for k,v in result["training"]["conditions"].items()},
                      "pseudo_count":result["pseudo_step"]["selected_count"]},ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
