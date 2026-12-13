"""ML2021 HW11: run the original architecture on a fixed, small official-mirror sample.
Run: .qa/torch-env/Scripts/python.exe experiments/domain_adaptation_workshop.py
"""
from pathlib import Path
from copy import deepcopy
from contextlib import contextmanager
import ast
import collections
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/domain-adaptation-workshop"
FIG = ROOT / "assets/experiments/domain-adaptation-workshop"
DATA = ROOT / "sources/data/hw11-real-or-drawing-2023-mirror/manifest.json"
SOURCE = ROOT / "sources/code/ml2021-hw11-zh.ipynb"
NAMES = ["horse", "bed", "clock", "apple", "cat", "plane", "television", "dog", "dolphin", "spider"]


def source_classes():
    notebook = json.loads(SOURCE.read_text(encoding="utf-8"))
    tree = ast.parse("".join(notebook["cells"][11]["source"]))
    body = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    assert [node.name for node in body] == ["FeatureExtractor", "LabelPredictor", "DomainClassifier"]
    namespace = {"nn": nn}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SOURCE) + ":cell11", "exec"), namespace)
    return tuple(namespace[node.name] for node in body)


OriginalFeatureExtractor, LabelPredictor, DomainClassifier = source_classes()


class FeatureExtractor(OriginalFeatureExtractor):
    def forward(self, x):
        return self.conv(x).flatten(1)


def new_models(states=None):
    models = [FeatureExtractor(), LabelPredictor(), DomainClassifier()]
    if states is not None:
        for model, state in zip(models, states):
            model.load_state_dict(state)
    return models


def states_of(models):
    return [deepcopy(model.state_dict()) for model in models]


def optimizers_of(models):
    return [torch.optim.Adam(model.parameters(), lr=0.001) for model in models]


def scalar(x):
    return float(x.detach().cpu())


def grad_norm(model):
    return math.sqrt(sum(float(p.grad.detach().square().sum()) for p in model.parameters() if p.grad is not None))


def bn_counters(model):
    return [int(m.num_batches_tracked) for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


@contextmanager
def frozen_parameters(model):
    flags = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, flag in zip(model.parameters(), flags):
            p.requires_grad_(flag)


def domain_loss(logits, source_count, balanced=True):
    labels = torch.zeros_like(logits)
    labels[:source_count] = 1
    values = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    if balanced:
        return 0.5 * values[:source_count].mean() + 0.5 * values[source_count:].mean()
    return values.mean()


def adaptation_step(models, optimizers, xs, ys, xt, lamb=0.1, balanced=True):
    """One mixed F forward, two D forwards; D remains in train mode in both phases."""
    feature_extractor, classifier, domain = models
    opt_f, opt_c, opt_d = optimizers
    for model in models:
        model.train()
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    ns = len(xs)
    h = feature_extractor(torch.cat([xs, xt]))
    loss_d_before = domain_loss(domain(h.detach()), ns, balanced)
    loss_d_before.backward()
    opt_d.step()
    opt_d.zero_grad(set_to_none=True)
    with frozen_parameters(domain):
        logits = classifier(h[:ns])
        loss_y = F.cross_entropy(logits, ys)
        loss_d_after = domain_loss(domain(h), ns, balanced)
        loss_f = loss_y - lamb * loss_d_after
        loss_f.backward()
    opt_f.step()
    opt_c.step()
    return {"source_count": ns, "target_count": len(xt), "class_ce": scalar(loss_y),
            "domain_before": scalar(loss_d_before), "domain_after": scalar(loss_d_after),
            "feature_objective": scalar(loss_f), "source_hits": int((logits.argmax(1) == ys).sum()),
            "unused_domain_grad_is_none": all(p.grad is None for p in domain.parameters())}


def source_step(models, optimizers, xs, ys):
    feat, classifier, _ = models
    feat.train()
    classifier.train()
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    logits = classifier(feat(xs))
    loss = F.cross_entropy(logits, ys)
    loss.backward()
    optimizers[0].step()
    optimizers[1].step()
    return {"source_count": len(xs), "class_ce": scalar(loss),
            "source_hits": int((logits.argmax(1) == ys).sum())}


def image_tensor(row, augment=False, thresholds=(170, 300)):
    with Image.open(ROOT / row["path"]) as image:
        image = image.convert("L")
        if row["domain"] == "source":
            image = Image.fromarray(cv2.Canny(np.asarray(image), *thresholds))
        else:
            image = image.resize((32, 32), Image.Resampling.BILINEAR)
        if augment:
            if float(torch.rand(())) < 0.5:
                image = ImageOps.mirror(image)
            angle = float(torch.empty(()).uniform_(-15, 15))
            image = image.rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0)
        array = np.asarray(image, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(array).unsqueeze(0)


@torch.no_grad()
def classify(models, x, batch_size=32):
    feat, classifier = models[:2]
    modes = [feat.training, classifier.training]
    feat.eval()
    classifier.eval()
    try:
        return torch.cat([classifier(feat(chunk)).cpu() for chunk in x.split(batch_size)])
    finally:
        feat.train(modes[0])
        classifier.train(modes[1])


@torch.no_grad()
def evaluate_source(models, x, y, batch_size=32):
    logits = classify(models, x, batch_size)
    total_loss = float(F.cross_entropy(logits, y, reduction="sum"))
    hits = int((logits.argmax(1) == y).sum())
    return {"count": len(y), "hits": hits, "accuracy": hits / len(y), "ce": total_loss / len(y)}


@torch.no_grad()
def target_summary(models, x):
    logits = classify(models, x)
    probabilities = logits.softmax(1)
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(1)
    return {"count": len(x), "mean_entropy_nats": float(entropy.mean()),
            "mean_max_probability": float(probabilities.max(1).values.mean()),
            "predicted_counts": torch.bincount(logits.argmax(1), minlength=10).tolist()}


@torch.no_grad()
def domain_summary(models, xs, xt):
    feat, _, domain = models
    modes = [feat.training, domain.training]
    feat.eval()
    domain.eval()
    try:
        logits = domain(feat(torch.cat([xs, xt])))
        ns = len(xs)
        source_acc = float((logits[:ns] >= 0).float().mean())
        target_acc = float((logits[ns:] < 0).float().mean())
        return {"source_accuracy": source_acc, "target_accuracy": target_acc,
                "balanced_accuracy": (source_acc + target_acc) / 2,
                "balanced_bce": scalar(domain_loss(logits, ns))}
    finally:
        feat.train(modes[0])
        domain.train(modes[1])


def write_predictions(path, ids, labels, expected_ids):
    ids, labels, expected_ids = list(map(int, ids)), list(map(int, labels)), list(map(int, expected_ids))
    if len(ids) != len(labels) or len(ids) != len(set(ids)):
        raise ValueError("duplicate IDs or mismatched prediction count")
    if len(expected_ids) != len(set(expected_ids)) or set(ids) != set(expected_ids):
        raise ValueError("missing or unexpected IDs")
    if any(label < 0 or label >= 10 for label in labels):
        raise ValueError("label outside 0..9")
    lookup = dict(zip(ids, labels))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label"])
        writer.writerows((ident, lookup[ident]) for ident in expected_ids)


def batchnorm_examples():
    source = torch.tensor([[0.0], [2.0]])
    target = torch.tensor([[8.0], [10.0]])
    result = {}
    for name, batches in {"mixed_once": [torch.cat([source, target])],
                          "source_then_target": [source, target],
                          "target_then_source": [target, source],
                          "same_source_twice": [source, source]}.items():
        bn = nn.BatchNorm1d(1, momentum=0.1, affine=False)
        for batch in batches:
            bn(batch)
        result[name] = {"running_mean": float(bn.running_mean), "running_var": float(bn.running_var),
                        "num_batches_tracked": int(bn.num_batches_tracked)}
    return result


def gradient_mode_examples():
    torch.manual_seed(7)
    base = nn.Sequential(nn.BatchNorm1d(2, momentum=0.1), nn.Linear(2, 1, bias=False))
    with torch.no_grad():
        base[1].weight.copy_(torch.tensor([[0.7, -0.3]]))
    rows = []
    for mode in ["train", "detached_input", "no_grad", "frozen_parameters", "eval"]:
        model = deepcopy(base)
        x = torch.tensor([[1.0, 2.0], [3.0, 5.0], [7.0, 11.0]], requires_grad=True)
        if mode == "eval":
            model.eval()
        if mode == "frozen_parameters":
            model.requires_grad_(False)
        if mode == "no_grad":
            with torch.no_grad():
                logits = model(x)
        else:
            logits = model(x.detach() if mode == "detached_input" else x)
        loss = F.binary_cross_entropy_with_logits(logits, torch.tensor([[1.0], [0.0], [1.0]]))
        if loss.requires_grad:
            loss.backward()
        rows.append({"mode": mode, "output_requires_grad": logits.requires_grad,
                     "input_grad": None if x.grad is None else x.grad.tolist(),
                     "input_grad_norm": None if x.grad is None else float(x.grad.norm()),
                     "parameter_grad_count": sum(p.grad is not None for p in model.parameters()),
                     "running_mean": model[0].running_mean.tolist(),
                     "running_var": model[0].running_var.tolist(),
                     "num_batches_tracked": int(model[0].num_batches_tracked)})
    return rows


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lamb):
        ctx.lamb = lamb
        return x.view_as(x)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.lamb * gradient, None


def grl_example():
    result = {}
    for reversal in [False, True]:
        h = torch.tensor([2.0], requires_grad=True)
        w = torch.tensor([2.0], requires_grad=True)
        logits = w * (GradientReversal.apply(h, 0.1) if reversal else h)
        loss = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits))
        loss.backward()
        result["grl_lambda_0.1" if reversal else "ordinary"] = {
            "logit": float(logits.detach()), "loss": float(loss.detach()),
            "feature_grad": float(h.grad), "domain_weight_grad": float(w.grad)}
    return result


def original_loop_trace(states, xs, ys, xt):
    models = new_models(states)
    feat, classifier, domain = models
    opts = optimizers_of(models)
    for model in models:
        model.train()
    h = feat(torch.cat([xs, xt]))
    loss_d = domain_loss(domain(h.detach()), len(xs), balanced=False)
    loss_d.backward()
    first_d_grad = [p.grad.detach().clone() for p in domain.parameters()]
    phase1 = {"F_gradient_norm": grad_norm(feat), "D_gradient_norm": grad_norm(domain),
              "F_bn_counters": bn_counters(feat), "D_bn_counters": bn_counters(domain)}
    opts[2].step()
    domain_after_step = [p.detach().clone() for p in domain.parameters()]
    ce = F.cross_entropy(classifier(h[:len(xs)]), ys)
    d_after = domain_loss(domain(h), len(xs), balanced=False)
    objective = ce - 0.1 * d_after
    objective.backward()
    extra_grad = math.sqrt(sum(float((p.grad - g).square().sum()) for p, g in zip(domain.parameters(), first_d_grad)))
    phase2 = {"F_gradient_norm": grad_norm(feat), "C_gradient_norm": grad_norm(classifier),
              "D_accumulated_gradient_norm": grad_norm(domain), "D_extra_unused_gradient_norm": extra_grad,
              "F_bn_counters": bn_counters(feat), "D_bn_counters": bn_counters(domain)}
    opts[0].step()
    opts[1].step()
    phase2["D_parameter_change_after_F_step"] = max(float((p.detach() - q).abs().max()) for p, q in zip(domain.parameters(), domain_after_step))
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    improved = new_models(states)
    improved_metrics = adaptation_step(improved, optimizers_of(improved), xs, ys, xt, balanced=False)
    diffs = [max(float((p.detach() - q.detach()).abs().max()) for p, q in zip(a.parameters(), b.parameters()))
             for a, b in zip(models, improved)]
    return {"phase1": phase1, "phase2": phase2, "original_class_ce": scalar(ce),
            "original_domain_before": scalar(loss_d), "original_domain_after": scalar(d_after),
            "original_feature_objective": scalar(objective), "frozen_version": improved_metrics,
            "max_parameter_difference_original_vs_frozen": dict(zip(["F", "C", "D"], diffs)),
            "frozen_bn_counters": {"F": bn_counters(improved[0]), "D": bn_counters(improved[2])}}


def arithmetic_examples():
    ns, nt = 8, 32
    logits = torch.cat([torch.full((ns, 1), 2.0), torch.full((nt, 1), 1.0)]).double()
    p = ns / (ns + nt)
    return {"original_epoch": {"source_batches": math.ceil(5000 / 32), "target_batches": math.ceil(100000 / 32),
                              "paired_batches": 157, "source_seen": 5000, "target_seen": 157 * 32,
                              "last_source": ns, "last_target": nt, "last_source_fraction": p,
                              "always_target_last_batch_accuracy": 1 - p,
                              "constant_optimal_domain_probability": p,
                              "constant_optimal_bce": -p * math.log(p) - (1-p) * math.log(1-p)},
            "last_batch_domain_loss": {"source_bce": math.log1p(math.exp(-2)),
                                      "target_bce": math.log1p(math.exp(1)),
                                      "unweighted_over_40": scalar(domain_loss(logits, ns, False)),
                                      "balanced_domains": scalar(domain_loss(logits, ns, True))},
            "source_epoch_ce_example": {"first_156_batch_means": 0.5, "last_8_mean": 2.0,
                                       "average_of_157_means": (156 * 0.5 + 2) / 157,
                                       "average_of_5000_examples": (4992 * 0.5 + 8 * 2) / 5000},
            "uniform_prior_counterexample": {"true_labels": list(range(10)), "predicted_labels": list(range(1,10))+[0],
                                             "predicted_counts": [1] * 10, "accuracy": 0.0}}


def mini_data(manifest):
    rows = manifest["selected_images"]
    source = [row for row in rows if row["domain"] == "source"]
    target = sorted([row for row in rows if row["domain"] == "target"], key=lambda row: row["id"])
    rng = random.Random(2021)
    train, valid = [], []
    for label in range(10):
        group = sorted([row for row in source if row["label"] == label], key=lambda row: row["id"])
        rng.shuffle(group)
        train.extend(group[:16])
        valid.extend(group[16:])
    tensors = [torch.stack([image_tensor(row) for row in group]) for group in [train, valid, target]]
    labels = [torch.tensor([row["label"] for row in group]) for group in [train, valid]]
    return train, valid, target, tensors, labels


def train_mini(states, train_x, train_y, valid_x, valid_y, target_x):
    generator = torch.Generator().manual_seed(2021)
    plans = []
    for epoch in range(4):
        permutation = torch.randperm(len(train_y), generator=generator)
        target_indices = torch.cat([torch.randperm(len(target_x), generator=generator) for _ in range(3)])
        plans.append([(permutation[i:i+32], target_indices[i:i+32]) for i in range(0, len(train_y), 32)])
    results, final_models, final_opts = {}, None, None
    for name, lamb in [("source_only", None), ("mixed_lambda_0", 0.0), ("dann_lambda_0.1", 0.1)]:
        models = new_models(states)
        optimizers = optimizers_of(models)
        history = [{"epoch": 0, "valid": evaluate_source(models, valid_x, valid_y), "target": target_summary(models, target_x)}]
        best_loss = history[0]["valid"]["ce"]
        best_epoch = 0
        best = states_of(models)
        logs = []
        for epoch, plan in enumerate(plans, 1):
            epoch_rows = []
            for sidx, tidx in plan:
                if lamb is None:
                    record = source_step(models, optimizers, train_x[sidx], train_y[sidx])
                else:
                    record = adaptation_step(models, optimizers, train_x[sidx], train_y[sidx], target_x[tidx], lamb=lamb)
                epoch_rows.append(record)
            valid = evaluate_source(models, valid_x, valid_y)
            target = target_summary(models, target_x)
            history.append({"epoch": epoch, "valid": valid, "target": target})
            logs.append({"epoch": epoch, "steps": epoch_rows})
            if valid["ce"] < best_loss:
                best_loss, best_epoch, best = valid["ce"], epoch, states_of(models)
        best_models = new_models(best)
        torch.save({"F": best[0], "C": best[1], "epoch": best_epoch,
                    "selection": "minimum source validation CE, including epoch 0",
                    "model": "official HW11 cell11, F.forward flatten(1)",
                    "preprocessing": {"grayscale": True, "source_canny": [170,300], "target_size": [32,32]}},
                   OUT / f"{name}-inference.pt")
        results[name] = {"history": history, "step_logs": logs, "best_epoch": best_epoch,
                         "best_source_valid": evaluate_source(best_models, valid_x, valid_y),
                         "best_source_train": evaluate_source(best_models, train_x, train_y),
                         "best_target_summary": target_summary(best_models, target_x),
                         "best_domain_summary": None if lamb is None else domain_summary(best_models, train_x, target_x),
                         "F_bn_counters_last": bn_counters(models[0]), "D_bn_counters_last": bn_counters(models[2])}
        print(json.dumps({"phase": "mini", "mode": name, "best_epoch": best_epoch,
                          "valid": results[name]["best_source_valid"]}), flush=True)
        if name == "dann_lambda_0.1":
            final_models, final_opts = models, optimizers
    return results, final_models, final_opts, plans


def checkpoint_example(models, optimizers, xs, ys, xt):
    checkpoint = {"models": states_of(models), "optimizers": [deepcopy(o.state_dict()) for o in optimizers],
                  "epoch": 4, "steps": 20, "torch_rng_state": torch.get_rng_state(),
                  "scope": "deterministic mini sample, precomputed tensors and batch plans"}
    path = OUT / "dann-last-resume.pt"
    torch.save(checkpoint, path)
    restored = torch.load(path, map_location="cpu", weights_only=True)
    branches = {}
    for name in ["continued", "restored_adam", "reset_adam"]:
        if name == "continued":
            branch_models, branch_opts = models, optimizers
        else:
            branch_models = new_models(restored["models"])
            branch_opts = optimizers_of(branch_models)
            if name == "restored_adam":
                for opt, state in zip(branch_opts, restored["optimizers"]):
                    opt.load_state_dict(deepcopy(state))
        adaptation_step(branch_models, branch_opts, xs, ys, xt)
        branches[name] = branch_models
    result = {}
    for name in ["restored_adam", "reset_adam"]:
        result[name] = {key: max(float((p.detach() - q.detach()).abs().max()) for p, q in zip(a.parameters(), b.parameters()))
                        for key, a, b in zip(["F","C","D"], branches["continued"], branches[name])}
    return {"checkpoint_path": path.relative_to(ROOT).as_posix(), "saved_steps": 20,
            "same_next_batch_max_parameter_difference": result}


def plots(train_rows, target_rows, results):
    fig, axes = plt.subplots(3, 10, figsize=(15, 4.8))
    for label in range(10):
        row = next(row for row in train_rows if row["label"] == label)
        with Image.open(ROOT / row["path"]) as image:
            axes[0, label].imshow(image.convert("RGB"))
        axes[0, label].set_title(f"{label}: {NAMES[label]}", fontsize=9)
        axes[1, label].imshow(image_tensor(row)[0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[2, label].imshow(image_tensor(target_rows[label])[0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[2, label].set_title(f"target ID {target_rows[label]['id']}", fontsize=8)
        for r in range(3):
            axes[r, label].axis("off")
    fig.suptitle("Source photo / same source after Canny / independent unlabeled target samples", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "real-data-preprocessing.png", dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, result in results.items():
        xs = [row["epoch"] for row in result["history"]]
        axes[0].plot(xs, [row["valid"]["ce"] for row in result["history"]], marker="o", label=name)
        axes[1].plot(xs, [row["target"]["mean_entropy_nats"] for row in result["history"]], marker="o", label=name)
    axes[0].set(title="40 held-out source images", xlabel="Epoch (5 updates)", ylabel="Mean source CE")
    axes[1].set(title="64 unlabeled target images", xlabel="Epoch (5 updates)", ylabel="Mean prediction entropy (nats)")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "mini-training-curves.png", dpi=150)
    plt.close(fig)


def main():
    began = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(2021)
    random.seed(2021)
    np.random.seed(2021)
    manifest = json.loads(DATA.read_text(encoding="utf-8"))
    train_rows, valid_rows, target_rows, tensors, labels = mini_data(manifest)
    train_x, valid_x, target_x = tensors
    train_y, valid_y = labels
    models = new_models()
    initial = states_of(models)
    result = {"environment": {"torch": torch.__version__, "opencv": cv2.__version__,
                             "numpy": np.__version__, "device": "cpu", "threads": torch.get_num_threads()},
              "original_source": {"path": SOURCE.relative_to(ROOT).as_posix(), "model_cell": 11, "train_cell": 15},
              "data": {"manifest": DATA.relative_to(ROOT).as_posix(), "source_train": len(train_y),
                       "source_valid": len(valid_y), "target_unlabeled": len(target_x),
                       "train_ids": [row["id"] for row in train_rows], "valid_ids": [row["id"] for row in valid_rows],
                       "target_ids": [row["id"] for row in target_rows],
                       "train_class_counts": torch.bincount(train_y, minlength=10).tolist(),
                       "valid_class_counts": torch.bincount(valid_y, minlength=10).tolist(),
                       "source_valid_disjoint": set(row["path"] for row in train_rows).isdisjoint(row["path"] for row in valid_rows),
                       "mini_augmentation": False, "epochs_per_mode": 4, "updates_per_mode": 20,
                       "target_batch_policy": "reshuffle/cycle 64 targets to match 5 source batches per mini epoch",
                       "comparison": "same initial weights and source batch order; source_only has source BN batches; other two have same mixed BN batches"}}
    result["model_parameters"] = dict(zip(["F", "C", "D"], [sum(p.numel() for p in m.parameters()) for m in models]))
    for model in models:
        model.eval()
    with torch.no_grad():
        result["shapes"] = {"input": list(train_x[:4].shape), "feature": list(models[0](train_x[:4]).shape),
                            "class_logits": list(models[1](models[0](train_x[:4])).shape),
                            "domain_logits": list(models[2](models[0](train_x[:4])).shape),
                            "fixed_single_feature": list(models[0](train_x[:1]).shape)}
        original = OriginalFeatureExtractor().eval()
        original.load_state_dict(initial[0])
        one = original(train_x[:1])
        result["squeeze_batch1"] = {"original_feature": list(one.shape), "original_logits": list(models[1](one).shape)}
        try:
            models[1](one).argmax(dim=1)
        except IndexError as error:
            result["squeeze_batch1"]["argmax_error"] = str(error)
    result["batchnorm"] = batchnorm_examples()
    result["gradient_modes"] = gradient_mode_examples()
    result["grl"] = grl_example()
    result["arithmetic"] = arithmetic_examples()
    result["alternating_trace"] = original_loop_trace(initial, train_x[:4], train_y[:4], target_x[:4])
    torch.manual_seed(2021)
    augment = [image_tensor(target_rows[0], augment=True) for _ in range(8)]
    result["transform_repeat"] = {"target_id": target_rows[0]["id"],
                                  "random_transform_pair_max_abs": [float((augment[0] - x).abs().max()) for x in augment[1:]],
                                  "unique_random_inputs": len({x.numpy().tobytes() for x in augment}),
                                  "deterministic_repeat_max_abs": float((image_tensor(target_rows[0]) - image_tensor(target_rows[0])).abs().max())}
    test_image = np.zeros((32, 32), dtype=np.uint8)
    test_image[:, 16:] = 255
    gx = cv2.Sobel(test_image, cv2.CV_16S, 1, 0, ksize=3)
    result["canny_threshold"] = {"input_max": int(test_image.max()), "sobel_x_max": int(gx.max()),
                                 "edges_at_170_300": int(np.count_nonzero(cv2.Canny(test_image, 170, 300)))}
    result["mini"], final_models, final_opts, plans = train_mini(initial, train_x, train_y, valid_x, valid_y, target_x)
    sidx, tidx = plans[0][0]
    result["checkpoint"] = checkpoint_example(final_models, final_opts, train_x[sidx], train_y[sidx], target_x[tidx])
    best = torch.load(OUT / "dann_lambda_0.1-inference.pt", map_location="cpu", weights_only=True)
    predictor = new_models()
    predictor[0].load_state_dict(best["F"])
    predictor[1].load_state_dict(best["C"])
    predictions = classify(predictor, target_x, batch_size=7).argmax(1).tolist()
    ids = result["data"]["target_ids"]
    reversed_ids, reversed_predictions = ids[::-1], predictions[::-1]
    csv_path = OUT / "sample-target-predictions.csv"
    write_predictions(csv_path, reversed_ids, reversed_predictions, ids)
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    result["csv"] = {"path": csv_path.relative_to(ROOT).as_posix(), "rows": len(rows),
                     "header": list(rows[0]), "ids": [int(row["id"]) for row in rows],
                     "labels": [int(row["label"]) for row in rows], "input_order_reversed": True,
                     "output_matches_expected_ids": [int(row["id"]) for row in rows] == ids,
                     "labels_match_predictions": [int(row["label"]) for row in rows] == predictions}
    try:
        write_predictions(OUT / "invalid.csv", [ids[0], ids[0]], [1, 2], ids[:2])
    except ValueError as error:
        result["csv"]["duplicate_rejected"] = str(error)
    result["eval_restores_training_modes"] = [predictor[0].training, predictor[1].training]
    plots(train_rows, target_rows, result["mini"])
    result["figures"] = [(FIG / name).relative_to(ROOT).as_posix() for name in ["real-data-preprocessing.png", "mini-training-curves.png"]]
    result["elapsed_seconds"] = time.perf_counter() - began
    (OUT / "checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"phase": "complete", "elapsed_seconds": result["elapsed_seconds"],
                      "parameters": result["model_parameters"], "csv": len(rows)}), flush=True)


if __name__ == "__main__":
    main()
