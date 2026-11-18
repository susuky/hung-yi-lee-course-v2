"""ML2021 HW13: reproducible distillation on a small official Food11 sample."""
from __future__ import annotations

import ast
import copy
import csv
import io
import json
import math
import platform
import random
import re
import statistics
import time
from pathlib import Path
from typing import Any, Callable, List, Optional, Type, Union

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/network-compression-workshop"
FIG = ROOT / "assets/experiments/network-compression-workshop"
DATA_MANIFEST = ROOT / "sources/notes/catalog-network-compression-data-acquisition.json"
TEACHER_STATE = ROOT / "sources/data/ml2021-hw13/teacher_resnet18_recovered_state_dict.pt"


def resnet_definitions():
    path = ROOT / "sources/code/torchvision-v0.9.0-resnet.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wanted = {"conv3x3", "conv1x1", "BasicBlock", "Bottleneck", "ResNet"}
    scope = {"__name__": "hw13_resnet_source", "torch": torch, "Tensor": torch.Tensor,
             "nn": nn, "Type": Type, "Any": Any, "Callable": Callable,
             "Union": Union, "List": List, "Optional": Optional}
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
             and n.name in wanted]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope["ResNet"], scope["BasicBlock"]


def load_teacher():
    ResNet, BasicBlock = resnet_definitions()
    model = ResNet(BasicBlock, [2, 2, 2, 2], num_classes=11)
    model.load_state_dict(torch.load(TEACHER_STATE, map_location="cpu", weights_only=True),
                          strict=True)
    return model.eval().requires_grad_(False)


class StudentNet(nn.Module):
    """The unmodified architecture from official notebook cell 10."""
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2, 2, 0),
            nn.Conv2d(32, 64, 3), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2, 2, 0),
            nn.Conv2d(64, 100, 3), nn.BatchNorm2d(100), nn.ReLU(),
            nn.MaxPool2d(2, 2, 0), nn.AdaptiveAvgPool2d((1, 1)))
        self.fc = nn.Sequential(nn.Linear(100, 11))

    def forward(self, x):
        return self.fc(self.cnn(x).flatten(1))


def conv_bn_relu(cin, cout, kernel, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride=stride, padding=kernel // 2,
                  groups=groups, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU())


class DepthwisePointwise(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.depthwise = conv_bn_relu(cin, cin, 3, stride, groups=cin)
        self.pointwise = conv_bn_relu(cin, cout, 1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class CompactStudent(nn.Module):
    """A 62,219-parameter DW/PW example; no pretrained weights."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn_relu(3, 32, 3, stride=2),
            DepthwisePointwise(32, 64, stride=2),
            DepthwisePointwise(64, 96, stride=2),
            DepthwisePointwise(96, 160, stride=2),
            DepthwisePointwise(160, 192),
            nn.AdaptiveAvgPool2d(1))
        self.fc = nn.Linear(192, 11)

    def forward(self, x):
        return self.fc(self.features(x).flatten(1))


def transform_image(image, augment=False):
    image = image.convert("RGB").resize((142, 142), Image.Resampling.BILINEAR)
    if augment:
        if torch.rand(()).item() < 0.5:
            image = ImageOps.mirror(image)
        angle = float(torch.empty(()).uniform_(-15, 15))
        image = image.rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0)
        top, left = [int(v) for v in torch.randint(0, 15, (2,))]
    else:
        top = left = 7
    image = image.crop((left, top, left + 128, top + 128))
    return torch.from_numpy(np.array(image, dtype=np.float32).transpose(2, 0, 1).copy()) / 255


class FoodDataset(Dataset):
    def __init__(self, rows, augment=False):
        self.rows = copy.deepcopy(rows)
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(ROOT / row["path"]) as image:
            x = transform_image(image, self.augment)
        label = row["label"] if row["label"] is not None else -1
        return x, int(label), row["member"]


def distillation_loss(student_logits, labels, teacher_logits, alpha=0.5, temperature=4.0):
    if not 0 <= alpha <= 1 or temperature <= 0:
        raise ValueError("Require 0 <= alpha <= 1 and temperature > 0")
    teacher_logits = teacher_logits.detach()
    hard = F.cross_entropy(student_logits, labels)
    soft = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=-1),
        F.softmax(teacher_logits / temperature, dim=-1),
        reduction="batchmean") * temperature ** 2
    return (1 - alpha) * hard + alpha * soft, hard, soft


@torch.no_grad()
def collect_logits(model, images, batch_size=11):
    mode = model.training
    model.eval()
    try:
        return torch.cat([model(x) for x in images.split(batch_size)]).detach()
    finally:
        model.train(mode)


@torch.no_grad()
def make_pseudo_rows(teacher, rows, threshold=0.0, batch_size=11):
    """Stable, unaugmented labeling pass; records keep their own image identity."""
    mode = teacher.training
    teacher.eval()
    loader = DataLoader(FoodDataset(rows), batch_size=batch_size, shuffle=False)
    by_member = {}
    try:
        for images, _, members in loader:
            confidence, labels = teacher(images).softmax(-1).max(-1)
            for member, label, conf in zip(members, labels.tolist(), confidence.tolist()):
                by_member[member] = (label, conf)
    finally:
        teacher.train(mode)
    result = []
    for original in rows:
        label, confidence = by_member[original["member"]]
        if confidence >= threshold:
            row = copy.deepcopy(original)
            row.update(label=label, pseudo_confidence=confidence, label_source="teacher")
            result.append(row)
    return result


@torch.no_grad()
def evaluate(model, images, labels, teacher_logits=None, batch_size=11):
    mode = model.training
    model.eval()
    seen, correct, ce_sum, agreement, soft_sum = 0, 0, 0.0, 0, 0.0
    try:
        for start in range(0, len(images), batch_size):
            x, y = images[start:start + batch_size], labels[start:start + batch_size]
            logits = model(x)
            n = len(y)
            seen += n
            correct += int((logits.argmax(-1) == y).sum())
            ce_sum += float(F.cross_entropy(logits, y, reduction="sum"))
            if teacher_logits is not None:
                t = teacher_logits[start:start + n]
                agreement += int((logits.argmax(-1) == t.argmax(-1)).sum())
                soft_sum += float(distillation_loss(logits, y, t)[2]) * n
    finally:
        model.train(mode)
    return {"samples": seen, "correct": correct, "accuracy": correct / seen,
            "ce": ce_sum / seen, "teacher_agreement": agreement / seen,
            "soft_T4": soft_sum / seen}


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def model_cost(model, image):
    rows, hooks = [], []
    mode = model.training
    model.eval()
    def record(name, module):
        def hook(_, inputs, output):
            macs = 0
            if isinstance(module, nn.Conv2d):
                macs = output.numel() * (module.in_channels // module.groups) \
                    * math.prod(module.kernel_size)
            elif isinstance(module, nn.Linear):
                macs = output.numel() * module.in_features
            rows.append({"layer": name, "type": type(module).__name__,
                         "input": list(inputs[0].shape), "output": list(output.shape),
                         "parameters": sum(p.numel() for p in module.parameters(recurse=False)),
                         "macs": int(macs), "output_elements": output.numel()})
        return hook
    try:
        for name, module in model.named_modules():
            if name and not list(module.children()):
                hooks.append(module.register_forward_hook(record(name, module)))
        output = model(image)
    finally:
        for hook in hooks:
            hook.remove()
        model.train(mode)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return {"parameters": count_parameters(model),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
            "buffer_bytes": sum(b.numel() * b.element_size() for b in model.buffers()),
            "state_dict_file_bytes": len(buf.getvalue()),
            "macs": sum(r["macs"] for r in rows),
            "output_shape": list(output.shape), "layers": rows,
            "mac_scope": "Conv2d and Linear multiply-accumulate; batch=1; excludes bias, BN, activation and pooling"}


@torch.no_grad()
def measure_latency(model, image, repeats=12):
    mode = model.training
    model.eval()
    try:
        for _ in range(3):
            model(image)
        values = []
        for _ in range(repeats):
            start = time.perf_counter()
            model(image)
            values.append((time.perf_counter() - start) * 1000)
    finally:
        model.train(mode)
    return {"device": str(image.device), "dtype": str(image.dtype), "batch": len(image),
            "threads": torch.get_num_threads(), "warmup": 3, "repeats": repeats,
            "milliseconds": values, "median_ms": statistics.median(values)}


def write_predictions(path, pairs, expected_ids):
    ids = [str(i) for i, _ in pairs]
    expected = [str(i) for i in expected_ids]
    if len(set(ids)) != len(ids) or len(set(expected)) != len(expected):
        raise ValueError("duplicate Id")
    if set(ids) != set(expected):
        raise ValueError("Id set mismatch")
    by_id = {str(i): int(pred) for i, pred in pairs}
    if any(not 0 <= pred < 11 for pred in by_id.values()):
        raise ValueError("Category outside 0..10")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Id", "Category"])
        writer.writerows((i, by_id[i]) for i in expected)
    return path


def toy_checks(check):
    student = torch.tensor([[2., 0., -1.], [0., 1., 2.]], dtype=torch.float64)
    teacher = torch.tensor([[4., 1., 0.], [1., 2., 0.]], dtype=torch.float64)
    labels = torch.tensor([0, 2])
    rows = []
    for temperature in (1., 2., 4., 16.):
        z = student.clone().requires_grad_(True)
        total, hard, soft = distillation_loss(z, labels, teacher, .5, temperature)
        grad = torch.autograd.grad(total, z)[0]
        q = (z.detach() / temperature).softmax(-1)
        p = (teacher / temperature).softmax(-1)
        expected = .5 * (z.detach().softmax(-1) - F.one_hot(labels, 3)) / 2 \
            + .5 * temperature * (q - p) / 2
        error = (grad - expected).abs().max().item()
        check("KD analytic gradient T=" + str(temperature), error < 1e-12)
        rows.append({"T": temperature, "student_probability": q.tolist(),
                     "teacher_probability": p.tolist(), "hard_ce": hard.item(),
                     "T2_KL": soft.item(), "total": total.item(),
                     "gradient": grad.tolist(), "gradient_max_error": error})
    z = student.clone().requires_grad_(True)
    lp, p = (z / 4).log_softmax(-1), (teacher / 4).softmax(-1)
    kl = F.kl_div(lp, p, reduction="batchmean")
    element_mean = (p * (p.log() - lp)).mean()
    reverse = F.kl_div((teacher / 4).log_softmax(-1), (z / 4).softmax(-1),
                       reduction="batchmean")
    check("three-class batchmean/element-mean", abs(kl.item() / element_mean.item() - 3) < 1e-12)
    z11 = torch.arange(22, dtype=torch.float64).reshape(2, 11) / 7
    p11 = z11.flip(-1).softmax(-1)
    lp11 = z11.log_softmax(-1)
    point11 = p11 * (p11.log() - lp11)
    check("eleven-class reduction ratio", abs(float(point11.sum() / 2 / point11.mean()) - 11) < 1e-12)
    high_t = 10000.
    high_soft = distillation_loss(student, labels, teacher, 1., high_t)[2]
    centered = (student - student.mean(-1, keepdim=True)) - (teacher - teacher.mean(-1, keepdim=True))
    mse_limit = centered.square().sum(-1).mean() / (2 * 3)
    check("high-temperature centered-logit limit", abs(float(high_soft - mse_limit)) < 1e-4)
    half = F.cross_entropy(z, labels) * .5
    half_grad = torch.autograd.grad(half, z)[0]
    full_z = student.clone().requires_grad_(True)
    full_grad = torch.autograd.grad(F.cross_entropy(full_z, labels), full_z)[0]
    check("starter gradient is half CE", torch.allclose(half_grad, full_grad * .5))
    toy = {"logits_student": student.tolist(), "logits_teacher": teacher.tolist(),
           "labels": labels.tolist(), "temperatures": rows,
           "KL_batchmean_T4": kl.item(), "KL_element_mean_T4": element_mean.item(),
           "KL_reverse_T4": reverse.item(), "11class_ratio": float(point11.sum() / 2 / point11.mean()),
           "high_T": high_t, "high_T2_KL": high_soft.item(), "centered_MSE_limit": mse_limit.item(),
           "starter_half_CE": half.item(), "full_CE": half.item() * 2,
           "starter_gradient": half_grad.tolist()}

    torch.manual_seed(17)
    dw = nn.Conv2d(3, 3, 3, padding=1, groups=3, bias=False).double()
    pw = nn.Conv2d(3, 5, 1, bias=False).double()
    x = torch.randn(2, 3, 7, 7, dtype=torch.float64)
    effective = pw.weight[:, :, 0, 0, None, None] * dw.weight[:, 0, :, :][None, :, :, :]
    difference = (pw(dw(x)) - F.conv2d(x, effective, padding=1)).abs().max().item()
    check("DW/PW composition into constrained dense kernel", difference < 1e-12)
    ranks = [int(torch.linalg.matrix_rank(effective[:, i].flatten(1))) for i in range(3)]
    check("effective per-input spatial rank equals one", ranks == [1, 1, 1])
    dense = nn.Conv2d(32, 64, 3, bias=False)
    pair = nn.Sequential(nn.Conv2d(32, 32, 3, groups=32, bias=False),
                         nn.Conv2d(32, 64, 1, bias=False))
    check("dense count 18432", count_parameters(dense) == 18432)
    check("DW/PW count 2336", count_parameters(pair) == 2336)
    grouped = nn.Conv2d(12, 6, 3, groups=3, bias=False)
    check("grouped count 216", count_parameters(grouped) == 216)
    invalid = ""
    try:
        nn.Conv2d(12, 6, 3, groups=4)
    except ValueError as exc:
        invalid = str(exc)
    check("invalid group division rejected", bool(invalid))
    before = count_parameters(dense)
    dense.requires_grad_(False)
    frozen = count_parameters(dense)
    with torch.no_grad():
        dense.weight[:32].zero_()
    zeroed = count_parameters(dense)
    check("frozen and zeroed dense parameter counts preserved", before == frozen == zeroed)
    convolution = {"dense_32_64_k3": before, "dwpw_32_64_k3": count_parameters(pair),
                   "ratio": before / count_parameters(pair), "group_12_6_g3_k3": count_parameters(grouped),
                   "dense_12_6_k3": 12 * 6 * 9, "invalid_groups_error": invalid,
                   "composition_max_error": difference, "effective_per_input_ranks": ranks,
                   "frozen_parameters": frozen, "zeroed_parameters": zeroed,
                   "remaining_nonzero": int(torch.count_nonzero(dense.weight))}

    bn = nn.BatchNorm2d(3).requires_grad_(False)
    with torch.no_grad():
        bn(torch.ones(2, 3, 4, 4))
    train_count, running = int(bn.num_batches_tracked), bn.running_mean.tolist()
    bn.eval()
    with torch.no_grad():
        bn(torch.ones(2, 3, 4, 4) * 5)
    check("no_grad frozen BN still updates in train", train_count == 1)
    check("eval freezes BN running statistics", int(bn.num_batches_tracked) == 1 and bn.running_mean.tolist() == running)
    weighted = (640 * 1 + 20 * 10) / 660
    batch_mean = (10 * 1 + 10) / 11
    averages = {"batch_sizes": [64] * 10 + [20], "batch_losses": [1.] * 10 + [10.],
                "image_mean": weighted, "batch_mean": batch_mean,
                "BN_train_count": train_count, "BN_eval_count": int(bn.num_batches_tracked),
                "BN_running_mean": running}
    return {"distillation": toy, "convolution": convolution, "averages_and_BN": averages}


def train_arm(name, initial, images, labels, teacher_logits, valid_x, valid_y,
              valid_t, orders, alpha, architecture, train_members=None):
    model = architecture()
    model.load_state_dict(copy.deepcopy(initial))
    optimizer = torch.optim.Adam(model.parameters(), lr=.0003, weight_decay=1e-5)
    best_ce, best, records, update = math.inf, None, [], 0
    start_time = time.perf_counter()
    for epoch, order in enumerate(orders, 1):
        model.train()
        sum_loss, sum_ce, sum_soft, correct, seen = 0., 0., 0., 0, 0
        for indices in order.split(11):
            x, y, t = images[indices], labels[indices], teacher_logits[indices]
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss, hard, soft = distillation_loss(logits, y, t, alpha=alpha, temperature=4.)
            loss.backward()
            grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 10.))
            optimizer.step()
            n = len(indices)
            seen += n
            correct += int((logits.detach().argmax(-1) == y).sum())
            sum_loss += float(loss.detach()) * n
            sum_ce += float(hard.detach()) * n
            sum_soft += float(soft.detach()) * n
            update += 1
        valid = evaluate(model, valid_x, valid_y, valid_t, batch_size=10)
        record = {"epoch": epoch, "updates": update, "seen": seen,
                  "train_loss": sum_loss / seen, "train_ce": sum_ce / seen,
                  "train_soft_T4": sum_soft / seen, "train_accuracy": correct / seen,
                  "last_grad_norm": grad_norm, "valid": valid}
        records.append(record)
        if valid["ce"] < best_ce:
            best_ce = valid["ce"]
            best = {"model": copy.deepcopy(model.state_dict()),
                    "optimizer": copy.deepcopy(optimizer.state_dict()),
                    "epoch": epoch, "updates": update, "alpha": alpha, "temperature": 4.,
                    "architecture": architecture.__name__,
                    "class_to_idx": {f"{i:02}": i for i in range(11)},
                    "transform": "RGB; bilinear142x142; center128; float32/255",
                    "teacher_source": "public archive ResNet18",
                    "teacher_state_path": TEACHER_STATE.relative_to(ROOT).as_posix(),
                    "train_members": list(train_members or []), "torch_rng": torch.get_rng_state()}
        print(json.dumps({"arm": name, **record}), flush=True)
    assert best is not None
    destination = OUT / f"{name}-best.pt"
    torch.save(best, destination)
    model.load_state_dict(best["model"])
    selected = evaluate(model, valid_x, valid_y, valid_t, batch_size=10)
    return model, {"name": name, "alpha": alpha, "T": 4., "epochs": len(orders),
                   "updates": update, "samples_per_epoch": len(images), "augmentation": False,
                   "wall_seconds": time.perf_counter() - start_time,
                   "selected_epoch": best["epoch"], "selected_by": "minimum validation CE",
                   "selected_valid": selected, "checkpoint": destination.relative_to(ROOT).as_posix(),
                   "records": records}


def read_original_notebook(check, initial, image):
    notebook = json.loads((ROOT / "sources/code/ml2021-hw13.ipynb").read_text(encoding="utf-8"))
    cells = notebook["cells"]
    scope = {"nn": nn, "torch": torch, "F": F}
    class_tree = ast.parse("".join(cells[10]["source"]))
    class_node = next(n for n in class_tree.body if isinstance(n, ast.ClassDef) and n.name == "StudentNet")
    exec(compile(ast.Module(body=[class_node], type_ignores=[]), "<official cell 10>", "exec"), scope)
    original = scope["StudentNet"]().eval()
    original.load_state_dict(initial)
    ours = StudentNet().eval()
    ours.load_state_dict(initial)
    with torch.no_grad():
        difference = float((original(image) - ours(image)).abs().max())
    check("official StudentNet copied exactly", difference == 0.)
    exec(compile("".join(cells[14]["source"]), "<official cell 14>", "exec"), scope)
    logits = torch.tensor([[2., 0., -1.]], requires_grad=True)
    labels = torch.tensor([0])
    first = scope["loss_fn_kd"](logits, labels, torch.tensor([[4., 1., 0.]]))
    second = scope["loss_fn_kd"](logits, labels, torch.tensor([[-4., -1., 0.]]))
    check("original KD stub ignores teacher logits", first.item() == second.item())
    check("original KD stub equals half CE", first.item() == .5 * F.cross_entropy(logits, labels).item())
    markdown = "".join(cells[9]["source"])
    snippet = markdown[markdown.index("def dwpw_conv"):].split(chr(96) * 3)[0]
    broken_scope = {"nn": nn}
    exec(compile(snippet, "<official cell 9 markdown>", "exec"), broken_scope)
    error = ""
    try:
        broken_scope["dwpw_conv"](3, 5, 3, 1, 1)
    except NameError as exc:
        error = str(exc)
    check("markdown helper kernels typo reproduced", "kernels" in error)
    fixed_scope = {"nn": nn}
    exec(compile(snippet.replace("kernels", "kernel_size"), "<corrected markdown helper>", "exec"), fixed_scope)
    fixed_shape = list(fixed_scope["dwpw_conv"](3, 5, 3, 1, 1)(torch.ones(2, 3, 7, 7)).shape)
    check("corrected markdown helper shape", fixed_shape == [2, 5, 7, 7])
    streams = []
    for output in cells[20].get("outputs", []):
        value = output.get("text", "")
        streams.append("".join(value) if isinstance(value, list) else value)
    pattern = r"\[\s*(Train|Valid)\s*\|\s*(\d+)/080\s*\]\s*loss\s*=\s*([0-9.]+),\s*acc\s*=\s*([0-9.]+)"
    history = [{"split": split.lower(), "epoch": int(epoch), "loss": float(loss), "accuracy": float(acc)}
               for split, epoch, loss, acc in re.findall(pattern, "\n".join(streams))]
    valid = [r for r in history if r["split"] == "valid"]
    check("all 80 saved train and valid outputs parsed", len(history) == 160 and len(valid) == 80)
    return {"notebook": "sources/code/ml2021-hw13.ipynb", "cells": [9, 10, 14, 20],
            "student_forward_max_difference": difference, "stub_loss": first.item(),
            "stub_changed_teacher_loss": second.item(), "markdown_helper_error": error,
            "corrected_helper_output_shape": fixed_shape,
            "saved_output_history": history, "best_saved_valid_accuracy": max(valid, key=lambda r: r["accuracy"]),
            "minimum_saved_valid_loss": min(valid, key=lambda r: r["loss"]), "last_saved_valid": valid[-1]}


def make_plots(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"starter-hard": "#285a87", "starter-KD": "#d37e25", "compact-KD": "#378b75"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for arm in result["training"]:
        x = [r["epoch"] for r in arm["records"]]
        axes[0].plot(x, [r["valid"]["ce"] for r in arm["records"]], "o-", label=arm["name"], color=colors[arm["name"]])
        axes[1].plot(x, [r["valid"]["correct"] for r in arm["records"]], "o-", label=arm["name"], color=colors[arm["name"]])
    axes[0].set(xlabel="Epoch (6 updates each)", ylabel="Validation cross-entropy", xticks=[1, 2, 3, 4])
    axes[1].axhline(result["teacher"]["valid"]["correct"], color="#555555", linestyle="--",
                    label="Recovered teacher")
    axes[1].set(xlabel="Epoch (6 updates each)", ylabel="Correct images / 33", xticks=[1, 2, 3, 4], ylim=(0, 35))
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Official Food11 sample: 66 training / 33 validation; fixed center crops")
    fig.savefig(FIG / "mini-training.png", dpi=150)
    plt.close(fig)
    names = ["teacher", "starter", "compact"]
    labels = ["Recovered\nResNet18", "Original\nstudent", "DW/PW\nstudent"]
    metrics = [("parameters", "Parameters"), ("macs", "Conv + Linear MACs, batch=1"),
               ("median_ms", "CPU forward median (ms), batch=1")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True)
    for ax, (metric, title) in zip(axes, metrics):
        values = [result["costs"][name][metric] if metric != "median_ms" else
                  result["latency"][name][metric] for name in names]
        ax.bar(labels, values, color=["#777777", "#285a87", "#378b75"])
        ax.set_yscale("log")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=.2)
        for i, value in enumerate(values):
            ax.text(i, value * 1.12, f"{value:,.0f}" if metric != "median_ms" else f"{value:.2f}",
                    ha="center", fontsize=9)
        ax.set_ylim(top=max(values) * 2)
    fig.suptitle("128 x 128 RGB, float32, CPU with 2 threads; timings exclude data loading")
    fig.savefig(FIG / "model-costs.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for split, color in [("train", "#285a87"), ("valid", "#d37e25")]:
        rows = [r for r in result["original_notebook"]["saved_output_history"] if r["split"] == split]
        axes[0].plot([r["epoch"] for r in rows], [r["loss"] for r in rows], label=split, color=color)
        axes[1].plot([r["epoch"] for r in rows], [r["accuracy"] for r in rows], label=split, color=color)
    axes[0].set(xlabel="Epoch", ylabel="Saved loss (original reduction)")
    axes[1].set(xlabel="Epoch", ylabel="Saved accuracy")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle("Archived notebook output: 80 epochs; independent of this lesson's new small run")
    fig.savefig(FIG / "official-saved-history.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(202113)
    random.seed(202113)
    np.random.seed(202113)
    started = time.perf_counter()
    checks = []
    def check(name, condition):
        checks.append({"name": name, "passed": bool(condition)})
        if not condition:
            raise AssertionError(name)
    result = {"environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                             "numpy": np.__version__, "platform": platform.platform(),
                             "processor": platform.processor(), "device": "cpu", "dtype": "float32",
                             "threads": torch.get_num_threads(), "seed": 202113},
              "toy": toy_checks(check)}
    manifest = json.loads(DATA_MANIFEST.read_text(encoding="utf-8"))
    rows = {s: [r for r in manifest["images"] if r["split"] == s]
            for s in ("train", "valid", "unlabeled", "test")}
    tensors, labels, members = {}, {}, {}
    for split in rows:
        x, y, names = next(iter(DataLoader(FoodDataset(rows[split]), batch_size=len(rows[split]))))
        tensors[split], labels[split], members[split] = x, y, list(names)
        check(split + " input shape", list(x.shape) == [len(rows[split]), 3, 128, 128])
        check(split + " no duplicate image identity", len(set(names)) == len(names))
    check("training and validation identities disjoint", not set(members["train"]) & set(members["valid"]))
    check("training class coverage 6 each", torch.bincount(labels["train"], minlength=11).tolist() == [6] * 11)
    check("validation class coverage 3 each", torch.bincount(labels["valid"], minlength=11).tolist() == [3] * 11)
    result["data"] = {"manifest": DATA_MANIFEST.relative_to(ROOT).as_posix(), "counts": manifest["counts"],
                      "class_to_idx": manifest["class_to_idx"], "members": members,
                      "shape": {s: list(x.shape) for s, x in tensors.items()},
                      "transform": "RGB; bilinear resize142; center crop128; float32/255; no ImageNet Normalize",
                      "fixed_inputs": True, "augmentation": False}
    teacher = load_teacher()
    teacher_before = copy.deepcopy(teacher.state_dict())
    check("teacher has 11182155 parameters", count_parameters(teacher) == 11182155)
    teacher_logits = {s: collect_logits(teacher, tensors[s]) for s in ("train", "valid", "unlabeled")}
    teacher_valid = evaluate(teacher, tensors["valid"], labels["valid"])
    result["teacher"] = {"name": "Recovered archive ResNet18", "state_dict": TEACHER_STATE.relative_to(ROOT).as_posix(),
                         "parameters": count_parameters(teacher), "training": teacher.training,
                         "requires_grad": any(p.requires_grad for p in teacher.parameters()), "valid": teacher_valid,
                         "valid_predictions": teacher_logits["valid"].argmax(-1).tolist(),
                         "valid_labels": labels["valid"].tolist(),
                         "logits_cached_for_fixed_inputs": True}
    original_unlabeled = copy.deepcopy(rows["unlabeled"])
    pseudo = make_pseudo_rows(teacher, rows["unlabeled"])
    selected = make_pseudo_rows(teacher, rows["unlabeled"], threshold=.8)
    check("all-label pseudo pass retains 11 identities", [r["member"] for r in pseudo] == members["unlabeled"])
    check("pseudo labels match cached same-view teacher", [r["label"] for r in pseudo] == teacher_logits["unlabeled"].argmax(-1).tolist())
    check("pseudo labeling leaves original unlabeled rows intact", rows["unlabeled"] == original_unlabeled)
    result["pseudo"] = {"rows": [{"member": r["member"], "label": r["label"],
                                  "confidence": r["pseudo_confidence"]} for r in pseudo],
                        "threshold_0_count": len(pseudo), "threshold_0_8_count": len(selected),
                        "used_in_main_training": False}
    torch.manual_seed(202113)
    initial = copy.deepcopy(StudentNet().state_dict())
    result["original_notebook"] = read_original_notebook(check, initial, tensors["train"][:1])
    torch.manual_seed(202113)
    compact_initial = copy.deepcopy(CompactStudent().state_dict())
    generator = torch.Generator().manual_seed(1302021)
    orders = [torch.randperm(66, generator=generator) for _ in range(4)]
    models, training = {}, []
    for name, state, alpha, architecture in [
        ("starter-hard", initial, 0., StudentNet),
        ("starter-KD", initial, .5, StudentNet),
        ("compact-KD", compact_initial, .5, CompactStudent)]:
        model, report = train_arm(name, state, tensors["train"], labels["train"], teacher_logits["train"],
                                  tensors["valid"], labels["valid"], teacher_logits["valid"],
                                  orders, alpha, architecture, train_members=members["train"])
        models[name] = model
        training.append(report)
        check(name + " exactly 24 updates", report["updates"] == 24)
        check(name + " complete sample validation", report["selected_valid"]["samples"] == 33)
    result["training"] = training
    result["training_comparison"] = {"orders": [x.tolist() for x in orders], "batch_size": 11,
                                     "optimizer": "Adam", "lr": .0003, "weight_decay": 1e-5, "clip_norm": 10.,
                                     "teacher_pass": "cached once on identical fixed center crop",
                                     "starter_hard_and_KD_initial_state_equal": True,
                                     "selected_by": "minimum validation CE", "epochs": 4, "updates_each": 24}
    cost_models = {"teacher": teacher, "starter": models["starter-KD"], "compact": models["compact-KD"]}
    result["costs"] = {name: model_cost(model, tensors["valid"][:1]) for name, model in cost_models.items()}
    result["latency"] = {name: measure_latency(model, tensors["valid"][:1]) for name, model in cost_models.items()}
    check("original student parameters 87907", result["costs"]["starter"]["parameters"] == 87907)
    check("compact student parameters 62219", result["costs"]["compact"]["parameters"] == 62219)
    check("both students meet 100000 limit", all(result["costs"][s]["parameters"] <= 100000 for s in ["starter", "compact"]))
    check("teacher state including BN unchanged", all(torch.equal(v, teacher.state_dict()[k]) for k, v in teacher_before.items()))
    check("teacher gradients remain absent", all(p.grad is None for p in teacher.parameters()))
    batch_a = evaluate(models["starter-KD"], tensors["valid"], labels["valid"], teacher_logits["valid"], batch_size=11)
    batch_b = evaluate(models["starter-KD"], tensors["valid"], labels["valid"], teacher_logits["valid"], batch_size=10)
    check("sample-weighted validation stable across batches", abs(batch_a["ce"] - batch_b["ce"]) < 2e-6 and batch_a["correct"] == batch_b["correct"])
    result["validation_batch_comparison"] = {"batch11": batch_a, "batch10": batch_b,
                                             "ce_difference": abs(batch_a["ce"] - batch_b["ce"])}
    checkpoint = torch.load(ROOT / training[2]["checkpoint"], map_location="cpu", weights_only=True)
    restored = CompactStudent().eval()
    restored.load_state_dict(checkpoint["model"])
    difference = float((collect_logits(restored, tensors["valid"]) - collect_logits(models["compact-KD"], tensors["valid"])).abs().max())
    check("checkpoint model reload logits exact", difference == 0.)
    test_logits = collect_logits(restored, tensors["test"])
    test_ids = [str(int(Path(member).stem)) for member in members["test"]]
    pairs = list(zip(test_ids, test_logits.argmax(-1).tolist()))
    csv_path = write_predictions(OUT / "small-test-predictions.csv", list(reversed(pairs)), test_ids)
    with csv_path.open(encoding="utf-8", newline="") as f:
        saved_csv = list(csv.DictReader(f))
    check("test CSV follows original image Id order", [r["Id"] for r in saved_csv] == test_ids)
    check("test CSV predictions remain paired", [int(r["Category"]) for r in saved_csv] == [p for _, p in pairs])
    failures = {}
    for name, bad in [("duplicate", pairs + pairs[:1]), ("missing", pairs[:-1]),
                      ("invalid_category", [(i, 11) if k == 0 else (i, p) for k, (i, p) in enumerate(pairs)])]:
        try:
            write_predictions(OUT / "should-not-exist.csv", bad, test_ids)
        except ValueError as exc:
            failures[name] = str(exc)
    check("CSV duplicate missing and invalid categories rejected", len(failures) == 3)
    result["checkpoint_and_prediction"] = {"reload_max_difference": difference, "checkpoint_epoch": checkpoint["epoch"],
                                           "csv": csv_path.relative_to(ROOT).as_posix(), "rows": saved_csv,
                                           "rejected": failures, "test_ids_from": "integer value of original ZIP image filename",
                                           "class_to_idx": checkpoint["class_to_idx"]}
    result["parameter_budget"] = {"cap": 100000, "two_original_students": 87907 * 2,
                                  "frozen_weights_counted": True, "zero_dense_weights_counted": True}
    result["checks"] = checks
    result["elapsed_seconds"] = time.perf_counter() - started
    make_plots(result)
    result["figures"] = [(FIG / name).relative_to(ROOT).as_posix() for name in
                         ["mini-training.png", "model-costs.png", "official-saved-history.png"]]
    (OUT / "checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"complete": True, "checks": len(checks), "all_passed": all(c["passed"] for c in checks),
                      "teacher_valid": teacher_valid, "training": [{"name": r["name"], "selected_epoch": r["selected_epoch"],
                      "valid": r["selected_valid"]} for r in training],
                      "costs": {k: {"parameters": v["parameters"], "macs": v["macs"]} for k, v in result["costs"].items()},
                      "median_ms": {k: v["median_ms"] for k, v in result["latency"].items()},
                      "output": (OUT / "checks.json").relative_to(ROOT).as_posix()}), flush=True)


if __name__ == "__main__":
    main()
