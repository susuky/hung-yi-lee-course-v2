"""ML2021 HW2 小實驗：429 維輸入、分類迴圈與 Hessian 判讀。
在專案根目錄執行：
.qa\\torch-env\\Scripts\\python.exe experiments/phoneme_classification_workshop.py --threads 2
"""
from __future__ import annotations
import argparse
import copy
import csv
import io
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/phoneme-classification-workshop"


def source_cell(part, index):
    path = ROOT / f"sources/code/ml2021-hw02-{part}.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return "".join(notebook["cells"][index]["source"])


def source_classifier():
    namespace = {"torch": torch, "nn": nn}
    exec(compile(source_cell(1, 17), "HW02-1.ipynb cell 17", "exec"), namespace)
    return namespace["Classifier"]()


class FrameDataset(Dataset):
    """保留原陣列與起訖列；每次只複製一列，適合搭配 np.load(mmap_mode='r')。"""

    def __init__(self, x, y=None, start=0, stop=None):
        self.x = x
        self.y = y
        self.start = int(start)
        self.stop = len(x) if stop is None else int(stop)
        if x.ndim != 2 or x.shape[1] != 429:
            raise ValueError("每列輸入應有 11×39=429 個特徵")
        if y is not None and (y.ndim != 1 or len(y) != len(x)):
            raise ValueError("標籤長度須與特徵列數一致")
        if not 0 <= self.start <= self.stop <= len(x):
            raise ValueError("資料範圍超出原陣列")

    def __len__(self):
        return self.stop - self.start

    def __getitem__(self, index):
        row = self.start + int(index)
        features = torch.from_numpy(np.array(self.x[row], dtype=np.float32, copy=True))
        if self.y is None:
            return features
        value = self.y[row]
        label = int(value)
        if value != label or not 0 <= label < 39:
            raise ValueError("分類標籤應為 0–38 的整數")
        return features, torch.tensor(label, dtype=torch.long)


def train_one_epoch(model, loader, optimizer, device="cpu"):
    model.train()
    loss_sum, correct, seen, steps = 0.0, 0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()
        size = len(y)
        loss_sum += loss.item() * size
        correct += (logits.argmax(dim=1) == y).sum().item()
        seen += size
        steps += 1
    return {"loss": loss_sum / seen, "accuracy": correct / seen, "samples": seen, "steps": steps}


@torch.no_grad()
def evaluate(model, loader, device="cpu"):
    model.eval()
    loss_sum, correct, seen = 0.0, 0, 0
    batch_sizes = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(dim=1) == y).sum().item()
        seen += len(y)
        batch_sizes.append(len(y))
    return {"loss": loss_sum / seen, "accuracy": correct / seen, "samples": seen, "batch_sizes": batch_sizes}


@torch.no_grad()
def predict(model, loader, device="cpu"):
    model.eval()
    result = []
    for x in loader:
        logits = model(x.to(device))
        result.extend(logits.argmax(dim=1).cpu().tolist())
    return result


def write_predictions(path, predictions, expected_rows):
    if len(predictions) != expected_rows:
        raise ValueError("預測數量與測試資料列數不同")
    values = []
    for value in predictions:
        label = int(value)
        if value != label or not 0 <= label < 39:
            raise ValueError("Class 必須是 0–38 的整數")
        values.append(label)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Id", "Class"])
        writer.writerows(enumerate(values))


def assignment_rule(gradient_stat, minimum_ratio):
    """2021 作業的三分判讀規則。"""
    if gradient_stat >= 1e-3:
        return "none of the above"
    if minimum_ratio > 0.5:
        return "local minima like"
    return "saddle point"


def output_jacobian_blocks(model, x):
    """依 HW02-2 原碼取各 Linear weight 的 output Jacobian 外積和。"""
    weights = [(name, parameter) for name, parameter in model.named_parameters() if name.endswith(".weight")]
    output = model(x).reshape(-1)
    rows = [[] for _ in weights]
    for index, scalar in enumerate(output):
        grads = torch.autograd.grad(scalar, [p for _, p in weights], retain_graph=index + 1 < output.numel())
        for bucket, grad in zip(rows, grads):
            bucket.append(grad.reshape(-1))
    records = []
    for (name, _), bucket in zip(weights, rows):
        jacobian = torch.stack(bucket)
        block = jacobian.T @ jacobian
        eigenvalues = torch.linalg.eigvalsh(block)
        tolerance = float(torch.finfo(block.dtype).eps * block.shape[0] * eigenvalues.abs().max())
        records.append({
            "parameter": name,
            "jacobian_shape": list(jacobian.shape),
            "block_shape": list(block.shape),
            "strict_positive": int((eigenvalues > 0).sum()),
            "strict_positive_ratio": float((eigenvalues > 0).double().mean()),
            "tolerance": tolerance,
            "positive_above_tolerance": int((eigenvalues > tolerance).sum()),
            "negative_below_tolerance": int((eigenvalues < -tolerance).sum()),
            "near_zero": int((eigenvalues.abs() <= tolerance).sum()),
            "jacobian_rank": int(torch.linalg.matrix_rank(jacobian)),
            "minimum_eigenvalue": float(eigenvalues.min()),
            "maximum_eigenvalue": float(eigenvalues.max()),
            "eigenvalues": eigenvalues.detach().cpu().tolist(),
        })
    return records


def hessian_checks():
    v = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    def loss(w):
        return (w[0] * w[1] - 1) ** 2
    def residual(w):
        return w[0] * w[1] - 1
    gradient = torch.autograd.functional.jacobian(loss, v)
    exact = torch.autograd.functional.hessian(loss, v)
    j = torch.autograd.functional.jacobian(residual, v).reshape(1, 2)
    gn = 2 * j.T @ j
    assert torch.equal(exact, torch.tensor([[0.0, -2.0], [-2.0, 0.0]], dtype=torch.float64))
    assert torch.equal(gn, torch.zeros_like(gn))
    valley = torch.autograd.functional.hessian(lambda w: w[0] ** 2, v)
    valley_eig = torch.linalg.eigvalsh(valley)
    rank_one = torch.diag(torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64))
    perturbed = rank_one + torch.diag(torch.tensor([0.0, 1e-10, 1e-10, -1e-10], dtype=torch.float64))
    near_zero = []
    for name, matrix in [("exact_rank_one", rank_one), ("tiny_perturbation", perturbed)]:
        values = torch.linalg.eigvalsh(matrix)
        near_zero.append({
            "case": name, "eigenvalues": values.tolist(),
            "strict_positive_ratio": float((values > 0).double().mean()),
            "positive_ratio_at_1e-8": float((values > 1e-8).double().mean()),
        })
    rule_cases = [
        {"gradient": 0.000999, "ratio": 0.500001},
        {"gradient": 0.000999, "ratio": 0.5},
        {"gradient": 0.001, "ratio": 0.99},
        {"gradient": 0.07222428917884827, "ratio": 0.46484375},
    ]
    for row in rule_cases:
        row["answer"] = assignment_rule(row["gradient"], row["ratio"])
    return {
        "bilinear_residual": {
            "function": "(a*b-1)^2", "point": [0.0, 0.0],
            "gradient": gradient.tolist(), "exact_hessian": exact.tolist(),
            "eigenvalues": torch.linalg.eigvalsh(exact).tolist(),
            "gauss_newton": gn.tolist(),
            "loss_at_origin": float(loss(v).detach()),
            "loss_at_equal_step": float(loss(torch.tensor([0.1, 0.1], dtype=torch.float64))),
            "loss_at_opposite_step": float(loss(torch.tensor([0.1, -0.1], dtype=torch.float64))),
        },
        "flat_minimum": {
            "function": "a^2", "point": [0.0, 0.0],
            "hessian": valley.tolist(), "eigenvalues": valley_eig.tolist(),
            "strict_positive_ratio": float((valley_eig > 0).double().mean()),
            "assignment_rule_output": assignment_rule(0.0, 0.5),
        },
        "near_zero_demo": near_zero,
        "rule_cases": rule_cases,
    }


def checkpoint_checks():
    path = ROOT / "sources/data/ml2021-hw02-hessian-data.pth"
    checkpoints = torch.load(path, map_location="cpu", weights_only=True)
    namespace = {"torch": torch, "nn": nn, "np": np}
    exec(compile(source_cell(2, 11), "HW02-2.ipynb cell 11", "exec"), namespace)
    exec(compile(source_cell(2, 18), "HW02-2.ipynb cell 18", "exec"), namespace)
    record = checkpoints[0]
    x, y = record["data"]
    results = {"source": path.relative_to(ROOT).as_posix(), "checkpoint_key": 0, "available_keys": list(checkpoints) if isinstance(checkpoints, dict) else list(range(len(checkpoints))),
               "train_shape": list(x.shape), "target_shape": list(y.shape), "dtypes": []}
    for dtype in [torch.float32, torch.float64]:
        model = namespace["MathRegressor"]()
        model.load_state_dict(record["model"])
        model = model.to(dtype=dtype)
        inputs, targets = x.to(dtype=dtype), y.to(dtype=dtype)
        grad_stat = float(namespace["compute_gradient_norm"](model, nn.MSELoss(), inputs, targets))
        grad_norms = {name: float(p.grad.norm()) for name, p in model.named_parameters()}
        global_norm = float(torch.cat([p.grad.reshape(-1) for p in model.parameters()]).norm())
        blocks = output_jacobian_blocks(model, inputs)
        ratio = float(np.mean([b["strict_positive_ratio"] for b in blocks]))
        for block in blocks:
            assert block["jacobian_rank"] <= len(inputs)
            assert block["positive_above_tolerance"] <= len(inputs)
            assert block["negative_below_tolerance"] == 0
        results["dtypes"].append({
            "dtype": str(dtype), "output_shape": list(model(inputs).shape),
            "source_gradient_stat": grad_stat, "individual_gradient_norms": grad_norms,
            "all_parameter_gradient_norm": global_norm, "blocks": blocks,
            "source_style_minimum_ratio": ratio, "assignment_rule_output": assignment_rule(grad_stat, ratio),
        })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    np.random.seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    mini_path = ROOT / "sources/data/ml2021-hw02-mini.npz"
    if mini_path.exists():
        mini = np.load(mini_path)
        x = mini["train"]
        y = mini["labels"]
        test = mini["test"]
        fixture = {"kind": "official_archive_prefix", "path": mini_path.relative_to(ROOT).as_posix(),
                   "train_rows": [0, len(x)-1], "test_rows": [0, len(test)-1]}
    else:
        x = np.random.default_rng(0).standard_normal((64, 429), dtype=np.float32)
        y = np.arange(64, dtype=np.int64) % 39
        test = x[:8].copy()
        fixture = {"kind": "generated_shape_fixture", "train_rows": 64, "test_rows": 8}
    sample = torch.arange(429).reshape(1, 429)
    sequence = sample.reshape(1, 11, 39)
    center = sequence[:, 5]
    assert center.tolist()[0] == list(range(195, 234))
    adjacent_a, adjacent_b = set(range(11)), set(range(1, 12))
    context = {"flattened_shape": list(sample.shape), "sequence_shape": list(sequence.shape),
               "center_index": 5, "center_first_last_values": [int(center[0, 0]), int(center[0, -1])],
               "adjacent_window_shared_frames": len(adjacent_a & adjacent_b)}
    namespace = {"np": np}
    exec(compile(source_cell(1, 8), "HW02-1.ipynb cell 8", "exec"), namespace)
    old_error = None
    try:
        namespace["TIMITDataset"](x[:2], y[:2])
    except AttributeError as exc:
        old_error = {"type": type(exc).__name__, "message": str(exc).splitlines()[0]}
    fixed_namespace = {"np": np}
    exec(compile(source_cell(1, 8).replace("np.int)", "np.int64)"), "HW02-1 cell 8 dtype fix", "exec"), fixed_namespace)
    fixed = fixed_namespace["TIMITDataset"](x[:2], y[:2])
    assert fixed[0][1].dtype == torch.long
    split = int(len(x) * 0.8)
    train_set, val_set = FrameDataset(x, y, stop=split), FrameDataset(x, y, start=split)
    generator = torch.Generator().manual_seed(0)
    train_loader = DataLoader(train_set, batch_size=16, shuffle=True, generator=generator)
    val_loader = DataLoader(val_set, batch_size=8, shuffle=False)
    model = source_classifier()
    shapes = []
    handles = []
    for name in ["layer1", "layer2", "layer3", "out"]:
        handles.append(getattr(model, name).register_forward_hook(
            lambda m, ins, out, name=name: shapes.append({"layer": name, "input": list(ins[0].shape), "output": list(out.shape)})))
    logits = model(torch.from_numpy(np.array(x[:2], dtype=np.float32, copy=True)))
    for handle in handles:
        handle.remove()
    assert list(logits.shape) == [2, 39]
    assert torch.equal(logits.argmax(dim=1), logits.softmax(dim=1).argmax(dim=1))
    before = model.layer1.weight.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    training = train_one_epoch(model, train_loader, optimizer)
    validation = evaluate(model, val_loader)
    delta = float((model.layer1.weight.detach() - before).abs().max())
    assert delta > 0
    chosen = copy.deepcopy(model.state_dict())
    buf = io.BytesIO()
    torch.save(chosen, buf)
    buf.seek(0)
    restored = source_classifier()
    restored.load_state_dict(torch.load(buf, map_location="cpu", weights_only=True))
    model.eval()
    restored.eval()
    held = torch.from_numpy(np.array(x[:2], dtype=np.float32, copy=True))
    with torch.no_grad():
        reload_error = float((model(held) - restored(held)).abs().max())
    assert reload_error == 0
    testing = FrameDataset(test)
    predictions = predict(restored, DataLoader(testing, batch_size=3, shuffle=False))
    csv_path = OUT / "prediction-mini.csv"
    write_predictions(csv_path, predictions, len(testing))
    with csv_path.open(newline="", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert [int(row["Id"]) for row in csv_rows] == list(range(len(testing)))
    symeig_error = None
    matrix = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    try:
        torch.symeig(matrix)
    except (RuntimeError, AttributeError) as exc:
        symeig_error = {"type": type(exc).__name__, "message": str(exc).splitlines()[0]}
    notebook = json.loads((ROOT / "sources/code/ml2021-hw02-1.ipynb").read_text(encoding="utf-8"))
    raw_history = "".join("".join(o.get("text", [])) for o in notebook["cells"][24]["outputs"])
    history = []
    for m in re.finditer(r"\[(\d+)/020\] Train Acc: ([\d.]+) Loss: ([\d.]+) \| Val Acc: ([\d.]+) loss: ([\d.]+)", raw_history):
        history.append(dict(zip(["epoch", "train_accuracy", "train_loss", "val_accuracy", "val_loss"],
                                [int(m[1])] + [float(m[i]) for i in range(2, 6)])))
    result = {
        "environment": {"torch": torch.__version__, "numpy": np.__version__, "device": "cpu", "threads": args.threads},
        "source_cells": {"classification_model": {"path": "sources/code/ml2021-hw02-1.ipynb", "cell": 17},
                         "original_dataset": {"path": "sources/code/ml2021-hw02-1.ipynb", "cell": 8},
                         "hessian_model_and_gradient": {"path": "sources/code/ml2021-hw02-2.ipynb", "cells": [11, 18]}},
        "fixture": fixture, "context": context,
        "api_updates": {"np_int_error": old_error, "fixed_label_dtype": str(fixed[0][1].dtype),
                        "torch_symeig_error": symeig_error, "eigvalsh_example": torch.linalg.eigvalsh(matrix).tolist()},
        "model": {"parameters": sum(p.numel() for p in model.parameters()), "layer_shapes": shapes},
        "training": training, "validation": validation, "first_layer_max_weight_change": delta,
        "checkpoint_reload_logit_max_difference": reload_error,
        "loss_average_example": {"sample_losses": [1.0, 1.0, 10.0], "batches": [[1.0, 1.0], [10.0]],
                                 "unweighted_batch_mean": 5.5, "sample_mean": 4.0},
        "csv": {"path": csv_path.relative_to(ROOT).as_posix(), "rows": csv_rows},
        "historical_notebook_training_log": history,
        "hessian_toy": hessian_checks(),
        "official_checkpoint": checkpoint_checks(),
        "passed": True,
    }
    path = OUT / "checks.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"path": path.relative_to(ROOT).as_posix(), "passed": True,
                      "fixture": fixture, "parameters": result["model"]["parameters"],
                      "training": training, "validation": validation,
                      "hessian_checkpoint_key": 0}, ensure_ascii=False))


if __name__ == "__main__":
    main()
