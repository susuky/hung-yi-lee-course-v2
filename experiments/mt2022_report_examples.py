"""ML2022 HW5 報告的可重跑小例子。
執行：python experiments/mt2022_report_examples.py --threads 2 --steps 300
位置表直接執行官方 notebook 指定 Fairseq 版本的 class；
梯度曲線使用 21 組自建英中短句，其中 17 組訓練、4 組驗證。
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import random
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import torch
import torch.onnx.operators
from torch import Tensor, nn
from torch.nn import functional as F

from machine_translation_workshop import (
    PAD, TinyTranslator, collate, demo_rows, evaluate, loss_sum,
    noam_rate, train_tokenizer,
)

ROOT = Path(__file__).resolve().parents[1]


def source_def(source, name, namespace, source_name):
    tree = ast.parse(source)
    node = next(n for n in tree.body
                if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), source_name, "exec"), namespace)
    return namespace[name]


def official_position_examples(out):
    refs = ROOT / "sources/code/ml2022-hw05-reference"
    ns = dict(torch=torch, nn=nn, math=math, Tensor=Tensor, Optional=Optional, Any=Any)
    make_positions = source_def(
        (refs / "fairseq__utils.py").read_text(encoding="utf-8"),
        "make_positions", ns, "fairseq/utils.py:make_positions")
    ns["utils"] = SimpleNamespace(make_positions=make_positions)
    position_class = source_def(
        (refs / "fairseq__modules__sinusoidal_positional_embedding.py").read_text(encoding="utf-8"),
        "SinusoidalPositionalEmbedding", ns, "fairseq/modules/sinusoidal_positional_embedding.py")
    pos = position_class(embedding_dim=256, padding_idx=1, init_size=1024 + 1 + 1)
    ids = torch.tensor([[1, 1, 2, 8, 9], [2, 8, 9, 1, 1]])
    looked_up = pos(ids)
    table = pos.weights.detach().cpu()
    actual = table[2:1026]  # first 1024 usable sequence positions
    normalized = F.normalize(actual, dim=-1)
    similarity = normalized @ normalized.T
    raw_normalized = F.normalize(table, dim=-1)
    raw_similarity = raw_normalized @ raw_normalized.T
    direct = F.cosine_similarity(actual[:64, None, :], actual[None, :64, :], dim=-1)
    frequencies = torch.exp(torch.arange(128, dtype=torch.float64) * (-math.log(10000) / 127))
    distance = torch.arange(1024, dtype=torch.float64)
    analytic = torch.cos(distance[:, None] * frequencies).mean(-1)
    errors = []
    for delta in (1, 7, 16, 64, 100, 512):
        diag = similarity.diagonal(offset=delta)
        errors.append({"distance": delta, "spread_along_diagonal": float(diag.max() - diag.min())})
    rises = (analytic[1:] > analytic[:-1] + 1e-5).nonzero().flatten()
    first_rise = int(rises[0])
    tensor_out = {
        "table": table, "similarity_valid": similarity,
        "similarity_raw": raw_similarity,
        "distance_similarity_analytic": analytic,
    }
    torch.save(tensor_out, out / "position-data.pt")
    result = {
        "source_revision": "9a1c497",
        "source_files": [str((refs / f).relative_to(ROOT)).replace("\\", "/") for f in (
            "fairseq__modules__sinusoidal_positional_embedding.py",
            "fairseq__modules__positional_embedding.py",
            "fairseq__models__transformer.py", "fairseq__utils.py")],
        "padding_idx": 1, "max_target_positions": 1024, "embedding_dim": 256,
        "table_shape": list(table.shape), "valid_shape": list(actual.shape),
        "table_requires_grad": table.requires_grad,
        "named_parameter_count": len(list(pos.named_parameters())),
        "input_token_ids": ids.tolist(),
        "position_indices": make_positions(ids, 1).tolist(),
        "same_valid_positions_left_vs_right_padding_max_difference":
            float((looked_up[0, 2:] - looked_up[1, :3]).abs().max()),
        "padding_row_norm": float(table[1].norm()),
        "unused_zero_index_row_norm": float(table[0].norm()),
        "raw_similarity_padding_diagonal": float(raw_similarity[1, 1]),
        "valid_norm_min": float(actual.norm(dim=-1).min()),
        "valid_norm_max": float(actual.norm(dim=-1).max()),
        "matrix_symmetry_max_difference": float((similarity - similarity.T).abs().max()),
        "diagonal_max_difference_from_one": float((similarity.diagonal() - 1).abs().max()),
        "matmul_vs_broadcast_cosine_max_difference": float((similarity[:64, :64] - direct).abs().max()),
        "analytic_vs_float32_first_row_max_difference": float((analytic - similarity[0].double()).abs().max()),
        "similarity_at_distance": {str(i): float(analytic[i]) for i in (0, 1, 2, 5, 10, 20, 50, 100, 200, 512, 1023)},
        "same_distance_spread": errors,
        "first_distance_increase": {
            "from_distance": first_rise, "to_distance": first_rise + 1,
            "from_similarity": float(analytic[first_rise]),
            "to_similarity": float(analytic[first_rise + 1]),
        },
    }
    assert result["table_shape"] == [1026, 256]
    assert result["position_indices"] == [[1, 1, 2, 3, 4], [2, 3, 4, 1, 1]]
    assert result["padding_row_norm"] == 0
    assert result["same_valid_positions_left_vs_right_padding_max_difference"] == 0
    assert result["matrix_symmetry_max_difference"] < 1e-6
    assert result["matmul_vs_broadcast_cosine_max_difference"] < 1e-6
    return result


def correct_get_rate(d_model, step_num, warmup_step):
    if step_num == 0:
        return 0.0
    return d_model ** -0.5 * min(step_num ** -0.5, step_num * warmup_step ** -1.5)


def official_schedule_examples():
    path = ROOT / "sources/code/ml2022-hw05.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    ns = {}
    source_def("".join(notebook["cells"][65]["source"]), "get_rate", ns, str(path) + ":cell65")
    noam_class = source_def("".join(notebook["cells"][66]["source"]), "NoamOpt", ns, str(path) + ":cell66")
    parameter = nn.Parameter(torch.tensor([1.0]))
    wrapper = noam_class(256, 2.0, 4000, torch.optim.AdamW([parameter], lr=0))
    original = {str(s): wrapper.rate(s) for s in (0, 1, 100, 4000, 16000)}
    for _ in range(2):
        wrapper.optimizer.zero_grad()
        (parameter.square().sum()).backward()
        wrapper.step()
    assigned_rate = wrapper.param_groups[0]["lr"]
    ns["get_rate"] = correct_get_rate
    fixed = {str(s): wrapper.rate(s) for s in (0, 1, 100, 4000, 16000)}
    assert original["1"] == original["4000"] == assigned_rate == 0.002
    assert abs(fixed["16000"] / fixed["4000"] - 0.5) < 1e-12
    return {"notebook": str(path.relative_to(ROOT)).replace("\\", "/"),
            "cells": [28, 65, 66, 68], "d_model": 256, "factor": 2.0, "warmup": 4000,
            "original_rates": original, "after_two_updates_lr": assigned_rate,
            "corrected_rates": fixed}


def global_norm(parameters):
    grads = [p.grad.detach().norm(2) for p in parameters if p.grad is not None]
    return torch.stack(grads).norm(2)


def clipping_hand_example():
    a = nn.Parameter(torch.tensor([0.0], dtype=torch.float64))
    b = nn.Parameter(torch.tensor([0.0], dtype=torch.float64))
    a.grad, b.grad = torch.tensor([3.0], dtype=torch.float64), torch.tensor([4.0], dtype=torch.float64)
    returned = nn.utils.clip_grad_norm_([a, b], max_norm=1.0)
    after = global_norm([a, b])
    correct = [float(a.grad), float(b.grad)]
    a.grad.fill_(3.0)
    b.grad.fill_(4.0)
    nn.utils.clip_grad_norm_([a], max_norm=1.0)
    nn.utils.clip_grad_norm_([b], max_norm=1.0)
    separate = float(global_norm([a, b]))
    return {"before": [3.0, 4.0], "returned_norm": float(returned),
            "after_global_clip": correct, "after_global_norm": float(after),
            "after_separate_parameter_norm": separate, "max_norm": 1.0,
            "pytorch_epsilon_in_scale": 1e-6}


def accumulation_example(model, rows, processor, vocab):
    whole, split = copy.deepcopy(model).eval(), copy.deepcopy(model).eval()
    batch = collate(rows, processor, vocab)
    s, n = loss_sum(whole(batch["src"], batch["lengths"], batch["previous"])[0], batch["target"])
    (s / n).backward()
    counts = []
    for part in (rows[:7], rows[7:]):
        micro = collate(part, processor, vocab)
        loss, count = loss_sum(split(micro["src"], micro["lengths"], micro["previous"])[0], micro["target"])
        loss.backward()
        counts.append(count)
    sum_norm = float(global_norm(split.parameters()))
    for p in split.parameters():
        if p.grad is not None:
            p.grad.div_(sum(counts))
    average_norm = float(global_norm(split.parameters()))
    max_diff = max(float((a.grad - b.grad).abs().max())
                   for a, b in zip(whole.parameters(), split.parameters()) if a.grad is not None)
    clipped = float(nn.utils.clip_grad_norm_(split.parameters(), 1.0))
    after = float(global_norm(split.parameters()))
    assert max_diff < 1e-5
    return {"microbatch_sentences": [7, len(rows) - 7], "microbatch_tokens": counts,
            "total_tokens": n, "sum_gradient_norm": sum_norm,
            "average_gradient_norm": average_norm,
            "sum_divided_by_tokens": sum_norm / n,
            "combined_vs_accumulated_gradient_max_difference": max_diff,
            "clip_return": clipped, "after_clip_norm": after}


def training_trace(out, steps):
    torch.manual_seed(73)
    random.seed(73)
    rows = demo_rows()
    (out / "demo-data.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    processor, symbols, vocab = train_tokenizer(rows, out.relative_to(ROOT))
    train = [r for r in rows if r["split"] == "train"]
    valid = [r for r in rows if r["split"] == "valid"]
    train_batch, valid_batch = collate(train, processor, vocab), collate(valid, processor, vocab)
    model = TinyTranslator(len(symbols))
    accumulation = accumulation_example(model, train, processor, vocab)
    initial = evaluate(model, [train_batch])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0, betas=(0.9, 0.98),
                                  eps=1e-9, weight_decay=0.0001)
    curve = []
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(train_batch["src"], train_batch["lengths"], train_batch["previous"])
        summed, n = loss_sum(logits, train_batch["target"])
        loss = summed / n
        loss.backward()
        before = float(global_norm(model.parameters()))
        returned = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        after = float(global_norm(model.parameters()))
        lr = noam_rate(step, d_model=32, factor=0.3, warmup=30)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        curve.append({"step": step, "loss_per_token": float(loss.detach()),
                      "learning_rate": lr, "norm_before": before,
                      "clip_return": returned, "norm_after": after,
                      "clipped": before > 1.0})
    train_final = evaluate(model, [train_batch])
    valid_final = evaluate(model, [valid_batch])
    events = [x for x in curve if x["clipped"]]
    # Record actual observed clipping events: the largest event and the largest
    # one at least ten updates later, when such an event exists.
    selected = []
    if events:
        peak = max(events, key=lambda x: x["norm_before"])
        selected.append(peak)
        later = [x for x in events if x["step"] >= peak["step"] + 10]
        if later:
            selected.append(max(later, key=lambda x: x["norm_before"]))
        elif len(events) > 1:
            selected.append(next(x for x in events if x["step"] != peak["step"]))
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": steps, "model_config": model.config,
                "symbols": symbols, "seed": 73}, out / "checkpoint.pt")
    (out / "gradient-trace.json").write_text(json.dumps(curve, indent=2) + "\n", encoding="utf-8")
    result = {
        "model": "TinyTranslator: bidirectional GRU + decoder-embedding attention",
        "source_helper": "experiments/machine_translation_workshop.py",
        "seed": 73, "training_sentences": len(train), "validation_sentences": len(valid),
        "training_tokens": train_batch["ntokens"],
        "vocabulary": len(symbols), "parameters": sum(p.numel() for p in model.parameters()),
        "updates": steps, "optimizer": "AdamW(beta1=.9,beta2=.98,eps=1e-9,weight_decay=.0001)",
        "schedule": {"d_model": 32, "factor": 0.3, "warmup": 30},
        "max_norm": 1.0, "initial": initial,
        "final_train": train_final, "final_valid": valid_final,
        "clipped_updates": len(events), "selected_events": selected,
        "largest_preclip_norm": max(x["norm_before"] for x in curve),
        "largest_postclip_norm": max(x["norm_after"] for x in curve),
        "largest_return_vs_preclip_error": max(abs(x["clip_return"] - x["norm_before"]) for x in curve),
        "accumulation": accumulation,
    }
    assert result["largest_postclip_norm"] < 1.00001
    assert result["largest_return_vs_preclip_error"] < 1e-5
    assert train_final["loss_per_token"] < initial["loss_per_token"]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--output", default="experiments/output/mt2022-report")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    result = {"environment": {"torch": torch.__version__, "device": "cpu", "threads": args.threads}}
    result["position"] = official_position_examples(out)
    result["schedule"] = official_schedule_examples()
    result["clipping_hand_example"] = clipping_hand_example()
    result["training"] = training_trace(out, args.steps)
    result["elapsed_seconds"] = time.perf_counter() - start
    (out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
