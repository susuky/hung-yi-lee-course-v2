"""2023 HW2: the archived split, real utterances, context and model sizes."""
from pathlib import Path
from copy import deepcopy
import ast
import json
import math
import os
import random
import sys
import torch
from torch import nn
from torch.utils.data import Dataset
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sources/data/ml2023-hw2/libriphone"
ARCHIVE = ROOT / "sources/notebooks/ml2023-hw2-fafa-archive.ipynb"
DEFAULT = dict(
    split_seed=1213, train_ratio=0.75, train_count=24, valid_count=8, test_count=4,
    train_seed=2023, base_context=[1, 1], comparison_contexts=[[4, 4], [6, 2]],
    width=64, extra_hidden=2, deep_extra_hidden=6, steps=120,
    batch_size=256, learning_rate=0.001, eval_every=30,
    dropout_rates=[0.25, 0.5, 0.75], threads=4,
)

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

def helpers():
    """Run only the named definitions from the archived notebook."""
    d = read_json(ARCHIVE)
    ns = dict(torch=torch, nn=nn, np=np, random=random, os=os, Dataset=Dataset)
    wanted = {"same_seeds", "load_feat", "shift", "concat_feat",
              "preprocess_data", "LibriDataset", "BasicBlock", "Classifier"}
    for cell in d["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if src.lstrip().startswith("!"):
            continue
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted:
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(ARCHIVE), "exec"), ns)
    return ns

def archived_id_selector():
    """Keep original preprocessing through the ID list, before large X allocation."""
    cell = read_json(ARCHIVE)["cells"][7]
    node = next(n for n in ast.parse("".join(cell["source"])).body
                if isinstance(n, ast.FunctionDef) and n.name == "preprocess_data")
    node = deepcopy(node)
    stop = next(i for i, n in enumerate(node.body)
                if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "usage_list" for t in n.targets))
    node.body = node.body[:stop + 1] + [ast.Return(value=ast.Name(id="usage_list", ctx=ast.Load()))]
    tree = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    ns = dict(os=os, random=random)
    exec(compile(tree, str(ARCHIVE) + ":cell7-list-prefix", "exec"), ns)
    return ns["preprocess_data"]

def fixed_split(ids, seed, ratio):
    order = list(ids)
    random.Random(seed).shuffle(order)
    cut = int(len(order) * ratio)
    return order[:cut], order[cut:]

def split_audit(seed=1213, ratio=0.75):
    ids = (DATA / "train_split.txt").read_text().splitlines()
    choose = archived_id_selector()
    random.seed(seed)
    train = choose("train", str(DATA / "feat"), str(DATA), 1, ratio)
    valid = choose("val", str(DATA / "feat"), str(DATA), 1, ratio)
    fixed_train, fixed_valid = fixed_split(ids, seed, ratio)
    a, b = set(train), set(valid)
    common = sorted(a & b)
    toy_ids = [f"u{i}" for i in range(8)]
    rng = random.Random(seed)
    first, second = list(toy_ids), list(toy_ids)
    rng.shuffle(first)
    rng.shuffle(second)
    cut = int(len(toy_ids) * ratio)
    toy_train, toy_valid = first[:cut], second[cut:]
    return dict(
        seed=seed, ratio=ratio, total=len(ids), cut=int(len(ids) * ratio),
        archived=dict(train_ids=train, valid_ids=valid, train_only=len(a - b),
                      valid_only=len(b - a), intersection=len(common),
                      unused=len(set(ids) - a - b), shared_ids=common,
                      valid_overlap_fraction=len(common) / len(valid),
                      expected_overlap_independent_permutations=len(train) * len(valid) / len(ids)),
        fixed=dict(train_ids=fixed_train, valid_ids=fixed_valid,
                   train_only=len(fixed_train), valid_only=len(fixed_valid),
                   intersection=len(set(fixed_train) & set(fixed_valid)), unused=0),
        toy=dict(ids=toy_ids, first_order=first, second_order=second,
                 train=toy_train, valid=toy_valid,
                 intersection=sorted(set(toy_train) & set(toy_valid))),
        source=dict(notebook=ARCHIVE.relative_to(ROOT).as_posix(), cell=7,
                    adaptation="execute original function prefix through usage_list; no X/y allocation"),
    )

def context(x, left, right):
    offsets = torch.arange(-left, right + 1)
    indices = (torch.arange(len(x))[:, None] + offsets).clamp(0, len(x) - 1)
    return x[indices].reshape(len(x), -1)

def parameter_count(input_dim, extra_hidden, width, output_dim=41):
    return (input_dim + 1) * width + extra_hidden * (width + 1) * width + (width + 1) * output_dim

def model(input_dim, extra_hidden, width, dropout=0.0):
    m = helpers()["Classifier"](input_dim, hidden_layers=extra_hidden, hidden_dim=width)
    if dropout:
        for block in m.fc:
            if hasattr(block, "block"):
                block.block.add_module("2", nn.Dropout(dropout))
    return m

def matched_width(input_dim, deep_extra, wide_extra, width):
    target = parameter_count(input_dim, deep_extra, width)
    return min(range(1, width * 5 + 1),
               key=lambda w: abs(parameter_count(input_dim, wide_extra, w) - target))

def mechanics(config):
    cfg = {**DEFAULT, **config}
    original = helpers()
    x = torch.arange(8, dtype=torch.float32).reshape(-1, 1)
    contexts = [cfg["base_context"], *cfg["comparison_contexts"]]
    examples = []
    for left, right in contexts:
        result = context(x, left, right)
        rec = dict(left=left, right=right, total=left + right + 1,
                   feature_dim=39 * (left + right + 1),
                   future_frames=right, extra_future_ms=10 * right,
                   matrices=result.tolist(),
                   indices=result.to(torch.long).tolist())
        if left == right:
            expected = original["concat_feat"](x, left + right + 1)
            rec["original_max_abs_difference"] = float((result - expected).abs().max())
        examples.append(rec)
    source_table = []
    for n in [1, 3, 5, 11]:
        for h, w, label in [(6, 1024, "deep"), (2, 1750, "wide")]:
            m = model(39 * n, h, w)
            actual = sum(p.numel() for p in m.parameters())
            source_table.append(dict(frames=n, input_dim=39*n, extra_hidden=h, width=w,
                                     hidden_blocks=h+1, label=label,
                                     formula=parameter_count(39*n, h, w), actual=actual))
            del m
    n = sum(cfg["base_context"]) + 1
    wide = matched_width(39*n, cfg["deep_extra_hidden"], cfg["extra_hidden"], cfg["width"])
    counts = []
    for label, h, w in [("base", cfg["extra_hidden"], cfg["width"]),
                         ("deep", cfg["deep_extra_hidden"], cfg["width"]),
                         ("wide", cfg["extra_hidden"], wide)]:
        m = model(39*n, h, w)
        counts.append(dict(label=label, extra_hidden=h, width=w, input_dim=39*n,
                           hidden_blocks=h+1, parameters=sum(p.numel() for p in m.parameters())))
    return dict(config=cfg, split=split_audit(cfg["split_seed"], cfg["train_ratio"]),
                contexts=examples, report_parameter_table=source_table, local_models=counts)

def labels_and_ids(config):
    cfg = {**DEFAULT, **config}
    ids = (DATA / "train_split.txt").read_text().splitlines()
    train_ids, valid_ids = fixed_split(ids, cfg["split_seed"], cfg["train_ratio"])
    train_ids = train_ids[:cfg["train_count"]]
    valid_ids = valid_ids[:cfg["valid_count"]]
    test_ids = (DATA / "test_split.txt").read_text().splitlines()[:cfg["test_count"]]
    wanted = set(train_ids + valid_ids)
    labels = {}
    for line in (DATA / "train_labels.txt").read_text().splitlines():
        key, *values = line.split()
        if key in wanted:
            labels[key] = torch.tensor([int(v) for v in values], dtype=torch.long)
    return train_ids, valid_ids, test_ids, labels

def load_utterances(ids, split):
    return [torch.load(DATA / "feat" / split / (key + ".pt"),
                       map_location="cpu", weights_only=True) for key in ids]

def describe_subset(config):
    tr, va, te, labels = labels_and_ids(config)
    audit = read_json(ROOT / "sources/notes/ml2023-hw2-data-audit-20261112.json")
    sizes = {r["id"]:r["frames"] for r in audit["files"]}
    full_train, full_valid = fixed_split(
        (DATA / "train_split.txt").read_text().splitlines(),
        config["split_seed"], config["train_ratio"])
    return dict(
        source_train_utterances=audit["train_utterances"], source_test_utterances=audit["test_utterances"],
        source_train_frames=audit["train_frames"], source_test_frames=audit["test_frames"],
        full_internal_train=dict(utterances=len(full_train), frames=sum(sizes[k] for k in full_train)),
        full_internal_valid=dict(utterances=len(full_valid), frames=sum(sizes[k] for k in full_valid)),
        selected={name:dict(ids=ids, utterances=len(ids), frames=sum(sizes[k] for k in ids))
                  for name, ids in [("train",tr),("valid",va),("test",te)]},
        disjoint_train_valid=len(set(tr) & set(va)) == 0,
        class_counts={name:torch.bincount(torch.cat([labels[k] for k in ids]), minlength=41).tolist()
                      for name, ids in [("train",tr),("valid",va)]})

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="experiments/output/ml2023-hw2/default")
    p.add_argument("--config")
    a = p.parse_args()
    cfg = {**DEFAULT, **(read_json(a.config) if a.config else {})}
    torch.set_num_threads(cfg["threads"])
    result = mechanics(cfg)
    result["subset"] = describe_subset(cfg)
    write_json(Path(a.output) / "mechanics.json", result)
    print(json.dumps({"split_intersection":result["split"]["archived"]["intersection"],
                      "fixed_intersection":result["split"]["fixed"]["intersection"],
                      "local_models":result["local_models"]}, ensure_ascii=False))
