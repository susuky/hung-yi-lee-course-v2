"""ML2021/2022 HW15: episodic Omniglot, MAML/FOMAML/ANIL, BN and ordered CSV.
Run from the project: .qa/torch-env/Scripts/python.exe experiments/meta_learning_workshop.py
Uses the already acquired 40/10/10 classes and six official test episodes; CPU, two threads.
"""
from __future__ import annotations
import ast
import copy
import csv
import json
import math
import platform
import random
import time
from collections import OrderedDict, Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/meta-learning-workshop"
SMALL = ROOT / "sources/data/ml2022-hw15/small"
CHECKS = []
torch.set_num_threads(2)

def check(name, condition, detail=None):
    ok = bool(condition)
    CHECKS.append({"name": name, "passed": ok, "detail": detail})
    if not ok:
        raise AssertionError(name + ": " + str(detail))

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), "utf-8")

def rel(path):
    return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")

def labels(n_way, n_images):
    return torch.arange(n_way).repeat_interleave(n_images).long()

def block(in_ch, out_ch=64):
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1),
                         nn.BatchNorm2d(out_ch), nn.ReLU(), nn.MaxPool2d(2, 2))

class Classifier(nn.Module):
    def __init__(self, n_way=5):
        super().__init__()
        self.conv1, self.conv2 = block(1), block(64)
        self.conv3, self.conv4 = block(64), block(64)
        self.logits = nn.Linear(64, n_way)

    def forward(self, x):
        for i in range(1, 5):
            x = getattr(self, f"conv{i}")(x)
        return self.logits(x.flatten(1))

    def functional_forward(self, x, params):
        # This exactly preserves the homework's current-batch BN behavior.
        for i in range(1, 5):
            x = F.conv2d(x, params[f"conv{i}.0.weight"], params[f"conv{i}.0.bias"], padding=1)
            x = F.batch_norm(x, None, None, params[f"conv{i}.1.weight"],
                             params[f"conv{i}.1.bias"], training=True)
            x = F.max_pool2d(F.relu(x), 2, 2)
        return F.linear(x.flatten(1), params["logits.weight"], params["logits.bias"])

def load_official_functions():
    notebook = json.loads((ROOT / "sources/code/ml2021-hw15.ipynb").read_text("utf-8"))
    names = {"ConvBlock", "ConvBlockFunction", "Classifier", "create_label",
             "calculate_accuracy", "OriginalMAML", "inner_update_MAML",
             "inner_update_alt1", "inner_update_alt2", "collect_gradients_MAML",
             "collect_gradients_alt", "outer_update_MAML", "outer_update_alt",
             "MetaAlgorithmGenerator", "HiddenAnswer"}
    env = {"torch": torch, "nn": nn, "F": F, "np": np,
           "OrderedDict": OrderedDict, "device": torch.device("cpu")}
    loaded = []
    for i, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError:
            continue
        selected = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
        if selected:
            exec(compile(ast.Module(body=selected, type_ignores=[]), f"official-cell-{i}", "exec"), env)
            loaded.append({"cell": i, "definitions": [n.name for n in selected]})
    return env, loaded

def read_image(path):
    with Image.open(path) as im:
        a = np.array(im.convert("L"), dtype=np.float32) / 255.0
    if a.shape != (28, 28):
        raise ValueError((str(path), a.shape))
    return torch.from_numpy(a).unsqueeze(0)

def class_files(class_id):
    # The tar also has AppleDouble ._ sidecars; pathlib glob includes hidden paths.
    return sorted(p for p in (SMALL / class_id).glob("*.png") if not p.name.startswith("._"))

def make_plan(class_ids, count, seed, n_way=5, k_shot=1, q_query=1):
    if len(class_ids) < n_way or k_shot + q_query > 20:
        raise ValueError("Need n_way different classes and enough distinct images.")
    rng = random.Random(seed)
    plan = []
    for episode_id in range(count):
        chosen = rng.sample(list(class_ids), n_way)
        support, query = [], []
        for local_class, class_id in enumerate(chosen):
            paths = rng.sample(class_files(class_id), k_shot + q_query)
            support.extend({"path": rel(p), "label": local_class} for p in paths[:k_shot])
            query.extend({"path": rel(p), "label": local_class} for p in paths[k_shot:])
        plan.append({"episode": episode_id, "classes": chosen, "support": support, "query": query})
    return plan

def materialize(plan):
    return [(torch.stack([read_image(ROOT / r["path"]) for r in ep["support"]]),
             torch.tensor([r["label"] for r in ep["support"]]),
             torch.stack([read_image(ROOT / r["path"]) for r in ep["query"]]),
             torch.tensor([r["label"] for r in ep["query"]])) for ep in plan]

def adapt(model, support, support_labels, method="maml", steps=1, alpha=0.4, track_outer=True):
    if method not in {"maml", "fomaml", "anil"}:
        raise ValueError(method)
    if track_outer:
        weights = OrderedDict(model.named_parameters())
    else:
        weights = OrderedDict((n, p.detach().clone().requires_grad_(True)) for n, p in model.named_parameters())
    with torch.enable_grad():
        for _ in range(steps):
            loss = F.cross_entropy(model.functional_forward(support, weights), support_labels)
            names = [n for n in weights if method != "anil" or n.startswith("logits.")]
            grads = torch.autograd.grad(loss, [weights[n] for n in names],
                                        create_graph=track_outer and method != "fomaml")
            updates = dict(zip(names, grads))
            weights = OrderedDict((n, p - alpha * updates[n] if n in updates else p) for n, p in weights.items())
            if not track_outer:
                weights = OrderedDict((n, p.detach().requires_grad_(True)) for n, p in weights.items())
    return weights

def task_loss(model, episode, method="maml", steps=1):
    sx, sy, qx, qy = episode
    weights = adapt(model, sx, sy, method, steps)
    logits = model.functional_forward(qx, weights)
    return F.cross_entropy(logits, qy), logits

def meta_step(model, optimizer, episodes, method="maml"):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    pairs = [task_loss(model, ep, method) for ep in episodes]
    loss = torch.stack([p[0] for p in pairs]).mean()
    loss.backward()
    optimizer.step()
    correct = sum(int((p[1].detach().argmax(1) == ep[3]).sum()) for p, ep in zip(pairs, episodes))
    total = sum(len(ep[3]) for ep in episodes)
    return {"loss": float(loss.detach()), "correct": correct, "query_images": total, "accuracy": correct / total}

def evaluate(model, episodes, method="maml", steps=3):
    # Inner adaptation needs gradients even while evaluating a checkpoint.
    previous = model.training
    model.eval()
    loss_sum, correct, total, records = 0.0, 0, 0, []
    try:
        for index, (sx, sy, qx, qy) in enumerate(episodes):
            weights = adapt(model, sx, sy, method, steps, track_outer=False)
            with torch.no_grad():
                logits = model.functional_forward(qx, weights)
                ce = F.cross_entropy(logits, qy, reduction="sum")
                pred = logits.argmax(1)
            n = len(qy)
            loss_sum += float(ce)
            correct += int((pred == qy).sum())
            total += n
            records.append({"episode": index, "labels": qy.tolist(), "predictions": pred.tolist(),
                            "loss": float(ce) / n})
    finally:
        model.train(previous)
    return {"loss": loss_sum / total, "correct": correct, "query_images": total,
            "accuracy": correct / total, "episodes": len(episodes), "records": records}

def write_predictions(records, expected_keys, path):
    mapped = {}
    for r in records:
        key = (int(r["task_id"]), int(r["query_index"]))
        if key in mapped:
            raise ValueError("duplicate task/query key")
        if not 0 <= int(r["class"]) < 5:
            raise ValueError("class outside 0..4")
        mapped[key] = int(r["class"])
    if set(mapped) != set(expected_keys) or len(expected_keys) != len(set(expected_keys)):
        raise ValueError("missing/unexpected task/query key")
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "class"])
        for task_id, query_index in expected_keys:
            writer.writerow([5 * task_id + query_index, mapped[(task_id, query_index)]])
    return path

def scalar_examples():
    rows = []
    for steps in [1, 2]:
        for method in ["maml", "fomaml"]:
            theta = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
            fast = theta
            for _ in range(steps):
                support = 0.5 * (fast - 1) ** 2
                grad = torch.autograd.grad(support, fast, create_graph=method == "maml")[0]
                fast = fast - 0.4 * grad
            query = 0.5 * (fast - 2) ** 2
            outer = torch.autograd.grad(query, theta)[0]
            expected = (float(fast.detach()) - 2) * (0.6 ** steps if method == "maml" else 1)
            check(f"scalar_{method}_{steps}", abs(float(outer) - expected) < 1e-12)
            rows.append({"method": method, "inner_steps": steps, "fast": float(fast.detach()),
                         "query_loss": float(query.detach()), "outer_gradient": float(outer)})
    eps = 1e-6
    objective = lambda t: 0.5 * ((0.6 * t + 0.4) - 2) ** 2
    finite_diff = (objective(eps) - objective(-eps)) / (2 * eps)
    check("MAML_finite_difference", abs(finite_diff + 0.96) < 1e-9)
    theta = torch.tensor(0.0, requires_grad=True)
    detached = (theta - 0.4 * (theta - 1)).detach().requires_grad_(True)
    disconnected = torch.autograd.grad((detached - 2) ** 2 / 2, theta, allow_unused=True)[0]
    check("detaching_entire_fast_weight_disconnects_theta", disconnected is None)
    u = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    w = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    support = 0.5 * (u * w - 1) ** 2
    dw = torch.autograd.grad(support, w, create_graph=True)[0]
    fast_w = w - 0.1 * dw
    query = 0.5 * (u * fast_w) ** 2
    du, dw_outer = torch.autograd.grad(query, (u, w))
    check("ANIL_outer_feature_gradient", abs(float(du) - 3.04) < 1e-12)
    check("ANIL_outer_head_gradient", abs(float(dw_outer) - 1.71) < 1e-12)
    return {"MAML_FO": rows, "finite_difference_MAML_one_step": finite_diff,
            "detached_outer_gradient": None,
            "ANIL": {"initial_feature": 1.0, "inner_feature": 1.0, "initial_head": 2.0,
                     "inner_head": float(fast_w.detach()), "query_loss": float(query.detach()),
                     "outer_feature_gradient": float(du), "outer_head_gradient": float(dw_outer)}}

def data_and_packing_checks(acq):
    selection = acq["small_selection"]
    split_names = ["train_classes", "valid_classes", "heldout_classes"]
    pools = {name: selection[name] for name in split_names}
    for a, b in [("train_classes", "valid_classes"), ("train_classes", "heldout_classes"), ("valid_classes", "heldout_classes")]:
        check("class_disjoint_" + a + "_" + b, set(pools[a]).isdisjoint(pools[b]))
    counts = {name: [len(class_files(c)) for c in pool] for name, pool in pools.items()}
    check("all_selected_classes_have_20_real_pngs", all(n == 20 for ns in counts.values() for n in ns))
    # The integer toy exposes how flattening before support/query slicing changes labels.
    toy = torch.tensor([[0, 1], [10, 11], [20, 21], [30, 31], [40, 41]])
    support, query = toy[:, :1].reshape(-1), toy[:, 1:].reshape(-1)
    wrong = toy.reshape(-1)[:5]
    check("support_query_packing", support.tolist() == [0, 10, 20, 30, 40] and query.tolist() == [1, 11, 21, 31, 41])
    iterator = iter(torch.utils.data.DataLoader(torch.arange(5), batch_size=5))
    try:
        iterator.next()
        iterator_error = None
    except AttributeError as exc:
        iterator_error = type(exc).__name__
    check("modern_next_iterator", next(iterator).tolist() == [0, 1, 2, 3, 4])
    old = json.loads((ROOT / "sources/notes/catalog-meta-learning-workshop-2021-data-manifest.json").read_text("utf-8"))
    classes = sorted(old["groups"]["images_background"]["class_paths"])
    order = torch.randperm(len(classes), generator=torch.Generator().manual_seed(2021)).tolist()
    def base(c):
        alphabet, char = c.split("/")[-2:]
        return alphabet.rsplit(".", 1)[0] + "/" + char
    train_base = {base(classes[i]) for i in order[:3200]}
    valid_base = {base(classes[i]) for i in order[3200:]}
    overlap = sorted(train_base & valid_base)
    check("rotation_folder_split_can_share_base_character", len(overlap) > 0)
    return {"split_counts": {n: len(v) for n, v in pools.items()}, "images_per_class": 20,
            "packing": {"input": toy.tolist(), "support": support.tolist(), "query": query.tolist(),
                        "wrong_first_five_after_flatten": wrong.tolist(),
                        "labels_5way_2shot": labels(5, 2).tolist()},
            "iterator_dot_next_error": iterator_error,
            "source2021": {"background_classes": 3856, "background_images": 77120,
                           "background_base_characters": 964, "eval_classes": 659, "eval_images": 13180,
                           "sorted_manifest_seed": 2021, "folder_split": [3200, 656],
                           "train_base_count": len(train_base), "valid_base_count": len(valid_base),
                           "shared_base_count": len(overlap), "shared_examples": overlap[:5],
                           "scope": "sorted manifest + fresh seed; source notebook glob order is not specified"},
            "source2022": {"background_classes": 964, "source_meta_split": [771, 193],
                           "meta_batch_32_outer_updates_per_full_epoch": 4,
                           "validation_20_tasks_per_batch_batches": 1,
                           "test_tasks": 640, "test_queries": 3200}}

def model_and_source_checks(initial, episodes):
    env, loaded = load_official_functions()
    source_model = env["Classifier"](1, 5)
    source_model.load_state_dict(initial)
    model = Classifier()
    model.load_state_dict(initial)
    sx, sy, qx, qy = episodes[0]
    shapes = []
    x = sx
    for i in range(1, 5):
        x = getattr(model, f"conv{i}")(x)
        shapes.append(list(x.shape))
    count = sum(p.numel() for p in model.parameters())
    head = sum(p.numel() for p in model.logits.parameters())
    check("model_parameters_112261", count == 112261)
    check("head_parameters_325", head == 325)
    check("spatial_shapes", [s[-1] for s in shapes] == [14, 7, 3, 1])
    model.load_state_dict(initial)
    source_model.load_state_dict(initial)
    with torch.no_grad():
        a = model.functional_forward(qx, OrderedDict(model.named_parameters()))
        b = source_model.functional_forward(qx, OrderedDict(source_model.named_parameters()))
    check("own_model_matches_source", float((a-b).abs().max()) < 1e-7)
    algorithms = env["HiddenAnswer"]()
    comparisons = []
    packed = torch.stack([torch.cat([ep[0], ep[2]]) for ep in episodes[:2]])
    for method, source_algorithm in zip(["maml", "fomaml", "anil"], algorithms):
        source_model.load_state_dict(initial)
        model.load_state_dict(initial)
        optimizer = torch.optim.SGD(source_model.parameters(), lr=0.0)
        source_loss, _ = source_algorithm(source_model, optimizer, packed, 5, 1, 1, nn.CrossEntropyLoss(),
                                         inner_train_step=1, inner_lr=0.4, train=True)
        model.zero_grad(set_to_none=True)
        own_loss = torch.stack([task_loss(model, ep, method)[0] for ep in episodes[:2]]).mean()
        own_loss.backward()
        grad_diff = max(float((a.grad-b.grad).abs().max()) for a, b in zip(model.parameters(), source_model.parameters()))
        loss_diff = abs(float(own_loss.detach())-float(source_loss.detach()))
        check("source_gradient_" + method, grad_diff < 1e-5, grad_diff)
        check("source_loss_" + method, loss_diff < 1e-7, loss_diff)
        comparisons.append({"method": method, "source_loss": float(source_loss.detach()),
                            "reference_loss": float(own_loss.detach()), "gradient_max_difference": grad_diff})
    model.load_state_dict(initial)
    fast = adapt(model, sx, sy, "anil")
    body_diff = max(float((p-fast[n]).detach().abs().max()) for n, p in model.named_parameters() if not n.startswith("logits."))
    head_diff = max(float((p-fast[n]).detach().abs().max()) for n, p in model.named_parameters() if n.startswith("logits."))
    check("ANIL_body_unchanged_inner", body_diff == 0)
    check("ANIL_head_changed_inner", head_diff > 0)
    try:
        with torch.no_grad():
            loss = F.cross_entropy(model.functional_forward(sx, OrderedDict(model.named_parameters())), sy)
        torch.autograd.grad(loss, tuple(model.parameters()))
        no_grad_error = None
    except RuntimeError as exc:
        no_grad_error = str(exc)
    check("whole_inner_forward_no_grad_loses_graph", no_grad_error is not None)
    state_before = copy.deepcopy(model.state_dict())
    model.eval()
    with torch.no_grad():
        eval_metrics = evaluate(model, episodes[:2], "maml", 1)
    max_change = max(float((state_before[k]-v).abs().max()) for k, v in model.state_dict().items())
    check("evaluation_preserves_base_state", max_change == 0)
    check("evaluation_restores_eval_mode", not model.training)
    return {"parameters": count, "head_parameters": head, "body_parameters": count-head,
            "shape_after_blocks": shapes, "source_notebook": "sources/code/ml2021-hw15.ipynb",
            "source_definitions": loaded, "source_algorithm_comparison": comparisons,
            "ANIL_inner_body_difference": body_diff, "ANIL_inner_head_difference": head_diff,
            "whole_no_grad_error": no_grad_error, "evaluation_base_state_difference": max_change,
            "evaluation_under_outer_no_grad": {k:v for k,v in eval_metrics.items() if k != "records"}}

def batchnorm_checks(initial, episodes):
    model = Classifier()
    model.load_state_dict(initial)
    sx, sy, qx, qy = episodes[0]
    weights = OrderedDict(model.named_parameters())
    buffers_before = copy.deepcopy(dict(model.named_buffers()))
    with torch.no_grad():
        model.train()
        functional_train = model.functional_forward(qx, weights)
        model.eval()
        functional_eval = model.functional_forward(qx, weights)
        alone = model.functional_forward(qx[:1], weights)[0]
        changed_neighbors = model.functional_forward(torch.cat([qx[:1], torch.zeros_like(qx[1:])]), weights)[0]
        permutation = torch.tensor([4, 2, 0, 3, 1])
        permuted = model.functional_forward(qx[permutation], weights)[torch.argsort(permutation)]
        mixed = model.functional_forward(torch.cat([ep[2] for ep in episodes[:2]]), weights)[:5]
    buffer_difference = max(float((buffers_before[n]-b).abs().max()) for n,b in model.named_buffers())
    mode_difference = float((functional_train-functional_eval).abs().max())
    check("functional_BN_does_not_change_buffers", buffer_difference == 0)
    check("functional_BN_ignores_module_train_eval", mode_difference == 0)
    check("same_query_companions_change_scores", float((functional_eval[0]-alone).abs().max()) > 1e-6)
    check("permutation_same_query_group", float((functional_eval-permuted).abs().max()) < 1e-5)
    model.train()
    with torch.no_grad():
        normal_train = model(qx)
    tracked = [int(getattr(model, f"conv{i}")[1].num_batches_tracked) for i in range(1,5)]
    normal_match = float((normal_train-functional_train).abs().max())
    check("normal_train_matches_functional", normal_match < 1e-6)
    check("normal_train_updates_BN_counters", tracked == [1,1,1,1])
    model.eval()
    with torch.no_grad():
        normal_eval = model(qx)
    return {"functional_train_eval_difference": mode_difference, "functional_buffer_difference": buffer_difference,
            "same_query": {"five_query_group_logits": functional_eval[0].tolist(), "alone_logits": alone.tolist(),
                           "zero_companions_logits": changed_neighbors.tolist(),
                           "alone_max_difference": float((functional_eval[0]-alone).abs().max()),
                           "zero_companions_max_difference": float((functional_eval[0]-changed_neighbors).abs().max())},
            "same_group_permutation_max_difference": float((functional_eval-permuted).abs().max()),
            "two_episode_queries_mixed_max_difference": float((functional_eval-mixed).abs().max()),
            "normal_train_vs_functional": normal_match, "normal_train_BN_counters": tracked,
            "normal_eval_vs_functional": float((normal_eval-functional_eval).abs().max()),
            "policy": "Each episode's five queries are normalized together, with no query labels used for adaptation."}

def train_arm(method, initial, train_episodes, valid_episodes, name, updates=20, meta_batch=4):
    model = Classifier()
    model.load_state_dict(initial)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    history, validation = [], []
    best, best_value = None, math.inf
    training_seconds = 0.0
    for update in range(updates):
        start = time.perf_counter()
        row = meta_step(model, optimizer, train_episodes[update*meta_batch:(update+1)*meta_batch], method)
        training_seconds += time.perf_counter()-start
        history.append({"update": update+1, **row})
        if (update+1) % 5 == 0:
            metrics = evaluate(model, valid_episodes, method, 3)
            validation.append({"update": update+1, **metrics})
            if metrics["loss"] < best_value:
                best_value = metrics["loss"]
                best = {"model": copy.deepcopy(model.state_dict()), "optimizer": copy.deepcopy(optimizer.state_dict()),
                        "method": method, "update": update+1, "inner_steps": 1, "inner_lr": 0.4,
                        "outer_lr": 0.001, "meta_batch": meta_batch, "train_plan_offset": (update+1)*meta_batch,
                        "validation_inner_steps": 3, "query_BN": "each_task_query_batch", "torch_rng": torch.get_rng_state()}
            print(json.dumps({"arm":name,"update":update+1,"valid_loss":metrics["loss"],
                              "valid_correct":metrics["correct"],"valid_total":metrics["query_images"]}), flush=True)
    torch.save(best, OUT / f"{name}-best.pt")
    final_state = {"model": copy.deepcopy(model.state_dict()), "optimizer": copy.deepcopy(optimizer.state_dict()),
                   "method": method, "update": updates, "train_plan_offset": updates*meta_batch}
    model.load_state_dict(best["model"])
    return {"method": method, "name": name, "updates": updates, "meta_batch": meta_batch,
            "training_episodes": updates*meta_batch, "support_presentations": updates*meta_batch*5,
            "query_presentations": updates*meta_batch*5, "training_seconds": training_seconds,
            "history": history, "validation": validation, "selected_update": best["update"],
            "selected_validation_loss": best_value, "checkpoint": rel(OUT/f"{name}-best.pt")}, model, final_state

def checkpoint_check(final_state, fixed_next):
    model = Classifier()
    model.load_state_dict(final_state["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    optimizer.load_state_dict(final_state["optimizer"])
    path = OUT / "resume-at-update20.pt"
    payload = {**final_state, "inner_steps": 1, "inner_lr": 0.4, "outer_lr": 0.001,
               "meta_batch": 4, "torch_rng": torch.get_rng_state(), "next_batch_source": "saved episode plan"}
    torch.save(payload, path)
    continuous = meta_step(model, optimizer, fixed_next, "fomaml")
    restored = torch.load(path, map_location="cpu", weights_only=True)
    resumed = Classifier()
    resumed.load_state_dict(restored["model"])
    resumed_optimizer = torch.optim.Adam(resumed.parameters(), lr=restored["outer_lr"])
    resumed_optimizer.load_state_dict(restored["optimizer"])
    torch.set_rng_state(restored["torch_rng"])
    restarted = meta_step(resumed, resumed_optimizer, fixed_next, restored["method"])
    difference = max(float((p-q).detach().abs().max()) for p,q in zip(model.parameters(), resumed.parameters()))
    check("checkpoint_exact_next_meta_update", difference == 0)
    check("checkpoint_loss_exact", continuous["loss"] == restarted["loss"])
    fresh = Classifier()
    fresh.load_state_dict(restored["model"])
    fresh_optimizer = torch.optim.Adam(fresh.parameters(), lr=restored["outer_lr"])
    meta_step(fresh, fresh_optimizer, fixed_next, restored["method"])
    fresh_difference = max(float((p-q).detach().abs().max()) for p,q in zip(model.parameters(), fresh.parameters()))
    check("fresh_Adam_changes_next_update", fresh_difference > 0)
    return {"checkpoint": rel(path), "saved_update": 20, "next_update": 21,
            "same_model_and_Adam_max_difference": difference, "fresh_Adam_max_difference": fresh_difference,
            "continuous_loss": continuous["loss"], "resumed_loss": restarted["loss"],
            "scope": "fixed saved next four episodes; no augmentation/dropout; functional BN; CPU two threads; RNG restored"}

def official_test_predictions(model, method, task_ids, steps=3):
    result = []
    previous = model.training
    model.eval()
    try:
        for task in task_ids:
            sx = torch.stack([read_image(SMALL / f"Omniglot-test/support/{task}/image_{j}.png") for j in range(5)])
            qx = torch.stack([read_image(SMALL / f"Omniglot-test/query/{task}/image_{j}.png") for j in range(5)])
            weights = adapt(model, sx, labels(5,1), method, steps, track_outer=False)
            with torch.no_grad():
                pred = model.functional_forward(qx, weights).argmax(1)
            result.extend({"task_id":int(task), "query_index":j, "class":int(p)} for j,p in enumerate(pred))
    finally:
        model.train(previous)
    return result

def make_plots(results, example_episode, arms, adaptation):
    sx, sy, qx, qy = example_episode
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.3), constrained_layout=True)
    for row, data in enumerate([sx, qx]):
        for col in range(5):
            axes[row,col].imshow(data[col,0], cmap="gray", vmin=0, vmax=1)
            axes[row,col].set_title(f"local class {col}")
            axes[row,col].set_xticks([]); axes[row,col].set_yticks([])
        axes[row,0].set_ylabel("support" if row == 0 else "query")
    fig.suptitle("One real 5-way 1-shot episode | distinct handwriting")
    fig.savefig(OUT / "real-episode.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4), constrained_layout=True)
    for name in ["maml", "fomaml", "anil"]:
        arm = arms[name]
        axes[0].plot([v["update"] for v in arm["validation"]],
                     [v["loss"] for v in arm["validation"]], marker="o", label=name.upper())
        axes[1].plot([v["steps"] for v in adaptation[name]],
                     [v["accuracy"] for v in adaptation[name]], marker="o", label=name.upper())
    axes[0].set(xlabel="outer update", ylabel="fixed validation query CE", title="40 train / 10 validation classes")
    axes[1].set(xlabel="support adaptation steps", ylabel="validation accuracy", ylim=(0,1),
                title="Same selected checkpoint and 20 episodes")
    axes[2].bar(["MAML", "FOMAML", "ANIL"], [arms[n]["training_seconds"] for n in ["maml","fomaml","anil"]],
                color=["#3577b9","#e59537","#63965a"])
    axes[2].set(ylabel="CPU seconds", title="20 updates, 4 episodes/update\ntraining only; two threads")
    axes[0].legend(); axes[1].legend()
    fig.savefig(OUT / "methods-and-adaptation.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10,4), constrained_layout=True)
    for pool in [5,10,40]:
        a = arms[f"pool{pool}"] if pool < 40 else arms["fomaml"]
        axes[0].plot([v["update"] for v in a["validation"]], [v["accuracy"] for v in a["validation"]],
                     marker="o", label=f"{pool} classes")
    axes[0].set(xlabel="outer update", ylabel="fixed validation accuracy", ylim=(0,1),
                title="FOMAML: 80 episodes for every pool")
    axes[0].legend()
    b = results["batchnorm"]["same_query"]
    w = np.arange(5)
    for offset, (name,key) in enumerate([("five real queries","five_query_group_logits"),
                                       ("query alone","alone_logits"),("four zero companions","zero_companions_logits")]):
        axes[1].bar(w+(offset-1)*.25, b[key], width=.25, label=name)
    axes[1].set(xticks=w, xlabel="local class", ylabel="logit", title="Same query, initial weights")
    axes[1].legend(fontsize=8)
    fig.savefig(OUT / "task-pool-and-batchnorm.png", dpi=160)
    plt.close(fig)
    return [rel(OUT/n) for n in ["real-episode.png","methods-and-adaptation.png","task-pool-and-batchnorm.png"]]

def main():
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(202215)
    initial = copy.deepcopy(Classifier().state_dict())
    acq = json.loads((ROOT / "sources/notes/catalog-meta-learning-workshop-data-acquisition.json").read_text("utf-8"))
    selection = acq["small_selection"]
    train_ids, valid_ids, heldout_ids = [selection[n] for n in ["train_classes","valid_classes","heldout_classes"]]
    plans = {"train40":make_plan(train_ids,84,3015), "validation":make_plan(valid_ids,20,4015),
             "heldout":make_plan(heldout_ids,20,5015),
             "train5":make_plan(train_ids[:5],80,3015), "train10":make_plan(train_ids[:10],80,3015)}
    check("fixed_plan_reproducible", plans["train40"] == make_plan(train_ids,84,3015))
    for name, plan in plans.items():
        check("five_distinct_classes_" + name, all(len(set(ep["classes"])) == 5 for ep in plan))
        check("support_query_files_disjoint_" + name,
              all({r["path"] for r in ep["support"]}.isdisjoint({r["path"] for r in ep["query"]}) for ep in plan))
        check("local_labels_match_order_" + name,
              all([r["label"] for r in ep["support"]] == list(range(5)) and
                  [r["label"] for r in ep["query"]] == list(range(5)) for ep in plan))
    dump(OUT / "episode-plans.json", plans)
    data = {name:materialize(plan) for name,plan in plans.items()}
    results = {"environment":{"python":platform.python_version(),"torch":torch.__version__,
                              "numpy":np.__version__,"device":"cpu","threads":torch.get_num_threads()},
               "source_notebooks":["sources/code/ml2021-hw15.ipynb","sources/code/ml2022-hw15.ipynb"],
               "data":data_and_packing_checks(acq), "scalar_gradients":scalar_examples(),
               "model":model_and_source_checks(initial,data["train40"]),
               "batchnorm":batchnorm_checks(initial,data["train40"]),
               "protocol":{"seed":202215,"updates":20,"meta_batch":4,"inner_steps_train":1,
                           "inner_steps_validation":3,"inner_lr":0.4,"outer_lr":0.001,
                           "query_BN":"current query batch within each episode",
                           "augmentation":False,"selection":"lowest fixed-validation CE at updates 5/10/15/20",
                           "split":"40/10/10 distinct base characters, all sampled from the 2022 background set",
                           "plans":rel(OUT/"episode-plans.json")}}
    dump(OUT / "core-checks.json", {**results,"checks":CHECKS})
    arms, models, states, adaptation = {}, {}, {}, {}
    for method in ["maml","fomaml","anil"]:
        arms[method], models[method], states[method] = train_arm(
            method,initial,data["train40"],data["validation"],method)
    for size in [5,10]:
        name = f"pool{size}"
        arms[name], _, _ = train_arm("fomaml",initial,data[f"train{size}"],data["validation"],name)
    # Use held-out background characters only after checkpoint selection.
    for method in ["maml","fomaml","anil"]:
        arms[method]["heldout"] = evaluate(models[method],data["heldout"],method,3)
        adaptation[method] = [{"steps":steps, **evaluate(models[method],data["validation"],method,steps)}
                              for steps in [0,1,3,5]]
        check("finite_history_" + method, all(math.isfinite(r["loss"]) for r in arms[method]["history"]))
        check("heldout_query_count_" + method, arms[method]["heldout"]["query_images"] == 100)
    results["checkpoint"] = checkpoint_check(states["fomaml"],data["train40"][80:84])
    records = official_test_predictions(models["fomaml"],"fomaml",selection["official_test_tasks"],steps=3)
    expected = [(int(task),j) for task in selection["official_test_tasks"] for j in range(5)]
    shuffled = records.copy()
    random.Random(606).shuffle(shuffled)
    csv_path = write_predictions(shuffled,expected,OUT/"official-six-tasks.csv")
    with csv_path.open(encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    check("CSV_30_rows",len(rows) == 30)
    check("CSV_ordered_ids", [int(r["id"]) for r in rows] == list(range(30)))
    check("CSV_predictions_match_keys", all(int(row["class"]) == next(r["class"] for r in records
          if 5*r["task_id"]+r["query_index"] == int(row["id"])) for row in rows))
    rejected = {}
    for name,bad in [("duplicate",records+[records[0]]),("missing",records[:-1]),
                     ("out_of_range",[dict(records[0],**{"class":5})]+records[1:])]:
        try:
            write_predictions(bad,expected,OUT/f"should-not-write-{name}.csv")
            rejected[name] = False
        except ValueError:
            rejected[name] = True
        check("writer_rejects_" + name,rejected[name])
    results["arms"], results["adaptation"] = arms,adaptation
    results["official_test"] = {"tasks":6,"query_images":30,"support_adaptation_steps":3,
                                "selected_method":"fomaml","query_labels_available":False,
                                "records":records,"predicted_counts":dict(Counter(r["class"] for r in records)),
                                "csv":rel(csv_path),"writer_rejections":rejected}
    nb=json.loads((ROOT/"sources/code/ml2022-hw15.ipynb").read_text("utf-8"))
    source_outputs=[]
    for i,c in enumerate(nb["cells"]):
        for output in c.get("outputs",[]):
            text=output.get("text",[])
            if isinstance(text,list):text="".join(text)
            if text and ("Loss" in text or "Validation accuracy" in text):
                source_outputs.append({"cell":i,"text":text})
    results["source2022_saved_training_outputs"]=source_outputs
    results["plots"]=make_plots(results,data["train40"][0],arms,adaptation)
    results["elapsed_seconds"]=time.perf_counter()-start
    results["checks"]=CHECKS
    results["check_count"]=len(CHECKS)
    results["all_passed"]=all(c["passed"] for c in CHECKS)
    dump(OUT/"checks.json",results)
    print(json.dumps({"result":rel(OUT/"checks.json"),"checks":len(CHECKS),"all_passed":results["all_passed"],
                      "elapsed_seconds":results["elapsed_seconds"],"plots":results["plots"]}),flush=True)

if __name__ == "__main__":
    main()
