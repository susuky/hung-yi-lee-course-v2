"""ML2021 HW10: pixel budgets, original FGSM, projected attacks and PNG transfer.
Run: .qa/torch-env/Scripts/python.exe experiments/adversarial_attack_workshop.py
The supplied 200 CIFAR-10 PNGs and three pinned pretrained models are used on CPU.
"""
from __future__ import annotations
import ast
import csv
import importlib.metadata
import io
import json
import math
import tarfile
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from pytorchcv.models import resnet_cifar

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sources/data/ml2021-hw10/data"
OUT = ROOT / "experiments/output/adversarial-attack-workshop"
FIG = ROOT / "assets/experiments/adversarial-attack-workshop"
MEAN = torch.tensor([.491, .482, .447]).view(1, 3, 1, 1)
STD = torch.tensor([.202, .199, .201]).view(1, 3, 1, 1)
EPS = 8 / 255
ALPHA = .8 / 255
NAMES = ["resnet110_cifar10", "resnet20_cifar10", "resnet56_cifar10"]
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


class PixelModel(nn.Module):
    """Keep images in [0,1]; put the official normalization inside the graph."""
    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.register_buffer("mean", MEAN.clone())
        self.register_buffer("std", STD.clone())

    def forward(self, pixels):
        return self.base((pixels - self.mean) / self.std)


def load_models():
    manifest = json.loads((ROOT / "sources/notes/catalog-adversarial-model-acquisition.json").read_text("utf-8"))
    by_name = {r["name"]: r for r in manifest["models"]}
    models = {}
    for name in NAMES:
        base = getattr(resnet_cifar, name)(pretrained=False)
        state = torch.load(ROOT / by_name[name]["path"], map_location="cpu", weights_only=True)
        base.load_state_dict(state, strict=True)
        model = PixelModel(base).eval()
        model.requires_grad_(False)
        models[name] = model
    return models, manifest


def load_images(root=DATA):
    folders = sorted(p for p in root.iterdir() if p.is_dir())
    if [p.name for p in folders] != CLASSES:
        raise ValueError("Class folders must match the official CIFAR-10 class order")
    names, labels, images = [], [], []
    for label, folder in enumerate(folders):
        files = sorted(folder.glob("*.png"))
        if len(files) != 20:
            raise ValueError("Expected exactly 20 PNGs per class")
        for path in files:
            with Image.open(path) as im:
                if im.mode != "RGB" or im.size != (32, 32):
                    raise ValueError("Expected RGB 32 by 32 images")
                images.append(np.asarray(im).copy())
            names.append(path.relative_to(root).as_posix())
            labels.append(label)
    raw = np.stack(images)
    pixels = torch.from_numpy(raw).permute(0, 3, 1, 2).float() / 255
    return pixels, torch.tensor(labels), names, raw


def original_fgsm():
    notebook = json.loads((ROOT / "sources/code/ml2021-hw10.ipynb").read_text("utf-8"))
    for cell_index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "fgsm":
                module = ast.Module(body=[node], type_ignores=[])
                ast.fix_missing_locations(module)
                scope = {"torch": torch, "epsilon": EPS / STD.squeeze(0)}
                exec(compile(module, str(ROOT / "sources/code/ml2021-hw10.ipynb"), "exec"), scope)
                return scope["fgsm"], cell_index, ast.get_source_segment(source, node)
    raise ValueError("Original FGSM definition was not found")


def attack_pixels(models, x, y, *, epsilon=EPS, alpha=ALPHA, steps=20):
    """Untargeted, equal mean CE; project to the fixed x0 box and pixel domain."""
    if not models or steps < 1 or epsilon < 0 or alpha < 0:
        raise ValueError("Expected models, positive steps and nonnegative budgets")
    if any(m.training for m in models):
        raise ValueError("Set every proxy to eval before attacking")
    x0 = x.detach().clone()
    lo, hi = (x0 - epsilon).clamp(0, 1), (x0 + epsilon).clamp(0, 1)
    adv = x0.clone()
    history = []
    for step in range(steps):
        with torch.enable_grad():
            adv.requires_grad_(True)
            loss = torch.stack([F.cross_entropy(m(adv), y) for m in models]).mean()
            grad, = torch.autograd.grad(loss, adv)
        with torch.no_grad():
            proposed = adv + alpha * grad.sign()
            adv = torch.maximum(lo, torch.minimum(hi, proposed)).detach()
            history.append({"step": step + 1, "loss_before_update": float(loss),
                            "max_pixel_delta_after_update": float((adv - x0).abs().max() * 255)})
    return adv, history


@torch.no_grad()
def logits_batched(model, x, batch_size=8):
    return torch.cat([model(x[i:i + batch_size]) for i in range(0, len(x), batch_size)])


def score_logits(logits, y, clean_logits=None):
    pred = logits.argmax(1)
    correct = pred.eq(y)
    row = {"n": len(y), "correct": int(correct.sum()), "accuracy": float(correct.double().mean()),
           "mean_ce": float(F.cross_entropy(logits.double(), y))}
    if clean_logits is not None:
        clean_ok = clean_logits.argmax(1).eq(y)
        denominator = int(clean_ok.sum())
        changed = int((clean_ok & ~correct).sum())
        row.update({"originally_correct": denominator, "new_errors_among_originally_correct": changed,
                    "attack_success_rate": changed / denominator if denominator else None,
                    "originally_wrong_now_correct": int((~clean_ok & correct).sum())})
    return row


def png_array(x):
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite image")
    return torch.round(x.detach().clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def array_pixels(arrays):
    return torch.from_numpy(arrays.copy()).permute(0, 3, 1, 2).float() / 255


def write_and_reload(arrays, names, expected_names, folder):
    """Pair arrays with their own filenames and reject incomplete/duplicate output."""
    if len(arrays) != len(names) or len(set(names)) != len(names):
        raise ValueError("Image/name count or uniqueness mismatch")
    if set(names) != set(expected_names):
        raise ValueError("Missing or unexpected filenames")
    mapping = dict(zip(names, arrays))
    folder.mkdir(parents=True, exist_ok=True)
    for name in expected_names:
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or rel.suffix.lower() != ".png":
            raise ValueError("Expected a relative PNG path")
        array = mapping[name]
        if array.dtype != np.uint8 or array.shape != (32, 32, 3):
            raise ValueError("Expected uint8 RGB 32 by 32 arrays")
        path = folder / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(path)
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob("*.png")}
    if actual != set(expected_names):
        raise ValueError("Output folder contains extra/missing PNGs")
    reloaded = []
    for name in expected_names:
        with Image.open(folder / name) as im:
            if im.mode != "RGB" or im.size != (32, 32):
                raise ValueError("Reloaded PNG format changed")
            reloaded.append(np.asarray(im).copy())
    reloaded = np.stack(reloaded)
    if not np.array_equal(reloaded, np.stack([mapping[n] for n in expected_names])):
        raise ValueError("PNG round-trip changed pixels")
    return reloaded


def archive_pngs(folder, expected_names, destination):
    with tarfile.open(destination, "w:gz") as tar:
        for name in expected_names:
            tar.add(folder / name, arcname=name)
    with tarfile.open(destination, "r:gz") as tar:
        entries = tar.getmembers()
        if len(entries) != len(expected_names) or {e.name for e in entries} != set(expected_names):
            raise ValueError("Archive names do not match the 200 expected paths")
        if not all(e.isfile() for e in entries):
            raise ValueError("Archive must contain PNG files only")
        for entry in entries:
            with Image.open(io.BytesIO(tar.extractfile(entry).read())) as im:
                if im.mode != "RGB" or im.size != (32, 32):
                    raise ValueError("Invalid archived image")
    return {"path": destination.relative_to(ROOT).as_posix(), "png_count": len(entries),
            "bytes": destination.stat().st_size, "root_classes": sorted({n.split("/")[0] for n in expected_names})}


def numerical_examples(fgsm):
    result = {}
    std = STD.double().flatten()
    normalized_eps = 8 / (255 * std)
    result["units"] = {"mean": MEAN.flatten().tolist(), "std": STD.flatten().tolist(),
                       "epsilon_pixels": 8, "epsilon_01": EPS,
                       "epsilon_normalized": normalized_eps.tolist(),
                       "alpha_01": ALPHA, "alpha_normalized": (.8 / (255 * std)).tolist(),
                       "wrong_uniform_normalized_epsilon_pixel_effect": (EPS * std * 255).tolist()}
    linear = nn.Linear(2, 2, bias=False).double()
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[2., -1.], [-1., 3.]], dtype=torch.double))
    x = torch.tensor([[.5, .25]], dtype=torch.double, requires_grad=True)
    y = torch.tensor([0])
    logits = linear(x)
    loss = F.cross_entropy(logits, y)
    grad, = torch.autograd.grad(loss, x)
    attacked = x.detach() + .1 * grad.sign()
    result["linear_fgsm"] = {"x": x.tolist(), "logits": logits.tolist(), "loss": float(loss.detach()),
                             "gradient": grad.tolist(), "adversarial": attacked.tolist(),
                             "attacked_logits": linear(attacked).tolist(),
                             "attacked_loss": float(F.cross_entropy(linear(attacked), y).detach())}
    x0 = torch.tensor([.98, .02, .5], dtype=torch.double)
    proposal = x0 + torch.tensor([.06, -.06, .08], dtype=torch.double)
    projected = torch.maximum((x0 - EPS).clamp(0, 1), torch.minimum((x0 + EPS).clamp(0, 1), proposal))
    result["projection"] = {"x0": x0.tolist(), "proposal": proposal.tolist(), "projected": projected.tolist(),
                            "raw_pixel_delta": ((projected - x0) * 255).tolist(),
                            "steps": [{"step": t, "moving_center_delta_pixels": .8 * t,
                                       "fixed_center_delta_pixels": min(.8 * t, 8)} for t in range(1, 21)]}

    class Boundary(nn.Module):
        def __init__(self, threshold):
            super().__init__()
            self.threshold = threshold
        def forward(self, x):
            value = x.flatten(1).mean(1)
            return torch.stack([self.threshold - value, torch.zeros_like(value)], 1)

    model = Boundary(1.01)
    original = torch.tensor([[[[253 / 255]]]], dtype=torch.double)
    out = fgsm(model, original, y, F.cross_entropy, EPS).detach()
    stages = {"clean": original, "raw_attack": out, "clipped": out.clamp(0, 1),
              "quantized": torch.round(out.clamp(0, 1) * 255) / 255}
    result["preclip_counterexample"] = {name: {"pixel": float(a.item() * 255),
        "pred": int(model(a).argmax(1)), "loss": float(F.cross_entropy(model(a), y))}
        for name, a in stages.items()}
    quant_model = Boundary(128.25 / 255)
    a = torch.tensor([[[[128.49 / 255]]]], dtype=torch.double)
    q = torch.round(a * 255) / 255
    result["quantization_counterexample"] = {"threshold_raw_pixel": 128.25, "before_pixel": 128.49,
        "before_pred": int(quant_model(a).argmax(1)), "after_pixel": float(q.item() * 255),
        "after_pred": int(quant_model(q).argmax(1))}
    grad_model = nn.Linear(1, 2, bias=False).double()
    with torch.no_grad():
        grad_model.weight.copy_(torch.tensor([[1.], [-1.]], dtype=torch.double))
    gx = torch.tensor([[.25]], dtype=torch.double)
    fgsm(grad_model, gx, y, F.cross_entropy, .1)
    first = grad_model.weight.grad.detach().clone()
    fgsm(grad_model, gx, y, F.cross_entropy, .1)
    second = grad_model.weight.grad.detach().clone()
    grad_model.zero_grad(set_to_none=True)
    leaf = gx.detach().clone().requires_grad_()
    torch.autograd.grad(F.cross_entropy(grad_model(leaf), y), leaf)
    result["gradient_state"] = {"first_parameter_gradient": first.tolist(),
        "second_parameter_gradient": second.tolist(), "second_equals_twice_first": bool(torch.allclose(second, 2 * first)),
        "after_autograd_grad_parameter_grad_is_none": grad_model.weight.grad is None,
        "original_x": gx.tolist(), "original_x_grad_is_none": gx.grad is None}

    def ensemble_value(kind):
        u = torch.tensor(0., dtype=torch.double, requires_grad=True)
        z = [torch.stack([4 + 5 * u, 0 * u]).view(1, 2),
             torch.stack([-2 - u, 0 * u]).view(1, 2)]
        if kind == "mean_ce":
            objective = torch.stack([F.cross_entropy(t, y) for t in z]).mean()
        elif kind == "ce_mean_logits":
            objective = F.cross_entropy(torch.stack(z).mean(0), y)
        else:
            probability = torch.stack([t.softmax(1) for t in z]).mean(0)[0, 0]
            objective = -probability.log()
        gradient, = torch.autograd.grad(objective, u)
        return {"loss": float(objective.detach()), "gradient": float(gradient)}
    result["ensemble_objectives"] = {kind: ensemble_value(kind) for kind in
        ["mean_ce", "ce_mean_logits", "negative_log_mean_probability"]}
    clean = torch.tensor([[2., 0.], [2., 0.], [2., 0.], [0., 2.], [0., 2.]])
    adv = torch.tensor([[0., 2.], [2., 0.], [0., 2.], [0., 2.], [2., 0.]])
    result["metric_denominators"] = score_logits(adv, torch.zeros(5, dtype=torch.long), clean)
    u = np.array([0], dtype=np.uint8)
    v = np.array([255], dtype=np.uint8)
    result["uint8_subtraction"] = {"uint8_abs": int(np.abs(u - v)[0]),
                                  "int16_abs": int(np.abs(u.astype(np.int16) - v.astype(np.int16))[0])}
    assert result["preclip_counterexample"]["raw_attack"]["pred"] == 1
    assert result["preclip_counterexample"]["quantized"]["pred"] == 0
    assert result["quantization_counterexample"]["before_pred"] != result["quantization_counterexample"]["after_pred"]
    assert result["gradient_state"]["second_equals_twice_first"]
    assert result["gradient_state"]["after_autograd_grad_parameter_grad_is_none"]
    assert result["metric_denominators"]["attack_success_rate"] == 2 / 3
    assert result["ensemble_objectives"]["mean_ce"]["gradient"] > 0
    assert result["ensemble_objectives"]["ce_mean_logits"]["gradient"] < 0
    return result


def image_grid(clean_u8, attacks, labels, predictions):
    # One predetermined image from each of the ten classes.
    fig, axes = plt.subplots(10, 5, figsize=(12, 21), constrained_layout=True)
    methods = ["fgsm", "ifgsm20", "ensemble20"]
    for row in range(10):
        i = row * 2
        axes[row, 0].imshow(clean_u8[i], interpolation="nearest")
        axes[row, 0].set_title("clean: " + CLASSES[int(labels[i])], fontsize=10)
        for col, method in enumerate(methods, 1):
            axes[row, col].imshow(attacks[method][i], interpolation="nearest")
            pred = predictions[method]["resnet110_cifar10"][i]
            axes[row, col].set_title(method + ": " + CLASSES[pred], fontsize=9)
        delta = attacks["ensemble20"][i].astype(np.float32) - clean_u8[i].astype(np.float32)
        axes[row, 4].imshow(np.clip(.5 + delta / 16, 0, 1), interpolation="nearest")
        axes[row, 4].set_title("delta / 16 + 0.5", fontsize=9)
        for ax in axes[row]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Fixed 20-image subset: first of two images per class\nLabels above attacked images: ResNet-110 prediction; delta display maps -8..8 to 0..1", fontsize=12)
    fig.savefig(FIG / "real-image-attacks.png", dpi=110)
    plt.close(fig)


def transfer_heatmap(subset_results):
    rows = ["clean", "fgsm", "ifgsm20", "ensemble20"]
    values = np.array([[subset_results[m][n]["correct"] for n in NAMES] for m in rows])
    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    im = ax.imshow(values, vmin=0, vmax=20, cmap="YlGnBu")
    for i in range(4):
        for j in range(3):
            ax.text(j, i, f"{values[i,j]}/20\n{100*values[i,j]/20:.0f}%", ha="center", va="center",
                    color="white" if values[i,j] > 12 else "black", fontsize=12)
    ax.set_xticks(range(3), ["ResNet-110\nproxy 1", "ResNet-20\nproxy 2", "ResNet-56\nheld out"])
    ax.set_yticks(range(4), rows)
    ax.set_title("Accuracy after PNG round-trip on the same 20 images")
    fig.colorbar(im, ax=ax, label="Correct predictions out of 20")
    fig.savefig(FIG / "transfer-matrix.png", dpi=140)
    plt.close(fig)


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(2021)
    np.random.seed(2021)
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    fgsm, cell, source = original_fgsm()
    results = {"source_notebook": "sources/code/ml2021-hw10.ipynb", "fgsm_cell_index": cell,
               "device": "cpu", "cpu_threads": 2, "seed": 2021,
               "versions": {p: importlib.metadata.version(p) for p in ["torch", "pytorchcv", "numpy", "Pillow", "matplotlib"]}}
    results["numerical_examples"] = numerical_examples(fgsm)
    print(json.dumps({"phase": "arithmetic_done", "source_cell": cell}), flush=True)
    models, manifest = load_models()
    x, y, names, clean_u8 = load_images()
    snapshots = {name: {k: v.clone() for k, v in model.state_dict().items()} for name, model in models.items()}
    results["data"] = {"count": len(x), "shape": list(x.shape), "classes": CLASSES,
                       "counts": torch.bincount(y).tolist(), "first_class_filename_order": names[:20],
                       "model_manifest": "sources/notes/catalog-adversarial-model-acquisition.json",
                       "models": [{"name": r["name"], "parameters": r["parameters"], "weights": r["path"]} for r in manifest["models"]]}
    clean_logits = {name: logits_batched(model, x) for name, model in models.items()}
    original_raw = []
    for i in range(0, len(x), 8):
        normalized = (x[i:i+8] - MEAN) / STD
        attacked = fgsm(models[NAMES[0]].base, normalized, y[i:i+8], F.cross_entropy, EPS / STD.squeeze(0))
        original_raw.append((attacked.detach() * STD + MEAN))
    original_raw = torch.cat(original_raw)
    clipped = original_raw.clamp(0, 1)
    pure_pixel, _ = attack_pixels([models[NAMES[0]]], x[:8], y[:8], alpha=EPS, steps=1)
    results["normalization_equivalence_first_batch"] = {
        "n": 8, "maximum_absolute_difference": float((pure_pixel - clipped[:8]).abs().max())}
    arrays = png_array(clipped)
    exported = write_and_reload(arrays, names, names, OUT / "fgsm")
    quantized = array_pixels(exported)
    delta = np.abs(exported.astype(np.int16) - clean_u8.astype(np.int16))
    results["full_200"] = {"clean": {n: score_logits(v, y) for n, v in clean_logits.items()},
        "original_fgsm_before_pixel_clip": score_logits(logits_batched(models[NAMES[0]], original_raw), y, clean_logits[NAMES[0]]),
        "fgsm_after_pixel_clip": score_logits(logits_batched(models[NAMES[0]], clipped), y, clean_logits[NAMES[0]]),
        "raw_attack_pixel_min": float(original_raw.min()*255), "raw_attack_pixel_max": float(original_raw.max()*255),
        "out_of_domain_scalar_count": int(((original_raw < 0) | (original_raw > 1)).sum()),
        "max_uint8_delta": int(delta.max()), "images_with_delta_over_8": int((delta.reshape(200, -1).max(1) > 8).sum())}
    full_quantized_logits = {n: logits_batched(m, quantized) for n, m in models.items()}
    results["full_200"]["fgsm_png"] = {n: score_logits(v, y, clean_logits[n]) for n, v in full_quantized_logits.items()}
    results["archive"] = archive_pngs(OUT / "fgsm", names, OUT / "fgsm.tgz")
    assert int(delta.max()) <= 8
    with (OUT / "full-200-predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "max_pixel_delta"] + [f"clean_{n}" for n in NAMES] + [f"fgsm_png_{n}" for n in NAMES])
        for i, name in enumerate(names):
            writer.writerow([name, int(y[i]), int(delta[i].max())] +
                [int(clean_logits[n][i].argmax()) for n in NAMES] +
                [int(full_quantized_logits[n][i].argmax()) for n in NAMES])
    print(json.dumps({"phase": "full_200_done", "results": results["full_200"], "archive": results["archive"]}), flush=True)
    subset_indices = [i for label in range(10) for i in torch.where(y == label)[0][:2].tolist()]
    xs, ys = x[subset_indices], y[subset_indices]
    subset_names = [names[i] for i in subset_indices]
    subset_clean = clean_u8[subset_indices]
    subset = {"clean": {n: score_logits(v[subset_indices], ys) for n, v in clean_logits.items()}}
    attack_arrays = {"fgsm": exported[subset_indices]}
    histories = {}
    for method, proxies in [("ifgsm20", [models[NAMES[0]]]),
                             ("ensemble20", [models[NAMES[0]], models[NAMES[1]]])]:
        batches = []
        for i in range(0, len(xs), 8):
            attacked, history = attack_pixels(proxies, xs[i:i+8], ys[i:i+8], steps=20, alpha=ALPHA)
            batches.append(attacked)
            histories.setdefault(method, []).append({"batch_start": i, "n": len(xs[i:i+8]), "history": history})
        attacked = torch.cat(batches)
        initial_arrays = png_array(attacked)
        attack_arrays[method] = write_and_reload(initial_arrays, subset_names, subset_names, OUT / method)
        print(json.dumps({"phase": method + "_done", "n": len(xs)}), flush=True)
    predictions = {}
    for method, images in attack_arrays.items():
        predictions[method] = {}
        subset[method] = {}
        tensors = array_pixels(images)
        differences = np.abs(images.astype(np.int16) - subset_clean.astype(np.int16))
        for n, model in models.items():
            logits = logits_batched(model, tensors)
            subset[method][n] = score_logits(logits, ys, clean_logits[n][subset_indices])
            predictions[method][n] = logits.argmax(1).tolist()
        assert int(differences.max()) <= 8
        subset[method]["pixel_constraints"] = {"max_uint8_delta": int(differences.max()),
            "over_budget_images": int((differences.reshape(20, -1).max(1) > 8).sum())}
    results["subset_20"] = {"selection": "first two lexicographically sorted filenames per class, fixed before attack",
        "indices": subset_indices, "names": subset_names, "labels": ys.tolist(),
        "epsilon_pixels": 8, "alpha_pixels": .8, "steps_iterative": 20,
        "ensemble_objective": "equal arithmetic mean of two per-model mean cross-entropies",
        "proxy_models": NAMES[:2], "held_out_model": NAMES[2], "metrics": subset,
        "predictions": predictions, "histories": histories}
    with (OUT / "subset-20-predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label"] + [f"{method}_{n}" for method in attack_arrays for n in NAMES])
        for i, name in enumerate(subset_names):
            writer.writerow([name, int(ys[i])] + [predictions[m][n][i] for m in attack_arrays for n in NAMES])
    results["state_checks"] = {}
    for name, model in models.items():
        unchanged = all(torch.equal(value, snapshots[name][key]) for key, value in model.state_dict().items())
        results["state_checks"][name] = {"training": model.training, "all_parameters_and_buffers_unchanged": unchanged,
            "parameter_gradient_count": sum(p.grad is not None for p in model.parameters())}
        assert unchanged and not model.training and results["state_checks"][name]["parameter_gradient_count"] == 0
    image_grid(subset_clean, attack_arrays, ys, predictions)
    transfer_heatmap(subset)
    np.savez_compressed(OUT / "attack-arrays.npz", clean_uint8=clean_u8, fgsm_uint8=exported,
        subset_indices=np.array(subset_indices), ifgsm_uint8=attack_arrays["ifgsm20"],
        ensemble_uint8=attack_arrays["ensemble20"])
    results["figures"] = ["assets/experiments/adversarial-attack-workshop/real-image-attacks.png",
                           "assets/experiments/adversarial-attack-workshop/transfer-matrix.png"]
    results["elapsed_seconds"] = time.perf_counter() - started
    (OUT / "checks.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (ROOT / "experiments/requirements-adversarial-attack.txt").write_text(
        "\n".join(f"{k}=={v}" for k, v in results["versions"].items()) + "\n", encoding="utf-8")
    print(json.dumps({"phase": "complete", "elapsed_seconds": results["elapsed_seconds"],
        "subset_metrics": subset, "state_checks": results["state_checks"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
