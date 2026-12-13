"""ML2021 HW10 English: reproduce the TA loop and compare pixel-domain projection.
Run from the repository:
.qa/torch-env/Scripts/python.exe experiments/adversarial_attack_workshop_english2021.py
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments import adversarial_attack_workshop as base

OUT = ROOT / "experiments/output/adversarial-attack-workshop-english2021"
FIG = ROOT / "assets/figures/adversarial-attack-workshop-english2021"
MODEL_NAMES = base.NAMES
METHODS = ("fgsm", "ta_ifgsm", "pixel_ifgsm")
METHOD_LABELS = {"fgsm": "FGSM", "ta_ifgsm": "TA I-FGSM", "pixel_ifgsm": "Domain I-FGSM"}
COLORS = {"fgsm": "#8c6bb1", "ta_ifgsm": "#c65b22", "pixel_ifgsm": "#157a6e"}


def selected_data(images_per_class=20):
    pixels, labels, names, raw = base.load_images()
    index = [i for c in range(10) for i in torch.where(labels == c)[0].tolist()[:images_per_class]]
    return pixels[index], labels[index], [names[i] for i in index], raw[index]


def ta_ifgsm(model, x, y, fgsm, *, epsilon, alpha, steps):
    """The completed loop visible at 38:28: the original input stays the center."""
    x_adv = x.detach().clone()
    for _ in range(steps):
        x_adv = fgsm(model, x_adv, y, F.cross_entropy, alpha)
        x_adv = torch.minimum(torch.maximum(x_adv, x - epsilon), x + epsilon)
    return x_adv.detach()



def domain_ifgsm(model, x, y, fgsm, *, epsilon, alpha, steps):
    """Same normalized-coordinate updates; intersect with the image domain every step."""
    lower = torch.maximum(x - epsilon, -base.MEAN / base.STD)
    upper = torch.minimum(x + epsilon, (1 - base.MEAN) / base.STD)
    x_adv = x.detach().clone()
    for _ in range(steps):
        x_adv = fgsm(model, x_adv, y, F.cross_entropy, alpha)
        x_adv = torch.minimum(torch.maximum(x_adv, lower), upper)
    return x_adv.detach()


def image_stats(pixels, original, raw_original):
    values = pixels.detach() * 255
    rounded = base.png_array(pixels)
    return {
        "raw_pixel_min": float(values.min()),
        "raw_pixel_max": float(values.max()),
        "out_of_domain_components": int(((values < 0) | (values > 255)).sum()),
        "max_float_delta_pixels": float((values - original * 255).abs().max()),
        "max_png_delta_pixels": int(np.abs(rounded.astype(np.int16) - raw_original.astype(np.int16)).max()),
        "clipping_mean_abs_change_pixels": float((pixels.clamp(0, 1) - pixels).abs().mean() * 255),
        "rounding_mean_abs_change_pixels": float((base.array_pixels(rounded) - pixels.clamp(0, 1)).abs().mean() * 255),
    }


def make_trace(model, x, y, name, out, *, epsilon_pixels, alpha_pixels, steps, legal_each_step):
    """Show every iterate for one real bird image; save selected PNG stages."""
    label = "pixel_ifgsm" if legal_each_step else "ta_ifgsm"
    mean, std = base.MEAN, base.STD
    z0 = (x - mean) / std
    eps, alpha = epsilon_pixels / 255 / std, alpha_pixels / 255 / std
    lo, hi = z0 - eps, z0 + eps
    if legal_each_step:
        lo = torch.maximum(lo, -mean / std)
        hi = torch.minimum(hi, (1 - mean) / std)
    z = z0.detach().clone()
    previous_sign = None
    rows = []
    save_steps = sorted(set([0, 1, min(5, steps), min(10, steps), steps]))
    directory = out / "trace" / label
    directory.mkdir(parents=True, exist_ok=True)
    for step in range(steps + 1):
        z = z.detach().requires_grad_(True)
        logits = model.base(z)
        loss = F.cross_entropy(logits, y)
        grad, = torch.autograd.grad(loss, z)
        sign = grad.sign()
        raw_pixels = z.detach() * std + mean
        png = base.png_array(raw_pixels)
        with torch.no_grad():
            png_logits = model(base.array_pixels(png))
            png_probability = png_logits.softmax(1)[0]
            raw_probability = logits.detach().softmax(1)[0]
        row = {
            "step": step, "loss": float(loss.detach()),
            "true_probability": float(raw_probability[y.item()]),
            "prediction": base.CLASSES[int(logits.detach().argmax(1))],
            "png_prediction": base.CLASSES[int(png_logits.argmax(1))],
            "png_top_probability": float(png_probability.max()),
            "png_true_probability": float(png_probability[y.item()]),
            "max_delta_pixels": float(((raw_pixels - x).abs() * 255).max()),
            "raw_min": float(raw_pixels.min() * 255),
            "raw_max": float(raw_pixels.max() * 255),
            "outside_count": int(((raw_pixels < 0) | (raw_pixels > 1)).sum()),
            "sign_changed_fraction": None if previous_sign is None else float((sign != previous_sign).double().mean()),
        }
        if step in save_steps:
            path = directory / f"step-{step:02d}.png"
            Image.fromarray(png[0]).save(path)
            row["png_path"] = path.relative_to(ROOT).as_posix()
        rows.append(row)
        previous_sign = sign.detach()
        z = torch.minimum(torch.maximum(z.detach() + alpha * sign, lo), hi)
    return {"name": name, "method": label, "rows": rows}, raw_pixels


def run_suite(models, pixels, labels, names, out=OUT, *, epsilon_pixels=8, alpha_pixels=.8, steps=20, batch_size=8):
    """No training: all attack derivatives are with respect to image inputs."""
    start = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fgsm, cell_index, _ = base.original_fgsm()
    proxy = models[MODEL_NAMES[0]]
    original_raw = base.png_array(pixels)
    original_logits = {name: base.logits_batched(model, pixels, batch_size) for name, model in models.items()}
    result = {
        "parameters": {"epsilon_pixels": epsilon_pixels, "alpha_pixels": alpha_pixels, "steps": steps,
                       "batch_size": batch_size, "count": len(pixels), "images_per_class": len(pixels) // 10},
        "source": {"official_notebook": "sources/code/ml2021-hw10.ipynb", "fgsm_zero_based_cell": cell_index,
                   "completed_ifgsm_video_second": 2308, "data": str(base.DATA.relative_to(ROOT)).replace("\\", "/"),
                   "model_manifest": "sources/notes/catalog-adversarial-model-acquisition.json"},
        "models": MODEL_NAMES, "names": names,
        "clean": {name: base.score_logits(logits, labels) for name, logits in original_logits.items()},
        "methods": {}, "traces": {}, "boundary_traces": {},
    }
    eps, alpha = epsilon_pixels / 255, alpha_pixels / 255
    attack_outputs = {}
    for method in METHODS:
        chunks = []
        raw_logit_chunks = []
        method_start = time.perf_counter()
        for index in range(0, len(pixels), batch_size):
            x = pixels[index:index + batch_size]
            y = labels[index:index + batch_size]
            z = (x - base.MEAN) / base.STD
            if method == "fgsm":
                adv_z = fgsm(proxy.base, z, y, F.cross_entropy, eps / base.STD)
                adv = adv_z.detach() * base.STD + base.MEAN
            elif method == "ta_ifgsm":
                adv_z = ta_ifgsm(proxy.base, z, y, fgsm, epsilon=eps / base.STD,
                                 alpha=alpha / base.STD, steps=steps)
                adv = adv_z * base.STD + base.MEAN
            else:
                adv_z = domain_ifgsm(proxy.base, z, y, fgsm, epsilon=eps / base.STD,
                                     alpha=alpha / base.STD, steps=steps)
                adv = adv_z * base.STD + base.MEAN
            with torch.no_grad():
                raw_logit_chunks.append(proxy.base(adv_z))
            chunks.append(adv.detach())
        attack = torch.cat(chunks)
        attack_outputs[method] = attack
        arrays = base.png_array(attack)
        folder = out / "png" / method
        reloaded = base.write_and_reload(arrays, names, names, folder)
        saved_pixels = base.array_pixels(reloaded)
        raw_logits = torch.cat(raw_logit_chunks)
        clipped_logits = base.logits_batched(proxy, attack.clamp(0, 1), batch_size)
        png_logits = {name: base.logits_batched(model, saved_pixels, batch_size) for name, model in models.items()}
        method_result = {
            "raw_proxy": base.score_logits(raw_logits, labels, original_logits[MODEL_NAMES[0]]),
            "clipped_proxy": base.score_logits(clipped_logits, labels, original_logits[MODEL_NAMES[0]]),
            "png": {name: base.score_logits(logits, labels, original_logits[name]) for name, logits in png_logits.items()},
            "pixels": image_stats(attack, pixels, original_raw),
            "png_folder": folder.relative_to(ROOT).as_posix(),
            "png_reload_max_difference": int(np.abs(arrays.astype(np.int16) - reloaded.astype(np.int16)).max()),
            "seconds": time.perf_counter() - method_start,
        }
        if method != "fgsm":
            method_result["archive"] = base.archive_pngs(folder, names, out / f"{method}.tgz")
        result["methods"][method] = method_result
        print(method, "n=",len(pixels), "raw=", method_result["raw_proxy"]["correct"],
              "png=", [r["correct"] for r in method_result["png"].values()],
              "seconds=", round(method_result["seconds"], 2), flush=True)
    difference = attack_outputs["ta_ifgsm"] - attack_outputs["pixel_ifgsm"]
    result["comparison"] = {
        "mean_float_difference_pixels": float(difference.abs().mean() * 255),
        "max_float_difference_pixels": float(difference.abs().max() * 255),
        "different_png_components": int((base.png_array(attack_outputs["ta_ifgsm"]) != base.png_array(attack_outputs["pixel_ifgsm"])).sum()),
    }
    bird_index = names.index("bird/bird1.png")
    for method in ("ta_ifgsm", "pixel_ifgsm"):
        trace, final_pixels = make_trace(proxy, pixels[bird_index:bird_index+1], labels[bird_index:bird_index+1],
            names[bird_index], out, epsilon_pixels=epsilon_pixels, alpha_pixels=alpha_pixels, steps=steps,
            legal_each_step=(method == "pixel_ifgsm"))
        trace["single_vs_batch_max_difference_pixels"] = float(
            (final_pixels - attack_outputs[method][bird_index:bird_index+1]).abs().max() * 255)
        result["traces"][method] = trace
    bird_fgsm_path = out / "png" / "fgsm" / names[bird_index]
    bird_fgsm = base.array_pixels(np.asarray(Image.open(bird_fgsm_path))[None])
    with torch.no_grad():
        bird_fgsm_logits = proxy(bird_fgsm)
        bird_fgsm_probs = bird_fgsm_logits.softmax(1)[0]
    result["bird_fgsm"] = {
        "name": names[bird_index], "epsilon_pixels": epsilon_pixels,
        "prediction": base.CLASSES[int(bird_fgsm_logits.argmax(1))],
        "true_probability": float(bird_fgsm_probs[labels[bird_index].item()]),
        "top_probability": float(bird_fgsm_probs.max()),
        "png_path": bird_fgsm_path.relative_to(ROOT).as_posix(),
    }
    edge_counts = ((original_raw <= epsilon_pixels) | (original_raw >= 255-epsilon_pixels)).sum(axis=(1,2,3))
    boundary_index = int(edge_counts.argmax())
    for method in ("ta_ifgsm", "pixel_ifgsm"):
        trace, _ = make_trace(proxy, pixels[boundary_index:boundary_index+1],
            labels[boundary_index:boundary_index+1], names[boundary_index], out / "boundary",
            epsilon_pixels=epsilon_pixels, alpha_pixels=alpha_pixels, steps=steps,
            legal_each_step=(method == "pixel_ifgsm"))
        result["boundary_traces"][method] = trace
    result["elapsed_seconds"] = time.perf_counter() - start
    (out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def plot_transfer(result, fig_dir=FIG):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    matrix = [[result["clean"][name]["accuracy"] for name in MODEL_NAMES]]
    matrix += [[result["methods"][method]["png"][name]["accuracy"] for name in MODEL_NAMES] for method in METHODS]
    matrix = np.array(matrix)
    fig, ax = plt.subplots(figsize=(8.2, 4.5), layout="constrained")
    ax.imshow(matrix, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(3), ["ResNet-110\nattack proxy", "ResNet-20\nheld-out model", "ResNet-56\nheld-out model"])
    ax.set_yticks(range(4), ["Original PNG"] + [METHOD_LABELS[m] + " PNG" for m in METHODS])
    n = result["parameters"]["count"]
    for i in range(4):
        for j in range(3):
            count = round(matrix[i,j] * n)
            ax.text(j, i, f"{count}/{n}\n{matrix[i,j]:.1%}", ha="center", va="center",
                    color="white" if matrix[i,j] > .6 else "#172438", fontsize=12)
    ax.set_title(f"Same {n} images, scored after PNG reload\nlower accuracy = more classification errors")
    path = fig_dir / "png-transfer.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_trace(result, fig_dir=FIG):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    selected = [row for row in result["traces"]["ta_ifgsm"]["rows"] if "png_path" in row]
    n = len(selected)
    fig, axes = plt.subplots(2, n, figsize=(max(9, n * 2.1), 5.1), layout="constrained")
    original = np.asarray(Image.open(ROOT / selected[0]["png_path"])).astype(float)
    for k, row in enumerate(selected):
        arr = np.asarray(Image.open(ROOT / row["png_path"]))
        axes[0,k].imshow(arr, interpolation="nearest")
        axes[0,k].set_title(f"Step {row['step']}: {row['png_prediction']}\nP(true bird)={row['png_true_probability']:.3g}", fontsize=10)
        delta_display = np.clip(.5 + (arr.astype(float)-original)/(2*result["parameters"]["epsilon_pixels"]), 0, 1)
        axes[1,k].imshow(delta_display, interpolation="nearest")
        axes[1,k].set_title("Signed change (center = 0)", fontsize=9)
        for ax in axes[:,k]:
            ax.set_xticks([]); ax.set_yticks([])
    axes[0,0].set_ylabel("PNG after TA I-FGSM", fontsize=10)
    axes[1,0].set_ylabel("Amplified change", fontsize=10)
    fig.suptitle("bird1.png: a small first step already changes the predicted class", fontsize=13)
    path = fig_dir / "bird-iterations.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_boundaries(result, fig_dir=FIG):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4), layout="constrained")
    for method in ("ta_ifgsm", "pixel_ifgsm"):
        rows = result["boundary_traces"][method]["rows"]
        step = [r["step"] for r in rows]
        label = METHOD_LABELS[method]
        axes[0].plot(step, [r["loss"] for r in rows], label=label, color=COLORS[method])
        axes[1].plot(step, [r["outside_count"] for r in rows], label=label, color=COLORS[method])
        axes[2].plot(step[1:], [r["sign_changed_fraction"] for r in rows[1:]], label=label, color=COLORS[method])
    for ax in axes:
        ax.set_xlabel("Iteration"); ax.grid(alpha=.2)
    axes[0].set_ylabel("Cross-entropy on current float image")
    axes[1].set_ylabel("RGB components outside [0, 255]")
    axes[2].set_ylabel("Fraction of gradient signs changed")
    axes[0].legend(fontsize=9)
    boundary_name = result["boundary_traces"]["ta_ifgsm"]["name"]
    fig.suptitle(f"The next gradient depends on the current iterate: {boundary_name}", fontsize=13)
    path = fig_dir / "iterate-boundaries.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def make_figures(result, fig_dir=FIG):
    return [plot_transfer(result, fig_dir), plot_trace(result, fig_dir), plot_boundaries(result, fig_dir)]


def summary(result):
    return {
        "parameters": result["parameters"], "clean": result["clean"],
        "methods": {m: {k:v for k,v in r.items() if k in ("raw_proxy","clipped_proxy","png","pixels","archive","seconds")} for m,r in result["methods"].items()},
        "comparison": result["comparison"], "bird": {
            m:[r for r in trace["rows"] if "png_path" in r] for m,trace in result["traces"].items()},
        "elapsed_seconds": result["elapsed_seconds"]
    }


def main():
    torch.set_num_threads(2)
    models, _ = base.load_models()
    pixels, labels, names, _ = selected_data(20)
    result = run_suite(models, pixels, labels, names)
    paths = make_figures(result)
    print(json.dumps({"summary": summary(result), "figures":[p.relative_to(ROOT).as_posix() for p in paths]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
