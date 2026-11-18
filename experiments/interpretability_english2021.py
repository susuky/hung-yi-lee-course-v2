"""Explainable ML 2021：同一張小圖的遮擋、梯度、IG、LIME，以及 probing / input optimization。

執行：python experiments/interpretability_english2021.py --figures --notebook
來源：李弘毅英語 Lecture 25 / 26 與 xai_v4.pdf。
課堂 CNN 的形狀和參數由原碼計算；其他模型為本篇列明的 CPU 教學算例。
"""
from pathlib import Path
import argparse
import inspect
import json
import numpy as np
import torch
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DTYPE = torch.float64
torch.set_num_threads(1)


def plain(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def sigmoid(value):
    return 1.0 / (1.0 + np.exp(-np.asarray(value, dtype=float)))


def region_mask():
    mask = torch.zeros((6, 6), dtype=torch.bool)
    mask[2:4, 2:4] = True
    return mask


def picture(character=.8, background=.6):
    return torch.where(region_mask(), torch.tensor(character, dtype=DTYPE),
                       torch.tensor(background, dtype=DTYPE))


def image_logit(x):
    mask = region_mask()
    return 2*x[..., mask].mean(-1) + 4*x[..., ~mask].mean(-1) - 3


def lecture_architecture(input_size=120, classes=2):
    size, channels = input_size, 3
    rows = []
    for block, out_channels in enumerate((32, 64, 256), 1):
        for padding in ("same", "valid"):
            params = (3*3*channels + 1)*out_channels
            size = size if padding == "same" else size-2
            rows.append({"layer": f"block{block} Conv 3x3 {padding}",
                         "shape_HWC": [size, size, out_channels], "parameters": params})
            channels = out_channels
        size //= 2
        rows.append({"layer": f"block{block} MaxPool 2x2",
                     "shape_HWC": [size, size, channels], "parameters": 0})
    features = size*size*channels
    rows += [{"layer": "Flatten", "shape": [features], "parameters": 0},
             {"layer": "Dense 1024", "shape": [1024], "parameters": (features+1)*1024},
             {"layer": f"Dense {classes}", "shape": [classes], "parameters": (1024+1)*classes}]
    return {"input_HWC": [input_size, input_size, 3], "all_affine_layers_have_bias": True,
            "rows": rows, "flatten_features": features,
            "parameters": sum(r["parameters"] for r in rows),
            "source_train_accuracy": .989, "source_test_accuracy": .984}


def local_interventions(character=.8, background=.6, fill=0.0):
    x = picture(character, background).requires_grad_(True)
    logit = image_logit(x)
    probability = torch.sigmoid(logit)
    loss = F.softplus(-logit)  # y = 1
    gradients = {}
    for name, objective in (("logit", logit), ("probability", probability), ("ce_y1", loss)):
        gradients[name] = torch.autograd.grad(objective, x, retain_graph=True)[0]
    mask = region_mask()
    corner = torch.zeros_like(mask)
    corner[:2, :2] = True
    rows = []
    for name, selected in (("character_4_pixels", mask), ("background_32_pixels", ~mask),
                           ("background_corner_4_pixels", corner)):
        modified = torch.where(selected, torch.tensor(fill, dtype=DTYPE), x.detach())
        p = torch.sigmoid(image_logit(modified)).item()
        rows.append({"region": name, "pixels": int(selected.sum()), "fill": fill,
                     "new_logit": image_logit(modified).item(), "new_probability": p,
                     "probability_drop": probability.item()-p})
    delta = .01
    finite = []
    for i, j in ((2, 2), (0, 0)):
        moved = x.detach().clone()
        moved[i, j] += delta
        actual = (torch.sigmoid(image_logit(moved))-probability.detach()).item()
        finite.append({"pixel": [i, j], "delta": delta,
                       "first_order_probability_change": gradients["probability"][i, j].item()*delta,
                       "actual_probability_change": actual})
    return plain({"character": character, "background": background, "image": x, "logit": logit,
                  "probability": probability, "ce_y1": loss, "gradients": gradients,
                  "region_probability_gradient_sums": {
                      "character": gradients["probability"][mask].sum(),
                      "background": gradients["probability"][~mask].sum()},
                  "occlusion": rows, "finite_changes": finite,
                  "background_sweep": [
                      {"background": b, "probability": torch.sigmoid(image_logit(picture(character, b)))}
                      for b in (0.0, .6, 1.0)]})


def smoothgrad_scalar(sigma=.1, samples=4096, seed=7, point=.2):
    # F(t)=t+.1 sin(20t). Noise is Gaussian on the real line; no clipping.
    t = np.linspace(0, 1, 301)
    epsilon = np.random.default_rng(seed).normal(0, sigma, samples)
    gradient = lambda a: 1+2*np.cos(20*a)
    raw = gradient(t)
    estimate = gradient(t[:, None]+epsilon).mean(axis=1)
    exact = 1+2*np.exp(-.5*(20*sigma)**2)*np.cos(20*t)
    signed = np.array([[4, -2], [-2, 4]], dtype=float)
    return plain({"sigma": sigma, "samples": samples, "seed": seed, "point": point,
                  "raw_at_point": gradient(point),
                  "monte_carlo_at_point": gradient(point+epsilon).mean(),
                  "exact_at_point": 1+2*np.exp(-.5*(20*sigma)**2)*np.cos(20*point),
                  "signed_mean": signed.mean(0), "absolute_of_mean": abs(signed.mean(0)),
                  "mean_of_absolute": abs(signed).mean(0),
                  "t": t, "raw": raw, "monte_carlo": estimate, "exact": exact})


def integrated_attribution(character=.8, background=.6,
                           baseline_character=0.0, baseline_background=0.0, steps=128):
    x = picture(character, background)
    baseline = picture(baseline_character, baseline_background)
    alpha = (torch.arange(steps, dtype=DTYPE)+.5)/steps
    path = (baseline[None, :, :]+alpha[:, None, None]*(x-baseline)).requires_grad_(True)
    probabilities = torch.sigmoid(image_logit(path))
    gradients = torch.autograd.grad(probabilities.sum(), path)[0]
    ig = (x-baseline)*gradients.mean(0)
    p_x = torch.sigmoid(image_logit(x))
    p_base = torch.sigmoid(image_logit(baseline))
    w = torch.where(region_mask(), torch.tensor(.5, dtype=DTYPE), torch.tensor(.125, dtype=DTYPE))
    delta_z = image_logit(x)-image_logit(baseline)
    average_slope = (p_x-p_base)/delta_z if delta_z.item() != 0 else p_base*(1-p_base)
    exact = (x-baseline)*w*average_slope
    return plain({"image": x, "baseline": baseline, "steps": steps,
                  "probability": p_x, "baseline_probability": p_base,
                  "delta_probability": p_x-p_base, "delta_logit": delta_z,
                  "attribution": ig, "closed_form": exact, "sum": ig.sum(),
                  "completeness_error": ig.sum()-(p_x-p_base),
                  "max_closed_form_error": (ig-exact).abs().max(),
                  "region_sums": {"character": ig[region_mask()].sum(),
                                  "background": ig[~region_mask()].sum()}})


def integrated_hand_examples(steps=128):
    rows = []
    x = np.array([2., 3.])
    alpha = (np.arange(steps)+.5)/steps
    for baseline in (np.array([0., 0.]), np.array([0., 3.])):
        path = baseline+alpha[:, None]*(x-baseline)
        gradient = path[:, ::-1]  # d(x1*x2)/d(x1,x2) = (x2,x1)
        attribution = (x-baseline)*gradient.mean(0)
        rows.append({"baseline": baseline, "attribution": attribution,
                     "sum": attribution.sum(), "delta_F": x.prod()-baseline.prod()})
    path_t = 2*alpha
    saturation_ig = 2*np.mean(path_t < 1)
    return plain({"product": rows, "saturation": {
        "F": "min(t,1) on t>=0", "baseline": 0, "input": 2,
        "endpoint_gradient": 0, "integrated_gradient": saturation_ig}})


def lime_image(character=.8, background=.6, fill=0.0, width=.75):
    masks = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    scores = np.array([torch.sigmoid(image_logit(picture(
        character if m[0] else fill, background if m[1] else fill))).item() for m in masks])
    # A fully enumerated, two-feature local surrogate with a declared Hamming kernel.
    distance = np.mean(abs(1-masks), axis=1)
    weights = np.exp(-(distance**2)/(width**2))
    design = np.column_stack([np.ones(len(masks)), masks])
    root_weight = np.sqrt(weights)
    coefficients = np.linalg.lstsq(design*root_weight[:, None], scores*root_weight, rcond=None)[0]
    fitted = design@coefficients
    residual = scores-fitted
    return plain({"character": character, "background": background, "fill": fill, "width": width,
                  "masks": masks, "scores": scores, "distance": distance, "weights": weights,
                  "design": design, "weighted_normal_matrix": design.T@(weights[:, None]*design),
                  "weighted_rhs": design.T@(weights*scores), "coefficients": coefficients,
                  "fitted": fitted, "residual": residual,
                  "weighted_rmse": np.sqrt(np.sum(weights*residual**2)/weights.sum()),
                  "current_prediction_error": fitted[-1]-scores[-1],
                  "interaction": scores[3]-scores[1]-scores[2]+scores[0]})


def attention_examples():
    alpha = np.array([.9, .1])
    values = np.array([0., 10.])
    a = np.array([.2, .6, .2])
    b = np.array([.4, .2, .4])
    v = np.array([0., 1., 2.])
    return plain({"two_positions": {"alpha": alpha, "values": values, "terms": alpha*values,
                                  "output": alpha@values, "delete_first_renormalized": 10.,
                                  "delete_second_renormalized": 0.},
                  "same_output": {"alpha": a, "alternative_alpha": b, "values": v,
                                  "output": a@v, "alternative_output": b@v,
                                  "attention_total_variation": .5*abs(a-b).sum()}})


def probe_xor(steps=1500, lr=.2):
    hidden = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]], dtype=DTYPE)
    labels = torch.tensor([0., 1., 1., 0.], dtype=DTYPE)
    results = {}
    for name, features in (("affine", hidden),
                           ("with_product", torch.column_stack([hidden, hidden[:, 0]*hidden[:, 1]]))):
        w = torch.zeros(features.shape[1], dtype=DTYPE, requires_grad=True)
        b = torch.zeros((), dtype=DTYPE, requires_grad=True)
        optimizer = torch.optim.SGD([w, b], lr=lr)
        history = []
        for step in range(steps+1):
            logits = features@w+b
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            if step % 50 == 0 or step == steps:
                history.append({"step": step, "loss": loss.item()})
            if step < steps:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        probability = torch.sigmoid(features@w+b)
        predictions = (probability >= .5).to(DTYPE)
        results[name] = plain({"weights": w, "bias": b, "probabilities": probability,
                              "predictions": predictions, "loss": loss,
                              "accuracy": (predictions==labels).to(DTYPE).mean(), "history": history})
    hand = hidden[:, 0]+hidden[:, 1]-2*hidden[:, 0]*hidden[:, 1]
    return plain({"hidden": hidden, "labels": labels, "steps": steps, "lr": lr,
                  "hidden_requires_grad": hidden.requires_grad, "models": results,
                  "hand_xor_scores": hand, "hand_xor_predictions": (hand>=.5).to(DTYPE),
                  "one_affine_rule_predictions": ((hidden.sum(1))>=.5).to(DTYPE),
                  "one_affine_rule_accuracy": .75})


def pca_factors(speaker_scale=5.0, content_scale=1.0):
    speaker = np.array([-1., -1., 1., 1.])
    content = np.array([-1., 1., -1., 1.])
    hidden = np.column_stack([speaker_scale*speaker, content_scale*content])
    centered = hidden-hidden.mean(0)
    covariance = centered.T@centered/len(hidden)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    direction = eigenvectors[:, 0]
    largest = np.argmax(abs(direction))
    if direction[largest] < 0:
        direction = -direction
    projected = centered@direction
    def fit_labels(features, labels):
        design = np.column_stack([np.ones(len(features)), features])
        coefficients = np.linalg.lstsq(design, labels, rcond=None)[0]
        predicted = np.where(design@coefficients >= 0, 1., -1.)
        return {"coefficients": coefficients, "accuracy": np.mean(predicted==labels)}
    return plain({"speaker_scale": speaker_scale, "content_scale": content_scale,
                  "speaker": speaker, "content": content, "hidden": hidden,
                  "covariance_divisor": len(hidden), "covariance": covariance,
                  "eigenvalues": eigenvalues, "direction": direction, "projected": projected,
                  "first_explained_ratio": eigenvalues[0]/eigenvalues.sum(),
                  "content_full": fit_labels(hidden, content),
                  "content_projected": fit_labels(projected[:, None], content),
                  "speaker_full": fit_labels(hidden, speaker)})


def pixel_ascent(penalty=.2, lr=.4, steps=60, initial=.3):
    x = torch.full((6, 6), initial, dtype=DTYPE, requires_grad=True)
    history = []
    first_gradient = None
    first_image = None
    for step in range(steps+1):
        logit = image_logit(x)
        objective = logit-penalty*x.sum()  # On x>=0, L1 equals sum(x); use its right derivative at zero.
        history.append({"step": step, "logit": logit.item(),
                        "probability": torch.sigmoid(logit).item(),
                        "absolute_sum": x.abs().sum().item(), "objective": objective.item()})
        if step < steps:
            gradient = torch.autograd.grad(objective, x)[0]
            if step == 0:
                first_gradient = gradient.detach().clone()
            with torch.no_grad():
                x += lr*gradient
                x.clamp_(0, 1)
            if step == 0:
                first_image = x.detach().clone()
    return plain({"penalty": penalty, "lr": lr, "steps": steps, "initial": initial,
                  "first_gradient": first_gradient, "first_image": first_image,
                  "image": x, "history": history, "final": history[-1]})


def latent_ascent(lr=.2, steps=15, initial=0.0):
    # A hand-built frozen generator: center=sigmoid(z), background=sigmoid(2z).
    z = torch.tensor(initial, dtype=DTYPE, requires_grad=True)
    history = []
    for step in range(steps+1):
        center, background = torch.sigmoid(z), torch.sigmoid(2*z)
        x = torch.where(region_mask(), center, background)
        score = image_logit(x)
        gradient = torch.autograd.grad(score, z)[0]
        closed_form_gradient = 2*center*(1-center)+8*background*(1-background)
        history.append(plain({"step": step, "z": z, "character": center, "background": background,
                              "logit": score, "probability": torch.sigmoid(score),
                              "gradient": gradient, "chain_rule": closed_form_gradient,
                              "image": x}))
        if step < steps:
            with torch.no_grad():
                z += lr*gradient
    return {"lr": lr, "steps": steps, "initial": initial, "history": history,
            "updated_variable": "z", "generator_and_classifier": "fixed functions"}


def calculations():
    return {"source_architecture": lecture_architecture(),
            "local": local_interventions(),
            "smoothgrad": smoothgrad_scalar(),
            "ig_black": integrated_attribution(),
            "ig_keep_background": integrated_attribution(baseline_background=.6),
            "ig_convergence": [{"steps": n, "sum": (a:=integrated_attribution(steps=n))["sum"],
                               "error": a["completeness_error"]} for n in (32, 128, 512)],
            "ig_hand": integrated_hand_examples(),
            "lime": lime_image(), "lime_changed_width": lime_image(width=.25),
            "attention": attention_examples(), "probe": probe_xor(),
            "pca_speaker": pca_factors(), "pca_content": pca_factors(speaker_scale=.2),
            "pixel_free": pixel_ascent(penalty=0.0), "pixel_sparse": pixel_ascent(),
            "latent": latent_ascent()}


def configure_figures():
    plt.rcParams.update({"font.family": "sans-serif",
        "font.sans-serif": ["Microsoft JhengHei", "Noto Sans CJK TC", "DejaVu Sans"],
        "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
        "figure.dpi": 150, "savefig.bbox": "tight", "axes.unicode_minus": False})


def plot_local(row):
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 3.8), layout="constrained")
    axes[0].imshow(row["image"], cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"6×6 輸入；p={row['probability']:.4f}")
    gradient = np.array(row["gradients"]["probability"])
    im = axes[1].imshow(abs(gradient), cmap="magma", vmin=0, vmax=gradient.max())
    axes[1].set_title(r"每像素的 $|\partial p/\partial x|$")
    fig.colorbar(im, ax=axes[1], fraction=.046)
    labels = ["角色 4 格", "背景 32 格", "背景角落 4 格"]
    drops = [r["probability_drop"] for r in row["occlusion"]]
    bars = axes[2].bar(labels, drops, color=["#147a9c", "#dd9148", "#9b6bb0"])
    axes[2].bar_label(bars, fmt="%.4f", padding=4)
    axes[2].set_ylim(min(0, min(drops)*1.2), max(.1, max(drops)*1.22))
    axes[2].set_ylabel("遮為指定 fill 後的機率下降")
    axes[2].set_title("區域改動也要看面積")
    for ax in axes[:2]:
        ax.set_xticks(range(6)); ax.set_yticks(range(6))
        ax.set_xlabel("column index"); ax.set_ylabel("row index")
    return fig


def plot_smooth(row):
    fig, ax = plt.subplots(figsize=(10.5, 3.9), layout="constrained")
    ax.plot(row["t"], row["raw"], color="#9c9c9c", label="原始梯度")
    ax.plot(row["t"], row["exact"], color="#147a9c", lw=2, label="Gaussian 期望：閉式解")
    ax.plot(row["t"], row["monte_carlo"], color="#dd9148", ls="--", label=f"{row['samples']} 次抽樣平均")
    ax.scatter([row["point"]], [row["monte_carlo_at_point"]], color="#dd9148", zorder=4)
    ax.set(xlabel="輸入 t", ylabel="dF/dt 或其平均",
           title=f"F(t)=t+0.1 sin(20t)，噪音標準差 σ={row['sigma']}")
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(.5, 1.02))
    return fig


def plot_ig(black, keep):
    fig, axes = plt.subplots(1, 4, figsize=(12.7, 3.6), layout="constrained")
    maps = [black["baseline"], black["attribution"], keep["baseline"], keep["attribution"]]
    titles = ["基準：全黑", f"IG；總和 {black['sum']:.4f}",
              "基準：保留原背景", f"IG；總和 {keep['sum']:.4f}"]
    max_attr = max(np.max(np.abs(maps[1])), np.max(np.abs(maps[3])))
    for i, (ax, data, title) in enumerate(zip(axes, maps, titles)):
        im = ax.imshow(data, cmap="gray" if i%2 == 0 else "magma",
                       vmin=0, vmax=1 if i%2 == 0 else max_attr)
        ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
        if i%2:
            fig.colorbar(im, ax=ax, fraction=.046)
    return fig


def plot_lime(row):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), layout="constrained")
    x = np.arange(4)
    axes[0].bar(x-.18, row["scores"], width=.36, label="原模型 p", color="#147a9c")
    axes[0].bar(x+.18, row["fitted"], width=.36, label="加權線性近似", color="#dd9148")
    axes[0].set_xticks(x, ["(0,0)", "(1,0)", "(0,1)", "(1,1)"])
    axes[0].set(xlabel="(角色保留, 背景保留)", ylabel="輸出", title=f"四種遮罩，kernel width={row['width']}")
    axes[0].legend()
    bars = axes[1].bar(["截距", "角色係數", "背景係數"], row["coefficients"],
                       color=["#999999", "#147a9c", "#dd9148"])
    axes[1].bar_label(bars, fmt="%.4f", padding=4)
    axes[1].set_title(f"局部擬合：weighted RMSE={row['weighted_rmse']:.4f}")
    axes[1].set_ylim(min(-.1, min(row["coefficients"])*1.7),
                     max(row["coefficients"])*1.3)
    return fig


def plot_attention(row):
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 3.7), layout="constrained")
    a = row["two_positions"]
    axes[0].bar([0, 1], a["alpha"], width=.38, label="attention α", color="#147a9c")
    axes[0].bar(np.array([0, 1])+.38, a["terms"], width=.38, label="加權項 αv", color="#dd9148")
    axes[0].set_xticks([.19, 1.19], ["位置 0；v=0", "位置 1；v=10"])
    axes[0].set_title(f"加總輸出 = {a['output']:.1f}"); axes[0].legend()
    b = row["same_output"]
    axes[1].bar(np.arange(3)-.18, b["alpha"], width=.36, label="α", color="#147a9c")
    axes[1].bar(np.arange(3)+.18, b["alternative_alpha"], width=.36, label="α′", color="#dd9148")
    axes[1].set_xticks(range(3), ["v=0", "v=1", "v=2"])
    axes[1].set_title(f"兩組分配的輸出都是 {b['output']:.1f}"); axes[1].legend()
    return fig


def plot_probe(row):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9), layout="constrained")
    h = np.array(row["hidden"])
    axes[0].scatter(h[:, 0], h[:, 1], c=row["labels"], cmap="coolwarm", s=200, vmin=0, vmax=1)
    for xy, label in zip(h, row["labels"]):
        axes[0].annotate(f"y={int(label)}", xy, xytext=(10, 8), textcoords="offset points")
    axes[0].set(xlim=(-.3, 1.45), ylim=(-.3, 1.35), xlabel=r"$h_1$", ylabel=r"$h_2$",
                title="固定四個 hidden states")
    for name, model in row["models"].items():
        history = model["history"]
        axes[1].plot([r["step"] for r in history], [r["loss"] for r in history],
                     label=f"{name}；acc={model['accuracy']:.0%}")
    axes[1].set(xlabel="probe 更新次數", ylabel="平均 BCE", title="只訓練讀取器的參數")
    axes[1].legend()
    return fig


def plot_pca(first, second):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), layout="constrained")
    for ax, row in zip(axes, (first, second)):
        h = np.array(row["hidden"])
        for point, speaker, content in zip(h, row["speaker"], row["content"]):
            ax.scatter(*point, color="#147a9c" if speaker < 0 else "#dd9148",
                       marker="o" if content < 0 else "X", s=120)
        d = np.array(row["direction"])*max(np.max(abs(h)), 1)
        ax.plot([-d[0], d[0]], [-d[1], d[1]], "k--", label="第一主成分方向")
        ax.set(xlabel="speaker 座標", ylabel="content 座標",
               title=f"speaker scale={row['speaker_scale']}；PC1 {row['first_explained_ratio']:.1%}")
        ax.set_xlim(-5.8, 5.8); ax.set_ylim(-1.6, 1.6); ax.legend(loc="upper center")
    fig.suptitle("顏色 = speaker；形狀 = content")
    return fig


def plot_pixel(free, sparse):
    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.7), layout="constrained")
    maps = [np.full((6, 6), free["initial"]), free["image"], sparse["image"]]
    titles = ["共同初始值", f"λ=0；p={free['final']['probability']:.4f}",
              f"λ={sparse['penalty']}；p={sparse['final']['probability']:.4f}"]
    for ax, data, title in zip(axes, maps, titles):
        ax.imshow(data, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    for row in (free, sparse):
        axes[3].plot([r["step"] for r in row["history"]], [r["objective"] for r in row["history"]],
                     label=f"λ={row['penalty']}")
    axes[3].set(xlabel="輸入更新次數", ylabel=r"$z(x)-\lambda\sum |x|$", title="各自目標的上升")
    axes[3].legend()
    return fig


def plot_latent(row):
    fig, axes = plt.subplots(1, 4, figsize=(12.9, 3.7), layout="constrained")
    for ax, entry in zip(axes[:3], [row["history"][0], row["history"][1], row["history"][-1]]):
        ax.imshow(entry["image"], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"step {entry['step']}；z={entry['z']:.3f}\np={entry['probability']:.4f}")
        ax.set_xticks([]); ax.set_yticks([])
    axes[3].plot([r["z"] for r in row["history"]], [r["logit"] for r in row["history"]],
                 "o-", color="#147a9c")
    axes[3].set(xlabel="latent z", ylabel="classifier logit", title="固定 G，只更新 z")
    return fig


def make_figures(results, directory=Path("assets/figures/interpretability-english2021")):
    configure_figures()
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    jobs = [("local-gradients-occlusion", plot_local, (results["local"],)),
            ("smoothgrad-scalar", plot_smooth, (results["smoothgrad"],)),
            ("integrated-baselines", plot_ig, (results["ig_black"], results["ig_keep_background"])),
            ("lime-weighted-fit", plot_lime, (results["lime"],)),
            ("attention-values", plot_attention, (results["attention"],)),
            ("probe-xor", plot_probe, (results["probe"],)),
            ("pca-hidden-factors", plot_pca, (results["pca_speaker"], results["pca_content"])),
            ("pixel-ascent-prior", plot_pixel, (results["pixel_free"], results["pixel_sparse"])),
            ("latent-ascent", plot_latent, (results["latent"],))]
    outputs = []
    for name, function, arguments in jobs:
        fig = function(*arguments); path = directory/f"{name}.png"
        fig.savefig(path); plt.close(fig); outputs.append(path.as_posix())
    return outputs


def make_notebook(path=Path("notebooks/interpretability-english2021.ipynb")):
    def source(*objects):
        return "\n\n".join(inspect.getsource(obj).rstrip() for obj in objects)+"\n"
    cells = []
    def md(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})
    def code(text):
        cells.append({"cell_type": "code", "metadata": {}, "source": text.splitlines(True),
                      "execution_count": None, "outputs": []})
    md("# 模型看到了什麼：同一張小圖的四種解釋\n\n"
       "對應李弘毅 2021 英語 Lecture 25、26。第 1 節依原投影片計算 CNN 形狀；"
       "其餘使用這份 Notebook 定義的小模型，每格直接附函式，改呼叫處的參數後重跑即可。\n\n"
       "需要 NumPy、PyTorch、Matplotlib；使用 CPU float64。圖片由當次數字即時計算，"
       "不寫入講義正式圖檔。")
    code("import json\nimport numpy as np\nimport torch\nfrom torch.nn import functional as F\n"
         "import matplotlib.pyplot as plt\nDTYPE = torch.float64\ntorch.set_num_threads(1)\n\n"+
         source(plain, sigmoid, region_mask, picture, image_logit, configure_figures)+
         "def show(value):\n    print(json.dumps(plain(value), ensure_ascii=False, indent=2))\n\n"
         "configure_figures()\nprint('PyTorch:', torch.__version__, 'device: CPU')\n")
    md("## 1. 從 120×120 到 Flatten：把原 CNN 尺寸算完\n\n"
       "每個 block 先做 same 卷積，再做 valid 卷積，最後 2×2 pooling；"
       "每層 affine 都含 bias。這格以整數算參數，不配置大型 Dense 權重。"
       "把 input_size 改成 124，觀察 Flatten 和 Dense 參數一起變動。")
    code(source(lecture_architecture)+"architecture = lecture_architecture(input_size=120, classes=2)\nshow(architecture)\n")
    md("## 2. 固定角色、修改背景，再畫每像素梯度\n\n"
       "中央 2×2 是角色 R，其餘 32 格是背景 B。logit=2 mean(R)+4 mean(B)−3，"
       "p=sigmoid(logit)。預設角色 .8、背景 .6，真標籤 1。\n\n"
       "梯度分別對 logit、機率與 CE 計算。遮擋表列出改動面積，"
       "另遮四個背景像素，讓它能與四格角色做同面積比較。")
    code(source(local_interventions, plot_local)+
         "local = local_interventions(character=.8, background=.6, fill=0.0)\n"
         "show({k:v for k,v in local.items() if k not in ['image','gradients']})\n"
         "show({name: {'character_pixel': g[2][2], 'background_pixel': g[0][0]} for name,g in local['gradients'].items()})\n"
         "plot_local(local)\nplt.show()\n")
    md("## 3. SmoothGrad 的平均，到底平均了什麼\n\n"
       "使用 F(t)=t+.1 sin(20t)，原梯度 1+2 cos(20t)。對實數 t 加 Gaussian 噪音，"
       "不裁切。閉式期望的 cosine 振幅會乘 exp(−200σ²)，可直接比抽樣平均。\n\n"
       "最後兩組向量沿用正文，對照 abs(mean(g)) 和 mean(abs(g))。")
    code(source(smoothgrad_scalar, plot_smooth)+
         "smooth = smoothgrad_scalar(sigma=.1, samples=4096, seed=7, point=.2)\n"
         "show({k:v for k,v in smooth.items() if k not in ['t','raw','monte_carlo','exact']})\n"
         "plot_smooth(smooth)\nplt.show()\n")
    md("## 4. IG：沿黑圖到原圖走 128 個中點\n\n"
       "每一個 path point 都求 ∂p/∂x，再平均並乘 x−baseline。"
       "本模型的 sigmoid 只有一個線性輸入，另有閉式解可核對。"
       "第二次保留原背景，讓這次比較只問角色帶來多少機率變化。")
    code(source(integrated_attribution, plot_ig)+
         "ig_black = integrated_attribution(character=.8, background=.6, steps=128)\n"
         "ig_keep = integrated_attribution(character=.8, background=.6, baseline_background=.6, steps=128)\n"
         "for name,row in [('black',ig_black),('keep_background',ig_keep)]:\n"
         "    print(name)\n    show({k:v for k,v in row.items() if k not in ['image','baseline','attribution','closed_form']})\n"
         "plot_ig(ig_black, ig_keep)\nplt.show()\n")
    md("## 5. 增加積分步數，並重算兩個手算例\n\n"
       "steps=32、128、512 觀察 completeness 的數值誤差。"
       "F(x)=x₁x₂ 的兩個基準分別得到 (3,3) 和 (6,0)。"
       "F(t)=min(t,1) 在 t=2 的梯度是 0，從 0 積分仍會收回 1。")
    code(source(integrated_hand_examples)+
         "show([{'steps':n, 'error':integrated_attribution(steps=n)['completeness_error']} for n in [32,128,512]])\n"
         "show(integrated_hand_examples(steps=128))\n")
    md("## 6. LIME：四個遮罩的加權最小平方法\n\n"
       "兩個 interpretable features 是保留角色／保留背景。枚舉四種遮罩，"
       "距離採與 (1,1) 的平均 Hamming distance，權重 exp(−distance²/width²)。"
       "這個兩變數例子保留兩個係數，直接解 weighted least squares；"
       "會印出矩陣、係數與每筆殘差。")
    code(source(lime_image, plot_lime)+
         "lime = lime_image(character=.8, background=.6, fill=0.0, width=.75)\nshow(lime)\n"
         "plot_lime(lime)\nplt.show()\n")
    md("## 7. Attention 權重、加權項與刪除輸入\n\n"
       "先看 α=(.9,.1)、v=(0,10)，再看兩組不同 α 如何得到相同加權和。"
       "刪除位置後，剩餘 attention 重新歸一化；本格固定 v，"
       "因此可把運算中的每一個變化直接算出來。")
    code(source(attention_examples, plot_attention)+
         "attention = attention_examples()\nshow(attention)\nplot_attention(attention)\nplt.show()\n")
    md("## 8. Hidden states 固定，只訓練 probe\n\n"
       "四點標籤是 XOR。affine probe 從零參數、對稱 full batch 出發，"
       "會停在 p=.5；加入 h₁h₂ 的讀取器可學出正確分類。"
       "另列 sum(h)≥.5 的 affine 規則，它答對 3/4；"
       "把前者的 50% 與這個模型類別可達的 75% 分開看。")
    code(source(probe_xor, plot_probe)+
         "probe = probe_xor(steps=1500, lr=.2)\n"
         "show({k:v for k,v in probe.items() if k!='models'})\n"
         "show({name:{k:v for k,v in row.items() if k!='history'} for name,row in probe['models'].items()})\n"
         "plot_probe(probe)\nplt.show()\n")
    md("## 9. PCA 先保留變異最大的方向\n\n"
       "h=(5×speaker, content)，speaker 與 content 各取 ±1。"
       "縮放 speaker 到 .2 後重做 PCA。兩次都用完整 h 解出兩個屬性，"
       "再單看投影後還能讀出多少 content。顏色代表 speaker、形狀代表 content。")
    code(source(pca_factors, plot_pca)+
         "pca_speaker = pca_factors(speaker_scale=5.0)\n"
         "pca_content = pca_factors(speaker_scale=.2)\n"
         "show(pca_speaker)\nshow(pca_content)\nplot_pca(pca_speaker,pca_content)\nplt.show()\n")
    md("## 10. 固定分類器，把 x 當待學參數\n\n"
       "最大化 raw logit z(x)−λΣ|x|，每步投影到 [0,1]。"
       "λ=.2、lr=.4 時，第一步中央 .3→.42，背景 .3→.27。"
       "曲線畫各自目標，旁邊列同一個 classifier probability。")
    code(source(pixel_ascent, plot_pixel)+
         "pixel_free = pixel_ascent(penalty=0.0, lr=.4, steps=60, initial=.3)\n"
         "pixel_sparse = pixel_ascent(penalty=.2, lr=.4, steps=60, initial=.3)\n"
         "for name,row in [('free',pixel_free),('sparse',pixel_sparse)]:\n"
         "    print(name)\n    show({'first_character':row['first_image'][2][2], 'first_background':row['first_image'][0][0], 'final':row['final']})\n"
         "plot_pixel(pixel_free,pixel_sparse)\nplt.show()\n")
    md("## 11. 固定生成器，把 z 當待學參數\n\n"
       "手工 G(z) 令中央=sigmoid(z)、背景=sigmoid(2z)。"
       "因此 ∂score/∂z=2r(1−r)+8b(1−b)，z=0 時為 2.5。"
       "lr=.2 的第一步 z→.5。這格同時印 autograd 與鏈式法則，"
       "G 和 classifier 都固定。")
    code(source(latent_ascent, plot_latent)+
         "latent = latent_ascent(lr=.2, steps=15, initial=0.0)\n"
         "show([{k:v for k,v in r.items() if k!='image'} for r in latent['history']])\n"
         "plot_latent(latent)\nplt.show()\n")
    md("## 12. 只改一個參數：把 LIME 的鄰域縮小\n\n"
       "width=.75 改為 .25，重新查四個遮罩並擬合。"
       "比較離當前輸入最遠的 (0,0) 權重、兩個係數、(1,1) 的擬合誤差。"
       "圖使用這次改值的輸出。")
    code("changed_lime = lime_image(character=.8, background=.6, fill=0.0, width=.25)\n"
         "show(changed_lime)\nplot_lime(changed_lime)\nplt.show()\n")
    md("## 對回原片與原文\n\n"
       "- Lecture 25：https://www.youtube.com/watch?v=4rVD1EOaAX4\n"
       "- Lecture 26：https://www.youtube.com/watch?v=5VPy7OGlGMQ\n"
       "- 官方投影片：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/xai_v4.pdf\n"
       "- Occlusion：https://arxiv.org/abs/1311.2901\n"
       "- Saliency / class visualization：https://arxiv.org/abs/1312.6034\n"
       "- SmoothGrad：https://arxiv.org/abs/1706.03825\n"
       "- Integrated Gradients：https://arxiv.org/abs/1703.01365\n"
       "- LIME：https://arxiv.org/abs/1602.04938\n"
       "- Probing control tasks：https://aclanthology.org/D19-1275/\n\n"
       "講義另保留 Hans、影印機實驗、三組遮擋圖、Pokémon / Digimon、"
       "語音逐層重建、原圖的 regularizers 與生成器結果，以及影片最後的提問。")
    notebook = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
        "source_lecture": ["4rVD1EOaAX4", "5VPy7OGlGMQ"]}, "nbformat": 4, "nbformat_minor": 5}
    import base64
    import contextlib
    import io
    namespace = {"__name__": "__main__"}
    count = 0
    previous_show = plt.show
    try:
        for cell in cells:
            if cell["cell_type"] != "code":
                continue
            count += 1
            outputs, stream = [], io.StringIO()
            def capture_show(*args, **kwargs):
                for number in list(plt.get_fignums()):
                    fig = plt.figure(number); buffer = io.BytesIO()
                    fig.savefig(buffer, format="png")
                    outputs.append({"output_type": "display_data", "data": {
                        "image/png": base64.b64encode(buffer.getvalue()).decode("ascii"),
                        "text/plain": ["<Figure generated from this cell's current parameters>"]},
                        "metadata": {}})
                    plt.close(fig)
            plt.show = capture_show
            with contextlib.redirect_stdout(stream):
                exec(compile("".join(cell["source"]), f"<notebook cell {count}>", "exec"), namespace)
            text = stream.getvalue()
            if text:
                outputs.insert(0, {"output_type": "stream", "name": "stdout", "text": text.splitlines(True)})
            cell["execution_count"], cell["outputs"] = count, outputs
    finally:
        plt.show = previous_show
        plt.close("all")
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"path": path.as_posix(), "cells": len(cells), "code_cells": count,
            "inline_figures": sum(sum(o["output_type"]=="display_data"
                for o in c.get("outputs", [])) for c in cells)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/output/interpretability-english2021"))
    parser.add_argument("--figures", action="store_true")
    parser.add_argument("--notebook", action="store_true")
    args = parser.parse_args()
    results = calculations()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir/"results.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {"results": path.as_posix(), "parameters": results["source_architecture"]["parameters"],
              "local_probability": results["local"]["probability"],
              "ig_error": results["ig_black"]["completeness_error"],
              "probe_accuracy": {k: v["accuracy"] for k,v in results["probe"]["models"].items()}}
    if args.figures:
        report["figures"] = make_figures(results)
    if args.notebook:
        report["notebook"] = make_notebook()
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
