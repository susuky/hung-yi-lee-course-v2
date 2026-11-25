"""2020 Explainable AI 助教課：可修改的小實驗。
Run: python experiments/explainable_ai_ta_2020.py
Dependencies: numpy, torch, matplotlib. CPU only; no downloads.
原課 LsdiOt0wiWM；這裡的合成例子用來逐步核對公式。
"""
from pathlib import Path
import itertools
import json
import math
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "assets" / "experiments" / "explainable-ai-ta-2020"
DTYPE = torch.float64
BLUE, ORANGE, GREEN, PURPLE = "#1766a5", "#c86420", "#16806b", "#7546a5"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "savefig.dpi": 160})


def tensor(x):
    return torch.as_tensor(x, dtype=DTYPE)


def finish(fig, name, output_dir=None, show=False):
    fig.tight_layout()
    path = None
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / (name + ".png")
        fig.savefig(path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return str(path) if path else None


def integrated_gradients(fn, x, baseline, steps=256):
    """fn receives [batch, features] and returns one scalar per example."""
    x, baseline = tensor(x), tensor(baseline)
    alpha = (torch.arange(steps, dtype=DTYPE) + 0.5) / steps
    path = (baseline[None] + alpha[:, None] * (x - baseline)[None]).requires_grad_(True)
    grad = torch.autograd.grad(fn(path).sum(), path)[0]
    return (x - baseline) * grad.mean(0)


def linear_lrp_demo(x_values=(1.0, 20.0), output_dir=None, show=False):
    x = tensor(x_values).requires_grad_(True)
    weights = tensor([100.0, 10.0])
    score = (x * weights).sum()
    gradient = torch.autograd.grad(score, x)[0]
    contribution = x.detach() * gradient

    # A concrete positive, bias-free network reproducing the board's shares.
    a0 = tensor([1.0, 1.0])
    w01 = tensor([[1.0, 8.0, 1.0, 1.0], [2.0, 2.0, 2.0, 4.0]])
    w12 = tensor([10.0, 25.0, 5.0, 1.0])
    a1 = a0 @ w01
    r1 = a1 * w12
    shares = (a0[:, None] * w01 / a1[None, :]) * r1[None, :]
    r0 = shares.sum(1)

    # An affine example with the same reference/current terms as the slide.
    ref, current = tensor([1.0, 1.0]), tensor([2.0, 2.0])
    offset = tensor([5.0, 15.0])
    ref_terms = 5 * ref + offset
    current_terms = 5 * current + offset
    multipliers = (current_terms - ref_terms) / (current - ref)
    delta_contribution = multipliers * (current - ref)

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    axs[0].bar([0, 1], gradient.numpy(), color=BLUE)
    axs[0].set(xticks=[0, 1], xticklabels=["x1", "x2"], title="Local gradient",
               ylabel="Score change per input unit")
    axs[1].bar([0, 1], contribution.numpy(), color=ORANGE)
    axs[1].set(xticks=[0, 1], xticklabels=["x1", "x2"], title="Zero-baseline contribution",
               ylabel="Score contribution")
    for ax in axs:
        for p in ax.patches:
            ax.text(p.get_x()+p.get_width()/2, p.get_height(), f"{p.get_height():g}",
                    ha="center", va="bottom")
        ax.margins(y=0.2)
    finish(fig, "01-linear-gradient-contribution", output_dir, show)
    return {"input": list(x_values), "linear_score": score.item(),
            "gradient": gradient.tolist(), "contributions": contribution.tolist(),
            "lrp_hidden_activations": a1.tolist(), "lrp_hidden_relevance": r1.tolist(),
            "lrp_shares": shares.tolist(), "lrp_input_relevance": r0.tolist(),
            "lrp_conservation_residual": (r0.sum()-r1.sum()).item(),
            "deeplift_reference_terms": ref_terms.tolist(),
            "deeplift_current_terms": current_terms.tolist(),
            "deeplift_delta_contribution": delta_contribution.tolist()}


def saturation_demo(x_value=2.0, baselines=(0.0, 1.0), noise_std=0.6,
                    draws=4000, steps_list=(4, 16, 64, 256), seed=2020,
                    output_dir=None, show=False):
    fn = lambda batch: torch.tanh(3 * batch[:, 0])
    x = tensor([x_value]).requires_grad_(True)
    score = torch.tanh(3*x).sum()
    vanilla = torch.autograd.grad(score, x)[0].item()
    rng = torch.Generator().manual_seed(seed)
    noisy_x = (x.detach().repeat(draws, 1) +
               noise_std*torch.randn((draws, 1), generator=rng, dtype=DTYPE)).requires_grad_(True)
    noisy_grads = torch.autograd.grad(fn(noisy_x).sum(), noisy_x)[0][:, 0]
    rows = []
    for baseline in baselines:
        actual = fn(tensor([[x_value]])).item() - fn(tensor([[baseline]])).item()
        for steps in steps_list:
            ig = integrated_gradients(fn, [x_value], [baseline], steps).item()
            rows.append({"baseline": baseline, "steps": steps, "ig": ig,
                         "score_difference": actual, "residual": ig-actual})

    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
    grid = np.linspace(-0.5, max(2.5, x_value+0.3), 500)
    axs[0].plot(grid, np.tanh(3*grid), color=BLUE, label="tanh(3x)")
    axs[0].scatter([x_value], [math.tanh(3*x_value)], color=ORANGE, label="Current x")
    for b in baselines:
        axs[0].scatter([b], [math.tanh(3*b)], marker="x", s=70)
    axs[0].set(xlabel="Input x", ylabel="Score", title="Saturation and reference points")
    axs[0].legend()
    axs[1].bar(["Gradient", "SmoothGrad"], [vanilla, noisy_grads.mean().item()],
               color=[BLUE, ORANGE])
    axs[1].set(ylabel="Local score sensitivity", title=f"Gaussian noise sigma={noise_std:g}")
    for b in baselines:
        r = [a for a in rows if a["baseline"] == b]
        axs[2].plot([a["steps"] for a in r],
                    [max(abs(a["residual"]), 1e-16) for a in r],
                    marker="o", label=f"Baseline {b:g}")
    axs[2].set(xscale="log", yscale="log", xlabel="Integration steps",
               ylabel="Absolute completeness residual", title="Midpoint quadrature")
    axs[2].legend()
    finish(fig, "02-saturation-smoothgrad-ig", output_dir, show)
    return {"x": x_value, "score": score.item(), "gradient": vanilla,
            "smoothgrad": noisy_grads.mean().item(), "noise_std": noise_std,
            "draws": draws, "ig_rows": rows}


def interaction_demo(x_values=(1.0, 1.0), baseline=(0.0, 0.0),
                     steps=256, output_dir=None, show=False):
    fn = lambda batch: batch[:, 0] * batch[:, 1]
    x, b = tensor(x_values), tensor(baseline)
    score = fn(x[None]).item()
    ig = integrated_gradients(fn, x, b, steps)
    loo = []
    for i in range(2):
        edited = x.clone()
        edited[i] = b[i]
        loo.append(score-fn(edited[None]).item())
    rows = []
    for subset in [(0,), (1,), (0, 1)]:
        edited = x.clone()
        edited[list(subset)] = b[list(subset)]
        actual = score-fn(edited[None]).item()
        rows.append({"subset": [i+1 for i in subset], "actual_drop": actual,
                     "ig_sum": ig[list(subset)].sum().item(),
                     "loo_sum": sum(loo[i] for i in subset)})
    fig, ax = plt.subplots(figsize=(7.5, 4))
    pos = np.arange(3)
    for shift, field, color, label in [(-.25, "actual_drop", BLUE, "Actual removal"),
                                      (0, "ig_sum", ORANGE, "Sum of IG"),
                                      (.25, "loo_sum", GREEN, "Sum of LOO")]:
        ax.bar(pos+shift, [r[field] for r in rows], width=.25, color=color, label=label)
    ax.set(xticks=pos, xticklabels=["Remove x1", "Remove x2", "Remove both"],
           ylabel="Score difference / attribution sum", title="Multiplication creates a shared effect")
    ax.legend()
    finish(fig, "03-interaction-subsets", output_dir, show)
    return {"input": x.tolist(), "baseline": b.tolist(), "score": score,
            "ig": ig.tolist(), "loo": loo, "subsets": rows}


def layer_statistics_demo(weights=None, cumulative_f1=None, output_dir=None, show=False):
    if weights is None:
        weights = {12:.2, 11:.1, 10:.1, 6:.1, 5:.3, 4:.2}
    layers = np.arange(1, 13)
    w = np.array([weights.get(int(i), 0.0) for i in layers], dtype=float)
    # Constructed learning curve; the weight example above comes from the slide.
    if cumulative_f1 is None:
        cumulative_f1 = [70, 76, 79, 82, 82, 83, 86, 87, 90, 90, 90, 90, 90]
    scores = np.array(cumulative_f1, dtype=float)
    gains = np.diff(scores)
    gravity = float((layers*w).sum()/w.sum())
    expected = float((layers*gains).sum()/gains.sum()) if gains.sum() else None
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    axs[0].bar(layers, w, color=BLUE)
    axs[0].axvline(gravity, color=ORANGE, linestyle="--", label=f"Gravity = {gravity:.2f}")
    axs[0].set(xlabel="Layer", ylabel="Mixing weight", title="Slide's 12-layer example")
    axs[0].legend()
    axs[1].plot(np.arange(13), scores, marker="o", color=GREEN)
    axs[1].set(xlabel="Last available layer", ylabel="F1 points",
               title=f"Constructed F1 curve\nExpected layer = {expected:.2f}")
    finish(fig, "04-layer-statistics", output_dir, show)
    return {"weights": w.tolist(), "weight_sum": float(w.sum()), "gravity": gravity,
            "cumulative_f1_is_synthetic": True, "cumulative_f1": scores.tolist(),
            "gains": gains.tolist(), "expected_layer": expected}


def bracket_tree(tokens, distances):
    if len(tokens) == 1:
        return tokens[0]
    cut = int(np.argmax(distances)) + 1  # np.argmax selects the leftmost tie.
    return "(" + bracket_tree(tokens[:cut], distances[:cut-1]) + " " + \
           bracket_tree(tokens[cut:], distances[cut:]) + ")"


def parsing_demo(bias_scale=1.0, output_dir=None, show=False):
    tokens = "This is an example of constituency grammar".split()
    distances = np.array([10, 9, 8, 11, 7, 6], dtype=float)
    bias = bias_scale*np.array([6, 5, 4, 3, 2, 1], dtype=float)
    modified = distances+bias
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(6)
    ax.bar(x-.2, distances, width=.4, label="Original", color=BLUE)
    ax.bar(x+.2, modified, width=.4, label="With right bias", color=ORANGE)
    labels = [f"{tokens[i]} |\n{tokens[i+1]}" for i in range(6)]
    ax.set(xticks=x, xticklabels=labels, ylabel="Schematic boundary distance",
           title="The largest boundary is split first")
    ax.legend()
    finish(fig, "05-parsing-distances", output_dir, show)
    return {"tokens": tokens, "distances": distances.tolist(), "bias": bias.tolist(),
            "modified_distances": modified.tolist(),
            "original_tree": bracket_tree(tokens, distances),
            "biased_tree": bracket_tree(tokens, modified),
            "tie_rule": "leftmost maximum",
            "numbers_are_schematic_distances": True}


def control_task_demo(vocab_size=240, classes=4, train_fraction=.8, seed=2020,
                      updates=180, output_dir=None, show=False):
    """Synthetic fixed representations; this does not run a language model.
    Both representation types have vocab_size dimensions and the same probe.
    All occurrences of a word type share the same control label.
    """
    generator = torch.Generator().manual_seed(seed)
    true_labels = torch.arange(vocab_size) % classes
    true_labels = true_labels[torch.randperm(vocab_size, generator=generator)]
    probs = torch.bincount(true_labels, minlength=classes).to(DTYPE) / vocab_size
    control_labels = torch.multinomial(probs, vocab_size, replacement=True, generator=generator)
    identity = torch.eye(vocab_size, dtype=DTYPE)
    semantic = torch.zeros((vocab_size, vocab_size), dtype=DTYPE)
    semantic[torch.arange(vocab_size), true_labels] = 1.0
    split = int(vocab_size*train_fraction)
    order = torch.randperm(vocab_size, generator=generator)
    seen, unseen = order[:split], order[split:]
    results = []
    for name, features in [("Semantic signal", semantic), ("Word identity", identity)]:
        row = {"representation": name, "feature_dim": vocab_size}
        for target_name, labels in [("true", true_labels), ("control", control_labels)]:
            probe = nn.Linear(vocab_size, classes, dtype=DTYPE)
            nn.init.zeros_(probe.weight)
            nn.init.zeros_(probe.bias)
            optimizer = torch.optim.Adam(probe.parameters(), lr=.15)
            for _ in range(updates):
                logits = probe(features[seen])
                loss = nn.functional.cross_entropy(logits, labels[seen])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                pred = probe(features).argmax(1)
                row[target_name+"_seen_accuracy"] = (pred[seen] == labels[seen]).to(DTYPE).mean().item()
                row[target_name+"_unseen_accuracy"] = (pred[unseen] == labels[unseen]).to(DTYPE).mean().item()
                row[target_name+"_train_loss"] = loss.item()
        for group in ["seen", "unseen"]:
            row[group+"_selectivity"] = row["true_"+group+"_accuracy"] - row["control_"+group+"_accuracy"]
        results.append(row)
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    for ax, group in zip(axs, ["seen", "unseen"]):
        p = np.arange(2)
        ax.bar(p-.18, [r["true_"+group+"_accuracy"] for r in results], width=.36,
               color=BLUE, label="True task")
        ax.bar(p+.18, [r["control_"+group+"_accuracy"] for r in results], width=.36,
               color=ORANGE, label="Control task")
        ax.set(xticks=p, xticklabels=["Semantic signal", "Word identity"], ylim=(0,1.22),
               ylabel="Accuracy", title=group.capitalize()+" word types")
        ax.set_yticks(np.arange(0, 1.01, .2))
        ax.legend(loc="upper center", ncol=2, fontsize=8)
    finish(fig, "06-probe-control-task", output_dir, show)
    return {"synthetic": True, "same_probe_architecture": f"Linear({vocab_size}, {classes})",
            "train_word_types": len(seen), "unseen_word_types": len(unseen),
            "control_labels_are_fixed_per_type": True, "updates": updates,
            "first_word_types": [{"word": f"word_{i}", "true": int(true_labels[i]),
                                  "control": int(control_labels[i])} for i in range(12)],
            "results": results}


def dissection_iou_demo(intersection_counts=(1, 80), union_counts=(1, 100), output_dir=None, show=False):
    # Two 10x10 masks; use 0 <= intersection <= union <= 100.
    truth = np.zeros((2, 10, 10), dtype=bool)
    predicted = truth.copy()
    for row, (intersection, union) in enumerate(zip(intersection_counts, union_counts)):
        truth[row].flat[:union] = True
        predicted[row].flat[:intersection] = True
    intersections = (truth & predicted).sum((1, 2))
    unions = (truth | predicted).sum((1, 2))
    per_image = intersections/unions
    global_iou = intersections.sum()/unions.sum()
    fig, axs = plt.subplots(2, 2, figsize=(6, 5.5))
    for i in range(2):
        for j, (mask, title) in enumerate([(truth[i], "Concept mask"),
                                           (predicted[i], "Unit mask")]):
            axs[i,j].imshow(mask, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
            axs[i,j].set_title(f"Image {i+1}: {title}")
            axs[i,j].set_xticks([])
            axs[i,j].set_yticks([])
    fig.suptitle(f"Global IoU = {global_iou:.4f}; mean image IoU = {per_image.mean():.4f}")
    finish(fig, "07-global-iou", output_dir, show)
    return {"intersections": intersections.tolist(), "unions": unions.tolist(),
            "per_image_iou": per_image.tolist(), "global_iou": float(global_iou),
            "mean_image_iou": float(per_image.mean())}


def attention_demo(values=(1., 2., 3.), alpha=(.2,.6,.2), beta=(.4,.2,.4),
                   output_dir=None, show=False):
    v, a, b = np.array(values), np.array(alpha), np.array(beta)
    altered = v.copy()
    altered[-1] += 1.
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    x = np.arange(3)
    for weights, shift, color, name in [(a,-.18,BLUE,"Alpha"), (b,.18,ORANGE,"Beta")]:
        axs[0].bar(x+shift, weights, width=.36, color=color, label=name)
        axs[1].bar(x+shift, weights*v, width=.36, color=color, label=name)
    axs[0].set(ylabel="Attention weight", title="Different distributions")
    axs[1].set(ylabel="Weight times value", title=f"Output: {a@v:.3f} vs {b@v:.3f}")
    for ax in axs:
        ax.set_xticks(x, ["Position 1","Position 2","Position 3"])
        ax.legend()
    finish(fig, "08-attention-values", output_dir, show)
    return {"values": v.tolist(), "alpha": a.tolist(), "beta": b.tolist(),
            "row_sums": [float(a.sum()), float(b.sum())],
            "outputs": [float(a@v), float(b@v)],
            "delta_weight_sum": float((b-a).sum()), "delta_output": float((b-a)@v),
            "altered_values": altered.tolist(), "altered_outputs": [float(a@altered), float(b@altered)]}


def template_demo(peak=(1, 3), falloff=.8, output_dir=None, show=False):
    # A teaching example of the template operation, not a trained CNN.
    feature = np.array([[.2,.6,.9,1.2,.4],
                        [.1,.5,1.5,5.0,1.1],
                        [.2,.7,1.0,1.4,.5],
                        [.8,.3,.5,.3,.1],
                        [4.0,1.0,.2,.1,.1]], dtype=float)
    feature[1,3] = 2.0
    feature[peak] = 5.0
    selected = tuple(int(x) for x in np.unravel_index(feature.argmax(), feature.shape))
    rr, cc = np.indices(feature.shape)
    distance = abs(rr-selected[0])+abs(cc-selected[1])
    template = np.maximum(1.0-falloff*distance, -1.0)
    masked = np.maximum(feature*template, 0)
    fig, axs = plt.subplots(1, 3, figsize=(9, 3.5))
    for ax, arr, title in zip(axs, [feature, template, masked],
                              ["Activation", "Selected template", "ReLU(activation * template)"]):
        if title == "Selected template":
            im = ax.imshow(arr, cmap="coolwarm", vmin=-1, vmax=1)
        else:
            im = ax.imshow(arr, cmap="viridis", vmin=0, vmax=5)
        ax.set_title(title)
        ax.set_xticks(range(5)); ax.set_yticks(range(5))
        fig.colorbar(im, ax=ax, fraction=.046)
    finish(fig, "09-single-peak-template", output_dir, show)
    return {"synthetic": True, "selected_peak_zero_based": list(selected),
            "falloff": falloff, "activation": feature.tolist(),
            "template": template.tolist(), "masked": masked.tolist()}


def logit_offset_demo(logits=(1.,2.,3.), common_shift=10., scale=2.,
                      output_dir=None, show=False):
    f = tensor(logits)
    variants = {"Original":f, "Common shift":f+common_shift, "Scaled":f*scale}
    rows = []
    for name, val in variants.items():
        lse = torch.logsumexp(val, 0).item()
        rows.append({"name":name, "logits":val.tolist(),
                     "probabilities":torch.softmax(val,0).tolist(),
                     "log_unnormalized_density":lse, "energy":-lse})
    fig, axs = plt.subplots(1,2,figsize=(9,3.8))
    pos = np.arange(len(logits))
    for i, row in enumerate(rows):
        axs[0].bar(pos+(i-1)*.24, row["probabilities"], width=.24,
                   color=[BLUE,ORANGE,GREEN][i], label=row["name"])
    axs[0].set(xticks=pos, xticklabels=[f"Class {i+1}" for i in pos],
               ylabel="Probability", title="Common shifts cancel in softmax")
    axs[0].legend()
    axs[1].bar([r["name"] for r in rows], [r["log_unnormalized_density"] for r in rows],
               color=[BLUE,ORANGE,GREEN])
    axs[1].set(ylabel="Log-sum-exp", title="Unnormalized density changes")
    finish(fig, "10-logit-offset", output_dir, show)
    return {"common_shift":common_shift, "scale":scale, "rows":rows,
            "softmax_shift_max_error":float((torch.softmax(f,0)-torch.softmax(f+common_shift,0)).abs().max()),
            "logsumexp_shift":rows[1]["log_unnormalized_density"]-rows[0]["log_unnormalized_density"]}


def langevin_demo(chains=4000, steps=(0,20,200,1000), step_size=.08,
                  means=(-2.,2.), std=.75, seed=2020, output_dir=None, show=False):
    """Sample a known normalized 1D Gaussian mixture, not a trained image JEM."""
    rng = torch.Generator().manual_seed(seed)
    mu = tensor(means)
    weights = torch.full((len(means),), 1/len(means), dtype=DTYPE)

    def energy(x):
        z = (x[:,None]-mu[None,:])/std
        log_component = -.5*z.square()-math.log(std)-.5*math.log(2*math.pi)+weights.log()
        return -torch.logsumexp(log_component, dim=1)

    x = -6+12*torch.rand(chains, generator=rng, dtype=DTYPE)
    snapshots = {}
    if 0 in steps:
        snapshots[0] = x.clone()
    for step in range(1, max(steps)+1):
        x = x.detach().requires_grad_(True)
        gradient = torch.autograd.grad(energy(x).sum(), x)[0]
        noise = math.sqrt(step_size)*torch.randn(chains, generator=rng, dtype=DTYPE)
        x = (x-.5*step_size*gradient+noise).detach()
        if step in steps:
            snapshots[step] = x.clone()
    grid = torch.linspace(-6,6,800,dtype=DTYPE)
    with torch.no_grad():
        density = torch.exp(-energy(grid)).numpy()
    fig, axs = plt.subplots(1,len(steps),figsize=(3.1*len(steps),3.5),squeeze=False)
    statistics = []
    for ax, step in zip(axs[0],steps):
        samples = snapshots[step].numpy()
        ax.hist(samples,bins=60,range=(-6,6),density=True,alpha=.6,color=BLUE,label="Samples")
        ax.plot(grid.numpy(),density,color=ORANGE,label="Target density")
        ax.set(title=f"{step} updates",xlabel="x",ylabel="Density",xlim=(-6,6),ylim=(0,.4))
        statistics.append({"steps":step,"sample_mean":float(samples.mean()),
                           "sample_variance":float(samples.var()),"fraction_positive":float((samples>0).mean())})
    axs[0,0].legend(fontsize=8)
    finish(fig,"11-langevin-mixture",output_dir,show)
    target_mean=float(mu.mean())
    target_variance=float((mu.square().mean()+std**2)-target_mean**2)
    return {"model":"known_equal_weight_gaussian_mixture","means":list(means),"std":std,
            "chains":chains,"step_size":step_size,"noise_variance":step_size,
            "target_mean":target_mean,"target_variance":target_variance,"snapshots":statistics}


def calibration_ood_demo(confidences=None, correct=None, edges=(0.,.6,.8,1.),
                         in_scores=(.9,.8,.7,.4), out_scores=(.6,.3,.2,.1),
                         output_dir=None, show=False):
    if confidences is None:
        confidences=[.55,.65,.75,.85,.95,.95,.85,.75,.65,.55]
    if correct is None:
        correct=[1,0,1,0,1,0,1,1,0,1]
    confidence=np.array(confidences,dtype=float)
    accuracy=np.array(correct,dtype=float)
    bin_rows=[]
    for i,(low,high) in enumerate(zip(edges[:-1],edges[1:])):
        inside=(confidence>=low)&((confidence<=high) if i==len(edges)-2 else (confidence<high))
        count=int(inside.sum())
        if count:
            mean_conf=float(confidence[inside].mean())
            mean_acc=float(accuracy[inside].mean())
            term=count/len(confidence)*abs(mean_acc-mean_conf)
            bin_rows.append({"lower":low,"upper":high,"count":count,"confidence":mean_conf,
                             "accuracy":mean_acc,"ece_contribution":term})
    ece=sum(row["ece_contribution"] for row in bin_rows)
    ins,outs=np.array(in_scores),np.array(out_scores)
    differences=ins[:,None]-outs[None,:]
    auc=float(((differences>0)+.5*(differences==0)).mean())
    thresholds=np.r_[np.inf,np.sort(np.unique(np.r_[ins,outs]))[::-1]]
    tpr=np.array([(ins>=t).mean() for t in thresholds])
    fpr=np.array([(outs>=t).mean() for t in thresholds])
    trapezoid_auc=float(np.sum(np.diff(fpr)*(tpr[1:]+tpr[:-1])/2))
    fig,axs=plt.subplots(1,2,figsize=(9,4))
    p=np.arange(len(bin_rows))
    axs[0].bar(p-.18,[r["confidence"] for r in bin_rows],width=.36,color=ORANGE,label="Confidence")
    axs[0].bar(p+.18,[r["accuracy"] for r in bin_rows],width=.36,color=BLUE,label="Accuracy")
    axs[0].set(xticks=p,xticklabels=[f'{r["lower"]:.1f} to {r["upper"]:.1f}' for r in bin_rows],
               ylim=(0,1.1),ylabel="Fraction",title=f"Synthetic calibration: ECE={ece:.3f}")
    axs[0].legend()
    axs[1].plot(fpr,tpr,marker="o",color=GREEN,label=f"AUROC={auc:.4f}")
    axs[1].plot([0,1],[0,1],linestyle="--",color="gray",label="Random ranking")
    axs[1].set(xlabel="False-positive rate",ylabel="True-positive rate",title="In-distribution is positive")
    axs[1].legend()
    finish(fig,"12-calibration-ood",output_dir,show)
    return {"synthetic":True,"bins":bin_rows,"ece":ece,"in_scores":ins.tolist(),
            "out_scores":outs.tolist(),"auroc_pairwise":auc,"auroc_curve":trapezoid_auc,
            "auc_agreement_residual":auc-trapezoid_auc}


def run_all(output_dir=DEFAULT_OUTPUT, show=False):
    torch.set_num_threads(1)
    common={"output_dir":output_dir,"show":show}
    results={
        "linear_lrp":linear_lrp_demo(**common),
        "saturation":saturation_demo(**common),
        "interaction":interaction_demo(**common),
        "layers":layer_statistics_demo(**common),
        "parsing":parsing_demo(**common),
        "controls":control_task_demo(**common),
        "dissection":dissection_iou_demo(**common),
        "attention":attention_demo(**common),
        "template":template_demo(**common),
        "logits":logit_offset_demo(**common),
        "langevin":langevin_demo(**common),
        "calibration_ood":calibration_ood_demo(**common)
    }
    results["environment"]={"torch":torch.__version__,"numpy":np.__version__,"device":"cpu"}
    return results


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args()
    results=run_all(args.output)
    result_path=ROOT/"sources"/"notes"/"20261120-explainable-ta2020-experiment-results.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    summary={
        "linear_score":results["linear_lrp"]["linear_score"],
        "linear_contributions":results["linear_lrp"]["contributions"],
        "lrp_input_relevance":results["linear_lrp"]["lrp_input_relevance"],
        "interaction_ig":results["interaction"]["ig"],
        "interaction_loo":results["interaction"]["loo"],
        "gravity":results["layers"]["gravity"],
        "control_results":results["controls"]["results"],
        "global_iou":results["dissection"]["global_iou"],
        "attention_outputs":results["attention"]["outputs"],
        "logsumexp_shift":results["logits"]["logsumexp_shift"],
        "langevin":results["langevin"]["snapshots"],
        "ece":results["calibration_ood"]["ece"],
        "auroc":results["calibration_ood"]["auroc_pairwise"],
        "result_file":str(result_path),
        "plot_directory":str(args.output)
    }
    print(json.dumps(summary,ensure_ascii=False,indent=2))
