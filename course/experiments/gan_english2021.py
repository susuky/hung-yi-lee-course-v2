"""Four small calculations for the 2021 English GAN lectures.

Run from the project root. All data and masks are specified below.
The figures and JSON contain all four specified teaching calculations.
"""
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/gan-english2021"
FIG = ROOT / "assets/figures/gan-english2021"


def mixing_example(rate=0.1, steps=60):
    pairs = torch.tensor([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    x, z = pairs[:, 0], pairs[:, 1]
    summed = (x + z)[:, None]
    projected = torch.stack((x, torch.zeros_like(x)), 1)
    projected = projected + torch.stack((torch.zeros_like(z), z), 1)
    result = {"pairs": pairs.tolist(), "target_x": x.tolist(),
              "sum": summed[:, 0].tolist(), "rate": rate, "steps": steps,
              "sum_optimal_prediction": [-1., 0., 0., 1.],
              "sum_irreducible_mse": 0.5, "models": {}}
    for name, features in [("scalar_sum", summed), ("concatenation", pairs),
                           ("projected_sum", projected)]:
        weight = torch.zeros(features.shape[1], requires_grad=True)
        trace = []
        for step in range(steps + 1):
            pred = features @ weight
            loss = (pred - x).square().mean()
            grad, = torch.autograd.grad(loss, weight)
            trace.append({"step": step, "weight": weight.detach().tolist(),
                          "prediction": pred.detach().tolist(),
                          "loss": loss.item(), "gradient": grad.tolist()})
            if step < steps:
                weight = (weight - rate * grad).detach().requires_grad_(True)
        result["models"][name] = trace
    return result


def loss_value(score, method):
    if method == "bce_logits":
        return F.softplus(-score)
    if method == "sigmoid_mse":
        return 0.5 * (torch.sigmoid(score) - 1).square()
    if method == "raw_lsgan":
        return 0.5 * (score - 1).square()
    raise ValueError(method)


def score_loss_examples(rate=0.1):
    rows = []
    for value in [-4., -1., 0., 1., 4.]:
        for method in ["bce_logits", "sigmoid_mse", "raw_lsgan"]:
            score = torch.tensor(value, requires_grad=True)
            loss = loss_value(score, method)
            grad, = torch.autograd.grad(loss, score)
            after = score.detach() - rate * grad
            rows.append({"score": value, "sigmoid": torch.sigmoid(score).item(),
                         "method": method, "loss": loss.item(),
                         "gradient": grad.item(), "rate": rate,
                         "score_after": after.item(),
                         "loss_after": loss_value(after, method).item()})
    return rows


def critic_loss(a, separation, lam, method):
    norm = a.abs()
    deviation = norm - 1
    penalty = deviation.square() if method == "GP" else F.relu(deviation).square()
    gap = separation * a
    return -gap + lam * penalty, gap, penalty


def penalty_examples(lam=10., rate=0.02, steps=60):
    examples = []
    for separation in [0., 2.]:
        for method in ["GP", "LP"]:
            a = torch.tensor(0.4, requires_grad=True)
            trace = []
            for step in range(steps + 1):
                loss, gap, penalty = critic_loss(a, separation, lam, method)
                grad, = torch.autograd.grad(loss, a)
                trace.append({"step": step, "a": a.item(), "gap": gap.item(),
                              "unweighted_penalty": penalty.item(),
                              "weighted_penalty": (lam * penalty).item(),
                              "critic_loss": loss.item(), "gradient": grad.item()})
                if step < steps:
                    a = (a - rate * grad).detach().requires_grad_(True)
            if separation == 0 and method == "LP":
                minimizers = "Every a in [0,1] in the stated nonnegative family"
            else:
                minimizers = 1. + separation / (2 * lam)
            examples.append({"method": method, "separation": separation,
                             "lambda": lam, "rate": rate,
                             "nonnegative_family_minimizer": minimizers,
                             "trace": trace})
    return examples


def ct_values(weight, x=1., margin=0.):
    """Two fixed inverted-dropout masks, applied to a two-coordinate hidden layer."""
    masks = torch.tensor([[2., 0.], [0., 2.]])
    hidden = masks * (weight * x)
    scores = hidden.sum(1)
    output_distance = (scores[0] - scores[1]).abs()
    feature_distance = torch.linalg.vector_norm(hidden[0] - hidden[1])
    ct = F.relu(output_distance + 0.1 * feature_distance - margin)
    # Input gradients of the two masked scalar critics are 2*w1 and 2*w2.
    branch_input_slopes = (masks * weight).sum(1)
    branch_gp = (branch_input_slopes.abs() - 1).square()
    return {"hidden": hidden, "scores": scores,
            "output_distance": output_distance, "feature_distance": feature_distance,
            "ct": ct, "branch_input_slopes": branch_input_slopes,
            "branch_gp": branch_gp, "mean_gp": branch_gp.mean()}


def serialize_ct(values):
    return {key: value.detach().tolist() for key, value in values.items()}


def consistency_example(rate=0.05, multiplier=2., margin=0.):
    weight = torch.tensor([0.8, 0.2], requires_grad=True)
    before = ct_values(weight, margin=margin)
    loss = multiplier * before["ct"]
    grad, = torch.autograd.grad(loss, weight)
    after_weight = weight.detach() - rate * grad
    after = ct_values(after_weight, margin=margin)
    equal = ct_values(torch.tensor([0.5, 0.5]), margin=margin)
    return {"x": 1., "initial_weight": weight.detach().tolist(),
            "masks": [[2., 0.], [0., 2.]], "margin": margin,
            "ct_multiplier": multiplier, "rate": rate,
            "before": serialize_ct(before), "loss_before": loss.item(),
            "gradient": grad.tolist(), "weight_after": after_weight.tolist(),
            "after": serialize_ct(after),
            "loss_after": (multiplier * after["ct"]).item(),
            "equal_weight": [0.5, 0.5], "equal_weight_values": serialize_ct(equal)}


def plot_examples(result):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "savefig.facecolor": "white"})
    blue, orange, green = "#2865a8", "#c55a16", "#24815c"
    paths = []

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    ax = axes[0]
    ax.axis("off")
    rows = [[-1, -1, -2, -1], [-1, 1, 0, -1], [1, -1, 0, 1], [1, 1, 2, 1]]
    tab = ax.table(cellText=rows, colLabels=["x", "z", "x + z", "target x"],
                   cellLoc="center", loc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(15)
    tab.scale(1, 2.1)
    for row in [2, 3]:
        for col in range(4):
            tab[row, col].set_facecolor("#fff1df")
    ax.set_title("Same sum, conflicting targets", pad=20)
    ax.text(.5, .08, "u = 0: best prediction 0\nFour-row MSE = (0 + 1 + 1 + 0) / 4 = 0.5",
            ha="center", va="center", transform=ax.transAxes)
    ax = axes[1]
    for name, label, color, style in [
        ("scalar_sum", "scalar sum", orange, "-"),
        ("concatenation", "concatenation", blue, "-"),
        ("projected_sum", "projected sum", green, "--")]:
        trace = result["mixing"]["models"][name]
        ax.plot([r["step"] for r in trace], [r["loss"] for r in trace],
                style, color=color, label=label, linewidth=2.5)
    ax.axhline(.5, color=orange, alpha=.4, linestyle=":")
    ax.set(xlabel="Gradient descent step (rate = 0.1)", ylabel="Four-row mean squared error",
           title="Learned readout from each input", xlim=(0, 30), ylim=(-.02, 1.04))
    ax.legend(frameon=False)
    path = FIG / "01-input-combination.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path.relative_to(ROOT).as_posix())

    scores = torch.linspace(-6, 6, 401)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for method, label, color in [("bce_logits", "BCE on logits", blue),
                                 ("sigmoid_mse", "MSE after sigmoid", green),
                                 ("raw_lsgan", "Raw least squares", orange)]:
        values = scores.clone().requires_grad_(True)
        losses = loss_value(values, method)
        gradients, = torch.autograd.grad(losses.sum(), values)
        axes[0].plot(scores, losses.detach(), color=color, label=label, linewidth=2)
        axes[1].plot(scores, gradients, color=color, label=label, linewidth=2)
    for ax in axes:
        ax.axvline(-4, color="#777777", linestyle=":", linewidth=1)
        ax.axhline(0, color="#777777", linewidth=.7)
        ax.set_xlabel("Raw scalar score s (target = 1)")
    axes[0].set(title="Output and loss are chosen together", ylabel="Loss")
    axes[1].set(title="Derivative with respect to s", ylabel="dL / ds")
    axes[0].legend(frameon=False)
    path = FIG / "02-score-loss-gradients.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path.relative_to(ROOT).as_posix())

    a = torch.linspace(0, 1.65, 331)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for ax, separation, title in zip(axes, [0., 2.],
                                    ["Matched distributions", "Real at 0, generated at 2"]):
        for method, color in [("GP", orange), ("LP", blue)]:
            loss, _, _ = critic_loss(a, separation, 10., method)
            ax.plot(a, loss, label=method, color=color, linewidth=2.6)
        ax.axhline(0, color="#777777", linewidth=.7)
        ax.axvspan(0, 1, color=green, alpha=.07)
        ax.set(xlabel="a in critic f(x) = -a x", ylabel="Critic loss (minimize)",
               title=title, xlim=(0, 1.65))
        ax.legend(frameon=False)
    axes[0].annotate("LP minimum: every a in [0,1]", xy=(.5, 0),
                     xytext=(.2, 4.8), arrowprops={"arrowstyle": "->"})
    axes[1].scatter([1.1], [-2.1], color="#333333", zorder=5)
    axes[1].annotate("Both minima: a = 1.1", xy=(1.1, -2.1),
                     xytext=(.42, 2.9), arrowprops={"arrowstyle": "->"})
    path = FIG / "03-gp-versus-lp.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path.relative_to(ROOT).as_posix())

    ct = result["consistency"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for name, color in [("before", orange), ("after", blue)]:
        h = np.array(ct[name]["hidden"])
        axes[0].plot(h[:, 0], h[:, 1], "o-", color=color, label=name, linewidth=2)
        for point, mask in zip(h, ["mask A", "mask B"]):
            axes[0].annotate(f"{name}: {mask}", point, xytext=(5, 7),
                             textcoords="offset points", color=color, fontsize=10)
    axes[0].set(xlabel="Hidden coordinate 1", ylabel="Hidden coordinate 2",
                title="Two dropout passes of the same real x", xlim=(-.08, 1.8), ylim=(-.08, 1.3))
    axes[0].legend(frameon=False)
    axes[0].set_aspect("equal")
    labels = ["Score distance", "0.1 x feature distance", "CT"]
    pos = np.arange(3)
    before = [ct["before"]["output_distance"], .1 * ct["before"]["feature_distance"],
              ct["before"]["ct"]]
    after = [ct["after"]["output_distance"], .1 * ct["after"]["feature_distance"],
             ct["after"]["ct"]]
    axes[1].bar(pos - .17, before, width=.34, color=orange, label="before")
    axes[1].bar(pos + .17, after, width=.34, color=blue, label="after")
    axes[1].set_xticks(pos, labels, fontsize=10)
    axes[1].set(title="One update of 2 x CT (rate = 0.05)", ylabel="Unweighted terms")
    axes[1].legend(frameon=False)
    path = FIG / "04-dropout-consistency.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path.relative_to(ROOT).as_posix())
    return paths


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"description": "Specified finite teaching examples for English GAN 1/2",
              "dtype": "float64", "torch_version": torch.__version__,
              "mixing": mixing_example(), "score_losses": score_loss_examples(),
              "penalties": penalty_examples(), "consistency": consistency_example()}
    result["figures"] = plot_examples(result)
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    print("Input combination, after one step:")
    for name, trace in result["mixing"]["models"].items():
        print(name, trace[1], "final MSE", trace[-1]["loss"])
    print("Losses at s = -4:")
    for row in result["score_losses"]:
        if row["score"] == -4:
            print(row)
    print("GP/LP, initial and first update:")
    for case in result["penalties"]:
        print(case["separation"], case["method"], case["trace"][:2],
              "minimizer", case["nonnegative_family_minimizer"])
    print("CT:", json.dumps(result["consistency"], indent=2))
    print("Figures:", result["figures"])


if __name__ == "__main__":
    main()
