"""Three decisions in learning: a small, fully reproducible 2023 lesson example."""
from pathlib import Path
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/mlbasics2023-three-decisions"
FIG = ROOT / "assets/figures/mlbasics2023-three-decisions"


def loss_parts(theta, lam=0.25):
    a, b = np.asarray(theta, dtype=float)
    supervised = float((a + b - 1.0) ** 2)
    consistency = float((2.0 * a) ** 2)
    return {
        "supervised": supervised,
        "consistency": consistency,
        "weighted_consistency": float(lam * consistency),
        "total": float(supervised + lam * consistency),
    }


def gradient(theta, lam=0.25):
    a, b = np.asarray(theta, dtype=float)
    residual = a + b - 1.0
    return np.array([2.0 * residual + 8.0 * lam * a, 2.0 * residual])


def descend(eta, steps=40, lam=0.25, initial=(1.0, 0.0)):
    theta = np.array(initial, dtype=float)
    history = []
    for step in range(steps + 1):
        history.append({
            "step": step, "a": float(theta[0]), "b": float(theta[1]),
            **loss_parts(theta, lam),
        })
        if step < steps:
            theta = theta - eta * gradient(theta, lam)
    return history


def calculate():
    predictions = np.array([101, 18, 200], dtype=float)
    labels = np.array([103, 17, 212], dtype=float)
    absolute = np.abs(predictions - labels)
    candidates = []
    for name, theta in [("A: f(x)=x", (1, 0)), ("B: f(x)=1", (0, 1)), ("C: f(x)=2", (0, 2))]:
        a, b = theta
        candidates.append({
            "name": name, "a": a, "b": b,
            "prediction_at_labelled_x": a + b,
            "prediction_at_unlabelled_x": -a + b,
            **loss_parts(theta),
        })
    hessian = np.array([[4.0, 2.0], [2.0, 2.0]])
    eigenvalues = np.linalg.eigvalsh(hessian)
    runs = {str(eta): descend(eta) for eta in [0.01, 0.1, 0.5]}
    restricted = []
    for lam in [0.0, 0.05, 0.25, 1.0]:
        a = 1.0 / (1.0 + 4.0 * lam)
        restricted.append({"lambda": lam, "a": a, "b": 0.0, **loss_parts((a, 0), lam)})
    x = np.array([3.0, 1.0, 4.0])
    kernel = np.array([1.0, -1.0])
    tied_dense = np.array([[kernel[0], kernel[1], 0.0], [0.0, kernel[0], kernel[1]]])
    local_output = np.array([x[:2] @ kernel, x[1:] @ kernel])
    p = 0.01
    y = 1.0
    return {
        "description": "Author-created scalar example; the two original absolute-error calculations are copied from ML basic v8 p12-13.",
        "original_slide": {
            "predictions": predictions.tolist(), "labels": labels.tolist(),
            "absolute_errors": absolute.tolist(), "sum_absolute_error": float(absolute.sum()),
            "shown_semisupervised_label_error": 2,
            "shown_semisupervised_pair_error": 81,
            "shown_semisupervised_total": 83,
        },
        "setup": {
            "labelled": {"x": 1.0, "y": 1.0},
            "unlabelled_x": -1.0,
            "assumption": "x=1 and x=-1 are two views whose scalar target should agree.",
            "family": "f(x)=a*x+b",
            "supervised": "(a+b-1)^2",
            "consistency": "4*a^2",
            "lambda": 0.25,
            "initial": [1.0, 0.0],
            "steps": 40,
        },
        "candidates": candidates,
        "affine_optimum_for_positive_lambda": {"a": 0.0, "b": 1.0, "total": 0.0},
        "restricted_b_zero": restricted,
        "hessian": hessian.tolist(),
        "eigenvalues": eigenvalues.tolist(),
        "stable_eta_upper_open": float(2.0 / eigenvalues[-1]),
        "runs": runs,
        "convolution": {
            "input": x.tolist(), "kernel": kernel.tolist(),
            "tied_dense_matrix": tied_dense.tolist(),
            "sliding_output": local_output.tolist(),
            "matrix_output": (tied_dense @ x).tolist(),
            "free_dense_weight_count": 6, "shared_kernel_weight_count": 2,
            "bias": "none", "stride": 1, "padding": "valid",
        },
        "classification": {
            "p": p, "y": y,
            "binary_cross_entropy": -math.log(p),
            "squared_probability_error": (p - y) ** 2,
            "d_binary_cross_entropy_d_logit": p - y,
            "d_squared_probability_error_d_logit": 2.0 * (p - y) * p * (1.0 - p),
        },
    }


def plots(results):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    colors = ["#2f68b1", "#15756b", "#b45a13"]
    xx = np.linspace(-1.2, 1.2, 241)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), constrained_layout=True)
    for c, color in zip(results["candidates"], colors):
        axes[0].plot(xx, c["a"] * xx + c["b"], color=color, lw=2.3, label=c["name"])
    axes[0].scatter([1], [1], s=110, marker="*", color="#a82135", zorder=5, label="observed (1, 1)")
    axes[0].axvline(-1, color="#737373", linestyle=":", linewidth=1.5)
    axes[0].text(-1.14, -1.42, "unlabelled x=-1", fontsize=10)
    axes[0].set(xlabel="x", ylabel="prediction f(x)", xlim=(-1.22, 1.22), ylim=(-1.6, 2.35), title="One observed answer, several possible functions")
    axes[0].legend(loc="upper left", fontsize=9)
    indices = np.arange(3)
    supervised = np.array([c["supervised"] for c in results["candidates"]])
    weighted = np.array([c["weighted_consistency"] for c in results["candidates"]])
    axes[1].bar(indices, supervised, color="#2f68b1", label="labelled squared error")
    axes[1].bar(indices, weighted, bottom=supervised, color="#b45a13", label="0.25 x consistency")
    axes[1].set(xticks=indices, xticklabels=["A: x", "B: 1", "C: 2"], ylabel="objective J", ylim=(0, 1.4), title="The added rule changes the ranking")
    for i, c in enumerate(results["candidates"]):
        axes[1].text(i, c["total"] + 0.06, f"J={c['total']:.0f}", ha="center")
    axes[1].legend(loc="upper center", fontsize=9)
    fig.savefig(FIG / "01-functions-and-loss.png", dpi=140)
    plt.close(fig)

    aa = np.linspace(-0.3, 1.2, 300)
    bb = np.linspace(-0.3, 1.3, 300)
    A, B = np.meshgrid(aa, bb)
    J = (A + B - 1) ** 2 + A ** 2
    fig, ax = plt.subplots(figsize=(7.1, 5.2), constrained_layout=True)
    contours = ax.contour(A, B, J, levels=[0.05, 0.1, 0.25, 0.5, 1, 2, 3], colors="#9cabb5", linewidths=0.9)
    ax.clabel(contours, inline=True, fontsize=9)
    ax.axhline(0, color="#b45a13", linestyle="--", label="restricted family b=0")
    run = results["runs"]["0.1"]
    path = np.array([[r["a"], r["b"]] for r in run])
    ax.plot(path[:, 0], path[:, 1], "o-", color="#2f68b1", markersize=3.5, linewidth=1.7, label="GD: eta=0.1, 40 steps")
    ax.scatter([1], [0], color="#2f68b1", s=65, zorder=5)
    ax.annotate("start (1,0), J=1", (1, 0), xytext=(0.72, -0.21), fontsize=10)
    ax.scatter([0.5], [0], color="#b45a13", s=90, marker="D", zorder=6, label="best with b=0: (0.5,0), J=0.5")
    ax.scatter([0], [1], color="#15756b", s=170, marker="*", zorder=6, label="affine optimum: (0,1), J=0")
    ax.set(xlabel="a", ylabel="b", xlim=(-0.3, 1.2), ylim=(-0.3, 1.3), title="The objective is fixed; the allowed parameter set changes")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.savefig(FIG / "02-family-and-search.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), constrained_layout=True)
    for (rate, run), color in zip(results["runs"].items(), colors):
        steps = [r["step"] for r in run]
        losses = [r["total"] for r in run]
        axes[0].semilogy(steps, losses, color=color, linewidth=2, label=f"eta={rate}")
        axes[1].plot(steps[:9], losses[:9], "o-", color=color, linewidth=2, markersize=4, label=f"eta={rate}")
    axes[0].set(xlabel="update count", ylabel="J (log scale)", title="Same start and objective, different step sizes")
    axes[1].set(xlabel="update count", ylabel="J", xlim=(0, 4), ylim=(0, 14.5), title="First four updates: eta=0.5 starts 1, 1, 2, 5, 13")
    axes[0].legend()
    axes[1].legend()
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(FIG / "03-learning-rates.png", dpi=140)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = calculate()
    plots(results)
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Original absolute-error sum:", results["original_slide"]["sum_absolute_error"])
    print("Semi-supervised shown terms:", results["original_slide"]["shown_semisupervised_total"])
    print("Stable learning-rate interval: 0 < eta <", results["stable_eta_upper_open"])
    for rate, run in results["runs"].items():
        row = run[-1]
        print("eta", rate, "step", row["step"], "a", row["a"], "b", row["b"], "J", row["total"])
    print("Convolution outputs:", results["convolution"]["sliding_output"])
    print("Logit gradients:", results["classification"]["d_binary_cross_entropy_d_logit"], results["classification"]["d_squared_probability_error_d_logit"])
    print("Results:", OUT.relative_to(ROOT).as_posix())
    print("Figures:", FIG.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
