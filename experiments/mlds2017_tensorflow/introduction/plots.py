from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

ROOT = Path(__file__).resolve().parent
COLORS = ["#b65b2e", "#276d77", "#8061a0", "#4a7d49", "#bf9835"]
plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.grid": True, "grid.alpha": .16, "figure.facecolor": "#fffdf8",
                     "axes.facecolor": "#fffdf8", "savefig.facecolor": "#fffdf8"})

def make_plots(output=ROOT / "outputs"):
    output = Path(output)
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    mechanism = json.loads((output / "mechanisms.json").read_text())
    standard = json.loads((output / "bias-point-one/training.json").read_text())
    zero = json.loads((output / "bias-zero/training.json").read_text())
    network = np.load(output / "bias-point-one/network.npz")
    x, y = network["x"].ravel(), network["y"].ravel()
    saved = []
    def save(fig, name):
        fig.savefig(figures / name, dpi=145, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), gridspec_kw={"width_ratios": [2, 1, 1]})
    for ax, matrix, title in zip(axes, [np.array([[3, 3]]), np.array([[2], [2]]), np.array([[12]])],
                                  ["A: (1, 2)", "B: (2, 1)", "A @ B: (1, 1)"]):
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=12)
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                ax.text(column, row, str(matrix[row, column]), ha="center", va="center",
                        color="white" if matrix[row, column] > 7 else "#203640", fontsize=25)
        ax.set_title(title); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle("Build MatMul in the graph; Session.run returns [[12]]", y=1.05)
    save(fig, "session-matmul.png")

    fig, ax = plt.subplots(figsize=(10, 4.6))
    xpos = np.arange(4)
    before, after = [3, 3, 4, 4], [8, 8, 77, 4]
    ax.bar(xpos - .18, before, width=.36, label="Initialized", color=COLORS[1])
    bars = ax.bar(xpos + .18, after, width=.36, label="After assignments", color=COLORS[0])
    for i, (b, a) in enumerate(zip(before, after)):
        ax.text(i - .18, b + 1, str(b), ha="center", fontsize=11)
        ax.text(i + .18, a + 1, str(a), ha="center", fontsize=11)
    ax.set_xticks(xpos, ["get_variable var3", "get_variable var3\n(reused)", "Variable var4", "Variable var4\n(created again)"])
    ax.set_ylim(0, 88); ax.set_ylabel("Stored value")
    ax.set_title("var3 is shared; the two var4 variables have separate storage")
    ax.legend(loc="upper left"); fig.tight_layout()
    save(fig, "scope-values.png")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    gradient = mechanism["gradient"]
    for values, label, color in [
        ([1., 2.], "Target", "#202e3b"),
        (np.array(gradient["predictions_before"]).ravel(), "Before: w=.50, b=.10", COLORS[0]),
        (np.array(gradient["predictions_after"]).ravel(), "After: w=.72, b=.23", COLORS[1])]:
        ax.plot([1, 2], values, "o-", label=label, color=color, linewidth=2)
        for xx, yy in zip([1, 2], values):
            ax.annotate(f"{yy:.2f}", (xx, yy), xytext=(6, 12 if label == "Target" else -15), textcoords="offset points", color=color)
    ax.set_xlim(.8, 2.5); ax.set_ylim(.4, 2.25)
    ax.set_xlabel("x"); ax.set_ylabel("Prediction"); ax.set_xticks([1, 2])
    ax.set_title("One gradient step: MSE .48500 -> .05570")
    ax.legend(loc="upper left"); fig.tight_layout()
    save(fig, "gradient-step.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].scatter(x, y, s=10, alpha=.3, color="#555f65", label="300 noisy points")
    axes[0].plot(x, x*x-.5, color="#777777", ls="--", label="x^2 - .5")
    axes[0].plot(x, standard["snapshots"]["1000"], color=COLORS[0], lw=2.8, label="31-parameter network")
    axes[0].set(xlabel="x", ylabel="y", title="After 1,000 updates")
    axes[0].legend(fontsize=10)
    log = standard["loss_log"]
    axes[1].semilogy([v["updates"] for v in log], [v["mse"] for v in log], color=COLORS[0], lw=2.3)
    axes[1].set(xlabel="Completed updates", ylabel="Training MSE (log scale)", title="Same training data at every update")
    fig.tight_layout(); save(fig, "parabola-training.png")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4))
    for ax, step in zip(axes.ravel(), [0, 10, 100, 1000]):
        ax.scatter(x, y, s=7, alpha=.24, color="#536670")
        ax.plot(x, standard["snapshots"][str(step)], color=COLORS[0], lw=2.4)
        ax.set(title=f"{step} completed updates", xlabel="x", ylabel="prediction")
    fig.tight_layout(); save(fig, "parabola-stages.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    hidden = network["hidden"]
    contributions = hidden * network["w2"].reshape(1, 10)
    for index in range(10):
        color = plt.cm.tab10(index)
        axes[0].plot(x, hidden[:, index], color=color, lw=1.4, label=f"h{index+1}")
        axes[1].plot(x, contributions[:, index], color=color, lw=1.2, alpha=.72)
    axes[1].plot(x, contributions.sum(axis=1) + float(network["b2"][0, 0]),
                 color="#1e2935", lw=3, label="sum + output bias")
    axes[0].set(title="Ten ReLU pieces after training", xlabel="x", ylabel="Hidden activation")
    axes[1].set(title="Weighted pieces add up to the prediction", xlabel="x", ylabel="Contribution")
    axes[0].legend(ncol=5, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.16))
    axes[1].legend(fontsize=10)
    fig.tight_layout(); save(fig, "hidden-pieces.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for run, color in [(standard, COLORS[0]), (zero, COLORS[1])]:
        label=f"Initial biases = {run['bias_initial']:g}"
        axes[0].semilogy([v["updates"] for v in run["loss_log"]],
                        [v["mse"] for v in run["loss_log"]], label=label, color=color, lw=2.2)
        axes[1].plot(x, run["snapshots"]["1000"], label=label, color=color, lw=2.3)
    axes[1].scatter(x, y, s=8, alpha=.2, color="#3f4a50", zorder=0)
    axes[0].set(title="Both choices train", xlabel="Completed updates", ylabel="Training MSE (log scale)")
    axes[1].set(title="Same seed and architecture", xlabel="x", ylabel="prediction")
    for ax in axes: ax.legend(fontsize=10)
    fig.tight_layout(); save(fig, "bias-initialization.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    for index, (name, values) in enumerate(mechanism["optimizer"].items()):
        ax.plot(np.arange(len(values)), values, "o-", label=name, color=COLORS[index], markersize=3)
    ax.axhline(3, color="#555555", ls="--", label="Minimum at w=3")
    ax.set(title="Same loss (w-3)^2 and learning rate .1; different update rules",
           xlabel="Completed updates", ylabel="w")
    ax.legend(ncol=3, fontsize=10); fig.tight_layout()
    save(fig, "optimizer-steps.png")

    scalar = standard["tensorboard_scalar_values"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    axes[0].semilogy([v["step"] for v in scalar], [v["value"] for v in scalar], "o-", color=COLORS[1])
    axes[0].set(title=f"Scalar\n{len(scalar)} logged observations", xlabel="Completed updates", ylabel="MSE")
    weights = np.concatenate([network["w1"].ravel(), network["w2"].ravel()])
    axes[1].hist(weights, bins=8, color=COLORS[0], edgecolor="#fffdf8")
    axes[1].set(title="Final weights\nDistribution of values", xlabel="Weight value", ylabel="Count")
    fig.tight_layout(); save(fig, "summary-types.png")

    (figures / "figures.json").write_text(json.dumps(saved, indent=2), encoding="utf-8")
    print(json.dumps({"figures": saved}))
    return saved

if __name__ == "__main__":
    make_plots()
