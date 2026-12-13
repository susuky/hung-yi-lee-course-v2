"""Figures for the 2022 HW8 VAE walkthrough, drawn only from saved runs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from root_ml2022_hw8_vae import rank_positions

plt.rcParams.update({"font.size": 12, "axes.titlesize": 15, "axes.labelsize": 12,
                     "figure.facecolor": "white", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 145})

def rgb(x):
    return np.clip((x.transpose(1, 2, 0) + 1) / 2, 0, 1)

def finish(fig, path):
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path)

def make_figures(folder):
    folder = Path(folder)
    result = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    arrays = np.load(folder / "inference-arrays.npz")
    reduction = result["config"]["kl_reduction"]
    paths = []

    rows = result["mechanics"]["duplicated_batch"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4), layout="constrained")
    for ax, key, title, color in zip(
        axes, ["mse_mean", "kl_sum", "kl_mean"],
        ["Pixel MSE: mean", "KL: sum", "KL: mean"],
        ["#2563eb", "#dc5a28", "#047857"]):
        ax.plot([r["batch_size"] for r in rows], [r[key] for r in rows], "o-", color=color)
        ax.set(xlabel="Duplicated batch size", title=title)
        ax.set_xticks([16, 32, 64])
        ax.set_ylim(bottom=0)
        for row in rows:
            ax.annotate(f'{row[key]:.5g}', (row["batch_size"], row[key]),
                        xytext=(0, 8), textcoords="offset points", ha="center", fontsize=10)
        ax.margins(y=.25)
    fig.suptitle("Repeat the same images and the same noise")
    paths.append(finish(fig, folder / "01-reduction.png"))

    history = result["history"]
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")
    axes[0].plot(epochs[1:], [r["train_mse"] for r in history[1:]],
                 "o-", color="#2563eb", label="Training")
    axes[0].plot(epochs, [r["validation"]["mse"] for r in history],
                 "s-", color="#dc5a28", label="Held-out, fixed noise")
    axes[0].set(xlabel="Epoch", ylabel="Mean squared pixel error",
                title=f"KL reduction = {reduction}")
    axes[0].legend()
    axes[1].plot(epochs, [100 * (1-r["validation"]["mu_zero_fraction"]) for r in history],
                 "o-", color="#047857", label="mu > 0")
    axes[1].plot(epochs, [100 * (1-r["validation"]["logvar_zero_fraction"]) for r in history],
                 "s-", color="#9333ea", label="logvar > 0")
    axes[1].set(xlabel="Epoch", ylabel="Percent of held-out latent elements",
                title="ReLU heads: how much remains active?", ylim=(-1, 101))
    axes[1].legend()
    paths.append(finish(fig, folder / "02-learning.png"))

    fig, axes = plt.subplots(5, 8, figsize=(12.8, 8.3), layout="constrained")
    image_rows = [arrays["originals"], arrays["reconstruction_samples"][0],
                  arrays["reconstruction_samples"][1], arrays["reconstruction_at_mu"],
                  arrays["reconstruction_mean_image"]]
    labels = ["Original", "Draw 1", "Draw 2", "Decode mu", "Mean of 8 images"]
    for row, data in enumerate(image_rows):
        for col, x in enumerate(data):
            ax = axes[row, col]
            ax.imshow(rgb(x), interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(f'ID {arrays["ids"][col]}', fontsize=10)
            if col == 0:
                ax.set_ylabel(labels[row], fontsize=10)
    fig.suptitle(f"Same eight test images, KL = {reduction}")
    paths.append(finish(fig, folder / "03-reconstructions.png"))

    first, second = arrays["score_samples"][:2]
    p1, p2 = rank_positions(first), rank_positions(second)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), layout="constrained")
    axes[0].scatter(first, second, color="#2563eb", s=15, alpha=.7)
    lo, hi = min(first.min(), second.min()), max(first.max(), second.max())
    axes[0].plot([lo, hi], [lo, hi], "--", color="#64748b")
    axes[0].set(xlabel="L2 score: draw 1", ylabel="L2 score: draw 2",
                title="Fixed weights; new latent noise")
    axes[1].scatter(p1, p2, color="#dc5a28", s=15, alpha=.7)
    axes[1].plot([1, len(p1)], [1, len(p1)], "--", color="#64748b")
    axes[1].set(xlabel="Rank: draw 1", ylabel="Rank: draw 2",
                title="Rank 1 = largest anomaly score")
    fig.suptitle(f'{len(first)} images; top-20 overlap = {result["inference"]["top20_overlap"]}/20')
    paths.append(finish(fig, folder / "04-score-ranks.png"))

    sample_scores = arrays["score_samples"][:, :8]
    y = np.arange(8)
    fig, ax = plt.subplots(figsize=(10.2, 5.8), layout="constrained")
    ax.errorbar(sample_scores.mean(0), y, xerr=sample_scores.std(0, ddof=1),
                fmt="o", capsize=4, color="#2563eb", label="Mean L2 of 8 draws +/- sample SD")
    ax.scatter(arrays["score_at_mu"][:8], y, marker="x", s=55,
               color="#dc5a28", label="L2 after decoding mu")
    ax.scatter(arrays["score_of_mean_image"][:8], y, marker="^", s=40,
               color="#047857", label="L2 after averaging 8 images")
    ax.set_yticks(y, [f"ID {i}" for i in arrays["ids"][:8]])
    ax.invert_yaxis()
    ax.set(xlabel="Per-image L2 error", title=f"Three different calculations, KL = {reduction}")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=1, frameon=False)
    paths.append(finish(fig, folder / "05-average-order.png"))

    records = result["inference"]["largest_rank_changes"]
    fig, axes = plt.subplots(2, 4, figsize=(11, 6.5), layout="constrained")
    for ax, record, x in zip(axes.flat, records, arrays["largest_rank_change_originals"]):
        ax.imshow(rgb(x), interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'ID {record["test_id"]}: rank {record["rank_draw1"]} -> {record["rank_draw2"]}',
                     fontsize=11)
        ax.set_xlabel(f'L2 {record["score_draw1"]:.2f} -> {record["score_draw2"]:.2f}', fontsize=10)
    fig.suptitle(f"Largest movements within the selected 256 images, KL = {reduction}")
    paths.append(finish(fig, folder / "06-moving-ranks.png"))

    return paths

def roc_example(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    scores = np.array([11383, 256676, 862365, 152435, 848171])
    labels = np.array([0, 1, 1, 0, 0])
    order = np.argsort(-scores, kind="stable")
    fpr = np.r_[0., np.cumsum(labels[order] == 0) / 3]
    tpr = np.r_[0., np.cumsum(labels[order] == 1) / 2]
    positives, negatives = np.where(labels == 1)[0], np.where(labels == 0)[0]
    pairs = scores[positives, None] > scores[negatives][None, :]
    result = {"scores": scores.tolist(), "labels": labels.tolist(), "order": order.tolist(),
              "fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": float(np.trapezoid(tpr, fpr)),
              "correct_pairs": int(pairs.sum()), "all_pairs": int(pairs.size),
              "correct_rows": [{"id": int(i), "score": int(scores[i]), "label": int(labels[i]),
                               "fpr": float(fpr[j+1]), "tpr": float(tpr[j+1])}
                              for j, i in enumerate(order)]}
    (folder / "roc-example.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    axes[0].plot(fpr, tpr, "o-", color="#2563eb", linewidth=2.4)
    axes[0].fill_between(fpr, tpr, color="#dbeafe", alpha=.7)
    axes[0].set(xlim=(0, 1.03), ylim=(0, 1.05), xlabel="FPR = FP / 3", ylabel="TPR = TP / 2",
                title=f'Area = {result["auc"]:.6f}')
    axes[0].set_xticks([0, 1/3, 2/3, 1], ["0", "1/3", "2/3", "1"])
    axes[0].set_yticks([0, .5, 1])
    axes[1].imshow(pairs, cmap="Blues", vmin=0, vmax=1)
    axes[1].set_xticks(range(3), [f"Normal ID {i}\n{scores[i]:,}" for i in negatives])
    axes[1].set_yticks(range(2), [f"Anomaly ID {i}\n{scores[i]:,}" for i in positives])
    for row in range(2):
        for col in range(3):
            axes[1].text(col, row, "1" if pairs[row, col] else "0",
                         ha="center", va="center", color="white" if pairs[row, col] else "#0f172a",
                         fontsize=24)
    axes[1].set_title("Anomaly score > normal score: 5 of 6 pairs")
    return finish(fig, folder / "07-roc-five.png"), result

def paired_figures(sum_folder, mean_folder, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = [json.loads((Path(f) / "results.json").read_text(encoding="utf-8"))
               for f in [sum_folder, mean_folder]]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), layout="constrained")
    for result, color in zip(results, ["#dc5a28", "#2563eb"]):
        rows = result["history"]
        label = "KL " + result["config"]["kl_reduction"]
        axes[0].plot([r["epoch"] for r in rows], [r["validation"]["mse"] for r in rows],
                     "o-", color=color, label=label)
        axes[1].plot([r["epoch"] for r in rows], [r["validation"]["mu_mean"] for r in rows],
                     "o-", color=color, label=label)
    axes[0].set(xlabel="Epoch", ylabel="Held-out pixel MSE", title="Same 1,536 training images")
    axes[1].set(xlabel="Epoch", ylabel="Held-out mean of mu", title="Same initial weights and sampled noise")
    for ax in axes: ax.legend()
    path = finish(fig, output / "08-paired-training.png")
    summary = {"sum": results[0]["inference"], "mean": results[1]["inference"],
               "last_validation": {r["config"]["kl_reduction"]: r["history"][-1]["validation"]
                                   for r in results}}
    (output / "paired-results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return path, summary
