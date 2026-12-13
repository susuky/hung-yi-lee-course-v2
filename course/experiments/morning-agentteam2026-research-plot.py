"""Plot the saved 2 x 2 results; no model fitting."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

root = Path("experiments/output/morning-agentteam2026-research")
report = json.loads((root / "results.json").read_text(encoding="utf-8"))
conditions = ["scarce_none", "scarce_balanced", "full_none", "full_balanced"]
labels = ["12 eights\nNone", "12 eights\nbalanced", "131 eights\nNone", "131 eights\nbalanced"]
seeds = [2027, 2028, 2029, 2030, 2031]
colors = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#c56c06"]
fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2))
for ax, metric, title, bounds in zip(
    axes, ["eight_recall", "accuracy"], ["Recall of digit 8", "Overall accuracy"],
    [(0.30, 1.05), (0.90, 0.99)]
):
    for seed, color in zip(seeds, colors):
        scores = [next(r[metric] for r in report["trials"]
                       if r["seed"] == seed and r["condition"] == condition)
                  for condition in conditions]
        ax.plot([0, 1], scores[:2], "-o", color=color, alpha=.70, lw=1.1, ms=5, label=str(seed))
        ax.plot([2, 3], scores[2:], "-o", color=color, alpha=.70, lw=1.1, ms=5)
    means = [next(c[metric]["mean"] for c in report["cells"] if c["condition"] == condition)
             for condition in conditions]
    ax.scatter(np.arange(4), means, color="#111827", marker="D", s=48, zorder=5, label="Mean")
    for i, mean in enumerate(means):
        ax.annotate(f"{100*mean:.2f}%", (i, mean), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(range(4), labels)
    ax.set_ylim(*bounds)
    ax.set_xlim(-.35, 3.35)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title(title, fontsize=13, loc="left", pad=12)
    ax.set_xlabel("Training examples of 8 / class weight", labelpad=10)
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(title="Split seed", ncol=3, loc="lower right", fontsize=8, title_fontsize=9)
fig.suptitle("Same question, four fixed conditions, five split seeds", fontsize=15, y=1.01)
fig.tight_layout()
out = Path("assets/diagrams/morning-agentteam2026/research-effects.png")
fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(out.as_posix())

# Inspect every new error in the first predeclared split; read saved predictions.
import csv
with (root / "data.csv").open(encoding="utf-8") as handle:
    pixels = {int(r["row_id"]): np.array([int(r[f"pixel_{i:02}"]) for i in range(64)]).reshape(8, 8)
              for r in csv.DictReader(handle)}
with (root / "predictions.csv").open(encoding="utf-8") as handle:
    saved = list(csv.DictReader(handle))
before = {r["row_id"]: r for r in saved if r["seed"] == "2027" and r["condition"] == "scarce_none"}
after = {r["row_id"]: r for r in saved if r["seed"] == "2027" and r["condition"] == "scarce_balanced"}
new_errors = [k for k in before if before[k]["prediction"] == before[k]["true_label"]
              and after[k]["prediction"] != after[k]["true_label"]]
fig, axes = plt.subplots(1, len(new_errors), figsize=(11, 3.8))
for ax, key in zip(axes, new_errors):
    a, b = before[key], after[key]
    ax.imshow(pixels[int(key)], cmap="gray_r", interpolation="nearest", vmin=0, vmax=16)
    ax.set_title(f"Row {key} / true {a['true_label']}\n{a['prediction']} -> {b['prediction']}", fontsize=12)
    ax.set_xlabel(f"P(8): {float(a['p8']):.4f} -> {float(b['p8']):.4f}", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("All four new errors: seed 2027, 12 training eights, None -> balanced", fontsize=14)
fig.tight_layout(rect=(0, 0, 1, 0.88))
error_path = Path("assets/diagrams/morning-agentteam2026/research-error-cases.png")
fig.savefig(error_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(error_path.as_posix())
