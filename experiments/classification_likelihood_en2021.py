"""Connect categorical likelihood to mean cross-entropy on three examples."""
from pathlib import Path
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/classification-likelihood-en2021"
FIG = ROOT / "assets/figures/classification-likelihood-en2021"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
target = np.array([0, 1, 2])
candidates = {
    "A": np.array([0.80, 0.50, 0.25]),
    "B": np.array([0.60, 0.60, 0.40]),
    "C": np.array([0.99, 0.99, 0.01]),
}
rows = {}
for name, q in candidates.items():
    # Each row is a valid three-class distribution.
    probabilities = np.repeat(((1.0-q)/2)[:, None], 3, axis=1)
    probabilities[np.arange(3), target] = q
    logits = np.log(probabilities)
    item_ce = -np.log(q)
    torch_ce = F.cross_entropy(
        torch.tensor(logits, dtype=torch.float64),
        torch.tensor(target, dtype=torch.long),
        reduction="mean",
    ).item()
    rows[name] = {
        "correct_label_probabilities": q.tolist(),
        "probability_matrix": probabilities.tolist(),
        "target_indices": target.tolist(),
        "logits": logits.tolist(),
        "likelihood": math.prod(q.tolist()),
        "per_example_ce": item_ce.tolist(),
        "sum_ce": float(item_ce.sum()),
        "mean_ce": float(item_ce.mean()),
        "negative_log_likelihood_over_n": -math.log(math.prod(q.tolist())) / 3,
        "mean_correct_label_probability": float(q.mean()),
        "torch_mean_ce": torch_ce,
        "repeating_all_three_examples": {
            "likelihood": math.prod(q.tolist()) ** 2,
            "mean_ce": float(np.tile(item_ce, 2).mean()),
        },
    }
    print(name, "likelihood", f"{rows[name]['likelihood']:.6f}",
          "mean CE", f"{rows[name]['mean_ce']:.6f}",
          "mean correct-label probability",
          f"{rows[name]['mean_correct_label_probability']:.6f}",
          "torch CE", f"{torch_ce:.6f}")

plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(11.8, 5.7), layout="constrained")
positions = np.arange(3)
bottom = np.zeros(3)
colors = ["#216f78", "#d18b31", "#98617d"]
for item in range(3):
    heights = np.array([rows[name]["per_example_ce"][item]/3 for name in rows])
    ax.bar(positions, heights, bottom=bottom, width=.56,
           color=colors[item], label=f"Example {item+1}")
    bottom += heights
for i, name in enumerate(rows):
    row = rows[name]
    ax.text(i, row["mean_ce"]+.045,
            f"mean CE = {row['mean_ce']:.4f}\n"
            f"likelihood = {row['likelihood']:.6f}",
            ha="center", va="bottom", fontsize=11)
ax.set_xticks(positions, [f"{name}\nq = ["+
              ", ".join(f"{v:.2f}" for v in candidates[name])+"]"
              for name in rows])
ax.set_ylim(0, 2.05)
ax.set_xlim(-.65, 2.65)
ax.set_ylabel("Contribution to mean cross-entropy (nats)")
ax.set_title("Three labelled examples: multiply probabilities, add log losses",
             fontsize=15, pad=16)
ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=11)
ax.grid(axis="y", alpha=.2)
ax.set_axisbelow(True)
figure_path = FIG / "01-likelihood-ce.png"
fig.savefig(figure_path, dpi=150)
plt.close(fig)

results = {
    "setup": "Three fixed labelled examples; categorical model factorizes conditional label likelihood across examples.",
    "source": {
        "video_id": "jqVONJ-Wn8w",
        "seconds": [783.05, 878.05],
        "slides": "sources/pdf/ml2021-classification-v2.pdf, p8",
        "example_origin": "Author-created A/B/C probability tables."
    },
    "target_indices": target.tolist(),
    "candidates": rows,
    "ranking_by_likelihood_descending": sorted(rows, key=lambda n: -rows[n]["likelihood"]),
    "ranking_by_mean_ce_ascending": sorted(rows, key=lambda n: rows[n]["mean_ce"]),
    "ranking_by_mean_correct_probability_descending":
        sorted(rows, key=lambda n: -rows[n]["mean_correct_label_probability"]),
    "figure": str(figure_path.relative_to(ROOT)).replace("\\", "/"),
    "runtime": {"torch": torch.__version__, "device": "cpu", "dtype": "float64"},
}
(OUT / "results.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
