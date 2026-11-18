"""Plot saved predictions from morning-agentteam2026-digits.py without retraining."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
base = Path("experiments/output/morning-agentteam2026")
out = Path("assets/diagrams/morning-agentteam2026")
out.mkdir(parents=True, exist_ok=True)
result = json.loads((base / "results.json").read_text(encoding="utf-8"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
colors = {"baseline": "#475569", "balanced": "#2563eb", "threshold_005": "#d97706"}
labels = {"baseline": "Baseline", "balanced": "Balanced training", "threshold_005": "p(8) >= 0.05"}
fig, ax = plt.subplots(figsize=(11.5, 5.5), layout="constrained")
xs = np.arange(10)
for offset, name in zip([-0.23, 0, 0.23], colors):
    recalls = [r["recall"] * 100 for r in result["candidates"][name]["validation"]["per_class"]]
    ax.bar(xs + offset, recalls, width=.22, color=colors[name], label=labels[name])
ax.set_xticks(xs)
ax.set_xlabel("True digit (validation set)")
ax.set_ylabel("Recall (%)")
ax.set_ylim(0, 105)
ax.set_title("Improving digit 8 redistributes errors across other digits")
ax.legend(loc="lower left", framealpha=.95)
ax.grid(axis="y", alpha=.2)
fig.savefig(out / "validation-recall.png", dpi=150)
plt.close(fig)
rows = list(csv.DictReader((base / "validation-predictions.csv").open(encoding="utf-8")))
selected = result["selection"]["selected"]
improved = [r for r in rows if r["baseline"] != r["label"] and r[selected] == r["label"]]
harmed = [r for r in rows if r["baseline"] == r["label"] and r[selected] != r["label"]]
images = load_digits().images
fig, axes = plt.subplots(2, 4, figsize=(10.6, 6.6), layout="constrained")
chosen = []
for row_index, (group, kind) in enumerate([(improved[:4], "Recovered"), (harmed[:4], "New error")]):
    for ax, row in zip(axes[row_index], group):
        idx = int(row["id"])
        ax.imshow(images[idx], cmap="gray_r", vmin=0, vmax=16, interpolation="nearest")
        ax.set_title(f"{kind}: id {idx}\nlabel {row['label']}; {row['baseline']} -> {row[selected]}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        chosen.append({"kind": kind, **row})
fig.suptitle("Same validation examples, baseline vs selected threshold rule", fontsize=14)
fig.savefig(out / "paired-examples.png", dpi=150)
plt.close(fig)
(base / "plotted-examples.json").write_text(json.dumps(chosen, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"figures": [str(out / "validation-recall.png"), str(out / "paired-examples.png")],
                  "selected": selected, "validation_recovered": len(improved),
                  "validation_new_errors": len(harmed), "plotted": chosen}, indent=2))
