"""Render the already executed four-logit example; no model inference."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/diagrams/morning-genaiprinciples2026"
OUT.mkdir(parents=True, exist_ok=True)
data = json.loads((ROOT / "experiments/output/morning-genaiprinciples2026/mechanics.json").read_text(encoding="utf-8"))
font_path = Path("C:/Windows/Fonts/msjh.ttc")
fm.fontManager.addfont(str(font_path))
plt.rcParams.update({
    "font.family": fm.FontProperties(fname=str(font_path)).get_name(),
    "font.size": 15,
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
x = np.arange(4)
fig, ax = plt.subplots(figsize=(11, 6.2), constrained_layout=True)
before = ax.bar(x - .18, data["p"], .36, color="#9baab5", label="更新前")
after = ax.bar(x + .18, data["updated_p"], .36, color="#087f8c", label="更新後")
for bars in (before, after):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + .012, f"{h:.4f}", ha="center", fontsize=14)
ax.set_xticks(x, ["A（正確目標）", "B", "C", "D"])
ax.set_ylim(0, .84)
ax.set_ylabel("softmax 機率")
ax.set_title("把 A 設成訓練目標，做一次梯度更新", fontsize=21, pad=18)
ax.legend(loc="upper right")
ax.text(.02, .94, "分數 [2, 1, 0, -1]；學習率 0.5", transform=ax.transAxes, va="top", fontsize=14)
ax.grid(axis="y", alpha=.18)
ax.set_axisbelow(True)
fig.savefig(OUT / "loss-step.png", dpi=160)
plt.close(fig)

fig, axes = plt.subplots(3, 1, figsize=(11, 11.5), constrained_layout=True)
for ax, row in zip(axes, data["temperature_and_top_p"]):
    before = ax.bar(x - .18, row["p"], .36, color="#9baab5", label="套用溫度後")
    after = ax.bar(x + .18, row["renormalized"], .36, color="#087f8c", label="再取 top-p = 0.8")
    for bars in (before, after):
        for bar in bars:
            h = bar.get_height()
            if h:
                ax.text(bar.get_x() + bar.get_width()/2, h + .018, f"{h:.3f}", ha="center", fontsize=13)
    ax.set_ylim(0, 1.18)
    ax.set_xticks(x, ["A", "B", "C", "D"])
    ax.set_ylabel("抽樣機率")
    kept = "、".join("ABCD"[i] for i in row["kept_ids"])
    ax.set_title(f"T = {row['temperature']:g}：保留 {kept}", loc="left", fontsize=18)
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
axes[0].legend(loc="upper right", fontsize=13)
fig.suptitle("同一組分數，溫度改變分布；top-p 改變保留集合", fontsize=21)
fig.savefig(OUT / "temperature-nucleus.png", dpi=160)
plt.close(fig)
print(json.dumps({"figures": [str(p.relative_to(ROOT)).replace("\\", "/") for p in OUT.glob("*.png")],
                  "source": "author-chosen logits; values loaded from actual mechanics.json"}, ensure_ascii=False))
