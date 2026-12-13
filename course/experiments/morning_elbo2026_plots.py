"""Draw the measured finite-state ELBO results; run after both example scripts."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
import io

font_manager.fontManager.addfont("C:/Windows/Fonts/msjh.ttc")
FONT = font_manager.FontProperties(fname="C:/Windows/Fonts/msjh.ttc").get_name()
plt.rcParams.update({"font.family": [FONT, "DejaVu Sans"], "font.size": 12,
                     "axes.titlesize": 16, "axes.labelsize": 12,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "#fbfaf6", "axes.facecolor": "#fbfaf6",
                     "axes.grid": True, "grid.alpha": 0.17, "axes.unicode_minus": False})
ROOT = Path("experiments/output/morning-elbo2026")
OUT = Path("assets/experiments/morning-elbo2026")
OUT.mkdir(parents=True, exist_ok=True)
e = json.loads((ROOT / "examples.json").read_text(encoding="utf-8"))
t = json.loads((ROOT / "binary-training.json").read_text(encoding="utf-8"))
C = {"blue": "#25628a", "orange": "#bb5d28", "green": "#27806d", "gray": "#73777b"}
saved = []


def save(fig, name):
    fig.tight_layout(pad=1.8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    image = Image.open(buf).convert("RGB")
    path = OUT / (name + ".webp")
    image.save(path, "WEBP", quality=90)
    plt.close(fig)
    saved.append({"path": str(path).replace("\\", "/"), "size": list(image.size)})


theta = np.linspace(0.015, 0.985, 500)
loge = np.log(0.4 + 0.5 * theta)
bound = 0.1 * np.log(0.9 * theta / 0.1) + 0.9 * np.log(0.4 * (1 - theta) / 0.9)
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(theta, loge, lw=2.7, color=C["blue"], label="log evidence")
ax.plot(theta, bound, lw=2.7, color=C["orange"], label="ELBO，固定 q=(0.1,0.9)")
ax.fill_between(theta, bound, loge, color=C["gray"], alpha=0.12, label="後驗 KL 差距")
for r, offset in zip(e["counterexample"], [(30, -5), (45, 15)]):
    x = r["theta"]
    ax.plot([x, x], [r["elbo"], r["log_evidence"]], color=C["gray"], ls=":")
    ax.scatter([x, x], [r["elbo"], r["log_evidence"]], color=[C["orange"], C["blue"]], zorder=5)
ax.annotate("θ=0.5\nELBO −1.2033", (0.5, e["counterexample"][0]["elbo"]),
            xytext=(0.56, -1.40), bbox={"facecolor": "#fbfaf6", "alpha": 0.92, "edgecolor": "none"}, arrowprops={"arrowstyle": "-", "color": C["orange"]})
ax.annotate("θ=0.1\nELBO −0.8352", (0.1, e["counterexample"][1]["elbo"]),
            xytext=(0.20, -0.62), bbox={"facecolor": "#fbfaf6", "alpha": 0.92, "edgecolor": "none"}, arrowprops={"arrowstyle": "-", "color": C["orange"]})
ax.annotate("更新 0.5 → 0.1", xy=(0.12, -1.55), xytext=(0.48, -1.55),
            arrowprops={"arrowstyle": "->", "color": "black"}, ha="center")
ax.set(title="改 θ 時，上方的資料機率也跟著移動", xlabel="θ = p(z=1)",
       ylabel="自然對數", ylim=(-2.0, 0), xlim=(0, 1))
ax.legend(loc="lower left", fontsize=11)
save(fig, "fixed-q-prior")

rows = e["em_single"]
fig, ax = plt.subplots(figsize=(10, 5.8))
x = np.arange(4)
ax.plot(x, [r["log_evidence"] for r in rows], "o-", color=C["blue"], lw=2.5,
        label="log evidence")
ax.plot(x, [r["elbo"] for r in rows], "s--", color=C["orange"], lw=2.5, label="ELBO")
for i, r in enumerate(rows):
    ax.annotate(f'{r["elbo"]:.4f}', (i, r["elbo"]), xytext=(0, -21),
                textcoords="offset points", ha="center", color=C["orange"])
ax.annotate("gap = 0.0621", (2, -0.322), xytext=(2.25, -0.61),
            arrowprops={"arrowstyle": "->", "color": C["gray"]}, color=C["gray"])
ax.set_xticks(x, ["起點\nθ=.5, q₁=.1", "E 步\nq₁=9/13", "M 步\nθ=9/13", "下一個 E 步\nq₁=81/97"])
ax.set(title="E 步貼緊目前模型；M 步提高同一個下界", ylabel="自然對數",
       ylim=(-1.32, -0.2))
ax.legend(loc="lower right")
save(fig, "em-steps")

fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
pmf = e["monte_carlo"]["K4_distribution"]
ax = axes[0]
vals = [r["mean_log_weight"] for r in pmf]
colors = [C["orange"] if v > e["monte_carlo"]["true_log_evidence"] else C["blue"] for v in vals]
ax.bar(vals, [r["probability"] for r in pmf], width=0.16, color=colors)
ax.axvline(e["monte_carlo"]["true_log_evidence"], color=C["gray"], ls="--", label="log evidence")
for r in pmf:
    ax.text(r["mean_log_weight"], r["probability"] + 0.012,
            f'k={r["count_z1"]}', ha="center", fontsize=10)
ax.set(title="K=4：五種樣本平均", xlabel="四次 log 權重的平均", ylabel="機率", ylim=(0, 0.44))
ax.legend(fontsize=10)
ax = axes[1]
rs = e["monte_carlo"]["rows"]
ks = [r["K"] for r in rs]
ax.plot(ks, [r["expected_mean_log_weight"] for r in rs], "o-", color=C["orange"],
        label="E[平均 log 權重]")
ax.plot(ks, [r["expected_log_mean_weight"] for r in rs], "s-", color=C["green"],
        label="E[log 平均權重]")
ax.axhline(e["monte_carlo"]["true_log_evidence"], ls="--", color=C["gray"], label="log evidence")
ax.set_xscale("log", base=4)
ax.set_xticks(ks, [str(k) for k in ks])
ax.set(title="先 log、後 log：估計的目標不同", xlabel="樣本數 K", ylabel="估計量的期望")
ax.legend(loc="center right", fontsize=10)
save(fig, "sampling-estimates")

fig, ax = plt.subplots(figsize=(10, 6))
labels = ["p(x₀=1 | x₁=0)", "p(x₀=1 | x₁=1)", "p(x₁=1 | x₂=0)", "p(x₁=1 | x₂=1)"]
x = np.arange(4)
initial = np.array(t["initial"]["reverse_probability_one"]).ravel()
analytic = np.array(t["analytic_optimum"]["reverse_probability_one"]).ravel()
sampled = np.array(t["trained_models"]["sampled"]["final"]["reverse_probability_one"]).ravel()
ax.bar(x - 0.24, initial, width=0.24, color=C["gray"], alpha=0.5, label="初始值")
ax.bar(x, analytic, width=0.24, color=C["blue"], label="解析最適 / 列舉訓練")
ax.bar(x + 0.24, sampled, width=0.24, color=C["orange"], label="取樣訓練 4000 步")
for i, (a, b) in enumerate(zip(analytic, sampled)):
    ax.text(i, a + 0.025, f"{a:.4f}", ha="right", fontsize=10, color=C["blue"])
    ax.text(i + 0.24, b + 0.055, f"{b:.4f}", ha="left", fontsize=10, color=C["orange"])
ax.set_xticks(x, labels, rotation=8)
ax.set(title="四個反向機率都真的從 0.5 開始更新", ylabel="機率", ylim=(0, 1))
ax.legend(loc="upper left")
save(fig, "binary-conditionals")

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
for mode, color, label in [("exact", C["blue"], "列舉訓練"), ("sampled", C["orange"], "取樣訓練")]:
    h = t["training"][mode]["history"]
    steps = [r["step"] for r in h]
    axes[0].plot(steps, [r["negative_elbo"] for r in h], "o-", ms=4, color=color,
                 label=label + "：負 ELBO")
    axes[0].plot(steps, [r["exact_nll"] for r in h], "--", color=color,
                 label=label + "：NLL")
    axes[1].plot(steps, [r["model_p_x0"][1] for r in h], "o-", ms=4, color=color, label=label)
axes[0].axhline(t["analytic_optimum"]["exact_nll"], color=C["gray"], ls=":", label="資料熵 0.562335")
axes[1].axhline(0.25, color=C["gray"], ls=":", label="資料中 1 的比例 0.25")
for ax in axes:
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("SGD 更新次數")
    ax.set_xlim(0, 4500)
    ax.set_xticks([0, 1, 10, 100, 1000, 4000], ["0", "1", "10", "100", "1000", "4000"])
axes[0].set(title="每個記錄點都列舉八條路徑評估", ylabel="每筆資料的平均損失")
axes[1].set(title="從 0.5 學到接近資料比例", ylabel="精確 pθ(x₀=1)")
axes[0].legend(fontsize=9)
axes[1].legend(fontsize=10)
save(fig, "binary-training")

fig, ax = plt.subplots(figsize=(10, 5.5))
names = ["資料", "列舉訓練\n精確邊際", "列舉訓練\n20,000 次生成", "取樣訓練\n精確邊際", "取樣訓練\n20,000 次生成"]
values = [0.25,
          t["trained_models"]["exact"]["final"]["model_p_x0"][1],
          t["trained_models"]["exact"]["samples"]["fractions_x0"][1],
          t["trained_models"]["sampled"]["final"]["model_p_x0"][1],
          t["trained_models"]["sampled"]["samples"]["fractions_x0"][1]]
ax.bar(np.arange(5), values, color=[C["gray"], C["blue"], C["blue"], C["orange"], C["orange"]],
       alpha=0.9, width=0.64)
for i, v in enumerate(values):
    ax.text(i, v + .009, f"{v:.6f}", ha="center")
ax.axhline(0.25, color=C["gray"], ls="--")
ax.set_xticks(np.arange(5), names)
ax.set(title="由 x₂ → x₁ → x₀ 真正抽出生成資料", ylabel="x₀=1 的機率或生成比例", ylim=(0, 0.32))
save(fig, "binary-samples")

(ROOT / "figure-list.json").write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(saved, ensure_ascii=False, indent=2))
