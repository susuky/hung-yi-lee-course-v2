"""直播第六講的三個小算例。執行：python experiments/morning_traininglive2025_mechanics.py"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/morning_traininglive2025"
FIG = ROOT / "assets/experiments/morning-traininglive2025"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": ["Microsoft JhengHei", "DejaVu Sans"], "font.size": 12,
    "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False})
blue, orange = "#16607b", "#c95c22"

# Fixed nonzero gradients isolate the denominator convention; epsilon is zero in this example.
t = np.arange(1, 101)
g = np.full(100, 2.0)
sum_squares = np.cumsum(g*g)
mean_squares = sum_squares/t
sum_step = g/np.sqrt(sum_squares)
mean_step = g/np.sqrt(mean_squares)
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(t, sum_step, color=blue, label="平方總和：每步位移 1/√t", linewidth=2)
ax.plot(t, mean_step, color=orange, label="平方平均：每步位移 1", linewidth=2)
ax.scatter([4], [sum_step[3]], color=blue, zorder=3)
ax.annotate("第 4 步：0.5", (4, .5), xytext=(15, .62),
    arrowprops={"arrowstyle": "->", "color": blue}, color=blue)
ax.set(xlabel="第 t 次更新", ylabel="位移的大小 |Δθ|", ylim=(0, 1.15),
       title="每一步梯度都為 2，η = 1；只改分母的定義")
ax.legend(loc="center right")
fig.tight_layout()
fig.savefig(FIG/"adagrad_sum_mean.png", dpi=145, bbox_inches="tight", facecolor="white")
plt.close(fig)

old = np.array([2., 2., 8.])
new = np.array([2., 2., 8., 8.])
loss = lambda theta, data: float(np.mean((theta-data)**2))
grad = lambda theta, data: float(2*np.mean(theta-data))
theta = np.linspace(0, 10, 401)
fig, ax = plt.subplots(figsize=(9, 4.5))
for data, color, label in [(old, blue, "3 筆資料 [2, 2, 8]"), (new, orange, "4 筆資料 [2, 2, 8, 8]")]:
    ax.plot(theta, [loss(x,data) for x in theta], color=color, label=label, linewidth=2)
    ax.scatter([data.mean()], [loss(data.mean(),data)], color=color, marker="*", s=150)
ax.scatter([4,4], [loss(4,old),loss(4,new)], color=[blue,orange], s=32, zorder=4)
ax.annotate("最低點 θ = 4", (4, 8), xytext=(.4, 6), color=blue,
    arrowprops={"arrowstyle": "->", "color": blue})
ax.annotate("最低點 θ = 5", (5, 9), xytext=(6.4, 7), color=orange,
    arrowprops={"arrowstyle": "->", "color": orange})
ax.set(xlabel="模型固定預測的時間 θ（分鐘）", ylabel="平均平方誤差（分鐘²）",
       ylim=(4, 38), title="多一筆 8 分鐘的資料，整條 loss 曲線跟著移動")
ax.legend(loc="upper center")
fig.tight_layout()
fig.savefig(FIG/"data_changes_loss.png", dpi=145, bbox_inches="tight", facecolor="white")
plt.close(fig)

official = {"anon": 0, "tomori": 7}
internal = {"anon": 7, "tomori": 0}
decode_to_official = {internal[name]: official[name] for name in official}
internal_predictions = [0, 7, 0]
official_predictions = [decode_to_official[k] for k in internal_predictions]
result = {
    "versions": {"numpy": np.__version__, "matplotlib": matplotlib.__version__},
    "adagrad": {"gradient_each_step": 2, "learning_rate": 1, "epsilon": 0,
        "first_four_sum_squares": sum_squares[:4].tolist(),
        "first_four_mean_squares": mean_squares[:4].tolist(),
        "first_four_sum_steps": sum_step[:4].tolist(),
        "first_four_mean_steps": mean_step[:4].tolist(),
        "ratio_mean_to_sum_at_step4": float(mean_step[3]/sum_step[3]),
        "sum_step_at_100": float(sum_step[-1]), "mean_step_at_100": float(mean_step[-1])},
    "dataset_loss": {
        "old_targets": old.tolist(), "new_targets": new.tolist(),
        "old_optimum": float(old.mean()), "new_optimum": float(new.mean()),
        "old_loss_at_4": loss(4,old), "new_loss_at_4": loss(4,new),
        "old_gradient_at_4": grad(4,old), "new_gradient_at_4": grad(4,new),
        "new_theta_one_step_eta_0_1": 4-.1*grad(4,new),
        "new_loss_after_step": loss(4-.1*grad(4,new),new)},
    "label_permutation": {
        "official": official, "internal": internal,
        "internal_predictions": internal_predictions, "official_predictions": official_predictions,
        "formula": "official_id = decode_to_official[internal_id]"}
}
(OUT/"results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False))
