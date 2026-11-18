"""Render the saved ML2022 HW5 calculations and actual gradient trace."""
from pathlib import Path
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/diagrams/mt2022-report"
OUT.mkdir(parents=True, exist_ok=True)
data_dir = ROOT / "experiments/output/mt2022-report"
result = json.loads((data_dir / "results.json").read_text(encoding="utf-8"))
trace = json.loads((data_dir / "gradient-trace.json").read_text(encoding="utf-8"))
tensors = torch.load(data_dir / "position-data.pt", weights_only=True)
for path in ("C:/Windows/Fonts/msjh.ttc", "C:/Windows/Fonts/NotoSansTC-Regular.ttf"):
    if Path(path).exists():
        font_manager.fontManager.addfont(path)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
        break
plt.rcParams.update({"font.size": 12, "axes.titlesize": 15, "axes.labelsize": 12,
                     "figure.facecolor": "#faf9f5", "axes.facecolor": "#faf9f5",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.unicode_minus": False, "savefig.facecolor": "#faf9f5"})
blue, orange, teal = "#265D91", "#C45A25", "#20796E"
files = []

def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    files.append(str(path.relative_to(ROOT)).replace("\\", "/"))
    plt.close(fig)

steps = np.arange(1, 16001)
rates = 2 * 256 ** -.5 * np.minimum(steps ** -.5, steps * 4000 ** -1.5)
fig, ax = plt.subplots(figsize=(10.2, 5.5), layout="constrained")
ax.plot(steps, np.full_like(steps, .002, dtype=float), color=orange, lw=2.2, label="原始 TODO：0.001 × factor 2")
ax.plot(steps, rates, color=blue, lw=2.5, label="完成 warmup 與 inverse square root")
ax.axvline(4000, color="#878787", lw=1.2, ls=":")
ax.scatter([4000,16000], [rates[3999], rates[-1]], color=blue, s=42, zorder=3)
ax.annotate("step 4,000\n0.001976", (4000,rates[3999]), (5800,.00165),
            arrowprops={"arrowstyle":"->","color":blue}, color=blue)
ax.annotate("step 16,000\n0.000988", (16000,rates[-1]), (11700,.00054),
            arrowprops={"arrowstyle":"->","color":blue}, color=blue)
ax.set(xlabel="Optimizer 更新次數", ylabel="實際 learning rate",
       title="2022 HW5：把 get_rate 的常數換成排程",
       xlim=(0,16600), ylim=(0,.00235))
ax.legend(loc="upper right", frameon=False)
ax.grid(axis="y", alpha=.18)
save(fig, "learning-rate.png")

sim = tensors["similarity_valid"].numpy()
fig, axes = plt.subplots(1,2,figsize=(11.5,5.2),layout="constrained")
for ax, size, title in zip(axes,(1024,32),("全部 1,024 個有效位置","前 32 個位置")):
    im = ax.imshow(sim[:size,:size], cmap="magma", vmin=0, vmax=1,
                   extent=(.5,size+.5,size+.5,.5), interpolation="nearest", aspect="equal")
    ax.set(xlabel="句中位置 j", ylabel="句中位置 i", title=title)
fig.colorbar(im, ax=axes, shrink=.8, label="cosine similarity")
fig.suptitle("Decoder 固定 sin/cos 位置表：相似程度沿對角線成帶狀",fontsize=16)
save(fig, "position-similarity.png")

curve = tensors["distance_similarity_analytic"].numpy()
fig, axes = plt.subplots(1,2,figsize=(11.5,4.6),layout="constrained",
                         gridspec_kw={"width_ratios":[1.4,1]})
for ax, maximum in zip(axes,(1023,64)):
    ax.plot(np.arange(maximum+1), curve[:maximum+1], color=blue, lw=1.8)
    ax.set(xlabel="兩個位置的距離 |i - j|", ylabel="cosine similarity",
           xlim=(0,maximum), ylim=(0,1.03))
    ax.grid(alpha=.18)
axes[0].set_title("較遠的位置通常相似度較低")
axes[1].set_title("近看會出現起伏")
axes[1].scatter([24,25],curve[[24,25]],color=orange,s=28,zorder=3)
axes[1].annotate("距離 24：0.590169\n距離 25：0.590468",
                (25,curve[25]), (22,.84),
                arrowprops={"arrowstyle":"->","color":orange},color=orange,fontsize=10.5)
fig.suptitle("各種頻率疊在一起，距離增加時會有局部回升",fontsize=16)
save(fig, "position-distance.png")

xs = [x["step"] for x in trace]
before = [x["norm_before"] for x in trace]
after = [x["norm_after"] for x in trace]
fig, axes = plt.subplots(1,2,figsize=(12,5.2),layout="constrained",
                         gridspec_kw={"width_ratios":[1.35,1]})
for ax, lim in zip(axes,((0,300),(0,40))):
    ax.plot(xs,before,color=blue,lw=1.5,label="裁剪前／函式回傳值")
    ax.plot(xs,after,color=orange,lw=1.7,ls="--",label="裁剪後")
    ax.axhline(1,color="#606060",lw=1,ls=":",label="max_norm = 1")
    ax.set(xlabel="Optimizer 更新次數",ylabel="全模型梯度的 L2 norm",
           xlim=lim,ylim=(0,3.7))
    ax.grid(alpha=.15)
for event in result["training"]["selected_events"]:
    x, y = event["step"],event["norm_before"]
    axes[1].scatter([x],[y],s=190,facecolors="none",edgecolors=orange,lw=2,zorder=4)
    xytext = (6,3.45) if x == 1 else (17,2.2)
    axes[1].annotate(f"step {x}：{y:.3f}",(x,y),xytext,
                    arrowprops={"arrowstyle":"->","color":orange},color=orange,fontsize=11)
axes[0].set_title("300 次更新：18 次觸發裁剪")
axes[1].set_title("前 40 次更新")
axes[0].legend(frameon=False,loc="upper right",fontsize=10.5)
fig.suptitle("17 組英中短句、GRU 小模型：實際保存的梯度紀錄",fontsize=16)
save(fig, "gradient-norm.png")
print(json.dumps({"files":files,"position_similarity_min":float(sim.min()),
                  "position_similarity_max":float(sim.max())},ensure_ascii=False))
