"""Plot the saved posterior experiment; no training is repeated."""
from pathlib import Path
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments/output/morning-posterior2026/results.json"
OUT = ROOT / "assets/experiments/morning-posterior2026"
OUT.mkdir(parents=True, exist_ok=True)
r = json.loads(DATA.read_text(encoding="utf-8"))
font = Path("C:/Windows/Fonts/msjh.ttc")
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"] = [font_manager.FontProperties(fname=str(font)).get_name(), "DejaVu Sans"]
plt.rcParams.update({"font.size": 13, "axes.titlesize": 16, "axes.labelsize": 13,
                     "legend.fontsize": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.unicode_minus": False, "figure.facecolor": "#fcfbf7",
                     "axes.facecolor": "#fcfbf7", "savefig.facecolor": "#fcfbf7"})
COL = {"shared_weighted": "#176f77", "shared_simple": "#bb6234",
       "untied_weighted": "#67509b", "untied_simple": "#a17fbd"}
names = {"shared_weighted": "共用 w・加權", "shared_simple": "共用 w・等權",
         "untied_weighted": "各時間各一個 w・加權", "untied_simple": "各時間各一個 w・等權"}
figures = []


def save(fig, name):
    p = OUT / (name + ".webp")
    fig.savefig(OUT / (name + ".png"), dpi=145, bbox_inches="tight")
    with Image.open(OUT / (name + ".png")) as im:
        im.convert("RGB").save(p, quality=91)
    plt.close(fig)
    figures.append(str(p.relative_to(ROOT)).replace("\\", "/"))


# Exact versus sampled variance: both estimators have the same expectation.
rb = r["rao_blackwell"]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), constrained_layout=True)
for ax, title, exact, sampled in [
    (axes[0], "目標值的變異數",
     [rb["exact_raw_variance"], rb["exact_conditional_kl_variance"]],
     [rb["sampled_raw_variance"], rb["sampled_kl_variance"]]),
    (axes[1], "對 w 的梯度變異數",
     [rb["exact_raw_gradient_variance"], rb["exact_conditional_gradient_variance"]],
     [rb["sampled_raw_gradient_variance"], rb["sampled_conditional_gradient_variance"]])]:
    ax.bar([0, 1], exact, width=.55, color=["#a2bdc2", "#176f77"], label="精確值")
    ax.scatter([0, 1], sampled, color="#bb6234", s=55, marker="D", label="100,000 次抽樣", zorder=4)
    for j, val in enumerate(exact):
        ax.text(j, val + .018, f"{val:.6f}", ha="center", fontsize=12)
    ax.set(xticks=[0, 1], xticklabels=["抽出 u\n算 log 比值", "積分掉 u\n算 Gaussian KL"],
           ylabel="變異數", title=title, ylim=(0, .76))
    ax.grid(axis="y", alpha=.16)
axes[0].legend(loc="upper right")
fig.suptitle("同一個期望，少掉一份抽樣波動", fontsize=19)
save(fig, "rao-blackwell")

# Three-time configuration and the objective coefficients are separate axes.
s = r["schedule"]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), constrained_layout=True)
x = np.arange(1, 4)
axes[0].plot(x, s["signal"], "o-", lw=2.5, color="#176f77", label="signal = sqrt(alpha_bar)")
axes[0].plot(x, s["noise"], "s-", lw=2.5, color="#bb6234", label="c = sqrt(1 - alpha_bar)")
for j, y in enumerate(s["noise"], start=1):
    axes[0].annotate(f"{y:.4f}", (j, y), xytext=(0, 10), textcoords="offset points", ha="center", color="#8d4220")
axes[0].set(xticks=x, xlabel="理論時間 t", ylabel="倍率", ylim=(0, 1.15), title="資料與噪聲各占多少")
axes[0].legend(loc="lower right")
axes[1].bar(x, s["noise_loss_weight"], width=.55, color="#67509b")
for j, y in enumerate(s["noise_loss_weight"], start=1):
    axes[1].text(j, y+.025, f"{y:.6f}", ha="center")
axes[1].set(xticks=x, xlabel="理論時間 t", ylabel="噪聲 MSE 前的權重", ylim=(0, 1.36), title="固定模型變異數 sigma² = beta")
fig.suptitle("beta = (0.05, 0.1, 0.6)；x0 ~ N(0,1)", fontsize=19)
save(fig, "time-weights")

# Decoder CDF probabilities in standard-normal coordinates.
z = np.linspace(-3.2, 3.2, 4001)
density = np.exp(-z*z/2) / math.sqrt(2*math.pi)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), constrained_layout=True)
for ax, item in zip(axes, r["decoder_bins"]):
    ax.plot(z, density, color="#176f77", lw=2.2)
    lower = (item["lower"] - item["model_mean"]) / item["model_std"]
    if item["upper"] == "infinity":
        mask = z >= lower
        ax.axvline(lower, color="#bb6234", lw=1.5)
        title = "端點：x0 = 1，mu = 1"
        label = f"P = {item['probability']:.6f}\n區間延伸到正無窮"
    else:
        upper = (item["upper"] - item["model_mean"]) / item["model_std"]
        mask = (z >= lower) & (z <= upper)
        ax.axvline(lower, color="#bb6234", lw=1.2)
        ax.axvline(upper, color="#bb6234", lw=1.2)
        title = "內部值：x0 = mu = 1/255"
        label = f"P = {item['probability']:.6f}\n像素區間寬 2/255"
    ax.fill_between(z, density, where=mask, color="#bb6234", alpha=.45)
    ax.text(.04, .94, label, transform=ax.transAxes, va="top", fontsize=12,
            bbox=dict(facecolor="#fcfbf7", edgecolor="none", alpha=.9))
    ax.set(xlabel="標準化座標 z = (x - mu) / 0.1", ylabel="標準常態密度",
           xlim=(-3.2, 3.2), ylim=(0, .53), title=title)
fig.suptitle("離散 decoder 算曲線下的面積", fontsize=19)
save(fig, "decoder-bins")

# Analytic shared-parameter optima and the cost at each time.
w = np.linspace(0, 1, 501)
c = np.array(s["noise"])
weight = np.array(s["noise_loss_weight"])
mse = 1 - 2*w[:, None]*c[None, :] + w[:, None]**2
fig, axes = plt.subplots(1, 2, figsize=(11, 5.0), constrained_layout=True)
axes[0].plot(w, mse @ (weight/weight.sum()), color=COL["shared_weighted"], lw=2.5, label="加權 MSE / 權重總和")
axes[0].plot(w, mse.mean(axis=1), color=COL["shared_simple"], lw=2.5, label="三個時間的等權 MSE")
for name in ("shared_weighted", "shared_simple"):
    item = r["analytic_optima"][name]
    optimum = item["parameters"][0]
    val = item["weighted_normalized_loss"] if name.endswith("weighted") else item["simple_loss"]
    axes[0].scatter([optimum], [val], color=COL[name], s=55)
    axes[0].axvline(optimum, color=COL[name], ls=":", alpha=.65)
    offset = (42, 17) if name.endswith("weighted") else (-58, 27)
    axes[0].annotate(f"w* = {optimum:.6f}", (optimum, val),
                     xytext=offset, textcoords="offset points", color=COL[name],
                     arrowprops=dict(arrowstyle="-", color=COL[name]), ha="center", fontsize=11)
axes[0].set(xlabel="共用參數 w", ylabel="各自定義的平均 loss", ylim=(.57, 1.08),
            title="改權重，谷底跟著移動")
axes[0].legend(loc="upper right")
offset = .24
for j, name in enumerate(("shared_weighted", "shared_simple", "untied")):
    vals = r["analytic_optima"][name]["per_time_mse"]
    color = COL.get(name, "#67509b")
    axes[1].bar(x+(j-1)*offset, vals, width=offset*.93, color=color,
                label=names.get(name, "各時間可各自達到的最小值"))
axes[1].set(xticks=x, xlabel="理論時間 t", ylabel="E[(epsilon - epsilon_pred)²]",
            ylim=(0, 1.3), title="一個 w 如何分配三個時間的誤差")
axes[1].legend(loc="upper right", fontsize=10)
fig.suptitle("數字來自完整 Gaussian 期望", fontsize=19)
save(fig, "shared-optima")

# Actual SGD: exact population evaluations at stored checkpoints.
fig, axes = plt.subplots(1, 2, figsize=(10.6, 5), constrained_layout=True)
for name in ("shared_weighted", "shared_simple"):
    hist = r["trained_models"][name]["history"]
    steps = [h["step"] for h in hist]
    axes[0].plot(steps, [h["parameters"][0] for h in hist], "o-", color=COL[name], lw=2, ms=4, label=names[name])
    axes[0].axhline(r["analytic_optima"][name]["parameters"][0], color=COL[name], ls="--", lw=1.2)
    axes[1].plot(steps, [h["full_negative_elbo"] for h in hist], "o-", color=COL[name], lw=2, ms=4, label=names[name])
    axes[1].axhline(r["analytic_optima"][name]["full_negative_elbo"], color=COL[name], ls="--", lw=1.2)
for ax in axes:
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, 4000)
    ax.set_xticks([0, 1, 10, 100, 1000, 3000], labels=["0", "1", "10", "100", "1,000", "3,000"])
    ax.tick_params(axis="x", labelsize=10)
    ax.set_xlabel("SGD 更新次數")
    ax.grid(alpha=.16)
axes[0].set(ylabel="共用參數 w", title="實線：訓練；虛線：解析最佳值", ylim=(-.02, .67))
axes[1].set(ylabel="完整負 ELBO（nats）", title="同一個評估式比較兩種訓練")
axes[0].legend()
fig.suptitle("同一批資料、相同初始化、相同學習率 0.02", fontsize=19)
save(fig, "shared-training")

# Capacity control: three independent parameters.
fig, axes = plt.subplots(1, 2, figsize=(10.8, 5), constrained_layout=True)
time_colors = ["#176f77", "#bb6234", "#67509b"]
for name, style in (("untied_weighted", "-"), ("untied_simple", "--")):
    hist = r["trained_models"][name]["history"]
    steps = [h["step"] for h in hist]
    for k, color in enumerate(time_colors):
        axes[0].plot(steps, [h["parameters"][k] for h in hist], style, color=color,
                     lw=2, label=f"t={k+1}" if name=="untied_weighted" else None)
    axes[1].plot(steps, [h["full_negative_elbo"] for h in hist], "o"+style,
                 color=COL[name], lw=2, ms=4, label=names[name])
for k, val in enumerate(c):
    axes[0].axhline(val, color=time_colors[k], ls=":", lw=1)
axes[1].axhline(r["data_entropy"], color="#444444", ls=":", lw=1.5, label="解析最佳值 1.418939")
for ax in axes:
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, 4000)
    ax.set_xticks([0, 1, 10, 100, 1000, 3000], labels=["0", "1", "10", "100", "1,000", "3,000"])
    ax.tick_params(axis="x", labelsize=10)
    ax.set_xlabel("SGD 更新次數")
    ax.grid(alpha=.16)
axes[0].set(ylabel="各時間參數", title="實線加權；虛線等權；點線為 c_t", ylim=(-.03, .91))
axes[0].legend()
axes[1].set(ylabel="完整負 ELBO（nats）", title="兩種目標到達相同的最小值附近")
axes[1].legend(fontsize=10)
fig.suptitle("讓每個時間有自己的參數，取捨就解開了", fontsize=19)
save(fig, "untied-training")

# Generated samples and exact density use the full continuous decoder at t=1.
fig, axes = plt.subplots(3, 1, figsize=(9, 10.5), constrained_layout=True)
grid = np.linspace(-4, 4, 601)
normal = np.exp(-grid*grid/2)/math.sqrt(2*math.pi)
for ax, name in zip(axes, ("shared_weighted", "shared_simple", "untied_weighted")):
    gen = r["trained_models"][name]["generated"]
    full = gen["continuous_decoder"]
    edges = np.array(gen["histogram_edges"])
    counts = np.array(full["histogram_counts"])
    ax.stairs(counts/(gen["count"]*np.diff(edges)), edges, color=COL[name],
              fill=True, alpha=.25, label="50,000 個生成樣本")
    var = full["analytic_variance"]
    ax.plot(grid, np.exp(-grid*grid/(2*var))/math.sqrt(2*math.pi*var),
            color=COL[name], lw=2.3, label="模型解析密度")
    ax.plot(grid, normal, color="#333333", ls="--", lw=1.6, label="資料 N(0,1)")
    ax.set(xlim=(-4, 4), ylim=(0, .46), ylabel="密度",
           title=f"{names[name]}：解析變異數 {var:.6f}；實抽 {full['variance']:.6f}")
    ax.legend(loc="upper right", fontsize=10)
axes[-1].set_xlabel("生成的 x0")
fig.suptitle("從 N(0,1) 出發，走完三步反向 Gaussian", fontsize=19)
save(fig, "generated-distributions")

# Variance at each step and the explicit last-step output choice.
fig, axes = plt.subplots(1, 2, figsize=(10.8, 5), constrained_layout=True)
selected = ("shared_weighted", "shared_simple", "untied_weighted")
for name in selected:
    vals = r["trained_models"][name]["final"]["model_variance_x0_to_x3"]
    axes[0].plot([3, 2, 1, 0], vals[::-1], "o-", lw=2.4, color=COL[name], label=names[name])
axes[0].axhline(1, color="#555555", lw=1, ls=":")
axes[0].set(xlim=(3.15, -.15), xticks=[3, 2, 1, 0], xlabel="生成順序：t 從 3 到 0",
            ylabel="解析變異數 V_t", ylim=(.85, 1.8), title="V_(t-1) = B_t² V_t + beta_t")
axes[0].legend(fontsize=10)
indices = np.arange(3)
full = [r["trained_models"][n]["generated"]["continuous_decoder"]["analytic_variance"] for n in selected]
mean = [r["trained_models"][n]["generated"]["final_mean_display"]["analytic_variance"] for n in selected]
axes[1].bar(indices-.18, full, width=.36, color="#176f77", label="最後也抽 decoder")
axes[1].bar(indices+.18, mean, width=.36, color="#e0a279", label="最後只輸出均值")
for j in range(3):
    axes[1].text(j-.18, full[j]+.018, f"{full[j]:.4f}", ha="center", fontsize=10)
    axes[1].text(j+.18, mean[j]+.018, f"{mean[j]:.4f}", ha="center", fontsize=10)
axes[1].set(xticks=indices, xticklabels=["共用加權", "共用等權", "各時間加權"],
            ylabel="最終 x0 的解析變異數", ylim=(0, 1.57), title="本例最後一份噪聲貢獻 0.05")
axes[1].legend(fontsize=10)
fig.suptitle("先固定最後一步的輸出規則，再比較分布寬度", fontsize=19)
save(fig, "variance-recursion")

(OUT / "figure-list.json").write_text(json.dumps(figures, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
print(json.dumps({"figures": figures, "training_repeated": False}, ensure_ascii=False, indent=2))
