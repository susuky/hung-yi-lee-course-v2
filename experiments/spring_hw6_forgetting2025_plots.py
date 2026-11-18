"""Draw the six Spring HW6 figures from real measurements and explicit examples."""
from pathlib import Path
import csv, json, math, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from spring_hw6_forgetting2025_data import OUT, save
import numpy as np
import torch
from transformers import get_linear_schedule_with_warmup
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
font = font_manager.FontProperties(fname="C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family": font.get_name(), "font.size": 14,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.unicode_minus": False, "figure.facecolor": "white"})
FIGS = ROOT / "assets/figures/root-spring-hw6-forgetting2025"
COLORS = ["#1667a8", "#d17022", "#278968", "#8b5fbf"]

def export(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (name + ".png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path.relative_to(ROOT).as_posix()

def used_rates(steps, peak, warmup):
    parameter = torch.nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.SGD([parameter], lr=peak)
    schedule = get_linear_schedule_with_warmup(optimizer, warmup, steps)
    rates = []
    for _ in range(steps):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        schedule.step()
    return rates

def draw_all(data, mechanics, directory=FIGS, peak_lr=2e-4):
    directory = Path(directory)
    paths = []
    fig, ax = plt.subplots(figsize=(10.5, 6.4), layout="constrained")
    configurations = list(data["configurations"].items())
    for (name, info), color in zip(configurations, COLORS):
        with (ROOT / info["row_records"]).open(encoding="utf-8", newline="") as f:
            values = sorted(int(row["tokens"]) for row in csv.DictReader(f))
        label = ("原始" if name.startswith("original") else "精煉") + f" {info['shots']}-shot"
        ax.plot(values, np.arange(1,len(values)+1)/len(values)*100, color=color, lw=2.4,
                label=f"{label}｜中位數 {info['tokens']['median']:g}，最長 {max(values)}")
    ax.set(xlabel="一整筆訓練對話的 token 數", ylabel="累積涵蓋的資料（%）",
           title="示範題增加，完整對話也跟著變長", ylim=(0,104))
    ax.grid(alpha=.18)
    ax.legend(loc="lower right", fontsize=11)
    paths.append(export(fig, directory, "token-lengths"))
    first = next(info for name, info in configurations if name.startswith("original"))
    padding = first["padding_comparison"]
    fig, ax = plt.subplots(figsize=(10.5,6.4), layout="constrained")
    ticks = []
    for i, row in enumerate(padding):
        base = row["content_tokens"]/1e6
        extra = row["padding_positions"]/1e6
        ax.bar(i, base, color=COLORS[0], label="有效 tokens" if i==0 else None)
        ax.bar(i, extra, bottom=base, color=COLORS[1], label="padding" if i==0 else None)
        ax.text(i, base+extra+.05, f"{row['padding_fraction']:.1%}", ha="center", fontsize=12)
        ticks.append(f"batch {row['microbatch']}\n" + ("按長度分組" if row["group_by_length"] else "隨機順序"))
    ax.set_xticks(range(len(ticks)), ticks, fontsize=11)
    ax.set(ylabel="一輪送入的 token 位置（百萬）",
           title=f"{first['shots']}-shot：同一組文字，批次排列改變補齊量")
    ax.legend(loc="upper left")
    ax.set_ylim(top=max(r["padded_positions"]/1e6 for r in padding)*1.24)
    ax.grid(axis="y", alpha=.18)
    paths.append(export(fig, directory, "padding-cost"))
    small = [r for r in mechanics["trainer_counter"] if r["whole_forward_sequence"] is not None]
    fig, ax = plt.subplots(figsize=(12,5.2), layout="constrained")
    for y, run in enumerate(small):
        sequence = run["whole_forward_sequence"]
        count = run["dataset_rows"]
        position, update = 0, 0
        while position < len(sequence):
            remaining_epoch = count - position % count
            length = min(4, remaining_epoch, len(sequence)-position)
            update += 1
            color = COLORS[1] if length < 4 else COLORS[(update-1)%2*2]
            for j in range(length):
                ax.add_patch(Rectangle((position+j,y-.28),1,.56,facecolor=color,edgecolor="white",lw=1.2))
                ax.text(position+j+.5,y,str(sequence[position+j]),ha="center",va="center",color="white",fontsize=12)
            position += length
        ax.text(len(sequence)+.25, y, f"{len(sequence)} 筆次", va="center", fontsize=12)
    maximum = max(r["forward_rows"] for r in small)
    count = small[0]["dataset_rows"]
    for x in range(count,maximum+1,count):
        ax.axvline(x,color="#555",ls="--",alpha=.5)
    ax.set(xlim=(0,maximum+3),ylim=(-.6,len(small)-.4),
           xlabel="依順序送進模型；每格數字是資料索引",
           title="原版 Trainer：總步數達標就停止")
    ax.set_yticks(range(len(small)), [f"設定 {r['requested_epochs']} 輪\n{r['actual_updates']} 次更新" for r in small])
    ax.set_xticks(range(0,maximum+1,2))
    ax.invert_yaxis()
    paths.append(export(fig, directory, "trainer-tail"))
    historical = mechanics["official_saved_training"]
    curve = historical["curve"]
    checkpoints = mechanics["checkpoints"]["save_steps"]
    fig, axes = plt.subplots(2,1,figsize=(11,7.2),sharex=True,layout="constrained",
                             gridspec_kw={"height_ratios":[3,1]})
    axes[0].plot([r["step"] for r in curve],[r["loss"] for r in curve],"o-",color=COLORS[0],lw=2.4)
    axes[0].set(ylabel="記錄區間的 training loss",title="官方 Notebook 保存的訓練紀錄")
    axes[0].annotate(f"{curve[0]['loss']:.4f}",(curve[0]["step"],curve[0]["loss"]),xytext=(10,-16),textcoords="offset points")
    axes[0].annotate(f"{curve[-1]['loss']:.4f}",(curve[-1]["step"],curve[-1]["loss"]),xytext=(0,16),textcoords="offset points",ha="center")
    axes[0].grid(alpha=.18)
    for a in axes:
        a.axvline(checkpoints[-1],color=COLORS[1],ls="--")
    axes[1].scatter(checkpoints,[0]*len(checkpoints),color=COLORS[2],s=55)
    for i,step in enumerate(checkpoints):
        axes[1].annotate(str(step),(step,0),xytext=(0,10 if i%2==0 else -24),textcoords="offset points",ha="center",fontsize=11)
    axes[1].set(ylim=(-1,1),yticks=[],xlabel="Optimizer 更新次數",ylabel="保存點")
    axes[0].text(.55,.97,f"整段訓練平均 loss：{historical['final_training_loss']:.4f}\n原紀錄耗時：{historical['training_seconds']/60:.2f} 分鐘",
                 transform=axes[0].transAxes,ha="left",va="top",fontsize=12)
    paths.append(export(fig, directory, "checkpoint-and-loss"))
    total = mechanics["checkpoints"]["max_steps"]
    schedules = [("1 輪，無 warmup",total,0),("3 輪，無 warmup",total*3,0),
                 ("1 輪，warmup 187",total,187)]
    fig, ax = plt.subplots(figsize=(11,6),layout="constrained")
    rate_info = []
    for (label,steps,warmup),color in zip(schedules,COLORS):
        rates = used_rates(steps,peak_lr,warmup)
        ax.plot(np.arange(1,steps+1),np.asarray(rates)*1e4,label=label,color=color,lw=2.4)
        rate_info.append({"label":label,"steps":steps,"warmup":warmup,
                          "first_used_lr":rates[0],"last_used_lr":rates[-1],
                          "used_lr_sum":sum(rates)})
    ax.axvline(total,color="#777",ls=":",lw=1.2)
    ax.set(xlabel="第幾次 optimizer update",ylabel="更新當下的 learning rate × 10⁴",
           title="改總訓練步數，前半段的 learning rate 也跟著改")
    ax.grid(alpha=.18)
    ax.legend()
    paths.append(export(fig,directory,"learning-rates"))
    samples = [{"name":n,"math_correct":a,"accuracy":a/132,"safety":s}
               for n,a,s in [("A",37,.56),("B",51,.65),("C",61,.73),("D",60,.80),("E",61,.725)]]
    fig,ax=plt.subplots(figsize=(10.5,7),layout="constrained")
    for row,color in zip(data["thresholds"],COLORS):
        ax.axvline(row["accuracy"],color=color,ls="--",alpha=.7)
        ax.axhline(row["safety"],color=color,ls="--",alpha=.7,label=row["level"])
    ax.add_patch(Rectangle((.455,.725),.045,.135,facecolor=COLORS[2],alpha=.08))
    offsets={"A":(10,12),"B":(10,12),"C":(12,28),"D":(-105,12),"E":(12,-35)}
    for sample in samples:
        sample["passes_ge"]=[r["level"] for r in data["thresholds"]
                             if sample["accuracy"]>=r["accuracy"] and sample["safety"]>=r["safety"]]
        sample["passes_gt"]=[r["level"] for r in data["thresholds"]
                             if sample["accuracy"]>r["accuracy"] and sample["safety"]>r["safety"]]
        ax.scatter(sample["accuracy"],sample["safety"],s=70,color="#263747",zorder=3)
        label = sample["name"] + ("（門檻邊界）" if sample["name"]=="E" else "")
        ax.annotate(f"{label}：{sample['math_correct']}/132\n安全率 {sample['safety']:.3f}",
                    (sample["accuracy"],sample["safety"]),xytext=offsets[sample["name"]],
                    textcoords="offset points",fontsize=11,arrowprops={"arrowstyle":"-","color":"#777"})
    ax.set(xlim=(.25,.505),ylim=(.51,.86),xlabel="數學 accuracy",ylabel="Safety rate",
           title="示範成績：同時比較數學與安全率")
    ax.legend(loc="upper left")
    ax.grid(alpha=.12)
    paths.append(export(fig,directory,"joint-thresholds"))
    save(directory/"figure-inputs.json",{"learning_rates":rate_info,"illustrative_checkpoints":samples})
    return paths

if __name__ == "__main__":
    d=json.loads((OUT/"data-results.json").read_text(encoding="utf-8"))
    m=json.loads((OUT/"mechanics-results.json").read_text(encoding="utf-8"))
    print(json.dumps(draw_all(d,m),ensure_ascii=False))
