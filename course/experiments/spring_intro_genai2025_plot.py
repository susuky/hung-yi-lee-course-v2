"""由 spring_intro_genai2025 的結果製圖，標籤跟著輸入更新。"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
from matplotlib.ticker import FuncFormatter

for font_path in [Path("C:/Windows/Fonts/msjh.ttc"), Path("C:/Windows/Fonts/msjhbd.ttc")]:
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
plt.rcParams.update({"font.family": ["Microsoft JhengHei", "DejaVu Sans"],
                     "font.size": 12, "axes.unicode_minus": False,
                     "figure.facecolor": "#fafaf7", "axes.facecolor": "#fafaf7",
                     "axes.spines.top": False, "axes.spines.right": False})
COLORS = ["#285f7c", "#d17d43", "#37846b", "#a95d72"]
NAMES = ["lookup-counts", "lookup-trace", "tree-sequence", "language-pairs",
         "candidate-rules", "rule-feedback"]

def save(fig, out_dir, name):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out/(name+".png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path

def lookup_counts(result, out_dir):
    r = result["lookup"]; e = r["entries"]
    fig, ax = plt.subplots(figsize=(9.3, 5.3))
    x = np.arange(3)
    ax.bar(0, e["flat"], color=COLORS[0], width=.56)
    ax.bar(1, e["first"], color=COLORS[0], width=.56, label="第一張表")
    ax.bar(1, e["second"], bottom=e["first"], color=COLORS[1], width=.56, label="第二張表")
    ax.bar(2, e["shared"], color=COLORS[2], width=.56, label="共用表")
    values = [e["flat"], e["two_tables"], e["shared"]]
    for i, n in enumerate(values):
        ax.text(i, n+max(values)*.025, f"{n:,} 筆", ha="center", fontweight="bold")
    ax.text(1, e["first"]/2, str(e["first"]), ha="center", va="center", color="white")
    ax.text(1, e["first"]+e["second"]/2, str(e["second"]), ha="center", va="center", color="white")
    ax.set_xticks(x, ["一次查三個數\n每題查 1 次", "先加兩個，再加第三個\n每題查 2 次", "同一張表連查兩次\n每題查 2 次"])
    ax.set_ylabel("儲存的輸入 → 輸出筆數")
    ax.set_title(f"數字 0–{r['base']-1}：把中間結果拿來共用", loc="left", pad=18, fontweight="bold")
    ax.set_ylim(0, max(values)*1.2)
    ax.grid(axis="y", alpha=.18); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    return save(fig, out_dir, NAMES[0])

def lookup_trace(result, out_dir):
    r = result["lookup"]; a, b, c = r["triple"]; s = r["trace"]["intermediate"]; answer = r["trace"]["answer"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 6.2), gridspec_kw={"width_ratios":[1, 1.2]})
    vmax = 3*(r["base"]-1)
    axs[0].imshow(r["first_table"], cmap="YlGnBu", origin="lower", vmin=0, vmax=vmax, aspect="auto")
    im = axs[1].imshow(r["shared_table"], cmap="YlGnBu", origin="lower", vmin=0, vmax=vmax, aspect="auto")
    for ax in axs:
        ax.set_xlabel("第二個輸入"); ax.set_ylabel("第一個輸入")
        ax.set_xticks(np.arange(0, r["base"], max(1, r["base"]//10)))
    for ax, table in zip(axs, [r["first_table"], r["shared_table"]]):
        ax.set_yticks(range(0, len(table), max(1, (len(table)+9)//10)))
    axs[0].add_patch(Rectangle((b-.5,a-.5),1,1,fill=False,edgecolor=COLORS[1],linewidth=3))
    axs[1].add_patch(Rectangle((b-.5,a-.5),1,1,fill=False,edgecolor=COLORS[1],linewidth=3))
    axs[1].add_patch(Rectangle((c-.5,s-.5),1,1,fill=False,edgecolor="#c22e54",linewidth=3))
    axs[0].set_title(f"第一張表：{r['entries']['first']} 筆\n橘框：{a} + {b} = {s}")
    axs[1].set_title(f"較大的加法表：{r['entries']['shared']} 筆\n橘框算第一步；紅框算 {s} + {c} = {answer}")
    fig.colorbar(im, ax=axs, shrink=.7, label="查到的和")
    fig.suptitle(f"{a} + {b} + {c}：右邊一張表就能接完兩步", x=.07, ha="left", fontweight="bold", y=1.02)
    return save(fig, out_dir, NAMES[1])

def tree_sequence(result, out_dir):
    r = result["tree"]; n = len(r["tokens"])
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.step(range(n), r["depth_after_token"], where="mid", color=COLORS[0], linewidth=2)
    ax.scatter(range(n), r["depth_after_token"], s=32, color=COLORS[2], zorder=3)
    for i, token in enumerate(r["tokens"]):
        if token in ["(", ")"]:
            ax.scatter(i, r["depth_after_token"][i], s=95, color=COLORS[1], zorder=4)
    ax.set_xticks(range(n), r["tokens"], rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(r["max_depth"]+1))
    ax.set_ylim(-.3, r["max_depth"]+.7)
    ax.set_xlabel("按順序讀入的符號"); ax.set_ylabel("讀完這個符號後，還開著幾層括號")
    ax.set_title(f"樹寫成序列後：{n} 個符號，讀回相同結構 = {r['round_trip_equal']}", loc="left", pad=18, fontweight="bold")
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    return save(fig, out_dir, NAMES[2])

def language_pairs(result, out_dir):
    r = result["languages"]; n = r["languages"]
    xs = np.unique(np.r_[np.geomspace(2, n, max(2, min(n, 150))).astype(int), n])
    ys = xs*(xs-1)
    fig, ax = plt.subplots(figsize=(9, 5.6))
    ax.plot(xs, ys, color=COLORS[0], linewidth=2)
    ax.scatter([n], [r["directed_pairs"]], s=80, color=COLORS[1], zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("語言數 N（對數刻度）"); ax.set_ylabel("有向語言對 N(N−1)（對數刻度）")
    ax.set_title("每個翻譯方向各做一套：數量怎麼長大", loc="left", pad=18, fontweight="bold")
    ax.annotate(f"{n:,} 種語言\n{r['directed_pairs']:,} 個方向", (n, r["directed_pairs"]),
                xytext=(-12, -55), textcoords="offset points", ha="right", va="top", fontsize=12,
                bbox={"facecolor":"white", "edgecolor":"none", "pad":5})
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:,.0f}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:,.0f}"))
    ax.grid(which="major", alpha=.2)
    fig.tight_layout()
    return save(fig, out_dir, NAMES[3])

def candidate_rules(result, out_dir):
    r = result["rules"]; matrix=np.array(r["predictions"])
    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    ax.imshow(matrix, cmap=ListedColormap(["#e7e9e4", COLORS[0]]), vmin=0, vmax=1, aspect="auto")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value=matrix[i,j]
            ax.text(j,i,"指定名字" if value else "原回答",color="white" if value else "#37404a",ha="center",va="center",fontsize=11)
    ax.set_yticks(range(len(r["rule_names"])), r["rule_names"])
    ax.set_xticks(range(len(r["questions"])),
                  [q["name"]+"\n期望："+("指定名字" if q["desired"] else "原回答") for q in r["questions"]])
    ax.tick_params(length=0, pad=10)
    ax.set_title("同一筆原題，四種規則都能答對", loc="left", pad=20, fontweight="bold")
    ax.set_xlabel("改寫與保留題，才讓四種規則出現不同答案", labelpad=15)
    fig.tight_layout()
    return save(fig, out_dir, NAMES[4])

def rule_feedback(result, out_dir):
    r = result["rules"]
    names=["尚未給例子"]+[f"+ {s['question']}" for s in r["stages"]]
    counts=[len(r["rule_names"])]+[s["survivor_count"] for s in r["stages"]]
    fig, axs=plt.subplots(1,2,figsize=(11.3,5),gridspec_kw={"width_ratios":[1,2]})
    axs[0].bar([0,1],[len(r["rule_names"]),r["repeated_survivor_count"]],color=[COLORS[0],COLORS[1]],width=.55)
    axs[0].set_xticks([0,1],["尚未給例子",f"原題重複\n{r['repeat_original']} 次"])
    axs[0].set_title("相同例子重複出現")
    axs[1].plot(range(len(counts)),counts,"o-",color=COLORS[2],linewidth=2,markersize=8)
    axs[1].set_xticks(range(len(counts)),names)
    axs[1].set_title("依序加入這幾題")
    for ax in axs:
        ax.set_ylim(0,len(r["rule_names"])+.6)
        ax.set_yticks(range(len(r["rule_names"])+1))
        ax.set_ylabel("仍符合全部已知例子的規則數")
        ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True)
    for i,c in enumerate(counts):axs[1].text(i,c+.15,str(c),ha="center")
    kept=r["stages"][-1]["survivor_indices"]
    fig.suptitle("最後留下："+ "、".join(r["rule_names"][i] for i in kept),x=.07,ha="left",fontweight="bold")
    fig.tight_layout()
    return save(fig,out_dir,NAMES[5])

FUNCTIONS=[lookup_counts,lookup_trace,tree_sequence,language_pairs,candidate_rules,rule_feedback]
def make_all(result,out_dir):
    return [f(result,out_dir) for f in FUNCTIONS]

if __name__=="__main__":
    import spring_intro_genai2025 as mechanics
    result=mechanics.run(out_dir=mechanics.ROOT/"experiments/output/spring-intro-genai2025")
    print("\n".join(str(p) for p in make_all(result,mechanics.ROOT/"assets/experiments/spring-intro-genai2025")))
