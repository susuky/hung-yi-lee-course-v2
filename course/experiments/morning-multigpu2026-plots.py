"""Create teaching figures from the executed multi-GPU examples."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/experiments/morning-multigpu2026"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "experiments/output/morning-multigpu2026"
g = json.loads((DATA / "gloo-results.json").read_text(encoding="utf-8"))
m = json.loads((DATA / "mechanics-results.json").read_text(encoding="utf-8"))
font_manager.fontManager.addfont("C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({
    "font.family": font_manager.FontProperties(fname="C:/Windows/Fonts/msjh.ttc").get_name(),
    "font.size": 13, "axes.unicode_minus": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbc6d0", "axes.labelcolor": "#233746",
    "text.color": "#172f42", "xtick.color": "#3f5566", "ytick.color": "#3f5566",
    "figure.facecolor": "#f7fafc", "axes.facecolor": "#f7fafc",
    "savefig.facecolor": "#f7fafc",
})
BLUE="#2379a8"; TEAL="#218773"; ORANGE="#d8753f"; RED="#bc4a50"; GREY="#dfe6ec"
created=[]
def save(fig, name):
    path=OUT/(name+".png")
    fig.savefig(path,dpi=145,bbox_inches="tight",pad_inches=.20)
    plt.close(fig)
    created.append(str(path.relative_to(ROOT)).replace("\\","/"))

def gradients():
    fig,axs=plt.subplots(1,2,figsize=(13.4,5.1),layout="constrained")
    groups=[
        (g["ddp_cases"][:3],["一次完整批次","累積 2 次，每次 loss / 2","累積 2 次，未除以 2"],-15,"4 筆資料：x = 1, 2, 3, 4"),
        (g["ddp_cases"][3:],["各 rank 先取平均","全 window 加權 D × S / N","加權後又除以 2"],-22,"5 筆資料：rank 0 有 2 筆，rank 1 有 3 筆")
    ]
    for ax,(cases,labels,reference,title) in zip(axs,groups):
        vals=[r["ranks"][0]["ddp_gradient"] for r in cases]
        colors=[TEAL if r["matches_global_mean"] else ORANGE for r in cases]
        ax.barh(np.arange(3),vals,color=colors,height=.48)
        ax.set_yticks(np.arange(3),labels,fontsize=11)
        ax.invert_yaxis()
        for i,v in enumerate(vals):
            ax.text(v+.7,i,f"{v:.4f}".rstrip("0").rstrip("."),ha="left",va="center",fontweight="bold",fontsize=12,color="white")
        ax.axvline(reference,color=BLUE,linestyle="--",linewidth=1.8,label=f"全部資料一次平均：{reference:g}")
        ax.set_xlim(-36,0)
        ax.set_xlabel("backward 完成後的權重梯度")
        ax.set_title(title,fontsize=13,pad=12)
        ax.grid(axis="x",alpha=.15)
        ax.legend(loc="lower left",bbox_to_anchor=(0,-.30),frameon=False,fontsize=11)
    fig.suptitle("真實兩程序 CPU / Gloo：loss 怎麼平均，梯度就怎麼變",fontsize=18)
    save(fig,"ddp-gradients")

def padding():
    d=m["padding"]
    fig,axs=plt.subplots(1,3,figsize=(14.0,4.5),layout="constrained")
    panels=[("input_ids",d["input_ids"],None),("正確 labels：只遮住 padding",d["correct_labels"],True),("按 token ID 遮蔽：EOS 也消失",d["wrong_labels_masked_by_token_id"],False)]
    for ax,(title,values,correct) in zip(axs,panels):
        ax.set_xlim(0,3);ax.set_ylim(0,2);ax.axis("off")
        for row in range(2):
            for col in range(3):
                v=values[row][col]
                actual_pad=(row==1 and col==2)
                color=GREY if v==-100 or actual_pad else ("#dceee9" if col>0 and correct else "#e3eef6")
                ax.add_patch(Rectangle((col,1-row),.95,.92,facecolor=color,edgecolor="white",linewidth=2))
                label=str(v)
                detail="忽略" if v==-100 else ("補齊" if actual_pad else ("EOS" if v==2 else "token"))
                ax.text(col+.475,1-row+.56,label,ha="center",va="center",fontsize=23,fontweight="bold")
                ax.text(col+.475,1-row+.20,detail,ha="center",va="center",fontsize=11)
        ax.set_title(title,fontsize=13,pad=10)
        if correct is not None:
            count=d["valid_causal_targets"] if correct else d["wrong_valid_causal_targets"]
            ax.text(1.45,-.24,f"shift 後有效 targets = {count}",ha="center",fontsize=14,color=TEAL if correct else RED)
    fig.suptitle("pad ID = EOS ID = 2：用 attention_mask 找補齊的位置",fontsize=18)
    fig.text(.5,-.03,"每列的第一個 token 沒有前一位置的預測；causal loss 使用 labels[:, 1:]。",ha="center",fontsize=12)
    save(fig,"padding-targets")

def matrix_panel(ax, arr, title, color=BLUE):
    a=np.asarray(arr)
    ax.axis("off")
    table=ax.table(cellText=[[f"{v:g}" for v in row] for row in a],cellLoc="center",loc="center",bbox=[.10,.18,.80,.55])
    table.auto_set_font_size(False);table.set_fontsize(20)
    for cell in table.get_celld().values():
        cell.set_edgecolor("white");cell.set_facecolor("#e6eff4");cell.set_text_props(color=color)
    ax.set_title(title,fontsize=14,pad=6)

def tensor():
    d=m["tensor_parallel"]
    fig,axs=plt.subplots(2,3,figsize=(12.2,6.2),layout="constrained")
    matrix_panel(axs[0,0],d["hidden_shards"][0],"H0 = ReLU(XA0)")
    matrix_panel(axs[0,1],d["hidden_shards"][1],"H1 = ReLU(XA1)")
    axs[0,2].axis("off")
    axs[0,2].text(.5,.58,"第一層切輸出欄\n兩份 hidden 保留在各自分片",ha="center",va="center",fontsize=16)
    matrix_panel(axs[1,0],d["partial_outputs"][0],"分片 0：H0B0")
    matrix_panel(axs[1,1],d["partial_outputs"][1],"分片 1：H1B1")
    matrix_panel(axs[1,2],d["output"],"相加，再加一次 bias",TEAL)
    fig.suptitle("Tensor parallel：同一筆輸入，分工算一層的不同部分",fontsize=18)
    fig.text(.5,-.035,"bias = [0.5, -0.5]；單程序數值重算，輸出與三組梯度對完整矩陣的最大差異皆為 0。",ha="center",fontsize=12)
    save(fig,"tensor-parallel")

def pipeline():
    cases=m["pipeline"][:2]
    fig,axs=plt.subplots(2,1,figsize=(12.8,6.3),layout="constrained")
    for ax,c in zip(axs,cases):
        ax.set_xlim(0,10);ax.set_ylim(-.15,2)
        for stage in range(2):
            ax.add_patch(Rectangle((0,1-stage),c["slots"],.72,facecolor=GREY,zorder=0))
        for e in c["events"]:
            color=BLUE if e["kind"]=="F" else ORANGE
            ax.add_patch(Rectangle((e["slot"],1-e["stage"]),.96,.72,facecolor=color,edgecolor="white",linewidth=1))
            ax.text(e["slot"]+.48,1-e["stage"]+.36,f'{e["kind"]}{e["microbatch"]}',ha="center",va="center",color="white",fontweight="bold",fontsize=14)
        ax.set_yticks([1.36,.36],["Stage 0","Stage 1"])
        ax.set_xticks(np.arange(11))
        ax.set_xlabel("等長時間格")
        ax.set_title(f'{c["microbatches"]} 個 micro-batch：總長 {c["slots"]} 格，每階段工作 {c["useful_slots_per_stage"]} 格，利用率 {c["utilization"]:.0%}',fontsize=14)
        ax.spines[["left","bottom"]].set_visible(False)
    fig.suptitle("GPipe fill–drain：把等待的空白塞進其他 micro-batch",fontsize=18)
    fig.text(.5,-.045,"F = forward；B = backward。各 stage 的 F / B 都算 1 格，通訊算 0 格；灰格是排程空檔。",ha="center",fontsize=12)
    save(fig,"pipeline-schedule")

def zero_states():
    fig,axs=plt.subplots(1,2,figsize=(12.6,5.8),layout="constrained")
    for ax,D in zip(axs,[4,8]):
        rows=[x for x in m["memory"]["ideal_model_states"] if x["data_parallel_ranks"]==D]
        bottom=np.zeros(4)
        for key,label,color in [("weight_bytes","16-bit 權重",BLUE),("gradient_bytes","16-bit 梯度",ORANGE),("optimizer_bytes","32-bit 主權重 + Adam",TEAL)]:
            vals=np.array([r[key]/1e9 for r in rows])
            ax.bar(range(4),vals,bottom=bottom,color=color,label=label,width=.65)
            for i,(v,b) in enumerate(zip(vals,bottom)):
                if v>=12:ax.text(i,b+v/2,f"{v:g}",ha="center",va="center",color="white",fontsize=11)
            bottom+=vals
        for i,v in enumerate(bottom):ax.text(i,v+3,f"{v:g}",ha="center",fontweight="bold")
        ax.set_xticks(range(4),["完整副本","ZeRO-1","ZeRO-2","ZeRO-3"])
        ax.set_ylim(0,143);ax.set_ylabel("每卡模型狀態（十進位 GB）");ax.set_title(f"8B 參數，D = {D}")
        ax.grid(axis="y",alpha=.13)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,-.065),ncol=3,frameon=False)
    fig.suptitle("沿用課堂 16 bytes／參數：哪一塊隨 D 分攤？",fontsize=18)
    save(fig,"zero-state-ledger")

def estimators():
    rows=m["memory"]["actual_source_estimates"]
    fig,axs=plt.subplots(1,2,figsize=(12.7,5.3),layout="constrained")
    labels=["ZeRO-2\n無 offload","ZeRO-3\n無 offload","ZeRO-3\noptimizer\n→ CPU","ZeRO-3\n參數 + optimizer\n→ CPU"]
    for ax,D in zip(axs,[4,8]):
        candidates=[r for r in rows if r["ranks"]==D]
        chosen=[next(r for r in candidates if r["stage"]==2 and not r["optimizer_offload"])]
        chosen += [r for r in candidates if r["stage"]==3]
        vals=[r["gpu_GB"] for r in chosen]
        ax.bar(range(4),vals,color=[BLUE,TEAL,ORANGE,RED],width=.66)
        for i,v in enumerate(vals):ax.text(i,v+.9,f"{v:g} GB",ha="center",fontweight="bold",fontsize=12)
        ax.set_xticks(range(4),labels,fontsize=10)
        ax.set_ylim(0,60);ax.set_title(f"D = {D}");ax.set_ylabel("每卡 GPU 模型狀態估計（GB）")
        ax.grid(axis="y",alpha=.13)
    fig.suptitle("執行 DeepSpeed 0.19.9 原估算函式：N = 8B，最大層 = 0.5B",fontsize=18)
    fig.text(.5,-.045,"單節點、zero_init = True。CPU buffer factor = 1.5；這個參數不乘到上述 GPU 數字。",ha="center",fontsize=12)
    save(fig,"zero-source-estimator")

def adam():
    d=g["sharded_adam"]
    a,b=d["ranks"]
    rows=[d["initial_weights"]]+[x["reconstructed_weights"] for x in a["steps"]]
    celltext=[[f"{v:.6f}" for v in r] for r in rows]
    fig,axs=plt.subplots(1,2,figsize=(12.8,5.0),layout="constrained",gridspec_kw={"width_ratios":[1.45,1]})
    ax=axs[0];ax.axis("off")
    table=ax.table(cellText=celltext,rowLabels=["初始","更新 1","更新 2","更新 3"],colLabels=["w0：rank 0","w1：rank 0","w2：rank 1","w3：rank 1"],cellLoc="center",loc="center",bbox=[.09,.10,.91,.70])
    table.auto_set_font_size(False);table.set_fontsize(12)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#e1eff7" if c in [0,1] else "#e1f0e9")
        if r==0:cell.set_text_props(fontweight="bold")
    ax.set_title("每步 all_gather 重建的四個權重",fontsize=14)
    ax=axs[1]
    counts=[d["full_reference_moment_elements"],a["moment_elements"],b["moment_elements"]]
    ax.bar(range(3),counts,color=[GREY,BLUE,TEAL],width=.6)
    ax.set_xticks(range(3),["完整 Adam","rank 0","rank 1"])
    ax.set_ylim(0,5);ax.set_yticks(range(6));ax.set_ylabel("一階 moment 的元素數")
    for i,v in enumerate(counts):ax.text(i,v+.12,str(v),ha="center",fontweight="bold")
    ax.set_title("二階 moment 也以同樣方式各留 2 個",fontsize=13)
    fig.suptitle("手寫 optimizer 分片：真實兩程序 Gloo 通訊，3 步更新逐步相同",fontsize=18)
    fig.text(.5,-.04,"每步與完整 Adam 的權重最大差異 = 0；梯度先跨 rank 平均，再由持有該分片的 optimizer 更新。",ha="center",fontsize=12)
    save(fig,"sharded-adam")

for fn in [gradients,padding,tensor,pipeline,zero_states,estimators,adam]:
    fn()
print(json.dumps({"figures":created},ensure_ascii=False))
