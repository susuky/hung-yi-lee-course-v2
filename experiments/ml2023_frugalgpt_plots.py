"""Figures derived from actual route arrays and archived-answer replay results."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle, Patch
from matplotlib.ticker import ScalarFormatter, FuncFormatter, NullFormatter
import ml2023_frugalgpt_mechanics as m
FONT=Path("C:/Windows/Fonts/msjh.ttc")
if FONT.exists():
    fm.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"]=fm.FontProperties(fname=str(FONT)).get_name()
plt.rcParams.update({"font.size":12,"axes.titlesize":16,"axes.labelsize":12,
    "axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,
    "figure.facecolor":"#faf9f6","axes.facecolor":"#faf9f6","savefig.facecolor":"#faf9f6"})
COLORS=["#167c80","#d58b32","#6755a4"]
INK="#22313a"
def finish(fig,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=150,bbox_inches="tight");plt.close(fig)
    return path

def prompt_cost(mechanics,out):
    rows=mechanics["prompt_costs"]["rows"]
    fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
    y=np.arange(len(rows));left=np.array([r["input_cost"] for r in rows]);right=np.array([r["output_cost"] for r in rows])
    ax.barh(y,left,color=COLORS[0],label="輸入")
    ax.barh(y,right,left=left,color=COLORS[1],label="輸出")
    ax.set_yticks(y,[r["name"] for r in rows]);ax.invert_yaxis()
    for i,r in enumerate(rows):
        ax.text(r["cost"]+max(left+right)*.02,i,
                f'{r["input_tokens"]}+{r["output_tokens"]} tokens  ·  {r["cost"]:.4f} 美元',va="center")
    ax.set_xlim(0,max(left+right)*1.85);ax.set_xlabel("按 2023 投影片 GPT-4 單價計算的美元")
    ax.set_title("省掉的是重複送入的範例");ax.legend(loc="lower right")
    return finish(fig,Path(out)/"01-prompt-cost.png")

def toy_route(mechanics,out):
    toy=mechanics["toy"];route=toy["route"]
    seen=np.array(route["consulted"]);right=np.array(toy["correct_by_model"])
    state=np.where(seen,1+right,0)
    fig,ax=plt.subplots(figsize=(9,6.8),layout="constrained")
    ax.imshow(state,cmap=ListedColormap(["#e6e5e1","#f0c29c","#9fd1ca"]),vmin=0,vmax=2,aspect="auto")
    for i in range(len(state)):
        for j in range(3):
            text="—" if not seen[i,j] else ("最後一站" if j==2 else f'{toy["scores"][i][j]:.2f}')
            if route["selected"][i]==j:
                text+="\n回傳";ax.add_patch(Rectangle((j-.48,i-.48),.96,.96,fill=False,lw=2.1,edgecolor=INK))
            ax.text(j,i,text,ha="center",va="center",fontsize=11)
    ax.set_xticks(range(3),m.NAMES);ax.set_yticks(range(len(state)),[f"Q{i+1}" for i in range(len(state))])
    ax.set_title(f'8 題逐步走：前兩個門檻 {toy["thresholds"][0]:g}、{toy["thresholds"][1]:g}')
    ax.legend(handles=[Patch(color="#e6e5e1",label="未呼叫"),Patch(color="#f0c29c",label="呼叫，答案錯"),
        Patch(color="#9fd1ca",label="呼叫，答案對")],ncol=3,loc="upper center",bbox_to_anchor=(.5,-.07))
    return finish(fig,Path(out)/"02-toy-route.png")

def toy_cost(mechanics,out):
    toy=mechanics["toy"];route=toy["route"];paid=np.array(toy["cost_by_model"])*np.array(route["consulted"])
    fig,ax=plt.subplots(figsize=(10,5),layout="constrained");left=np.zeros(len(paid))
    for j,name in enumerate(m.NAMES):
        ax.bar(np.arange(len(paid)),paid[:,j],bottom=left,color=COLORS[j],label=name);left+=paid[:,j]
    for i,(cost,correct) in enumerate(zip(left,route["correct"])):
        ax.text(i,cost+.3,f'{cost:g}\n{"對" if correct else "錯"}',ha="center",fontsize=11)
    ax.set_xticks(range(len(paid)),[f"Q{i+1}" for i in range(len(paid))])
    ax.set_ylim(0,max(left)*1.25);ax.set_ylabel("教學用成本單位")
    ax.set_title(f'總共 {route["cost_total"]:g} 單位；先前呼叫過的模型都要付費')
    ax.legend(ncol=3,loc="upper left")
    return finish(fig,Path(out)/"03-toy-cost.png")

def mpi(result,arrays,out):
    a=np.array(result["mpi_all_test_row_wrong_column_right"])
    fig,ax=plt.subplots(figsize=(7.5,5.6),layout="constrained")
    im=ax.imshow(a*100,cmap="YlGnBu",vmin=0,vmax=max(1,float(a.max()*100)));n=result["test"]["count"]
    for i in range(3):
        for j in range(3):
            ax.text(j,i,f"{a[i,j]*100:.2f}%\n{round(a[i,j]*n)} / {n}",ha="center",va="center",
                    color="white" if a[i,j]>.10 else INK)
    ax.set_xticks(range(3),m.NAMES);ax.set_yticks(range(3),m.NAMES)
    ax.set_xlabel("這個模型答對");ax.set_ylabel("這個模型答錯")
    ax.set_title("MPI 的每格分母都是全部測試題");fig.colorbar(im,ax=ax,label="占全部題目（%）")
    return finish(fig,Path(out)/"04-mpi.png")

def scorer_calibration(result,arrays,out):
    fig,ax=plt.subplots(figsize=(8,6),layout="constrained")
    ax.plot([0,1],[0,1],"--",color="#919894",label="分數與實際比例相等")
    for j,r in enumerate(result["calibration_test"]):
        ax.plot([b["mean_score"] for b in r["bins"]],[b["observed_correct"] for b in r["bins"]],
                "-o",color=COLORS[j],label=f'{r["model"]}  Brier={r["brier"]:.4f}')
    ax.set(xlim=(0,1),ylim=(0,1),xlabel="該分數區間的平均 scorer 分數",
           ylabel="該分數區間實際答對的比例",title="把分數分成十段，再對照答對比例")
    ax.legend(loc="upper left",fontsize=10);ax.grid(alpha=.15)
    return finish(fig,Path(out)/"05-scorer-calibration.png")

def stage_counts(result,arrays,out):
    order=result["chosen"]["order"];r=result["test"];x=np.arange(len(order))
    reach=r["reach_count_by_stage"];stop=r["stop_count_by_stage"]
    fig,ax=plt.subplots(figsize=(9,5.4),layout="constrained")
    a=ax.bar(x-.18,reach,.35,color="#aec3cf",label="有呼叫這一階段")
    b=ax.bar(x+.18,stop,.35,color="#167c80",label="在這裡回傳答案")
    ax.bar_label(a,padding=4);ax.bar_label(b,padding=4)
    ax.set_xticks(x,[f"{i+1}. {m.NAMES[j]}" for i,j in enumerate(order)])
    ax.set_ylim(0,max(reach)*1.2);ax.set_ylabel("測試題數")
    ax.set_title(f'{r["count"]:,} 題走完後，總共呼叫 {round(r["mean_calls"]*r["count"]):,} 次')
    ax.legend(loc="upper right")
    return finish(fig,Path(out)/"06-stage-counts.png")

def budget_curve(result,arrays,out):
    fig,ax=plt.subplots(figsize=(10,6),layout="constrained");rows=result["budget_curve"]
    ax.plot([r["test"]["cost_total"] for r in rows],[r["test"]["accuracy"]*100 for r in rows],
            "-o",color=COLORS[0],label="在 tune 選策略，再量 test")
    for j,r in enumerate(result["individual_test"]):
        ax.scatter(r["cost_total"],r["accuracy"]*100,s=110,marker="s",color=COLORS[j])
        ax.annotate(r["model"],(r["cost_total"],r["accuracy"]*100),xytext=(7,12 if j==1 else -18),
                    textcoords="offset points",color=COLORS[j])
    chosen=result["test"]
    ax.scatter(chosen["cost_total"],chosen["accuracy"]*100,s=180,marker="*",color="#b64d42",zorder=4,
        label=f'本次設定 {result["config"]["budget_ratio"]:.0%} 預算')
    ax.set_xscale("log");ax.xaxis.set_major_formatter(ScalarFormatter());ax.set_xticks([.3,1,3,10,30]);ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(f'{result["test"]["count"]:,} 題歷史呼叫費用（美元，對數刻度）')
    ax.set_ylabel("測試答對率（%）");ax.set_title("放寬預算後，重新挑模型順序與門檻")
    ax.grid(alpha=.15);ax.legend(loc="lower right",fontsize=10)
    return finish(fig,Path(out)/"07-budget-curve.png")

def changed_answers(result,arrays,out):
    truth=np.array(arrays["correct_test"]);selected=np.array(arrays["selected_test"])
    routed=truth[np.arange(len(truth)),selected]
    matrix=np.array([[np.sum((truth[:,2]==g)&(routed==c)) for c in [1,0]] for g in [1,0]])
    fig,ax=plt.subplots(figsize=(7.6,5.7),layout="constrained")
    ax.imshow(matrix,cmap="Blues",vmin=0,vmax=max(1,matrix.max()))
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f'{matrix[i,j]:,} 題\n{matrix[i,j]/len(truth):.2%}',ha="center",va="center",
                    fontsize=16,color="white" if matrix[i,j]>.5*matrix.max() else INK)
    ax.set_xticks([0,1],["Cascade 對","Cascade 錯"]);ax.set_yticks([0,1],["GPT-4 對","GPT-4 錯"])
    diff=result["relative_to_gpt4"]
    ax.set_title(f'救回 {diff["rescued"]} 題，失去 {diff["lost"]} 題：淨增 {diff["rescued"]-diff["lost"]} 題')
    return finish(fig,Path(out)/"08-changed-answers.png")

def upfront_cost(result,arrays,out):
    r=result["upfront_counterfactual"];point=r["break_even_queries"]
    max_n=max(1000,(point or 5000)*1.6);n=np.linspace(0,max_n,150)
    base=result["individual_test"][2]["cost_mean"];cascade=result["test"]["cost_mean"]
    fig,ax=plt.subplots(figsize=(9,5.4),layout="constrained")
    ax.plot(n,n*base,color=COLORS[2],label="每題直接 GPT-4")
    ax.plot(n,r["train_answer_acquisition_cost"]+n*cascade,color=COLORS[0],
            label="先取得訓練回答，再使用 Cascade")
    if point is not None:
        ax.axvline(point,color="#8c969a",ls="--")
        ax.annotate(f'第 {point:,} 題起抵過前置回答費',(point,point*base),
                    xytext=(12,-35),textcoords="offset points",fontsize=11)
    ax.set(xlabel="後續新問題數",ylabel="按封存價格推算的累積美元",
        title=f'假設重收同型訓練回答，前置費 {r["train_answer_acquisition_cost"]:.2f} 美元')
    ax.legend(loc="upper left",fontsize=10);ax.grid(alpha=.15)
    return finish(fig,Path(out)/"09-upfront-cost.png")

def price_shape(mechanics,out):
    inputs=np.linspace(100,10000,150);rates=np.array([m.cash(x,10) for x in inputs])
    fig,ax=plt.subplots(figsize=(9,5.3),layout="constrained")
    for j,name in enumerate(m.NAMES):
        ax.plot(inputs,rates[:,j],color=COLORS[j],label=name)
    ax.scatter([2750],[.0006],color=INK,zorder=4)
    ax.annotate("輸入 2,750 tokens 時相交",xy=(2750,.0006),xytext=(20,-27),
                textcoords="offset points",fontsize=11)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value,pos:f"{value:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("輸入 token 數");ax.set_ylabel("單次美元（對數刻度）")
    ax.set_title("固定輸出 10 tokens，便宜順序會隨輸入長度改變")
    ax.legend(loc="upper left");ax.grid(alpha=.15)
    return finish(fig,Path(out)/"10-price-shape.png")

def make_all(mechanics,result,arrays,out):
    funcs=[lambda:prompt_cost(mechanics,out),lambda:toy_route(mechanics,out),lambda:toy_cost(mechanics,out),
           lambda:mpi(result,arrays,out),lambda:scorer_calibration(result,arrays,out),
           lambda:stage_counts(result,arrays,out),lambda:budget_curve(result,arrays,out),
           lambda:changed_answers(result,arrays,out),lambda:upfront_cost(result,arrays,out),
           lambda:price_shape(mechanics,out)]
    return [f() for f in funcs]
