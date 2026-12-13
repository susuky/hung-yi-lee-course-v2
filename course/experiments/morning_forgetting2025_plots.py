"""Plot the completed HW8 data audit and CPU experiment; no training is run."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"experiments/output/morning-forgetting2025"
OUT=ROOT/"assets/experiments/morning-forgetting2025"
OUT.mkdir(parents=True,exist_ok=True)
font=Path(r"C:\Windows\Fonts\msjh.ttc")
font_manager.fontManager.addfont(str(font))
plt.rcParams.update({"font.family":font_manager.FontProperties(fname=str(font)).get_name(),
    "font.size":13,"axes.spines.top":False,"axes.spines.right":False,
    "figure.facecolor":"#fbfaf7","axes.facecolor":"#fbfaf7",
    "axes.titleweight":"bold","axes.labelcolor":"#243447","text.color":"#243447",
    "xtick.color":"#243447","ytick.color":"#243447","savefig.facecolor":"#fbfaf7"})
d=json.loads((DATA/"data-analysis.json").read_text(encoding="utf-8"))
t=json.loads((DATA/"cpu-training.json").read_text(encoding="utf-8"))
ex=json.loads((DATA/"formatting-examples.json").read_text(encoding="utf-8"))
blue="#236ea8";teal="#187f75";orange="#cf7832";red="#b64a4a";gray="#b9c1c7"

def save(fig,name):
    p=OUT/(name+".png");fig.savefig(p,dpi=145,bbox_inches="tight");plt.close(fig)
    return p.relative_to(ROOT).as_posix()

files=[]
fig,ax=plt.subplots(figsize=(10.5,5.6))
configs=["random1-seed43","fixed1-index1","random5-seed42","random8-seed42"]
labels=["1-shot，seed 43","固定同一示範題","5-shot，seed 42","8-shot，seed 42"]
common=[d["selection_overlap"][k]["in_common_with_random1_seed42"] for k in configs]
replaced=[2491-v for v in common]
y=np.arange(4)
ax.barh(y,common,color=blue,label="與原組相同的題目")
ax.barh(y,replaced,left=common,color=orange,label="換進來的題目")
for i,(a,b) in enumerate(zip(common,replaced)):
    ax.text(a/2,i,str(a),ha="center",va="center",color="white",weight="bold")
    ax.text(a+b/2,i,str(b),ha="center",va="center",color="white",weight="bold")
ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,2491);ax.set_xticks([0,500,1000,1500,2000,2491])
ax.set_xlabel("被選進訓練集的題數（每組 2,491 題）")
ax.set_title("連同示範題一起排序，訓練題目也跟著換",loc="left",pad=45)
ax.legend(loc="lower left",bbox_to_anchor=(0,1.01),ncol=2,frameon=False)
fig.text(.13,-.02,"比較基準：1-shot、seed 42；依官方程式以完整對話字母數升冪，取前 1/3。",fontsize=11)
files.append(save(fig,"selection-overlap"))

fig,ax=plt.subplots(figsize=(10.5,5.7))
configs=["random1-seed42","random5-seed42","random8-seed42"]
cats=[("answer_complete_1024","答案完整",teal),("answer_partial_1024","答案留下部分",orange),("answer_absent_1024","答案完全消失",red)]
bottom=np.zeros(3)
for key,label,color in cats:
    values=np.array([d["configurations"][k]["selected"][key] for k in configs])
    ax.bar(np.arange(3),values,bottom=bottom,color=color,label=label,width=.58)
    for i,(n,b) in enumerate(zip(values,bottom)):
        if n>=100:ax.text(i,b+n/2,f"{n:,}",ha="center",va="center",color="white",weight="bold",fontsize=15)
    bottom+=values
ax.set_xticks(range(3),["1-shot","5-shot","8-shot"]);ax.set_ylim(0,2680)
ax.set_yticks([0,500,1000,1500,2000,2491]);ax.set_ylabel("被選入訓練的 2,491 筆對話")
ax.set_title("8 個示範題塞進 1,024 tokens，目標答案幾乎全消失",loc="left",pad=45)
ax.legend(loc="lower left",bbox_to_anchor=(0,1.01),ncol=3,frameon=False,fontsize=11)
ax.text(1,2530,"完整 2,297／部分 184／消失 10",ha="center",fontsize=10)
ax.text(2,2590,"完整 1／部分 7／消失 2,483",ha="center",fontsize=10)
fig.text(.13,-.01,"Llama 3.2 tokenizer、seed 42、官方資料格式；右截斷於 1,024 tokens。",fontsize=11)
files.append(save(fig,"answer-retention"))

fig,ax=plt.subplots(figsize=(11,5.5))
picked=[next(v for v in ex if v["configuration"]==k) for k in configs]
y=np.arange(3)
for i,v in enumerate(picked):
    r=v["row"];start=r["answer_start_token"];n=r["answer_tokens"];total=r["tokens"]
    ax.barh(i,start,color=gray,height=.5)
    ax.barh(i,n,left=start,color=teal,height=.5)
    ax.text(1700,i+.36,f"共 {total} tokens",ha="right",va="center",fontsize=12)
    ax.text(start,i-.33,f"答案從 {start} 開始",ha="center",fontsize=11,color=teal)
ax.axvline(1024,color=red,ls="--",lw=2)
ax.text(1038,-.67,"1,024 截斷線",color=red,fontsize=12)
ax.set_xlim(0,1750);ax.set_ylim(2.55,-.8)
ax.set_yticks(y,["Natalia 題：1-shot","同一題：5-shot","同一題：8-shot"])
ax.set_xticks([0,256,512,768,1024,1280,1536]);ax.set_xlabel("token 位置（從 0 起算）")
ax.set_title("題目一樣，多放 7 個示範，正解往右移了 1,172 tokens",loc="left",pad=20)
fig.text(.13,-.03,"灰：示範、目標題目與角色標記；綠：目標 assistant 的 49 個內容 tokens。末尾另有結束標記。",fontsize=10)
files.append(save(fig,"target-position"))

fig,ax=plt.subplots(figsize=(10.5,5.3))
for key,label,color,marker in [("warmup-0","無 warmup",blue,"o"),("warmup-8","warmup 8 steps",orange,"s")]:
    rows=t["runs"][key]["updates"]
    ax.plot([r["step"] for r in rows],[r["used_lr"]*1e4 for r in rows],label=label,color=color,marker=marker,markevery=4,lw=2.3)
ax.set_xticks([1,8,9,16,24,32]);ax.set_xlabel("第幾次 optimizer.step()")
ax.set_ylabel("該次更新實際使用的 learning rate（× 10^-4）")
ax.set_title("暖身 8 步：第 1 步為 0，第 9 步才用到峰值",loc="left",pad=22)
ax.set_ylim(-.06,3.3);ax.grid(alpha=.18);ax.legend(frameon=False)
ax.annotate("3 × 10^-4",xy=(9,3),xytext=(13,3.12),arrowprops={"arrowstyle":"-","color":orange},color=orange)
fig.text(.13,-.02,"總共 32 次更新；optimizer.step() 後呼叫 scheduler.step()。圖中使用 used_lr，未拿 next_lr 充數。",fontsize=10)
files.append(save(fig,"learning-rate"))

fig,axs=plt.subplots(3,1,figsize=(10,11.5),sharex=True)
metrics=[("train_full_nll","32 題訓練對話：10,909 個 target tokens"),
         ("dev_answer_nll","16 題未參與更新的數學解答：1,639 個 target tokens"),
         ("old_english_nll","10 個英文續寫：21 個 target tokens")]
for ax,(metric,title) in zip(axs,metrics):
    for key,label,color,marker in [("warmup-0","無 warmup",blue,"o"),("warmup-8","warmup 8 steps",orange,"s")]:
        hist=t["runs"][key]["history"];xs=[v["step"] for v in hist];ys=[v[metric] for v in hist]
        ax.plot(xs,ys,color=color,marker=marker,lw=2.3,label=label)
        dy=8 if key=="warmup-8" else -14
        ax.annotate(f"{ys[-1]:.4f}",(32,ys[-1]),xytext=(10,dy),textcoords="offset points",fontsize=12,color=color)
    ax.set_title(title,loc="left",fontsize=13,pad=12)
    ax.set_ylabel("平均 NLL（越低越好）")
    ys_all=[v[metric] for run in t["runs"].values() for v in run["history"]]
    lo,hi=min(ys_all),max(ys_all);span=hi-lo
    ax.set_ylim(lo-.17*span,hi+.10*span)
    ax.set_xlim(-1,39);ax.grid(alpha=.18);ax.tick_params(labelbottom=True)
axs[0].legend(frameon=False,loc="upper right")
axs[-1].set_xlabel("參數更新次數");axs[-1].set_xticks([0,8,16,32])
fig.suptitle("小模型實跑：暖身較慢起步，最後兩組接近",x=.07,ha="left",fontsize=18,y=.99)
fig.tight_layout(rect=[0,0.035,1,.96],h_pad=2)
fig.text(.08,.01,"SmolLM2-135M-Instruct，CPU float32，LoRA r=8；資料、初始化、批次順序相同，僅 warmup 不同。",fontsize=10)
files.append(save(fig,"cpu-learning-curves"))

report={"plots":files,"input_files":["experiments/output/morning-forgetting2025/data-analysis.json","experiments/output/morning-forgetting2025/formatting-examples.json","experiments/output/morning-forgetting2025/cpu-training.json"],"note":"Plots generated from completed stored runs; no training rerun."}
(DATA/"plots.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(report,ensure_ascii=False))
