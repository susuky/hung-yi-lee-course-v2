"""Recreate the HW4 lesson figures from saved official data and actual experiment output."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"datasets/morning-transformer2026-pokemon/data.json"
OUT=ROOT/"experiments/output/morning-transformer2026"
FIG=ROOT/"assets/experiments/morning-transformer2026"
FIG.mkdir(parents=True,exist_ok=True)
font=FontProperties(fname=r"C:\Windows\Fonts\msjh.ttc")
plt.rcParams.update({"font.family":font.get_name(),"font.size":12,"axes.unicode_minus":False,
                     "figure.facecolor":"white","axes.spines.top":False,"axes.spines.right":False})
data=json.loads(DATA.read_text(encoding="utf-8"))
palette=np.asarray(data["colormap"],dtype=np.uint8)
def rgb(sequence):
    values=list(sequence)+[0]*(400-len(sequence))
    return palette[values].reshape(20,20,3)
def save(fig,name):
    fig.savefig(FIG/(name+".png"),dpi=140,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    print(name,flush=True)
def image_panel(ax,sequence,title=None,boundary=True):
    ax.imshow(rgb(sequence),interpolation="nearest")
    if boundary: ax.axhline(11.5,color="#e36a20",linewidth=1.3)
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)
    if title:ax.set_title(title,fontsize=13,pad=8)

# Row-major sequence, using the same fixed first validation image.
fig,axes=plt.subplots(1,3,figsize=(12,4))
seq=data["dev"][0]["pixel_color"]
image_panel(axes[0],seq,"dev_0：完整 400 格")
image_panel(axes[1],seq[:240],"模型讀到前 240 格")
grid=np.zeros((20,20,3));grid[:12]=[.81,.91,.96];grid[12:]=[1,.88,.76]
axes[2].imshow(grid,interpolation="nearest")
axes[2].axhline(11.5,color="#e36a20",linewidth=2)
for i in [0,19,20,239,240,399]:
    row,col=divmod(i,20)
    axes[2].text(col,row,str(i),ha="center",va="center",fontsize=10,fontweight="bold")
axes[2].set_xticks([0,5,10,15,19]);axes[2].set_yticks([0,5,11,12,19])
axes[2].set_xlabel("欄（0 起算）");axes[2].set_ylabel("列（0 起算）")
axes[2].set_title("序列位置：i = 列 × 20 + 欄",fontsize=13,pad=8)
fig.suptitle("20 × 20 像素：前 12 列已知，後 8 列接著生成",fontsize=18,y=1.03)
fig.tight_layout()
save(fig,"pixel-order")

# Two direct baselines for interpreting teacher-forced and autoregressive scores.
targets=[r["pixel_color"][240:] for r in data["dev"]]
def score(pred):
    correct=sum(a==b for row,tar in zip(pred,targets) for a,b in zip(row,tar))
    nonwhite=sum(b!=0 for tar in targets for b in tar)
    nc=sum(a==b and b!=0 for row,tar in zip(pred,targets) for a,b in zip(row,tar))
    return {"correct":correct,"total":12800,"accuracy":correct/12800,
            "nonwhite_correct":nc,"nonwhite_total":nonwhite,"nonwhite_accuracy":nc/nonwhite}
baselines={
    "copy_previous_with_true_context":score([r["pixel_color"][239:399] for r in data["dev"]]),
    "repeat_last_prefix_color":score([[r["pixel_color"][239]]*160 for r in data["dev"]]),
}
(OUT/"local-baselines.json").write_text(json.dumps(baselines,indent=2),encoding="utf-8")

results=json.loads((OUT/"results.json").read_text(encoding="utf-8"))
training=results["training"];history=training["history"];snaps=training["snapshots"]
fig,axes=plt.subplots(1,2,figsize=(12,4.8))
axes[0].plot([r["epoch"] for r in history],[r["mean_batch_loss"] for r in history],
             color="#196b88",label="train：batch 平均")
axes[0].plot([r["epoch"] for r in snaps],[r["next_pixel_loss"] for r in snaps],
             "o-",color="#df6c20",label="dev：逐 token 平均")
axes[0].set(xlabel="Epoch",ylabel="下一格 cross-entropy",title="單步預測的 loss")
axes[0].grid(alpha=.18);axes[0].legend(fontsize=10)
for key,metric,label,color in [
    ("teacher_forced_suffix","pixel_accuracy","給真實前文：後 160 格","#196b88"),
    ("generated_suffix","pixel_accuracy","自由接龍：後 160 格","#df6c20"),
    ("generated_suffix","foreground_accuracy","自由接龍：非白色答案位置","#457d42")]:
    axes[1].plot([r["epoch"] for r in snaps],[r[key][metric]*100 for r in snaps],
                 "o-",color=color,label=label)
axes[1].axhline(41,color="#777777",linestyle="--",linewidth=1.2,label="全部填白：41%")
axes[1].set(xlabel="Epoch",ylabel="Accuracy (%)",title="生成區域的三種觀察",ylim=(0,70))
axes[1].grid(alpha=.18);axes[1].legend(fontsize=9,loc="upper left",bbox_to_anchor=(0,-.18))
fig.suptitle("實跑 GPT-2：632 張訓練圖、80 張 dev、seed 0",fontsize=17,y=1.03)
fig.tight_layout()
save(fig,"training-curves")

# Same first six examples across every checkpoint; no quality-based selection.
checkpoints={ep:json.loads((OUT/f"dev-epoch-{ep:03}.json").read_text(encoding="utf-8")) for ep in [1,10,50]}
fig,axes=plt.subplots(6,5,figsize=(11,13.5))
titles=["已知前 240 格","Epoch 1","Epoch 10","Epoch 50","正確完整圖"]
for r in range(6):
    original=data["dev"][r]["pixel_color"]
    sequences=[original[:240],checkpoints[1]["sequences"][r],
               checkpoints[10]["sequences"][r],checkpoints[50]["sequences"][r],original]
    for c,sequence in enumerate(sequences):
        image_panel(axes[r,c],sequence,titles[c] if r==0 else None)
    axes[r,0].text(-.12,.5,data["dev"][r]["id"],transform=axes[r,0].transAxes,
                    ha="right",va="center",fontsize=11)
fig.suptitle("固定看 dev_0～dev_5：橘線以下是生成的 160 格",fontsize=17,y=.995)
fig.tight_layout(rect=(.04,0,1,.97),h_pad=.45,w_pad=.35)
save(fig,"completion-comparison")

# Every validation example at the selected best checkpoint, in original order.
best=json.loads((OUT/"dev-best.json").read_text(encoding="utf-8"))
fig,axes=plt.subplots(8,10,figsize=(16,12))
for i,ax in enumerate(axes.flat):
    side=np.concatenate([rgb(data["dev"][i]["pixel_color"]),rgb(best["sequences"][i])],axis=1)
    ax.imshow(side,interpolation="nearest")
    ax.axvline(19.5,color="#cccccc",linewidth=1)
    ax.axhline(11.5,color="#e36a20",linewidth=.7)
    ax.set_xticks([]);ax.set_yticks([])
    ax.set_title(f"dev_{i}",fontsize=9,pad=2)
    for spine in ax.spines.values():spine.set_visible(False)
fig.suptitle(f"80 張 dev 全部結果｜每格左：正確圖；右：epoch {best['epoch']} 生成圖",fontsize=17,y=.995)
fig.tight_layout(rect=(0,0,1,.965),h_pad=.7,w_pad=.25)
save(fig,"all-dev-completions")
manifest={
  "script":"experiments/morning-transformer2026-plots.py",
  "inputs":[DATA.relative_to(ROOT).as_posix(),(OUT/"results.json").relative_to(ROOT).as_posix()],
  "figures":[(FIG/(name+".png")).relative_to(ROOT).as_posix() for name in
              ["pixel-order","training-curves","completion-comparison","all-dev-completions"]],
  "fixed_gallery_ids":[f"dev_{i}" for i in range(6)],
  "full_gallery_ids":[f"dev_{i}" for i in range(80)],
  "local_baselines":baselines,
}
(OUT/"figures.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
