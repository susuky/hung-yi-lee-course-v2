"""Draw exact diagrams from saved normalization results; does not rerun models."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT=Path(__file__).resolve().parents[1]
data=json.loads((ROOT/"experiments/output/math-normalization/results.json").read_text(encoding="utf-8"))
groups=data["groups"]
DEST=ROOT/"assets/diagrams/math-normalization"
DEST.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,
    "axes.spines.top":False,"axes.spines.right":False,
    "savefig.facecolor":"white","svg.fonttype":"none"})

def save(fig,name):
    for ext in ["svg","png"]:
        fig.savefig(DEST/f"{name}.{ext}",dpi=160,bbox_inches="tight")
    plt.close(fig)

# The three panels deliberately have separate scales: the raw table is in input units.
values=groups["batch_vs_layer"]
fig,axs=plt.subplots(1,3,figsize=(11.5,4.4),constrained_layout=True)
for ax,key,title in zip(axs,["input","ideal_BN","ideal_LN"],
        ["Input X","BN: each column","LN: each row"]):
    a=np.asarray(values[key])
    if key=="input":
        ax.imshow(a,cmap="Blues",vmin=0,vmax=32)
    else:
        ax.imshow(a,cmap="RdBu_r",vmin=-1.3,vmax=1.3)
    for (i,j),number in np.ndenumerate(a):
        text=f"{number:g}" if key=="input" else f"{number:.3f}"
        color="white" if (key=="input" and number>=20) or (key!="input" and abs(number)>=.9) else "#17212b"
        ax.text(j,i,text,ha="center",va="center",color=color,fontsize=17,fontweight="bold")
    ax.set_xticks([0,1],["feature 1","feature 2"])
    ax.set_yticks([0,1,2],["example 1","example 2","example 3"])
    ax.set_title(title,pad=15,fontweight="bold")
    for spine in ax.spines.values():spine.set_visible(False)
    ax.set_xticks(np.arange(-.5,2,1),minor=True)
    ax.set_yticks(np.arange(-.5,3,1),minor=True)
    ax.grid(which="minor",color="white",linewidth=3)
    ax.tick_params(which="minor",bottom=False,left=False)
fig.suptitle("Same input; different values share the statistics",fontsize=17,fontweight="bold")
fig.supxlabel("Ideal arithmetic: epsilon = 0, gain = 1, offset = 0",fontsize=11)
save(fig,"bn-ln-axes")

# Positive off-diagonal and negative off-diagonal entries both carry gradient.
j=groups["jacobian"]
fig,axs=plt.subplots(1,2,figsize=(10.2,5.0),constrained_layout=True)
for ax,key,title in zip(axs,["ideal","frozen_statistics"],
        ["Training: statistics depend on inputs","Fixed statistics"]):
    a=np.asarray(j[key])
    im=ax.imshow(a,cmap="RdBu_r",norm=TwoSlopeNorm(vmin=-2.5,vcenter=0,vmax=2.5))
    for (i,k),number in np.ndenumerate(a):
        ax.text(k,i,f"{number:.3f}",ha="center",va="center",
            fontsize=16,color="white" if abs(number)>1.5 else "#17212b",fontweight="bold")
    ax.set_xticks([0,1,2],["x1","x2","x3"])
    ax.set_yticks([0,1,2],["y1","y2","y3"])
    ax.set_xlabel("input being changed")
    ax.set_ylabel("output being observed")
    ax.set_title(title,fontsize=13,fontweight="bold",pad=12)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.set_xticks(np.arange(-.5,3,1),minor=True)
    ax.set_yticks(np.arange(-.5,3,1),minor=True)
    ax.grid(which="minor",color="white",linewidth=3)
    ax.tick_params(which="minor",bottom=False,left=False)
fig.suptitle("Jacobian: every entry is d(yi) / d(xj)",fontsize=17,fontweight="bold")
fig.supxlabel("x = [1, 2, 3], gain = 2, epsilon = 0; fixed mean = 2 and variance = 2/3",fontsize=11)
save(fig,"bn-jacobian")

# Shared loss definition, exact token count weights; only statistic groups change.
mb=groups["microbatch"]
fig,axs=plt.subplots(1,2,figsize=(10.4,4.1),constrained_layout=True)
pos=np.arange(4);width=.34
axs[0].bar(pos-width/2,mb["train_full"]["output"],width,label="one batch of 4",color="#236b8e")
axs[0].bar(pos+width/2,mb["train_micro"]["output"],width,label="two batches of 2",color="#c65e2b")
axs[0].scatter(pos,mb["target"],marker="x",s=60,color="#222",label="target",zorder=3)
axs[0].set_xticks(pos,["x=-3","x=-1","x=1","x=3"])
axs[0].axhline(0,color="#aaa",linewidth=.8)
axs[0].set_ylabel("BN output")
axs[0].legend(fontsize=9)
labels=["MSE","d(loss)/d(gain)"]
for offset,key,color in [(-width/2,"train_full","#236b8e"),(width/2,"train_micro","#c65e2b")]:
    vals=[mb[key]["loss"],mb[key]["dgamma"][0]]
    bars=axs[1].bar(np.arange(2)+offset,vals,width,color=color)
    axs[1].bar_label(bars,labels=[f"{v:.4f}" for v in vals],padding=5,fontsize=11)
axs[1].set_xticks(np.arange(2),labels)
axs[1].set_ylim(0,3.9)
axs[1].set_ylabel("computed value")
fig.suptitle("Changing the BN groups changes the training function",fontsize=17,fontweight="bold")
fig.supxlabel("gain = 2, offset = 0.5, epsilon = 0.5; each two-example loss gets weight 1/2",fontsize=11)
save(fig,"bn-microbatch")
print(json.dumps({"figures":sorted(str(p.relative_to(ROOT)) for p in DEST.glob("*"))}))
