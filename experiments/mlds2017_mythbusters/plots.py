"""Figures for the paired batch-size study; all values come from saved runs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs/figures"
OUT.mkdir(parents=True,exist_ok=True)
COLORS={1:"#a24b36",32:"#236b8e",128:"#39836a"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                     "axes.spines.right":False,"figure.facecolor":"#fcfbf8","axes.facecolor":"#fcfbf8",
                     "savefig.facecolor":"#fcfbf8","axes.titlepad":14,"figure.dpi":120})
def save(fig,name):
    fig.savefig(OUT/(name+".png"),dpi=150,bbox_inches="tight")
    plt.close(fig)

def make_all():
    d=json.loads((ROOT/"outputs/results.json").read_text(encoding="utf-8"))
    rows=d["results"];agg=d["aggregate"]
    traces=json.loads((ROOT/"outputs/traces.json").read_text(encoding="utf-8"))
    data=np.load(ROOT/"data/mnist-subset.npz")
    fig,axes=plt.subplots(2,10,figsize=(12,3))
    for digit in range(10):
        ids=np.flatnonzero(data["y_train"]==digit)[:2]
        for r,i in enumerate(ids):
            axes[r,digit].imshow(data["x_train"][i],cmap="gray",vmin=0,vmax=255)
            axes[r,digit].axis("off")
            if r==0:axes[r,digit].set_title(str(digit))
    fig.suptitle("Training examples: 600 per class; 6,000 in total",y=1.03)
    save(fig,"mnist-samples")
    fig,axes=plt.subplots(1,2,figsize=(11,4.7))
    for ax,protocol,col,title in zip(axes,["fixed_examples","fixed_updates"],["updates","examples"],
                                   ["Fixed 18,432 examples","Fixed 576 updates"]):
        vals=[next(r[col] for r in agg if r["protocol"]==protocol and r["batch_size"]==b) for b in [1,32,128]]
        ax.bar(["1","32","128"],vals,color=[COLORS[b] for b in [1,32,128]],width=.6)
        ax.set_yscale("log");ax.set_ylim(70,160000)
        ax.set_xlabel("Batch size");ax.set_ylabel(col.capitalize()+" (log scale)");ax.set_title(title)
        for i,v in enumerate(vals):ax.text(i,v*1.2,f"{v:,}",ha="center")
    fig.tight_layout();save(fig,"budget-accounting")
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
    for ax,protocol,title in zip(axes,["fixed_examples","fixed_updates"],["Fixed 18,432 examples","Fixed 576 updates"]):
        for seed in d["seeds"]:
            vals=[next(r["test"]["accuracy"]*100 for r in rows if r["protocol"]==protocol and r["seed"]==seed and r["batch_size"]==b) for b in [1,32,128]]
            ax.plot(range(3),vals,color="#aaaba8",alpha=.7,lw=1,marker=".",zorder=1)
        for i,b in enumerate([1,32,128]):
            r=next(r for r in agg if r["protocol"]==protocol and r["batch_size"]==b)
            m=r["test_accuracy_mean"]*100;sd=r["test_accuracy_sd"]*100
            ax.errorbar(i,m,yerr=sd,fmt="o",capsize=5,color=COLORS[b],ms=8,zorder=3)
            ax.annotate(f"{m:.2f}%",(i,m),(0,18 if i!=0 or protocol=="fixed_examples" else -34),
                        textcoords="offset points",ha="center",color=COLORS[b],fontweight="bold")
        ax.set_xticks(range(3),["1","32","128"]);ax.set_xlim(-.45,2.45);ax.set_ylim(48,101)
        ax.set_xlabel("Batch size");ax.set_title(title);ax.grid(axis="y",alpha=.15)
    axes[0].set_ylabel("Test accuracy (%)")
    fig.text(.5,.005,"Gray lines: paired seeds 2017 / 2018 / 2019. Colored points: mean ± sample SD (n = 3).",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.045,1,1));save(fig,"budget-accuracy")
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),sharey=True)
    for ax,field,title in zip(axes,["updates","examples"],["Same curves, x = optimizer updates","Same curves, x = examples processed"]):
        for b in [1,32,128]:
            for j,seed in enumerate(d["seeds"]):
                a=[r for r in traces if r["seed"]==seed and r["batch_size"]==b and r["updates"]>0]
                ax.plot([r[field] for r in a],[r["valid"]["accuracy"]*100 for r in a],
                        color=COLORS[b],alpha=.65,lw=1.35,label=f"B = {b}" if j==0 else None)
        ax.set_xscale("log");ax.set_xlabel(field.capitalize()+" (log scale)")
        ax.set_title(title);ax.set_ylim(0,101);ax.grid(alpha=.15);ax.legend(loc="lower right")
    axes[0].set_ylabel("Validation accuracy (%)")
    fig.tight_layout();save(fig,"learning-curves")
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
    for ax,protocol,title in zip(axes,["fixed_examples","fixed_updates"],["Fixed examples","Fixed updates"]):
        for b in [1,32,128]:
            r=next(r for r in agg if r["protocol"]==protocol and r["batch_size"]==b)
            x=r["training_seconds_mean"];y=r["test_accuracy_mean"]*100
            ax.errorbar(x,y,yerr=r["test_accuracy_sd"]*100,fmt="o",ms=8,capsize=4,color=COLORS[b])
            ax.annotate(f"B={b}\n{x:.3f} s",(x,y),(8,-25 if b==128 else 12),textcoords="offset points",fontsize=10)
        ax.set_xscale("log");ax.set_xlim(.085,16);ax.set_ylim(48,102);ax.set_title(title)
        ax.set_xlabel("Mean CPU training time (seconds; log scale)");ax.grid(alpha=.15)
    axes[0].set_ylabel("Test accuracy (%)")
    fig.text(.5,.005,"Measured in this run with two CPU threads; evaluation time excluded.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.045,1,1));save(fig,"compute-tradeoff")
    fig,axes=plt.subplots(1,2,figsize=(11,4.8))
    for ax,protocol,title in zip(axes,["fixed_examples","fixed_updates"],["Fixed examples","Fixed updates"]):
        for b,offset in [(1,-.08),(128,.08)]:
            vals=[]
            for seed in d["seeds"]:
                by={r["batch_size"]:r["test"]["accuracy"] for r in rows if r["protocol"]==protocol and r["seed"]==seed}
                vals.append((by[b]-by[32])*100)
            ax.plot(np.arange(3)+offset,vals,marker="o",color=COLORS[b],label=f"B={b} minus B=32")
            for i,v in enumerate(vals):ax.annotate(f"{v:+.2f}",(i+offset,v),(0,9 if b==1 else -17),textcoords="offset points",ha="center",fontsize=9)
        ax.axhline(0,color="#333",lw=.8);ax.set_xticks(range(3),[str(s) for s in d["seeds"]])
        ax.set_xlim(-.35,2.35);ax.set_ylim((-8,7) if protocol=="fixed_examples" else (-40,7))
        ax.set_title(title);ax.set_xlabel("Paired seed");ax.legend(loc="lower right",fontsize=9)
    axes[0].set_ylabel("Test accuracy difference (percentage points)")
    fig.tight_layout();save(fig,"paired-seeds")
    ge=d["gradient_examples"];fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    axes[0].bar(range(4),ge["individual_gradients"],color="#236b8e")
    axes[0].axhline(ge["full_mean"],color="#a24b36",ls="--",label="Mean = -15")
    axes[0].set_xticks(range(4),["1","2","3","4"]);axes[0].set_xlabel("Example");axes[0].set_ylabel("Gradient at w = 0")
    axes[0].set_title("Four examples: squared error");axes[0].legend()
    for field,off,color,label in [("with_replacement_variance",-.18,"#236b8e","With replacement"),
                                ("without_replacement_variance",.18,"#39836a","Without replacement")]:
        vals=[r[field] for r in ge["rows"]]
        bars=axes[1].bar(np.arange(3)+off,vals,width=.34,color=color,label=label)
        for bar,v in zip(bars,vals):axes[1].text(bar.get_x()+bar.get_width()/2,v+3,f"{v:g}",ha="center",fontsize=9)
    axes[1].set_xticks(range(3),["1","2","4"]);axes[1].set_xlabel("Batch size");axes[1].set_ylabel("Variance of the average gradient")
    axes[1].set_ylim(0,170);axes[1].set_title("Enumerate every possible batch");axes[1].legend(loc="upper right",fontsize=9)
    fig.tight_layout();save(fig,"gradient-variance")
    kl=ge["kl"];p=np.array(kl["p"]);q=np.array(kl["q"]);fig,axes=plt.subplots(1,2,figsize=(10,4.4))
    axes[0].bar(np.arange(2)-.18,p,width=.34,color="#236b8e",label="P")
    axes[0].bar(np.arange(2)+.18,q,width=.34,color="#39836a",label="Q")
    axes[0].set_xticks([0,1],["Outcome 1","Outcome 2"]);axes[0].set_ylim(0,1)
    axes[0].set_title("P = (0.75, 0.25); Q = (0.5, 0.5)");axes[0].legend();axes[0].set_ylabel("Probability")
    bars=axes[1].bar(["D(P || Q)","D(Q || P)"],[kl["p_to_q"],kl["q_to_p"]],color=["#236b8e","#39836a"])
    for bar in bars:axes[1].text(bar.get_x()+bar.get_width()/2,bar.get_height()+.006,f"{bar.get_height():.6f}",ha="center")
    axes[1].set_ylim(0,.19);axes[1].set_ylabel("KL divergence (nats)")
    axes[1].set_title("Switching the order changes the value")
    fig.tight_layout();save(fig,"kl-divergence")
    fig,axes=plt.subplots(1,2,figsize=(10,4.6))
    for ax,title in zip(axes,["Two 3 x 3 layers","One 5 x 5 layer"]):
        ax.set_aspect("equal")
        for y in range(5):
            for x in range(5):ax.add_patch(Rectangle((x,y),1,1,facecolor="#d8e8e5",edgecolor="white",lw=2))
        ax.add_patch(Rectangle((0,0),5,5,fill=False,edgecolor="#39836a",lw=2))
        ax.set_xlim(-.2,5.2);ax.set_ylim(5.2,-.2);ax.axis("off");ax.set_title(title)
    axes[0].add_patch(Rectangle((1,1),3,3,fill=False,edgecolor="#a24b36",lw=2.5))
    axes[0].text(2.5,5.65,"R = 1 + (3 - 1) + (3 - 1) = 5\nWeights: 18 C²",ha="center",va="top")
    axes[1].text(2.5,5.65,"R = 1 + (5 - 1) = 5\nWeights: 25 C²",ha="center",va="top")
    fig.text(.5,.02,"Stride 1, no dilation; C input / hidden / output channels; biases excluded.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.1,1,1));save(fig,"receptive-field")
    return [p.name for p in sorted(OUT.glob("*.png"))]
if __name__=="__main__":print(json.dumps(make_all()))
