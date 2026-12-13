"""Render plots from the recorded caption experiments."""
from pathlib import Path
import json,textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core import ROOT

def read(path):return json.loads((ROOT/path).read_text(encoding="utf-8"))
def main():
    out=ROOT/"figures";out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"figure.dpi":130,"savefig.dpi":160})
    files=[]
    def save(fig,name):
        fig.savefig(out/name,bbox_inches="tight",facecolor="white");plt.close(fig);files.append(name)
    colors={"S2VT":"#2867a5","Attention":"#d0682c"}
    fig,axes=plt.subplots(1,3,figsize=(14,3.9))
    for label,folder in [("S2VT","s2vt-200-old"),("Attention","s2vt-attention-200-old")]:
        hist=read(f"results/{folder}/history.json");tr=read(f"results/{folder}/training.json")
        x=[r["epoch"] for r in hist]
        for ax,key,title in zip(axes,["train_token_ce","dev_bleu1_old","dev_bleu1_new"],
                                ["Training token cross entropy","Development old BLEU-1","Development new BLEU-1"]):
            ax.plot(x,[r[key] for r in hist],label=label,color=colors[label],linewidth=1.7)
            ax.set_title(title);ax.set_xlabel("Epoch");ax.grid(alpha=.22)
        for ax,key,epoch in [(axes[1],"dev_bleu1_old",tr["best_old_epoch"]),
                             (axes[2],"dev_bleu1_new",tr["best_new_epoch"])]:
            row=hist[epoch-1];ax.scatter([epoch],[row[key]],s=55,color=colors[label],edgecolor="white",zorder=4)
            ax.annotate(str(epoch),(epoch,row[key]),xytext=(4,5),textcoords="offset points",fontsize=9)
    axes[0].set_ylabel("CE per non-PAD token");axes[1].set_ylabel("Mean over 150 videos");axes[2].legend(loc="best")
    fig.tight_layout();save(fig,"01-training-and-selection.png")
    comparison=read("results/comparison.json")
    names=list(comparison["checkpoints"])
    labels=[n.replace("attention","Attn").replace("s2vt","S2VT").replace("-","\n") for n in names]
    fig,ax=plt.subplots(figsize=(10.5,5))
    x=np.arange(len(names));w=.36
    for offset,key,label,color in [(-w/2,"bleu1_old","Old BLEU-1","#2867a5"),(w/2,"bleu1_new","New BLEU-1","#d0682c")]:
        vals=[comparison["checkpoints"][n][key] for n in names]
        bars=ax.bar(x+offset,vals,w,label=label,color=color)
        ax.bar_label(bars,fmt="%.3f",padding=3,fontsize=9)
    ax.set_xticks(x,labels);ax.set_ylim(0,1);ax.set_ylabel("Mean BLEU-1 over 100 test videos")
    ax.set_title("The checkpoint-selection metric changes the comparison")
    ax.grid(axis="y",alpha=.2);ax.legend();fig.tight_layout();save(fig,"02-checkpoint-comparison.png")
    a40=read("results/analysis-40epoch.json");a200=read("results/analysis-200epoch.json")
    constants=a40["constants"];names=list(constants);y=np.arange(len(names))
    fig,ax=plt.subplots(figsize=(10,5.2))
    for offset,key,label,color in [(-.18,"bleu1_old","Old BLEU-1","#2867a5"),(.18,"bleu1_new","New BLEU-1","#d0682c")]:
        vals=[constants[n]["test"][key] for n in names];bars=ax.barh(y+offset,vals,.34,label=label,color=color)
        ax.bar_label(bars,fmt="%.3f",padding=4,fontsize=9)
    ax.set_yticks(y,[textwrap.fill(n,29) for n in names]);ax.invert_yaxis();ax.set_xlim(0,1)
    ax.set_xlabel("Mean BLEU-1 over the same 100 test references")
    ax.set_title("One fixed sentence for every video");ax.legend(loc="lower right");ax.grid(axis="x",alpha=.2)
    fig.tight_layout();save(fig,"03-constant-captions.png")
    entries=[("S2VT\n40-new",a40["models"]["s2vt"]),("Attn\n40-new",a40["models"]["s2vt-attention"]),
             ("S2VT\n200-old",a200["models"]["s2vt-200-old"]),("Attn\n200-old",a200["models"]["s2vt-attention-200-old"])]
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.4));x=np.arange(len(entries))
    for ax,key,title in zip(axes,["bleu1_old","bleu1_new"],["Old BLEU-1","New BLEU-1"]):
        for offset,condition,color in [(-.18,"matched","#2867a5"),(.18,"shuffled","#d0682c")]:
            vals=[v[condition][key] for _,v in entries];bars=ax.bar(x+offset,vals,.34,label=condition,color=color)
            ax.bar_label(bars,fmt="%.3f",padding=3,fontsize=8)
        ax.set_xticks(x,[n for n,_ in entries]);ax.set_ylim(0,1);ax.set_title(title);ax.grid(axis="y",alpha=.2)
        ax.set_ylabel("Mean over 100 test videos")
    axes[0].legend();fig.suptitle("Keep references fixed; give every ID a different video's feature")
    fig.tight_layout();save(fig,"04-matched-and-shuffled.png")
    ids=[("Piano","v7iIZXtpIb8_5_15.avi"),("Dog and ball","WWf0Z6ak3Dg_5_15.avi"),("Rice","UXs3eq68ZjE_250_255.avi")]
    rows={r["id"]:r for r in read("results/s2vt-attention-200-old/test.json")["rows"]}
    chosen=[rows[item] for _,item in ids];maximum=max(float(np.max(r["attention"])) for r in chosen)
    height=max(7,sum(len(r["prediction"].split()) for r in chosen)*.27+2)
    fig,axes=plt.subplots(3,1,figsize=(12,height),layout="constrained")
    for ax,(label,item),r in zip(axes,ids,chosen):
        matrix=np.asarray(r["attention"])
        im=ax.imshow(matrix,aspect="auto",cmap="viridis",vmin=0,vmax=maximum,interpolation="nearest",
                     extent=(-.5,79.5,len(matrix)-.5,-.5))
        ax.set_yticks(range(len(matrix)),r["prediction"].split());ax.set_xticks(range(0,80,10))
        ax.set_title(label+" | "+r["prediction"],loc="left",fontsize=11)
        ax.set_xlabel("Official encoder memory position (0-79)")
    fig.colorbar(im,ax=axes,location="right",shrink=.8,label="Attention weight")
    save(fig,"05-attention-over-video.png")
    decoding=comparison["decoding"];keys=list(decoding);x=np.arange(len(keys))
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.3))
    for offset,key,label,color in [(-.18,"bleu1_old","Old BLEU-1","#2867a5"),(.18,"bleu1_new","New BLEU-1","#d0682c")]:
        bars=axes[0].bar(x+offset,[decoding[n][key] for n in keys],.34,label=label,color=color)
        axes[0].bar_label(bars,fmt="%.3f",padding=3,fontsize=9)
    axes[0].set_ylim(0,1);axes[0].set_ylabel("Mean over 100 test videos");axes[0].legend()
    bars=axes[1].bar(x,[decoding[n]["mean_words"] for n in keys],.6,color="#43886f")
    axes[1].bar_label(bars,fmt="%.2f",padding=3);axes[1].set_ylabel("Mean generated words")
    for ax in axes:
        ax.set_xticks(x,["Greedy","Beam 3\nalpha=0","Beam 3\nalpha=0.7"]);ax.grid(axis="y",alpha=.2)
    fig.suptitle("Same 200-epoch attention checkpoint, different decoding rules")
    fig.tight_layout();save(fig,"06-decoding-comparison.png")
    feature=np.load(ROOT/"example_data/testing_data/feat/v7iIZXtpIb8_5_15.avi.npy")
    fig,ax=plt.subplots(figsize=(11,4.3));im=ax.imshow(feature[:,:128],aspect="auto",interpolation="nearest",cmap="magma")
    ax.set_xlabel("First 128 of 4096 VGG feature dimensions");ax.set_ylabel("Official time position (0-79)")
    ax.set_title("The piano video's supplied feature: no extra normalization")
    fig.colorbar(im,ax=ax,label="Feature value");fig.tight_layout();save(fig,"07-video-features.png")
    toy=read("results/mechanics.json")["attention"]
    fig,axes=plt.subplots(1,3,figsize=(10.7,3.6))
    for ax,vals,title,ticks in [
        (axes[0],toy["weights"],"softmax(0, log 2, log 3)",["v1","v2","v3"]),
        (axes[1],toy["context"],"Weighted context",["dimension 1","dimension 2"]),
        (axes[2],toy["score_gradient"],"d (||context||² / 2) / d score",["e1","e2","e3"])]:
        bars=ax.bar(range(len(vals)),vals,color=["#2867a5" if v>=0 else "#d0682c" for v in vals])
        ax.bar_label(bars,fmt="%.3f",padding=3,fontsize=9);ax.set_xticks(range(len(vals)),ticks)
        ax.set_title(title,fontsize=10);ax.axhline(0,color="#555",linewidth=.7);ax.margins(y=.25);ax.grid(axis="y",alpha=.2)
    fig.tight_layout();save(fig,"08-attention-arithmetic.png")
    (out/"figures.json").write_text(json.dumps({"figures":files,"data":["results/comparison.json","results/analysis-40epoch.json",
                "results/analysis-200epoch.json","results/mechanics.json","results/s2vt-200-old/history.json",
                "results/s2vt-attention-200-old/history.json"]},indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"figures":files}))
    return [out/name for name in files]
if __name__=="__main__":main()
