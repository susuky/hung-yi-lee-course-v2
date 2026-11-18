"""Figures for the executed MultiBERT lab. Every value comes from saved outputs."""
from pathlib import Path
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/multilingual-bert-2020"
ASSETS = ROOT / "assets/experiments/multilingual-bert-2020"
COLORS = ["#176B9A", "#D87521", "#24815A", "#864B9A"]
LANGS = ["en", "de", "zh"]
LABELS = ["English", "German", "Traditional Chinese"]


def save(fig, name):
    fig.savefig(ASSETS / name, dpi=150, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def render(result=None, cache=None):
    ASSETS.mkdir(parents=True, exist_ok=True)
    if result is None:
        result = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    if cache is None:
        cache = torch.load(OUT / "features.pt", weights_only=True)
    plt.rcParams.update({"font.family": ["Microsoft JhengHei", "DejaVu Sans"],
                         "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.titlepad": 14})
    a = result["arithmetic"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    matrix = np.array(a["slide_matrix"])
    im = axs[0].imshow(matrix, vmin=0, vmax=1, cmap="Blues")
    words = ["year", "month", "and", "village", "man", "big", "he"]
    axs[0].set_xticks(range(7), ["年","月","和","村","人","大","他"])
    axs[0].set_yticks(range(7), words)
    for i in range(7):
        for j in range(7):
            axs[0].text(j, i, f"{matrix[i,j]:.1f}", ha="center", va="center",
                        color="white" if matrix[i,j] > .65 else "#152A38", fontsize=10)
    axs[0].set_title("Course matrix: cosine similarity")
    fig.colorbar(im, ax=axs[0], shrink=.8)
    ranks = np.array(a["ranks"]); rr = 1 / ranks
    axs[1].bar(words, rr, color=[COLORS[0] if x == 1 else COLORS[1] for x in ranks])
    axs[1].axhline(a["mrr"], color="#242424", ls="--", label="MRR = 15/28 = 0.5357")
    for i, r in enumerate(ranks):
        axs[1].text(i, rr[i] + (.075 if r == 2 else .035), f"rank {r}", ha="center", fontsize=9)
    axs[1].set_ylim(0, 1.15); axs[1].set_ylabel("Reciprocal rank")
    axs[1].set_title("Only 2 of 7 correct words rank first")
    axs[1].tick_params(axis="x", rotation=25); axs[1].legend(loc="upper right", fontsize=9)
    save(fig, "01-mrr-matrix.png")

    fig, ax = plt.subplots(figsize=(8.6, 4.4), constrained_layout=True)
    x = np.arange(3)
    for off, vals, label, color in [(-.18,a["sampling_original"],"Original proportion",COLORS[0]),
                                   (.18,a["sampling_smoothed"],"Renormalized p^0.7",COLORS[1])]:
        b = ax.bar(x+off, np.array(vals)*100, .34, label=label, color=color)
        ax.bar_label(b, fmt="%.2f%%", padding=4, fontsize=10)
    ax.set_xticks(x, ["High resource","Middle resource","Low resource"])
    ax.set_ylim(0, 100); ax.set_ylabel("Sample probability (%)")
    ax.set_title("A 90% / 9% / 1% corpus after language smoothing")
    ax.legend(); save(fig, "02-language-sampling.png")

    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.7), constrained_layout=True)
    for i,l in enumerate(["0","6","12"]):
        h = result["pos"][l]["history"]
        axs[0].plot([x["update"] for x in h], [x["train_ce"] for x in h],
                    label=f"Layer {l}", color=COLORS[i], marker="o", ms=3)
    axs[0].set(xlabel="AdamW update", ylabel="English train cross-entropy",
               title="13,073-parameter POS heads; frozen BERT")
    axs[0].legend()
    x = np.arange(3)
    for j,lang in enumerate(LANGS):
        vals=[100*result["pos"][l]["test"][lang]["accuracy"] for l in ["0","6","12"]]
        b=axs[1].bar(x+(j-1)*.25,vals,.23,color=COLORS[j],label=LABELS[j])
        axs[1].bar_label(b,fmt="%.1f",fontsize=9,padding=3)
    axs[1].set_xticks(x, ["Layer 0","Layer 6","Layer 12"])
    axs[1].set_ylim(0,108); axs[1].set_ylabel("Test token accuracy (%)")
    axs[1].set_title("All three heads learn from the same 240 English sentences")
    axs[1].legend(fontsize=9,loc="upper center",bbox_to_anchor=(.5,-.13),ncol=3)
    save(fig,"03-pos-learning.png")

    fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.1), constrained_layout=True)
    for ax,l in zip(axs,["0","6","12"]):
        for lang,color,marker in [("de",COLORS[0],"o"),("zh",COLORS[1],"s")]:
            rows=result["pos"][l]["shift"][lang]
            ax.plot([x["alpha"] for x in rows],[100*x["accuracy"] for x in rows],
                    color=color,marker=marker,label={"de":"German","zh":"Traditional Chinese"}[lang])
        ax.axvline(0,color="#777777",ls=":",lw=1)
        ax.axvline(1,color="#777777",ls="--",lw=1)
        ax.set(title=f"Layer {l}",xlabel="alpha",ylim=(25,95))
        ax.set_xticks([-1,0,.5,1,2]);ax.grid(axis="y",alpha=.2)
    axs[0].set_ylabel("Test token accuracy (%)")
    axs[1].legend(fontsize=9)
    fig.suptitle("Target feature + alpha × (English mean − target mean)",fontsize=14)
    save(fig,"04-pos-mean-shift.png")

    fig, ax = plt.subplots(figsize=(10.4,4.6),constrained_layout=True)
    x=np.arange(3)
    modes=[("raw","Raw: linear",COLORS[0]),("centered","Centered: linear",COLORS[1]),
           ("mlp","Centered: 32-unit ReLU",COLORS[2])]
    for j,(mode,label,color) in enumerate(modes):
        vals=[100*(result["language_mlp"][l]["test"]["accuracy"] if mode=="mlp"
                   else result["language"][l][mode]["test"]["accuracy"]) for l in ["0","6","12"]]
        b=ax.bar(x+(j-1)*.25,vals,.23,color=color,label=label)
        ax.bar_label(b,fmt="%.1f",fontsize=10,padding=3,bbox={"facecolor":"white","edgecolor":"none","pad":.7})
    ax.axhline(100/3,color="#555555",ls=":",label="Balanced chance = 33.3%")
    ax.set_xticks(x,["Layer 0","Layer 6","Layer 12"])
    ax.set(ylim=(0,112),ylabel="Language ID accuracy (%)",title="240 test sentences; same centered inputs for both probes")
    ax.legend(loc="center left",bbox_to_anchor=(1,0.5),fontsize=10)
    save(fig,"05-language-probes.png")

    fig, axs=plt.subplots(1,2,figsize=(12,4.6),constrained_layout=True)
    layers=[0,6,8,12]
    for j,(route,label) in enumerate([("raw","Raw cosine"),("centered","Centered cosine"),("paired_ridge","Paired ridge")]):
        for ax,metric in zip(axs,["top1","mrr"]):
            ax.plot(layers,[result["retrieval"][str(l)][route][metric] for l in layers],
                    marker=["o","s","^"][j],color=COLORS[j],label=label)
    for ax,title in zip(axs,["Top-1 retrieval accuracy","Mean reciprocal rank"]):
        ax.set(title=title,xlabel="Encoder layer",ylim=(0,1.03))
        ax.set_xticks(layers);ax.grid(axis="y",alpha=.2)
    axs[0].set_ylabel("Score over 128 test pairs");axs[1].legend(loc="lower right")
    fig.suptitle("German → English: 128 calibration pairs, disjoint 128 test pairs",fontsize=14)
    save(fig,"06-sentence-retrieval.png")

    retrieval=torch.load(OUT/"retrieval-projections.pt",weights_only=True)[8]
    fig,axs=plt.subplots(1,3,figsize=(13,4.6),constrained_layout=True)
    for ax,route,title in zip(axs,["raw","centered","paired_ridge"],["Raw cosine","Centered cosine","Paired ridge"]):
        scores=retrieval[route+"_scores"][:16,:16].numpy()
        im=ax.imshow(scores,vmin=-1,vmax=1,cmap="RdBu_r")
        ax.set(title=title,xlabel="English candidate index")
        ax.set_xticks([0,5,10,15]);ax.set_yticks([0,5,10,15])
    axs[0].set_ylabel("German query index")
    fig.colorbar(im,ax=axs,label="Cosine similarity",shrink=.75)
    fig.suptitle("Layer 8: first 16 × 16 cells of the same 128 × 128 test matrix",fontsize=13)
    save(fig,"07-retrieval-matrices.png")

    tags=["ADJ","ADP","ADV","AUX","CCONJ","DET","INTJ","NOUN","NUM","PART","PRON","PROPN","PUNCT","SCONJ","SYM","VERB","X"]
    fig,axs=plt.subplots(1,2,figsize=(13,6.2),constrained_layout=True)
    rows=[result["pos"]["6"]["test"]["zh"],
          next(z for z in result["pos"]["6"]["shift"]["zh"] if z["alpha"]==1)]
    for ax,stats,title in zip(axs,rows,[f"Raw: {rows[0]['correct']} / {rows[0]['total']} correct",f"Shift alpha=1: {rows[1]['correct']} / {rows[1]['total']} correct"]):
        counts=np.array(stats["confusion"])
        denom=counts.sum(1,keepdims=True)
        rates=np.divide(counts,denom,out=np.zeros_like(counts,dtype=float),where=denom!=0)
        im=ax.imshow(rates,vmin=0,vmax=1,cmap="Blues")
        for i,j in zip(*np.where(counts>=10)):
            ax.text(j,i,str(counts[i,j]),ha="center",va="center",fontsize=7,
                    color="white" if rates[i,j]>.55 else "#123345")
        ax.set_xticks(range(17),tags,rotation=60,ha="right",fontsize=8)
        ax.set_yticks(range(17),tags,fontsize=8);ax.set_title(title)
        ax.set_xlabel("Predicted tag")
    axs[0].set_ylabel("Gold tag")
    fig.colorbar(im,ax=axs,label="Share within each gold tag",shrink=.75)
    fig.suptitle("Traditional Chinese, layer 6: cell text shows counts ≥ 10",fontsize=14)
    save(fig,"08-chinese-confusions.png")

    train=[cache["ud"][lang]["train"]["sentence_features"][6][:120].double() for lang in LANGS]
    test=[cache["ud"][lang]["test"]["sentence_features"][6].double() for lang in LANGS]
    x=torch.cat(train);overall=x.mean(0)
    _,sv,vh=torch.linalg.svd(x-overall,full_matrices=False)
    basis=vh[:2].T
    raw=[(a-overall)@basis for a in test]
    centered=[(a-train[i].mean(0))@basis for i,a in enumerate(test)]
    allxy=torch.cat(raw+centered);lo=allxy.min(0).values;hi=allxy.max(0).values
    pad=(hi-lo)*.08
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.8),constrained_layout=True)
    for ax,sets,title in zip(axs,[raw,centered],["Raw sentence vectors","Subtract own training-language mean"]):
        for i,pts in enumerate(sets):
            xy=pts.numpy()
            ax.scatter(xy[:,0],xy[:,1],s=14,alpha=.65,color=COLORS[i],label=LABELS[i],marker=["o","s","^"][i])
        ax.set(title=title,xlabel="PC1 (fixed training basis)",ylabel="PC2",
               xlim=(float(lo[0]-pad[0]),float(hi[0]+pad[0])),ylim=(float(lo[1]-pad[1]),float(hi[1]+pad[1])))
        ax.axhline(0,color="#888888",lw=.5);ax.axvline(0,color="#888888",lw=.5)
    axs[1].legend(fontsize=9)
    save(fig,"09-language-centers.png")
    info={"layer":6,"pca_fit":"360 balanced raw training sentence vectors; same basis for both panels",
          "pca_variance_ratio":(sv[:2].square()/sv.square().sum()).tolist(),
          "raw_test":[a.tolist() for a in raw],"centered_test":[a.tolist() for a in centered]}
    (OUT/"pca-figure-data.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
    from PIL import Image
    manifest=[{"path":p.relative_to(ROOT).as_posix(),"width":Image.open(p).width,"height":Image.open(p).height}
              for p in sorted(ASSETS.glob("*.png"))]
    (OUT/"figures.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"paths":[x["path"] for x in manifest]}),flush=True)
    return manifest


if __name__=="__main__":
    render()
