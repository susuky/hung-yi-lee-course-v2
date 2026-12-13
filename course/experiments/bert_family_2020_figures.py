"""Plots generated from the saved BERT-family experiment."""
import json, math
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bert_family_2020 as lab

FIG=lab.ROOT/"assets/experiments/bert-family-2020"
COLOR=["#286da8","#d58028","#29806f"]
def save(fig,name):
    FIG.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/name,dpi=145,bbox_inches="tight")
    plt.close(fig)
def matrix(ax,arr,title,labels=None,lo=0,hi=1,cmap="Blues"):
    arr=np.asarray(arr)
    im=ax.imshow(arr,vmin=lo,vmax=hi,cmap=cmap)
    ax.set_title(title);ax.set_xlabel("Key position");ax.set_ylabel("Query position")
    labels=list(range(1,len(arr)+1)) if labels is None else labels
    ax.set_xticks(range(arr.shape[1]),labels);ax.set_yticks(range(len(arr)),labels)
    for i in range(len(arr)):
        for j in range(arr.shape[1]):
            value=arr[i,j]
            ax.text(j,i,f"{value:g}",ha="center",va="center",fontsize=9,
                    color="white" if value>.6*hi and lo==0 else "#111")
    return im
def make_all():
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                         "figure.facecolor":"white"})
    m=json.loads((lab.OUT/"mechanisms.json").read_text())
    pre=json.loads((lab.OUT/"pretraining.json").read_text())
    history=json.loads((lab.OUT/"training-history.json").read_text())
    probes=json.loads((lab.OUT/"probes.json").read_text())
    a=m["attention"];span=m["span"]
    fig,axs=plt.subplots(2,3,figsize=(14,9),layout="constrained")
    entries=[("bidirectional","Bidirectional"),("causal","Left-to-right"),("unilm_prefix","UniLM: source 1–3, target 4–6"),
             ("permutation_content","Permutation content: include self"),("permutation_query","Permutation query: exclude self")]
    for ax,(key,title) in zip(axs.flat,entries):matrix(ax,a[key],title)
    axs.flat[5].axis("off")
    axs.flat[5].text(.02,.9,"Factorization order: 4 → 2 → 3 → 1\n\nToken positions stay 1, 2, 3, 4.\n\nBlue cell = readable key.\n\nThe query stream carries position,\nwhile the content stream carries tokens.",va="top",linespacing=1.7)
    save(fig,"01-attention-masks.png")
    fig,axs=plt.subplots(1,3,figsize=(16,5),layout="constrained")
    corr=a["two_layers_correct"]["jacobian"];bad=a["two_layers_bad_bidirectional_content"]["jacobian"]
    limit=max(np.asarray(bad).max(),np.asarray(corr).max())
    matrix(axs[0],corr,"Two layers: correct content mask",hi=limit)
    matrix(axs[1],bad,"Two layers: bidirectional content leaks",hi=limit)
    axs[0].set_xlabel("Input token");axs[1].set_xlabel("Input token")
    axs[0].set_ylabel("Output query derivative");axs[1].set_ylabel("Output query derivative")
    vals=[a["new_york"]["both_masked_product"],a["new_york"]["autoregressive_product"]]
    axs[2].bar(["Independent\nmasked outputs","Autoregressive\nconditional outputs"],vals,color=COLOR[:2])
    axs[2].set_ylim(0,.55);axs[2].set_ylabel("Probability of the selected pair")
    axs[2].set_title("Same marginals; different joint probability")
    for i,v in enumerate(vals):axs[2].text(i,v+.015,f"{v:.2f}",ha="center")
    save(fig,"02-two-stream-and-joint.png")
    fig,axs=plt.subplots(1,3,figsize=(16,4.7),layout="constrained")
    probs=span["renormalized_lengths"]
    axs[0].bar(range(1,11),probs,color=COLOR[0]);axs[0].set_xticks(range(1,11))
    axs[0].set_xlabel("Span length");axs[0].set_ylabel("Probability")
    axs[0].set_title(f"Geometric p=.2, lengths 1–10\nmean={span['expected_length']:.4f}")
    vals=span["left_gradient"]+span["right_gradient"]
    axs[1].bar(["left 1","left 2","right 1","right 2"],vals,color=[COLOR[0]]*2+[COLOR[1]]*2)
    axs[1].axhline(0,color="#333",lw=.8);axs[1].set_ylabel("d loss / d boundary component")
    axs[1].set_title("Linear SBO head: boundary gradients")
    vals=[span["loss"],span["after_loss"]]
    axs[2].bar(["Before","After one step"],vals,color=COLOR[:2])
    axs[2].set_ylim(0,max(vals)*1.25);axs[2].set_ylabel("Mean cross entropy")
    axs[2].set_title("Update boundaries, positions and head")
    for i,v in enumerate(vals):axs[2].text(i,v+.02,f"{v:.6f}",ha="center")
    save(fig,"03-spans-and-boundary.png")
    s=m["seq2seq"]
    rows=[("Original",s["original"]),("MASS encoder",s["mass_encoder"]),
          ("MASS decoder input",s["mass_decoder_full"]),("MASS scored targets",s["mass_target_full"]),
          ("BART encoder",s["bart_encoder"]),("BART decoder input",s["bart_decoder"]),
          ("BART scored targets",s["bart_target"])]
    fig,ax=plt.subplots(figsize=(13,6))
    ax.set_xlim(-2.5,6);ax.set_ylim(-.7,7);ax.axis("off")
    for i,(label,values) in enumerate(rows):
        y=6-i
        ax.text(-.7,y,label,ha="right",va="center")
        for j,v in enumerate(values):
            color="#d8e8f5" if v not in ["MASK",None] else ("#f7dcb8" if v=="MASK" else "#f3f3f3")
            ax.add_patch(plt.Rectangle((j-.4,y-.3),.8,.6,facecolor=color,edgecolor="#8a9aa5"))
            ax.text(j,y,"—" if v is None else v,ha="center",va="center",fontsize=12)
    ax.set_title("Six positions: what enters the model, and what contributes a target",pad=15)
    save(fig,"04-sequence-targets.png")
    steps=[r["step"] for r in history]
    fig,axs=plt.subplots(2,2,figsize=(13,9),layout="constrained")
    for kind,c in [("mlm",COLOR[0]),("generator",COLOR[1])]:
        axs[0,0].plot(steps,[r[kind]["nll"] for r in history],label=kind,color=c)
        axs[0,1].plot(steps,[100*r[kind]["known_accuracy"] for r in history],label=kind,color=c)
    axs[0,0].set_title("Fixed dev mask plan");axs[0,0].set_ylabel("Selected-token mean NLL")
    axs[0,1].set_ylabel("Known selected-token accuracy (%)");axs[0,1].set_title("UNK targets excluded in this panel")
    axs[0,0].legend();axs[0,1].legend()
    axs[1,0].plot(steps,[r["rtd"]["bce"] for r in history],color=COLOR[2]);axs[1,0].set_ylabel("Content-token mean BCE")
    axs[1,0].set_title("RTD: same fixed unigram replacements at every checkpoint")
    axs[1,1].plot(steps,[100*r["rtd"]["balanced_accuracy"] for r in history],color=COLOR[2],label="balanced accuracy")
    axs[1,1].plot(steps,[100*r["rtd"]["changed_recall"] for r in history],color=COLOR[1],label="changed-token recall")
    axs[1,1].set_ylabel("Percent");axs[1,1].legend();axs[1,1].set_ylim(0,100)
    for ax in axs.flat:ax.set_xlabel("Parameter updates");ax.grid(alpha=.2)
    save(fig,"05-pretraining-curves.png")
    r=m["rtd"];shared=m["shared"]
    fig,axs=plt.subplots(1,3,figsize=(16,5),layout="constrained")
    pos=np.arange(5)
    axs[0].bar(pos,r["real_probability"],color=[COLOR[0] if y else COLOR[1] for y in r["real_label"]])
    axs[0].set_xticks(pos,r["corrupt"]);axs[0].set_ylim(0,1)
    axs[0].set_ylabel("P(original)");axs[0].set_title("Sampled 'meal' equals the original")
    axs[1].bar(pos-.18,r["gradient"],width=.36,label="correct label",color=COLOR[0])
    axs[1].bar(pos+.18,r["wrong_selected_as_fake_gradient"],width=.36,label="wrong: selected = fake",color=COLOR[1])
    axs[1].set_xticks(pos,r["corrupt"]);axs[1].axhline(0,color="#333",lw=.8)
    axs[1].set_ylabel("Logit gradient");axs[1].set_title("The last position changes direction");axs[1].legend(fontsize=9)
    vals=[shared["shared_generator_norm"],shared["shared_discriminator_norm"],shared["shared_combined_norm"]]
    axs[2].bar(["G","D","G + 5D"],vals,color=COLOR);axs[2].set_yscale("log")
    axs[2].set_ylabel("Shared token-embedding gradient norm")
    axs[2].set_title("Actual initial batch: shared parameters")
    for i,v in enumerate(vals):axs[2].text(i,v*1.05,f"{v:.5f}",ha="center",fontsize=9)
    save(fig,"06-rtd-and-shared-gradient.png")
    routes=["initial","mlm","rtd"]
    fig,axs=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for offset,(split,label) in enumerate([("train","128 labeled train sentences"),("dev","256 dev sentences"),("test","256 test sentences")]):
        vals=[100*probes[r]["scores"][split]["accuracy"] for r in routes]
        axs[0].bar(np.arange(3)+(offset-1)*.24,vals,width=.24,label=label,color=COLOR[offset])
    axs[0].set_xticks(range(3),["Initial","MLM","RTD"]);axs[0].set_ylim(0,100)
    axs[0].set_ylabel("POS accuracy (%)");axs[0].set_title("Same 561-parameter probe, 400 updates");axs[0].legend(fontsize=9)
    final=pre["final_test"]["rtd"]
    categories=["Original baseline","RTD accuracy","Balanced accuracy","Changed recall"]
    vals=[100*final["all_original_accuracy"],100*final["accuracy"],100*final["balanced_accuracy"],100*final["changed_recall"]]
    axs[1].bar(range(4),vals,color=["#b8c0c8",COLOR[2],COLOR[0],COLOR[1]])
    axs[1].set_xticks(range(4),categories,rotation=20,ha="right");axs[1].set_ylim(0,110);axs[1].set_ylabel("Percent")
    axs[1].set_title("Fixed test corruption: inspect both classes")
    for i,v in enumerate(vals):axs[1].text(i,v+2,f"{v:.2f}",ha="center")
    save(fig,"07-frozen-probes-and-rtd.png")
    fig,axs=plt.subplots(1,3,figsize=(19,6),layout="constrained")
    cms=[np.asarray(probes[r]["scores"]["test"]["confusion"]) for r in routes]
    maxv=max(cm.max() for cm in cms)
    for ax,route,cm in zip(axs,routes,cms):
        im=ax.imshow(cm,vmin=0,vmax=maxv,cmap="Blues")
        ax.set_xticks(range(17),lab.TAGS,rotation=90,fontsize=8)
        ax.set_yticks(range(17),lab.TAGS,fontsize=8)
        ax.set_xlabel("Predicted POS");ax.set_ylabel("Gold POS")
        info=probes[route]["scores"]["test"]
        ax.set_title(f"{route}: {info['correct']}/{info['count']}")
        for i in range(17):
            for j in range(17):
                if cm[i,j]:ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=6,
                                  color="white" if cm[i,j]>.55*maxv else "#111")
    fig.colorbar(im,ax=axs,shrink=.7,label="Token count (same scale)")
    save(fig,"08-pos-confusion.png")
    names=[f"{i:02d}-" for i in range(1,9)]
    files=[p.relative_to(lab.ROOT).as_posix() for p in sorted(FIG.glob("*.png"))]
    lab.dump(lab.OUT/"figures.json",files)
    return files

if __name__=="__main__":print(make_all())
