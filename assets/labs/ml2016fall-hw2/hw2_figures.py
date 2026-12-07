"""Figures derived from the current experiment output."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, FuncFormatter, NullLocator
from spam_model import read_train,load_model,predict_values,preprocess_apply,metrics
BLUE="#2864a3";ORANGE="#d76d35";GREEN="#328c78";INK="#1b293b"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"figure.facecolor":"white","axes.titleweight":"bold"})

def _save(fig,path):
    fig.canvas.draw()
    fig.savefig(path,dpi=150,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    return str(path)

def make_figures(data_dir,training_dir,out_dir,examples):
    data_dir=Path(data_dir);training_dir=Path(training_dir);out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    R=json.loads((training_dir/"results.json").read_text())
    ids,X,y=read_train(data_dir/"spam_train.csv")
    split=np.genfromtxt(training_dir/"split.csv",delimiter=",",names=True,dtype=None,encoding="utf-8")
    tr=np.flatnonzero(split["split"]=="train");va=np.flatnonzero(split["split"]=="validation")
    names=json.loads((data_dir.parent/"feature-names.json").read_text())
    selected={m:R["selected"][m]["selected_configuration"]["id"] for m in ["logistic","gnb"]}
    models={m:load_model(training_dir/cid/"model.npz") for m,cid in selected.items()}
    values={m:predict_values(model,X[va]) for m,model in models.items()}
    paths=[]
    fig,axes=plt.subplots(2,3,figsize=(11,6),layout="constrained")
    for col,j in enumerate([15,51,56]):
        raw=X[tr,j];a,b=axes[:,col]
        a.hist(raw,bins=40,color=BLUE);a.set(title=names[j],ylabel="Training rows",xlabel="Original feature")
        b.hist(np.log1p(raw),bins=40,color=GREEN);b.set(xlabel="log(1 + feature)",ylabel="Training rows")
    fig.suptitle(f"Feature scales | {len(tr):,} training rows",fontsize=14)
    paths.append(_save(fig,out/"01-feature-scales.png"))
    v=examples["logistic"];before=v["before"];after=v["after"]
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    i=np.arange(len(v["y"]));axes[0].bar(i-.16,before["probabilities"],.32,label="Before",color=BLUE)
    axes[0].bar(i+.16,after["probabilities"],.32,label="After",color=ORANGE)
    axes[0].scatter(i,v["y"],marker="x",color=INK,s=70,label="Label")
    axes[0].set(ylim=(-.08,1.12),xticks=i,xlabel="Example index",ylabel="P(spam)")
    axes[0].legend(ncol=3,fontsize=8,loc="lower left",bbox_to_anchor=(0,1.0))
    gs=[*before["weight_gradient"],before["bias_gradient"]]
    axes[1].bar(["w0","w1","b"],gs,color=[BLUE,BLUE,ORANGE]);axes[1].axhline(0,color=INK,lw=.8)
    axes[1].set(title=f"Objective: {before['objective']:.5f} → {after['objective']:.5f}",ylabel="Gradient",xlabel=f"Update uses learning rate {v['eta']:g}")
    fig.suptitle("One full-batch logistic update",fontsize=14)
    paths.append(_save(fig,out/"02-logistic-update.png"))
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for row in R["models"]:
        if row["config"]["method"]!="logistic":continue
        with np.load(training_dir/row["id"]/"trace.npz") as a:h=a["train_history"]
        lab=row["id"].replace("logistic-","")
        axes[0].plot(h[:,0],h[:,1],label=lab)
        vh=json.loads((training_dir/row["id"]/"validation-history.json").read_text())
        axes[1].plot([a["step"] for a in vh],[a["accuracy"] for a in vh],label=lab)
    axes[0].set(xlabel="Full-batch update",ylabel="Training mean BCE")
    axes[1].set(xlabel="Full-batch update",ylabel="Validation accuracy")
    axes[0].legend(fontsize=8);axes[1].legend(fontsize=8)
    fig.suptitle("Same split and update budget",fontsize=14)
    paths.append(_save(fig,out/"03-training-curves.png"))
    v=examples["gaussian_nb"];scores=np.asarray(v["query_values"]["class_log_scores"]);p=np.asarray(v["query_values"]["probabilities"])
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    ix=np.arange(len(p));axes[0].bar(ix-.17,scores[:,0],.34,label="Class 0",color=BLUE)
    axes[0].bar(ix+.17,scores[:,1],.34,label="Class 1",color=ORANGE)
    axes[0].set(xticks=ix,xlabel="Query",ylabel="log prior + summed log likelihood");axes[0].legend()
    axes[1].bar(ix,p,color=GREEN);axes[1].axhline(.5,color=INK,ls="--",label="Threshold = 0.5")
    for j,q in enumerate(p):axes[1].text(j,q+.025,f"{q:.4f}",ha="center")
    axes[1].set(ylim=(0,1.08),xticks=ix,xlabel="Query",ylabel="P(class 1)");axes[1].legend()
    fig.suptitle("Gaussian Naive Bayes: scores to probabilities",fontsize=14)
    paths.append(_save(fig,out/"04-naive-bayes-scores.png"))
    rows=R["models"];labels=[q["id"].replace("logistic-","LR ").replace("gnb-","NB ") for q in rows]
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    colors=[BLUE if q["config"]["method"]=="logistic" else ORANGE for q in rows]
    acc=[q["validation"]["accuracy"] for q in rows];ce=[q["validation"]["mean_bce"] for q in rows]
    axes[0].barh(labels,acc,color=colors);axes[0].set(xlim=(0,1.12),xlabel="Validation accuracy")
    axes[1].barh(labels,ce,color=colors);axes[1].set_xscale("log");axes[1].set(xlabel="Validation BCE (log scale)")
    axes[1].xaxis.set_major_locator(LogLocator(base=10,subs=(1,2,5)))
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda x,pos: f"{x:g}"))
    axes[1].xaxis.set_minor_locator(NullLocator())
    for i,a in enumerate(acc):axes[0].text(a+.012,i,f"{100*a:.2f}%",va="center")
    for ax in axes:ax.invert_yaxis()
    fig.suptitle(f"All configurations | {len(va):,} validation rows",fontsize=14)
    paths.append(_save(fig,out/"05-model-comparison.png"))
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for ax,method in zip(axes,["logistic","gnb"]):
        m=metrics(y[va],values[method]["logits"]);C=np.array([[m["tn"],m["fp"]],[m["fn"],m["tp"]]])
        ax.imshow(C,cmap="Blues",vmin=0,vmax=max(np.bincount(y[va])))
        for (i,j),q in np.ndenumerate(C):ax.text(j,i,str(q),ha="center",va="center",fontsize=18,color="white" if q>C.max()/2 else INK)
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Predict 0","Predict 1"],yticklabels=["Actual 0","Actual 1"],title=f"{method} | {100*m['accuracy']:.2f}%")
    fig.suptitle("Threshold = 0.5 | rows are actual classes",fontsize=14)
    paths.append(_save(fig,out/"06-confusion-matrices.png"))
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    qs=np.linspace(.05,.95,19)
    for ax,method in zip(axes,["logistic","gnb"]):
        rows=[metrics(y[va],values[method]["logits"],q) for q in qs]
        ax.plot(qs,[r["fp"] for r in rows],"o-",color=ORANGE,label="False positives")
        ax.plot(qs,[r["fn"] for r in rows],"s-",color=BLUE,label="False negatives")
        ax.axvline(.5,color=INK,ls="--",lw=.8)
        ax.set(xlabel="Probability threshold",ylabel="Validation errors",title=method);ax.legend()
    fig.suptitle("Changing the decision threshold",fontsize=14)
    paths.append(_save(fig,out/"07-threshold-errors.png"))
    model=models["logistic"];w=model["w"];order=np.argsort(w);idx=np.r_[order[:6],order[-6:]]
    labs=[names[j].replace("word_freq_","word: ").replace("char_freq_","char: ").replace("capital_run_length_","capital: ") for j in idx]
    fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
    ax.barh(labs,w[idx],color=[BLUE if q<0 else ORANGE for q in w[idx]]);ax.axvline(0,color=INK,lw=.8)
    ax.set(xlabel="Coefficient per training-standard-deviation in transformed feature",title="Selected logistic coefficients");ax.invert_yaxis()
    paths.append(_save(fig,out/"08-logistic-coefficients.png"))
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    p=values["logistic"]["probabilities"]
    for ax,kind in zip(axes,["False positive","False negative"]):
        candidates=np.flatnonzero(((p>=.5)&(y[va]==0)) if kind=="False positive" else ((p<.5)&(y[va]==1)))
        if len(candidates)==0:
            ax.text(.5,.5,f"No {kind.lower()} at threshold 0.5",ha="center",va="center",transform=ax.transAxes);ax.set_axis_off();continue
        j=candidates[np.argmax(p[candidates]) if kind=="False positive" else np.argmin(p[candidates])]
        raw=X[va[j]];Z=preprocess_apply(raw[None,:],model)[0];contrib=Z*w
        order=np.argsort(np.abs(contrib))[::-1];chosen=order[:6]
        bar=np.r_[contrib[chosen],contrib[order[6:]].sum(),model["b"]]
        labs=[names[i].replace("word_freq_","word: ").replace("char_freq_","char: ").replace("capital_run_length_","capital: ") for i in chosen]+["Other features","Bias"]
        ax.barh(labs,bar,color=[ORANGE if q>=0 else BLUE for q in bar]);ax.axvline(0,color=INK,lw=.8);ax.invert_yaxis()
        ax.set(xlabel="Contribution to spam logit",title=f"{kind} | ID {ids[va[j]]}\np={p[j]:.6f}, logit={bar.sum():.4f}")
    fig.suptitle("Reading two validation errors from their feature contributions",fontsize=13)
    paths.append(_save(fig,out/"09-error-contributions.png"))
    return paths

if __name__=="__main__":
    H=Path(__file__).resolve().parent
    e=json.loads((H/"results.json").read_text())
    p=make_figures(H/"data",H/"training",H/"figures",e)
    print(json.dumps(p,indent=2))
