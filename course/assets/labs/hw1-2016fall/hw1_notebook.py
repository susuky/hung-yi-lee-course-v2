"""Notebook views computed from the selected checkpoint and current inputs."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
import air_quality as aq
ROOT=Path(__file__).resolve().parent
COLORS={"train":"#31688e","validation":"#d27823","heldout":"#38866a"}

def load_model(data,model_id,checkpoint):
    folder=ROOT/"output/models"/model_id
    saved=np.load(folder/"weights.npz")
    kind=str(saved["kind"]);raw=aq.features(data["windows"],kind)
    design,_,_=aq.design(raw,saved["mu"],saved["scale"])
    theta=saved[checkpoint].copy()
    return {"id":model_id,"checkpoint":checkpoint,"kind":kind,"theta":theta,
            "mu":saved["mu"].copy(),"scale":saved["scale"].copy(),"raw":raw,
            "design":design,"prediction":design@theta,
            "names":aq.feature_names(kind),"folder":folder,
            "best_step":int(saved["best_step"]),
            "config":json.loads((folder/"config.json").read_text())}

def split_metrics(data,model):
    return {sp:aq.evaluate(data["y"][data[sp]],model["prediction"][data[sp]])
            for sp in ["train","validation","heldout"]}

def case_values(data,model,row):
    row=int(row);contribution=model["design"][row,1:]*model["theta"][1:]
    target_hour=int(data["target_hour"][row])
    return {"row":row,"month":int(data["month"][row]),"day":target_hour//24+1,
            "hour":target_hour%24,"target":float(data["y"][row]),
            "prediction":float(model["prediction"][row]),
            "last_pm25":float(data["windows"][row,9,-1]),
            "pm25":data["windows"][row,9].copy(),
            "raw":model["raw"][row].copy(),"z":model["design"][row,1:].copy(),
            "bias":float(model["theta"][0]),"contribution":contribution,
            "contribution_sum":float(model["theta"][0]+contribution.sum())}

def finish(fig,path):
    fig.tight_layout();fig.savefig(path,dpi=145,bbox_inches="tight")
    return fig

def plot_case(data,model,row,path):
    c=case_values(data,model,row);fig,ax=plt.subplots(figsize=(8,4))
    ax.plot(range(-9,0),c["pm25"],"o-",label="previous 9 PM2.5")
    ax.scatter([0],[c["target"]],s=85,label="target",color=COLORS["heldout"])
    ax.scatter([0],[c["prediction"]],s=85,label="model",marker="x",color=COLORS["validation"])
    ax.axvline(-.5,color="gray",ls=":")
    ax.set(xlabel="Hours relative to target",ylabel="PM2.5",
           title=f'{model["id"]} / {model["checkpoint"]}; row {row}\n'
                 f'{c["month"]:02d}-{c["day"]:02d} {c["hour"]:02d}:00; target {c["target"]:g}, prediction {c["prediction"]:.4f}')
    ax.legend(loc="best")
    return finish(fig,path)

def plot_contributions(data,model,row,path):
    c=case_values(data,model,row);v=c["contribution"];order=np.argsort(-np.abs(v))
    top=order[:12];rest=order[12:]
    values=np.r_[c["bias"],v[top],v[rest].sum()]
    labels=["bias"]+[model["names"][i] for i in top]+[f"other {len(rest)} features"]
    fig,ax=plt.subplots(figsize=(9,6))
    ax.barh(range(len(values)),values,color=[COLORS["train"] if x>=0 else COLORS["validation"] for x in values])
    ax.set(yticks=range(len(values)),yticklabels=labels,xlabel="Additive contribution",
           title=f'row {row}; sum {values.sum():.6f}; target {c["target"]:g}')
    ax.invert_yaxis();ax.axvline(0,color="gray",lw=.8)
    lo=min(0,float(values.min()));hi=max(0,float(values.max()));span=max(hi-lo,1.)
    ax.set_xlim(lo-.2*span,hi+.2*span)
    for i,x in enumerate(values):ax.text(x,i,f" {x:.3f}" if x>=0 else f"{x:.3f} ",ha="left" if x>=0 else "right",va="center",fontsize=8)
    return finish(fig,path)

def plot_coefficients(model,path):
    w=model["theta"][1:];top=np.argsort(-np.abs(w))[:20]
    fig,ax=plt.subplots(figsize=(9,max(4,len(top)*.25)))
    ax.barh(range(len(top)),w[top],color=[COLORS["train"] if x>=0 else COLORS["validation"] for x in w[top]])
    ax.set(yticks=range(len(top)),yticklabels=[model["names"][i] for i in top],
           xlabel="Prediction change per training standard deviation",
           title=f'{model["id"]} / {model["checkpoint"]}: largest {len(top)} absolute coefficients')
    ax.invert_yaxis();ax.axvline(0,color="gray",lw=.8)
    return finish(fig,path)

def plot_history(model,path):
    h=np.load(model["folder"]/"history.npz")["history"];best=model["best_step"]
    fig,axes=plt.subplots(1,2,figsize=(11,4));start=min(100,len(h)//3)
    for col,sp in [(1,"train"),(2,"validation")]:
        axes[0].plot(h[start:,0],np.sqrt(np.maximum(h[start:,col],0)),label=sp,color=COLORS[sp])
    axes[0].legend();axes[0].set(title=model["id"],xlabel="GD update",ylabel="RMSE")
    width=max(10,len(h)//4);start=max(0,best-width);stop=min(len(h),best+width+1)
    axes[1].plot(h[start:stop,0],np.sqrt(np.maximum(h[start:stop,2],0)),color=COLORS["validation"])
    axes[1].axvline(best,ls="--",color="#734391")
    axes[1].set(title=f"Validation near best update {best}",xlabel="GD update",ylabel="RMSE")
    return finish(fig,path)

def refit_predictions(clip=False):
    windows,ids=aq.read_test(ROOT/"data/test_X.csv");out={}
    for role in ["linear_regression","kaggle_best"]:
        w=np.load(ROOT/"output"/("refit-"+role)/"weights.npz")
        d,_,_=aq.design(aq.features(windows,str(w["kind"])),w["mu"],w["scale"])
        raw=d@w["last"];pred=np.maximum(raw,0) if clip else raw
        out[role]={"raw":raw,"prediction":pred,"negative_count":int((raw<0).sum())}
    return ids,out

def plot_official(values,clip,path):
    a=values["linear_regression"]["prediction"];b=values["kaggle_best"]["prediction"]
    fig,axes=plt.subplots(1,2,figsize=(10,4));lo=min(a.min(),b.min());hi=max(a.max(),b.max())
    axes[0].scatter(a,b,s=17,alpha=.6);axes[0].plot([lo,hi],[lo,hi],"--",color="gray")
    axes[0].set(xlabel="linear_regression",ylabel="kaggle_best",title=f"{len(a)} official IDs; clip = {clip}")
    axes[1].hist(b-a,bins=25,edgecolor="white");axes[1].set(xlabel="best minus linear",ylabel="Count",title="Difference between two predictions")
    return finish(fig,path)

def monthly_metrics(data,model):
    rows=[]
    for month in range(1,13):
        ix=np.flatnonzero(data["month"]==month)
        rows.append({"month":month,**aq.evaluate(data["y"][ix],model["prediction"][ix]),
                     "negative_targets":int((data["y"][ix]<0).sum())})
    return rows
