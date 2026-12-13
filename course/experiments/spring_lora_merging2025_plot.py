"""Charts for the executed 2025 HW9 examples."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/"assets/experiments/merging-spring2025"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,"axes.titlesize":13,
                     "axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white"})

def save(fig,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=150,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    return str(path)

def matrix(ax,data,title,limit=None):
    a=np.asarray(data,dtype=float)
    vmax=limit if limit is not None else max(float(np.max(np.abs(a))),1e-8)
    ax.imshow(a,cmap="RdBu_r",vmin=-vmax,vmax=vmax,aspect="equal")
    ax.set_title(title,pad=12)
    ax.set_xticks(range(a.shape[1]),[f"x{j+1}" for j in range(a.shape[1])])
    ax.set_yticks(range(a.shape[0]),[f"y{i+1}" for i in range(a.shape[0])])
    for (i,j),value in np.ndenumerate(a):
        ax.text(j,i,"0" if value == 0 else f"{value:.4g}",ha="center",va="center",fontsize=18,
                color="white" if abs(value)>vmax*0.65 else "#111827")
    return ax

def plot_factor(data,out=DEFAULT):
    fig,axs=plt.subplots(1,3,figsize=(12,3.7),layout="constrained")
    arrays=[data["weighted_delta"],data["factor_merge_delta"],data["cross_terms"]]
    limit=max(1e-8,max(np.abs(np.asarray(a)).max() for a in arrays))
    for ax,a,title in zip(axs,arrays,["Weighted source BA","Merged B times merged A","Cross terms"]):
        matrix(ax,a,title,limit)
    fig.suptitle(f'Weights = {tuple(data["weights"])}; source scale = {tuple(data["source_scale"])}',fontsize=16)
    return save(fig,Path(out)/"factor-cross-terms.png")

def plot_gauge(data,out=DEFAULT):
    fig,axs=plt.subplots(1,3,figsize=(12,3.7),layout="constrained")
    arrays=[data["factor_merge_delta"],data["gauge_flip_merge_delta"]]
    limit=max(1e-8,max(np.abs(np.asarray(a)).max() for a in arrays))
    matrix(axs[0],arrays[0],"Original factor signs",limit)
    matrix(axs[1],arrays[1],"ARC: flip both A and B",limit)
    x=np.arange(2);a=np.asarray(data["factor_merge_output"])[0];b=np.asarray(data["gauge_flip_merge_output"])[0]
    axs[2].bar(x-.18,a,.36,label="Original",color="#2563eb")
    axs[2].bar(x+.18,b,.36,label="Both factors flipped",color="#d97706")
    axs[2].set_xticks(x,["Output 1","Output 2"]);axs[2].axhline(0,color="#475569",lw=.7)
    axs[2].set_title(f'Input = {data["factor_merge_input"][0]}');axs[2].legend(fontsize=10,loc="best")
    fig.suptitle("Each source BA stays the same; factor merging changes",fontsize=16)
    return save(fig,Path(out)/"factor-signs.png")

def plot_refresh(data,out=DEFAULT):
    fig,axs=plt.subplots(1,3,figsize=(12,3.7),layout="constrained")
    arrays=[data["factor_merge_delta"],data["same_name_delta"],data["delete_recreate_delta"]]
    limit=max(1e-8,max(np.abs(np.asarray(a)).max() for a in arrays))
    titles=[f'First merge: {data["weights"]}',
            f'Same name: {data["same_name_changed_weights"]}',
            "Delete, recreate, activate"]
    for ax,a,title in zip(axs,arrays,titles):matrix(ax,a,title,limit)
    fig.suptitle("Changing coefficients must rebuild the adapter",fontsize=16)
    return save(fig,Path(out)/"adapter-refresh.png")

def plot_dare(data,out=DEFAULT):
    fig,axs=plt.subplots(1,3,figsize=(13.5,4),layout="constrained",gridspec_kw={"width_ratios":[1.6,1,1]})
    x=np.arange(len(data["tensor"]));w=.25
    for j,(key,label,color) in enumerate([("tensor","Input","#64748b"),("ta_mean","TA package","#d97706"),
                                         ("assigned_division_mean","Assign division","#2563eb")]):
        axs[0].bar(x+(j-1)*w,data[key],w,label=label,color=color)
    axs[0].set_xticks(x,[f"Coordinate {i+1}" for i in x]);axs[0].set_ylabel("Expectation")
    axs[0].set_title("8 masks: one factor");axs[0].legend(fontsize=10)
    arrays=[data["ta_factor_product_mean"],data["assigned_division_factor_product_mean"]]
    limit=max(1e-8,max(np.abs(np.asarray(a)).max() for a in arrays))
    matrix(axs[1],arrays[0],"TA: 16-mask BA mean",limit)
    matrix(axs[2],arrays[1],"Assigned division: BA mean",limit)
    fig.suptitle(f'Independent Bernoulli masks; density = {data["density"]}',fontsize=16)
    return save(fig,Path(out)/"dare-rescale.png")

def plot_sce(details,density,out=DEFAULT):
    d={k:np.asarray(v,dtype=float) for k,v in details.items()}
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    x=np.arange(len(d["variance"]))
    colors=["#2563eb" if keep else "#cbd5e1" for keep in d["mask"]]
    axs[0,0].bar(x,d["variance"],color=colors)
    axs[0,0].set_xticks(x,[f"{i+1}" for i in x]);axs[0,0].set_ylabel("Across-task variance")
    axs[0,0].set_title(f'Select {int(d["mask"].sum())} coordinates (blue)')
    matrix(axs[0,1],d["selected"],"Selected factors")
    axs[0,1].set_yticklabels(["Task 1","Task 2"])
    axs[1,0].bar(np.arange(len(d["coefficients"])),d["coefficients"],color=["#2563eb","#d97706"])
    axs[1,0].set_xticks(np.arange(len(d["coefficients"])),["Task 1","Task 2"])
    axs[1,0].set_ylim(0,1);axs[1,0].set_title("Coefficients from selected squared values")
    for i,v in enumerate(d["coefficients"]):axs[1,0].text(i,v+.025,f"{v:.6f}",ha="center")
    axs[1,1].bar(x,d["result"],color="#0f766e")
    axs[1,1].set_xticks(x,[f"{i+1}" for i in x]);axs[1,1].axhline(0,color="#475569",lw=.7)
    axs[1,1].set_title("Sign agreement, then normalization")
    lo=min(0.0,float(d["result"].min()));hi=max(0.0,float(d["result"].max()))
    margin=max(hi-lo,1.0)*0.18
    axs[1,1].set_ylim(lo-margin,hi+margin)
    for i,v in enumerate(d["result"]):
        axs[1,1].annotate(f"{v:.4g}",(i,v),xytext=(0,7 if v>=0 else -15),textcoords="offset points",ha="center")
    fig.suptitle(f'SCE on two 4-coordinate factors; density = {density}',fontsize=16)
    return save(fig,Path(out)/"sce-selection.png")

def run():
    data=json.loads((ROOT/"experiments/spring_lora_merging2025/results.json").read_text(encoding="utf-8"))
    sce=json.loads((ROOT/"experiments/spring_lora_merging2025/sce/results.json").read_text(encoding="utf-8"))
    paths=[plot_factor(data["factor"]),plot_gauge(data["factor"]),plot_refresh(data["factor"]),plot_dare(data["dare"]),
           plot_sce(sce["vector_density_half"],0.5)]
    print(json.dumps(paths))
    return paths
if __name__=="__main__":
    run()
