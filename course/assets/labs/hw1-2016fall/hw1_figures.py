"""Figures derived from saved data, calculations, and model outputs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import air_quality as aq
ROOT=Path(__file__).resolve().parent
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":120,"savefig.dpi":145})
COLORS={"train":"#31688e","validation":"#d27823","heldout":"#38866a"}
def make_all(outdir=ROOT):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    g=json.loads((ROOT/"results.json").read_text())["examples"]
    data=np.load(ROOT/"output/data.npz");summary=json.loads((ROOT/"output/summary.json").read_text());diag=json.loads((ROOT/"output/diagnostics.json").read_text())
    files=[]
    def save(fig,name):
        fig.tight_layout();fig.savefig(outdir/name,bbox_inches="tight");plt.close(fig);files.append(name)
    f,ax=plt.subplots(figsize=(8.4,4.1))
    pm=np.array(g["source_window"]["pm25"]);ax.plot(range(9),pm[:9],"o-",color=COLORS["train"],label="9 observed hours")
    ax.scatter([9],[pm[9]],s=95,color=COLORS["heldout"],label="next-hour target",zorder=5)
    ax.scatter([9],[pm[8]],s=80,marker="x",color=COLORS["validation"],label="last-value prediction",zorder=5)
    for i,v in enumerate(pm[:10]):ax.annotate(f"{v:g}",(i,v),xytext=(0,8),textcoords="offset points",ha="center")
    ax.axvline(8.5,ls=":",color="gray");ax.set(xticks=range(10),xlabel="Hour on 2014-01-01",ylabel="PM2.5",title="First original window: hours 0-8 predict hour 9");ax.legend(loc="lower left")
    save(f,"01-nine-hours.png")
    f,axes=plt.subplots(1,2,figsize=(10.2,3.8))
    a=np.array(g["monthly_windows"]["blocks"])
    for i,row in enumerate(a):
        axes[0].plot(range(len(row)),row,"o-",label=f"month {i+1}")
    axes[0].set(xlabel="Observed hour within each toy month",ylabel="Toy value",title="Keep each month as its own block");axes[0].legend(loc="upper center",bbox_to_anchor=(.5,1.15),ncol=3,fontsize=9);axes[0].set_title("Keep each month as its own block",pad=37)
    axes[1].bar(["within months","naive join"],[g["monthly_windows"]["real_windows"],g["monthly_windows"]["real_windows"]+g["monthly_windows"]["real_bad_windows"]],color=[COLORS["train"],COLORS["validation"]])
    for i,v in enumerate([g["monthly_windows"]["real_windows"],g["monthly_windows"]["real_windows"]+g["monthly_windows"]["real_bad_windows"]]):axes[1].text(i,v+45,str(v),ha="center")
    axes[1].set(ylim=(0,1.13*(g["monthly_windows"]["real_windows"]+g["monthly_windows"]["real_bad_windows"])),ylabel="Training windows",title=f"{g['monthly_windows']['real_bad_windows']} artificial cross-month windows")
    save(f,"02-month-boundaries.png")
    f,ax=plt.subplots(figsize=(10.2,4.3))
    values=[data["y"][data["month"]==i] for i in range(1,13)]
    bp=ax.boxplot(values,patch_artist=True,showfliers=False,tick_labels=range(1,13))
    for i,p in enumerate(bp["boxes"]):p.set_facecolor(COLORS["train" if i<8 else "validation" if i<10 else "heldout"]);p.set_alpha(.75)
    ax.axvline(8.5,ls=":",color="gray");ax.axvline(10.5,ls=":",color="gray");ax.set(xlabel="2014 month",ylabel="Target PM2.5",title="Targets by month (471 windows each)")
    save(f,"03-month-split.png")
    f,axes=plt.subplots(1,2,figsize=(9.6,4))
    q=g["gradient_step"];xx=np.arange(len(q["y"]));width=.24
    for k,(label,key,col) in enumerate([("before","predictions",COLORS["train"]),("after","predictions_after",COLORS["validation"]),("target","y",COLORS["heldout"])]):axes[0].bar(xx+(k-1)*width,q[key],width,label=label,color=col)
    axes[0].set(xticks=xx,xticklabels=[f"sample {i+1}" for i in xx],ylabel="Prediction",title=f"MSE+ridge: {q['loss_before']:.3f} -> {q['loss_after']:.3f}");axes[0].legend(loc="upper center",bbox_to_anchor=(.5,1.15),ncol=3,fontsize=9);axes[0].set_title(f"MSE + ridge: {q['loss_before']:.3f} -> {q['loss_after']:.3f}",pad=37)
    axes[1].bar(np.arange(3)-.18,q["data_gradient"],.36,label="data gradient");axes[1].bar(np.arange(3)+.18,q["regularization_gradient"],.36,label="ridge gradient")
    axes[1].set(xticks=range(3),xticklabels=["bias","w1","w2"],ylabel="Gradient",title=f"One update with eta={q['eta']:g}");axes[1].legend()
    save(f,"04-gradient-step.png")
    rates=json.loads((ROOT/"output/rates.json").read_text())
    f,axes=plt.subplots(1,2,figsize=(10.5,4.3))
    for r in sorted(rates["rows"],key=lambda r:r["fraction"]):
        h=np.load(ROOT/"output"/r["model"]/"history.npz")["history"];frac=r["fraction"]
        axes[0].semilogy(h[:,0],h[:,1],label=f"eta={frac:g}/L")
        if frac<2:
            start=min(100,len(h)//3);axes[1].plot(h[start:,0],np.sqrt(h[start:,2]),label=f"{frac:g}/L")
    axes[0].set(xlabel="GD updates",ylabel="Train MSE (log scale)",title="One step size crosses the stability boundary");axes[0].legend(fontsize=9)
    axes[1].set(xlabel="GD updates",ylabel="Validation RMSE",title="Stable runs, after update 100");axes[1].legend(fontsize=9)
    save(f,"05-learning-rates.png")
    f,axes=plt.subplots(1,2,figsize=(10.1,4))
    rows=[m for m in summary["models"] if m["kind"]=="all9"];xx=np.arange(len(rows))
    for sp in ["train","validation","heldout"]:axes[0].plot(xx,[m["metrics"]["best_"+sp]["rmse"] for m in rows],"o-",label=sp,color=COLORS[sp])
    norms=[]
    for m in rows:
        w=np.load(ROOT/"output/models"/m["id"]/"weights.npz");norms.append(np.linalg.norm(w["best"][1:]))
    axes[1].plot(xx,norms,"o-",color=COLORS["train"])
    for ax in axes:ax.set_xticks(xx,[str(m["lambda"]) for m in rows]);ax.set_xlabel("Ridge lambda")
    axes[0].set(ylabel="RMSE",title="ALL9: each checkpoint chosen by validation");axes[0].legend()
    axes[1].set(ylabel="Norm of standardized coefficients",title="Increasing lambda shrinks coefficients")
    save(f,"06-regularization.png")
    kinds=["pm9","all9","wind9","pm9_square"];lams=[0,.01,.1,1]
    f,axes=plt.subplots(1,2,figsize=(9.5,4))
    grid_values=[m["metrics"]["best_"+sp]["rmse"] for m in summary["models"] for sp in ["validation","heldout"]]
    vmin,vmax=min(grid_values),max(grid_values)
    for ax,sp in zip(axes,["validation","heldout"]):
        a=np.array([[next(m for m in summary["models"] if m["kind"]==k and m["lambda"]==v)["metrics"]["best_"+sp]["rmse"] for v in lams] for k in kinds])
        im=ax.imshow(a,cmap="YlGnBu",vmin=vmin,vmax=vmax);ax.set(xticks=range(4),xticklabels=lams,yticks=range(4),yticklabels=kinds,xlabel="lambda",title=sp+" RMSE")
        for i in range(4):
            for j in range(4):ax.text(j,i,f"{a[i,j]:.3f}",ha="center",va="center",color="white" if a[i,j]>vmin+.55*(vmax-vmin) else "#132d3d")
    f.subplots_adjust(wspace=.55,right=.83);cax=f.add_axes([.88,.2,.025,.6]);f.colorbar(im,cax=cax,label="RMSE")
    # Explicit layout avoids tight_layout moving the shared colorbar.
    f.savefig(outdir/"07-model-grid.png",bbox_inches="tight");plt.close(f);files.append("07-model-grid.png")
    m=next(m for m in summary["models"] if m["id"]=="all9-lambda0");h=np.load(ROOT/"output/models/all9-lambda0/history.npz")["history"]
    f,axes=plt.subplots(1,2,figsize=(10,3.8))
    start=min(100,len(h)//3)
    for col,sp in [(1,"train"),(2,"validation")]:axes[0].plot(h[start:,0],np.sqrt(h[start:,col]),label=sp,color=COLORS[sp])
    axes[0].axvline(m["best_step"],ls="--",color="#734391");axes[0].set(xlabel="GD updates",ylabel="RMSE",title=f"ALL9 lambda 0; best update {m['best_step']}");axes[0].legend()
    start=len(h)//2;values=np.sqrt(h[start:,2]);axes[1].plot(h[start:,0],values,color=COLORS["validation"])
    for step,label in [(m["best_step"],"best"),(len(h)-1,"last")]:
        value=np.sqrt(h[step,2]);axes[1].scatter([step],[value],s=45);axes[1].annotate(f"{label}: {value:.6f}",(step,value),xytext=(-10,14 if label=="best" else 28),textcoords="offset points",ha="right")
    axes[1].axvline(m["best_step"],ls="--",color="#734391");axes[1].set(xlabel="GD updates",ylabel="Validation RMSE",title="Validation near the saved minimum")
    spread=max(float(np.ptp(values)),1e-6);axes[1].set_ylim(float(values.min())-.12*spread,float(values.max())+.2*spread)
    save(f,"08-best-and-last.png")

    f,axes=plt.subplots(2,2,figsize=(10.3,7))
    for ax,c in zip(axes.ravel(),diag["cases"]):
        pm=np.array(c["raw_window"])[9]
        ax.plot(np.arange(-9,0),pm,"o-",label="previous 9 PM2.5",color=COLORS["train"])
        ax.scatter([0],[c["y"]],s=85,color=COLORS["heldout"],label="target",zorder=4)
        ax.scatter([0],[c["prediction"]],s=80,color=COLORS["validation"],marker="x",label="linear prediction",zorder=5)
        ax.axvline(-.5,color="gray",ls=":");ax.set(xlabel="Hours relative to target",ylabel="PM2.5",title=f"{c['month']:02d}-{c['target_day']:02d} {c['target_hour']:02d}:00 / y={c['y']:g}, pred={c['prediction']:.2f}")
        ax.legend(fontsize=8,loc="best")
    save(f,"09-heldout-cases.png")
    w=np.load(ROOT/"output/models/all9-lambda0/weights.npz")["best"][1:].reshape(18,9)
    f,ax=plt.subplots(figsize=(9,7));mx=np.abs(w).max();im=ax.imshow(w,cmap="RdBu_r",vmin=-mx,vmax=mx,aspect="auto")
    ax.set(yticks=range(18),yticklabels=aq.SENSORS,xticks=range(9),xticklabels=range(9,0,-1),xlabel="Hours before prediction target",title="ALL9: coefficient for one training-standard-deviation change")
    for i in range(18):
        for j in range(9):
            if abs(w[i,j])>.15*mx:ax.text(j,i,f"{w[i,j]:.2f}",ha="center",va="center",fontsize=9,color="white" if abs(w[i,j])>.6*mx else "#162331")
    f.colorbar(im,ax=ax,label="Coefficient");save(f,"10-coefficients.png")
    c=diag["cases"][3];v=np.array(c["contribution_by_sensor"]);order=np.argsort(-np.abs(v));top=order[:7];others=order[7:]
    labels=["bias"]+[aq.SENSORS[i] for i in top]+["other 11 sensors"]
    amounts=np.r_[c["bias"],v[top],v[others].sum()]
    f,ax=plt.subplots(figsize=(8,4.8));ax.barh(range(len(amounts)),amounts,color=[COLORS["train"] if x>=0 else COLORS["validation"] for x in amounts])
    ax.set(yticks=range(len(amounts)),yticklabels=labels,xlabel="Additive contribution to prediction",title=f"Sum={amounts.sum():.4f}; target={c['y']:g} / row {c['row']}");ax.axvline(0,color="#444",lw=.8);ax.invert_yaxis()
    for i,vv in enumerate(amounts):ax.text(vv,i,f" {vv:.2f}" if vv>=0 else f"{vv:.2f} ",ha="left" if vv>=0 else "right",va="center",fontsize=9)
    lo,hi=amounts.min(),amounts.max();ax.set_xlim(lo-.2*(hi-lo),hi+.2*(hi-lo))
    save(f,"11-prediction-contributions.png")
    q=g["wind"];xy=np.array(q["sin_cos"]);f,axes=plt.subplots(1,2,figsize=(9,4))
    axes[0].scatter(q["degrees"],np.zeros(len(q["degrees"])),s=80,color=COLORS["train"],label="observed angles");axes[0].scatter([q["raw_mean_degrees"]],[0],s=80,color=COLORS["validation"],marker="x",label="arithmetic mean");axes[0].legend(loc="lower center",fontsize=9)
    axes[0].set(ylim=(-.5,.5),yticks=[],xlabel="Raw degrees",title=f"Arithmetic mean = {q['raw_mean_degrees']:g} degrees")
    tt=np.linspace(0,2*np.pi,300);axes[1].plot(np.sin(tt),np.cos(tt),color="#bbbbbb")
    axes[1].scatter(xy[:,0],xy[:,1],s=80,color=COLORS["train"],label="observed vectors");axes[1].scatter([q["vector_mean"][0]],[q["vector_mean"][1]],s=100,marker="x",color=COLORS["validation"],label="mean vector");axes[1].legend(loc="lower center",fontsize=9)
    axes[1].set(aspect="equal",xlabel="sin(direction)",ylabel="cos(direction)",title=f"Unit-circle distance = {q['embedding_distance']:.6f}")
    save(f,"12-wind-circle.png")
    a=np.load(ROOT/"output/refit-linear_regression/predictions.npz")["official_test"];b=np.load(ROOT/"output/refit-kaggle_best/predictions.npz")["official_test"]
    f,axes=plt.subplots(1,2,figsize=(9.4,4.2));lo=min(a.min(),b.min());hi=max(a.max(),b.max());axes[0].scatter(a,b,s=15,alpha=.6);axes[0].plot([lo,hi],[lo,hi],"--",color="gray")
    axes[0].set(xlabel="linear_regression.csv",ylabel="kaggle_best.csv",title=f"Official predictions; {len(a)} paired IDs")
    axes[1].hist(b-a,bins=25,color=COLORS["train"],edgecolor="white");axes[1].set(xlabel="kaggle_best minus linear_regression",ylabel="Number of IDs",title=f"Negatives: linear {(a<0).sum()}, best {(b<0).sum()}")
    save(f,"13-official-predictions.png")
    (outdir/"figure-files.json").write_text(json.dumps(files,indent=2)+"\n",encoding="utf-8")
    return files
if __name__=="__main__":print(json.dumps(make_all()))
