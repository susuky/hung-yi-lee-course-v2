"""Figures drawn from saved measurements; English axes keep the package font-independent."""
from pathlib import Path
import json,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":130})
COLORS=["#2374ab","#dc6b37","#499477","#8b5ca6","#bd3658"]

def finish(fig,directory,name):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    fig.savefig(directory/name,bbox_inches="tight",facecolor="white")
    plt.close(fig)

def draw_probability(data,directory):
    fig,ax=plt.subplots(figsize=(9,5));x=np.arange(0,501)
    for row,color in zip(data,COLORS):
        p=1-(1-row["K"]/row["N"])**x
        ax.plot(x,p,label=f'Top {row["K"]} of {row["N"]}',color=color)
        n=row["minimum_trials"];ax.scatter([n],[row["success"]],color=color)
        ax.annotate(f'{n} trials',xy=(n,row["success"]),xytext=(n+20,row["success"]-.16),
                    arrowprops={"arrowstyle":"->","color":color},color=color)
    ax.axhline(.9,ls="--",color="#555",lw=1);ax.set(xlabel="Independent uniform draws, with replacement",
       ylabel="Probability of at least one success",ylim=(0,1.03),title="Getting one top-K configuration")
    ax.grid(alpha=.2);ax.legend(loc="lower right")
    finish(fig,directory,"random-success.png")

def draw_grid(data,directory):
    fig,axes=plt.subplots(2,2,figsize=(10,8),gridspec_kw={"height_ratios":[2,1]},sharex="col")
    for col,key in enumerate(["grid","random"]):
        r=data[key];points=np.array(r["points"]);best=r["best_index"]
        ax=axes[0,col];ax.scatter(points[:,0],points[:,1],s=40,color=COLORS[col])
        ax.scatter(*points[best],s=140,marker="*",color="#b33b35",zorder=4)
        ax.axvline(.73,ls="--",color="#555");ax.set(xlim=(0,1),ylim=(0,1),ylabel="Irrelevant y",
             title=f'{key.title()}: {data["budget"]} runs, {r["distinct_sensitive_values"]} distinct x values')
        ax.grid(alpha=.18)
        ax=axes[1,col];xx=np.linspace(0,1,500);ax.plot(xx,(xx-.73)**2,color="#777")
        ax.scatter(points[:,0],r["losses"],s=34,color=COLORS[col])
        ax.set(xlabel="Sensitive x",ylabel="Synthetic loss",title=f'Best measured loss = {r["best_loss"]:.7f}')
        ax.grid(alpha=.18)
    fig.tight_layout();finish(fig,directory,"grid-random.png")

def draw_bayesian(data,directory):
    fig,axes=plt.subplots(3,2,figsize=(12,11),sharex=True)
    x=np.array(data["grid"]);truth=np.array(data["truth_for_plot_only"])
    for row,record in enumerate([data["trace"][0],data["trace"][2],data["trace"][5]]):
        mean=np.array(record["posterior_mean"]);sd=np.array(record["posterior_sd"])
        ax=axes[row,0];ax.plot(x,truth,"--",color="#444",label="Teaching function")
        ax.plot(x,mean,color=COLORS[0],label="GP mean")
        ax.fill_between(x,mean-1.96*sd,mean+1.96*sd,color=COLORS[0],alpha=.15,label="95% pointwise GP interval")
        ax.scatter(record["observed_x"],record["observed_y"],color="#111",s=35,zorder=4)
        ax.axvline(record["chosen_x"],color=COLORS[1],lw=1.5)
        ax.set(title=f'Before query {record["step"]}: {len(record["observed_x"])} observations',ylabel="Objective, higher is better")
        ax.grid(alpha=.15)
        ax=axes[row,1];ax.plot(x,record["ei"],color=COLORS[1]);ax.axvline(record["chosen_x"],color=COLORS[1])
        ax.scatter([record["chosen_x"]],[record["chosen_ei"]],color=COLORS[1])
        ax.set(title=f'EI chooses x={record["chosen_x"]:.3f}; measured y={record["observed_new_y"]:.4f}',ylabel="Expected improvement")
        ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=8,loc="lower left")
    for ax in axes[-1]:ax.set_xlabel("Candidate hyperparameter x")
    fig.tight_layout();finish(fig,directory,"bayesian-steps.png")

def draw_powersign(data,directory):
    rows=data["rows"];t=[r["step"] for r in rows]
    fig,axes=plt.subplots(3,1,figsize=(9,8),sharex=True)
    axes[0].plot(t,[r["gradient"] for r in rows],"o-",label="Current gradient")
    axes[0].plot(t,[r["momentum_after"] for r in rows],"s-",label="EMA after this gradient")
    axes[0].axhline(0,color="#777",lw=1);axes[0].legend();axes[0].set_ylabel("Value")
    axes[1].bar(t,[r["multiplier"] for r in rows],color=COLORS[2])
    for r in rows:axes[1].text(r["step"],r["multiplier"]+.07,f'{r["multiplier"]:.3f}',ha="center")
    axes[1].set(ylabel="PowerSign multiplier",ylim=(0,3.3))
    axes[2].plot([0]+t,[data["initial_theta"]]+[r["theta_after"] for r in rows],"o-",color=COLORS[3])
    axes[2].set(xlabel="Step",ylabel="Parameter theta",xticks=[0]+t)
    for ax in axes:ax.grid(alpha=.15)
    fig.tight_layout();finish(fig,directory,"powersign-steps.png")

def draw_rosenbrock(data,trace_path,directory):
    with np.load(trace_path) as f:traces={k:f[k] for k in f.files}
    records={r["trace_key"]:r for r in data["all_runs"]}
    xx,yy=np.meshgrid(np.linspace(-1.7,1.6,240),np.linspace(-.3,2.6,240))
    surface=(1-xx)**2+100*(yy-xx*xx)**2
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    curvefig,curveax=plt.subplots(figsize=(10,6))
    for i,(method,key) in enumerate(data["selected"].items()):
        r=records[key];xy=traces[key+"_xy"];loss=traces[key+"_loss"]
        ax=axes.flat[i];ax.contour(xx,yy,surface,levels=np.logspace(-2,3,15),cmap="Greys",alpha=.35,linewidths=.7)
        ax.plot(xy[:,0],xy[:,1],color=COLORS[i],lw=1)
        ax.scatter([-1.2,1],[1,1],marker="x",color=["#333","#b33b35"],s=65)
        extra=f', eps={r["epsilon"]:g}' if method=="Adam" else ""
        ax.set(xlim=(-1.7,1.6),ylim=(-.3,2.6),xlabel="x",ylabel="y",
               title=f'{method}: lr={r["learning_rate"]:g}{extra}\nFinal f={r["final_loss"]:.4g}')
        curveax.plot(np.arange(len(loss)),np.ma.masked_less_equal(loss,0),label=f'{method}, final={r["final_loss"]:.3g}',color=COLORS[i])
        zero=np.flatnonzero(loss==0)
        if len(zero):curveax.annotate(f'{method}:exact zero from {zero[0]}',xy=(.02,.05+.05*i),xycoords="axes fraction")
    diverged=sum(r["diverged_at"] is not None for r in data["all_runs"])
    axes.flat[5].axis("off")
    axes.flat[5].text(0,.8,f'{len(data["all_runs"])} actual runs\n{diverged} diverged before {data["steps"]:,} steps\n\nFour learning rates per method\nAdam additionally tries six epsilons\n\nEach panel uses the smallest final loss\namong its full-length finite runs.',va="top",linespacing=1.8)
    fig.tight_layout();finish(fig,directory,"rosenbrock-paths.png")
    curveax.set(yscale="log",xlabel="Update",ylabel="Rosenbrock objective",
                title="Selected runs; all failed configurations remain in the result table")
    curveax.legend();curveax.grid(alpha=.2);curvefig.tight_layout()
    finish(curvefig,directory,"rosenbrock-curves.png")

def draw_nas_trials(data,directory):
    rows=data["trials"];x=np.array([r["trial"] for r in rows])
    accuracy=np.array([r["dev_correct"]/r["dev_count"] for r in rows])
    fig,axes=plt.subplots(2,1,figsize=(11,8),sharex=True)
    axes[0].plot(x,accuracy*100,"o-",color=COLORS[0],ms=4,label="Child validation accuracy")
    axes[0].plot(x,np.maximum.accumulate(accuracy)*100,color=COLORS[1],label="Best seen so far")
    axes[0].set(ylabel="Validation accuracy (%)",title=f'{len(rows)} trained children; {data["child"]["epochs"]} epochs and {data["train_count"]:,} training images each')
    axes[0].legend(loc="lower right")
    axes[1].plot(x,[r["reward"] for r in rows],"o-",ms=4,label="Reward = accuracy cubed",color=COLORS[2])
    axes[1].plot(x,[r["baseline_before"] for r in rows],label="Baseline before current reward",color=COLORS[3])
    for r in rows:
        if r["advantage"]<0:axes[1].scatter(r["trial"],r["reward"],s=80,facecolors="none",edgecolors="#b33b35")
    axes[1].set(xlabel="Controller trial",ylabel="Reward / baseline")
    axes[1].legend()
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout();finish(fig,directory,"nas-trials.png")

def draw_nas_probabilities(data,directory):
    initial=data["initial_probabilities"];final=data["final_probabilities"]
    labels=[f'{r["architecture"]["width"]} / {r["architecture"]["depth"]} / {r["architecture"]["activation"]}' for r in initial]
    a=np.array([r["probability"] for r in initial]);b=np.array([r["probability"] for r in final])
    counts=[sum(r["tokens"]==p["tokens"] for r in data["trials"]) for p in initial]
    y=np.arange(len(labels))
    fig,axes=plt.subplots(1,2,figsize=(11,9),sharey=True,gridspec_kw={"width_ratios":[2.5,1]})
    axes[0].barh(y-.18,a,height=.35,label="Before search",color="#b5c5d4")
    axes[0].barh(y+.18,b,height=.35,label="After search",color=COLORS[0])
    axes[0].set(yticks=y,yticklabels=labels,xlabel="Joint probability of the three tokens",
                title="Width / depth / activation");axes[0].invert_yaxis();axes[0].legend()
    axes[1].barh(y,counts,color=COLORS[2]);axes[1].set(xlabel="Actual trial count",title="Selected for training")
    for ax in axes:ax.grid(axis="x",alpha=.15)
    fig.tight_layout();finish(fig,directory,"nas-probabilities.png")

def draw_nas_confusion(data,directory):
    best=data["selected"];cm=np.array(best["confusion"])
    fig,ax=plt.subplots(figsize=(8,7));im=ax.imshow(cm,cmap="Blues",vmin=0)
    for i in range(10):
        for j in range(10):
            if cm[i,j]:ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
    a=best["architecture"]
    ax.set(xticks=range(10),yticks=range(10),xlabel="Prediction",ylabel="True label",
           title=f'Selected child: {a["width"]} units x {a["depth"]}, {a["activation"]}\nTest {best["test_correct"]}/{best["test_count"]} = {100*best["test_accuracy"]:.2f}%')
    fig.colorbar(im,ax=ax,label="Images");fig.tight_layout()
    finish(fig,directory,"nas-selected-confusion.png")

def draw_all(results,directory):
    results=Path(results)
    mechanics=json.loads((results/"mechanics.json").read_text(encoding="utf-8"))
    nas=json.loads((results/"nas.json").read_text(encoding="utf-8"))
    draw_probability(mechanics["probability"],directory)
    draw_grid(mechanics["grid_random"],directory)
    draw_bayesian(mechanics["bayesian"],directory)
    draw_powersign(mechanics["powersign"],directory)
    draw_rosenbrock(mechanics["rosenbrock"],results/"rosenbrock-traces.npz",directory)
    draw_nas_trials(nas,directory);draw_nas_probabilities(nas,directory);draw_nas_confusion(nas,directory)
    return sorted(p.name for p in Path(directory).glob("*.png"))
