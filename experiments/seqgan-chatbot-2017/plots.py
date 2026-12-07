"""Draw the figures from the executed calculations and saved training results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
COLORS=["#2866a7","#d57718","#278269","#94519b","#a33b45"]
LABELS={"pretrained":"Pretrained","mle":"+ MLE","whole":"Whole reward","rollout":"Rollout","rollout_mle":"Rollout + MLE"}
def style():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"axes.titlesize":13,
                         "axes.labelsize":10.5,"axes.spines.top":False,"axes.spines.right":False,
                         "figure.facecolor":"white","axes.grid":True,"grid.alpha":.18,
                         "savefig.facecolor":"white","figure.dpi":150})
def run(export_assets=False):
    style()
    m=json.loads((OUT/"mechanics.json").read_text("utf-8"))
    tr=json.loads((OUT/"training.json").read_text("utf-8"))
    folder=OUT/"figures";folder.mkdir(exist_ok=True)
    manifest=[]
    def save(fig,name):
        fig.tight_layout()
        target=folder/(name+".png")
        fig.savefig(target,dpi=160,bbox_inches="tight")
        plt.close(fig)
        with Image.open(target) as im:
            dims=list(im.size)
            if export_assets:
                assets=ROOT.parents[1]/"assets/experiments/seqgan-chatbot-2017"
                assets.mkdir(exist_ok=True,parents=True)
                im.convert("RGB").save(assets/(name+".webp"),quality=92)
        manifest.append({"name":name,"path":"outputs/figures/"+name+".png","width":dims[0],"height":dims[1]})
    s=m["score_function"];fig,ax=plt.subplots(1,3,figsize=(13.1,3.7))
    x=np.arange(3)
    ax[0].bar(x,s["exact_gradient"],color=COLORS[0]);ax[0].axhline(0,color=".4",lw=.7)
    ax[0].set(xticks=x,xticklabels=["logit 1","logit 2","logit 3"],ylabel="Expected gradient",title="Same mean for every baseline")
    ax[1].bar(x,[z["variance_trace"] for z in s["baseline_comparisons"]],color=COLORS[:3])
    ax[1].set(xticks=x,xticklabels=["b = 0","b = 2.4","optimal b"],ylabel="Trace of covariance",title="Variance changes")
    for i,z in enumerate(s["baseline_comparisons"]):ax[1].text(i,z["variance_trace"]+.08,f'{z["variance_trace"]:.4f}',ha="center")
    for j,vals in enumerate([s["probability"]]+[v["probability_after"] for v in s["finite_batch_updates"]]):
        ax[2].bar(x+(j-1)*.24,vals,.24,label=["Before","b = 0","b = 2.4"][j],color=COLORS[j])
    ax[2].set(xticks=x,xticklabels=["x1 absent","x2 sampled","x3 sampled"],ylim=(0,.6),ylabel="Probability",title="One batch: x2 and x3")
    ax[2].legend(fontsize=8)
    save(fig,"baseline")
    c=m["credit_assignment"];fig,ax=plt.subplots(1,3,figsize=(12.5,3.6))
    for j,key in enumerate(["whole_sentence","per_token_q"]):
        ax[0].bar(x+(j-.5)*.3,c[key]["mean"],.3,label=["Whole R","Exact Q"][j],color=COLORS[j])
    ax[0].axhline(0,c=".4",lw=.7);ax[0].set(xticks=x,xticklabels=["root","after 0","after 1"],title="Enumerate all 4 endings",ylabel="Expected gradient");ax[0].legend(fontsize=8)
    vv=[c[k]["root_variance"] for k in ["whole_sentence","per_token_q"]]
    ax[1].bar([0,1],vv,color=COLORS[:2]);ax[1].set(xticks=[0,1],xticklabels=["Whole R","Exact Q"],ylabel="Variance of root gradient",title="Condition on the prefix")
    for i,v in enumerate(vv):ax[1].text(i,v+.002,f"{v:.5f}",ha="center")
    counts=np.array([1,4,16]);obs=[c["rollout_mc_5000_trials"][str(n)]["variance"] for n in counts];th=[c["rollout_mc_5000_trials"][str(n)]["theoretical_variance"] for n in counts]
    ax[2].plot(counts,th,"-o",color=COLORS[0],label="0.165 / N")
    ax[2].scatter(counts,obs,marker="x",color=COLORS[1],s=60,label="5,000 trials")
    ax[2].set(xticks=counts,xlabel="Independent completions N",ylabel="Variance of estimated Q",title="More rollouts, less sampling noise");ax[2].legend(fontsize=8)
    save(fig,"credit")
    d=m["discrete_path"];fig,ax=plt.subplots(1,2,figsize=(10,3.7))
    ax[0].plot(d["logit_grid"],d["hard_reward"],color=COLORS[1],label="One fixed random draw")
    ax[0].plot(d["logit_grid"],d["expected_reward"],color=COLORS[0],label="Expected reward")
    ax[0].set(xlabel="Bernoulli logit",ylabel="Reward",title="Fixed draw u = 0.62");ax[0].legend(fontsize=9)
    p=np.array(d["probability"]);ax[1].plot(d["logit_grid"],3*p*(1-p),color=COLORS[0])
    ax[1].axhline(0,color=COLORS[1],label="Sample-path derivative (away from jump)")
    ax[1].scatter([d["logit"]],[d["expected_reward_gradient"]],color=COLORS[0])
    ax[1].set(xlabel="Bernoulli logit",ylabel="Derivative",title="Differentiate the expectation");ax[1].legend(fontsize=8)
    save(fig,"discrete")
    cc=m["conditional_discriminator"];pp=m["prefix_discriminator"]
    fig,ax=plt.subplots(1,3,figsize=(12.8,3.8))
    for i,key in enumerate(["real_joint","fake_joint"]):
        arr=np.array(cc[key]);ax[i].imshow(arr,vmin=0,vmax=1/3,cmap="Blues")
        ax[i].set(xticks=x,xticklabels=["hello","John","bye"],yticks=x,yticklabels=["greeting","name","goodbye"],title=["Real pair probabilities","Generated pair probabilities"][i],xlabel="Response",ylabel="Context")
        ax[i].grid(False)
        for a in range(3):
            for b in range(3):ax[i].text(b,a,f"{arr[a,b]:.2f}",ha="center",va="center",color="white" if arr[a,b]>.2 else "black")
    xx=np.arange(2)
    ax[2].bar(xx-.18,pp["prefix_d"],.36,label="Prefix discriminator",color=COLORS[0])
    ax[2].bar(xx+.18,pp["expected_terminal_under_generator"],.36,label="Expected terminal D",color=COLORS[1])
    ax[2].set(xticks=xx,xticklabels=["prefix A","prefix B"],ylim=(0,.65),ylabel="Score",title="Two different conditional quantities")
    ax[2].legend(fontsize=8,loc="upper right")
    save(fig,"conditional")
    ma=m["maligan"];fig,ax=plt.subplots(1,3,figsize=(12.7,3.8))
    for j,key in enumerate(["generator","data","reweighted_distribution"]):
        ax[0].bar(x+(j-1)*.24,ma[key],.24,color=COLORS[j],label=["G","Data","G x odds"][j])
    ax[0].set(xticks=x,xticklabels=["x1","x2","x3"],ylabel="Probability",title="D / (1 - D) supplies a density ratio");ax[0].legend(fontsize=8)
    wi=ma["normalized_weights"];ci=ma["centered_weights"];xx=np.arange(4)
    ax[1].bar(xx-.18,wi,.36,label="Normalized",color=COLORS[0]);ax[1].bar(xx+.18,ci,.36,label="Minus 1/4",color=COLORS[1]);ax[1].axhline(0,c=".4",lw=.7)
    ax[1].set(xticks=xx,xticklabels=["x1","x1","x2","x3"],ylabel="Weight",title="One sampled batch");ax[1].legend(fontsize=8)
    ns=[r["batch_size"] for r in ma["finite_batch_expectations"]]
    arr=np.array([r["exact_expected_estimator"] for r in ma["finite_batch_expectations"]])
    for k in range(3):
        ax[2].plot(ns,arr[:,k],"-o",color=COLORS[k],label=f"logit {k+1}")
        ax[2].axhline(ma["data_loglikelihood_gradient"][k],color=COLORS[k],ls=":",alpha=.7)
    ax[2].set(xticks=ns,xlabel="Batch size",ylabel="Expected estimator",title="All batches enumerated; dotted = target");ax[2].legend(fontsize=8)
    save(fig,"maligan")
    om=m["oracle_metric"];fig,ax=plt.subplots(1,2,figsize=(9.5,3.7))
    for j,vals in enumerate([om["oracle"],om["smoothed_collapsed"]]):
        ax[0].bar(x+(j-.5)*.35,vals,.35,color=COLORS[j],label=["Oracle P","Concentrated Q"][j])
    ax[0].set(xticks=x,xticklabels=["x1","x2","x3"],ylabel="Probability",title="P = (.7, .2, .1), Q = (.998, .001, .001)");ax[0].legend(fontsize=9)
    xx=np.arange(2)
    ax[1].bar(xx-.18,[om["oracle_entropy"],om["oracle_entropy"]],.36,label="Q = P",color=COLORS[0])
    ax[1].bar(xx+.18,[om["smoothed_oracle_nll"],om["real_data_nll_under_collapsed_model"]],.36,label="Concentrated Q",color=COLORS[1])
    ax[1].set(xticks=xx,xticklabels=["E_Q[-log P]","E_P[-log Q]"],ylabel="NLL (nats)",title="The direction of the expectation matters");ax[1].legend(fontsize=9)
    save(fig,"oracle-metric")
    fig,ax=plt.subplots(1,3,figsize=(13.3,3.8))
    pre=tr["pretraining"];ep=[z["epoch"] for z in pre]
    ax[0].plot(ep,[z["train_nll"] for z in pre],color=COLORS[0],label="Training batches")
    ax[0].plot(ep,[z["valid_nll"] for z in pre],color=COLORS[1],label="Validation")
    ax[0].set(xlabel="MLE epoch",ylabel="NLL per token",title="Common pretraining");ax[0].legend(fontsize=8)
    for j,(name,b) in enumerate(tr["branches"].items()):
        rows=b["evaluations"];rounds=[r["round"] for r in rows]
        ax[1].plot(rounds,[r["oracle_nll_per_token"] for r in rows],"-o",ms=3,color=COLORS[j],label=LABELS[name])
        ax[2].plot(rounds,[r["real_test_nll_per_token"] for r in rows],"-o",ms=3,color=COLORS[j],label=LABELS[name])
    ax[1].set(xlabel="Additional training round",ylabel="E_G[-log oracle] per token",title="Generated samples scored by oracle")
    ax[2].set(xlabel="Additional training round",ylabel="E_data[-log G] per token",title="Real test sequences scored by G")
    for a in ax[1:]:a.legend(fontsize=7.7)
    save(fig,"learning-curves")
    names=["pretrained"]+list(tr["branches"])
    metrics=[tr["pretrained"]]+[tr["branches"][n]["final"] for n in names[1:]]
    fig,ax=plt.subplots(1,3,figsize=(13,4))
    xx=np.arange(len(names))
    for a,key,title in zip(ax,["bigram_js","unique_sequence_fraction","adjacent_repeat_fraction"],["Bigram JS vs real test","Unique sequences / 4,096","Adjacent equal-token fraction"]):
        a.bar(xx,[z[key] for z in metrics],color=["#6d737a"]+COLORS[:4])
        a.set(xticks=xx,xticklabels=[LABELS[n] for n in names],title=title)
        a.tick_params(axis="x",rotation=28)
    ax[1].set_ylim(.8,1)
    ax[2].axhline(tr["oracle_adjacent_repeat_fraction"],color=".25",ls="--",label="Oracle test")
    ax[2].legend(fontsize=8)
    save(fig,"coverage")
    pr=tr["rollout_probe"];fig,ax=plt.subplots(1,2,figsize=(11.8,4.1),gridspec_kw={"width_ratios":[1,1.5]})
    q=pr["q_estimates_32_rollouts"];tt=np.arange(1,9)
    ax[0].plot(tt,q,"-o",color=COLORS[0])
    ax[0].set(xticks=tt,xticklabels=[f'{i}\n{tok}' for i,tok in zip(tt,pr["sequence"])],xlabel="Position / chosen token ID",ylabel="Estimated terminal D",ylim=(0,1),title="Freeze prefixes of one generated sequence")
    arr=np.array(pr["completions"]);ax[1].imshow(arr,cmap="tab20",vmin=0,vmax=19,aspect="auto");ax[1].grid(False)
    ax[1].axvline(2.5,color="black",lw=2)
    for row in range(8):
        for col in range(8):ax[1].text(col,row,str(arr[row,col]),ha="center",va="center",fontsize=9,bbox=dict(facecolor="white",alpha=.65,edgecolor="none",pad=.3))
        ax[1].text(7.75,row,f'{pr["discriminator_scores"][row]:.3f}',va="center",fontsize=9)
    ax[1].set(xticks=np.arange(8),xticklabels=tt,yticks=np.arange(8),yticklabels=np.arange(1,9),xlabel="Token position",ylabel="Completion",title=f"Keep {pr['sequence'][:pr['prefix_length']]}, sample the other {len(pr['sequence'])-pr['prefix_length']} tokens")
    ax[1].set_xlim(-.5,8.8)
    save(fig,"rollout-probe")
    (OUT/"figures.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2))
    return manifest
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--export-assets",action="store_true")
    args=p.parse_args();run(args.export_assets)
