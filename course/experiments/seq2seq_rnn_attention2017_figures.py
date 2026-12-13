"""Figures rendered from the saved RNN experiments and explicit calculations."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT=Path("experiments/output/seq2seq-rnn-attention-2017")
FIG=Path("assets/plots/seq2seq-rnn-attention-2017")
COLORS=["#326ea8","#16896b","#cb6045","#8c5ca4"]
NAMES=["Fixed context","Attention + teacher","Scheduled floor 0.50","Scheduled floor 0.75"]
ROUTES=["fixed_context_teacher","attention_teacher","attention_scheduled"]
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                     "figure.facecolor":"white","savefig.facecolor":"white"})
def read(name): return json.loads((OUT/name).read_text(encoding="utf-8"))
def save(fig,name):
    FIG.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/name,dpi=145,bbox_inches="tight")
    plt.close(fig)
def heat(ax,A,title,xticks=None,yticks=None,vmin=None,vmax=None,cmap="Blues",annotate=True):
    A=np.asarray(A)
    im=ax.imshow(A,aspect="auto",cmap=cmap,vmin=vmin,vmax=vmax)
    ax.set_title(title,pad=12)
    if xticks is not None: ax.set_xticks(range(len(xticks)),xticks)
    if yticks is not None: ax.set_yticks(range(len(yticks)),yticks)
    if annotate:
        for (i,j),v in np.ndenumerate(A):
            lo=A.min() if vmin is None else vmin; hi=A.max() if vmax is None else vmax
            color="white" if v>lo+.58*(hi-lo) else "#152536"
            ax.text(j,i,f"{v:.2f}",ha="center",va="center",color=color,fontsize=10)
    return im
def run():
    m=read("mechanisms.json"); r=read("results.json")
    # 1. The same attention weights determine the context and the score gradient.
    a=m["attention"]["weighted_sum"]
    fig,axs=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    axs[0].bar(["h1","h2","h3"],a["alpha"],color=COLORS[0]); axs[0].set_ylim(0,.65)
    axs[0].set_title("softmax(log 3, log 2, log 1)"); axs[0].set_ylabel("Weight")
    H=np.array(a["H"]); c=np.array(a["context"])
    axs[1].scatter(H[:,0],H[:,1],s=90,color=COLORS[0]); axs[1].scatter(*c,s=90,color=COLORS[1],marker="D")
    for i,p in enumerate(H): axs[1].annotate("h"+str(i+1),p,xytext=((-22,-2) if i==2 else (7,7)),textcoords="offset points")
    axs[1].annotate("context (7/6, 7/6)",c,xytext=(8,-22),textcoords="offset points",fontsize=9)
    axs[1].scatter([1],[2],s=85,marker="x",color=COLORS[2]); axs[1].annotate("target",(1,2),xytext=(6,6),textcoords="offset points")
    axs[1].set(xlim=(-.3,2.8),ylim=(-.3,3.5),xlabel="Dimension 1",ylabel="Dimension 2",title="Weighted vector")
    axs[2].bar(["e1","e2","e3"],a["score_gradient"],color=[COLORS[2],COLORS[1],COLORS[2]])
    axs[2].axhline(0,color="#555",linewidth=.8); axs[2].set(title="d loss / d score",ylabel="Gradient")
    fig.suptitle(f"One attention step: squared-error loss = {a['loss']:.6f}",fontsize=15)
    save(fig,"01-attention-arithmetic.png")
    # 2. A new query gives a new read, without changing stored keys or values.
    hops=m["memory"]["hops"]; fig,axs=plt.subplots(1,2,figsize=(10.5,4),constrained_layout=True)
    x=np.arange(3)
    for i,h in enumerate(hops): axs[0].bar(x+(i-.5)*.34,h["weights"],.34,label=f"Hop {i+1}",color=COLORS[i])
    axs[0].set_xticks(x,["Memory 1","Memory 2","Memory 3"]); axs[0].set(ylabel="Read weight",ylim=(0,.7),title="Keys stay fixed")
    axs[0].legend()
    points=np.array([hops[0]["query"],hops[0]["next_query"],hops[1]["next_query"]])
    axs[1].plot(points[:,0],points[:,1],"-o",color=COLORS[1],linewidth=2)
    for i,p in enumerate(points): axs[1].annotate(f"q{i} ({p[0]:.3f}, {p[1]:.3f})",p,xytext=((-40,35) if i==1 else ((6,-16) if i==0 else (6,18))),textcoords="offset points",fontsize=9)
    axs[1].set(xlim=(.8,2.8),ylim=(-.1,1.0),xlabel="Dimension 1",ylabel="Dimension 2",title="q(next) = q + read")
    save(fig,"02-memory-hops.png")
    # 3. Erase-add and the five-stage address distribution.
    n=m["ntm"]; w=n["write"]; d=n["addressing"]
    fig,axs=plt.subplots(2,3,figsize=(12,7.1),constrained_layout=True)
    for ax,key,title in zip(axs[0],["memory_before","after_erase","after_add"],["Before writing","After erase","After add"]):
        im=heat(ax,w[key],title,["Component 1","Component 2"],["Slot 1","Slot 2","Slot 3"],0,6)
    fig.colorbar(im,ax=list(axs[0]),shrink=.75,label="Memory value")
    for ax,title,keys in [(axs[1,0],"Content and previous",["content_weights","previous_weights"]),
        (axs[1,1],"Interpolate, then shift",["interpolated","shifted"]),
        (axs[1,2],"Sharpen with gamma = 2",["final_weights"])]:
        for j,key in enumerate(keys): ax.plot(range(3),d[key],"-o",label=key.replace("_"," "),color=COLORS[j])
        ax.set_xticks(range(3),["Slot 1","Slot 2","Slot 3"]); ax.set_ylim(0,1)
        ax.set_title(title); ax.legend(fontsize=8); ax.set_ylabel("Weight")
    save(fig,"03-ntm-memory.png")
    # 4. Coverage sums and one explicit gradient step.
    c=m["coverage"]; fig,axs=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    im=heat(axs[0],c["alpha"],"Attention before update",["x1","x2","x3"],["t1","t2","t3","t4"],0,1)
    im=heat(axs[1],c["after_one_step"],"After one score update",["x1","x2","x3"],["t1","t2","t3","t4"],0,1)
    fig.colorbar(im,ax=list(axs[:2]),shrink=.7,label="Weight")
    x=np.arange(3); after=np.array(c["after_one_step"]).sum(0)
    axs[2].bar(x-.16,c["column_sums"],.32,label="Before",color=COLORS[2])
    axs[2].bar(x+.16,after,.32,label="After",color=COLORS[1])
    axs[2].axhline(c["tau"],color="#333",linestyle="--",label="4/3 target")
    axs[2].set_xticks(x,["x1","x2","x3"]); axs[2].set(ylabel="Total attention over time",title="Every row still sums to 1")
    axs[2].legend(fontsize=8)
    fig.suptitle(f"Coverage loss: {c['penalty']:.4f} -> {c['after_penalty']:.4f}",fontsize=15)
    save(fig,"04-coverage-gradient.png")
    # 5. All routes use the same precomputed batch plan.
    histories=[read(route+"-training.json")["history"] for route in ROUTES]
    histories.append(read("followup-floor075/attention_scheduled-training.json")["history"])
    fig,axs=plt.subplots(1,2,figsize=(12,4.2),constrained_layout=True)
    for i,h in enumerate(histories):
        axs[0].plot([v["step"] for v in h],[v["batch_loss"] for v in h],"-o",ms=3,label=NAMES[i],color=COLORS[i])
        axs[1].plot([v["step"] for v in h],[100*v["dev"]["sequence_accuracy"] for v in h],"-o",ms=3,color=COLORS[i])
    axs[0].set(yscale="log",xlabel="Adam update",ylabel="Current-batch token CE",title="Training objective")
    axs[1].set(xlabel="Adam update",ylabel="Dev whole-sequence accuracy (%)",ylim=(0,105),title="Free generation on 192 fixed dev strings")
    axs[0].legend(fontsize=8); axs[1].axvline(400,color="#888",linestyle="--",linewidth=1)
    save(fig,"05-training-curves.png")
    # 6. Every source length has 64 test examples.
    fig,ax=plt.subplots(figsize=(10.5,4.3),constrained_layout=True)
    for i,route in enumerate(ROUTES):
        vals=r["evaluation"][route]["test"]["by_length"]+r["evaluation"][route]["long_test"]["by_length"]
        ax.plot([v["length"] for v in vals],[100*v["exact"]/v["sentences"] for v in vals],"-o",label=NAMES[i],color=COLORS[i])
    vals=r["followup_floor075"]["test"]["by_length"]+r["followup_floor075"]["long_test"]["by_length"]
    ax.plot([v["length"] for v in vals],[100*v["exact"]/v["sentences"] for v in vals],"-o",label=NAMES[3],color=COLORS[3])
    ax.axvspan(8.5,12.5,color="#f2e8d8",alpha=.6)
    ax.text(10.5,95,"Lengths absent from training",ha="center",fontsize=10)
    ax.set(xlabel="Input digits",ylabel="Whole sequence correct (%)",xticks=range(3,13),xlim=(2.7,12.3),ylim=(-3,106))
    ax.legend(loc="lower left",fontsize=9)
    save(fig,"06-length-generalization.png")
    # 7. The first test case where attention succeeds and fixed context fails.
    case=read("diagnostic-case.json"); tr=np.load(OUT/"diagnostic-traces.npz")
    fig,axs=plt.subplots(1,3,figsize=(12,4.4),constrained_layout=True)
    for i,route in enumerate(ROUTES):
        pred=case["routes"][route]; tokens=pred["hypothesis_ids"]; A=tr[route+"__greedy__attention"][0,:len(tokens)]
        labels=["EOS" if t==2 else str(t-3) for t in tokens]
        im=heat(axs[i],A,NAMES[i],[f"{j+1}:{v}" for j,v in enumerate(case["source"])],labels,0,1,annotate=False)
        axs[i].set_xlabel("Source position:digit"); axs[i].set_ylabel("Generated token, top to bottom")
    fig.colorbar(im,ax=list(axs),shrink=.8,label="Weight")
    fig.suptitle("Input 0 6 4 4 4 7; target 7 4 4 4 6 0 EOS\nFixed-context panel marks its single context source",fontsize=13)
    save(fig,"07-decoding-attention.png")
    # 8. Score improvements and task-level exact match are visible separately.
    beam=r["beam"]; fig,axs=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    for j,split in enumerate(["test","long_test"]):
        rows=[v for v in beam if v["split"]==split]
        x=[v["width"] for v in rows]
        axs[0].plot(x,[v["exact"] for v in rows],"-o",label=split,color=COLORS[j])
        axs[1].plot(x,[v["mean_log_probability"] for v in rows],"-o",color=COLORS[j])
        axs[2].plot(x,[v["expanded_candidates"] for v in rows],"-o",color=COLORS[j])
    for ax in axs: ax.set(xlabel="Global beam width",xticks=[1,2,4,8])
    axs[0].set(ylabel="Correct sequences / 32",ylim=(0,34),title="Task result"); axs[0].legend()
    axs[1].set(ylabel="Mean selected log probability",title="Model score")
    axs[2].set(ylabel="Expanded next-token candidates",title="Actual search work")
    save(fig,"08-beam-search.png")
    # 9. The four complete paths expose the dependence lost by averaging.
    f=m["feedback"]; fig,axs=plt.subplots(1,3,figsize=(12,3.7),constrained_layout=True)
    for ax,key,title in zip(axs[:2],["sampled_joint","averaged_input_joint"],["Keep the sampled first word","Feed the same average vector"]):
        im=heat(ax,f[key],title,f["second_words"],f["first_words"],0,.5)
        ax.set_xlabel("Second word"); ax.set_ylabel("First word")
    fig.colorbar(im,ax=list(axs[:2]),shrink=.75,label="Joint probability")
    axs[2].bar(["tanh(E[x])","E[tanh(x)]"],[f["tanh_of_average"],f["average_of_tanh"]],color=COLORS[:2])
    axs[2].set(ylim=(0,1),ylabel="Value",title="x is 0 or 2, equally likely")
    save(fig,"09-soft-feedback.png")
    # 10. Exact expectation and the score-function estimator agree.
    s=m["sequence_reward"]; tr=s["optimization"]["trace"]
    fig,axs=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    axs[0].bar(s["paths"],s["probabilities"],color=[COLORS[1],COLORS[2],COLORS[2],COLORS[1]])
    axs[0].set(ylabel="Path probability",ylim=(0,.5),title="Reward 1 for AA or BB")
    x=np.arange(3)
    axs[1].bar(x-.16,s["gradient"],.32,label="Exact derivative",color=COLORS[0])
    axs[1].bar(x+.16,s["expected_baseline_gradient"],.32,label="Score function + baseline",color=COLORS[1])
    axs[1].set_xticks(x,["root","after A","after B"]); axs[1].axhline(0,color="#777",linewidth=.8)
    axs[1].set_ylabel("Expected-reward gradient"); axs[1].legend(fontsize=8)
    axs[2].plot([v["update"] for v in tr],[v["expected_reward"] for v in tr],"-o",ms=3,color=COLORS[1])
    axs[2].set(xlabel="Exact expectation update",ylabel="Expected reward",ylim=(.7,.9),title="20 gradient-ascent steps")
    save(fig,"10-sequence-reward.png")
    paths=sorted(FIG.glob("*.png"))
    return [str(p).replace("\\","/") for p in paths]
if __name__=="__main__":
    print("\n".join(run()))
