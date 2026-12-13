"""Figures for the saved Dependency Parsing 2020 experiment; no training."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path as MPath
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/dependency-parsing-2020"
FIG=ROOT/"assets/diagrams/dependency-parsing-2020"
C={"blue":"#23689b","orange":"#d78427","green":"#25806d","red":"#b94b51","purple":"#7755a1"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","figure.facecolor":"#fbfaf6","axes.facecolor":"#fbfaf6","savefig.facecolor":"#fbfaf6"})
def read(name): return json.loads((OUT/name).read_text(encoding="utf8"))
def save(fig,name):
    FIG.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/(name+".png"),dpi=150,bbox_inches="tight")
    plt.close(fig)
    return str((FIG/(name+".png")).relative_to(ROOT)).replace("\\","/")
def draw_tree(ax,words,heads,title,gold=None,scores=None,fontsize=10):
    n=len(words);mx=1
    for d in range(1,n):
        h=int(heads[d]);height=.45+.22*abs(h-d)+(0.12 if h>d else 0)
        mx=max(mx,height)
        path=MPath([(h,0),(h,height),(d,height),(d,0)],[MPath.MOVETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4])
        col=C["blue"] if gold is None else (C["green"] if h==gold[d] else C["red"])
        ax.add_patch(FancyArrowPatch(path=path,arrowstyle="-|>",mutation_scale=11,lw=1.6,color=col))
        if scores is not None:
            ax.text((h+d)/2,.75*height+.035,f"{scores[d][h]:g}",ha="center",fontsize=10,color=col,bbox={"facecolor":"#fbfaf6","edgecolor":"none","pad":1})
    for i,w in enumerate(words):
        ax.plot(i,0,"o",color="#24354b",ms=3)
        ax.text(i,-.12,w,ha="center",va="top",fontsize=fontsize)
        ax.text(i,-.31,str(i),ha="center",va="top",fontsize=9,color="#6a6a6a")
    ax.set_xlim(-.45,n-.55);ax.set_ylim(-.48,mx+.45);ax.axis("off");ax.set_title(title,loc="left",pad=5)
def make_figures():
    m=read("mechanisms.json");r=read("results.json");tr=read("training.json")
    cases=read("cases.json");ev=r["evaluation"]["final"]["test"];paths=[]
    fig,axs=plt.subplots(2,2,figsize=(11,7.3),constrained_layout=True)
    cy=m["trees"]["cycle"];st=m["trees"]["root_star"]
    draw_tree(axs[0,0],["ROOT","w1","w2","w3"],cy["greedy"]["heads"],"Independent heads: score 15, with a cycle",scores=cy["scores"])
    draw_tree(axs[0,1],["ROOT","w1","w2","w3"],cy["arborescence"],"Best rooted tree: score 12",scores=cy["scores"])
    draw_tree(axs[1,0],["ROOT","w1","w2"],st["arborescence"],"Rooted tree: score 11, two ROOT children",scores=st["scores"])
    draw_tree(axs[1,1],["ROOT","w1","w2"],st["single_root"],"Exactly one ROOT child: score 9",scores=st["scores"])
    paths.append(save(fig,"01-tree-constraints"))
    b=m["biaffine"];fig,axs=plt.subplots(1,2,figsize=(10.5,4.2),constrained_layout=True)
    p=np.array(b["probabilities"]);x=np.arange(3)
    axs[0].bar(x,p,color=[C["blue"],C["green"],C["blue"]])
    for i,v in enumerate(p):axs[0].text(i,v+.015,f"{v:.4f}",ha="center")
    axs[0].set(xticks=x,xticklabels=["head 0","head 1 (gold)","head 2"],ylim=(0,.55),ylabel="Head probability",title="Softmax over candidate heads")
    g=np.array(b["gradient_U"]);bound=abs(g).max();im=axs[1].imshow(g,cmap="RdBu_r",vmin=-bound,vmax=bound)
    for i in range(2):
        for j in range(2):axs[1].text(j,i,f"{g[i,j]:+.4f}",ha="center",va="center",color="white" if abs(g[i,j])>.55*bound else "#18202a")
    axs[1].set(xticks=[0,1],yticks=[0,1],xlabel="Dependent feature",ylabel="Head feature",title="Gradient of U")
    fig.colorbar(im,ax=axs[1],label="d loss / d U",shrink=.85)
    fig.suptitle(f"Update U and head bias, lr=0.1: loss {b['loss']:.6f} -> {b['loss_after']:.6f}",fontsize=12)
    paths.append(save(fig,"02-biaffine-gradient"))
    z=m["normalization"];fig,axs=plt.subplots(1,2,figsize=(11,4.2),constrained_layout=True);x=np.arange(3);w=.35
    for j,(key,col) in enumerate([("local",C["blue"]),("global",C["orange"])]):
        vals=z[key];bars=axs[0].bar(x+(j-.5)*w,vals,w,label=key,color=col)
        axs[0].bar_label(bars,fmt="%.3f",padding=3,fontsize=9)
        axs[1].bar(x+(j-.5)*w,z[key+"_gradient_completions"],w,label=key,color=col)
    for ax in axs:ax.set_xticks(x,["A -> x","A -> y","B -> z"]);ax.legend(frameon=False)
    axs[0].set(ylabel="Complete-path probability",ylim=(0,.85),title="Same raw completion scores: 3, 2, 0")
    axs[1].axhline(0,color="#aaa",lw=.8);axs[1].set(ylabel="Gradient for completion score",title="Gold path is A -> x")
    paths.append(save(fig,"03-local-global"))
    ts=m["transitions"];fig,axs=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    for key,col,label in [("arc_standard",C["blue"],"Arc-standard"),("stack_pointer",C["orange"],"Stack-Pointer")]:
        trace=ts[key]["trace"];height=[1]+[len(t["stack_after"]) for t in trace]
        axs[0].step(np.arange(len(height)),height,where="post",label=label,color=col,linestyle="--" if key=="stack_pointer" else "-",linewidth=2.2 if key=="arc_standard" else 1.8)
        axs[0].plot(np.arange(len(height)),height,"o",ms=4,color=col,markerfacecolor="#fbfaf6" if key=="stack_pointer" else col)
    axs[0].set(xlabel="Action number",ylabel="Stack size including ROOT",title="Two oracle traces for the same six words",xticks=range(0,14,2));axs[0].legend(frameon=False,loc="upper left")
    draw_tree(axs[1],["ROOT","w1","w2","w3","w4"],ts["nonprojective"]["heads"],"Crossing arcs: 1 -> 3 and 2 -> 4")
    paths.append(save(fig,"04-transition-traces"))
    hist=tr["history"];fig,axs=plt.subplots(1,2,figsize=(11.5,4.6),constrained_layout=True)
    loss=[a for a in hist if "loss" in a]
    for k,col in [("loss",C["purple"]),("arc_loss",C["blue"]),("label_loss",C["orange"])]:
        axs[0].plot([a["step"] for a in loss],[a[k] for a in loss],"-o",label=k,ms=4,color=col)
    axs[0].set(xlabel="Adam update",ylabel="Mean token cross-entropy",title="Logged minibatch cross-entropy")
    axs[0].legend(frameon=False)
    mon=[a for a in hist if "monitor" in a]
    for split,col in [("train",C["blue"]),("dev",C["orange"])]:
        for metric,style in [("uas","-"),("las","--")]:
            axs[1].plot([a["step"] for a in mon],[100*a["monitor"][split]["without_punct"][metric] for a in mon],style+"o",color=col,label=split+" "+metric.upper(),ms=3)
    axs[1].set(xlabel="Adam update",ylabel="Greedy attachment score (%)",ylim=(0,101),title="Punctuation excluded; provided UPOS")
    axs[1].legend(frameon=False,fontsize=9)
    paths.append(save(fig,"05-training"))
    modes=["greedy","mst","single_root"];names=["Independent","Rooted MST","One-root MST"]
    fig,axs=plt.subplots(1,2,figsize=(11.6,4.7),constrained_layout=True);x=np.arange(3);w=.34
    for j,(metric,col) in enumerate([("head_correct",C["blue"]),("labeled_correct",C["orange"])]):
        vals=[ev[k]["without_punct"][metric] for k in modes];bars=axs[0].bar(x+(j-.5)*w,vals,w,color=col,label="Head correct" if j==0 else "Head + relation correct");axs[0].bar_label(bars,padding=3)
    axs[0].set(xticks=x,xticklabels=names,ylabel="Correct words / 751",ylim=(0,751),title="Fixed model, three decoding rules");axs[0].legend(frameon=False,fontsize=9,loc="upper center")
    vals=[ev[k]["valid_single_root_trees"] for k in modes];bars=axs[1].bar(x,vals,color=[C["blue"],C["orange"],C["green"]]);axs[1].bar_label(bars,padding=3)
    axs[1].set(xticks=x,xticklabels=names,ylabel="Valid one-root trees / 128",ylim=(0,145),title="Structure changes more than word accuracy")
    paths.append(save(fig,"06-decoding-results"))
    for kind,num,title in [("harm","07","A legal tree can lower head accuracy"),("error","08","A legal tree can still attach every word incorrectly")]:
        ca=cases["cases"][kind];data=ca["data"];words=["ROOT"]+data["forms"];gold=data["heads"]
        modes2=["gold","greedy","single_root"] if kind=="harm" else ["gold","single_root"]
        fig,axs=plt.subplots(len(modes2),1,figsize=(12,2.5*len(modes2)),constrained_layout=True)
        for ax,mode in zip(np.atleast_1d(axs),modes2):
            heads=gold if mode=="gold" else ca["predictions"][mode]["heads"]
            correct=sum(a==b for a,b in zip(heads[1:],gold[1:]));score="" if mode=="gold" else f", raw score {ca['predictions'][mode]['score']:.4f}"
            draw_tree(ax,words,heads,f"{mode}: {correct}/{len(gold)-1} heads correct{score}",None if mode=="gold" else gold)
        fig.suptitle(f"Test index {ca['test_index']} (zero-based): {title}\nGreen = gold head; red = different head",fontsize=12)
        paths.append(save(fig,num+"-"+kind+"-case"))
    sem=b["semantic"];fig,ax=plt.subplots(figsize=(8.5,4),constrained_layout=True);x=np.arange(3)
    for j,(key,col) in enumerate([("softmax",C["blue"]),("sigmoid",C["orange"])]):
        bars=ax.bar(x+(j-.5)*.36,sem[key],.36,color=col,label=key);ax.bar_label(bars,fmt="%.3f",padding=3)
    ax.axhline(.5,color="#777",ls="--",lw=1,label="Sigmoid threshold 0.5")
    ax.set(xticks=x,xticklabels=["candidate 0","candidate 1","candidate 2"],ylim=(0,1.06),ylabel="Probability",title="Edge logits [2, 1, -2]: one head or several edges?")
    ax.legend(frameon=False,loc="upper right",fontsize=9)
    paths.append(save(fig,"09-semantic-edges"))
    st=ts["stack_lstm"];fig,ax=plt.subplots(figsize=(9.5,4.3),constrained_layout=True)
    names=["A","A then B","A, B, pop B, C","A then B then C"]
    vals=np.array([st[k][0] for k in ["after_A","after_AB","pop_then_C","without_pop_ABC"]]);x=np.arange(4)
    for j,col in enumerate([C["blue"],C["orange"]]):
        bars=ax.bar(x+(j-.5)*.34,vals[:,j],.34,label=f"hidden coordinate {j}",color=col)
        ax.bar_label(bars,fmt="%.4f",padding=3,fontsize=9)
    ax.set(xticks=x,xticklabels=names,ylabel="Hidden-state value",ylim=(0,.43),title="Fixed LSTM cell: a stack pop restores the earlier state")
    ax.legend(frameon=False,loc="upper left",fontsize=9)
    paths.append(save(fig,"10-stack-lstm"))
    (OUT/"figures.json").write_text(json.dumps({"figures":paths,"source":"saved results; no training performed by this module"},ensure_ascii=False,indent=2),encoding="utf8")
    return paths
if __name__=="__main__":print(json.dumps(make_figures(),ensure_ascii=False),flush=True)
