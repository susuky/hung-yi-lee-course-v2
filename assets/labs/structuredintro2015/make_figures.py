"""Figures use the current notebook result, including changed parameters."""
from pathlib import Path
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft JhengHei","DejaVu Sans"],"axes.unicode_minus":False,
 "font.size":10,"axes.titlesize":12,"figure.dpi":130,"savefig.dpi":160,"axes.spines.top":False,"axes.spines.right":False})
BLUE="#2463a8";ORANGE="#db752b";GREEN="#2a8c69";RED="#bc4152";GRAY="#8795a5"
def save(fig,out,name):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/name,bbox_inches="tight",facecolor="white");plt.close(fig)
    return str(out/name)
def new(n=1,width=10,height=4.5):
    fig,axes=plt.subplots(1,n,figsize=(width,height),layout="constrained")
    return fig,np.atleast_1d(axes)
def matrix(ax,a,title,rows=None,cols=None,limit=None):
    a=np.asarray(a,float);v=float(np.abs(a).max()) if limit is None else limit
    if not v:v=1
    im=ax.imshow(a,cmap="RdBu_r",vmin=-v,vmax=v,aspect="auto")
    for (i,j),x in np.ndenumerate(a):ax.text(j,i,f"{x:g}",ha="center",va="center",fontsize=9,color="white" if abs(x)>.65*v else "#172434")
    ax.set_title(title)
    ax.set_xticks(range(a.shape[1]),cols if cols else range(a.shape[1]))
    ax.set_yticks(range(a.shape[0]),rows if rows else range(a.shape[0]))
    return im
def first_figures(result,out):
    g=result["groups"];paths=[]
    fig,ax=new(2)
    for k,r in enumerate(g["score_and_search_counts"]["rows"]):
        ax[k].barh(r["candidates"],r["source_scores"],color=[GREEN,BLUE,BLUE,BLUE])
        ax[k].invert_yaxis();ax[k].axvline(0,color=GRAY,lw=.8);ax[k].set_xlabel("F(x, y)");ax[k].set_title(r["x"])
        ax[k].bar_label(ax[k].containers[0],fmt="%g",padding=3);ax[k].margins(x=.16)
    paths.append(save(fig,out,"01-original-candidate-scores.png"))
    r=g["translation_features"];fig,ax=new(2,width=12,height=5.1)
    labels=[q["y"] for q in r["rows"]]
    matrix(ax[0],[q["features"] for q in r["rows"]],"Feature values",labels,[f"phi{j}" for j in range(1,7)])
    ys=np.arange(len(labels));pos=np.zeros(len(labels));neg=pos.copy()
    colors=plt.cm.Set2(np.linspace(0,1,6))
    for j in range(6):
        values=np.array([q["contributions"][j] for q in r["rows"]]);left=np.where(values>=0,pos,neg)
        ax[1].barh(ys,values,left=left,color=colors[j],label=f"w{j+1} phi{j+1}")
        pos+=np.maximum(values,0);neg+=np.minimum(values,0)
    ax[1].set_yticks(ys,labels);ax[1].invert_yaxis();ax[1].axvline(0,color=GRAY,lw=.8)
    ax[1].plot([q["score"] for q in r["rows"]],ys,"kd",label="Total",ms=5)
    ax[1].set_title("Contributions and total");ax[1].set_xlabel("Score contribution")
    ax[1].legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=3,fontsize=8)
    paths.append(save(fig,out,"02-translation-feature-contributions.png"))
    r=g["summary_subsets"];fig,ax=new(1,width=10,height=6.8);a=ax[0]
    labels=[",".join(q["selected"]) or "empty" for q in r["rows"]];scores=[q["score"] for q in r["rows"]]
    a.barh(labels,scores,color=[GREEN if i==r["prediction_index"] else BLUE for i in range(16)])
    a.invert_yaxis();a.axvline(0,color=GRAY,lw=.7);a.set_title("All 16 summary subsets");a.set_xlabel("Current weighted score")
    a.bar_label(a.containers[0],fmt="%.2f",padding=3,fontsize=9);a.margins(x=.15)
    paths.append(save(fig,out,"03-summary-sixteen-subsets.png"))
    r=g["ranking_orders"];fig,ax=new(2,width=10,height=5)
    labels=["".join(q["order"]) for q in r["rows"]]
    ax[0].barh(labels,[q["score"] for q in r["rows"]],color=[GREEN if i==r["prediction_index"] else BLUE for i in range(6)])
    ax[0].invert_yaxis();ax[0].set_xlabel("Model score");ax[0].set_title("Current ranking preference")
    ax[0].bar_label(ax[0].containers[0],fmt="%.2f",padding=3);ax[0].margins(x=.15)
    ax[1].barh(labels,[q["average_precision"] for q in r["rows"]],color=ORANGE)
    ax[1].invert_yaxis();ax[1].set_xlim(0,1.14);ax[1].set_xlabel("Average precision");ax[1].set_title("Binary relevance labels")
    ax[1].bar_label(ax[1].containers[0],fmt="%.4f",padding=3)
    paths.append(save(fig,out,"04-ranking-score-and-ap.png"))
    fig,ax=new(2,width=11,height=4.7)
    for i,key in enumerate(["ap_original_order","ap_reverse_order"]):
        q=g[key];ranks=[r["rank"] for r in q["rows"]];ps=[r["precision"] for r in q["rows"]]
        a=ax[i];a.step(ranks,ps,where="post",color=BLUE)
        chosen=[r for r in q["rows"] if r["relevant"]];a.scatter([r["rank"] for r in chosen],[r["precision"] for r in chosen],color=ORANGE,zorder=4,label="Relevant document")
        a.set_ylim(-.03,1.08);a.set_xlim(.7,len(ranks)+.3);a.set_xticks(ranks);a.set_xlabel("Rank");a.set_ylabel("Precision at rank")
        ap="N/A" if q["average_precision"] is None else f'{q["average_precision"]:.6f}'
        roc="N/A" if q["roc_area"] is None else f'{q["roc_area"]:.6f}'
        a.set_title(("Original order" if i==0 else "Reverse order")+f"\nAP={ap}; ROC area={roc}");a.legend(loc="lower right",fontsize=8)
    paths.append(save(fig,out,"05-ap-and-roc-ordering.png"))
    fig,ax=new(1,width=8,height=4.7);a=ax[0];r=g["search_growth"]
    a.plot([q["n"] for q in r],[q["log10_subsets"] for q in r],"-o",ms=3,label="Subsets: log10(2^n)",color=BLUE)
    a.plot([q["n"] for q in r],[q["log10_permutations"] for q in r],"-s",ms=3,label="Orders: log10(n!)",color=ORANGE)
    a.set_xlabel("Number of items n");a.set_ylabel("Log10 candidate count");a.set_title("How candidate spaces grow");a.legend();a.xaxis.set_major_locator(MaxNLocator(integer=True))
    paths.append(save(fig,out,"06-search-space-growth.png"))
    return paths
def second_figures(result,out):
    g=result["groups"];paths=[]
    q=g["geometric_updates"];run=q["baseline"];scale=run["scale"]
    fig,ax=new(2,width=11,height=5)
    markers=["o","*"];colors=[BLUE,ORANGE]
    for i,e in enumerate(q["examples"]):
        fs=np.array(e["features"])*scale
        ax[0].scatter(fs[:,0],fs[:,1],marker=markers[i],c=colors[i],s=65 if i==0 else 115,label=f"Input {i}")
        ax[0].scatter(*fs[e["gold"]],s=210,facecolors="none",edgecolors=RED,lw=1.6)
        for j,v in enumerate(fs):ax[0].annotate(f"{i}:{j}",v,xytext=(5,7 if i==0 else -14),textcoords="offset points",fontsize=8)
    ax[0].axhline(0,color=GRAY,lw=.6);ax[0].axvline(0,color=GRAY,lw=.6);ax[0].set_xlabel("phi1");ax[0].set_ylabel("phi2");ax[0].set_title("Chosen feature coordinates (gold circled)");ax[0].legend();ax[0].margins(.22);ax[0].set_aspect("equal",adjustable="datalim")
    weights=np.array([[0,0]]+[r["weight_after"] for r in run["updates"]])
    ax[1].plot(weights[:,0],weights[:,1],"-o",color=GREEN)
    for k,v in enumerate(weights):ax[1].annotate(str(k),v,xytext=(5,5),textcoords="offset points")
    ax[1].set_xlabel("w1");ax[1].set_ylabel("w2");ax[1].set_title(f"Parameter path: {run['update_count']} mistakes");ax[1].margins(.2);ax[1].set_aspect("equal",adjustable="datalim")
    paths.append(save(fig,out,"07-geometric-updates.png"))
    fig,ax=new(2,width=11,height=4.8);rows=q["proof_bounds"];ks=[r["update"] for r in rows]
    ax[0].plot(ks,[r["projection"] for r in rows],"-o",label="u dot w",color=BLUE)
    ax[0].plot(ks,[r["projection_lower"] for r in rows],"--s",label="k delta",color=ORANGE);ax[0].set_title("Projection lower bound");ax[0].set_ylabel("Projection")
    ax[1].plot(ks,[r["squared_norm"] for r in rows],"-o",label="||w||^2",color=BLUE)
    ax[1].plot(ks,[r["squared_norm_upper"] for r in rows],"--s",label="k R^2",color=ORANGE);ax[1].set_title("Squared-norm upper bound");ax[1].set_ylabel("Squared norm")
    for a in ax:a.set_xlabel("Mistake count k");a.set_xticks(ks);a.legend()
    paths.append(save(fig,out,"08-perceptron-proof-bounds.png"))
    h=g["retained_angle_and_average"];rows=h["angle_rows"];ks=[r["update"] for r in rows]
    fig,ax=new(1,width=8,height=4.8);a=ax[0]
    a.plot(ks,[r["cosine"] for r in rows],"-o",label="Actual cosine",color=BLUE)
    a.plot(ks,[r["cosine_lower"] for r in rows],"--s",label="Proved lower bound",color=ORANGE)
    a.set_xticks(ks);a.set_ylim(0,1.07);a.set_xlabel("Mistake count");a.set_ylabel("Cosine");a.set_title("The lower bound grows; the actual cosine can fall");a.legend()
    paths.append(save(fig,out,"09-angle-and-lower-bound.png"))
    fig,ax=new(2,width=11,height=4.8);weights=np.array(h["result"]["weight_after_every_example"]);cum=np.cumsum(weights,axis=0)/np.arange(1,len(weights)+1)[:,None]
    for j in range(2):
        ax[0].plot(np.arange(1,len(weights)+1),weights[:,j],"-o",ms=3,label=f"w{j+1}")
        ax[0].plot(np.arange(1,len(weights)+1),cum[:,j],"--",label=f"average w{j+1}")
    ax[0].set_xlabel("Presented example");ax[0].set_title("Average after every example");ax[0].legend(fontsize=8)
    v=h["separate_voted_example"];ax[1].bar(["A","B"],v["vote_counts"],color=[BLUE,ORANGE]);ax[1].set_ylabel("Votes")
    ax[1].set_title(f"Vote selects {'AB'[v['voted_prediction']]}\nAverage weight={v['average_weight'][0]:.4g}; selects {'AB'[v['average_prediction']]}");ax[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    paths.append(save(fig,out,"10-averaging-and-voting.png"))
    t=g["zero_loss_ties"]["result"];fig,ax=new(2,width=11,height=4.8)
    ws=np.array([[0,0]]+[r["weight_after"] for r in t["updates"]]);ax[0].plot(ws[:,0],ws[:,1],"-o",color=BLUE)
    for i,v in enumerate(ws):ax[0].annotate(str(i),v,xytext=(6,5),textcoords="offset points")
    ax[0].set_xlabel("w1");ax[0].set_ylabel("w2");ax[0].set_title("Tie-driven updates");ax[0].margins(.2)
    trs=t["trace"];ax[1].plot(range(len(trs)),[r["perceptron_loss"] for r in trs],"-o",color=ORANGE)
    for i,r in enumerate(trs):ax[1].annotate(f"pred={r['prediction_index']}",(i,r["perceptron_loss"]),xytext=(0,10),ha="center",textcoords="offset points")
    ax[1].set_ylim(-.15,.35);ax[1].set_xticks(range(len(trs)));ax[1].set_xlabel("Presentation");ax[1].set_title("Zero loss at all three presentations")
    paths.append(save(fig,out,"11-zero-loss-and-ties.png"))
    q=g["oracle_cross_term"];fig,ax=new(2,width=10,height=4.8)
    ax[0].bar(q["candidates"],q["scores"],color=[GREEN,BLUE,ORANGE]);ax[0].set_xticks(range(3),["Gold","Exact maximum","Subset output"]);ax[0].set_ylabel("Score");ax[0].set_title("Three candidate scores")
    r=q["rows"];x=np.arange(2);ax[1].bar(x-.16,[z["squared_norm_after"] for z in r],.32,label="Updated norm^2",color=BLUE)
    ax[1].bar(x+.16,[z["old_norm_plus_delta_norm"] for z in r],.32,label="Old norm^2 + delta norm^2",color=ORANGE)
    ax[1].set_xticks(x,["Exact","Subset"]);ax[1].set_title("Cross term determines the inequality");ax[1].legend(loc="upper left",fontsize=8)
    paths.append(save(fig,out,"12-inference-cross-term.png"))
    q=g["trigram_feature_update"];r=q["rows"];fig,ax=new(1,width=11,height=6);a=ax[0];y=np.arange(len(r))
    a.barh(y-.23,[z["gold_count"] for z in r],.23,label="Gold",color=GREEN);a.barh(y,[z["predicted_count"] for z in r],.23,label="Predicted",color=ORANGE);a.barh(y+.23,[z["update"] for z in r],.23,label="Update",color=BLUE)
    a.set_yticks(y,[z["feature"] for z in r]);a.invert_yaxis();a.axvline(0,color=GRAY,lw=.6);a.set_xlabel("Count / count difference")
    a.set_title("Trigram and emission feature counts");a.legend(loc="lower right")
    paths.append(save(fig,out,"13-trigram-feature-update.png"))
    q=g["multiclass_blocks"];fig,ax=new(2,width=10,height=4)
    lim=float(np.max(np.abs([q["W"],q["updated_W"]])))
    matrix(ax[0],q["W"],"Class weights before",["class0","class1","class2"],["x1","x2"],lim)
    matrix(ax[1],q["updated_W"],"Class weights after one update",["class0","class1","class2"],["x1","x2"],lim)
    paths.append(save(fig,out,"14-multiclass-block-update.png"))
    q=g["inseparable_first_pass"];r=q["result"]["trace"];fig,ax=new(1,width=8,height=4.6);a=ax[0]
    a.step(range(len(r)+1),[0]+[z["weight_after"][0] for z in r],where="post",color=BLUE);a.scatter(range(1,len(r)+1),[z["weight_after"][0] for z in r],color=ORANGE)
    a.set_xticks(range(len(r)+1));a.set_ylim(-.15,1.3);a.set_xlabel("Presented example");a.set_ylabel("Weight");a.set_title("Contradictory labels keep producing updates")
    paths.append(save(fig,out,"15-inseparable-repeated-passes.png"))
    q=g["ramp_losses"];b=q["before"];a=q["after"];fig,ax=new(2,width=11,height=4.8);x=np.arange(3)
    ax[0].bar(x-.18,b["scores"],.36,label="Before",color=BLUE);ax[0].bar(x+.18,a["scores"],.36,label="After",color=ORANGE)
    ax[0].set_xticks(x,["candidate0","candidate1","candidate2"]);ax[0].set_ylabel("Score");ax[0].set_title(f"One local ramp3 step, eta={q['eta']:g}");ax[0].legend()
    names=["perceptron_loss","hinge_loss","ramp1","ramp2","ramp3"];labels=["Perceptron","Hinge","Ramp1","Ramp2","Ramp3"]
    ax[1].barh(labels,[b[k] for k in names],color=BLUE);ax[1].axvline(b["prediction_cost"],color=RED,ls="--",label="Predicted task cost")
    ax[1].invert_yaxis();ax[1].set_title("Losses before the update");ax[1].legend(fontsize=8)
    paths.append(save(fig,out,"16-structured-losses.png"))
    paths.append(saved_grid_figure(g["saved_inference"],out))
    q=g["saved_inference"];r=q["all_saved_test_metrics"];fig,ax=new(2,width=12,height=6.5)
    names=[f"{z['seed']} {z['method'].replace('_perceptron','')} {z['estimate']}" for z in r]
    ax[0].barh(names,[z["map_pixel_accuracy"] for z in r],color=BLUE);ax[0].invert_yaxis();ax[0].set_xlim(0,1);ax[0].set_title("Saved test MAP pixel accuracy")
    ax[1].barh(names,[z["nll"] for z in r],color=ORANGE);ax[1].invert_yaxis();ax[1].set_title("Saved test mean negative log-likelihood")
    ax[1].set_xlabel("NLL");ax[0].set_xlabel("Accuracy")
    paths.append(save(fig,out,"18-saved-model-metrics.png"))
    return paths

def saved_grid_figure(q,out):
    fig,axs=plt.subplots(1,5,figsize=(12,3.2),layout="constrained")
    panels=[("Noisy input",q["input"]),("Gold",q["gold"]),("MAP",q["prediction"]),("Marginal >= .5",q["marginal_prediction"]),("Pixel probability",q["marginal_probability"])]
    for a,(name,values) in zip(axs,panels):
        vals=np.asarray(values,float).reshape(3,3)
        if name!="Pixel probability":vals=(vals+1)/2
        a.imshow(vals,cmap="gray",vmin=0,vmax=1);a.set_title(name);a.set_xticks([]);a.set_yticks([])
        for (i,j),v in np.ndenumerate(vals):a.text(j,i,f"{v:.2f}" if name=="Pixel probability" else str(int(v)),ha="center",va="center",color="white" if v<.5 else "#102a43",fontsize=8)
    fig.suptitle(f"Saved model: seed {q['seed']}, test row {q['test_index']}, {q['method']} / {q['estimate']}",fontsize=10)
    return save(fig,out,"17-saved-grid-inference.png")
