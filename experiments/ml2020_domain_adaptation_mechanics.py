"""Small numerical experiments for the two ML2020 domain-adaptation TA lectures.
All plotted values are computed here from the displayed inputs.
Run from any directory: python experiments/ml2020_domain_adaptation_mechanics.py
"""
from pathlib import Path
import json, math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/ml2020-domain-adaptation-mechanics"
FIG=ROOT/"assets/experiments/ml2020-domain-adaptation-mechanics"

def mean_mmd(x,y):
    return float(np.sum((x.mean(0)-y.mean(0))**2))

def rbf_mmd(x,y,sigma=1.0):
    def k(a,b):
        return np.exp(-((a[:,None]-b[None,:])**2).sum(-1)/(2*sigma**2))
    return float(k(x,x).mean()+k(y,y).mean()-2*k(x,y).mean())

def coral(x,y):
    a=np.atleast_2d(np.cov(x,rowvar=False,ddof=1))
    b=np.atleast_2d(np.cov(y,rowvar=False,ddof=1))
    return float(((a-b)**2).sum()/(4*x.shape[1]**2))

def cmd(x,y,width=4,K=4):
    ans=np.linalg.norm(x.mean(0)-y.mean(0))/width
    terms=[float(ans)]
    for order in range(2,K+1):
        cx=((x-x.mean(0))**order).mean(0)
        cy=((y-y.mean(0))**order).mean(0)
        term=np.linalg.norm(cx-cy)/(width**order)
        ans+=term;terms.append(float(term))
    return float(ans),terms

def discrepancies():
    x=np.array([[-1.],[1.]])
    y=np.array([[-2.],[2.]])
    a=np.array([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])
    b=np.array([[-1.,-1.],[-1.,-1.],[1.,1.],[1.,1.]])
    return {
        "spread":{"source":x.tolist(),"target":y.tolist(),
                  "linear_mmd_squared":mean_mmd(x,y),
                  "rbf_mmd_squared_biased":rbf_mmd(x,y),
                  "rbf_sigma":1,"coral":coral(x,y),
                  "source_sample_cov":np.atleast_2d(np.cov(x,rowvar=False)).tolist(),
                  "target_sample_cov":np.atleast_2d(np.cov(y,rowvar=False)).tolist(),
                  "cmd_K4":cmd(x,y)[0],"cmd_terms_orders_1_to_4":cmd(x,y)[1]},
        "correlation":{"source":a.tolist(),"target":b.tolist(),
                       "linear_mmd_squared":mean_mmd(a,b),
                       "cmd_K4":cmd(a,b)[0],"coral":coral(a,b),
                       "source_sample_cov":np.cov(a,rowvar=False).tolist(),
                       "target_sample_cov":np.cov(b,rowvar=False).tolist()}}

def confusion():
    z=torch.tensor(math.log(.6/.4),dtype=torch.float64,requires_grad=True)
    p=z.sigmoid()
    correct=-.5*p.log()-.5*(1-p).log()
    correct_grad=torch.autograd.grad(correct,z,retain_graph=True)[0]
    wrong=-p*math.log(.5)-(1-p)*math.log(.5)
    wrong_grad=torch.autograd.grad(wrong,z)[0]
    return {"prob_source":float(p.detach()),"uniform_ce":float(correct.detach()),
            "uniform_ce_logit_gradient":float(correct_grad),"reversed_formula":float(wrong.detach()),
            "reversed_formula_logit_gradient":float(wrong_grad),
            "at_source_prob_0.9":{"D_BCE_logit_gradient":-.1,
                                 "F_minus_BCE_logit_gradient":.1,
                                 "F_uniform_CE_logit_gradient":.4},
            "minus_ln_0.8":-math.log(.8),"minus_log10_0.8":-math.log10(.8)}

def temperatures():
    logits=np.array([4.,2.,0.])
    r={}
    for t in [1,2,4]:
        values=np.exp((logits-logits.max())/t);values/=values.sum()
        r[str(t)]=values.tolist()
    return {"logits":logits.tolist(),"probabilities":r}

def separation():
    shared=np.array([-1.,0.,1.])
    private=shared**2-(shared**2).mean()
    hs=shared/np.linalg.norm(shared)
    hp=private/np.linalg.norm(private)
    residual=np.array([1.,1.,1.]);mask=np.array([1.,0.,1.])
    k=len(residual)
    return {"shared":shared.tolist(),"private":private.tolist(),
            "normalized_shared":hs.tolist(),"normalized_private":hp.tolist(),
            "difference_loss":float(np.dot(hs,hp)**2),
            "same_vector_difference_loss":float(np.dot(hs,hs)**2),
            "reconstruction":{"constant_residual":[1,1,1],"constant_loss":float(np.mean(residual**2)-np.mean(residual)**2),
                              "varying_residual":[1,0,-1],"varying_loss":2/3},
            "pixelda":{"residual":residual.tolist(),"mask":mask.tolist(),"all_pixel_count":k,
                       "masked_pmse":float(np.sum((residual*mask)**2)/k-(residual@mask)**2/k**2)}}

def pseudo_labels():
    p=np.array([[.70,.20,.10],[.65,.25,.10],[.10,.85,.05],
                [.15,.75,.10],[.30,.30,.40],[.31,.31,.38]])
    raw=p.argmax(1);confidence=p.max(1)
    global_top=np.argsort(-confidence,kind="stable")[:3]
    thresholds=np.array([.675,.8,.39])
    ratios=p/thresholds
    winner=ratios.argmax(1)
    accepted=ratios[np.arange(len(p)),winner]>1
    example=np.array([.4,.35,.25]);example_t=np.array([.8,.4,.2])
    costs=np.log(example_t)-np.log(example)
    tau=.6;k=-math.log(tau)
    return {"probabilities":p.tolist(),"raw_labels":raw.tolist(),"confidence":confidence.tolist(),
            "global_top3_indices":global_top.tolist(),
            "class_thresholds":thresholds.tolist(),
            "normalized_scores":ratios.tolist(),"cbst_labels":[int(w) if keep else -1 for w,keep in zip(winner,accepted)],
            "switch_example":{"probabilities":example.tolist(),"thresholds":example_t.tolist(),
                              "normalized_scores":(example/example_t).tolist(),"candidate_costs":costs.tolist(),
                              "raw_label":int(example.argmax()),"cbst_label":int(costs.argmin())},
            "threshold_example":{"tau":tau,"k":k,"p":.7,
                                 "selected_cost":-math.log(.7)-k,"ignored_cost":0.0}}

def exemplar_memory():
    keys=np.array([[1.,0.],[.8,.6],[0.,1.],[-1.,0.]])
    query=np.array([.95,.05]);query/=np.linalg.norm(query)
    beta=.2
    logits=keys@query/beta
    prob=np.exp(logits-logits.max());prob/=prob.sum()
    neighbors=np.argsort(-(keys@query),kind="stable")[:3]
    weights=np.zeros(len(keys));weights[neighbors]=1/3;weights[0]=1
    old=np.array([1.,0.]);new=np.array([.6,.8]);alpha=.8
    intermediate=alpha*old+(1-alpha)*new
    updated=intermediate/np.linalg.norm(intermediate)
    loss=float(-(weights*np.log(prob)).sum())
    return {"keys":keys.tolist(),"query":query.tolist(),"beta":beta,"probabilities":prob.tolist(),
            "neighbors_including_self":neighbors.tolist(),"weights":weights.tolist(),"weight_sum":float(weights.sum()),
            "weighted_target_loss":loss,"exemplar_loss":float(-np.log(prob[0])),
            "neighbor_loss":float(-sum(weights[j]*math.log(prob[j]) for j in neighbors if j!=0)),
            "memory_update":{"old":old.tolist(),"new":new.tolist(),"alpha":alpha,
                             "unnormalized":intermediate.tolist(),"normalized":updated.tolist()}}

def contrastive():
    margin=1.0
    return {"margin":margin,"positive_distance_0.2":.2**2,
            "negative_distance_0.2":max(0.,margin-.2)**2,
            "negative_distance_1.2":max(0.,margin-1.2)**2,
            "unit_KL":{"mu":[1.,-.5],"diagonal_variance":[1.,1.],"KL_to_standard_normal":.5*(1**2+(-.5)**2)}}

def saveplots(results):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
                         "axes.spines.top":False,"axes.spines.right":False})
    fig,axs=plt.subplots(1,3,figsize=(13.5,4.2))
    x=np.array(results["discrepancies"]["spread"]["source"]).ravel()
    y=np.array(results["discrepancies"]["spread"]["target"]).ravel()
    axs[0].scatter(x,[.3]*2,c="#2368ba",s=90,label="Source")
    axs[0].scatter(y,[-.3]*2,c="#df6a30",s=90,marker="x",label="Target")
    axs[0].axvline(0,color="gray",ls=":");axs[0].set(ylim=(-.8,.8),yticks=[],xlabel="Feature value",title="Equal means, different spread");axs[0].legend()
    axs[1].bar(["Linear MMD²","RBF MMD²","CMD (K=4)"],[0,results["discrepancies"]["spread"]["rbf_mmd_squared_biased"],results["discrepancies"]["spread"]["cmd_K4"]],color=["#2368ba","#df6a30","#8c4f96"])
    axs[1].set(title="Computed discrepancies",ylabel="Loss (each has its own scale)")
    spread=results["discrepancies"]["spread"]
    axs[2].bar(["Source","Target"],[spread["source_sample_cov"][0][0],spread["target_sample_cov"][0][0]],color=["#2368ba","#df6a30"])
    axs[2].set(title=f"Sample variance: CORAL = {spread['coral']:.4g}",ylabel="Unbiased sample variance")
    fig.tight_layout();fig.savefig(FIG/"moments.png",dpi=140);plt.close(fig)

    r=results["discrepancies"]["correlation"]
    fig,axs=plt.subplots(1,4,figsize=(14,3.8))
    for j,(key,label,color) in enumerate([("source","Source","#2368ba"),("target","Target","#df6a30")]):
        points=np.array(r[key]); unique,counts=np.unique(points,axis=0,return_counts=True)
        axs[j].scatter(unique[:,0],unique[:,1],s=counts*100,c=color)
        for point,count in zip(unique,counts):axs[j].annotate(f"n={count}",point,xytext=(5,7),textcoords="offset points")
        axs[j].set(xlim=(-1.8,1.8),ylim=(-1.8,1.8),title=label,xlabel="Feature 1",ylabel="Feature 2")
        axs[j].set_aspect("equal")
        cov=np.array(r[key+"_sample_cov"])
        axs[j+2].imshow(cov,vmin=0,vmax=4/3,cmap="Blues")
        for row in range(2):
            for col in range(2):axs[j+2].text(col,row,f"{cov[row,col]:.3f}",ha="center",va="center",color="white" if cov[row,col]>.8 else "black")
        axs[j+2].set(title=label+" covariance",xticks=[0,1],yticks=[0,1])
    fig.suptitle("Same marginal moments: CMD = 0; different correlation: CORAL = 2/9")
    fig.tight_layout();fig.savefig(FIG/"cross-correlation.png",dpi=140);plt.close(fig)

    p=np.linspace(.02,.98,200);q=-.5*np.log(p)-.5*np.log(1-p)
    fig,axs=plt.subplots(1,2,figsize=(12,4.2))
    axs[0].plot(p,q,label="Uniform-target CE");axs[0].axhline(math.log(2),ls="--",c="#df6a30",label="Reversed formula")
    axs[0].scatter([.6],[results["confusion"]["uniform_ce"]],c="black")
    axs[0].set(xlabel="D probability of source",ylabel="Loss",title="The correct loss has a minimum at 0.5");axs[0].legend()
    axs[1].plot(p,p-.5,label="Uniform-target CE")
    axs[1].plot(p,1-p,label="DANN: -BCE on source")
    axs[1].axhline(0,color="gray",ls=":")
    axs[1].set(xlabel="D probability of source",ylabel="Gradient with respect to domain logit",title="Two different feature objectives");axs[1].legend()
    fig.tight_layout();fig.savefig(FIG/"confusion.png",dpi=140);plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(11,4.2))
    r=results["temperatures"]
    positions=np.arange(3)
    for i,t in enumerate(["1","2","4"]):axs[0].bar(positions+(i-1)*.24,r["probabilities"][t],width=.24,label="T="+t)
    axs[0].set(xticks=positions,xticklabels=["Bottle","Mug","Laptop"],ylabel="Probability",title="Same logits [4, 2, 0]");axs[0].legend()
    s=results["separation"]
    axs[1].plot(s["shared"],s["private"],"o-",c="#8c4f96")
    axs[1].axhline(0,c="gray",lw=.5);axs[1].axvline(0,c="gray",lw=.5)
    axs[1].set(xlabel="Shared: h",ylabel="Private: h² - mean(h²)",title="Dot product 0 with deterministic dependence")
    fig.tight_layout();fig.savefig(FIG/"soft-label-and-separation.png",dpi=140);plt.close(fig)

    r=results["pseudo_labels"];p=np.array(r["probabilities"])
    fig,axs=plt.subplots(1,3,figsize=(14,4.5))
    im=axs[0].imshow(p,vmin=0,vmax=1,cmap="Blues")
    for row in range(6):
        for col in range(3):axs[0].text(col,row,f"{p[row,col]:.2f}",ha="center",va="center",color="white" if p[row,col]>.6 else "black")
    axs[0].set(xticks=[0,1,2],xticklabels=["Dog","Cat","Human"],yticks=range(6),yticklabels=[f"pixel {i}" for i in range(6)],title="Toy target probabilities")
    g=np.zeros(6,dtype=int);g[r["global_top3_indices"]]=1
    c=np.array(r["cbst_labels"])>=0
    selected=np.vstack([g,c.astype(int)])
    axs[1].imshow(selected,vmin=0,vmax=1,cmap="Blues",aspect="auto")
    for row in range(2):
        for col in range(6):
            axs[1].text(col,row,str(selected[row,col]),ha="center",va="center",color="white" if selected[row,col] else "black")
    axs[1].set(xticks=range(6),xlabel="Pixel index",yticks=[0,1],yticklabels=["Global top 3","Class thresholds"],title="1 = selected; 0 = ignored")
    ps=np.linspace(.05,.99,150);k=r["threshold_example"]["k"]
    axs[2].plot(ps,-np.log(ps)-k,label="Cost if selected")
    axs[2].axhline(0,c="gray",label="Ignore cost")
    axs[2].axvline(.6,c="#df6a30",ls="--",label="Threshold = exp(-k) = 0.6")
    axs[2].set(xlabel="Winning class probability",ylabel="Objective contribution",title="Negative reward makes selection possible");axs[2].legend(fontsize=8)
    fig.tight_layout();fig.savefig(FIG/"pseudo-labels.png",dpi=140);plt.close(fig)

    r=results["exemplar_memory"]
    fig,axs=plt.subplots(1,2,figsize=(12,4.2))
    idx=np.arange(4)
    axs[0].bar(idx-.18,r["probabilities"],width=.36,label="Softmax probability")
    axs[0].bar(idx+.18,r["weights"],width=.36,label="Training weight")
    axs[0].set(xticks=idx,xlabel="Memory image index",title="Self weight 1; two neighbors each 1/3");axs[0].legend()
    for name,color in [("old","#2368ba"),("new","#df6a30"),("normalized","#8c4f96")]:
        v=np.array(r["memory_update"][name]);axs[1].arrow(0,0,v[0],v[1],width=.008,length_includes_head=True,color=color,label=name)
    circle=plt.Circle((0,0),1,fill=False,ls=":",color="gray");axs[1].add_patch(circle)
    axs[1].set(xlim=(-.15,1.2),ylim=(-.15,1.1),xlabel="Coordinate 1",ylabel="Coordinate 2",title="Momentum update, then L2 normalization")
    axs[1].set_aspect("equal");axs[1].legend()
    fig.tight_layout();fig.savefig(FIG/"exemplar-memory.png",dpi=140);plt.close(fig)

    d=np.linspace(0,2,200)
    fig,ax=plt.subplots(figsize=(7.8,4.2))
    ax.plot(d,d*d,label="Same person: d²")
    ax.plot(d,np.maximum(0,1-d)**2,label="Different person: max(0,1-d)²")
    ax.axvline(1,color="gray",ls=":")
    ax.set(xlabel="Embedding distance",ylabel="Contrastive loss",title="SPGAN pair constraint, margin = 1");ax.legend()
    fig.tight_layout();fig.savefig(FIG/"contrastive.png",dpi=140);plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    r={"kind":"computed teaching examples",
       "discrepancies":discrepancies(),"confusion":confusion(),
       "temperatures":temperatures(),"separation":separation(),
       "pseudo_labels":pseudo_labels(),"exemplar_memory":exemplar_memory(),
       "contrastive":contrastive()}
    assert r["discrepancies"]["spread"]["linear_mmd_squared"]==0
    assert math.isclose(r["discrepancies"]["spread"]["coral"],9)
    assert r["discrepancies"]["correlation"]["cmd_K4"]==0
    assert math.isclose(r["discrepancies"]["correlation"]["coral"],2/9)
    assert math.isclose(r["confusion"]["uniform_ce_logit_gradient"],.1)
    assert r["confusion"]["reversed_formula_logit_gradient"]==0
    assert r["pseudo_labels"]["cbst_labels"]==[0,-1,1,-1,2,-1]
    assert math.isclose(r["exemplar_memory"]["weight_sum"],5/3)
    saveplots(r)
    (OUT/"results.json").write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(r,ensure_ascii=False,indent=2))
    return r

if __name__=="__main__":main()
