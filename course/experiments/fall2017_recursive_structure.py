"""Fall 2017 Recursive NN: exact small computations and structured learning.
Run: python experiments/fall2017_recursive_structure.py
Only NumPy and Matplotlib required. All examples are editorial teaching data.
"""
from __future__ import annotations
from pathlib import Path
import json, copy
import numpy as np

def trees(indices):
    if len(indices)==1:
        return [indices[0]]
    out=[]
    for k in range(1,len(indices)):
        for l in trees(indices[:k]):
            for r in trees(indices[k:]):out.append((l,r))
    return out

def tree_text(t):
    return str(t) if isinstance(t,int) else f"({tree_text(t[0])} {tree_text(t[1])})"

def encode(t,x,p):
    if isinstance(t,int):return {"t":t,"span":(t,t),"h":x[t]}
    l,r=encode(t[0],x,p),encode(t[1],x,p)
    z=np.concatenate([l["h"],r["h"]]); a=p["W"]@z+p["b"]
    return {"t":t,"span":(l["span"][0],r["span"][1]),"l":l,"r":r,"z":z,"a":a,"h":np.tanh(a)}

def internals(n):
    return [] if "l" not in n else internals(n["l"])+internals(n["r"])+[n]

def softmax(z):
    e=np.exp(z-np.max(z));return e/e.sum()

def classification(t,x,p,targets):
    n=encode(t,x,p);loss=0.
    for v in internals(n):
        v["prob"]=softmax(p["A"]@v["h"]+p["c"])
        v["target"]=targets[v["span"]]
        loss-=np.log(v["prob"][v["target"]])
    grad={k:np.zeros_like(a) for k,a in p.items()}
    leafgrad=np.zeros_like(x); contributions=[]
    def down(v,incoming):
        if "l" not in v:
            leafgrad[v["t"]]+=incoming;return
        e=v["prob"].copy();e[v["target"]]-=1
        local=p["A"].T@e
        delta=(incoming+local)*(1-v["h"]**2)
        wterm=np.outer(delta,v["z"])
        grad["W"]+=wterm;grad["b"]+=delta
        grad["A"]+=np.outer(e,v["h"]);grad["c"]+=e
        child=p["W"].T@delta;d=len(delta)
        contributions.append({"span":list(v["span"]),"h":v["h"].tolist(),"probabilities":v["prob"].tolist(),"from_parent":incoming.tolist(),"from_local_head":local.tolist(),"delta":delta.tolist(),"W_contribution":wterm.tolist(),"left_child_gradient":child[:d].tolist(),"right_child_gradient":child[d:].tolist()})
        down(v["l"],child[:d]);down(v["r"],child[d:])
    down(n,np.zeros(x.shape[1]))
    return float(loss),grad,contributions,leafgrad

def finite_difference(f,p,eps=1e-6):
    out={}
    for k,a in p.items():
        g=np.zeros_like(a)
        for idx in np.ndindex(a.shape):
            old=a[idx];a[idx]=old+eps;plus=f(p);a[idx]=old-eps;minus=f(p);a[idx]=old;g[idx]=(plus-minus)/(2*eps)
        out[k]=g
    return out

def scored(t,x,p):
    n=encode(t,x,p)
    return float(sum(p["u"]@v["h"] for v in internals(n))),n

def score_gradient(t,x,p):
    score,n=scored(t,x,p)
    grad={k:np.zeros_like(v) for k,v in p.items()}
    def down(v,incoming):
        if "l" not in v:return
        delta=(incoming+p["u"])*(1-v["h"]**2)
        grad["W"]+=np.outer(delta,v["z"]);grad["b"]+=delta;grad["u"]+=v["h"]
        child=p["W"].T@delta;d=len(delta)
        down(v["l"],child[:d]);down(v["r"],child[d:])
    down(n,np.zeros(x.shape[1]))
    return score,grad

def greedy(x,p):
    forest=[{"t":i,"h":v} for i,v in enumerate(x)];steps=[]
    while len(forest)>1:
        candidates=[]
        for i in range(len(forest)-1):
            h=np.tanh(p["W"]@np.concatenate([forest[i]["h"],forest[i+1]["h"]])+p["b"])
            candidates.append((float(p["u"]@h),h))
        k=int(np.argmax([a[0] for a in candidates]))
        steps.append({"forest":[tree_text(v["t"]) for v in forest],"scores":[v[0] for v in candidates],"chosen":k})
        forest[k:k+2]=[{"t":(forest[k]["t"],forest[k+1]["t"]),"h":candidates[k][1]}]
    return forest[0]["t"],steps

def span_set(t):
    if isinstance(t,int):return set(),[t]
    s1,l1=span_set(t[0]);s2,l2=span_set(t[1]);words=l1+l2
    return s1|s2|{(min(words),max(words))},words

def run(outdir=None):
    if outdir is None:outdir=Path(__file__).resolve().parent/"output/fall2017-recursive-structure"
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    x=np.array([[.2,-.1],[.7,.3],[-.4,.8],[.5,-.6]],dtype=float)
    p={"W":np.array([[.5,-.2,.3,.1],[-.1,.4,.2,.6]]),"b":np.array([.05,-.03]),"A":np.array([[.6,-.4],[-.3,.7]]),"c":np.array([.02,-.01])}
    tree=((0,1),(2,3));targets={(0,1):0,(2,3):1,(0,3):1}
    loss,g,contrib,leaf=classification(tree,x,p,targets)
    numeric=finite_difference(lambda q:classification(tree,x,q,targets)[0],p)
    errors={k:float(np.max(np.abs(g[k]-numeric[k]))) for k in g}
    assert max(errors.values())<1e-7
    assert np.allclose(sum(np.array(v["W_contribution"]) for v in contrib),g["W"])
    # Cross-neighbor matrices: a=very, A=operator of very; b=good, B=operator of good.
    a=np.array([.1,.2]);b=np.array([.4,-.3])
    A=np.array([[2.,0.],[0.,1.]]);B=np.array([[1.,.5],[0.,1.]])
    W=np.array([[.5,0.,.5,0.],[0.,.5,0.,.5]])
    WM=np.concatenate([.5*np.eye(2),.5*np.eye(2)],axis=1)
    cross=np.concatenate([B@a,A@b]);mv_parent=np.tanh(W@cross);P=WM@np.concatenate([A,B],axis=0)
    # Tensor axes here are (output_coordinate, input_coordinate, input_coordinate).
    z=np.array([.2,-.1,.4,.3]);V=np.zeros((2,4,4));V[0,0,2]=.5;V[0,2,0]=.5;V[1,1,3]=1.;V[1,3,1]=1.
    quadratic=np.einsum("i,kij,j->k",z,V,z);linear=W@z
    tensor_parent=np.tanh(quadratic+linear)
    # Deliberately find a reproducible counterexample. This is not a benchmark sample.
    rng=np.random.default_rng(7);alltrees=trees(list(range(4)))
    for attempt in range(500):
        px=rng.normal(0,.6,(4,2))
        pp={"W":rng.normal(0,.7,(2,4)),"b":rng.normal(0,.1,2),"u":rng.normal(0,1,2)}
        gt,steps=greedy(px,pp);scores=np.array([scored(t,px,pp)[0] for t in alltrees]);best=int(np.argmax(scores))
        if tree_text(gt)!=tree_text(alltrees[best]) and scores[best]-scored(gt,px,pp)[0]>.05:break
    else:raise RuntimeError("No greedy counterexample in deterministic search")
    gold_idx=int(np.argmin(scores));gold=alltrees[gold_idx];goldspans=span_set(gold)[0]
    margins=np.array([.2*len(span_set(t)[0]-goldspans) for t in alltrees])
    q=copy.deepcopy(pp);acc={k:np.zeros_like(v) for k,v in q.items()};history=[];reg=1e-4
    def train_state(params):
        state=[score_gradient(t,px,params) for t in alltrees]
        vals=np.array([a[0] for a in state]);k=int(np.argmax(vals+margins))
        hinge=float(vals[k]+margins[k]-vals[gold_idx])
        objective=hinge+.5*reg*sum(float(np.sum(v*v)) for v in params.values())
        grad={key:state[k][1][key]-state[gold_idx][1][key]+reg*params[key] for key in params}
        return objective,hinge,vals,k,grad
    initial=train_state(q)
    first_numeric=finite_difference(lambda q:train_state(q)[0],q)
    margin_errors={k:float(np.max(np.abs(initial[4][k]-first_numeric[k]))) for k in q}
    assert max(margin_errors.values())<1e-7
    for step in range(301):
        objective,hinge,vals,rival,grad=train_state(q)
        history.append({"step":step,"objective":objective,"hinge":hinge,"gold_score":float(vals[gold_idx]),"winner":int(np.argmax(vals)),"loss_augmented_winner":rival})
        if step==300:break
        for k in q:
            acc[k]+=grad[k]**2;q[k]-=.15*grad[k]/(np.sqrt(acc[k])+1e-8)
    final=train_state(q)
    result={
      "description":"Editorial deterministic d=2 examples; one-sentence structured-learning demonstration.",
      "classification":{"tree":tree_text(tree),"x":x.tolist(),"parameters":{k:v.tolist() for k,v in p.items()},"targets":{str(k):v for k,v in targets.items()},"loss_sum_over_three_internal_nodes":loss,"gradient":{k:v.tolist() for k,v in g.items()},"contributions":contrib,"leaf_gradients":leaf.tolist(),"finite_difference_max_abs_error":errors},
      "mv_rnn":{"a_very":a.tolist(),"A_very":A.tolist(),"b_good":b.tolist(),"B_good":B.tolist(),"B_times_a":(B@a).tolist(),"A_times_b":(A@b).tolist(),"concatenation":cross.tolist(),"W":W.tolist(),"preactivation":(W@cross).tolist(),"parent_vector":mv_parent.tolist(),"WM":WM.tolist(),"parent_matrix":P.tolist()},
      "rntn":{"z":z.tolist(),"V_slices":V.tolist(),"linear":linear.tolist(),"quadratic":quadratic.tolist(),"preactivation":(linear+quadratic).tolist(),"parent_vector":tensor_parent.tolist()},
      "greedy_counterexample":{"seed":7,"attempt_index":attempt,"x":px.tolist(),"parameters":{k:v.tolist() for k,v in pp.items()},"trees":[tree_text(t) for t in alltrees],"total_scores":scores.tolist(),"greedy_tree":tree_text(gt),"greedy_score":scored(gt,px,pp)[0],"global_tree":tree_text(alltrees[best]),"global_score":float(scores[best]),"steps":steps},
      "structured_training":{"gold_tree":tree_text(gold),"gold_index":gold_idx,"margin_per_wrong_internal_span":.2,"margins":margins.tolist(),"steps":300,"learning_rate":.15,"optimizer":"AdaGrad","regularization":reg,"initial_objective":initial[0],"initial_hinge":initial[1],"final_objective":final[0],"final_hinge":final[1],"final_scores":final[2].tolist(),"final_winner":tree_text(alltrees[int(np.argmax(final[2]))]),"parameters":{k:v.tolist() for k,v in q.items()},"gradient_finite_difference_error":margin_errors,"history":history}
    }
    (outdir/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    idx=np.arange(5);axes[0].bar(idx-.18,scores,.36,label="Before training");axes[0].bar(idx+.18,final[2],.36,label="After training");axes[0].set_xticks(idx,["T0","T1","T2","T3","T4"]);axes[0].set_ylabel("Sum of internal-node scores");axes[0].set_title(f"Gold tree: T{gold_idx}");axes[0].legend()
    axes[1].plot([h["step"] for h in history],[h["hinge"] for h in history],label="Structured hinge");axes[1].set_xlabel("AdaGrad updates");axes[1].set_ylabel("Loss");axes[1].set_title("One sentence, five candidate trees");axes[1].grid(alpha=.25);fig.tight_layout();fig.savefig(outdir/"structured_learning.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,4,figsize=(12,3))
    limit=max(np.abs(g["W"]).max(),max(np.abs(v["W_contribution"]).max() for v in [{**c,"W_contribution":np.array(c["W_contribution"])} for c in contrib]))
    for ax,c in zip(axes,contrib):
        im=ax.imshow(c["W_contribution"],vmin=-limit,vmax=limit,cmap="coolwarm");ax.set_title("Node "+str(c["span"]));ax.set_xticks(range(4),["L0","L1","R0","R1"])
    axes[3].imshow(g["W"],vmin=-limit,vmax=limit,cmap="coolwarm");axes[3].set_title("Shared W: sum");axes[3].set_xticks(range(4),["L0","L1","R0","R1"]);fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.65);fig.savefig(outdir/"shared_gradient.png",dpi=160,bbox_inches="tight");plt.close(fig)
    print(json.dumps({"output":str(outdir),"classification_loss":loss,"gradient_max_error":max(errors.values()),"greedy_score":result["greedy_counterexample"]["greedy_score"],"global_score":result["greedy_counterexample"]["global_score"],"training_initial_hinge":initial[1],"training_final_hinge":final[1],"gold_tree":tree_text(gold),"final_winner":result["structured_training"]["final_winner"],"mv_parent":mv_parent.tolist(),"rntn_parent":tensor_parent.tolist()},ensure_ascii=False,indent=2))
    return result

if __name__=="__main__":run()
