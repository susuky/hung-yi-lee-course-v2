"""CPU examples for the 2025 model-merging and model-editing lectures.
Run from project root:
.qa/torch-env/Scripts/python.exe experiments/morning-modelupdates2026-examples.py
Only NumPy, PyTorch and Matplotlib are required. No model/data downloads.
"""
from pathlib import Path
import json, itertools, platform, time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/morning-modelupdates2026"
FIG = ROOT / "assets/experiments/morning-modelupdates2026"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
plt.rcParams.update({"font.size":11, "axes.spines.top":False,
                     "axes.spines.right":False, "savefig.dpi":160})
BLUE, ORANGE, GREEN, RED = "#2865a8", "#e58b32", "#218568", "#bb4c55"

def serial(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, torch.Tensor): return x.detach().cpu().tolist()
    if isinstance(x, dict): return {k:serial(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [serial(v) for v in x]
    return x

def saveplot(fig,name):
    fig.savefig(FIG/name, bbox_inches="tight")
    plt.close(fig)

def mse(w,xy):
    X,y=xy
    return float(np.mean((X@w-y)**2))

def train_linear(X,y,w0,steps=500,lr=.1):
    w=w0.copy()
    trace=[]
    for step in range(steps+1):
        if step%25==0:
            trace.append({"step":step,"loss":.5*mse(w,(X,y)),"weights":w.copy()})
        if step<steps:
            grad=X.T@(X@w-y)/len(X)
            w-=lr*grad
    return w,trace

def ties(deltas, keep):
    """Equal-weight Algorithm 1 arithmetic; keep is a coordinate count.
    Exactly zero total elects zero here; no selected nonzero entry -> zero.
    Examples below use unambiguous nonzero elections.
    """
    trimmed=np.zeros_like(deltas)
    for i,row in enumerate(deltas):
        idx=np.argsort(-np.abs(row),kind="stable")[:keep]
        trimmed[i,idx]=row[idx]
    elected=np.sign(trimmed.sum(axis=0))
    selected=(np.sign(trimmed)==elected)&(trimmed!=0)&(elected!=0)
    count=selected.sum(axis=0)
    merged=np.divide((trimmed*selected).sum(axis=0),count,
                     out=np.zeros(trimmed.shape[1]),where=count>0)
    return merged,{"trimmed":trimmed,"sum":trimmed.sum(axis=0),
                   "elected":elected,"selected":selected,"count":count}

def merging():
    w0=np.array([1.,2.,-1.])
    target=np.array([3.,1.,2.])
    sets={}
    seeds={"train":1101,"dev":2201,"test":3301}
    sizes={"train":128,"dev":128,"test":512}
    for split,seed in seeds.items():
        rng=np.random.default_rng(seed)
        A=rng.normal(size=(sizes[split],3)); A[:,2]=0
        B=rng.normal(size=(sizes[split],3)); B[:,0]=0
        t=rng.normal(size=sizes[split]); C=t[:,None]*np.array([1.,2.,0.])
        sets[split]={"A":(A,A@target),"B":(B,B@target),"C":(C,C@w0)}
    A,trA=train_linear(*sets["train"]["A"],w0)
    B,trB=train_linear(*sets["train"]["B"],w0)
    deltas=np.stack([A-w0,B-w0])
    def evaluate(w,split):
        d={name:mse(w,xy) for name,xy in sets[split].items()}
        d["mean_ABC"]=float(np.mean(list(d.values())))
        return d
    methods={"base":w0,"expert_A":A,"expert_B":B,
             "weight_average":(A+B)/2,"task_sum":w0+deltas.sum(axis=0)}
    for keep in [1,2,3]:
        methods[f"ties_keep_{keep}"]=w0+ties(deltas,keep)[0]
    grid=[]
    coefs=np.arange(0,1.5001,.25)
    for alpha in coefs:
        for beta in coefs:
            w=w0+alpha*deltas[0]+beta*deltas[1]
            grid.append({"alpha":alpha,"beta":beta,"dev":evaluate(w,"dev")})
    best=min(grid,key=lambda x:x["dev"]["mean_ABC"])
    methods["dev_selected_task"]=w0+best["alpha"]*deltas[0]+best["beta"]*deltas[1]
    ties_grid=[]
    for keep in [1,2,3]:
        for lam in [0.,.5,.75,1.,1.25,1.5]:
            w=w0+lam*ties(deltas,keep)[0]
            ties_grid.append({"keep":keep,"lambda":lam,"dev":evaluate(w,"dev")})
    bt=min(ties_grid,key=lambda x:x["dev"]["mean_ABC"])
    methods["dev_selected_ties"]=w0+bt["lambda"]*ties(deltas,bt["keep"])[0]
    scores={name:{"weights":w,"dev":evaluate(w,"dev"),"test":evaluate(w,"test")}
            for name,w in methods.items()}
    hand=np.array([[.4,.2,-.1,0.],[-.3,.1,.5,-.02],[.05,-.6,.4,.01]])
    hand_out,hand_steps=ties(hand,2)
    dare_runs=[]
    for p in [.25,.5]:
        for seed in range(32):
            rng=np.random.default_rng(seed)
            mask=rng.random(deltas.shape)>=p
            sparse=deltas*mask/(1-p)
            for name,delta in [("DARE+sum",sparse.sum(axis=0)),
                                ("DARE+TIES",ties(sparse,3)[0])]:
                w=w0+delta
                dare_runs.append({"p":p,"seed":seed,"method":name,"mask":mask,
                                  "weights":w,"test":evaluate(w,"test")})
    # Enumerate all 16 combinations of the four nonzero learned updates.
    # The zero entries in A[2] and B[0] do not affect any output.
    coords=[(0,0),(0,1),(1,1),(1,2)]
    exact=[]
    for p in [.25,.5]:
        for bits in itertools.product([0,1],repeat=4):
            mask=np.zeros_like(deltas)
            for c,b in zip(coords,bits): mask[c]=b
            prob=(1-p)**sum(bits)*p**(4-sum(bits))
            sparse=deltas*mask/(1-p)
            for name,delta in [("DARE+sum",sparse.sum(axis=0)),
                                ("DARE+TIES",ties(sparse,3)[0])]:
                w=w0+delta
                exact.append({"p":p,"bits":bits,"probability":prob,"method":name,
                              "weights":w,"test":evaluate(w,"test")})
    exact_means=[]
    for p in [.25,.5]:
        for name in ["DARE+sum","DARE+TIES"]:
            rows=[r for r in exact if r["p"]==p and r["method"]==name]
            ew=sum(r["probability"]*r["weights"] for r in rows)
            em={k:sum(r["probability"]*r["test"][k] for r in rows)
                for k in ["A","B","C","mean_ABC"]}
            exact_means.append({"p":p,"method":name,"expected_weights":ew,
                                "expected_test_mse":em,
                                "test_mse_at_expected_weights":evaluate(ew,"test")})
    # Two hidden ReLU units; the second checkpoint has the same units permuted.
    xs=np.array([-2.,-1.,0.,1.,2.])[:,None]
    W1=np.array([[1.],[-1.]]); W2=np.array([[1.,-1.]])
    P=np.array([[0.,1.],[1.,0.]])
    W1p=P@W1; W2p=W2@P.T
    def relu_model(X,a,b): return (np.maximum(X@a.T,0)@b.T).ravel()
    perm={"x":xs.ravel(),"W1":W1,"W2":W2,"permuted_W1":W1p,"permuted_W2":W2p,
          "original":relu_model(xs,W1,W2),"permuted":relu_model(xs,W1p,W2p),
          "parameter_average":relu_model(xs,(W1+W1p)/2,(W2+W2p)/2),
          "output_ensemble":(relu_model(xs,W1,W2)+relu_model(xs,W1p,W2p))/2,
          "aligned_average":relu_model(xs,(W1+P.T@W1p)/2,(W2+W2p@P)/2)}
    nonlinear={"base":-.1,"delta":.2,"p":.5,"original_relu":max(0,-.1+.2),
               "sample_weights":[-.1,.3],"sample_relu":[0.,.3],
               "expected_weight":.1,"expected_relu":.15}
    old={"base":[1,2,-1],"A":[1,2,-2],"B":[3,2,-1],
         "sum":[3,2,-2],"half":[2,2,-1.5],
         "overlap":{"A":[1,1,0],"B":[0,1,1],"xA":[2,1,0],"xB":[0,2,3],
                    "expert_outputs":[3,5],"merged_outputs":[4,7]},
         "disjoint":{"A":[1,0,0],"B":[0,0,1],"merged_outputs":[2,3]},
         "analogy":{"old_synthetic":[1,2],"old_real":[2,4],
                    "new_synthetic":[3,1],"new_analogy":[4,3]}}
    arrays={}
    for split,data in sets.items():
        for domain,(X,y) in data.items():
            arrays[f"{split}_{domain}_X"]=X; arrays[f"{split}_{domain}_y"]=y
    result={"config":{"train_count_per_expert":128,"dev_count_per_domain":128,
                      "test_count_per_domain":512,"split_seeds":seeds,
                      "steps_per_expert":500,"learning_rate":.1,
                      "loss":"0.5 * mean squared error","base":w0,"joint_target":target,
                      "selection_objective":"mean of A/B/C development MSE",
                      "C_target":"base prediction; x=t*(1,2,0)"},
            "training":{"A":trA,"B":trB},"deltas":deltas,"methods":scores,
            "coefficient_grid":grid,"selected_task":best,
            "ties_grid":ties_grid,"selected_ties":bt,
            "ties_hand":{"input":hand,"keep":2,"output":hand_out,**hand_steps},
            "dare_runs":dare_runs,"dare_exact":exact,"dare_exact_means":exact_means,
            "dare_scalar":{"delta":.2,"p":.75,"retained":.8,"expectation":.2,"variance":.12},
            "dare_relu":nonlinear,"permutation":perm,"lecture_arithmetic":old}
    return result,arrays

def rome_update(W,k,v,C):
    z=np.linalg.solve(C,k)
    residual=v-W@k
    delta=np.outer(residual,z)/(k@z)
    return W+delta,delta

def editing():
    W=np.eye(2); Kold=np.diag([2.,1.]); C=Kold@Kold.T
    k=np.array([1.,1.]); v=np.array([2.,1.]); residual=v-W@k
    Wc,Dc=rome_update(W,k,v,C)
    Wi,Di=rome_update(W,k,v,np.eye(2))
    def measure(delta):
        return {"delta":delta,"weights":W+delta,"anchor_output":(W+delta)@k,
                "anchor_error":float(np.linalg.norm((W+delta)@k-v)),
                "old_outputs_before":W@Kold,"old_outputs_after":(W+delta)@Kold,
                "old_cost":float(np.sum((delta@Kold)**2)),
                "parameter_squared_norm":float(np.sum(delta**2)),
                "rank":int(np.linalg.matrix_rank(delta))}
    single={"W":W,"K_old":Kold,"C":C,"key":k,"target":v,"residual":residual,
            "z":np.linalg.solve(C,k),"denominator":float(k@np.linalg.solve(C,k)),
            "weighted":measure(Dc),"isotropic":measure(Di),
            "scaled_C_update":rome_update(W,k,v,10*C)[1]}
    ridge=[]
    for lam in [0.,1.,10.,100.]:
        _,d=rome_update(W,k,v,C+lam*np.eye(2))
        ridge.append({"lambda":lam,**measure(d)})
    para=[]
    for t in [-.3,-.15,0.,.15,.3]:
        x=k+t*np.array([1.,-1.])
        target=W@x+residual
        para.append({"t":t,"key":x,"target":target,
                     "weighted_output":Wc@x,"isotropic_output":Wi@x,
                     "weighted_error":Wc@x-target,"isotropic_error":Wi@x-target})
    k2=np.array([1.,-1.]); v2=np.array([1.,-2.])
    W12,D2after=rome_update(Wc,k2,v2,C)
    W2,D2=rome_update(W,k2,v2,C)
    W21,D1after=rome_update(W2,k,v,C)
    Wsum=W+Dc+D2
    Keys=np.column_stack([k,k2]); Values=np.column_stack([v,v2])
    Wjoint=np.linalg.solve(Keys.T,Values.T).T
    Wiso1,_=rome_update(W,k,v,np.eye(2))
    Wiso12,_=rome_update(Wiso1,k2,v2,np.eye(2))
    variants={"after_1":Wc,"after_2":W2,"order_1_2":W12,"order_2_1":W21,
              "independent_sum":Wsum,"joint_hard_constraints":Wjoint,
              "isotropic_order_1_2":Wiso12}
    sequence={"keys":Keys,"targets":Values,
              "second_residual_after_first":v2-Wc@k2,
              "cross_factor_2_on_1":float(k@np.linalg.solve(C,k2)/(k2@np.linalg.solve(C,k2))),
              "variants":{name:{"weights":w,"outputs":w@Keys,
                      "error_by_edit":np.sum((w@Keys-Values)**2,axis=0),
                      "old_cost":float(np.sum(((w-W)@Kold)**2))}
                       for name,w in variants.items()}}
    collinear=np.array([[1.,2.,3.],[2.,4.,6.]])
    Ks=np.array([[1.,0.,1.],[0.,1.,1.]])
    Vs=np.array([[1.,0.,2.],[0.,1.,2.]])
    Wls=np.linalg.lstsq(Ks.T,Vs.T,rcond=None)[0].T
    oldres=Wls@Ks-Vs
    ls={"K":Ks,"V":Vs,"W":Wls,"normal_residual":oldres@Ks.T,
        "old_loss":np.sum(oldres**2),"new_loss":np.sum(((Wls+Dc)@Ks-Vs)**2),
        "change_only_loss":np.sum((Dc@Ks)**2)}
    # Learn only two column-wise step sizes. The base map stays fixed.
    rngtr=np.random.default_rng(4401); rngte=np.random.default_rng(5501)
    Rtr=rngtr.normal(size=(64,2)); Rte=rngte.normal(size=(64,2))
    rt=torch.tensor(Rtr); kt=torch.tensor(k); Kt=torch.tensor(Kold)
    Wt=torch.tensor(W); vt=Wt@kt+rt
    raw_gradient=(-rt[:,:,None])*kt[None,None,:]
    alpha=torch.nn.Parameter(torch.tensor([.1,.1]))
    opt=torch.optim.Adam([alpha],lr=.03)
    beta=.1
    trace=[]
    for step in range(501):
        delta=-raw_gradient*alpha[None,None,:]
        output=torch.einsum("bij,j->bi",Wt[None,:,:]+delta,kt)
        edit_loss=.5*((output-vt)**2).sum(dim=1).mean()
        old_loss=.5*(delta@Kt).square().sum(dim=(1,2)).mean()
        loss=edit_loss+beta*old_loss
        if step%10==0:
            trace.append({"step":step,"alpha":alpha.detach().clone(),
                          "objective":float(loss.detach()),
                          "edit_half_sse":float(edit_loss.detach()),
                          "old_half_cost":float(old_loss.detach())})
        if step<500:
            opt.zero_grad(); loss.backward(); opt.step()
    learned=alpha.detach().numpy().copy()
    closed=np.array([1.,4.])/(5+4*beta)
    scalar_opt=2/(4+5*beta)
    def editor_evaluate(rs,key,mode):
        target=W@key+rs
        G=-rs[:,:,None]*key[None,None,:]
        if isinstance(mode,str):
            ds=np.stack([rome_update(W,key,vv,C)[1] for vv in target])
        else:
            ds=-G*np.asarray(mode)[None,None,:]
        output=np.einsum("bij,j->bi",W[None,:,:]+ds,key)
        es=np.sum((output-target)**2,axis=1)
        oc=np.sum((ds@Kold)**2,axis=(1,2))
        return {"mean_edit_sse":es.mean(),"mean_old_cost":oc.mean(),
                "objective":(.5*es+.5*beta*oc).mean(),
                "per_edit_sse":es,"per_old_cost":oc,
                "outputs":output,"targets":target}
    modes={"learned":learned,"closed_form":closed,"uniform_0.5":[.5,.5],
           "uniform_optimum":[scalar_opt,scalar_opt],"hard_ROME":"rome"}
    learned_editor={"config":{"train_edits":64,"test_edits":64,
                    "train_seed":4401,"test_seed":5501,"steps":500,
                    "optimizer":"Adam","learning_rate":.03,"beta":beta,
                    "base_W":W,"train_key":k,"test_key_same":k,
                    "test_key_shifted":[1.,0.],"trainable_parameter_count":2,
                    "objective":"0.5 mean(edit squared norm) + beta/2 mean(old-output squared norm)",
                    "base_requires_grad":Wt.requires_grad},
                    "alpha":learned,"closed_form_alpha":closed,
                    "uniform_optimum":scalar_opt,"trace":trace,
                    "base_max_change":float(torch.max(torch.abs(Wt-torch.eye(2)))),
                    "same_key":{name:editor_evaluate(Rte,k,mode) for name,mode in modes.items()},
                    "shifted_key":{name:editor_evaluate(Rte,np.array([1.,0.]),mode) for name,mode in modes.items()}}
    # Compute the actual gradient of a two-output quadratic loss.
    Wg=torch.eye(2,requires_grad=True)
    xg=torch.tensor([2.,-1.]); yg=torch.tensor([-1.,-5.])
    ag=Wg@xg; loss=.5*((ag-yg)**2).sum(); loss.backward()
    factor_delta=(ag-yg).detach().numpy()
    outer=np.outer(factor_delta,xg.numpy())
    G1=np.outer([1.,0.],[1.,0.]); G2=np.outer([0.,1.],[0.,1.])
    gradient={"W":Wg.detach(),"x":xg,"target":yg,"loss":loss.detach(),
              "delta":factor_delta,"autograd":Wg.grad,"outer":outer,
              "max_difference":float(np.max(np.abs(Wg.grad.numpy()-outer))),
              "single_rank":int(np.linalg.matrix_rank(outer)),
              "two_position_sum":G1+G2,"two_position_rank":int(np.linalg.matrix_rank(G1+G2)),
              "dense_editor_1024_to_1024_weight_count":1024**4,
              "factor_input_count_1024":2048}
    result={"single":single,"ridge":ridge,"paraphrase_keys":para,"sequence":sequence,
            "collinear":{"K":collinear,"C":collinear@collinear.T,
                         "K_rank":np.linalg.matrix_rank(collinear),
                         "C_rank":np.linalg.matrix_rank(collinear@collinear.T)},
            "old_least_squares":ls,"learned_editor":learned_editor,
            "gradient_outer_product":gradient}
    return result,{"editor_train_residuals":Rtr,"editor_test_residuals":Rte}

def plots(m,e):
    names=["base","expert_A","expert_B","weight_average","task_sum","ties_keep_3","ties_keep_1"]
    labels=["Base","Expert A","Expert B","Average","Task sum","TIES 3/3","TIES 1/3"]
    weights=np.array([m["methods"][n]["weights"] for n in names])
    fig,ax=plt.subplots(figsize=(8.6,4.7))
    im=ax.imshow(weights,cmap="coolwarm",vmin=-3,vmax=3,aspect="auto")
    ax.set_xticks(range(3),["w1","w2","w3"]);ax.set_yticks(range(len(names)),labels)
    for i,row in enumerate(weights):
        for j,v in enumerate(row):ax.text(j,i,f"{0 if abs(v)<.0005 else v:.2f}",ha="center",va="center",color="black")
    ax.set_title("Two experts: the shared update is counted twice")
    fig.colorbar(im,ax=ax,label="Weight")
    saveplot(fig,"merging-weights.png")
    coefs=np.arange(0,1.5001,.25)
    Z=np.array([r["dev"]["mean_ABC"] for r in m["coefficient_grid"]]).reshape(7,7)
    fig,ax=plt.subplots(figsize=(6.8,5.4))
    im=ax.imshow(Z,origin="lower",extent=[-.125,1.625,-.125,1.625],cmap="YlOrRd",aspect="equal")
    ax.set_xticks(coefs);ax.set_yticks(coefs)
    ax.set_xlabel("Beta: expert B delta");ax.set_ylabel("Alpha: expert A delta")
    best=m["selected_task"];ax.scatter(best["beta"],best["alpha"],s=150,facecolors="none",edgecolors="black",linewidth=2,label="Selected on dev")
    ax.scatter(1,1,marker="x",s=90,c="navy",label="Full task sum")
    ax.scatter(.5,.5,marker="+",s=100,c="green",label="Weight average")
    ax.set_title("Development MSE: choose coefficients here")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.16),ncol=2,fontsize=9)
    fig.colorbar(im,ax=ax,label="Mean MSE over A, B and retention C")
    saveplot(fig,"coefficient-grid.png")
    names2=["base","expert_A","expert_B","weight_average","task_sum","dev_selected_task","ties_keep_3","ties_keep_1"]
    labs=["Base","Expert A","Expert B","Average","Task sum","Dev grid","TIES 3/3","TIES 1/3"]
    fig,ax=plt.subplots(figsize=(10,4.8))
    xx=np.arange(len(names2))
    for i,(domain,color) in enumerate(zip(["A","B","C"],[BLUE,ORANGE,GREEN])):
        ax.bar(xx+(i-1)*.24,[m["methods"][n]["test"][domain] for n in names2],.24,label=domain,color=color)
    ax.set_xticks(xx,labs,rotation=18,ha="right")
    ax.set_ylabel("Independent test MSE");ax.set_title("Read the two new tasks and the retention task separately")
    ax.legend(title="Domain",loc="upper right")
    saveplot(fig,"merging-test.png")
    hand=m["ties_hand"]
    rows=np.vstack([hand["input"],hand["trimmed"],hand["elected"],hand["output"]])
    fig,ax=plt.subplots(figsize=(7.4,6))
    im=ax.imshow(rows,cmap="coolwarm",vmin=-1,vmax=1,aspect="auto")
    ax.set_yticks(range(8),["A original","B original","C original","A trimmed","B trimmed","C trimmed","Elected sign","Merged delta"])
    ax.set_xticks(range(4),["1","2","3","4"])
    for i,row in enumerate(rows):
        for j,v in enumerate(row):ax.text(j,i,f"{v:.2f}",ha="center",va="center",color="black")
    ax.axhline(2.5,c="white",lw=2);ax.axhline(5.5,c="white",lw=2);ax.axhline(6.5,c="white",lw=2)
    ax.set_title("TIES: keep 2 of 4 coordinates in each expert")
    fig.colorbar(im,ax=ax,label="Update / sign")
    saveplot(fig,"ties-steps.png")
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,p in zip(axes,[.25,.5]):
        for i,(method,color) in enumerate([("DARE+sum",BLUE),("DARE+TIES",ORANGE)]):
            rr=[r for r in m["dare_runs"] if r["p"]==p and r["method"]==method]
            vals=[r["test"]["mean_ABC"] for r in rr]
            ax.scatter(i+np.linspace(-.13,.13,len(vals)),vals,color=color,s=24,alpha=.75)
            exact=next(r for r in m["dare_exact_means"] if r["p"]==p and r["method"]==method)
            ax.plot([i-.25,i+.25],[exact["expected_test_mse"]["mean_ABC"]]*2,c="black",lw=2)
        ax.axhline(m["methods"]["task_sum"]["test"]["mean_ABC"],color=BLUE,ls=":",label="Task sum without DARE")
        ax.axhline(m["methods"]["ties_keep_3"]["test"]["mean_ABC"],color=ORANGE,ls="--",label="TIES without DARE")
        ax.set_xticks([0,1],["DARE + sum","DARE + TIES"])
        ax.set_title(f"Drop probability p = {p}");ax.set_ylabel("Test mean MSE (A/B/C)")
    axes[1].legend(loc="upper right",fontsize=8)
    fig.suptitle("32 seeds; black segments are exact averages over all 16 masks")
    saveplot(fig,"dare-variation.png")
    fig,ax=plt.subplots(figsize=(7.4,4.5))
    pp=m["permutation"]
    ax.plot(pp["x"],pp["original"],color=BLUE,lw=4,label="Original = permuted = aligned average")
    ax.plot(pp["x"],pp["output_ensemble"],"o",color=ORANGE,label="Output ensemble")
    ax.plot(pp["x"],pp["parameter_average"],"--s",color=RED,label="Unaligned parameter average")
    ax.set_xlabel("x");ax.set_ylabel("f(x)");ax.set_title("The same function, different hidden-unit order")
    ax.legend(loc="lower right",fontsize=9)
    saveplot(fig,"permutation.png")
    fig,ax=plt.subplots(figsize=(6.7,5.4))
    a=np.linspace(-.2,1.1,180);b=np.linspace(-.2,1.2,180)
    xx,yy=np.meshgrid(a,b);J=4*xx**2+yy**2
    cs=ax.contour(xx,yy,J,levels=[.5,.8,1.25,2.,3.],colors="silver");ax.clabel(cs,fontsize=8)
    ax.plot(a,1-a,c="black",label="Exact edit: a + b = 1")
    ax.scatter([.2],[.8],s=80,c=BLUE,label="Old-key optimum (0.2, 0.8)")
    ax.scatter([.5],[.5],s=80,c=ORANGE,label="Isotropic optimum (0.5, 0.5)")
    ax.set_xlabel("First update coordinate a");ax.set_ylabel("Second update coordinate b")
    ax.set_aspect("equal");ax.set_title("Same edit target, different preservation cost")
    ax.legend(loc="upper right",fontsize=8)
    saveplot(fig,"rome-geometry.png")
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.6))
    ts=[r["t"] for r in e["paraphrase_keys"]]
    axes[0].plot(ts,[r["weighted_error"][0] for r in e["paraphrase_keys"]],"-o",color=BLUE,label="C = diag(4,1)")
    axes[0].plot(ts,[r["isotropic_error"][0] for r in e["paraphrase_keys"]],"--s",color=ORANGE,label="C = I")
    axes[0].axhline(0,c="gray",lw=.5);axes[0].set_xlabel("t in key = (1,1) + t(1,-1)")
    axes[0].set_ylabel("First-output error");axes[0].set_title("Desired correction stays (1,0)");axes[0].legend(fontsize=9)
    lam=[r["lambda"] for r in e["ridge"]]
    for j,color in enumerate([BLUE,ORANGE]):
        axes[1].plot(lam,[r["delta"][0,j] for r in e["ridge"]],"-o",c=color,label=f"Update coordinate {j+1}")
    axes[1].set_xscale("symlog",linthresh=1);axes[1].set_xlabel("Ridge lambda")
    axes[1].set_ylabel("Update");axes[1].set_title("Adding lambda I changes the metric")
    axes[1].legend(fontsize=9)
    saveplot(fig,"rome-paraphrase-ridge.png")
    variants=e["sequence"]["variants"]
    snames=["after_1","order_1_2","order_2_1","independent_sum","joint_hard_constraints"]
    slabels=["After edit 1","1 then 2","2 then 1","Independent sum","Joint constraints"]
    rr=np.array([variants[n]["outputs"].T.ravel() for n in snames])
    fig,ax=plt.subplots(figsize=(8.8,4.9))
    ax.imshow(rr,cmap="coolwarm",vmin=-2,vmax=2,aspect="auto")
    ax.set_xticks(range(4),["Edit 1: y1\n target 2","Edit 1: y2\n target 1","Edit 2: y1\n target 1","Edit 2: y2\n target -2"])
    ax.set_yticks(range(5),slabels);ax.axvline(1.5,c="white",lw=3)
    for i,row in enumerate(rr):
        for j,vv in enumerate(row):ax.text(j,i,f"{vv:.2f}",ha="center",va="center")
    ax.set_title("Keep both targets visible after each update")
    saveplot(fig,"editing-sequence.png")
    le=e["learned_editor"];trace=le["trace"]
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.4))
    for j,color in enumerate([BLUE,ORANGE]):
        axes[0].plot([r["step"] for r in trace],[r["alpha"][j] for r in trace],color=color,label=f"Step size {j+1}")
        axes[0].axhline(le["closed_form_alpha"][j],color=color,ls=":",lw=1)
    axes[0].set_xlabel("Editor training updates");axes[0].set_ylabel("Learned step size")
    axes[0].set_title("Only two parameters are trained");axes[0].legend()
    for key,label,color in [("objective","Total objective",BLUE),("edit_half_sse","Edit loss",ORANGE),("old_half_cost","Old cost / 2",GREEN)]:
        axes[1].plot([r["step"] for r in trace],[r[key] for r in trace],label=label,color=color)
    axes[1].set_xlabel("Editor training updates");axes[1].set_yscale("log")
    axes[1].set_title("Total = edit loss + 0.1 x old cost / 2")
    axes[1].legend(fontsize=8)
    saveplot(fig,"learned-editor.png")

def main():
    start=time.perf_counter()
    m,ma=merging();e,ea=editing()
    result={"environment":{"python":platform.python_version(),"numpy":np.__version__,
                           "torch":torch.__version__,"device":"cpu","torch_threads":torch.get_num_threads()},
            "merging":m,"editing":e}
    np.savez(OUT/"data-and-models.npz",**ma,**ea)
    plots(m,e)
    result["runtime_seconds"]=time.perf_counter()-start
    (OUT/"results.json").write_text(json.dumps(serial(result),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":"completed","runtime_seconds":result["runtime_seconds"],
                      "selected_task":serial(m["selected_task"]),
                      "selected_ties":serial(m["selected_ties"]),
                      "test":{n:r["test"] for n,r in m["methods"].items()},
                      "learned_alpha":serial(e["learned_editor"]["alpha"]),
                      "plots":len(list(FIG.glob("*.png")))},ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__":
    main()
