"""Backpropagation (2015): reproduce one pass under three explicit losses.
The 17 parameters are reused from the verified Fall 2017 companion example.
Run: python backprop2015_examples.py
"""
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
KINDS=("l2","sse","half_sse")

def plain(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return {k:plain(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [plain(x) for x in v]
    return v

def sigmoid(z):
    z=np.asarray(z,dtype=float);out=np.empty_like(z);m=z>=0
    out[m]=1/(1+np.exp(-z[m]));e=np.exp(z[~m]);out[~m]=e/(1+e)
    return out

def parameters():
    return dict(W1=np.array([[.4,-.2],[-.3,.5],[.2,.1]]),
                b1=np.array([.1,-.1,.05]),
                W2=np.array([[.3,-.4,.2],[-.2,.1,.5]]),
                b2=np.array([-.05,.1]))

def loss_seed(y,target,kind):
    e=np.asarray(y)-np.asarray(target)
    if kind=="l2":
        value=float(np.linalg.norm(e))
        seed=e/value if value>0 else np.zeros_like(e)
    elif kind=="sse":value=float(e@e);seed=2*e
    elif kind=="half_sse":value=float(.5*(e@e));seed=e.copy()
    else:raise ValueError(kind)
    return value,seed

def forward(p,x,target,kind):
    z1=p["W1"]@x+p["b1"];a1=sigmoid(z1)
    z2=p["W2"]@a1+p["b2"];y=sigmoid(z2)
    value,seed=loss_seed(y,target,kind)
    return dict(z1=z1,a1=a1,z2=z2,y=y,residual=y-target,
                loss=value,loss_seed=seed,slope1=a1*(1-a1),slope2=y*(1-y))

def backward(p,x,cache):
    d2=cache["loss_seed"]*cache["slope2"]
    branches=p["W2"].T*d2[None,:]
    u1=branches.sum(axis=1);d1=u1*cache["slope1"]
    grads=dict(W1=np.outer(d1,x),b1=d1.copy(),
               W2=np.outer(d2,cache["a1"]),b2=d2.copy())
    return dict(delta2=d2,branches=branches,upstream_a1=u1,delta1=d1,
                grads=grads,inner_product_if_misapplied=float(u1@cache["slope1"]))

def gradient_table(p,x,target,kind,gradients,h=1e-6):
    rows=[]
    for key,value in p.items():
        for ix in np.ndindex(value.shape):
            plus={k:v.copy() for k,v in p.items()};minus={k:v.copy() for k,v in p.items()}
            plus[key][ix]+=h;minus[key][ix]-=h
            fd=(forward(plus,x,target,kind)["loss"]-forward(minus,x,target,kind)["loss"])/(2*h)
            g=float(gradients[key][ix])
            rows.append(dict(parameter=key,index=list(ix),label=key+"["+",".join(str(i+1) for i in ix)+"]",
                             analytic=g,finite_difference=float(fd),absolute_error=abs(g-fd)))
    return rows

def network(kind,p=None,x=None,target=None,eta=.5):
    p=parameters() if p is None else p
    x=np.array([1.,-2.]) if x is None else np.asarray(x,float)
    target=np.array([1.,0.]) if target is None else np.asarray(target,float)
    c=forward(p,x,target,kind);b=backward(p,x,c)
    new={k:p[k]-eta*b["grads"][k] for k in p}
    after=forward(new,x,target,kind)
    table=gradient_table(p,x,target,kind,b["grads"])
    wrong=(new["W2"].T@b["delta2"])*c["slope1"]
    return dict(kind=kind,parameters=p,x=x,target=target,eta=eta,
                forward=c,backward=b,gradient_table=table,
                finite_difference_h=1e-6,max_absolute_error=max(r["absolute_error"] for r in table),
                updated_parameters=new,after_update=after,
                premature_W2_update_delta1=wrong)

def batch(p,X,target,kind):
    X=np.asarray(X,float);target=np.asarray(target,float);B=X.shape[1]
    caches=[forward(p,X[:,r],target[:,r],kind) for r in range(B)]
    backwards=[backward(p,X[:,r],c) for r,c in enumerate(caches)]
    means={k:sum(b["grads"][k] for b in backwards)/B for k in p}
    A1=np.column_stack([c["a1"] for c in caches]);Y=np.column_stack([c["y"] for c in caches])
    D2=np.column_stack([b["delta2"] for b in backwards])/B
    D1=(p["W2"].T@D2)*A1*(1-A1)
    matrix=dict(W1=D1@X.T,b1=D1.sum(axis=1),W2=D2@A1.T,b2=D2.sum(axis=1))
    if kind=="l2":
        E=Y-target;f=float(np.linalg.norm(E));alternative_seed=E/(B*f) if f else np.zeros_like(E)
        alternative_D2=alternative_seed*Y*(1-Y)
        alternative_D1=(p["W2"].T@alternative_D2)*A1*(1-A1)
        alternative=dict(objective="Frobenius norm of all residuals divided by B",
                         loss=f/B,output_seed=alternative_seed,
                         grads=dict(W1=alternative_D1@X.T,b1=alternative_D1.sum(axis=1),
                                    W2=alternative_D2@A1.T,b2=alternative_D2.sum(axis=1)))
    else:alternative=None
    return dict(kind=kind,B=B,X=X,targets=target,caches=caches,backwards=backwards,
                loss=float(np.mean([c["loss"] for c in caches])),
                individual_gradients=[b["grads"] for b in backwards],
                mean_gradients=means,A1=A1,Y=Y,D1=D1,D2=D2,matrix_gradients=matrix,
                matrix_vs_individual_max_error=float(max(np.max(np.abs(means[k]-matrix[k])) for k in p)),
                different_frobenius_objective=alternative)

def evaluate(x=None,target=None,eta=.5,residual=None,hadamard_d=None,hadamard_slope=None):
    residual=np.array([3.,4.]) if residual is None else np.asarray(residual,float)
    losses={kind:dict(zip(("loss","seed"),loss_seed(residual,np.zeros_like(residual),kind))) for kind in KINDS}
    W=np.array([[.3,-.4,.2],[-.2,.1,.5]])
    d=np.array([-.3,.4]) if hadamard_d is None else np.asarray(hadamard_d,float)
    slope=np.array([.2,.16,.25]) if hadamard_slope is None else np.asarray(hadamard_slope,float)
    u=W.T@d;v=u*slope
    hadamard=dict(W=W,downstream_delta=d,local_slopes=slope,transposed_shape=list(W.T.shape),
                  upstream=u,elementwise=v,inner_product=float(u@slope),
                  doubled_downstream_result=(W.T@(2*d))*slope)
    nets={kind:network(kind,x=x,target=target,eta=eta) for kind in KINDS}
    p=parameters();X=np.array([[1.,.5,-1.],[-2.,.25,1.5]]);T=np.array([[1.,0.,1.],[0.,1.,0.]])
    batches={kind:batch(p,X,T,kind) for kind in KINDS}
    base=nets["sse"];norm=nets["l2"]["forward"]["loss"]
    scaling=dict(l2_from_sse_scale=1/(2*norm) if norm else None,half_sse_from_sse_scale=.5,
                 per_parameter_errors={kind:float(max(np.max(np.abs(nets[kind]["backward"]["grads"][k]-
                    scale*base["backward"]["grads"][k])) for k in p))
                    for kind,scale in [("l2",1/(2*norm) if norm else 0.),("half_sse",.5)]})
    return dict(description="2015 original distance loss; verified 17-parameter example reused with three explicit loss choices.",
                loss_comparison=dict(residual=residual,variants=losses,
                 zero_residual=dict(residual=[0.,0.],l2_loss=0.,chosen_subgradient=[0.,0.],
                    directional_probe=dict(t=[-.001,0.,.001],l2_loss=[.001,0.,.001],
                      left_derivative=-1.,right_derivative=1.,central_difference=0.))),
                hadamard=hadamard,networks=nets,batches=batches,gradient_scaling=scaling)

def save(results,path=HERE/"results.json"):
    Path(path).write_text(json.dumps(plain(results),ensure_ascii=False,indent=2),encoding="utf-8")

def figures(results,out=HERE/"figures",residual_extent=4.):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    colors={"l2":"#177e89","sse":"#b85c38","half_sse":"#6448a5"}
    labels={"l2":"L2 distance","sse":"Squared error","half_sse":"Half squared error"}
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    t=np.linspace(-float(residual_extent),float(residual_extent),401)
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for kind,ys,gs in [("l2",np.abs(t),np.sign(t)),("sse",t*t,2*t),("half_sse",.5*t*t,t)]:
        axs[0].plot(t,ys,label=labels[kind],color=colors[kind],lw=2)
        if kind=="l2":
            axs[1].plot(t[t<0],gs[t<0],color=colors[kind],lw=2,label=labels[kind])
            axs[1].plot(t[t>0],gs[t>0],color=colors[kind],lw=2)
            axs[1].scatter([0],[0],color=colors[kind],s=30,zorder=4)
        else:axs[1].plot(t,gs,label=labels[kind],color=colors[kind],lw=2)
    axs[0].set(xlabel="Scalar residual e",ylabel="Loss",title="Three losses on the same residual")
    axs[1].set(xlabel="Scalar residual e",ylabel="Loss derivative",title="L2 at zero: selected subgradient 0")
    for ax in axs:ax.axhline(0,color="#aaa",lw=.7);ax.legend(fontsize=9)
    fig.savefig(out/"01-loss-seeds.png",dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13,4.5),layout="constrained")
    for ax,kind in zip(axs,KINDS):
        b=results["networks"][kind]["backward"];a=np.asarray(b["branches"]);loc=np.arange(a.shape[0])
        ax.bar(loc-.18,a[:,0],.36,color="#177e89",label="Through output 1")
        ax.bar(loc+.18,a[:,1],.36,color="#b85c38",label="Through output 2")
        ax.scatter(loc,a.sum(axis=1),marker="D",c="#222",s=32,zorder=4,label="Sum before local slope")
        ax.axhline(0,c="#aaa",lw=.7);ax.set(xticks=loc,xticklabels=[f"Hidden {i+1}" for i in loc],
            ylabel="Contribution to dC / da1",title=labels[kind])
    handles,legend=axs[0].get_legend_handles_labels()
    fig.legend(handles,legend,loc="outside lower center",ncol=3)
    fig.savefig(out/"02-branch-contributions.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,5.4),layout="constrained")
    rows=results["networks"]["l2"]["gradient_table"];ix=np.arange(len(rows))
    for k,kind in enumerate(KINDS):
        values=[r["analytic"] for r in results["networks"][kind]["gradient_table"]]
        ax.bar(ix+(k-1)*.25,values,.25,label=labels[kind],color=colors[kind])
    ax.axhline(0,c="#999",lw=.7);ax.set(xticks=ix,xticklabels=[r["label"] for r in rows],ylabel="Parameter gradient",
       title="Same forward pass; loss choice changes every parameter gradient")
    ax.tick_params(axis="x",labelrotation=65);ax.legend(ncol=3)
    fig.savefig(out/"03-all-gradients.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.8),layout="constrained")
    ix=np.arange(3)
    for k,kind in enumerate(KINDS):
        n=results["networks"][kind]
        ax.bar(k-.15,n["forward"]["loss"],.3,color=colors[kind],alpha=.45)
        ax.bar(k+.15,n["after_update"]["loss"],.3,color=colors[kind])
        ax.text(k-.15,n["forward"]["loss"],f'{n["forward"]["loss"]:.5f}',ha="center",va="bottom",fontsize=9)
        ax.text(k+.15,n["after_update"]["loss"],f'{n["after_update"]["loss"]:.5f}',ha="center",va="bottom",fontsize=9)
    from matplotlib.patches import Patch
    legend_handles=[Patch(facecolor="#888",alpha=.45,label="Before update"),Patch(facecolor="#888",label="After update")]
    eta=results["networks"]["l2"]["eta"]
    ax.set(xticks=ix,xticklabels=[labels[k] for k in KINDS],ylabel="Value of each objective",
           title=f"One simultaneous gradient update, learning rate {eta:g}")
    ax.margins(y=.2);ax.legend(handles=legend_handles)
    fig.savefig(out/"04-one-update.png",dpi=150);plt.close(fig)
    return [str(p) for p in sorted(out.glob("*.png"))]

if __name__=="__main__":
    r=evaluate();save(r);paths=figures(r)
    print(json.dumps({"groups":5,"network_losses":{k:[r["networks"][k]["forward"]["loss"],
      r["networks"][k]["after_update"]["loss"]] for k in KINDS},
      "max_gradient_error":{k:r["networks"][k]["max_absolute_error"] for k in KINDS},
      "figures":paths},ensure_ascii=False))
