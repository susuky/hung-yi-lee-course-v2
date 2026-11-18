"""CPU examples shared by three 2016 semi-supervised lessons.
Run from the project root with .qa/torch-env/Scripts/python.exe.
Training functions receive only labeled inputs/labels and unlabeled inputs.
Oracle unlabeled labels and independent test data enter evaluate() after fitting.
"""
from pathlib import Path
import argparse, json, time, math
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.collections import LineCollection

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
BLUE, ORANGE = "#286ea8", "#cf6e22"
CMAP = ListedColormap([BLUE, ORANGE])

def plain(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {k:plain(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [plain(v) for v in x]
    return x

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def softmax(z):
    e = np.exp(z-z.max(axis=1,keepdims=True))
    return e/e.sum(axis=1,keepdims=True)

def entropy(p):
    q = np.clip(p,1e-15,1-1e-15)
    return -(q*np.log(q)+(1-q)*np.log(1-q))

def blobs(rng,n_each):
    component=np.repeat(np.arange(2),n_each)
    x=rng.normal(size=(2*n_each,2))*[.35,1.2]
    x[:,0]+=np.where(component==0,-2.,2.)
    return x,component

def moons(rng,n_each):
    y=np.repeat(np.arange(2),n_each)
    angles=rng.uniform(0,np.pi,size=2*n_each)
    x=np.column_stack([np.cos(angles),np.sin(angles)])
    x[y==1,0]=1-x[y==1,0]
    x[y==1,1]=.5-x[y==1,1]
    x+=rng.normal(0,.04,x.shape)
    return x,y

def predict_logistic(theta,x):
    return sigmoid(x@theta[:2]+theta[2])

def fit_discriminative(xl,yl,xu):
    """Only observed labels enter this function."""
    tl,tu=torch.tensor(xl),torch.tensor(xu)
    target=torch.tensor(yl,dtype=torch.float64)
    theta=torch.zeros(3,requires_grad=True)
    for _ in range(200):
        loss=F.binary_cross_entropy_with_logits(tl@theta[:2]+theta[2],target)
        grad=torch.autograd.grad(loss,theta)[0]
        with torch.no_grad(): theta-=.05*grad
    warm=theta.detach().clone()
    methods={}
    for method in ["supervised","hard","entropy"]:
        theta=warm.clone().requires_grad_()
        states=[theta.detach().numpy().copy()]
        selected_for_update=[]
        for rd in range(10):
            with torch.no_grad():
                teacher=torch.sigmoid(tu@theta[:2]+theta[2])
                mask=torch.maximum(teacher,1-teacher)>=.9
                pseudo=(teacher>=.5).to(torch.float64)
            selected_for_update.append(np.flatnonzero(mask.numpy()))
            for _ in range(30):
                loss=F.binary_cross_entropy_with_logits(tl@theta[:2]+theta[2],target)
                if method=="hard" and mask.any():
                    logits=tu[mask]@theta[:2]+theta[2]
                    loss=loss+F.binary_cross_entropy_with_logits(logits,pseudo[mask])
                elif method=="entropy":
                    logits=tu@theta[:2]+theta[2]
                    p=torch.sigmoid(logits)
                    h=-(p*F.logsigmoid(logits)+(1-p)*F.logsigmoid(-logits))
                    loss=loss+h.mean()
                grad=torch.autograd.grad(loss,theta)[0]
                with torch.no_grad(): theta-=.05*grad
            states.append(theta.detach().numpy().copy())
        methods[method]={"states":np.array(states),"selected_for_update":selected_for_update}
    return methods

def log_joint(x,pi,means,cov):
    inv=np.linalg.inv(cov)
    _,logdet=np.linalg.slogdet(cov)
    delta=x[:,None,:]-means[None,:,:]
    quad=np.einsum("nkd,de,nke->nk",delta,inv,delta)
    return np.log(pi)[None,:]-.5*(x.shape[1]*np.log(2*np.pi)+logdet+quad)

def logsumexp(z):
    m=z.max(1)
    return m+np.log(np.exp(z-m[:,None]).sum(1))

def fit_em(xl,yl,xu,iterations=30):
    """Shared covariance Gaussian EM. No test inputs or oracle labels."""
    x=np.vstack([xl,xu]); k=2; nl=len(xl)
    pi=np.array([.5,.5]); means=xl.copy(); cov=2*np.eye(2)
    states=[]
    for step in range(iterations+1):
        lj=log_joint(x,pi,means,cov)
        ll=lj[np.arange(nl),yl].sum()+logsumexp(lj[nl:]).sum()
        states.append({"step":step,"pi":pi.copy(),"means":means.copy(),"cov":cov.copy(),"log_likelihood":float(ll)})
        if step==iterations: break
        resp=softmax(lj)
        resp[:nl]=np.eye(k)[yl]
        mass=resp.sum(0)
        new_means=(resp.T@x)/mass[:,None]
        delta=x[:,None,:]-new_means[None,:,:]
        new_cov=np.einsum("nk,nkd,nke->de",resp,delta,delta)/len(x)
        pi,means,cov=mass/len(x),new_means,new_cov
    return states

def predict_em(state,x):
    return softmax(log_joint(x,state["pi"],state["means"],state["cov"]))[:,1]

def graph_weights(x,k,sigma):
    d2=((x[:,None,:]-x[None,:,:])**2).sum(2)
    np.fill_diagonal(d2,np.inf)
    near=np.argsort(d2,axis=1,kind="stable")[:,:k]
    mask=np.zeros(d2.shape,dtype=bool)
    mask[np.arange(len(x))[:,None],near]=True
    mask=mask|mask.T
    w=np.where(mask,np.exp(-d2/(2*sigma*sigma)),0.)
    return w

def components(w,nl):
    seen=set(); out=[]
    for root in range(len(w)):
        if root in seen: continue
        todo=[root];seen.add(root);members=[]
        while todo:
            i=todo.pop();members.append(i)
            for j in np.flatnonzero(w[i]>0):
                j=int(j)
                if j not in seen: seen.add(j);todo.append(j)
        out.append({"size":len(members),"labeled_nodes":sorted(i for i in members if i<nl)})
    return out

def fit_graph(xl,yl,xu,k,sigma):
    x=np.vstack([xl,xu]);nl=len(xl)
    w=graph_weights(x,k,sigma)
    comp=components(w,nl)
    if any(not c["labeled_nodes"] for c in comp):
        raise ValueError("This example has an unanchored component: "+str(comp))
    d=w.sum(1);lap=np.diag(d)-w
    fl=np.eye(2)[yl]
    fu=np.linalg.solve(lap[nl:,nl:],w[nl:,:nl]@fl)
    f=np.vstack([fl,fu])
    p=w/d[:,None]
    it=np.zeros_like(f);it[:nl]=fl
    conv=[]
    for step in range(1001):
        if step in [0,1,2,5,10,20,50,100,200,500,1000]:
            conv.append({"iteration":step,"max_error_to_solution":float(np.abs(it[nl:]-fu).max()),
                         "row_sum_min":float(it[nl:].sum(1).min()),"row_sum_max":float(it[nl:].sum(1).max())})
        if step<1000:
            nxt=p@it
            nxt[:nl]=fl
            it=nxt
    return {"x":x,"w":w,"f":f,"k":k,"sigma":sigma,"components":comp,"convergence":conv,
            "laplacian_residual":float(np.abs(lap[nl:]@f).max()),
            "solution_row_sum_range":[float(fu.sum(1).min()),float(fu.sum(1).max())]}

def graph_predict(model,xt):
    """Inductive extension: new points do not alter the fitted graph."""
    d2=((xt[:,None,:]-model["x"][None,:,:])**2).sum(2)
    idx=np.argsort(d2,axis=1,kind="stable")[:,:model["k"]]
    weights=np.exp(-np.take_along_axis(d2,idx,axis=1)/(2*model["sigma"]**2))
    weights/=weights.sum(1,keepdims=True)
    return (weights[:,:,None]*model["f"][idx]).sum(1)[:,1]

def accuracy(p,y):
    return float(np.mean((p>=.5)==y))

def assess(p,y):
    conf=np.maximum(p,1-p);selected=conf>=.9;pred=p>=.5
    return {"accuracy":accuracy(p,y),"mean_entropy":float(entropy(p).mean()),
            "selected_count":int(selected.sum()),
            "selected_wrong":int(np.sum(selected&(pred!=y))),
            "selected_precision":float(np.mean(pred[selected]==y[selected])) if selected.any() else None,
            "predicted_class_counts":np.bincount(pred.astype(int),minlength=2)}

def hand_calculations():
    z=torch.tensor(np.log([.7,.3]),requires_grad=True)
    p=torch.softmax(z,0)
    losses={"hard_ce":-torch.log(p[0]),"fixed_soft_ce":-(p.detach()*torch.log(p)).sum(),
            "entropy":-(p*torch.log(p)).sum()}
    grads={name:{"value":float(loss.detach()),"gradient":torch.autograd.grad(loss,z,retain_graph=True)[0].numpy()}
           for name,loss in losses.items()}
    w=np.array([[0,2,3,0],[2,0,1,0],[3,1,0,1],[0,0,1,0]],dtype=float)
    d=w.sum(1);lap=np.diag(d)-w
    vals=[]
    for y in [np.array([1.,1,1,0]),np.array([0.,1,1,0])]:
        vals.append({"y":y,"unordered":float(sum(w[i,j]*(y[i]-y[j])**2 for i in range(4) for j in range(i+1,4))),
            "ordered_half":float(.5*(w*(y[:,None]-y[None,:])**2).sum()),"matrix":float(y@lap@y)})
    free=[1,2];known=[0,3];fixed=np.array([1.,0.])
    sol=np.linalg.solve(lap[np.ix_(free,free)],w[np.ix_(free,known)]@fixed)
    y=np.array([1.,0,0,0]);steps=[y.copy()]
    for _ in range(6):
        y=(w/d[:,None])@y;y[known]=fixed;steps.append(y.copy())
    full=np.array([1.,sol[0],sol[1],0.])
    raw1=w@np.array([1.,0,0,0]);raw1[known]=fixed
    raw2=w@raw1;raw2[known]=fixed
    r=1/(1+np.exp(-1))
    means=np.array([(r+3*(1-r))/2,(4+(1-r)+3*r)/2])
    contrib=np.array([means[0]**2,(4-means[1])**2,
        r*(1-means[0])**2+(1-r)*(1-means[1])**2,
        (1-r)*(3-means[0])**2+r*(3-means[1])**2])
    unanchored=np.array([[1.,-1.],[-1.,1.]])
    return {"gradients":grads,"em_four_points":{"responsibilities":[r,1-r],"means":means,"variance_contributions":contrib,"variance":contrib.sum()/4},
        "graph_four_nodes":{"W":w,"D":np.diag(d),"L":lap,"energy_examples":vals,"solution":full,"minimum_energy":float(full@lap@full),
        "iterations":steps,"unnormalized_first_two":[raw1,raw2],"unanchored_eigenvalues":np.linalg.eigvalsh(unanchored),
        "unanchored_constant_energies":{str(c):float(np.array([c,c])@unanchored@np.array([c,c])) for c in [0,.2,1]}},
        "confidence_scale":{"logits":[1.,4.],"probabilities":sigmoid(np.array([1.,4.])),"entropies":entropy(sigmoid(np.array([1.,4.])))}}

def draw_points(ax,xl,yl,xu,color=None):
    ax.scatter(xu[:,0],xu[:,1],c="#aeb6be" if color is None else color,cmap=CMAP if color is not None else None,s=13,alpha=.65,linewidths=0)
    ax.scatter(xl[:,0],xl[:,1],c=yl,cmap=CMAP,s=150,marker="X",edgecolor="black",linewidth=.8,zorder=5)
    ax.set(xlabel="x1",ylabel="x2",xlim=(-3.4,3.4),ylim=(-4.2,4.2))
    ax.grid(alpha=.17)

def figures(folder,data,res,em,disc,graphs):
    folder.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.titlesize":11,"savefig.dpi":140})
    xl,yl,xu=data["xl"],data["yl"],data["xu"]
    fig,axs=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    draw_points(axs[0],xl,yl,xu);axs[0].set_title("What every learner sees: 2 labels + 400 inputs")
    draw_points(axs[1],xl,yl,xu,data["yu_cluster"]);axs[1].set_title("World A: left / right class")
    draw_points(axs[2],xl,yl,xu,data["yu_vertical"]);axs[2].set_title("World B: below / above x2 = 0")
    axs[2].axhline(0,c="black",ls="--",lw=1)
    fig.savefig(folder/"two-worlds.png");plt.close(fig)

    gx,gy=np.meshgrid(np.linspace(-3.4,3.4,180),np.linspace(-4.2,4.2,180))
    grid=np.column_stack([gx.ravel(),gy.ravel()])
    fig,axs=plt.subplots(2,2,figsize=(9,8),constrained_layout=True)
    for ax,name in zip(axs.flat,["supervised","hard","entropy","em"]):
        pp=predict_em(em[-1],grid) if name=="em" else predict_logistic(disc[name]["states"][-1],grid)
        ax.contourf(gx,gy,pp.reshape(gx.shape),levels=[0,.5,1],colors=[BLUE,ORANGE],alpha=.10)
        ax.contour(gx,gy,pp.reshape(gx.shape),levels=[.5],colors="black",linewidths=1)
        draw_points(ax,xl,yl,xu)
        a=res["comparison"][name]
        ax.set_title(f"{name}: test A {100*a['test_cluster_accuracy']:.1f}% / B {100*a['test_vertical_accuracy']:.1f}%")
    fig.savefig(folder/"decision-boundaries.png");plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    ll=np.array([s["log_likelihood"] for s in em])
    axs[0].plot(np.arange(len(ll)),ll,marker="o",ms=3)
    axs[0].set(xlabel="EM iteration",ylabel="Observed-data log likelihood",title="Labeled joint + unlabeled marginal")
    draw_points(axs[1],xl,yl,xu)
    for k,col in enumerate([BLUE,ORANGE]):
        path=np.array([s["means"][k] for s in em])
        axs[1].plot(path[:,0],path[:,1],"-o",color=col,ms=3)
        axs[1].scatter(*path[-1],s=140,marker="*",color=col,edgecolor="black",zorder=6)
    axs[1].set_title("Means move from labeled anchors to clusters")
    fig.savefig(folder/"em-path.png");plt.close(fig)

    fig,axs=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    colors={"supervised":"#647282","hard":BLUE,"entropy":ORANGE}
    for name in disc:
        t=res["training"][name];rd=np.arange(len(t))
        axs[0,0].plot(rd,[100*q["test_cluster_accuracy"] for q in t],label=name,color=colors[name])
        axs[0,1].plot(rd,[100*q["test_vertical_accuracy"] for q in t],label=name,color=colors[name])
        axs[1,0].plot(rd,[q["unlabeled"]["vertical"]["selected_wrong"] for q in t],label=name,color=colors[name])
        axs[1,1].plot(rd,[q["unlabeled"]["cluster"]["mean_entropy"] for q in t],label=name,color=colors[name])
    for ax in axs.flat: ax.set_xlabel("Round (30 further SGD steps)");ax.grid(alpha=.2)
    axs[0,0].set(ylabel="Independent test accuracy (%)",title="World A: cluster meaning")
    axs[0,1].set(ylabel="Independent test accuracy (%)",title="World B: vertical meaning")
    axs[1,0].set(ylabel="Wrong, confidence >= .9",title="World B: confident errors in unlabeled inputs")
    axs[1,1].set(ylabel="Mean entropy (nats)",title="Confidence becomes more concentrated")
    axs[0,0].legend(loc="lower right")
    fig.savefig(folder/"pseudo-training.png");plt.close(fig)

    pp=np.linspace(.02,.98,300)
    h=entropy(pp)
    fig,axs=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    axs[0].plot(pp,-np.log(pp),label="hard q=(1,0)")
    axs[0].plot(pp,-.7*np.log(pp)-.3*np.log(1-pp),label="fixed q=(.7,.3)")
    axs[0].plot(pp,h,label="entropy H(p)")
    axs[1].plot(pp,pp-1,label="hard CE")
    axs[1].plot(pp,pp-.7,label="fixed soft CE")
    axs[1].plot(pp,-pp*(np.log(pp)+h),label="entropy")
    for ax in axs: ax.axvline(.7,color="gray",ls="--",lw=1);ax.set_xlabel("p(class 1)");ax.legend();ax.grid(alpha=.2)
    axs[0].set(ylabel="Loss (nats)",title="At p=.7, soft CE and entropy have equal values")
    axs[1].set(ylabel="Derivative with respect to logit z1",title="Their derivatives follow different paths")
    fig.savefig(folder/"gradient-paths.png");plt.close(fig)

    toy=res["hand"]["graph_four_nodes"]
    fig,axs=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    pos=np.array([[0,1],[0,0],[1,.5],[2,.5]])
    w=np.array(toy["W"]);sol=np.array(toy["solution"])
    for i in range(4):
        for j in range(i+1,4):
            if w[i,j]:
                axs[0].plot(pos[[i,j],0],pos[[i,j],1],color="gray",lw=w[i,j])
                mid=(pos[i]+pos[j])/2
                axs[0].text(mid[0],mid[1]+.07,str(int(w[i,j])),ha="center")
    axs[0].scatter(pos[:,0],pos[:,1],s=800,c=sol,cmap="Blues",vmin=0,vmax=1,edgecolor="black")
    for i in range(4): axs[0].text(pos[i,0],pos[i,1],str(i+1),ha="center",va="center",color="white" if sol[i]>.5 else "black")
    axs[0].set(xlim=(-.35,2.35),ylim=(-.3,1.3),title="Clamp node 1 = 1 and node 4 = 0")
    axs[0].axis("off")
    its=np.array(toy["iterations"])
    axs[1].plot(its[:,1],"o-",label="node 2")
    axs[1].plot(its[:,2],"o-",label="node 3")
    axs[1].axhline(sol[1],color="C0",ls="--");axs[1].axhline(sol[2],color="C1",ls="--")
    axs[1].set(xlabel="Clamped propagation iteration",ylabel="Class-1 score",title="Weighted averages approach 13/14 and 11/14")
    axs[1].legend();axs[1].grid(alpha=.2)
    fig.savefig(folder/"graph-four-nodes.png");plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for ax,name in zip(axs,["moons_local","moons_dense"]):
        m=graphs[name];x=m["x"];w=m["w"];nl=len(data["moon_xl"])
        ii,jj=np.where(np.triu(w>0,1))
        lines=np.stack([x[ii],x[jj]],axis=1)
        ax.add_collection(LineCollection(lines,colors="#a2aab2",linewidths=.35,alpha=.3))
        ax.scatter(x[nl:,0],x[nl:,1],c=(m["f"][nl:,1]>=.5),cmap=CMAP,s=13)
        ax.scatter(x[:nl,0],x[:nl,1],c=data["moon_yl"],cmap=CMAP,s=110,marker="X",edgecolor="black",zorder=5)
        score=res["graphs"][name]
        ax.set(xlabel="x1",ylabel="x2",title=f"k={m['k']}, sigma={m['sigma']}: test {100*score['test_accuracy']:.1f}%")
        ax.autoscale();ax.set_aspect("equal")
    fig.savefig(folder/"moon-graphs.png");plt.close(fig)

    fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
    for name in graphs:
        conv=graphs[name]["convergence"]
        ax.semilogy([q["iteration"] for q in conv],[max(q["max_error_to_solution"],1e-16) for q in conv],"o-",label=name)
    ax.set(xlabel="Clamped propagation iteration",ylabel="Max difference from direct solution",title="An iteration budget has a measurable approximation error")
    ax.legend();ax.grid(alpha=.2)
    fig.savefig(folder/"graph-convergence.png");plt.close(fig)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",default="experiments/output/morning-semisupervised2026")
    ap.add_argument("--figures",default="assets/diagrams/morning-semisupervised2026")
    args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    rng=np.random.default_rng(20161111)
    xu,yu=blobs(rng,200);xt,yt=blobs(rng,500)
    xl=np.array([[-2.,-2.5],[2.,2.5]]);yl=np.array([0,1])
    mux,muy=moons(rng,150);mtx,mty=moons(rng,500)
    ang=np.array([.12*np.pi,.88*np.pi])
    ml0=np.column_stack([np.cos(ang),np.sin(ang)])
    ml1=np.column_stack([1-np.cos(ang),.5-np.sin(ang)])
    mlx=np.vstack([ml0,ml1]);mly=np.array([0,0,1,1])
    data={"xl":xl,"yl":yl,"xu":xu,"yu_cluster":yu,"yu_vertical":(xu[:,1]>=0).astype(int),
          "xt":xt,"yt_cluster":yt,"yt_vertical":(xt[:,1]>=0).astype(int),
          "moon_xl":mlx,"moon_yl":mly,"moon_xu":mux,"moon_yu":muy,"moon_xt":mtx,"moon_yt":mty}
    disc=fit_discriminative(xl,yl,xu)
    em=fit_em(xl,yl,xu)
    graphs={"blobs_local":fit_graph(xl,yl,xu,8,.6),
            "moons_local":fit_graph(mlx,mly,mux,8,.25),
            "moons_dense":fit_graph(mlx,mly,mux,80,1.)}
    result={"config":{"seed":20161111,"dtype":"float64","device":"cpu","torch":torch.__version__,
         "blobs":{"labeled":2,"unlabeled":400,"independent_test":1000,"means":[[-2,0],[2,0]],"standard_deviation":[.35,1.2],"labeled_inputs":xl,"labeled_targets":yl},
         "discriminative":{"parameters":3,"warmup_steps":200,"further_steps":300,"rounds":10,"steps_per_round":30,"learning_rate":.05,"unlabeled_weight":1.,"threshold":.9,"reduction":"separate labeled mean and unlabeled/selected mean","optimizer":"full-batch SGD, no momentum"},
         "em":{"iterations":30,"initial_means":xl,"initial_shared_covariance":2*np.eye(2),"initial_priors":[.5,.5]},
         "moons":{"labeled":4,"unlabeled":300,"independent_test":1000,"noise_std":.04,"labeled_inputs":mlx,"labeled_targets":mly},
         "evaluation":"Test inputs are excluded from fitting. Both semantic worlds use identical trained models. Oracle unlabeled labels enter these diagnostics only."},
        "hand":hand_calculations(),"em_states":em,"training":{},"comparison":{},"graphs":{}}
    arrays=dict(data)
    for name,m in disc.items():
        trace=[]
        for rd,theta in enumerate(m["states"]):
            pu=predict_logistic(theta,xu);pt=predict_logistic(theta,xt)
            trace.append({"round":rd,"further_steps":rd*30,"theta":theta,"weight_norm":float(np.linalg.norm(theta[:2])),
                          "unlabeled":{"cluster":assess(pu,yu),"vertical":assess(pu,data["yu_vertical"])},
                          "test_cluster_accuracy":accuracy(pt,yt),"test_vertical_accuracy":accuracy(pt,data["yt_vertical"])})
        result["training"][name]=trace
        result["comparison"][name]={"test_cluster_accuracy":trace[-1]["test_cluster_accuracy"],"test_vertical_accuracy":trace[-1]["test_vertical_accuracy"]}
        arrays[name+"_states"]=m["states"];arrays[name+"_unlabeled_probabilities"]=np.array([predict_logistic(q,xu) for q in m["states"]])
        for rd,ids in enumerate(m["selected_for_update"],1): arrays[f"{name}_round{rd}_selected_for_update"]=ids
    emu=predict_em(em[-1],xu);emt=predict_em(em[-1],xt)
    result["comparison"]["em"]={"test_cluster_accuracy":accuracy(emt,yt),"test_vertical_accuracy":accuracy(emt,data["yt_vertical"])}
    result["em_observations"]={"minimum_log_likelihood_increment":float(np.diff([s["log_likelihood"] for s in em]).min()),
        "initial_test_cluster_accuracy":accuracy(predict_em(em[0],xt),yt),
        "initial_test_vertical_accuracy":accuracy(predict_em(em[0],xt),data["yt_vertical"]),
        "unlabeled":{"cluster":assess(emu,yu),"vertical":assess(emu,data["yu_vertical"])}}
    arrays["em_unlabeled_probabilities"]=emu
    for name,m in graphs.items():
        is_blob=name.startswith("blobs")
        testx,testy=(xt,yt) if is_blob else (mtx,mty)
        trueu=yu if is_blob else muy
        nl=2 if is_blob else 4
        pt=graph_predict(m,testx)
        alltrue=np.concatenate([yl,yu]) if is_blob else np.concatenate([mly,muy])
        edge=m["w"]>0
        cross=edge&(alltrue[:,None]!=alltrue[None,:])
        result["graphs"][name]={"k":m["k"],"sigma":m["sigma"],"nodes":len(m["x"]),
            "undirected_edges":int(np.triu(edge,1).sum()),"cross_class_edges_diagnostic":int(np.triu(cross,1).sum()),
            "cross_class_weight_fraction_diagnostic":float(m["w"][cross].sum()/m["w"].sum()),
            "components":m["components"],"unlabeled_accuracy":accuracy(m["f"][nl:,1],trueu),
            "test_accuracy":accuracy(pt,testy),"convergence":m["convergence"],"laplacian_residual":m["laplacian_residual"],
            "solution_row_sum_range":m["solution_row_sum_range"]}
        if is_blob:
            result["comparison"]["graph"]={"test_cluster_accuracy":accuracy(pt,yt),"test_vertical_accuracy":accuracy(pt,data["yt_vertical"])}
        arrays[name+"_W"]=m["w"];arrays[name+"_F"]=m["f"];arrays[name+"_test_probabilities"]=pt
    p0=arrays["hard_unlabeled_probabilities"][0]
    pf=arrays["hard_unlabeled_probabilities"][-1]
    conf0=np.maximum(p0,1-p0);conff=np.maximum(pf,1-pf)
    candidates=np.flatnonzero(((p0>=.5)!=data["yu_vertical"])&(conf0>=.9)&(conff>conf0))
    result["first_confident_wrong_point"]=(None if len(candidates)==0 else
       {"zero_based_id":int(candidates[0]),"input":xu[candidates[0]],"world_b_target":int(data["yu_vertical"][candidates[0]]),
        "predicted_class":int(p0[candidates[0]]>=.5),"initial_probability_class1":float(p0[candidates[0]]),
        "hard_final_probability_class1":float(pf[candidates[0]]),
        "entropy_final_probability_class1":float(arrays["entropy_unlabeled_probabilities"][-1,candidates[0]])})
    result["fit_and_evaluate_seconds"]=time.perf_counter()-start
    result=plain(result)
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    np.savez_compressed(out/"data-and-models.npz",**arrays)
    figures(Path(args.figures),data,result,em,disc,graphs)
    print(json.dumps({"comparison":result["comparison"],"fit_and_evaluate_seconds":result["fit_and_evaluate_seconds"],"output":str(out),"figures":args.figures},ensure_ascii=False,indent=2))

if __name__=="__main__": main()
