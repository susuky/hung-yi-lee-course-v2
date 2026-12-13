"""異常偵測助教課的可重跑算例。所有資料由本檔明確產生。"""
from pathlib import Path
import csv, json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve, auc
from scipy.special import logsumexp
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def savefig(fig, name):
    path = OUT / (name + ".png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return str(path)

def save_json(name, value):
    (OUT / (name + ".json")).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    return value

def classical_demo():
    rng = np.random.default_rng(42)
    cov = np.array([[0.36, 0.32], [0.32, 0.36]])
    def normal(n):
        return np.vstack([rng.multivariate_normal([-2,-2], cov, n//2),
                          rng.multivariate_normal([2,2], cov, n-n//2)])
    train, calibration, ordinary = normal(800), normal(200), normal(400)
    gap = rng.normal(0, 0.10, (100,2))
    off_axis = rng.normal([2,-2], 0.25, (100,2))
    test = np.vstack([ordinary, gap, off_axis])
    y = np.r_[np.zeros(400,dtype=int), np.ones(200,dtype=int)]
    kind = np.array(["normal"]*400 + ["gap"]*100 + ["off_axis"]*100)
    gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=42).fit(train)
    pca = PCA(n_components=1).fit(train)
    forest = IsolationForest(n_estimators=200, max_samples=100, random_state=42).fit(train)
    scorers = {
        "GMM": lambda a: -gmm.score_samples(a),
        "PCA": lambda a: np.sum((a-pca.inverse_transform(pca.transform(a)))**2,axis=1),
        "IsolationForest": lambda a: -forest.score_samples(a),
    }
    xx, yy = np.meshgrid(np.linspace(-5,5,180), np.linspace(-5,5,180))
    grid = np.c_[xx.ravel(),yy.ravel()]
    fig, axes = plt.subplots(1,3,figsize=(15,4.4),constrained_layout=True)
    metrics, scores = {}, {}
    for ax,(name,score) in zip(axes,scorers.items()):
        threshold = float(np.quantile(score(calibration),0.95))
        s = score(test); scores[name] = s
        alarm = s > threshold
        m = {"threshold":threshold,"TP":int(np.sum(alarm & (y==1))),
             "FP":int(np.sum(alarm & (y==0))),"TN":int(np.sum(~alarm & (y==0))),
             "FN":int(np.sum(~alarm & (y==1))),
             "TPR":float(alarm[y==1].mean()),"FPR":float(alarm[y==0].mean()),
             "gap_TPR":float(alarm[kind=="gap"].mean()),
             "off_axis_TPR":float(alarm[kind=="off_axis"].mean()),
             "AUROC":float(roc_auc_score(y,s)),"AP":float(average_precision_score(y,s))}
        metrics[name]=m
        z=score(grid).reshape(xx.shape)
        im=ax.contourf(xx,yy,z,levels=24,cmap="magma")
        ax.contour(xx,yy,z,levels=[threshold],colors=["cyan"],linestyles=["--"],linewidths=1.2)
        ax.scatter(train[::4,0],train[::4,1],c="white",s=5,alpha=.6)
        ax.scatter(gap[::10,0],gap[::10,1],c="#37c5f0",marker="x",s=35,label="gap")
        ax.scatter(off_axis[::10,0],off_axis[::10,1],c="#51e680",marker="+",s=45,label="off axis")
        ax.set(title=name,xlabel="x1",ylabel="x2",xlim=(-5,5),ylim=(-5,5))
        ax.set_aspect("equal"); ax.legend(loc="upper left",fontsize=8)
        fig.colorbar(im,ax=ax,shrink=.7,label="anomaly score")
    savefig(fig,"classical-comparison")
    with (OUT/"classical-test-scores.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f);writer.writerow(["x1","x2","anomaly","kind",*scorers])
        for i,x in enumerate(test):writer.writerow([*x,int(y[i]),kind[i],*[scores[k][i] for k in scorers]])
    np.savez(OUT/"classical-data.npz",train=train,calibration=calibration,test=test,labels=y)
    return save_json("classical-metrics",metrics)

def pca_geometry():
    u=np.array([1.,1.])/math.sqrt(2)
    points=np.array([[2.,2.],[2.,-2.],[8.,8.]])
    projection=(points@u)[:,None]*u
    errors=np.sum((points-projection)**2,axis=1)
    fig,ax=plt.subplots(figsize=(7,5))
    ax.plot([-3,9],[-3,9],color="gray",label="retained direction")
    colors=["#1976d2","#c62828","#7b1fa2"]
    for name,x,p,c in zip(["ordinary","off axis","far along axis"],points,projection,colors):
        ax.scatter(*x,color=c,s=60,label=f"{name}: SSE={np.sum((x-p)**2):.0f}")
        ax.plot([x[0],p[0]],[x[1],p[1]],"--",color=c)
    ax.axhline(0,color="lightgray");ax.axvline(0,color="lightgray")
    ax.set(xlim=(-3,9),ylim=(-3,9),xlabel="x1",ylabel="x2")
    ax.set_aspect("equal");ax.legend()
    savefig(fig,"pca-projection")
    return save_json("pca-geometry",{"points":points.tolist(),"projection":projection.tolist(),"squared_error":errors.tolist(),"full_basis_error":[0.,0.,0.]})

def isolation_paths():
    points=np.array([0.,0.1,0.4,5.])
    rng=np.random.default_rng(42)
    def cut(indices,depth,out):
        if len(indices)==1:
            out[indices[0]]=depth;return
        values=points[indices]
        split=rng.uniform(values.min(),values.max())
        cut(indices[values<split],depth+1,out)
        cut(indices[values>=split],depth+1,out)
    depths=[]
    for _ in range(5000):
        d=np.zeros(4);cut(np.arange(4),0,d);depths.append(d)
    mean=np.mean(depths,axis=0)
    c=2*sum(1/j for j in range(1,4))-2*(4-1)/4
    score=2**(-mean/c)
    fig,ax=plt.subplots(figsize=(7,4))
    ax.bar(["C=0","A=0.1","D=0.4","B=5"],mean,color=["#4a73a8"]*3+["#cf563b"])
    ax.set(ylabel="Mean path length over 5,000 trees",ylim=(0,3.5))
    for i,v in enumerate(mean):ax.text(i,v+.06,f"{v:.3f}",ha="center")
    savefig(fig,"isolation-paths")
    return save_json("isolation-paths",{"points":points.tolist(),"first_cut_isolates_B_probability":(5-.4)/5,
        "trees":5000,"mean_path":mean.tolist(),"c4":c,"original_paper_score":score.tolist()})

def metric_example():
    scores=np.array([.98,.90,.88,.80,.70,.60,.55,.40,.30,.20,.15,.05])
    y=np.array([1,0,1,0,1,0,0,0,1,0,0,0])
    rows=[]
    for threshold in [.85,.65,.50,.25]:
        alarm=scores>threshold
        tp=int(np.sum(alarm&(y==1)));fp=int(np.sum(alarm&(y==0)))
        rows.append({"threshold":threshold,"TP":tp,"FP":fp,"FN":4-tp,"TN":8-fp,
                     "TPR":tp/4,"FPR":fp/8,"precision":tp/(tp+fp)})
    fpr,tpr,_=roc_curve(y,scores)
    precision,recall,_=precision_recall_curve(y,scores)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot(fpr,tpr,"o-");axes[0].plot([0,1],[0,1],"--",color="gray")
    axes[0].set(xlabel="False positive rate",ylabel="True positive rate",title="ROC")
    axes[1].step(recall,precision,where="post")
    axes[1].axhline(y.mean(),linestyle="--",color="gray",label="positive prevalence = 1/3")
    axes[1].set(xlabel="Recall",ylabel="Precision",title="Precision-recall")
    axes[1].legend()
    for ax in axes:ax.set(xlim=(0,1.02),ylim=(0,1.05));ax.grid(alpha=.2)
    savefig(fig,"roc-pr")
    return save_json("metric-example",{"scores":scores.tolist(),"labels":y.tolist(),"thresholds":rows,
        "AUROC":float(roc_auc_score(y,scores)),"AP":float(average_precision_score(y,scores)),
        "trapezoidal_PR_area":float(auc(recall,precision))})

def mixture_responsibility():
    z=np.array([-2.,0.,3.])
    responsibility=np.array([[.9,.1],[.6,.4],[.1,.9]])
    n_k=responsibility.sum(axis=0)
    weight=n_k/len(z)
    mean=(responsibility*z[:,None]).sum(axis=0)/n_k
    variance=(responsibility*(z[:,None]-mean)**2).sum(axis=0)/n_k
    def energy(x):
        return -logsumexp(np.log(weight)-.5*np.log(2*math.pi*variance)
                          -.5*(x[:,None]-mean)**2/variance,axis=1)
    probe=np.array([-2.,0.,3.,8.])
    grid=np.linspace(-7,10,400)
    fig,ax=plt.subplots(figsize=(8,4))
    for k in range(2):
        density=weight[k]*np.exp(-.5*(grid-mean[k])**2/variance[k])/np.sqrt(2*math.pi*variance[k])
        ax.plot(grid,density,"--",label=f"weighted component {k+1}")
    ax.plot(grid,np.exp(-energy(grid)),color="black",label="mixture density")
    ax.scatter(z,np.zeros(3),color="#c62828",marker="x",s=50)
    ax.set(xlabel="latent z",ylabel="density");ax.legend()
    savefig(fig,"mixture-responsibilities")
    return save_json("mixture-responsibilities",{"z":z.tolist(),"responsibility":responsibility.tolist(),
        "effective_count":n_k.tolist(),"weight":weight.tolist(),"mean":mean.tolist(),"variance":variance.tolist(),
        "probe":probe.tolist(),"energy":energy(probe).tolist(),"inverse_variance_penalty":float(np.sum(1/variance))})

def latent_search():
    import torch
    torch.set_num_threads(2)
    records={}
    for name,x in [("normal",torch.tensor([2.,0.])),("anomaly",torch.tensor([2.,3.]))]:
        z=torch.tensor(0.,requires_grad=True)
        rows=[]
        for step in range(9):
            generated=torch.stack([z,torch.zeros_like(z)])
            residual=torch.sum(torch.abs(x-generated))
            f_x=torch.stack([x[0],2*x[1]])
            f_g=torch.stack([generated[0],2*generated[1]])
            feature=torch.sum(torch.abs(f_x-f_g))
            loss=.9*residual+.1*feature
            rows.append({"step":step,"z":float(z.detach()),"residual":float(residual.detach()),
                         "feature":float(feature.detach()),"score":float(loss.detach())})
            if step<8:
                loss.backward()
                with torch.no_grad():z-=.25*z.grad
                z.grad.zero_()
        records[name]=rows
    fig,ax=plt.subplots(figsize=(7,4))
    for name,rows in records.items():ax.plot([r["step"] for r in rows],[r["score"] for r in rows],"o-",label=name)
    ax.set(xlabel="Updates of z (G and feature map fixed)",ylabel="0.9 residual + 0.1 feature loss")
    ax.legend();ax.grid(alpha=.2);savefig(fig,"latent-search")
    return save_json("latent-search",records)

if __name__=="__main__":
    for f in [classical_demo,pca_geometry,isolation_paths,metric_example,mixture_responsibility,latent_search]:
        print(f.__name__);print(json.dumps(f(),ensure_ascii=False,indent=2))
