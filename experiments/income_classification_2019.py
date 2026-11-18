"""2019 HW2: run both classifiers on eight explicitly constructed examples."""
import json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/income-classification-2019"
FIG=ROOT/"assets/figures/income-classification-2019"
U=np.array([[-2,-1],[-2,1],[0,-1],[0,1],[0,0],[0,2],[2,0],[2,2]],dtype=float)
Y=np.array([0,0,0,0,1,1,1,1],dtype=float)
V=np.array([[-1.5,-.5],[-.5,.5],[.5,.5],[1.5,1.5],[0,1.4],[0,.2]],dtype=float)
YV=np.array([0,0,1,1,0,1],dtype=float)
X=U*np.array([10.,1000.])+np.array([40.,2000.])
XV=V*np.array([10.,1000.])+np.array([40.,2000.])
def sigmoid(z):
    z=np.asarray(z,dtype=float)
    return np.exp(-np.logaddexp(0.,-z))
def ce_logits(z,y):
    return float(np.mean(np.logaddexp(0.,z)-y*z))
def objective(x,y,w,b,lam=0.):
    return ce_logits(x@w+b,y)+.5*lam*float(w@w)
def gradient(x,y,w,b,lam=0.):
    e=sigmoid(x@w+b)-y
    return x.T@e/len(y)+lam*w,float(e.mean())
def fit_logistic(x,y,lam=.001,steps=400,rate=.2):
    w=np.zeros(x.shape[1]);b=0.;history=[]
    for step in range(1,steps+1):
        gw,gb=gradient(x,y,w,b,lam)
        eta=rate/np.sqrt(step)
        w-=eta*gw;b-=eta*gb
        history.append({"step":step,"eta":eta,"objective":objective(x,y,w,b,lam),"ce":ce_logits(x@w+b,y),"accuracy":float(np.mean((sigmoid(x@w+b)>.5)==y)),"w":w.tolist(),"b":b})
    return w,b,history
def fit_generative(x,y):
    a=x[y==0];b=x[y==1];m0=a.mean(0);m1=b.mean(0)
    d0=a-m0;d1=b-m1
    c0=d0.T@d0/len(a);c1=d1.T@d1/len(b)
    cov=(len(a)*c0+len(b)*c1)/len(y)
    w=np.linalg.solve(cov,m1-m0)
    bias=float(-.5*m1@np.linalg.solve(cov,m1)+.5*m0@np.linalg.solve(cov,m0)+np.log(len(b)/len(a)))
    return {"mu0":m0,"mu1":m1,"cov0":c0,"cov1":c1,"cov":cov,"w1":w,"b1":bias,"w0":-w,"b0":-bias,"prior1":len(b)/len(y)}
def scores(x,y,w,b):
    p=sigmoid(x@w+b)
    return {"p1":p.tolist(),"predictions":(p>.5).astype(int).tolist(),"accuracy":float(np.mean((p>.5)==y)),"ce":ce_logits(x@w+b,y)}
def serial(o):
    if isinstance(o,np.ndarray):return o.tolist()
    if isinstance(o,np.generic):return o.item()
    raise TypeError(type(o).__name__)
def savefig(fig,name):
    fig.savefig(FIG/name,dpi=140,bbox_inches="tight",facecolor="white");plt.close(fig)
def run():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    mu=X.mean(0);sd=X.std(0);z=(X-mu)/sd;zv=(XV-mu)/sd
    initial=[]
    for name,a in [("raw",X),("standardized",z)]:
        gw,gb=gradient(a,Y,np.zeros(2),0.)
        w=-.2*gw;b=-.2*gb
        initial.append({"coordinates":name,"gradient_w":gw,"gradient_b":gb,"w_after":w,"b_after":b,"loss_before":np.log(2.),"loss_after":ce_logits(a@w+b,Y),"sample_clipped_ce":float(-np.mean(Y*np.log(np.clip(sigmoid(a@w+b),1e-6,1-1e-6))+(1-Y)*np.log(1-np.clip(sigmoid(a@w+b),1e-6,1-1e-6)))),"p_after":sigmoid(a@w+b)})
    models={}
    for lam in [0.,.001,.1,1.]:
        w,b,h=fit_logistic(z,Y,lam)
        models[str(lam)]={"w":w,"b":b,"train":scores(z,Y,w,b),"dev":scores(zv,YV,w,b),"history":h}
    graw=fit_generative(X,Y);gz=fit_generative(z,Y)
    praw=sigmoid(XV@graw["w1"]+graw["b1"]);pz=sigmoid(zv@gz["w1"]+gz["b1"])
    # Separate an objective used for training from the original sample's plotted scalar.
    wcheck=np.array([.8,-.4]);bcheck=.1;lam=.1;n=len(Y)
    gw,gb=gradient(z,Y,wcheck,bcheck,lam)
    plotted=lambda w: ce_logits(z@w+bcheck,Y)+lam*float(w@w)/n
    eps=1e-5;fd=[]
    for k in range(2):
        delta=np.zeros(2);delta[k]=eps
        fd.append((plotted(wcheck+delta)-plotted(wcheck-delta))/(2*eps))
    plain,_=gradient(z,Y,wcheck,bcheck,0.)
    regularization={"n":n,"lambda":lam,"w":wcheck,"b":bcheck,"mean_ce":ce_logits(z@wcheck+bcheck,Y),"training_objective":objective(z,Y,wcheck,bcheck,lam),"sample_plotted_scalar":plotted(wcheck),"training_gradient":gw,"sample_scalar_gradient":plain+2*lam*wcheck/n,"sample_scalar_finite_difference":fd,"penalty_gradient_train":lam*wcheck,"penalty_gradient_plot":2*lam*wcheck/n}
    combined=np.vstack([X,XV]);m_all=combined.mean(0);s_all=combined.std(0)
    go=fit_generative(np.vstack([z[Y==0],z[Y==0],z[Y==1]]),np.r_[np.zeros(8),np.ones(4)])
    onehot=np.array([[1.,0.],[0.,1.],[1.,0.],[0.,1.]])
    centered=onehot-onehot.mean(0);ocov=centered.T@centered/len(onehot)
    drop=onehot[:,1:];dcov=((drop-drop.mean(0)).T@(drop-drop.mean(0)))/len(drop)
    w=models["0.001"]["w"];b=models["0.001"]["b"]
    baseline=scores(zv,YV,w,b);permutations=[]
    permutation=np.array([2,5,1,4,0,3])
    for k,name in enumerate(["age","capital_gain"]):
        a=zv.copy();a[:,k]=a[permutation,k]
        p=scores(a,YV,w,b)
        permutations.append({"feature":name,"permutation":permutation,"ce":p["ce"],"ce_increase":p["ce"]-baseline["ce"],"accuracy":p["accuracy"]})
    with (OUT/"toy_predictions.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f);writer.writerow(["id","label"]);writer.writerows((i+1,y) for i,y in enumerate(baseline["predictions"]))
    with (OUT/"toy_training.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f);writer.writerow(["age","capital_gain","label"]);writer.writerows([*x,int(y)] for x,y in zip(X,Y))
    result={"data_origin":"Eight training examples and six validation examples constructed for this lesson; not Adult or Kaggle observations.","training":{"unit_coordinates":U,"raw_features":X,"labels":Y},"validation":{"unit_coordinates":V,"raw_features":XV,"labels":YV},"normalization":{"mean":mu,"std":sd,"train":z,"dev":zv,"combined_mean":m_all,"combined_std":s_all,"dev_if_fit_on_combined":(XV-m_all)/s_all},"first_step":initial,"logistic":models,"generative":{"raw":graw,"standardized":gz,"dev":scores(zv,YV,gz["w1"],gz["b1"]),"max_coordinate_probability_difference":float(np.max(np.abs(praw-pz))),"p0_original_orientation":sigmoid(zv@gz["w0"]+gz["b0"]),"label_if_p0_greater_half":np.where(sigmoid(zv@gz["w0"]+gz["b0"])>.5,0,1),"prior_shift":go},"regularization":regularization,"onehot":{"values":onehot,"covariance":ocov,"eigenvalues":np.linalg.eigvalsh(ocov),"null_direction":ocov@np.ones(2),"after_drop_first_covariance":dcov},"feature_comparison":{"standardized_weights":w,"raw_weights":w/sd,"raw_bias":float(b-(w/sd)@mu),"dev_baseline":baseline,"permutations":permutations},"batches":{"eight_examples_batch3_full_batches":[[0,1,2],[3,4,5]],"remaining":[6,7],"rate_steps_1_4_100":[.2,.1,.02]},"rounding":{"probabilities":[.49,.5,.51],"numpy_round":np.round([.49,.5,.51]).tolist(),"strict_greater":(np.array([.49,.5,.51])>.5).astype(int).tolist()}}
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,default=serial)+"\n",encoding="utf-8")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","figure.constrained_layout.use":True})
    blue="#315b9b";orange="#c56b2d";green="#1d7a65"
    fig,ax=plt.subplots(1,2,figsize=(12,4.8))
    for c,color in [(0,blue),(1,orange)]:
        mask=Y==c;ax[0].scatter(X[mask,0],X[mask,1],s=100,c=color,label=f"class {c}")
    for i,point in enumerate(X):ax[0].annotate(str(i+1),point,xytext=(6,6),textcoords="offset points")
    ax[0].set(xlabel="age",ylabel="capital_gain",title="Eight constructed training examples");ax[0].legend()
    ax[1].scatter(z[:,0],z[:,1],c=[blue if y==0 else orange for y in Y],s=100)
    xx=np.linspace(-1.8,1.8,100)
    ax[1].plot(xx,-(gz["w1"][0]*xx+gz["b1"])/gz["w1"][1],color=green,label="shared Gaussian")
    ax[1].plot(xx,-(w[0]*xx+b)/w[1],color="#7a4b9a",ls="--",label="logistic, 400 updates")
    ax[1].set(xlabel="standardized age",ylabel="standardized capital_gain",xlim=(-1.8,1.8),ylim=(-1.8,1.8),title="Two fitted decision boundaries");ax[1].legend(loc="upper center",bbox_to_anchor=(.5,-.20),fontsize=10,ncol=1)
    savefig(fig,"01-data-and-boundaries.png")
    fig,ax=plt.subplots(1,2,figsize=(12,4.5))
    ax[0].bar(["age","capital_gain"],np.abs(initial[0]["gradient_w"]),color=[blue,orange]);ax[0].set(title="Raw first gradient",ylabel="absolute gradient")
    ax[1].bar(["age","capital_gain"],np.abs(initial[1]["gradient_w"]),color=[blue,orange]);ax[1].set(title="Standardized first gradient",ylabel="absolute gradient")
    for a,r in zip(ax,initial):
        for k,g in enumerate(r["gradient_w"]):a.text(k,abs(g),f"{g:.6g}",ha="center",va="bottom")
        a.text(.02,.94,f"CE: {r['loss_before']:.6f} → {r['loss_after']:.6f}",transform=a.transAxes,va="top",fontsize=11)
        a.margins(y=.22)
    savefig(fig,"02-first-gradient.png")
    fig,ax=plt.subplots(1,2,figsize=(12,4.5))
    for lam,color in [("0.0",blue),("0.001",orange),("0.1",green),("1.0","#7a4b9a")]:
        h=models[lam]["history"];ax[0].plot([a["step"] for a in h],[a["ce"] for a in h],label=f"lambda={lam}",color=color)
    ax[0].set(xlabel="update",ylabel="training mean CE",title="Same data; four penalties");ax[0].legend()
    for name,seq,color in [("train",[a["accuracy"] for a in models["0.001"]["history"]],blue),("validation",[float(np.mean((sigmoid(zv@np.array(a["w"])+a["b"])>.5)==YV)) for a in models["0.001"]["history"]],orange)]:
        ax[1].plot(range(1,401),seq,label=name,color=color)
    ax[1].set(xlabel="update",ylabel="accuracy",ylim=(0,1.02),title="Loss changes while labels can stay fixed");ax[1].legend()
    savefig(fig,"03-training.png")
    fig,ax=plt.subplots(1,2,figsize=(12,4.5))
    ids=np.arange(1,7);p0=sigmoid(zv@gz["w0"]+gz["b0"])
    ax[0].bar(ids-.18,p0,width=.36,label="sample generative: P(0|x)",color=blue);ax[0].bar(ids+.18,1-p0,width=.36,label="converted: P(1|x)",color=orange)
    ax[0].axhline(.5,color="#666",ls=":");ax[0].set(xlabel="validation example",ylabel="probability",ylim=(0,1.30),title="The two probabilities add to one");ax[0].legend(fontsize=10)
    pprior=sigmoid(zv@go["w1"]+go["b1"])
    ax[1].plot(ids,pz,"o-",label="P(class 1)=1/2",color=orange);ax[1].plot(ids,pprior,"s--",label="P(class 1)=1/3",color=green);ax[1].axhline(.5,color="#666",ls=":");ax[1].set(xlabel="same validation example",ylabel="P(1|x)",ylim=(0,1.30),title="A different prior shifts every logit");ax[1].legend(fontsize=10)
    savefig(fig,"04-orientation-and-prior.png")
    fig,ax=plt.subplots(1,2,figsize=(12,4.5))
    positions=np.arange(2);ax[0].bar(positions-.18,regularization["penalty_gradient_train"],.36,label="update: lambda*w",color=blue);ax[0].bar(positions+.18,regularization["penalty_gradient_plot"],.36,label="plotted loss: 2*lambda*w/N",color=orange);ax[0].axhline(0,color="#777",lw=.8);ax[0].set(xticks=positions,xticklabels=["w_age=0.8","w_gain=-0.4"],ylabel="penalty gradient",title="Which scalar produces the update?");ax[0].legend(fontsize=10)
    ax[1].bar(["permute age","permute capital_gain"],[a["ce_increase"] for a in permutations],color=[blue,orange]);ax[1].set(ylabel="validation CE increase",title="Change one column; keep the model fixed");ax[1].axhline(0,color="#777",lw=.8)
    savefig(fig,"05-penalty-and-feature.png")
    print(json.dumps({"mean":mu,"std":sd,"first_step":initial,"logistic_lambda_001":{k:v for k,v in models["0.001"].items() if k!="history"},"generative":result["generative"],"regularization":regularization,"onehot":result["onehot"],"feature_comparison":result["feature_comparison"],"figures":5},ensure_ascii=False,indent=2,default=serial))
    return result
if __name__=="__main__":run()
