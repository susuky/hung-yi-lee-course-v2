# %%
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
OUT = ROOT / "experiments/output/ensemble-2016"
FIG = ROOT / "assets/experiments/ensemble-2016"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
results = {}
np.set_printoptions(precision=6, suppress=True)
plt.rcParams.update({"font.size":11, "axes.spines.top":False, "axes.spines.right":False})
print("NumPy",np.__version__)
print("五個實驗：bootstrap、forest、AdaBoost、gradient boosting、stacking")

# %%
draw = np.array([0,0,2,3])
counts = np.bincount(draw,minlength=4)
n_values = np.array([4,10,100,1000])
oob_prob = (1-1/n_values)**n_values
m = np.arange(1,101)
variance = {str(rho):(rho+(1-rho)/m) for rho in [0.,.1,.8]}
results["bootstrap"] = {"draw":draw.tolist(),"counts":counts.tolist(),
    "n":n_values.tolist(),"oob_probability":oob_prob.tolist()}
results["variance"] = {rho:float(v[-1]) for rho,v in variance.items()}
print("抽樣索引 =",draw,"出現次數 =",counts,"OOB =",np.flatnonzero(counts==0))
print("N 與 OOB 機率 =",list(zip(n_values.tolist(),oob_prob.tolist())))
print("100 個估計量，sigma²=1 的平均變異數 =",results["variance"])
fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
ax[0].bar(np.arange(4)+1,counts,color=["#17657d","#d56b36","#17657d","#17657d"])
ax[0].set(xticks=np.arange(4)+1,xlabel="Training example",ylabel="Times sampled",title="Bootstrap draw: [1, 1, 3, 4]")
for rho,v in variance.items(): ax[1].plot(m,v,label=f"rho = {rho}")
ax[1].set(xlabel="Number of models",ylabel="Variance / sigma²",title="Correlated errors leave a floor")
ax[1].legend()
fig.savefig(FIG/"bootstrap-variance.png",dpi=150);plt.close(fig)

# %%
def fit_tree(X, y, depth, rng, max_features=2, min_leaf=3):
    p = float(y.mean())
    if depth == 0 or len(y) < 2*min_leaf or p in (0.,1.):
        return ("leaf",p)
    best = None
    parent_score = len(y)*p*(1-p)
    features = rng.choice(X.shape[1],size=max_features,replace=False)
    for j in features:
        order = np.argsort(X[:,j],kind="stable")
        xj, yy = X[order,j],y[order]
        split = np.arange(1,len(y))
        good = (xj[:-1]<xj[1:]) & (split>=min_leaf) & (len(y)-split>=min_leaf)
        pos = np.cumsum(yy)[:-1]
        right = yy.sum()-pos
        score = pos*(1-pos/split)+right*(1-right/(len(y)-split))
        score[~good]=np.inf
        k=int(np.argmin(score))
        if np.isfinite(score[k]) and score[k]<parent_score and (best is None or score[k]<best[0]):
            best=(float(score[k]),int(j),float((xj[k]+xj[k+1])/2))
    if best is None:
        return ("leaf",p)
    _,j,threshold=best
    left=X[:,j]<threshold
    return ("split",j,threshold,
            fit_tree(X[left],y[left],depth-1,rng,max_features,min_leaf),
            fit_tree(X[~left],y[~left],depth-1,rng,max_features,min_leaf))

def tree_probability(tree,X):
    if tree[0]=="leaf":
        return np.full(len(X),tree[1])
    _,j,threshold,left_tree,right_tree=tree
    left=X[:,j]<threshold
    prediction=np.empty(len(X))
    prediction[left]=tree_probability(left_tree,X[left])
    prediction[~left]=tree_probability(right_tree,X[~left])
    return prediction

def tree_vote(tree,X):
    return (tree_probability(tree,X)>=.5).astype(float)

def forest_vote(trees,X):
    return np.mean([tree_vote(t,X) for t in trees],axis=0)

print("分裂準則、葉節點機率、單樹投票與森林投票已定義。")

# %%
rng = np.random.default_rng(20261114)
def make_wave(n):
    X=rng.uniform(0,1,(n,2))
    y=(X[:,1]>.5+.25*np.sin(3*np.pi*X[:,0])).astype(int)
    flip=rng.random(n)<.08
    y[flip]=1-y[flip]
    return X,y
Xtr,ytr=make_wave(256)
Xva,yva=make_wave(256)
Xte,yte=make_wave(2048)
trees={}
trees["Single depth 2"]=[fit_tree(Xtr,ytr,2,np.random.default_rng(10))]
trees["Single depth 6"]=[fit_tree(Xtr,ytr,6,np.random.default_rng(10))]
oob={}
for name,features,seed in [("Bagging depth 6",2,20),("Random forest depth 6",1,30)]:
    gen=np.random.default_rng(seed)
    fitted=[]; oob_sum=np.zeros(len(ytr)); oob_count=np.zeros(len(ytr),int)
    for _ in range(100):
        sample=gen.integers(0,len(ytr),len(ytr))
        tree=fit_tree(Xtr[sample],ytr[sample],6,gen,max_features=features)
        fitted.append(tree)
        unseen=np.bincount(sample,minlength=len(ytr))==0
        oob_sum[unseen]+=tree_vote(tree,Xtr[unseen])
        oob_count[unseen]+=1
    trees[name]=fitted
    eligible=oob_count>0
    oob[name]={"coverage":float(eligible.mean()),
        "min_votes":int(oob_count.min()),
        "error":float(np.mean((oob_sum[eligible]/oob_count[eligible]>=.5)!=ytr[eligible]))}
metrics={}
for name,model in trees.items():
    metrics[name]={split:float(np.mean((forest_vote(model,X)>=.5)!=y))
        for split,X,y in [("train",Xtr,ytr),("validation",Xva,yva),("test",Xte,yte)]}
selected=min(metrics,key=lambda n:metrics[n]["validation"])
results["forest"]={"data_sizes":[256,256,2048],"label_flip_probability":.08,
    "models":metrics,"oob":oob,"selected_by_validation":selected}
print(json.dumps(results["forest"],ensure_ascii=False,indent=2))

# %%
axis=np.linspace(0,1,160)
xx,yy=np.meshgrid(axis,axis)
grid=np.column_stack([xx.ravel(),yy.ravel()])
fig,axs=plt.subplots(2,2,figsize=(10,8),layout="constrained")
for ax,(name,model) in zip(axs.ravel(),trees.items()):
    decision=(forest_vote(model,grid)>=.5).reshape(xx.shape)
    ax.contourf(xx,yy,decision,levels=[-.5,.5,1.5],colors=["#ffe0cf","#c9e8ed"])
    ax.plot(axis,.5+.25*np.sin(3*np.pi*axis),color="#333333",lw=1.2,label="True boundary")
    ax.scatter(Xtr[:,0],Xtr[:,1],c=ytr,cmap=ListedColormap(["#b34824","#12687e"]),s=10,alpha=.65)
    met=metrics[name]
    ax.set(xlim=(0,1),ylim=(0,1),xlabel="x1",ylabel="x2",
        title=f"{name}\ntrain {met['train']:.3f} | validation {met['validation']:.3f} | test {met['test']:.3f}")
fig.savefig(FIG/"tree-and-forest.png",dpi=140);plt.close(fig)
print("比較的是同一筆資料與固定設定；驗證集選到：",selected)

# %%
wrong=np.array([False,True,False,False])
epsilon=float(wrong.mean())
d=np.sqrt((1-epsilon)/epsilon)
u=np.where(wrong,d,1/d)
D=u/u.sum()
results["four_point"]={"epsilon":epsilon,"d":float(d),"unnormalized":u.tolist(),
    "normalized":D.tolist(),"old_classifier_new_error":float(D[wrong].sum())}
print(json.dumps(results["four_point"],ensure_ascii=False,indent=2))

# %%
names=np.array(list("ABCDEFGHIJ"))
Xtoy=np.array([[1.5,2.1],[1.9,2.5],[2.3,1.8],[.4,.9],[.5,.3],
               [1.6,.9],[2.1,.8],[1.7,.2],[2.8,2.2],[2.9,.4]])
ytoy=np.array([1,1,1,1,1,-1,-1,-1,-1,-1])
def stump_predictions(X):
    return np.array([np.where(X[:,0]<1,1,-1),
                     np.where(X[:,0]<2.6,1,-1),
                     np.where(X[:,1]>1.4,1,-1)])
predictions=stump_predictions(Xtoy)
wrong_matrix=predictions!=ytoy
print("各 stump 原始錯誤數 =",wrong_matrix.sum(axis=1))
for i,row in enumerate(wrong_matrix):
    print(f"f{i+1} 錯誤點：",names[row])
results["toy_definition"]={"names":names.tolist(),"X":Xtoy.tolist(),"y":ytoy.tolist(),
    "predictions":predictions.tolist(),"coordinate_origin":"Self-designed; same class/stump relations as slides 24-27."}

# %%
D=np.full(10,.1)
F=np.zeros(10)
alpha_sum=0.
u=np.ones(10)
trace=[]
weight_history=[D.copy()]
for t in range(30):
    errors=wrong_matrix@D
    # 三個候選的第一輪誤差相同，依 f1、f2、f3 順序處理平手。
    chosen=int(np.flatnonzero(np.isclose(errors,errors.min(),rtol=0,atol=1e-12))[0])
    eps=float(errors[chosen])
    alpha=float(.5*np.log((1-eps)/eps))
    before=D.copy()
    u*=np.exp(-alpha*ytoy*predictions[chosen])
    D=before*np.exp(-alpha*ytoy*predictions[chosen])
    D/=D.sum()
    F+=alpha*predictions[chosen]
    alpha_sum+=alpha
    margin=ytoy*F
    trace.append({"round":t+1,"stump":chosen+1,"epsilon":eps,"d":float(np.exp(alpha)),
        "alpha":alpha,"weights_before":before.tolist(),"weights_after":D.tolist(),
        "old_stump_error_after":float(D[wrong_matrix[chosen]].sum()),
        "train_error":float(np.mean(np.where(F>=0,1,-1)!=ytoy)),
        "exp_loss":float(np.mean(np.exp(-margin))),
        "product_bound":float(np.prod([2*np.sqrt(r["epsilon"]*(1-r["epsilon"])) for r in trace]+[2*np.sqrt(eps*(1-eps))])),
        "raw_margin":margin.tolist(),"normalized_margin":(margin/alpha_sum).tolist(),
        "alpha_sum":alpha_sum,"scores":F.tolist()})
    weight_history.append(D.copy())
results["adaboost"]={"rounds":trace,"first_three_alphas":[r["alpha"] for r in trace[:3]],
    "first_three_errors":[r["epsilon"] for r in trace[:3]],
    "identity_max_gap":float(max(abs(r["exp_loss"]-r["product_bound"]) for r in trace))}
for r in trace[:3]:
    print(f"t={r['round']}, f{r['stump']}: epsilon={r['epsilon']:.9f}, d={r['d']:.9f}, alpha={r['alpha']:.9f}")
    print("  next weights =",np.array(r["weights_after"]))
    print("  old stump new error =",r["old_stump_error_after"],"ensemble error =",r["train_error"])
print("第 3 輪十個 margin =",np.array(trace[2]["raw_margin"]))
print("指數 loss 與乘積界最大差 =",results["adaboost"]["identity_max_gap"])

# %%
fig,axs=plt.subplots(2,2,figsize=(11,8),layout="constrained")
heat=np.array(weight_history[:4]).T
im=axs[0,0].imshow(heat,aspect="auto",cmap="YlGnBu",vmin=0,vmax=.3)
axs[0,0].set(xticks=range(4),xticklabels=["initial","after 1","after 2","after 3"],
    yticks=range(10),yticklabels=names,title="Probability assigned to each point")
fig.colorbar(im,ax=axs[0,0],label="D")
tt=np.arange(1,31)
axs[0,1].plot(tt,[r["train_error"] for r in trace],label="Training error")
axs[0,1].plot(tt,[r["exp_loss"] for r in trace],label="Exponential loss / bound")
axs[0,1].set(xlabel="Round",ylabel="Value",title="Zero error still leaves a loss")
axs[0,1].legend()
for n in [3,10,30]:
    values=np.sort(trace[n-1]["normalized_margin"])
    axs[1,0].step(values,np.arange(1,11)/10,where="post",label=f"T={n}")
axs[1,0].set(xlabel="Normalized margin",ylabel="Fraction <= margin",xlim=(-.1,1),ylim=(0,1.05))
axs[1,0].legend()
gx,gy=np.meshgrid(np.linspace(0,3.2,180),np.linspace(0,2.8,160))
g=np.column_stack([gx.ravel(),gy.ravel()])
score=sum(r["alpha"]*stump_predictions(g)[r["stump"]-1] for r in trace[:3])
axs[1,1].contourf(gx,gy,(score>=0).reshape(gx.shape),levels=[-.5,.5,1.5],colors=["#ffe0cf","#c9e8ed"])
for name,(x,y),label in zip(names,Xtoy,ytoy):
    axs[1,1].text(x,y,name+("+" if label==1 else "−"),ha="center",color="#12687e" if label==1 else "#b34824")
axs[1,1].set(title="Three weighted stumps; all 10 correct",xlabel="x1",ylabel="x2")
fig.savefig(FIG/"adaboost-ten-points.png",dpi=140);plt.close(fig)
print("T=3, 10, 30 的最小正規化 margin：",
      [float(min(trace[n-1]["normalized_margin"])) for n in [3,10,30]])
print("T=3, 10, 30 的指數 loss：",[trace[n-1]["exp_loss"] for n in [3,10,30]])

# %%
wrong_weight,correct_weight=3.,7.
optimal_alpha=.5*np.log(correct_weight/wrong_weight)
min_loss=wrong_weight*np.exp(optimal_alpha)+correct_weight*np.exp(-optimal_alpha)
target=np.array([1.,2.,4.])
g0=np.full(3,target.mean())
residual=target-g0
direction=np.r_[np.repeat(residual[:2].mean(),2),residual[2]]
regression={}
for eta in [0.,.5,1.]:
    prediction=g0+eta*direction
    regression[str(eta)]={"prediction":prediction.tolist(),"sse":float(np.sum((target-prediction)**2))}
results["gradient_boosting"]={"alpha":float(optimal_alpha),"minimum_unnormalized_exp_loss":float(min_loss),
    "target":target.tolist(),"g0":g0.tolist(),"negative_gradient_for_half_squared_loss":residual.tolist(),
    "stump_direction":direction.tolist(),"steps":regression}
print(json.dumps(results["gradient_boosting"],ensure_ascii=False,indent=2))

# %%
fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
a=np.linspace(-.5,1.5,250)
ax[0].plot(a,3*np.exp(a)+7*np.exp(-a))
ax[0].scatter([optimal_alpha],[min_loss],c="#d56b36")
ax[0].axvline(optimal_alpha,ls="--",lw=1,color="#d56b36")
ax[0].set(xlabel="alpha",ylabel="Unnormalized exponential loss",title=f"Minimum at alpha={optimal_alpha:.4f}")
xx=np.arange(3)+1
ax[1].plot(xx,target,"ko-",label="Target")
for eta in [0.,.5,1.]:
    values=regression[str(eta)]
    ax[1].plot(xx,values["prediction"],"o--",label=f"eta={eta}; SSE={values['sse']:.3f}")
ax[1].set(xticks=xx,xlabel="Example",ylabel="Prediction",title="A stump fits the residuals")
ax[1].legend()
fig.savefig(FIG/"gradient-line-search.png",dpi=150);plt.close(fig)

# %%
def fit_logistic(X,y,penalty=.001):
    design=np.column_stack([np.ones(len(X)),X])
    def objective(w):
        z=design@w
        loss=np.mean(np.logaddexp(0,z)-y*z)+.5*penalty*(w[1:]@w[1:])
        grad=design.T@(expit(z)-y)/len(y)
        grad[1:]+=penalty*w[1:]
        return loss,grad
    solution=minimize(objective,np.zeros(design.shape[1]),jac=True,method="BFGS",options={"gtol":1e-9})
    return solution.x

def logistic_probability(weight,X):
    return expit(np.column_stack([np.ones(len(X)),X])@weight)

rg=np.random.default_rng(409)
def stack_data(n):
    X=rg.normal(size=(n,2))
    y=(X[:,0]+.45*X[:,1]+.5*rg.normal(size=n)>0).astype(int)
    return X,y
splits={key:stack_data(n) for key,n in [("A",240),("B",240),("C",240),("D",1200)]}
XA,yA=splits["A"]
base_x1=fit_logistic(XA[:,[0]],yA)
base_x2=fit_logistic(XA[:,[1]],yA)
meta_features={}
for key,(X,y) in splits.items():
    memo=np.where(yA==1,.99,.01) if key=="A" else np.full(len(X),.9)
    meta_features[key]=np.column_stack([logistic_probability(base_x1,X[:,[0]]),
         logistic_probability(base_x2,X[:,[1]]),memo])
leaky=fit_logistic(meta_features["A"],yA)
heldout=fit_logistic(meta_features["B"],splits["B"][1])
stack_metrics={}
for label,weight in [("Meta trained on A",leaky),("Meta trained on B",heldout)]:
    stack_metrics[label]={"weights":weight.tolist(),
        "errors":{key:float(np.mean((logistic_probability(weight,meta_features[key])>=.5)!=y))
                  for key,(X,y) in splits.items()}}
base_test={name:float(np.mean((meta_features["D"][:,i]>=.5)!=splits["D"][1]))
           for i,name in enumerate(["x1 model","x2 model","memorizer"])}
results["stacking"]={"sizes":{key:len(y) for key,(X,y) in splits.items()},
    "models":stack_metrics,"base_test_errors":base_test,
    "memorizer_rule":"Returns .99/.01 for A labels, .9 for unseen examples."}
print(json.dumps(results["stacking"],ensure_ascii=False,indent=2))

# %%
fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
xx=np.arange(3)
ax[0].bar(xx-.17,leaky[1:],width=.34,label="Meta trained on A")
ax[0].bar(xx+.17,heldout[1:],width=.34,label="Meta trained on B")
ax[0].set(xticks=xx,xticklabels=["x1 model","x2 model","memorizer"],
    ylabel="Coefficient",title="How the meta model assigns trust")
ax[0].legend()
for offset,(name,metrics_) in zip([-.17,.17],stack_metrics.items()):
    ax[1].bar(np.arange(4)+offset,[metrics_["errors"][key] for key in ["A","B","C","D"]],
              width=.34,label=name)
ax[1].set(xticks=np.arange(4),xticklabels=["A: base train","B: meta train","C: validation","D: test"],
    ylabel="Error rate",ylim=(0,.6),title="An impressive training score can select a memorizer")
ax[1].tick_params(axis="x",rotation=16)
fig.savefig(FIG/"stacking-heldout.png",dpi=150);plt.close(fig)
print("把 meta model 的訓練資料從 A 換到 B，測試 error：",
      stack_metrics["Meta trained on A"]["errors"]["D"],"→",
      stack_metrics["Meta trained on B"]["errors"]["D"])

# %%
results["figures"]=["assets/experiments/ensemble-2016/"+name for name in
    ["bootstrap-variance.png","tree-and-forest.png","adaboost-ten-points.png","gradient-line-search.png","stacking-heldout.png"]]
(OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("Saved:",OUT/"results.json")
print("Figures:",*results["figures"],sep="\n")
