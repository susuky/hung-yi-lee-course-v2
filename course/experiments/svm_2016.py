"""SVM 原理實算：loss、support vectors、kernel、C/gamma。
執行：python experiments/svm_2016.py
套件：numpy、scikit-learn、matplotlib、Pillow。
所有資料為本講義生成；原課影片沒有這些數值。
"""
from pathlib import Path
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn import __version__ as sklearn_version
from sklearn.svm import SVC
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/svm-2016"
FIG = ROOT / "assets/diagrams/svm2016"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})

def plain(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    raise TypeError(type(x).__name__)

def save(name, fig):
    fig.savefig(FIG / (name + ".png"), dpi=100, facecolor="white")
    with Image.open(FIG / (name + ".png")) as im:
        im.save(FIG / (name + ".webp"), "WEBP", quality=90)
    plt.close(fig)

def phi(x):
    x = np.asarray(x)
    return np.column_stack((x[:, 0] ** 2, np.sqrt(2) * x[:, 0] * x[:, 1], x[:, 1] ** 2))

m = np.array([-2., -1., 0., .2, 1., 2., 3.])
loss_rows = []
for value in m:
    sigmoid = 1 / (1 + np.exp(-value))
    loss_rows.append(dict(margin=value, square=(value-1)**2,
        sigmoid_square=(sigmoid-1)**2, logistic=np.logaddexp(0, -value),
        normalized_logistic=np.logaddexp(0, -value)/np.log(2),
        hinge=max(0,1-value), logistic_slope=-1/(1+np.exp(value)),
        hinge_slope=-1. if value < 1 else 0.))
fig, ax = plt.subplots(figsize=(12.8, 7.2))
u = np.linspace(-3, 3.5, 600)
ax.plot(u, (u-1)**2, label="square: (m-1)^2", color="#b64c2a")
ax.plot(u, (1/(1+np.exp(-u))-1)**2, label="sigmoid + square", color="#4389a2")
ax.plot(u, np.logaddexp(0,-u)/np.log(2), label="logistic / ln(2)", color="#308557")
ax.plot(u, np.maximum(0,1-u), label="hinge", color="#6642a5", lw=3)
ax.plot(u, (u<=0).astype(float), label="0-1 (tie counted as error)", color="#333333", ls=":")
ax.set(xlim=(-3,3.5), ylim=(-.05,4.5), xlabel="Signed score m = y f(x)", ylabel="Loss",
       title="Correct sign starts at m > 0; zero hinge starts at m >= 1")
ax.axvline(0, color="#999", lw=.8); ax.axvline(1, color="#999", lw=.8)
ax.legend(loc="upper right"); ax.grid(alpha=.16); fig.tight_layout()
save("loss-curves", fig)

X = np.array([[-2.], [-1.], [1.], [2.]])
y = np.array([-1,-1,1,1])
linear_rows=[]
for C in [.01,.1,1.,10.]:
    model=SVC(kernel="linear", C=C, tol=1e-10).fit(X,y)
    f=model.decision_function(X); margins=y*f; slack=np.maximum(0,1-margins)
    dual=np.zeros(len(y));dual[model.support_]=model.dual_coef_[0]
    linear_rows.append(dict(C=C,w=model.coef_[0],b=model.intercept_[0],
        scores=f,margins=margins,slack=slack,support_indices=model.support_,
        signed_dual=dual,dual_alpha=dual*y,
        objective=.5*np.sum(model.coef_**2)+C*np.sum(slack)))
model=SVC(kernel="linear",C=1,tol=1e-10).fit(X,y)
manual_score=model.dual_coef_[0] @ (model.support_vectors_ @ X.T)+model.intercept_[0]
reconstruction_error=float(np.max(np.abs(manual_score-model.decision_function(X))))
fig, axes=plt.subplots(1,2,figsize=(12.8,5.5),sharey=True)
for ax,C in zip(axes,[.1,1.]):
    r=next(r for r in linear_rows if r["C"]==C)
    w=float(r["w"][0]);b=float(r["b"])
    z=np.linspace(-3,3,300)
    ax.plot(z,w*z+b,color="#333",label="f(x)")
    ax.axhline(0,color="#888",lw=.8)
    for h in [-1,1]:ax.axhline(h,color="#8b67b0",ls="--")
    ax.scatter(X[:,0],r["scores"],c=y,cmap="coolwarm",vmin=-1,vmax=1,s=100,zorder=4)
    ids=r["support_indices"];ax.scatter(X[ids,0],r["scores"][ids],
        facecolors="none",edgecolors="#111",s=220,lw=1.8,zorder=5,label="support vector")
    for i in range(4):ax.annotate(f"x={X[i,0]:g}\nm={r['margins'][i]:.1f}",
        (X[i,0],r["scores"][i]),xytext=(8,10),textcoords="offset points",fontsize=10)
    ax.set(title=f"C={C:g}, w={w:.1f}, b={b:.1f}",xlabel="x",xlim=(-3,3),ylim=(-3,3))
    ax.grid(alpha=.15);ax.legend(fontsize=10,loc="lower right")
axes[0].set_ylabel("Score f(x)");fig.suptitle("A margin point can have zero hinge loss and a nonzero dual coefficient")
fig.tight_layout();save("linear-support",fig)

steps=[];w=0.;b=0.;lam=1.;eta=.2
for k in range(6):
    f=w*X[:,0]+b; margins=y*f;active=margins<1
    gw=lam*w-np.mean(y*X[:,0]*active);gb=-np.mean(y*active)
    objective=.5*lam*w*w+np.maximum(0,1-margins).mean()
    steps.append(dict(step=k,w=w,b=b,margins=margins,active=active,
                      grad_w=gw,grad_b=gb,objective=objective))
    w-=eta*gw;b-=eta*gb

Xout=np.concatenate([X,[[10.]]]);yout=np.r_[y,-1]
out_model=SVC(kernel="linear",C=1,tol=1e-10).fit(Xout,yout)
outlier=dict(X=Xout,y=yout,w=out_model.coef_[0],b=out_model.intercept_[0],
             scores=out_model.decision_function(Xout),support_indices=out_model.support_)

xor=np.array([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])
xor_y=np.array([1,-1,-1,1])
p=phi(xor)
linear=SVC(kernel="linear",C=10,tol=1e-10).fit(xor,xor_y)
poly=SVC(kernel="poly",degree=2,gamma=1,coef0=0,C=10,tol=1e-10).fit(xor,xor_y)
explicit=SVC(kernel="linear",C=10,tol=1e-10).fit(p,xor_y)
grid=np.stack(np.meshgrid(np.linspace(-1.7,1.7,101),np.linspace(-1.7,1.7,101)),axis=-1).reshape(-1,2)
kernel_error=float(np.max(np.abs((xor@xor.T)**2-p@p.T)))
prediction_error=float(np.max(np.abs(poly.decision_function(grid)-explicit.decision_function(phi(grid)))))
xor_result=dict(X=xor,y=xor_y,phi=p,gram=(xor@xor.T)**2,
                linear_scores=linear.decision_function(xor),linear_predictions=linear.predict(xor),
                polynomial_scores=poly.decision_function(xor),explicit_w=explicit.coef_[0],
                kernel_identity_max_error=kernel_error,
                decision_equivalence_max_error=prediction_error)
fig,axes=plt.subplots(1,2,figsize=(12.8,5.8))
xx=grid[:,0].reshape(101,101);yy=grid[:,1].reshape(101,101)
for ax,clf,title in zip(axes,[linear,poly],["Linear SVM: every score = 0","Degree-2 kernel: score = x1 * x2"]):
    zz=clf.decision_function(grid).reshape(101,101)
    ax.contourf(xx,yy,zz,levels=np.linspace(-3,3,13),cmap="coolwarm",vmin=-3,vmax=3,alpha=.65)
    if np.ptp(zz)>1e-6:ax.contour(xx,yy,zz,levels=[0],colors="#222",linewidths=1)
    ax.scatter(xor[:,0],xor[:,1],c=xor_y,cmap="coolwarm",vmin=-1,vmax=1,edgecolors="black",s=130)
    for i,(a,b) in enumerate(xor):ax.annotate(f"y={xor_y[i]:+d}",(a,b),xytext=(7,9),textcoords="offset points")
    ax.set(title=title,xlabel="x1",ylabel="x2",aspect="equal")
fig.tight_layout();save("xor-kernel",fig)

points=np.array([1.,2.]);G=np.tanh(points[:,None]*points[None,:])
eigvals=np.linalg.eigvalsh(G)
rbf_series=[]
for n in [0,1,2,4,8,16]:
    partial=math.exp(-2.5)*sum(2**k/math.factorial(k) for k in range(n+1))
    rbf_series.append(dict(max_degree=n,approximation=partial,exact=math.exp(-.5),abs_error=abs(partial-math.exp(-.5))))

raw,labels=make_moons(n_samples=160,noise=.18,random_state=16)
indices=np.arange(len(labels))
train_id,other_id=train_test_split(indices,test_size=.5,random_state=16,stratify=labels)
val_id,test_id=train_test_split(other_id,test_size=.5,random_state=17,stratify=labels[other_id])
scaler=StandardScaler().fit(raw[train_id])
scaled=scaler.transform(raw)
grid_rows=[]
for C in [.1,1.,10.]:
    for gamma in [.03,.3,3.,30.]:
        clf=SVC(kernel="rbf",C=C,gamma=gamma,tol=1e-8).fit(scaled[train_id],labels[train_id])
        grid_rows.append(dict(C=C,gamma=gamma,
            train_correct=int((clf.predict(scaled[train_id])==labels[train_id]).sum()),
            train_total=len(train_id),
            validation_correct=int((clf.predict(scaled[val_id])==labels[val_id]).sum()),
            validation_total=len(val_id),support_count=len(clf.support_)))
chosen=sorted(grid_rows,key=lambda r:(-r["validation_correct"],r["gamma"],r["C"]))[0]
chosen_model=SVC(kernel="rbf",C=chosen["C"],gamma=chosen["gamma"],tol=1e-8).fit(scaled[train_id],labels[train_id])
chosen_final=dict(chosen, test_correct=int((chosen_model.predict(scaled[test_id])==labels[test_id]).sum()),
                  test_total=len(test_id),selection_rule="highest validation correct; tie: lower gamma, then lower C; refit on original training only; no refit on train+validation")
fig,axes=plt.subplots(1,3,figsize=(12.8,6.2),sharex=True,sharey=True)
mesh=np.stack(np.meshgrid(np.linspace(-2.3,2.3,180),np.linspace(-2.4,2.4,180)),axis=-1)
for ax,gamma in zip(axes,[.03,3.,30.]):
    clf=SVC(kernel="rbf",C=10,gamma=gamma,tol=1e-8).fit(scaled[train_id],labels[train_id])
    scores=clf.decision_function(mesh.reshape(-1,2)).reshape(180,180)
    ax.contourf(mesh[:,:,0],mesh[:,:,1],scores,levels=np.linspace(-2,2,13),cmap="coolwarm",alpha=.6,extend="both")
    ax.contour(mesh[:,:,0],mesh[:,:,1],scores,levels=[0],colors="#222",linewidths=1)
    ax.scatter(scaled[train_id,0],scaled[train_id,1],c=labels[train_id],cmap="coolwarm",
               s=24,edgecolors="#333",lw=.4)
    sv=clf.support_vectors_;ax.scatter(sv[:,0],sv[:,1],s=65,facecolors="none",edgecolors="#333",lw=.6)
    row=next(r for r in grid_rows if r["C"]==10 and r["gamma"]==gamma)
    ax.set(title=f"gamma={gamma:g}\ntrain {row['train_correct']}/80, val {row['validation_correct']}/40\nSV {row['support_count']}/80",
           xlabel="Scaled x1",aspect="equal")
axes[0].set_ylabel("Scaled x2");fig.suptitle("Same training points, C=10; circles show support vectors")
fig.tight_layout(rect=(0,0,1,.89));save("rbf-gamma",fig)
dataset=dict(X=raw,y=labels,train_indices=train_id,validation_indices=val_id,test_indices=test_id,
             scaler_mean=scaler.mean_,scaler_scale=scaler.scale_,generation="make_moons(n_samples=160,noise=0.18,random_state=16)")
(OUT/"dataset.json").write_text(json.dumps(dataset,ensure_ascii=False,indent=2,default=plain)+"\n",encoding="utf-8")
results=dict(sklearn_version=sklearn_version,loss_rows=loss_rows,linear=linear_rows,
             dual_reconstruction_max_error=reconstruction_error,subgradient_steps=steps,
             outlier=outlier,xor=xor_result,tanh_gram=G,tanh_eigenvalues=eigvals,
             rbf_series=rbf_series,rbf_search=grid_rows,rbf_selected=chosen_final,
             figures=[f"assets/diagrams/svm2016/{s}.webp" for s in
                      ["loss-curves","linear-support","xor-kernel","rbf-gamma"]])
(OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2,default=plain)+"\n",encoding="utf-8")
print(json.dumps(results,ensure_ascii=False,indent=2,default=plain))
