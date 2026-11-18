"""Draw the Learning-to-learn lesson figures from the saved experiments."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import io,json,math,importlib.util
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from PIL import Image
spec=importlib.util.spec_from_file_location("learn2learn",Path(__file__).with_name("learning_to_learn2018.py"))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
OUT=Path("output/learning-to-learn-2018")
FIG=Path("assets/figures/learning-to-learn-2018");FIG.mkdir(parents=True,exist_ok=True)
def read(name):return json.loads((OUT/name).read_text("utf-8"))
grid=read("grid-models.json");search=read("search-decisions.json");arch=read("architecture-models.json")
shared=read("shared-models.json");results=read("results.json");mech=read("mechanisms.json");rosen=read("rosenbrock.json")
data=np.load(OUT/"data.npz")
colors={"grid":"#24608d","random":"#c45d34","bayes_ei":"#37856c","relu":"#24608d","tanh":"#bb6e28","swish":"#8a579d"}
plt.rcParams.update({"font.size":11,"axes.titlesize":13,"axes.labelsize":11,"figure.facecolor":"white",
                     "axes.facecolor":"white","axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#8593a0","text.color":"#162e42","axes.labelcolor":"#162e42",
                     "xtick.color":"#354f63","ytick.color":"#354f63","grid.alpha":.2,"savefig.facecolor":"white"})
manifest=[]
def save(fig,name,source):
    fig.tight_layout(pad=1.2)
    b=io.BytesIO();fig.savefig(b,format="png",dpi=160,bbox_inches="tight");plt.close(fig)
    b.seek(0);im=Image.open(b).convert("RGB");path=FIG/(name+".webp");im.save(path,quality=93,method=6)
    manifest.append({"id":name,"path":path.as_posix(),"width":im.width,"height":im.height,"source":source})
    print(json.dumps({"figure":name,"size":list(im.size)}),flush=True)

# 01: low effective dimension.
fig,axs=plt.subplots(1,2,figsize=(9.6,4.3),sharex=True,sharey=True)
xx,yy=np.meshgrid(np.linspace(0,1,200),np.linspace(0,1,200))
z=(xx-.63)**2+.01*(yy-.4)**2
g=np.array([(x,y) for x in (.1,.5,.9) for y in (.1,.5,.9)])
r=np.random.default_rng(27).uniform(.04,.96,(9,2))
for ax,pts,title in zip(axs,[g,r],["Grid: 3 distinct x values","Random: 9 distinct x values"]):
    ax.contourf(xx,yy,z,20,cmap="Blues_r",alpha=.8)
    ax.scatter(pts[:,0],pts[:,1],c="#d36532",edgecolors="white",s=70,zorder=4)
    ax.vlines(pts[:,0],0,pts[:,1],color="#334f64",alpha=.3,linewidth=.8)
    ax.scatter(pts[:,0],np.zeros(9),marker="|",color="#172f45",s=100,clip_on=False)
    ax.set(title=title,xlabel="Important parameter x",ylabel="Less influential parameter y",xlim=(0,1),ylim=(0,1))
save(fig,"01-grid-projection","Analytic surface (x-0.63)^2+0.01(y-0.4)^2; seed 27 for random points")

# 02: exact hit probabilities.
fig,axs=plt.subplots(1,2,figsize=(10,4.2))
n=np.arange(1,4001)
for p,c in zip([.1,.01,.001],["#24608d","#c45d34","#37856c"]):
    axs[0].plot(n,-np.expm1(n*np.log1p(-p)),label=f"Good fraction = {p:g}",color=c)
    t=math.ceil(math.log(.1)/math.log1p(-p));axs[0].scatter(t,1-(1-p)**t,color=c);axs[0].annotate(str(t),(t,.9),xytext=(3,-15),textcoords="offset points",color=c)
axs[0].axhline(.9,c="#617283",ls=":");axs[0].set(xscale="log",ylim=(0,1.03),xlabel="Independent trials",ylabel="Chance of at least one hit");axs[0].legend(fontsize=9)
ns=np.arange(501);miss=1.;without=[0.]
for k in range(500):miss*=(990-k)/(1000-k);without.append(1-miss)
axs[1].plot(ns,1-.99**ns,label="With replacement: 230 trials",c="#24608d")
axs[1].plot(ns,without,label="Without replacement: 205 trials",c="#c45d34")
axs[1].axhline(.9,c="#617283",ls=":");axs[1].set(title="N = 1,000; K = 10",xlabel="Trials",ylabel="Chance of at least one hit",ylim=(0,1.03));axs[1].legend(fontsize=9)
save(fig,"02-hit-probability","mechanisms.json random_search; exact products for sampling without replacement")

# 03: linear versus logarithmic prior.
fig,axs=plt.subplots(1,2,figsize=(10,4.1),sharey=True)
rng=np.random.default_rng(441);lin=rng.uniform(1e-4,1,10000);log=10**rng.uniform(-4,0,10000)
edges=np.logspace(-4,0,5)
for ax,vals,title,c in zip(axs,[lin,log],["Uniform in learning rate","Uniform in log learning rate"],["#c45d34","#24608d"]):
    counts=np.histogram(vals,edges)[0];ax.bar(range(4),counts/100,color=c,width=.65)
    for i,v in enumerate(counts):ax.text(i,v/100+.8,f"{v/100:.2f}%",ha="center",fontsize=10)
    ax.set(xticks=range(4),xticklabels=["1e-4–1e-3","1e-3–1e-2","1e-2–1e-1","1e-1–1"],title=title,ylabel="Share of 10,000 draws (%)",ylim=(0,103))
    ax.tick_params(axis="x",labelsize=9)
save(fig,"03-log-prior","Seed 441; 10,000 draws from each explicitly specified prior")

# 04: actual dataset.
fig,axs=plt.subplots(1,3,figsize=(11,3.5),sharex=True,sharey=True)
for ax,s in zip(axs,["train","validation","test"]):
    X=data[s+"_X"];y=data[s+"_y"];ax.scatter(X[:,0],X[:,1],c=y,cmap="coolwarm",s=12 if s!="test" else 4,alpha=.6)
    ax.set(title=f"{s.title()}: n = {len(y):,}",xlabel="Standardized x1",ylabel="Standardized x2");ax.set_aspect("equal")
save(fig,"04-data-split","data.npz; one fixed data split, standardized using training statistics")

# 05: every trained search candidate.
fig,axs=plt.subplots(1,3,figsize=(12,4.2),sharey=True,layout="constrained")
for ax,seed in zip(axs,m.SEEDS):
    arr=np.array([q["validation"]["ce"] for q in grid if q["seed"]==seed]).reshape(7,7)
    im=ax.imshow(arr,norm=LogNorm(vmin=.015,vmax=.8),cmap="viridis_r",aspect="auto")
    for i in range(7):
        for j in range(7):ax.text(j,i,f"{arr[i,j]:.3f}",ha="center",va="center",color="white" if arr[i,j]>.15 else "#172f45",fontsize=7)
    ax.set(title=f"Seed {seed}",xticks=range(7),xticklabels=[f"{v:.1g}" for v in m.LRS],yticks=range(7),yticklabels=m.WIDTHS,xlabel="Learning rate",ylabel="Hidden width")
    ax.tick_params(axis="x",labelrotation=40,labelsize=9)
fig.colorbar(im,ax=axs,shrink=.8,label="Validation CE")
# constrained layout has already reserved a colorbar.
b=io.BytesIO();fig.savefig(b,format="png",dpi=160);plt.close(fig);b.seek(0);im0=Image.open(b).convert("RGB");path=FIG/"05-grid-validation.webp";im0.save(path,quality=93,method=6)
manifest.append({"id":"05-grid-validation","path":path.as_posix(),"width":im0.width,"height":im0.height,"source":"grid-models.json, all 147 models"})

# 06: sequential selection, conditional on each seed's measured table.
fig,axs=plt.subplots(1,3,figsize=(11.5,3.8),sharex=True,sharey=True)
for ax,seed in zip(axs,m.SEEDS):
    for method in colors:
        if method not in ("grid","random","bayes_ei"):continue
        A=np.array([q["best_validation_ce"] for q in search if q["seed"]==seed and q["method"]==method])
        med=np.median(A,axis=0);lo,hi=np.quantile(A,[.25,.75],axis=0)
        ax.plot(range(1,10),med,c=colors[method],label=method);ax.fill_between(range(1,10),lo,hi,color=colors[method],alpha=.15)
    ax.set(title=f"Seed {seed}",xlabel="Evaluated candidates",ylabel="Best validation CE",yscale="log",xticks=[1,3,5,7,9]);ax.grid(True)
axs[0].legend(fontsize=8)
save(fig,"06-search-traces","search-decisions.json; median and interquartile range over 100 orders per seed; grid repeats the same fixed nine points")

# 07: actual width-dependent training cost.
fig,ax=plt.subplots(figsize=(8,4.8))
for method in ("random","bayes_ei","grid"):
    rows=[q for q in search if q["method"]==method and (method!="grid" or q["repeat"]==0)]
    ax.scatter([q["width_updates"]/1e6 for q in rows],[q["best_validation_ce"][-1] for q in rows],
               s=20 if method!="grid" else 100,alpha=.25 if method!="grid" else 1,marker="o" if method!="grid" else "D",c=colors[method],label=method)
ax.set(xlabel="Sum of width × batch size × updates (millions)",ylabel="Best validation CE after nine trials",yscale="log");ax.legend();ax.grid(True)
save(fig,"07-search-cost","search-decisions.json; all methods evaluate nine candidates; width cost is an arithmetic proxy, not elapsed time")

# 08-09: real GP calculations on an explicitly synthetic function.
for k,name in [(0,"08-gp-before"),(1,"09-gp-after")]:
    q=mech["gp_demo"][k];X=np.array(q["grid"]);mu=np.array(q["mean"]);sd=np.array(q["sd"])
    fig,axs=plt.subplots(2,1,figsize=(8,6),sharex=True,gridspec_kw={"height_ratios":[2,1]})
    axs[0].plot(X,q["truth"],c="#172f45",lw=1.5,label="Known function")
    axs[0].plot(X,mu,c="#24608d",ls="--",label="Posterior mean")
    axs[0].fill_between(X,mu-2*sd,mu+2*sd,color="#6a9fc2",alpha=.24,label="Mean ± 2 SD")
    axs[0].scatter(q["observed_x"],q["observed_y"],c="#172f45",s=45,zorder=5)
    axs[0].set(ylabel="Objective (lower is better)",title=f"{len(q['observed_x'])} evaluated points; next x = {q['next']:.4f}");axs[0].legend(fontsize=9)
    axs[1].plot(X,q["ei"],c="#37856c");axs[1].axvline(q["next"],c="#c45d34",ls="--")
    axs[1].set(xlabel="Candidate setting x",ylabel="Expected improvement")
    save(fig,name,"mechanisms.json gp_demo; f(x)=(x-.25)^2+.1 sin(12x)")

# 10: different acquisition functions prefer different candidates.
fig,axs=plt.subplots(1,3,figsize=(10.5,3.8))
ei=mech["ei_comparison"];names=["A","B"]
for ax,key,title in zip(axs,["pi","ei","ei_per_second"],["Probability of improvement","Expected improvement","EI per second"]):
    vals=ei[key];ax.bar(names,vals,color=["#24608d","#c45d34"],width=.55)
    for j,v in enumerate(vals):ax.text(j,v*1.04,f"{v:.5f}",ha="center",fontsize=10)
    ax.set(title=title,ylim=(0,max(vals)*1.25))
fig.suptitle("Best loss 0.20   |   A: mean 0.19, SD 0.01, 1 s   |   B: mean 0.22, SD 0.10, 10 s",fontsize=11)
save(fig,"10-ei-choice","mechanisms.json ei_comparison")

# 11: exact policy gradient.
q=mech["policy_example"];p=np.array(q["probabilities"]);g=np.array(q["exact_gradient"])
new=np.exp(np.log(p)+g);new/=new.sum()
fig,axs=plt.subplots(1,2,figsize=(9,4))
x=np.arange(3);axs[0].bar(x-.16,p,.3,label="Before");axs[0].bar(x+.16,new,.3,label="After one exact ascent step",color="#c45d34")
axs[0].set(xticks=x,xticklabels=["A: R=.6","B: R=.8","C: R=.7"],ylabel="Selection probability",ylim=(0,.6));axs[0].legend(fontsize=9)
axs[1].bar(x,g,color=["#c45d34","#37856c","#c45d34"])
for i,v in enumerate(g):axs[1].text(i,v+(.002 if v>0 else -.004),f"{v:+.3f}",ha="center")
axs[1].axhline(0,c="#718092",lw=.7);axs[1].set(xticks=x,xticklabels=["A","B","C"],ylabel="Derivative with respect to logit",ylim=(-.04,.05))
save(fig,"11-policy-gradient","mechanisms.json policy_example; after-step probabilities use softmax(log p + exact gradient)")

# 12: trained categorical policies using measured architecture rewards.
fig,axs=plt.subplots(1,2,figsize=(10,4))
for seed,c in zip(m.SEEDS,["#24608d","#c45d34","#37856c"]):
    z=np.load(OUT/"traces"/f"policy-s{seed}.npz")
    axs[0].plot(-z["expected_reward"],color=c,label=f"Controller seed {seed}")
    axs[1].plot(z["probabilities"][:,9],color=c)
axs[0].set(xlabel="Policy updates",ylabel="Expected validation CE",title="Objective improves");axs[0].legend(fontsize=9)
axs[1].set(xlabel="Policy updates",ylabel="Probability of architecture 9",title="Architecture 9: width 32, ReLU",ylim=(0,1.03))
save(fig,"12-controller-learning","policy.json and traces/policy-s*.npz; rewards are measured CE values looked up only for sampled actions")

# 13: sign agreement.
rows=mech["sign_updates"];x=np.arange(1,len(rows)+1)
fig,axs=plt.subplots(2,1,figsize=(8.3,5.8),sharex=True)
axs[0].plot(x,[q["g"] for q in rows],"-o",label="Current gradient g",c="#24608d")
axs[0].plot(x,[q["m"] for q in rows],"-s",label="EMA m",c="#c45d34")
axs[0].axhline(0,c="#83909a",lw=.7);axs[0].set(ylabel="Signed value");axs[0].legend()
axs[1].step(x,[q["powersign_multiplier"] for q in rows],where="mid",label="PowerSign multiplier",c="#37856c")
axs[1].step(x,[q["addsign_multiplier"] for q in rows],where="mid",label="AddSign multiplier",c="#8a579d")
axs[1].set(xlabel="Step",ylabel="Multiplier on g",xticks=x,ylim=(-.15,3));axs[1].legend()
save(fig,"13-sign-agreement","mechanisms.json sign_updates; m_t=.9 m_(t-1)+.1 g_t")

# 14: trajectories for the best of the same nine learning rates.
best=results["rosenbrock_best"]
paths=[np.load(q["trace"])["weights"] for q in best]
allpts=np.concatenate(paths);lower=allpts.min(axis=0)-.15;upper=allpts.max(axis=0)+.15
X,Y=np.meshgrid(np.linspace(lower[0],upper[0],350),np.linspace(lower[1],upper[1],350))
Z=(1-X)**2+100*(Y-X*X)**2
fig,axs=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True)
for ax,q,pts in zip(axs.ravel(),best,paths):
    ax.contourf(X,Y,np.log10(Z+1e-6),30,cmap="Blues",alpha=.6)
    ax.plot(pts[:,0],pts[:,1],c="#c45d34",lw=1.1)
    ax.scatter(*pts[0],c="#172f45",s=20);ax.scatter(1,1,marker="*",s=80,c="#b8860b")
    ax.set(title=f"{q['method']} | lr={q['learning_rate']:g}\nfinal f={q['final_loss']:.2e}",xlabel="x",ylabel="y")
save(fig,"14-optimizer-paths","rosenbrock.json and best-run weight traces; all 4,000 updates shown; shared axes include every selected trajectory point")

# 15: the full learning-rate comparison, including failed runs.
methods=["sgd","momentum","rmsprop","adam","powersign","addsign"]
rates=sorted({q["learning_rate"] for q in rosen})
A=np.full((6,9),np.nan)
for i,method in enumerate(methods):
    for j,lr in enumerate(rates):
        q=next(q for q in rosen if q["method"]==method and q["learning_rate"]==lr)
        if q["final_loss"] is not None:A[i,j]=np.log10(max(q["final_loss"],1e-32))
fig,ax=plt.subplots(figsize=(11.5,5))
cm=plt.colormaps["viridis_r"].copy();cm.set_bad("#f4d8d0")
im=ax.imshow(np.ma.masked_invalid(A),cmap=cm,vmin=-15,vmax=2,aspect="auto")
for i in range(6):
    for j in range(9):
        ax.text(j,i,"nonfinite" if not np.isfinite(A[i,j]) else f"{10**A[i,j]:.1e}",ha="center",va="center",fontsize=8,color="#172f45" if not np.isfinite(A[i,j]) or A[i,j]<-5 else "white")
ax.set(yticks=range(6),yticklabels=methods,xticks=range(9),xticklabels=[f"{v:g}" for v in rates],xlabel="Learning rate",title="All 54 optimizer/rate pairs; 17 become nonfinite")
fig.colorbar(im,ax=ax,label="log10 final loss (color saturates below -15 and above 2)")
save(fig,"15-optimizer-rates","rosenbrock.json; numerical values remain uncapped in labels and saved records")

# 16: best-run loss traces.
fig,ax=plt.subplots(figsize=(9,4.8))
for q in best:
    z=np.load(q["trace"]);vals=np.r_[z["loss_before_step"],q["final_loss"]]
    ax.semilogy(np.maximum(vals,1e-32),label=q["method"])
ax.set(xlabel="Updates",ylabel="Rosenbrock f(x,y)",title="Same initial point (-1.5, 2), 4,000 updates, nine rates each");ax.legend(ncol=3,fontsize=9);ax.grid(True)
save(fig,"16-optimizer-loss","Best runs chosen from rosenbrock.json using final Rosenbrock objective")

# 17: Swish and its derivative.
fig,axs=plt.subplots(1,2,figsize=(10,4.3));x=np.linspace(-6,3,800)
for beta,c in zip([.1,1,10],["#bb8b26","#c45d34","#24608d"]):
    s=m.sigmoid(beta*x);axs[0].plot(x,x*s,c=c,label=f"beta={beta:g}")
    axs[1].plot(x,s+beta*x*s*(1-s),c=c,label=f"beta={beta:g}")
axs[0].plot(x,np.maximum(x,0),c="#172f45",ls=":",label="ReLU")
a=mech["swish_minimum"];axs[0].scatter(a["x"],a["value"],c="#c45d34");axs[0].annotate(f"({a['x']:.3f}, {a['value']:.3f})",(a["x"],a["value"]),xytext=(-3,-1.1),arrowprops={"arrowstyle":"->","color":"#617283"},fontsize=10)
for ax,title in zip(axs,["x sigmoid(beta x)","Derivative"]):ax.axhline(0,c="#8a99a7",lw=.7);ax.set(title=title,xlabel="x");ax.legend(fontsize=9)
save(fig,"17-swish-shape","mechanisms.json swish_minimum and analytic Swish derivative")

# 18: independent activation/width runs.
fig,axs=plt.subplots(1,3,figsize=(11.5,3.8),sharex=True,sharey=True)
for ax,seed in zip(axs,m.SEEDS):
    for act in m.ACTIVATIONS:
        rows=[q for q in arch if q["seed"]==seed and q["activation"]==act]
        ax.plot([q["width"] for q in rows],[q["validation"]["ce"] for q in rows],"-o",label=act,c=colors[act])
    ax.set(title=f"Seed {seed}",xlabel="Hidden width",ylabel="Validation CE",xscale="log",xticks=m.ARCH_WIDTHS,xticklabels=m.ARCH_WIDTHS);ax.grid(True);ax.xaxis.set_minor_locator(__import__("matplotlib.ticker",fromlist=["NullLocator"]).NullLocator())
axs[0].legend(fontsize=9)
save(fig,"18-activation-runs","architecture-models.json; all 36 models use lr .03, 600 updates, identical seed-specific initial tensors and minibatches")

# 19: inherited and independent losses compare different trained weights.
fig,axs=plt.subplots(1,3,figsize=(11.7,4),sharex=True,sharey=True)
ranking=[]
for ax,seed in zip(axs,m.SEEDS):
    fresh=[q for q in arch if q["seed"]==seed]
    sh=next(q for q in shared if q["seed"]==seed and q["steps"]==7200)
    x=np.array([q["validation"]["ce"] for q in fresh]);y=np.array([q["validation"]["ce"] for q in sh["models"]])
    rho=float(np.corrcoef(np.argsort(np.argsort(x)),np.argsort(np.argsort(y)))[0,1])
    for j,q in enumerate(fresh):
        ax.scatter(x[j],y[j],c=colors[q["activation"]],s=50)
        if j in {sh["winner"],int(x.argmin())}:
            offset=(8,14) if j==sh["winner"] else (-12,28)
            ax.annotate(f"a{j}",(x[j],y[j]),xytext=offset,textcoords="offset points",fontsize=9,arrowprops={"arrowstyle":"-","color":"#617283"})

    j=sh["winner"];ax.scatter(x[j],y[j],s=150,facecolors="none",edgecolors="#bb3d2d",linewidths=1.6)
    ax.set(title=f"Seed {seed} | rank r = {rho:.3f}",xlabel="Independent validation CE",ylabel="Inherited validation CE");ax.grid(True)
    ranking.append({"seed":seed,"steps":7200,"spearman":rho,"inherited_winner":j,"independent_winner":int(x.argmin())})
save(fig,"19-sharing-ranks","architecture-models.json and shared-models.json; numbers are architecture IDs; red ring is the inherited-score winner")
m.write_json(OUT/"ranking-analysis.json",ranking)

# 20: re-evaluate the selected architecture after independent training.
fig,ax=plt.subplots(figsize=(9,4.5));x=np.arange(3);width=.24
for k,(step,label,c) in enumerate([(None,"Best independent candidate","#24608d"),(600,"Selected by shared 600","#bb8b26"),(7200,"Selected by shared 7,200","#c45d34")]):
    vals=[]
    for seed in m.SEEDS:
        fresh=[q for q in arch if q["seed"]==seed]
        j=min(range(12),key=lambda a:fresh[a]["validation"]["ce"]) if step is None else next(q for q in shared if q["seed"]==seed and q["steps"]==step)["winner"]
        vals.append(fresh[j]["validation"]["ce"])
    ax.bar(x+(k-1)*width,vals,width,label=label,color=c)
    for xx,v in zip(x+(k-1)*width,vals):ax.text(xx,v+.003,f"{v:.3f}",ha="center",fontsize=9)
ax.set(xticks=x,xticklabels=[f"Seed {s}" for s in m.SEEDS],ylabel="Validation CE after independent training",ylim=(0,.18));ax.legend(fontsize=9)
save(fig,"20-selected-then-trained","Each bar uses the archived independently trained candidate; selection uses validation CE only")

# 21: a concrete ranking reversal, with all weights available.
seed=43;sh=next(q for q in shared if q["seed"]==seed and q["steps"]==7200)
fresh=[q for q in arch if q["seed"]==seed];selected=sh["winner"];best_id=min(range(12),key=lambda j:fresh[j]["validation"]["ce"])
super_theta=np.load(OUT/"traces"/f"shared-s{seed}.npz")["weights"][-1]
sel=fresh[selected];best_rec=fresh[best_id]
models=[(m.narrow(super_theta,32,sel["width"]),sel["width"],sel["activation"],f"Inherited: a{selected}, {sel['activation']}, w={sel['width']}"),
        (np.load(sel["trace"])["weights"][-1],sel["width"],sel["activation"],f"Independent: same a{selected}"),
        (np.load(best_rec["trace"])["weights"][-1],best_rec["width"],best_rec["activation"],f"Independent best: a{best_id}, ReLU, w=32")]
trainX=data["train_X"];trainy=data["train_y"];lo=trainX.min(axis=0)-.35;hi=trainX.max(axis=0)+.35
X,Y=np.meshgrid(np.linspace(lo[0],hi[0],180),np.linspace(lo[1],hi[1],180));Q=np.column_stack((X.ravel(),Y.ravel()))
fig,axs=plt.subplots(1,3,figsize=(12,3.8),sharex=True,sharey=True)
for ax,(theta,w,act,title) in zip(axs,models):
    W,b,v,c=m.unpack(theta,w);h,_=m.activation(Q@W+b,act);prob=m.sigmoid(h@v+c).reshape(X.shape)
    ax.contourf(X,Y,prob,np.linspace(0,1,13),cmap="coolwarm",alpha=.65)
    ax.contour(X,Y,prob,levels=[.5],colors="#172f45",linewidths=1)
    ax.scatter(trainX[:,0],trainX[:,1],c=trainy,cmap="coolwarm",edgecolors="white",linewidths=.25,s=10)
    score=m.metrics(theta,w,act,data["validation_X"],data["validation_y"])
    ax.set(title=title+f"\nvalidation CE={score['ce']:.3f}",xlabel="Standardized x1",ylabel="Standardized x2");ax.set_aspect("equal")
save(fig,"21-sharing-boundaries","Seed 43 archived shared and independent weights; candidate 5 is width 8 Swish, candidate 9 is width 32 ReLU")

# Scalar recurrent-cell examples used in the text and notebook.
a0=float(np.tanh(.7*1-.4*.5));a1=max((1.2*1)*(.6*.5),0);anew=max(a0-.2,0);ht=float(m.sigmoid(anew*a1))
h1=float(np.tanh(.4*1+.2*.5));h2=max(1.5*h1,0);h3=max(.7*h2,0);h4=float(np.tanh(.8*h1))
m.write_json(OUT/"supplemental-mechanisms.json",{"nas_base2":{"x":1,"h_previous":.5,"c_previous":-.2,
  "W":[.7,-.4,1.2,.6],"a0":a0,"a1":a1,"a0_after_cell":anew,"h":ht,"c":.36},
  "enas_four_nodes":{"x":1,"h_previous":.5,"Wx":.4,"Wh1":.2,"W21":1.5,"W32":.7,"W41":.8,
  "h1":h1,"h2":h2,"h3":h3,"h4":h4,"output":(h3+h4)/2},
  "figure_count":len(manifest)})
m.write_json(OUT/"figure-manifest.json",manifest)
print(json.dumps({"complete":True,"figures":len(manifest),"ranking":ranking}),flush=True)
