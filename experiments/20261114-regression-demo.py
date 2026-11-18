from pathlib import Path
import json, platform
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
OUT = ROOT / "experiments/output/20261114-regression-demo"
FIG = ROOT / "assets/figures/20261114-regression-demo"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
x = np.array([338.,333.,328.,207.,226.,25.,179.,60.,208.,606.])
y = np.array([640.,633.,619.,393.,428.,27.,193.,66.,226.,1591.])
X = np.column_stack([np.ones(len(x)),x])
initial = np.array([-120.,-4.])
def sse(theta):
    return float(np.sum((X @ theta-y)**2))
def gradient(theta):
    return 2 * X.T @ (X @ theta-y)
print("x =",x.tolist())
print("y =",y.tolist())
print("X shape =",X.shape)
print("initial SSE / MSE =",sse(initial),sse(initial)/len(x))

optimal = np.linalg.lstsq(X,y,rcond=None)[0]
opt_sse = sse(optimal)
print("optimal b, w =",optimal.tolist())
print("optimal SSE / MSE =",opt_sse,opt_sse/len(x))
print("gradient at optimum =",gradient(optimal).tolist())
print("sum x / sum y / sum x^2 =",float(x.sum()),float(y.sum()),float((x*x).sum()))

g0 = gradient(initial)
first_steps = {}
print("first gradient =",g0.tolist())
for rate in (1e-7,1e-6,1e-5):
    point = initial-rate*g0
    first_steps[str(rate)]={"theta":point.tolist(),"SSE":sse(point)}
    print("rate",rate,"first point",point.tolist(),"MSE",sse(point)/len(x))
print("MSE gradient =", (g0/len(x)).tolist())

def descent(rate,steps):
    trace = np.empty((steps+1,2))
    trace[0] = initial
    for t in range(steps):
        trace[t+1] = trace[t]-rate*gradient(trace[t])
    return trace
traces = {
    "GD 1e-7":descent(1e-7,100000),
    "GD 1e-6":descent(1e-6,100000),
    "GD 1e-5 (8 steps)":descent(1e-5,8)
}
for name, trace in traces.items():
    print(name,"updates",len(trace)-1,"last b,w",trace[-1].tolist(),
          "MSE",sse(trace[-1])/len(x))
print("diverging first eight points:")
for t,point in enumerate(traces["GD 1e-5 (8 steps)"]):
    print(t,point.tolist(),sse(point)/len(x))

adagrad = np.empty((100001,2))
adagrad[0] = initial
accumulator = np.zeros(2)
first_adagrad = None
for t in range(100000):
    g = gradient(adagrad[t])
    accumulator += g*g
    movement = -g/np.sqrt(accumulator)
    adagrad[t+1] = adagrad[t]+movement
    if t==0:
        first_adagrad={"gradient":g.tolist(),"accumulator":accumulator.tolist(),
                      "movement":movement.tolist(),"theta":adagrad[1].tolist()}
traces["AdaGrad 1"] = adagrad
print("first step =",first_adagrad)
print("final b,w =",adagrad[-1].tolist())
print("final MSE =",sse(adagrad[-1])/len(x))
print("final accumulators =",accumulator.tolist())

H = 2*X.T@X
eigenvalues = np.linalg.eigvalsh(H)
stable_upper = 2/eigenvalues[-1]
print("Hessian =",H.tolist())
print("eigenvalues =",eigenvalues.tolist())
print("condition number =",float(eigenvalues[-1]/eigenvalues[0]))
print("stable positive rate upper bound =",float(stable_upper))
multipliers={}
for rate in (1e-7,1e-6,1e-5):
    multipliers[str(rate)]=(1-rate*eigenvalues).tolist()
    print("rate",rate,"two multipliers",multipliers[str(rate)])
# SSE 梯度除以 N 得 MSE 梯度；學習率乘 N 就還原同一步。
print("same first step using MSE and 10x rate =",
      (initial-(1e-7*len(x))*(g0/len(x))).tolist())

mean_x = float(x.mean())
std_x = float(x.std(ddof=0))
z = (x-mean_x)/std_x
Z = np.column_stack([np.ones(len(z)),z])
beta0 = np.array([initial[0]+initial[1]*mean_x,initial[1]*std_x])
Hz = 2*Z.T@Z
beta1 = beta0-.05*(2*Z.T@(Z@beta0-y))
converted = np.array([beta1[0]-beta1[1]*mean_x/std_x,beta1[1]/std_x])
print("mean / population std =",mean_x,std_x)
print("standardized Hessian =",Hz.tolist())
print("beta before =",beta0.tolist())
print("beta after =",beta1.tolist())
print("converted b,w =",converted.tolist())
print("MSE =",sse(converted)/len(x))
print("absolute difference from lstsq =",np.abs(converted-optimal).tolist())

fig, ax = plt.subplots(figsize=(8,5),constrained_layout=True)
ax.scatter(x,y,color="#126782",s=40,label="10 original examples")
xx=np.linspace(0,650,200)
ax.plot(xx,optimal[0]+optimal[1]*xx,color="#d55e00",label="Least-squares fit")
for i,offset,align in [(5,(6,7),"left"),(9,(-8,-20),"right")]:
    ax.annotate(f"({x[i]:.0f}, {y[i]:.0f})",(x[i],y[i]),xytext=offset,textcoords="offset points",fontsize=9,ha=align)
ax.set(xlabel="x",ylabel="y",title="The ten points in the original notebook")
ax.legend()
ax.grid(alpha=.2)
fig.savefig(FIG/"01-data-and-fit.png",dpi=160)
plt.close(fig)
print("Saved data and least-squares fit.")

bb,ww=np.meshgrid(np.linspace(-200,-100,240),np.linspace(-5,5,240))
mse=np.mean((y[:,None,None]-bb[None,:,:]-ww[None,:,:]*x[:,None,None])**2,axis=0)
fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
names=["GD 1e-7","GD 1e-6","GD 1e-5 (8 steps)","AdaGrad 1"]
for ax,name in zip(axes.flat,names):
    ax.contourf(bb,ww,mse,levels=25,cmap="viridis")
    trace=traces[name]
    ax.plot(trace[:,0],trace[:,1],color="white",linewidth=1.2)
    ax.scatter(*initial,color="cyan",s=30,zorder=4,label="Start")
    ax.scatter(*optimal,color="#ffbb00",marker="x",s=70,zorder=5,label="Minimum")
    ax.set(xlabel="b",ylabel="w",xlim=(-200,-100),ylim=(-5,5),title=name)
    ax.legend(loc="lower left",fontsize=8)
fig.suptitle("Same MSE surface; optimizer uses the SSE gradient")
fig.savefig(FIG/"02-four-trajectories.png",dpi=160)
plt.close(fig)
print("Saved trajectories in the original viewing window.")

fig,axes=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
for name,color in [("GD 1e-7","#126782"),("GD 1e-6","#d55e00"),("AdaGrad 1","#617d22")]:
    trace=traces[name]
    residual=trace@X.T-y
    excess=np.sum(residual*residual,axis=1)/len(x)-opt_sse/len(x)
    selected=np.unique(np.r_[0,np.geomspace(1,100000,350).astype(int)])
    axes[0].plot(selected,excess[selected],label=name,color=color)
axes[0].set_xscale("symlog",linthresh=1)
axes[0].set_yscale("log")
axes[0].set(xlabel="Update",ylabel="MSE minus optimal MSE",title="100,000 updates")
axes[0].legend()
unstable=traces["GD 1e-5 (8 steps)"]
axes[1].semilogy(range(9),[sse(p)/len(x) for p in unstable],marker="o",color="#b33030")
axes[1].set(xlabel="Update",ylabel="MSE",title="GD 1e-5: the first 8 updates")
for ax in axes: ax.grid(alpha=.2)
fig.savefig(FIG/"03-loss-progress.png",dpi=160)
plt.close(fig)
print("Saved excess error and the diverging error curve.")

sample_steps=[0,1,2,10,100,1000,10000,100000]
results={
 "video":"1UqCjFQiiy0","python":platform.python_version(),"numpy":np.__version__,
 "data":{"x":x.tolist(),"y":y.tolist()},"initial":initial.tolist(),
 "initial_gradient":g0.tolist(),"initial_SSE":sse(initial),
 "optimal":{"theta":optimal.tolist(),"SSE":opt_sse,"MSE":opt_sse/len(x)},
 "first_steps":first_steps,"first_adagrad":first_adagrad,
 "hessian":H.tolist(),"eigenvalues":eigenvalues.tolist(),
 "condition_number":float(eigenvalues[-1]/eigenvalues[0]),
 "stable_rate_upper_bound":float(stable_upper),"multipliers":multipliers,
 "runs":{name:{"updates":len(trace)-1,"final":trace[-1].tolist(),
    "MSE":sse(trace[-1])/len(x),
    "selected":[{"t":t,"theta":trace[t].tolist(),"MSE":sse(trace[t])/len(x)}
       for t in (range(9) if len(trace)==9 else sample_steps)]} for name,trace in traces.items()},
 "standardization":{"mean":mean_x,"population_std":std_x,"Hessian":Hz.tolist(),
 "beta_before":beta0.tolist(),"beta_after":beta1.tolist(),"converted":converted.tolist(),
 "MSE":sse(converted)/len(x)}
}
(OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("Saved all selected steps and analytic quantities.")
