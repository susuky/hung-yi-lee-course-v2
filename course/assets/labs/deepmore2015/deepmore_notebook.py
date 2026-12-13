"""Interactive calculations and plots for the three 2015 More Tips notebooks."""
from pathlib import Path
import json
import html
import numpy as np
import matplotlib.pyplot as plt
import deepmore2015_examples as ex

COLORS = {"gd": "#d14b40", "momentum": "#25865b", "nag": "#3468ba",
          "adagrad": "#8b5db7", "rmsprop": "#1e9295",
          "adadelta": "#b58213", "adam": "#5d6575"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 12, "axes.labelsize": 10, "figure.dpi": 100,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.alpha": .3, "savefig.facecolor": "white"})

def save_figure(fig, folder, name):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    fig.savefig(path, dpi=145, bbox_inches="tight")
    return path

def save_result(folder, payload):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "run_results.json"
    path.write_text(json.dumps(ex.plain(payload), ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path

def table(rows, columns=None):
    rows = list(rows)
    columns = columns or (list(rows[0]) if rows else [])
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.9g}"
        if isinstance(v, (list, tuple, np.ndarray)):
            return np.array2string(np.asarray(v), separator=", ", formatter={"float_kind": lambda x: f"{x:.9g}"})
        return str(v)
    head = "".join("<th>" + html.escape(str(k)) + "</th>" for k in columns)
    body = "".join("<tr>" + "".join("<td>" + html.escape(fmt(row.get(k, ""))) +
                   "</td>" for k in columns) + "</tr>" for row in rows)
    return ('<div style="overflow-x:auto"><table style="border-collapse:collapse">'
            "<thead><tr>" + head + "</tr></thead><tbody>" + body + "</tbody></table></div>")

def inactive_unit(initial_w=-1., initial_b=-.1, eta=.1, alpha=.1, steps=200):
    x = np.array([1., 2., 3.])
    target = x.copy()
    methods = {}
    for name, slope in [("ReLU", 0.), ("Leaky ReLU", alpha)]:
        w, b = float(initial_w), float(initial_b)
        states, updates = [], []
        for t in range(steps + 1):
            z = w*x + b
            pred = np.where(z > 0, z, slope*z)
            residual = pred-target
            loss = .5*np.mean(residual**2)
            states.append(dict(step=t, w=w, b=b, z=z.copy(),
                               output=pred.copy(), loss=float(loss)))
            if t == steps:
                break
            gate = np.where(z > 0, 1., slope)
            dw = float(np.mean(residual*gate*x))
            db = float(np.mean(residual*gate))
            updates.append(dict(step=t+1, before_w=w, before_b=b,
                                dw=dw, db=db, slope=gate.copy()))
            w -= eta*dw
            b -= eta*db
        methods[name] = dict(negative_slope=slope, states=states, updates=updates)
    return dict(x=x, target=target, initial_w=initial_w, initial_b=initial_b,
                eta=eta, alpha=alpha, steps=steps, methods=methods)

def maxout(x=(1., 2.), target=(.5, 1.5), eta=.01):
    x, target = np.asarray(x, dtype=float), np.asarray(target, dtype=float)
    A = np.array([[2.,1.],[.5,1.],[-1.,0.],[1.,0.]])
    B = np.array([[0.,1.],[0.,2.],[.5,.5],[.5,-.5]])
    ba, bb = np.zeros(4), np.zeros(4)
    p = np.r_[A.ravel(), ba, B.ravel(), bb]
    def forward(q):
        qa, qb = q[:8].reshape(4,2), q[12:20].reshape(4,2)
        z1 = qa@x+q[8:12]
        i1 = np.argmax(z1.reshape(2,2), axis=1)+[0,2]
        a1 = z1[i1]
        z2 = qb@a1+q[20:24]
        i2 = np.argmax(z2.reshape(2,2), axis=1)+[0,2]
        y = z2[i2]
        return z1, i1, a1, z2, i2, y, .5*float(np.sum((y-target)**2))
    z1, i1, a1, z2, i2, y, loss = forward(p)
    d2 = np.zeros(4); d2[i2] = y-target
    da = B.T@d2
    d1 = np.zeros(4); d1[i1] = da
    grad = np.r_[np.outer(d1,x).ravel(), d1, np.outer(d2,a1).ravel(), d2]
    updated = p-eta*grad
    nz1, ni1, na1, nz2, ni2, ny, nl = forward(updated)
    local_J = B[i2]@A[i1]
    return dict(x=x, target=target, eta=eta, A=A, B=B, bias1=ba, bias2=bb,
        parameters=p, z1=z1, winner1_1based=i1+1, a1=a1, z2=z2,
        winner2_1based=i2+1, output=y, loss=loss, delta2=d2,
        hidden_gradient=da, delta1=d1, gradient_A=np.outer(d1,x),
        gradient_bias1=d1, gradient_B=np.outer(d2,a1), gradient_bias2=d2,
        gradient_x=A.T@d1, gradient=grad, local_jacobian=local_J,
        updated_parameters=updated, updated_z1=nz1, updated_a1=na1,
        updated_z2=nz2, updated_output=ny, updated_loss=nl,
        updated_winner1_1based=ni1+1, updated_winner2_1based=ni2+1)

def preprocess(X=((1.,2.),(2.,1.),(3.,4.),(4.,5.)), probe=(2.,3.)):
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    centered = X-mean
    std = np.sqrt(np.mean(centered**2, axis=0))
    standardized = centered/std
    covariance = centered.T@centered/len(X)
    values, U = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values, U = values[order], U[:,order]
    for k in range(U.shape[1]):
        if U[np.argmax(np.abs(U[:,k])),k] < 0:
            U[:,k] *= -1
    rotated = centered@U
    whitened = rotated/np.sqrt(values)
    probe = np.asarray(probe, dtype=float)
    return dict(X=X, probe=probe, population_mean=mean, population_std=std,
        centered=centered, standardized=standardized,
        standardized_mean=standardized.mean(axis=0),
        standardized_variance=(standardized**2).mean(axis=0),
        covariance=covariance, eigenvalues=values, eigenvectors=U,
        rotated=rotated, whitened=whitened,
        whitened_covariance=whitened.T@whitened/len(X),
        standardized_probe=(probe-mean)/std,
        whitened_probe=((probe-mean)@U)/np.sqrt(values))

def quadratic(curvature=(1.,10.), initial=(4.,2.), eta=.08,
              momentum=.8, steps=120, rho=.9, delta_rho=.95,
              beta1=.9, beta2=.999, epsilon=1e-8, epsilon_delta=1e-6):
    h, initial = np.asarray(curvature, float), np.asarray(initial, float)
    def loss(w):
        return .5*float(np.dot(h*w, w))
    methods = {}
    for name in COLORS:
        w = initial.copy()
        velocity, G, U, m, v = [np.zeros_like(w) for _ in range(5)]
        rows = []
        for t in range(1, steps+1):
            before, old_velocity = w.copy(), velocity.copy()
            point = w+momentum*velocity if name == "nag" else w.copy()
            gradient = h*point
            if name == "gd":
                step = -eta*gradient
            elif name in ("momentum", "nag"):
                velocity = momentum*velocity-eta*gradient
                step = velocity.copy()
            elif name == "adagrad":
                G += gradient**2
                step = -eta*gradient/(np.sqrt(G)+epsilon)
            elif name == "rmsprop":
                G = gradient**2 if t == 1 else rho*G+(1-rho)*gradient**2
                step = -eta*gradient/(np.sqrt(G)+epsilon)
            elif name == "adadelta":
                G = delta_rho*G+(1-delta_rho)*gradient**2
                step = -np.sqrt(U+epsilon_delta)/np.sqrt(G+epsilon_delta)*gradient
                U = delta_rho*U+(1-delta_rho)*step**2
            else:
                m = beta1*m+(1-beta1)*gradient
                v = beta2*v+(1-beta2)*gradient**2
                step = -eta*(m/(1-beta1**t))/(np.sqrt(v/(1-beta2**t))+epsilon)
            w = w+step
            rows.append(dict(step=t, before=before, velocity_before=old_velocity,
                gradient_point=point.copy(), gradient=gradient.copy(),
                delta=step.copy(), after=w.copy(), loss=loss(w),
                G=G.copy(), U=U.copy(), m=m.copy(), v=v.copy()))
        methods[name] = dict(steps=rows, final=w, final_loss=loss(w))
    return dict(curvature=h, initial=initial, initial_loss=loss(initial),
        eta=eta, momentum=momentum, steps=steps, rho=rho, delta_rho=delta_rho,
        beta1=beta1, beta2=beta2, epsilon=epsilon, epsilon_delta=epsilon_delta,
        methods=methods)

def activation_plot(z_range=(-5.,5.)):
    z = np.linspace(*z_range, 801)
    sig = ex.sigmoid(z)
    functions = {
        "Sigmoid": (sig, sig*(1-sig), "#216a8e"),
        "tanh": (np.tanh(z), 1-np.tanh(z)**2, "#bf4b45"),
        "Softsign": (z/(1+np.abs(z)), 1/(1+np.abs(z))**2, "#3f8d65"),
        "Softplus": (np.logaddexp(0,z), sig, "#8863b5"),
        "ReLU": (np.maximum(z,0), (z>0).astype(float), "#bc861c")}
    fig, axes = plt.subplots(1,2,figsize=(11,4.2),constrained_layout=True)
    for name,(value,derivative,color) in functions.items():
        axes[0].plot(z,value,label=name,color=color,lw=2)
        if name == "ReLU":
            axes[1].plot(z[z<0],derivative[z<0],color=color,lw=2,label=name)
            axes[1].plot(z[z>0],derivative[z>0],color=color,lw=2)
            if z_range[0] <= 0 <= z_range[1]:
                axes[1].scatter([0],[0],color=color,s=28,zorder=4)
                axes[1].scatter([0],[1],facecolor="white",edgecolor=color,s=32,zorder=4)
        else:
            axes[1].plot(z,derivative,label=name,color=color,lw=2)
    for ax in axes:
        ax.axhline(0,color="#94a3b8",lw=.7);ax.axvline(0,color="#94a3b8",lw=.7)
        ax.set_xlabel("z");ax.set_xlim(*z_range);ax.grid(True);ax.legend(fontsize=9)
    axes[0].set(title="Five standard activation functions",ylabel="f(z)")
    axes[1].set(title="Local derivative",ylabel="df / dz")
    return fig

def inactive_plot(d):
    fig,axes=plt.subplots(1,2,figsize=(10.5,4),constrained_layout=True)
    for (name,r),color in zip(d["methods"].items(),["#b4534b","#27877f"]):
        states=r["states"]
        axes[0].plot([x["step"] for x in states],[x["loss"] for x in states],
                     label=name,color=color,lw=2)
        axes[1].plot(d["x"],states[-1]["output"],"o-",label=name,color=color,lw=2)
    axes[0].set_yscale("log")
    axes[0].set(xlabel="Updates completed",ylabel="Mean half-SSE",
                title=f"Initial w={d['initial_w']:g}, b={d['initial_b']:g}; eta={d['eta']:g}")
    axes[1].plot(d["x"],d["target"],"k--",label="Target")
    axes[1].set(xlabel="x",ylabel="Output",title=f"After {d['steps']} updates; leaky slope={d['alpha']:g}")
    for ax in axes:ax.grid(True);ax.legend()
    return fig

def maxout_plot(d):
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    for ax,key,winner,title in [
        (axes[0],"z1","winner1_1based","Layer 1: two groups"),
        (axes[1],"z2","winner2_1based","Layer 2: two groups")]:
        values=np.asarray(d[key]);selected=set(np.asarray(d[winner])-1)
        colors=["#347a96" if i in selected else "#c7dbe5" for i in range(4)]
        bars=ax.bar(np.arange(1,5),values,color=colors)
        ax.bar_label(bars,fmt="%.3g",padding=3)
        ax.axvline(2.5,color="#94a3b8",linestyle="--")
        ax.axhline(0,color="#94a3b8",lw=.7)
        ax.set(title=title,xlabel="Candidate index",ylabel="Affine value",xticks=[1,2,3,4])
        ax.margins(y=.25)
    xx=np.arange(2);width=.25
    for delta,key,label,color in [(-width,"output","Before","#3468ba"),
            (0,"target","Target","#87939e"),(width,"updated_output","After update","#27877f")]:
        bars=axes[2].bar(xx+delta,d[key],width,label=label,color=color)
        axes[2].bar_label(bars,fmt="%.3g",padding=3,fontsize=8)
    axes[2].set(xticks=xx,xticklabels=["Output 1","Output 2"],
                ylabel="Value",title=f"eta={d['eta']:g}")
    axes[2].margins(y=.3);axes[2].legend(fontsize=8)
    fig.suptitle("Maxout at x="+np.array2string(np.asarray(d["x"]),precision=3))
    return fig

def maxout_gradient_plot(d):
    fig,axes=plt.subplots(1,3,figsize=(10.5,4),constrained_layout=True)
    matrices=[np.asarray(d["gradient_A"]),np.asarray(d["gradient_B"]),
              np.asarray(d["local_jacobian"])]
    vmax=max(float(np.max(np.abs(x))) for x in matrices) or 1.
    for ax,a,title in zip(axes,matrices,["dC / dA","dC / dB","Local dy / dx"]):
        im=ax.imshow(a,cmap="RdBu_r",vmin=-vmax,vmax=vmax,aspect="auto")
        for i,j in np.ndindex(a.shape):
            ax.text(j,i,f"{a[i,j]:.4g}",ha="center",va="center",
                    color="white" if abs(a[i,j])>.6*vmax else "#17212d")
        ax.set(title=title,xticks=range(a.shape[1]),
                xticklabels=[str(i+1) for i in range(a.shape[1])],
                yticks=range(a.shape[0]),yticklabels=[str(i+1) for i in range(a.shape[0])])
    fig.colorbar(im,ax=list(axes),shrink=.8,label="Signed value")
    return fig

def output_loss_plot(target=0.,z_range=(-10.,10.)):
    z=np.linspace(*z_range,501);p=ex.sigmoid(z);res=p-target
    fig,axes=plt.subplots(1,2,figsize=(10.5,4),constrained_layout=True)
    axes[0].plot(z,.5*res**2,label="Half-SSE",color="#3468ba",lw=2)
    axes[0].plot(z,np.logaddexp(0,z)-target*z,label="Binary cross-entropy",color="#c6564b",lw=2)
    axes[1].plot(z,res*p*(1-p),label="Half-SSE",color="#3468ba",lw=2)
    axes[1].plot(z,res,label="Binary cross-entropy",color="#c6564b",lw=2)
    for ax in axes:
        ax.axhline(0,color="#94a3b8",lw=.7);ax.set_xlabel("Logit z");ax.grid(True);ax.legend()
    axes[0].set(title=f"Sigmoid output; target={target:g}",ylabel="Loss")
    axes[1].set(title="Gradient passed to the logit",ylabel="dC / dz")
    return fig

def softmax_plot(d):
    p=np.asarray(d["probabilities"]);g=np.asarray(d["ce_gradient"]);J=np.asarray(d["jacobian"])
    n=len(p);fig,axes=plt.subplots(1,3,figsize=(12,3.6),constrained_layout=True)
    bars=axes[0].bar(range(n),p,color=["#28867b" if i==d["target_index0"] else "#80abc6" for i in range(n)])
    axes[0].bar_label(bars,fmt="%.4f",padding=3)
    axes[0].set(title="Softmax probabilities",ylim=(0,1.12),ylabel="Probability")
    bars=axes[1].bar(range(n),g,color=["#c6564b" if x<0 else "#3468ba" for x in g])
    axes[1].bar_label(bars,fmt="%.4f",padding=3)
    axes[1].axhline(0,color="#94a3b8",lw=.7);axes[1].margins(y=.25)
    axes[1].set(title="Cross-entropy gradient",ylabel="dC / dz")
    lim=float(np.max(np.abs(J))) or 1.
    im=axes[2].imshow(J,cmap="RdBu_r",vmin=-lim,vmax=lim)
    for i,j in np.ndindex(J.shape):
        axes[2].text(j,i,f"{J[i,j]:.3g}",ha="center",va="center",fontsize=8,
                    color="white" if abs(J[i,j])>.6*lim else "#17212d")
    axes[2].set(title="Full softmax Jacobian",ylabel="Probability index")
    for ax in axes:ax.set_xticks(range(n));ax.set_xlabel("Logit / class index (0-based)")
    axes[2].set_yticks(range(n));fig.colorbar(im,ax=axes[2],shrink=.8)
    return fig

def preprocess_plot(d):
    fig,axes=plt.subplots(2,3,figsize=(11.5,7),constrained_layout=True)
    probe=np.asarray(d["probe"]);mean=np.asarray(d["population_mean"]);U=np.asarray(d["eigenvectors"])
    pairs=[("X",probe,"Original"),
           ("centered",probe-mean,"Centered"),
           ("standardized",d["standardized_probe"],"Per-coordinate standardization"),
           ("rotated",(probe-mean)@U,"PCA rotation"),
           ("whitened",d["whitened_probe"],"PCA whitening")]
    for ax,(key,point,title) in zip(axes.flat,pairs):
        a=np.asarray(d[key]);ax.scatter(a[:,0],a[:,1],s=45,color="#3468ba",label="Training")
        for i,(x,y) in enumerate(a):ax.annotate(str(i+1),(x,y),xytext=(4,4),textcoords="offset points")
        ax.scatter([point[0]],[point[1]],marker="D",s=45,color="#c0564a",label="New point")
        ax.axhline(0,color="#94a3b8",lw=.7);ax.axvline(0,color="#94a3b8",lw=.7)
        ax.set(title=title,xlabel="Coordinate 1",ylabel="Coordinate 2")
        ax.set_aspect("equal",adjustable="datalim");ax.grid(True);ax.margins(.2)
    axes[0,0].legend(fontsize=8)
    c=np.asarray(d["whitened_covariance"]);ax=axes[1,2]
    im=ax.imshow(c,cmap="Blues",vmin=0,vmax=1)
    for i,j in np.ndindex(c.shape):ax.text(j,i,f"{c[i,j]:.6f}",ha="center",va="center",color="white" if c[i,j]>.5 else "#17212d")
    ax.set(title="Whitened population covariance",xticks=[0,1],yticks=[0,1])
    return fig

def momentum_path_plot(d):
    fig,ax=plt.subplots(figsize=(7,5.5),constrained_layout=True)
    paths={}
    for name in ["gd","momentum","nag"]:
        paths[name]=np.vstack([d["initial"]]+[r["after"] for r in d["methods"][name]["steps"]])
    joined=np.vstack(list(paths.values()))
    low=joined.min(axis=0);high=joined.max(axis=0);pad=np.maximum((high-low)*.1,.15)
    xx=np.linspace(low[0]-pad[0],high[0]+pad[0],180)
    yy=np.linspace(low[1]-pad[1],high[1]+pad[1],180)
    X,Y=np.meshgrid(xx,yy);h=np.asarray(d.get("curvature",[1.,10.]))
    Z=.5*(h[0]*X**2+h[1]*Y**2)
    levels=np.geomspace(max(float(Z.max())*1e-4,1e-4),float(Z.max()),17)
    ax.contour(X,Y,Z,levels=levels,colors="#bcc7d4",linewidths=.6)
    for name,points in paths.items():
        ax.plot(points[:,0],points[:,1],".-",color=COLORS[name],label=name,ms=3,lw=1.4)
    ax.scatter(*d["initial"],marker="o",color="black",s=35,label="Start",zorder=5)
    ax.scatter(0,0,marker="*",color="black",s=85,label="Minimum",zorder=5)
    ax.set(xlabel="theta 1",ylabel="theta 2",
           title=f"Quadratic paths: eta={d['eta']:g}, momentum={d['momentum']:g}, steps={d['steps']}")
    ax.legend(fontsize=9)
    return fig

def momentum_progress_plot(d):
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    for name in ["gd","momentum","nag"]:
        rows=d["methods"][name]["steps"]
        points=np.vstack([d["initial"]]+[r["after"] for r in rows])
        losses=[d["initial_loss"]]+[r["loss"] for r in rows]
        axes[0].plot(losses,color=COLORS[name],label=name)
        for j in range(2):axes[j+1].plot(np.abs(points[:,j]),color=COLORS[name],label=name)
    for ax,title,yl in zip(axes,["Whole objective","Coordinate 1","Coordinate 2"],["Loss","Absolute residual","Absolute residual"]):
        ax.set_yscale("log");ax.set(title=title,xlabel="Updates completed",ylabel=yl);ax.grid(True);ax.legend()
    return fig

def sign_plot(d):
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),constrained_layout=True)
    xx=np.arange(1,len(d["gradients"])+1);w=.36
    axes[0].bar(xx-w/2,d["gradients"],w,label="Gradient",color="#3468ba")
    axes[0].bar(xx+w/2,d["signs"],w,label="Sign only",color="#c6564b")
    axes[0].set(xlabel="Example at the same parameter position",ylabel="Value",title="Magnitude changes the average direction")
    axes[1].plot(xx,d["successive_fixed_gradient_sgd"],"o-",label="SGD, fixed supplied gradients",color="#3468ba")
    axes[1].plot(xx,d["successive_sign_steps"],"o-",label="Sign only",color="#c6564b")
    axes[1].set(xlabel="Supplied gradient index",ylabel="Cumulative displacement",title=f"eta={d['eta']:g}")
    for ax in axes:ax.axhline(0,color="#94a3b8",lw=.7);ax.legend(fontsize=8);ax.grid(True)
    return fig

def adaptive_history_plot(d):
    rows=d["rows"];xx=[r["index0"] for r in rows]
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    pairs=[("sum_squares","rmsprop_mean_square","Squared-gradient state"),
           ("adagrad_step","rmsprop_step","Actual displacement"),
           ("adagrad_parameter","rmsprop_parameter","Parameter from w=0")]
    for ax,(ak,rk,title) in zip(axes,pairs):
        ax.plot(xx,[r[ak] for r in rows],"o-",label="AdaGrad",color=COLORS["adagrad"])
        ax.plot(xx,[r[rk] for r in rows],"o-",label="RMSProp",color=COLORS["rmsprop"])
        ax.set(title=title,xlabel="Gradient index (0-based)");ax.grid(True);ax.legend()
    fig.suptitle(f"Fixed gradients; eta={d['eta']:g}, rho={d['rho']:g}; epsilon outside sqrt")
    return fig

def rprop_plot(d):
    rows=d["rows"];xx=[0]+[r["step"] for r in rows]
    yy=[d["initial"]]+[r["after"] for r in rows]
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    axes[0].plot(xx,yy,"o-",color="#3468ba",ms=4,label="Parameter")
    back=[r for r in rows if r["branch"]=="sign_flip_backtrack"]
    axes[0].scatter([r["step"] for r in back],[r["after"] for r in back],
                   marker="x",s=65,color="#c6564b",label="Backtrack",zorder=4)
    axes[0].axhline(0,color="#94a3b8",lw=.7)
    axes[0].set(title=f"Original RPROP: start={d['initial']:g}",ylabel="w",xlabel="Updates completed")
    axes[1].step(xx,[d["initial_step"]]+[r["step_size"] for r in rows],where="post",color="#27877f")
    axes[1].set(title="Stored step size",ylabel="Delta",xlabel="Updates completed")
    axes[0].legend();axes[0].grid(True);axes[1].grid(True)
    return fig

def adadelta_plot(d):
    rows=d["rows"];xx=[r["step"] for r in rows]
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    axes[0].plot(xx,[r["adadelta_denominator"] for r in rows],"o-",color="#3468ba")
    axes[0].set(title="sqrt(current gradient EMA + epsilon)",ylabel="Denominator")
    axes[1].plot(xx,[r["adadelta_numerator"] for r in rows],"o-",color="#27877f")
    axes[1].set(title="sqrt(previous update EMA + epsilon)",ylabel="Numerator")
    axes[2].plot(xx,[r["adadelta_delta"] for r in rows],"o-",color="#b58213",label="Displacement")
    axes[2].plot(xx,[r["adadelta_parameter"] for r in rows],"s--",color="#5d6575",label="Parameter")
    axes[2].set(title=f"AdaDelta; rho={d['rho']:g}");axes[2].legend(fontsize=8)
    for ax in axes:ax.set_xlabel("Step (1-based)");ax.grid(True)
    return fig

def adam_plot(d):
    rows=d["rows"];xx=[r["step"] for r in rows]
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    for ax,raw,corrected,title in [(axes[0],"adam_m","adam_m_hat","First moment"),
                                 (axes[1],"adam_v","adam_v_hat","Second moment")]:
        ax.plot(xx,[r[raw] for r in rows],"o-",label="Before correction",color="#87939e")
        ax.plot(xx,[r[corrected] for r in rows],"o-",label="After correction",color="#3468ba")
        ax.set_title(title)
    axes[2].plot(xx,[r["uncorrected_adam_delta"] for r in rows],"o-",label="Uncorrected ratio",color="#87939e")
    axes[2].plot(xx,[r["adam_delta"] for r in rows],"o-",label="Adam displacement",color="#c6564b")
    axes[2].set_title(f"eta={d['eta']:g}")
    for ax in axes:ax.set_xlabel("Step (1-based)");ax.grid(True);ax.legend(fontsize=8)
    return fig

def quadratic_optimizers_plot(d):
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),constrained_layout=True)
    for name,item in d["methods"].items():
        losses=[d["initial_loss"]]+[r["loss"] for r in item["steps"]]
        axes[0].plot(losses,label=name,color=COLORS[name])
        norm=[np.linalg.norm(d["initial"])]+[np.linalg.norm(r["after"]) for r in item["steps"]]
        axes[1].plot(norm,label=name,color=COLORS[name])
    for ax in axes:ax.set_yscale("log");ax.set_xlabel("Updates completed");ax.grid(True)
    axes[0].set(title="Gradients recomputed at every update",ylabel="Quadratic loss")
    axes[1].set(title="Distance to the common minimum",ylabel="Euclidean distance")
    axes[1].legend(fontsize=8,ncol=2)
    fig.suptitle(f"h={np.asarray(d['curvature']).tolist()}; eta={d['eta']:g} (AdaDelta uses its RMS ratio)")
    return fig

def weight_decay_plot(d):
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    xx=np.arange(len(d["w"]));width=.25
    for shift,key,label,color in [(-width,"w","Before","#87939e"),
            (0,"shrink_part","Shrink term","#c6564b"),
            (width,"updated_w","After full update","#27877f")]:
        b=axes[0].bar(xx+shift,d[key],width,label=label,color=color)
        axes[0].bar_label(b,fmt="%.3g",padding=3,fontsize=8)
    axes[0].set(title=f"eta={d['eta']:g}, lambda={d['lambda_']:g}",ylabel="Weight")
    for shift,key,label,color in [(-width,"data_gradient_w","Data gradient","#3468ba"),
            (0,"penalty_gradient_w","Penalty gradient","#c6564b"),
            (width,"total_gradient_w","Total","#27877f")]:
        b=axes[1].bar(xx+shift,d[key],width,label=label,color=color)
        axes[1].bar_label(b,fmt="%.3g",padding=3,fontsize=8)
    axes[1].set(title="Two gradient contributions",ylabel="dC / dw")
    for ax in axes:ax.axhline(0,color="#94a3b8",lw=.7);ax.set_xticks(xx,["w1","w2"]);ax.legend(fontsize=8);ax.margins(y=.3)
    return fig

def dropout_masks_plot(d):
    rows=d["masks"];xx=np.arange(len(rows))
    labels=["".join(str(int(v)) for v in r["mask"]) for r in rows]
    fig,axes=plt.subplots(2,1,figsize=(9,6),constrained_layout=True,sharex=True)
    b=axes[0].bar(xx,[r["probability"] for r in rows],color="#3468ba")
    axes[0].bar_label(b,fmt="%.4f",padding=3,fontsize=8)
    axes[0].set(title=f"All eight masks; keep probability q={d['keep_probability']:g}",
                ylabel="Mask probability");axes[0].margins(y=.18)
    axes[1].bar(xx,[r["z"] for r in rows],color="#80abc6",label="Preactivation")
    axes[1].plot(xx,[r["relu"] for r in rows],"o",color="#c6564b",label="ReLU output")
    axes[1].axhline(d["expected_z"],color="#1b7168",linestyle="--",label="Weighted mean z")
    axes[1].axhline(0,color="#94a3b8",lw=.7)
    axes[1].set(xticks=xx,xticklabels=labels,xlabel="Mask in a1,a2,a3 order",ylabel="Value")
    axes[1].legend(fontsize=8,ncol=3)
    return fig

def dropout_ensemble_plot(d):
    rows=d["masks"];weights=np.array([r["probability"] for r in rows])
    deep_arith=np.tensordot(weights,np.array([r["deep_probabilities"] for r in rows]),axes=1)
    fig,axes=plt.subplots(1,2,figsize=(10.5,4),constrained_layout=True)
    settings=[(axes[0],d["arithmetic_mean_probabilities"],
               d["normalized_geometric_probabilities"],d["scaled_full_probabilities"],"Linear logits + softmax"),
              (axes[1],deep_arith,d["deep_normalized_geometric"],
               d["deep_scaled_full_probabilities"],"One ReLU hidden layer + softmax")]
    xx=np.arange(2);width=.25
    for ax,arith,geo,scaled,title in settings:
        for shift,values,label,color in [(-width,arith,"Arithmetic mean","#87939e"),
                (0,geo,"Normalized geometric mean","#3468ba"),
                (width,scaled,"Scaled-input network","#27877f")]:
            b=ax.bar(xx+shift,values,width,label=label,color=color)
            ax.bar_label(b,fmt="%.4f",padding=3,fontsize=8)
        ax.set(title=title,xticks=xx,xticklabels=["Class 0","Class 1"],ylim=(0,1.15),ylabel="Probability")
        ax.legend(fontsize=7,loc="upper right")
    fig.suptitle(f"Probability-weighted masks, q={d['keep_probability']:g}")
    return fig

def dropout_q_plot(q_values=None):
    q_values=np.linspace(0,1,51) if q_values is None else np.asarray(q_values,float)
    values=[ex.dropout_example(float(q)) for q in q_values]
    fig,axes=plt.subplots(1,2,figsize=(10.5,4),constrained_layout=True)
    for key,label,color in [("expected_relu","E[ReLU(z)]","#3468ba"),("relu_of_mean","ReLU(E[z])","#c6564b")]:
        axes[0].plot(q_values,[d[key] for d in values],label=label,color=color,lw=2)
    for key,label,color in [("expected_half_sse","Expected half-SSE","#3468ba"),
            ("half_sse_at_mean","Half-SSE at mean output","#87939e"),
            ("variance_extra_half_sse","One half of output variance","#27877f")]:
        axes[1].plot(q_values,[d[key] for d in values],label=label,color=color,lw=2)
    axes[0].set(title="Averaging through ReLU",ylabel="Output")
    axes[1].set(title="Mean error + variance",ylabel="Loss contribution")
    for ax in axes:ax.set_xlabel("Keep probability q");ax.grid(True);ax.legend(fontsize=8)
    return fig

def dropconnect_plot(d):
    fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    xx=np.arange(2);width=.36
    for ax,key,title,ylabel,color in [
            (axes[0],"expected_preactivation","Mean before ReLU","Preactivation","#3468ba"),
            (axes[1],"preactivation_variance","Variance before ReLU","Squared preactivation","#87939e")]:
        b=ax.bar(xx,d[key],.6,color=color)
        ax.bar_label(b,fmt="%.4f",padding=3)
        ax.set(title=title,ylabel=ylabel)
    b=axes[2].bar(xx-width/2,d["expected_relu"],width,color="#27877f",label="E[ReLU(u)]")
    axes[2].bar_label(b,fmt="%.4f",padding=3,fontsize=8)
    b=axes[2].bar(xx+width/2,d["relu_of_expected_preactivation"],width,color="#c6564b",label="ReLU(E[u])")
    axes[2].bar_label(b,fmt="%.4f",padding=3,fontsize=8)
    axes[2].set(title="Apply ReLU before or after averaging",ylabel="Output")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.axhline(0,color="#94a3b8",lw=.7)
        ax.set_xticks(xx,["Unit 1","Unit 2"]);ax.margins(y=.3)
    fig.suptitle(f"16 weight masks; q={d['keep_probability']:g}; biases fixed")
    return fig

def dropout_training(X=((1.,2.),(2.,-1.)), target=(1.,1.), initial=(0.,0.),
                     q=.75, eta=.1, steps=100, probe=(1.,-.5)):
    """Exact Bernoulli-mask objective for inverted feature dropout."""
    import itertools
    X=np.asarray(X,dtype=float); target=np.asarray(target,dtype=float)
    initial=np.asarray(initial,dtype=float); probe=np.asarray(probe,dtype=float)
    masks=np.array(list(itertools.product((0.,1.),repeat=X.size))).reshape((-1,)+X.shape)
    kept=masks.sum(axis=(1,2))
    probabilities=q**kept*(1-q)**(X.size-kept)
    noisy=masks*X[None,:,:]/q
    n=len(target)
    H=X.T@X/n
    extra=(1-q)/q*np.diag(np.diag(H))
    rhs=X.T@target/n
    clean_optimum=np.linalg.solve(H,rhs)
    dropout_optimum=np.linalg.solve(H+extra,rhs)
    def evaluate(w):
        predictions=noisy@w
        residual=predictions-target[None,:]
        mask_losses=.5*np.mean(residual**2,axis=1)
        mask_gradients=np.einsum("mnd,mn->md",noisy,residual)/n
        gradient=probabilities@mask_gradients
        clean=.5*np.mean((X@w-target)**2)
        penalty=.5*w@extra@w
        return dict(loss=float(probabilities@mask_losses),clean_loss=float(clean),
                    penalty=float(penalty),gradient=gradient,mask_losses=mask_losses,
                    mask_gradients=mask_gradients)
    w=initial.copy();history=[]
    for t in range(steps+1):
        state=evaluate(w)
        history.append(dict(step=t,w=w.copy(),loss=state["loss"],
                            clean_loss=state["clean_loss"],penalty=state["penalty"],
                            gradient=state["gradient"]))
        if t<steps:
            w=w-eta*state["gradient"]
    probe_state=evaluate(probe)
    return dict(X=X,target=target,initial=initial,keep_probability=q,eta=eta,
                steps=steps,masks=masks,probabilities=probabilities,
                probability_sum=float(probabilities.sum()),H=H,penalty_matrix=extra,
                clean_optimum=clean_optimum,dropout_optimum=dropout_optimum,
                probe=probe,probe_state=probe_state,history=history,final=history[-1],
                objective="inverted feature dropout; independent masks; half mean-SSE")

def dropout_training_plot(d):
    hist=d["history"]; t=[r["step"] for r in hist]
    weights=np.array([r["w"] for r in hist])
    fig,axes=plt.subplots(1,2,figsize=(11.5,4))
    for key,label,color in [("loss","Expected masked loss","#3468ba"),
                             ("clean_loss","Clean loss","#25865b"),
                             ("penalty","Dropout penalty","#d14b40")]:
        axes[0].plot(t,[r[key] for r in hist],label=label,color=color)
    axes[0].set(xlabel="Update step",ylabel="Half mean-SSE",title=f"Every step averages all {len(d['masks'])} masks")
    axes[0].legend(fontsize=8)
    for k in range(weights.shape[1]):
        color=["#3468ba","#d14b40"][k%2]
        axes[1].plot(t,weights[:,k],color=color,label=f"w{k+1}")
        axes[1].axhline(d["dropout_optimum"][k],color=color,ls=":",alpha=.7,
                       label=f"exact optimum w{k+1}")
    axes[1].set(xlabel="Update step",ylabel="Weight",title=f"Inverted dropout, q={d['keep_probability']:g}")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    return fig
