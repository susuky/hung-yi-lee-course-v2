"""Recompute the geometry and scaling examples for the 2016 GD lesson."""
from __future__ import annotations
import json
import math
import platform
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/gradient-geometry-2016"
FIG = ROOT / "assets/figures/gradient-geometry-2016"

def unit_conversion():
    rows = []
    for name, x, eta in [("metres", 2., .01), ("centimetres_same_eta", 200., .01),
                         ("centimetres_adjusted_eta", 200., .000001)]:
        target, weight = 6., 0.
        gradient = (weight*x-target)*x
        weight -= eta*gradient
        rows.append(dict(name=name, x=x, eta=eta, gradient=gradient,
                         weight=weight, prediction=weight*x,
                         loss=.5*(weight*x-target)**2))
    return rows

def adagrad_examples():
    results = {}
    for name, seq in [
        ("small_history", [.001, .001, .003, .002, .1]),
        ("large_history", [10.8, 20.9, 31.7, 12.1, .1])]:
        total = 0.
        rows = []
        for n, g in enumerate(seq, 1):
            total += g*g
            rms = math.sqrt(total/n)
            eta_t = .1/math.sqrt(n)
            rows.append(dict(n=n, gradient=g, sum_sq=total, rms=rms,
                             eta_t=eta_t, coefficient=.1/math.sqrt(total),
                             step_sum=-.1*g/math.sqrt(total),
                             step_rms_decay=-eta_t*g/rms))
        results[name] = rows
    results["last_step_ratio"] = (
        results["small_history"][-1]["step_sum"] /
        results["large_history"][-1]["step_sum"])
    results["constant_gradient_steps"] = [
        dict(n=n, gradient=.1, sum_sq=.01*n, step=-.1/math.sqrt(n))
        for n in [1, 4, 100, 10000]]
    results["curvature_and_visited_distance"] = [
        dict(curvature=k, distances=ds,
             gradient_history=[k*d for d in ds],
             denominator=k*math.sqrt(sum(d*d for d in ds)))
        for k, ds in [(2., [100., 100.]), (200., [.001, .001])]]
    return results

def gd_trace(A, y, eta, steps):
    theta = np.zeros(A.shape[1])
    trace = []
    for step in range(steps+1):
        residual = A@theta-y
        gradient = A.T@residual/len(y)
        trace.append(dict(step=step, loss=float(.5*np.mean(residual**2)),
                          theta=theta.copy(), grad_norm=float(np.linalg.norm(gradient))))
        if step < steps:
            theta -= eta*gradient
    return trace

def regression_data():
    X = np.array([[11., 1100.], [11., 900.], [9., 1100.], [9., 900.]])
    theta_star = np.array([3., 2., -.03])
    A = np.column_stack([np.ones(4), X])
    y = A@theta_star
    mu, sigma = X.mean(axis=0), X.std(axis=0, ddof=0)
    centered = X-mu
    Z = centered/sigma
    Ac = np.column_stack([np.ones(4), centered])
    Az = np.column_stack([np.ones(4), Z])
    # theta_raw = M @ beta_standardized, including the intercept.
    M = np.array([[1., -mu[0]/sigma[0], -mu[1]/sigma[1]],
                  [0., 1/sigma[0], 0.], [0., 0., 1/sigma[1]]])
    return X, A, y, mu, sigma, Ac, Az, M, theta_star

def scaling_examples():
    X, A, y, mu, sigma, Ac, Az, M, theta_star = regression_data()
    modes = [("raw", A, .000001), ("centered", Ac, .0001), ("standardized", Az, 1.)]
    runs = {}
    for name, design, eta in modes:
        H = design.T@design/len(y)
        eigenvalues = np.linalg.eigvalsh(H)
        trace = gd_trace(design, y, eta, 500)
        rows = [{**r, "theta":r["theta"].tolist()} for r in trace
                if r["step"] in [0, 1, 2, 10, 100, 500]]
        last = trace[-1]["theta"]
        if name == "raw":
            raw_theta = last
        elif name == "centered":
            raw_theta = np.r_[last[0]-mu@last[1:], last[1:]]
        else:
            raw_theta = M@last
        runs[name] = dict(eta=eta, hessian=H.tolist(), eigenvalues=eigenvalues.tolist(),
                         condition=float(eigenvalues[-1]/eigenvalues[0]),
                         selected_steps=rows, final_raw_theta=raw_theta.tolist())
    g_raw = A.T@(-y)/len(y)
    g_z = Az.T@(-y)/len(y)
    beta_one = -g_z
    mapped_one = M@beta_one
    preconditioned_one = -(M@M.T)@g_raw
    beta_star = np.linalg.solve(M, theta_star)
    X_test = np.array([[12., 1200.], [8., 800.]])
    test_Z = (X_test-mu)/sigma
    # Deliberately refitting on the two test rows illustrates a change of units.
    test_refit = (X_test-X_test.mean(0))/X_test.std(0, ddof=0)
    return dict(
        X=X.tolist(), y=y.tolist(), mean=mu.tolist(), population_std=sigma.tolist(),
        Z=Az[:, 1:].tolist(), raw_optimum=theta_star.tolist(),
        normalized_optimum=beta_star.tolist(), runs=runs,
        transformation=M.tolist(), preconditioner=(M@M.T).tolist(),
        raw_gradient_at_zero=g_raw.tolist(), normalized_gradient_at_zero=g_z.tolist(),
        one_step_mapped=mapped_one.tolist(), one_step_preconditioned=preconditioned_one.tolist(),
        chain_rule_error=float(np.max(np.abs(M.T@g_raw-g_z))),
        same_update_error=float(np.max(np.abs(mapped_one-preconditioned_one))),
        same_prediction_error=float(np.max(np.abs(A@theta_star-Az@beta_star))),
        X_test=X_test.tolist(), test_Z=test_Z.tolist(), refit_test_Z=test_refit.tolist(),
        test_predictions=(np.column_stack([np.ones(2),test_Z])@beta_star).tolist(),
        refit_test_predictions=(np.column_stack([np.ones(2),test_refit])@beta_star).tolist(),
        raw_weight_l2=float(theta_star[1:]@theta_star[1:]),
        standardized_weight_l2=float(beta_star[1:]@beta_star[1:]))

def correlation_examples():
    a = np.array([1., 1., -1., -1.])
    b = np.array([1., -1., 1., -1.])
    rho = .9
    Z = np.column_stack([a, rho*a+math.sqrt(1-rho*rho)*b])
    H = Z.T@Z/4
    values, vectors = np.linalg.eigh(H)
    W = vectors@np.diag(1/np.sqrt(values))
    Q = Z@W
    target_weight = np.array([1., -1.])
    y = Z@target_weight
    standard = gd_trace(Z, y, 1., 50)
    white = gd_trace(Q, y, 1., 50)
    return dict(Z=Z.tolist(), means=Z.mean(0).tolist(), variances=Z.var(0).tolist(),
                covariance=H.tolist(), eigenvalues=values.tolist(),
                condition=float(values[-1]/values[0]), whitening=W.tolist(),
                whitened_covariance=(Q.T@Q/4).tolist(),
                standardized_loss={str(i):standard[i]["loss"] for i in [0,1,10,50]},
                whitened_loss={str(i):white[i]["loss"] for i in [0,1,10,50]},
                theoretical_standardized_loss={str(i):.1*.81**i for i in [0,1,10,50]},
                whitening_error=float(np.max(np.abs(Q.T@Q/4-np.eye(2)))))

def local_geometry():
    g = np.array([3.,4.])
    radius = .5
    circle_step = -radius*g/np.linalg.norm(g)
    metric = np.diag([1.,100.])
    inverse_metric = np.linalg.inv(metric)
    ellipse_step = -radius*(inverse_metric@g)/math.sqrt(g@inverse_metric@g)
    x0 = math.pi/4
    sin_rows = []
    for delta in [.1, .5, 1.]:
        exact = math.sin(x0+delta)
        linear = math.sin(x0)+math.cos(x0)*delta
        quadratic = linear-.5*math.sin(x0)*delta**2
        sin_rows.append(dict(delta=delta, exact=exact, linear=linear,
                             quadratic=quadratic, linear_error=linear-exact,
                             quadratic_error=quadratic-exact,
                             linear_remainder_bound=.5*delta**2))
    return dict(gradient=g.tolist(), radius=radius, circle_step=circle_step.tolist(),
                circle_dot=float(g@circle_step), equivalent_eta=radius/np.linalg.norm(g),
                metric=metric.tolist(), ellipse_step=ellipse_step.tolist(),
                ellipse_metric_norm=float(math.sqrt(ellipse_step@metric@ellipse_step)),
                ellipse_dot=float(g@ellipse_step),
                circle_step_metric_norm=float(math.sqrt(circle_step@metric@circle_step)),
                fixed_eta_radii=[dict(gradient_scale=s, eta=.1, radius=.1*np.linalg.norm(s*g))
                                 for s in [1.,10.]], sin=sin_rows)

def finite_step_examples():
    H = np.array([[5.,4.],[4.,5.]])
    theta = np.array([1.,0.])
    g = H@theta
    initial = float(.5*theta@H@theta)
    M = float(np.linalg.eigvalsh(H)[-1])
    g2, gHg = float(g@g), float(g@H@g)
    rows = []
    for eta in [.1,.2,.3]:
        new = theta-eta*g
        rows.append(dict(eta=eta, theta=new.tolist(), actual_loss=float(.5*new@H@new),
                         linear_prediction=initial-eta*g2,
                         quadratic_correction=.5*eta*eta*gHg,
                         smooth_upper_bound=initial-eta*(1-M*eta/2)*g2))
    eta, shrink, sufficient = 1., .5, .1
    trials = []
    for _ in range(20):
        new = theta-eta*g
        value = float(.5*new@H@new)
        threshold = initial-sufficient*eta*g2
        accepted = value <= threshold
        trials.append(dict(eta=eta, loss=value, threshold=threshold, accepted=accepted))
        if accepted:
            break
        eta *= shrink
    optimum_eta = g2/gHg
    optimum_point = theta-optimum_eta*g
    return dict(hessian=H.tolist(), theta=theta.tolist(), gradient=g.tolist(),
                initial_loss=initial, max_curvature=M, gradient_squared=g2,
                gradient_hessian_gradient=gHg, uniform_upper_eta=2/M,
                current_direction_upper_eta=2*g2/gHg, rows=rows,
                exact_line_eta=optimum_eta, exact_line_loss=float(.5*optimum_point@H@optimum_point),
                backtracking=dict(shrink=shrink, sufficient_decrease=sufficient, trials=trials),
                plateau=dict(curvature=1e-8, start=0., optimum=100.,
                             gradient=-1e-6, distance=100., loss=.00005,
                             gradient_tolerance=1e-5, implied_distance_tolerance=1000.))

def collect_results():
    return dict(
        runtime=dict(python=platform.python_version(), numpy=np.__version__,
                     arithmetic="float64", device="CPU", objective="half mean squared error",
                     regularization="none"),
        units=unit_conversion(),
        slope_distance=[dict(curvature=k, position=x, gradient=k*x,
                             signed_step=-x, distance=abs(x))
                        for k,x in [(2.,3.),(200.,.1)]],
        adagrad=adagrad_examples(), scaling=scaling_examples(),
        correlation=correlation_examples(), local_geometry=local_geometry(),
        finite_step=finite_step_examples())

def save_figures(results):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size":12,"axes.spines.top":False,
                         "axes.spines.right":False,"figure.facecolor":"white"})
    colors = ["#1b5a8a","#bd6b20","#168368"]
    X,A,y,mu,sigma,Ac,Az,M,theta = regression_data()
    fig, ax = plt.subplots(figsize=(9,5.4), layout="constrained")
    for color,(name,design,eta) in zip(colors,[("Raw",A,1e-6),("Centered",Ac,1e-4),("Standardized",Az,1.)]):
        trace=gd_trace(design,y,eta,500)
        ax.plot([r["step"] for r in trace],[r["loss"] for r in trace],
                color=color,label=f"{name}, eta={eta:g}",linewidth=2)
    ax.set(xlabel="Parameter updates",ylabel="Half mean squared error",
           title="Same four rows, different parameter coordinates")
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig(FIG/"01-training-loss.png",dpi=160);plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
    grid=np.linspace(-2.5,2.5,401)
    x1,x2=np.meshgrid(grid,grid)
    for ax,H,title in zip(axes,[np.array([[1.,.9],[.9,1.]]),np.eye(2)],
                         ["Unit variances, correlation = 0.9","After whitening"]):
        v=.5*(H[0,0]*x1*x1+2*H[0,1]*x1*x2+H[1,1]*x2*x2)
        contours=ax.contour(x1,x2,v,levels=[.1,.25,.5,1.,2.,4.],colors=colors[0])
        ax.clabel(contours,fontsize=9)
        ax.set(xlabel="Parameter error 1",ylabel="Parameter error 2",title=title)
        ax.set_aspect("equal")
    fig.savefig(FIG/"02-correlation-contours.png",dpi=160);plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
    angles=np.linspace(0,2*np.pi,400)
    geo=results["local_geometry"]
    for ax,scale,key,title in zip(axes,[1.,.1],["circle_step","ellipse_step"],
                                 ["Euclidean budget: v.T v <= 0.25",
                                  "Weighted budget: v1^2 + 100 v2^2 <= 0.25"]):
        ax.plot(.5*np.cos(angles),.5*scale*np.sin(angles),color=colors[0])
        step=np.array(geo[key])
        ax.annotate("",xy=step,xytext=(0,0),arrowprops=dict(arrowstyle="->",color=colors[1],lw=2.5))
        ax.scatter(*step,color=colors[1],s=35,zorder=5)
        ax.annotate(f"({step[0]:.4f}, {step[1]:.4f})",xy=step,
                    xytext=(.05,.37),arrowprops=dict(arrowstyle="-",color="0.5"),fontsize=11)
        ax.axhline(0,color="0.8",lw=.8);ax.axvline(0,color="0.8",lw=.8)
        ax.set(xlim=(-.62,.62),ylim=(-.62,.62),xlabel="v1",ylabel="v2",title=title)
        ax.set_aspect("equal")
    fig.suptitle("Minimize g.T v for g = (3, 4)")
    fig.savefig(FIG/"03-local-budgets.png",dpi=160);plt.close(fig)

    x0=np.pi/4;xs=np.linspace(x0-1.2,x0+1.2,500);delta=xs-x0
    fig,ax=plt.subplots(figsize=(9,5.4),layout="constrained")
    ax.plot(xs,np.sin(xs),label="sin(x)",color=colors[0],lw=2)
    ax.plot(xs,np.sin(x0)+np.cos(x0)*delta,label="Linear Taylor model",color=colors[1],lw=2)
    ax.plot(xs,np.sin(x0)+np.cos(x0)*delta-.5*np.sin(x0)*delta**2,
            label="Quadratic Taylor model",color=colors[2],lw=2)
    ax.scatter([x0],[np.sin(x0)],color="black",zorder=5)
    ax.axvline(x0,color="0.7",ls=":")
    ax.set(xlabel="x (radians)",ylabel="Function value",title="Three models near x0 = pi / 4")
    ax.legend();ax.grid(alpha=.2)
    fig.savefig(FIG/"04-taylor-sine.png",dpi=160);plt.close(fig)

    f=results["finite_step"];etas=np.linspace(0,.31,400)
    exact=f["initial_loss"]-f["gradient_squared"]*etas+.5*f["gradient_hessian_gradient"]*etas**2
    bound=f["initial_loss"]-f["gradient_squared"]*etas*(1-f["max_curvature"]*etas/2)
    fig,ax=plt.subplots(figsize=(9,5.4),layout="constrained")
    ax.plot(etas,exact,label="Actual quadratic loss",color=colors[0],lw=2)
    ax.plot(etas,bound,label="Smoothness upper bound (M = 9)",color=colors[1],lw=2,ls="--")
    ax.axhline(f["initial_loss"],label="Initial loss = 2.5",color="0.5",ls=":")
    for r in f["rows"]:
        ax.scatter(r["eta"],r["actual_loss"],color=colors[0],s=35,zorder=5)
        ax.annotate(f'{r["actual_loss"]:.3f}',xy=(r["eta"],r["actual_loss"]),
                    xytext=(5,7),textcoords="offset points")
    ax.axvline(2/9,color=colors[2],ls=":",label="Uniform descent range ends at 2/9")
    ax.set(xlabel="Learning rate eta",ylabel="Loss after one update",
           title="A finite step includes both slope and curvature")
    ax.legend(fontsize=10);ax.grid(alpha=.2)
    fig.savefig(FIG/"05-finite-step.png",dpi=160);plt.close(fig)

def main():
    results=collect_results()
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    save_figures(results)
    print(json.dumps({
        "results":"experiments/output/gradient-geometry-2016/results.json",
        "figures":5,
        "chain_rule_error":results["scaling"]["chain_rule_error"],
        "same_update_error":results["scaling"]["same_update_error"],
        "same_prediction_error":results["scaling"]["same_prediction_error"],
        "whitening_error":results["correlation"]["whitening_error"],
        "final_losses":{k:v["selected_steps"][-1]["loss"]
                        for k,v in results["scaling"]["runs"].items()}
    },ensure_ascii=False))

if __name__=="__main__":
    main()
