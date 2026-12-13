"""HW14 English companion: source-code arithmetic, SI paths and response geometry."""
from pathlib import Path
import importlib.util
import json
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/continual-learning-hw14-english2021"
FIG = ROOT / "assets/figures/continual-learning-hw14-english2021"

def old_workshop():
    spec = importlib.util.spec_from_file_location(
        "hw14_existing", ROOT / "experiments/continual_learning_workshop.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def training_budget():
    tasks, epochs, train_n, test_n = 5, 10, 60000, 10000
    batch, test_batch, projections = 128, 8192, 100
    batches = math.ceil(train_n / batch)
    test_batches = math.ceil(test_n / test_batch)
    stages = [{"task": k, "training_steps": epochs*batches,
               "seen_test_examples": epochs*k*test_n,
               "seen_test_forward_batches": epochs*k*test_batches,
               "importance_backward_batches_after_task": k*test_batches}
              for k in range(1, tasks+1)]
    return {
        "tasks": tasks, "epochs_per_task": epochs, "training_examples": train_n,
        "train_batch_size": batch, "steps_per_epoch": batches,
        "train_last_batch": train_n % batch,
        "steps_per_method": tasks*epochs*batches,
        "training_presentations": tasks*epochs*train_n,
        "test_examples_per_task": test_n, "test_batch_size": test_batch,
        "test_last_batch": test_n % test_batch,
        "evaluation_presentations": sum(x["seen_test_examples"] for x in stages),
        "evaluation_forward_batches": sum(x["seen_test_forward_batches"] for x in stages),
        "importance_backwards_all_five_boundaries": sum(
            x["importance_backward_batches_after_task"] for x in stages),
        "importance_backwards_first_four_boundaries": sum(
            x["importance_backward_batches_after_task"] for x in stages[:-1]),
        "source_scp_directions": projections, "stages": stages,
    }

def lambda_tradeoff(lambdas=(0.0, 0.1, 1.0, 10.0)):
    anchor = torch.zeros(2, dtype=torch.float64)
    target = torch.tensor([2.0, 2.0], dtype=torch.float64)
    omega = torch.tensor([8.0, 0.125], dtype=torch.float64)
    rows = []
    for strength in lambdas:
        theta = ((target+2*strength*omega*anchor)/(1+2*strength*omega)).requires_grad_()
        new_loss = .5*(theta-target).square().sum()
        penalty = strength*(omega*(theta-anchor).square()).sum()
        gradient, = torch.autograd.grad(new_loss+penalty, theta)
        rows.append({"lambda": strength, "theta": theta.detach().tolist(),
                     "new_loss": new_loss.item(), "weighted_penalty": penalty.item(),
                     "total_loss": (new_loss+penalty).item(),
                     "stationary_gradient_max": gradient.abs().max().item()})
    return {"anchor": anchor.tolist(), "target": target.tolist(),
            "omega": omega.tolist(), "rows": rows}

def si_two_parameters(learning_rate=0.1, steps=2, epsilon=0.1):
    theta = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    start = theta.detach().clone()
    path = torch.zeros_like(theta)
    hessian_diagonal = torch.tensor([1.0, 4.0], dtype=torch.float64)
    def objective(v):
        return .5*(v[0]-2).square()+2*(v[1]+1).square()
    trace = []
    for step in range(steps):
        before = theta.detach().clone()
        loss = objective(theta)
        gradient, = torch.autograd.grad(loss, theta)
        with torch.no_grad():
            theta -= learning_rate*gradient
            delta = theta-before
            contribution = -gradient*delta
            path += contribution
            after_loss = objective(theta)
            curvature = .5*(hessian_diagonal*delta.square()).sum()
        trace.append({"step": step+1, "before": before.tolist(),
                      "gradient": gradient.tolist(), "delta": delta.tolist(),
                      "after": theta.detach().tolist(), "contribution": contribution.tolist(),
                      "path": path.tolist(), "loss_before": loss.item(),
                      "loss_after": after_loss.item(), "exact_loss_drop": (loss-after_loss).item(),
                      "curvature_correction": curvature.item()})
    displacement = theta.detach()-start
    omega = path/(displacement.square()+epsilon)
    return {"learning_rate": learning_rate, "epsilon": epsilon, "steps": steps,
            "start": start.tolist(), "end": theta.detach().tolist(),
            "path": path.tolist(), "omega": omega.tolist(), "trace": trace,
            "path_sum": path.sum().item(),
            "exact_loss_drop": (objective(start)-objective(theta.detach())).item(),
            "curvature_correction": sum(x["curvature_correction"] for x in trace)}

def cdf_squared_integral(x, y):
    """Exact integral for two equally weighted empirical 1D distributions."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    knots = np.unique(np.r_[x, y])
    if len(knots) < 2:
        return 0.0
    midpoints = (knots[:-1]+knots[1:])/2
    fx = (x[:, None] <= midpoints[None, :]).mean(0)
    fy = (y[:, None] <= midpoints[None, :]).mean(0)
    return float(np.sum(np.diff(knots)*(fx-fy)**2))

def response_geometry():
    old = np.array([[2., 0.], [4., 1.]])
    rotate = np.array([[0., -1.], [1., 0.]])
    cases = {"identity": old.copy(), "swap": old[::-1].copy(),
             "rotate90": old @ rotate.T, "translate": old + np.array([1., 1.])}
    directions = np.array([[1., 0.], [0., 1.], [1., 1.], [1., -1.]])
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    old_tensor = torch.tensor(old, dtype=torch.float64)
    old_logp = F.log_softmax(old_tensor, dim=1)
    rows = []
    for name, new in cases.items():
        new_logp = F.log_softmax(torch.tensor(new, dtype=torch.float64), dim=1)
        per_input_kl = (old_logp.exp()*(old_logp-new_logp)).sum(1).numpy()
        square_norm_change = np.abs(np.sum(new**2, axis=1)-np.sum(old**2, axis=1))
        norm_change = np.abs(np.linalg.norm(new, axis=1)-np.linalg.norm(old, axis=1))
        integrals = [cdf_squared_integral(old @ direction, new @ direction)
                     for direction in directions]
        rows.append({"case": name, "new": new.tolist(),
                     "old_argmax": old.argmax(1).tolist(), "new_argmax": new.argmax(1).tolist(),
                     "per_input_kl": per_input_kl.tolist(), "mean_kl": float(per_input_kl.mean()),
                     "mean_abs_norm_change": float(norm_change.mean()),
                     "mean_abs_squared_norm_change": float(square_norm_change.mean()),
                     "projected_cdf_integrals": integrals,
                     "mean_projected_cdf_squared_integral": float(np.mean(integrals)),
                     "sqrt_mean_projected_cdf_squared_integral": float(np.sqrt(np.mean(integrals)))})
    return {"old": old.tolist(), "directions": directions.tolist(),
            "direction_labels": ["e1", "e2", "(1,1)/sqrt(2)", "(1,-1)/sqrt(2)"],
            "rows": rows, "definition": "mean over four unit directions of integral (F_old-F_new)^2"}

def verify_new_results(budget, tradeoff, si, geometry):
    assert budget["steps_per_method"] == 23450
    assert budget["training_presentations"] == 3000000
    assert budget["evaluation_presentations"] == 1500000
    assert max(row["stationary_gradient_max"] for row in tradeoff["rows"]) < 1e-12
    assert np.allclose(si["end"], [.38, -.64], atol=1e-12, rtol=0)
    assert np.allclose(si["path"], [.724, 2.176], atol=1e-12, rtol=0)
    assert abs(si["path_sum"]-si["exact_loss_drop"]-si["curvature_correction"]) < 1e-12
    rows = {x["case"]: x for x in geometry["rows"]}
    assert rows["swap"]["mean_projected_cdf_squared_integral"] == 0
    assert rows["rotate90"]["mean_abs_squared_norm_change"] == 0
    assert abs(rows["translate"]["mean_kl"]) < 1e-12
    assert abs(rows["translate"]["projected_cdf_integrals"][0]-.5) < 1e-12
    return {"training_counts": True, "analytic_minima_stationary": True,
            "autograd_si_two_step_values": True, "finite_step_curvature_identity": True,
            "response_geometry_zero_cases": True, "cdf_shift_area": True}


def make_plots(results):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"})
    colors = ["#25837f", "#c96b49"]
    # Unequal importance produces unequal adaptation.
    tradeoff = results["lambda_tradeoff"]
    strengths = np.logspace(-3, 2, 250)
    theta = 2/(1+2*strengths[:, None]*np.array(tradeoff["omega"])[None, :])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for i in range(2):
        axes[0].semilogx(strengths, theta[:, i], color=colors[i],
                        label=f"theta {i+1}: importance={tradeoff['omega'][i]:g}")
    axes[0].axhline(2, linestyle=":", color=".6", label="new-task optimum")
    axes[0].axhline(0, linestyle=":", color=".4")
    axes[0].set(xlabel="Regularization strength lambda", ylabel="Optimal parameter",
                title="Which coordinate can still move?", ylim=(-.08, 2.15))
    axes[0].legend(fontsize=8)
    axes[1].plot(theta[:, 0], theta[:, 1], color="#485c85")
    for row in tradeoff["rows"]:
        x, y = row["theta"]
        axes[1].scatter(x, y, color="#485c85", s=35)
        axes[1].annotate(f"lambda={row['lambda']:g}", (x, y),
                        xytext=(5, 5 if row["lambda"] != 10 else -15),
                        textcoords="offset points", fontsize=9)
    axes[1].scatter(0, 0, marker="s", color=".4", label="old anchor")
    axes[1].set(xlabel="theta 1 (importance 8)", ylabel="theta 2 (importance 0.125)",
                xlim=(-.12, 2.35), ylim=(-.12, 2.35), title="Analytic minimizers")
    axes[1].set_aspect("equal");axes[1].legend(fontsize=9)
    fig.savefig(FIG/"lambda-tradeoff.png", dpi=170);plt.close(fig)

    si = results["si_two_parameters"]
    trajectory = np.array([si["start"]]+[x["after"] for x in si["trace"]])
    x, y = np.meshgrid(np.linspace(-.15, 2.2, 160), np.linspace(-1.2, .2, 130))
    loss = .5*(x-2)**2+2*(y+1)**2
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    axes[0].contour(x, y, loss, levels=[.1, .4, 1, 2, 3, 4], colors=".78", linewidths=.8)
    axes[0].plot(trajectory[:, 0], trajectory[:, 1], "o-", color="#25837f")
    for i, point in enumerate(trajectory):
        axes[0].annotate(str(i), point, xytext=(5,5), textcoords="offset points")
    axes[0].scatter(2, -1, marker="*", s=100, color="#c96b49", label="new-task optimum")
    axes[0].set(xlabel="theta 1", ylabel="theta 2", title="Two actual SGD steps")
    axes[0].legend(fontsize=9)
    contribution = np.array([x["contribution"] for x in si["trace"]])
    base = np.zeros(2)
    for j, row in enumerate(contribution):
        axes[1].bar([0, 1], row, bottom=base, color=[colors[j]]*2, label=f"Step {j+1}")
        for i, value in enumerate(row):
            axes[1].text(i, base[i]+value/2, f"{value:g}", ha="center", va="center", color="white")
        base += row
    for i, value in enumerate(base):
        axes[1].text(i, value+.04, f"W={value:g}", ha="center", fontsize=10)
    axes[1].set(xticks=[0,1], xticklabels=["theta 1","theta 2"], ylabel="Accumulated -gradient x displacement",
                title="Who contributed to the descent?", ylim=(0,2.65))
    axes[1].legend(fontsize=9)
    fig.savefig(FIG/"si-two-parameters.png", dpi=170);plt.close(fig)

    geometry = results["response_geometry"]
    old = np.array(geometry["old"])
    rows = geometry["rows"]
    names = {"identity":"Unchanged", "swap":"Swap the two responses",
             "rotate90":"Rotate by 90 degrees", "translate":"Add (1, 1)"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    for ax, row in zip(axes.flat, rows):
        new = np.array(row["new"])
        ax.scatter(old[:,0], old[:,1], marker="o", s=120, facecolors="none",
                   edgecolors=colors[0], linewidths=2, label="Old response")
        ax.scatter(new[:,0], new[:,1], marker="x", s=65, color=colors[1], linewidths=2, label="New response")
        for i in range(2):
            if not np.allclose(old[i], new[i]):
                offset = .07 if i == 0 and row["case"]=="swap" else -.07 if row["case"]=="swap" else 0
                ax.annotate("", xy=new[i]+offset, xytext=old[i]+offset,
                            arrowprops={"arrowstyle":"->","color":".5","linewidth":1.1})
            ax.annotate(f"x{i+1}", new[i], xytext=(6,5), textcoords="offset points", fontsize=10)
        ax.axhline(0,color=".9",zorder=0);ax.axvline(0,color=".9",zorder=0)
        ax.set(xlabel="response coordinate 1", ylabel="response coordinate 2",
               title=names[row["case"]], xlim=(-1.7,5.8), ylim=(-.7,4.8))
        ax.set_aspect("equal")
    axes[0,0].legend(fontsize=9,loc="upper left")
    fig.savefig(FIG/"response-clouds.png", dpi=170);plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), constrained_layout=True)
    keys = ["mean_kl", "mean_abs_squared_norm_change", "mean_projected_cdf_squared_integral"]
    titles = ["Mean per-input KL(old || new)", "Mean absolute squared-norm change", "Four-direction CDF squared integral"]
    labels = ["Keep", "Swap", "Rotate", "Shift"]
    for ax, key, title in zip(axes, keys, titles):
        values = [max(0, row[key]) for row in rows]
        ax.bar(labels, values, color=["#919aab", "#25837f", "#c96b49", "#79689f"])
        top = max(values)
        for i,value in enumerate(values):
            ax.text(i,value+top*.025,f"{value:.4g}",ha="center",fontsize=10)
        ax.set(title=title, ylim=(0, top*1.19))
        ax.tick_params(axis="x",labelsize=10)
    fig.savefig(FIG/"preservation-observables.png", dpi=170);plt.close(fig)

    knots = np.array([1.,2.,3.,4.,5.,6.])
    grid = np.linspace(1,6,2001)
    f_old = (np.array([2.,4.])[:,None] <= grid).mean(0)
    f_new = (np.array([3.,5.])[:,None] <= grid).mean(0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].step(grid, f_old, where="post", color=colors[0], label="Old: [2, 4]")
    axes[0].step(grid, f_new, where="post", color=colors[1], label="Shifted: [3, 5]")
    axes[0].set(xlabel="Projection onto e1", ylabel="Empirical CDF", ylim=(-.06,1.08),
                title="Count the mass to the left")
    axes[0].legend(fontsize=9)
    squared = (f_old-f_new)**2
    axes[1].step(grid, squared, where="post", color="#485c85")
    axes[1].fill_between(grid, squared, step="post", color="#a6bbd1",alpha=.7)
    axes[1].text(2.5,.13,"1 x 0.25",ha="center")
    axes[1].text(4.5,.13,"1 x 0.25",ha="center")
    axes[1].set(xlabel="Projection onto e1", ylabel="Squared CDF difference",
                title="Integral = 0.25 + 0.25 = 0.5", ylim=(-.02,.32))
    fig.savefig(FIG/"cdf-shift-integral.png", dpi=170);plt.close(fig)
    return [(FIG/name).relative_to(ROOT).as_posix() for name in
            ["lambda-tradeoff.png", "si-two-parameters.png", "response-clouds.png",
             "preservation-observables.png", "cdf-shift-integral.png"]]

def run(make_figures=True):
    started = time.perf_counter()
    torch.set_num_threads(2)
    prior = old_workshop()
    notebook, namespace = prior.load_source()
    counterexamples = prior.source_counterexamples(namespace)
    budget = training_budget()
    tradeoff = lambda_tradeoff()
    si = si_two_parameters()
    geometry = response_geometry()
    result = {
        "lesson_id": "continual-learning-workshop",
        "video_id": "ITmtJoy2PfA",
        "source_notebook": "sources/code/ml2021-hw14.ipynb",
        "runtime": {"torch": torch.__version__, "numpy": np.__version__, "device": "cpu"},
        "training_budget": budget, "lambda_tradeoff": tradeoff, "si_two_parameters": si,
        "response_geometry": geometry, "source_counterexamples": counterexamples,
        "source_checks": prior.CHECKS,
        "new_checks": verify_new_results(budget, tradeoff, si, geometry),
        "source_saved_histories": prior.source_saved_histories(notebook),
        "existing_training_results": "experiments/output/continual-learning-workshop/checks.json",
    }
    if make_figures:
        result["figures"] = make_plots(result)
    result["elapsed_seconds"] = time.perf_counter()-started
    OUT.mkdir(parents=True, exist_ok=True)
    prior.save(OUT/"results.json", result)
    return result

if __name__ == "__main__":
    result = run()
    print(json.dumps({
        "status":"complete", "source_checks":len(result["source_checks"]),
        "source_checks_passed":all(x["passed"] for x in result["source_checks"]),
        "new_checks":result["new_checks"], "figures":result["figures"],
        "elapsed_seconds":result["elapsed_seconds"],
        "response_geometry":result["response_geometry"]["rows"],
        "si":result["si_two_parameters"], "lambda":result["lambda_tradeoff"]["rows"]
    }, ensure_ascii=False))
