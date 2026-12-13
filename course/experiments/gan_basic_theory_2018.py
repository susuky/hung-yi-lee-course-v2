"""Six small experiments for GAN Lecture 4 (2018): Basic Theory.

Run from the project root:
    python experiments/gan_basic_theory_2018.py

Each example uses specified distributions or representations. The script writes
the complete numerical results and six figures used by the illustrated lesson.
"""
from pathlib import Path
import json
import math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/gan-basic-theory-2018"
FIG = ROOT / "assets/figures/gan-basic-theory-2018"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_default_dtype(torch.float64)
plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 120})
BLUE, ORANGE, GREEN, RED = "#2455a4", "#c56c15", "#23836b", "#bb3b40"

def kl(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return float(np.sum(p * np.log(p / q)))

def entropy(p):
    p = np.asarray(p, float)
    return float(-np.sum(p * np.log(p)))

def js(p, q, alpha=0.5):
    p, q = np.asarray(p, float), np.asarray(q, float)
    mix = alpha * p + (1 - alpha) * q
    return alpha * kl(p, mix) + (1 - alpha) * kl(q, mix)

def d_star(p, q, alpha=0.5):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return alpha * p / (alpha * p + (1 - alpha) * q)

def value(p, q, d):
    return float(np.dot(p, np.log(d)) + np.dot(q, np.log1p(-d)))

def savefig(fig, name):
    fig.savefig(FIG / name, dpi=150, bbox_inches=None)
    plt.close(fig)

def mle_example():
    p = np.array([0.6, 0.3, 0.1])
    counts = np.array([5, 4, 1])
    empirical = counts / counts.sum()
    rows = []
    for name, q in [("population P", p), ("empirical frequencies", empirical),
                    ("uniform", np.full(3, 1 / 3))]:
        rows.append({"candidate": name, "q": q.tolist(),
                     "likelihood": float(np.prod(q ** counts)),
                     "total_nll": float(-np.dot(counts, np.log(q))),
                     "mean_nll": float(-np.dot(empirical, np.log(q))),
                     "empirical_kl": kl(empirical, q),
                     "population_kl": kl(p, q)})
    return {"population": p.tolist(), "counts": counts.tolist(), "n": 10,
            "empirical": empirical.tolist(),
            "empirical_entropy": entropy(empirical),
            "population_entropy": entropy(p), "candidates": rows}

def implicit_example():
    rng = np.random.default_rng(20261113)
    z = rng.uniform(-1, 1, 20000)
    x = z ** 2
    points = np.array([0, 0.01, 0.04, 0.25, 0.64, 1.0])
    edges = np.array([0, 0.04, 0.25, 0.64, 1.0])
    bins, _ = np.histogram(x, edges)
    rows = [{"x": float(t), "cdf": float(np.sqrt(t)),
             "empirical_cdf": float(np.mean(x <= t))}
            for t in points]
    intervals = [{"left": float(a), "right": float(b),
                  "probability": float(np.sqrt(b) - np.sqrt(a)),
                  "observed_count": int(n), "observed_fraction": float(n / len(x))}
                 for a, b, n in zip(edges[:-1], edges[1:], bins)]
    densities = [{"x": float(t), "density": float(1 / (2 * np.sqrt(t))),
                  "one_branch_contribution": float(1 / (4 * np.sqrt(t)))}
                 for t in [0.01, 0.04, 0.25, 0.64]]
    result = {"seed": 20261113, "n": len(x), "cdf": rows,
              "intervals": intervals, "densities": densities,
              "mean_exact": 1 / 3, "mean_sample": float(x.mean()),
              "median_exact": 0.25, "median_sample": float(np.median(x)),
              "one_branch_total_mass": 0.5}
    return result, z, x

def prior_example():
    p, q = np.array([0.6, 0.3, 0.1]), np.array([0.59, 0.4, 0.01])
    rows = []
    for alpha in [0.5, 0.75]:
        d = d_star(p, q, alpha)
        j = float(alpha * np.dot(p, np.log(d))
                  + (1 - alpha) * np.dot(q, np.log1p(-d)))
        hb = entropy([alpha, 1 - alpha])
        recovered = (1 - alpha) / alpha * d / (1 - d)
        rows.append({"alpha": alpha, "d_star": d.tolist(), "j_star": j,
                     "binary_entropy": hb, "weighted_js": js(p, q, alpha),
                     "minus_entropy_plus_js": -hb + js(p, q, alpha),
                     "recovered_density_ratio": recovered.tolist()})
    return {"p": p.tolist(), "q": q.tolist(), "ratio": (p / q).tolist(),
            "real_counts": [180, 90, 30], "fake_counts": [59, 40, 1],
            "priors": rows, "matched_alpha_075": {"d_star": 0.75,
            "source_accuracy": 0.75, "balanced_accuracy": 0.5,
            "pooled_bce": entropy([0.75, 0.25])}}

def finite_step_example():
    p = torch.tensor([0.5, 0.5])
    q0 = torch.tensor([0.4, 0.6])
    theta0 = float(torch.log(q0[0] / q0[1]))
    d0 = p / (p + q0)
    theta = torch.tensor(theta0, requires_grad=True)
    qa = theta.sigmoid()
    q = torch.stack([qa, 1 - qa])
    frozen = (p * d0.log() + q * torch.log1p(-d0)).sum()
    frozen.backward()
    gradient = float(theta.grad)
    analytic = 0.4 * 0.6 * math.log(22 / 27)
    exact_target_rate = theta0 / gradient
    equal_initial_js_rate = 2 * exact_target_rate
    rates = [0.0, 1.0, exact_target_rate, 10.0, 20.0]
    rows = []
    for rate in rates:
        t = theta0 - rate * gradient
        a = 1 / (1 + math.exp(-t))
        qn = np.array([a, 1 - a])
        pn, dn = p.numpy(), d0.numpy()
        fresh = d_star(pn, qn)
        frozen_v = value(pn, qn, dn)
        true_v = value(pn, qn, fresh)
        rows.append({"rate": rate, "theta": t, "q": qn.tolist(),
                     "old_d": dn.tolist(), "fresh_d": fresh.tolist(),
                     "frozen_value": frozen_v, "fresh_max_value": true_v,
                     "js": js(pn, qn), "envelope_gap": true_v - frozen_v})
    return {"p": p.tolist(), "q0": q0.tolist(), "theta0": theta0,
            "d0": d0.tolist(), "gradient_autograd": gradient,
            "gradient_closed_form": analytic,
            "rate_to_q_half": exact_target_rate,
            "rate_to_q_point6": equal_initial_js_rate, "steps": rows,
            "nonsmooth_max_example": {"left_derivative": -1,
                                     "right_derivative": 1,
                                     "function": "max(t,-t)=abs(t)"}}

def warmstart_example():
    p = torch.tensor([0.6, 0.3, 0.1])
    q_old = torch.tensor([0.1, 0.6, 0.3])
    q_new = torch.tensor([0.11, 0.59, 0.3])
    target = p / (p + q_new)
    branches = {}
    for name, initial in [("warm", (p / q_old).log()),
                          ("reset", torch.zeros(3))]:
        a = initial.clone().requires_grad_()
        rows = []
        for step in range(201):
            d = a.sigmoid()
            v = (p * torch.nn.functional.logsigmoid(a)
                 + q_new * torch.nn.functional.logsigmoid(-a)).sum()
            error = float((d - target).abs().max().detach())
            rows.append({"step": step, "logits": a.detach().tolist(),
                         "d": d.detach().tolist(),
                         "value": float(v.detach()), "max_d_error": error})
            if step < 200:
                v.backward()
                with torch.no_grad():
                    a.add_(a.grad)  # Gradient ascent; learning rate is 1.
                a.grad = None
        branches[name] = {"first_step_below_0001": next(
            (r["step"] for r in rows if r["max_d_error"] < 0.001), None),
            "trajectory": rows}
    return {"p": p.tolist(), "q_old": q_old.tolist(), "q_new": q_new.tolist(),
            "target_d": target.tolist(), "learning_rate": 1.0,
            "max_updates": 200, "criterion": "max_i abs(D_i-D*_i) < 0.001",
            "gradient_formula": "p-(p+q_new)*sigmoid(a)", "branches": branches}

def feature_example():
    x = np.array([-2.0, -1.0, 1.0, 2.0])
    labels = (x > 0).astype(int)
    rich = np.column_stack([np.maximum(x, 0), np.maximum(-x, 0)])
    collapsed = np.zeros_like(rich)
    rows = []
    for name, h in [("rich", rich), ("collapsed", collapsed)]:
        d = np.full(4, 0.5)
        probe = h @ np.array([1.0, -1.0])
        prediction = (probe >= 0).astype(int)
        bce = np.mean(np.logaddexp(0, probe) - labels * probe)
        rows.append({"representation": name, "h": h.tolist(),
                     "source_head_weights": [0, 0], "source_head_bias": 0,
                     "source_probabilities": d.tolist(),
                     "balanced_gan_value": float(2 * np.log(0.5)),
                     "pooled_source_bce": float(-np.log(0.5)),
                     "probe_weights": [1, -1], "probe_logits": probe.tolist(),
                     "probe_predictions": prediction.tolist(),
                     "probe_accuracy": float(np.mean(prediction == labels)),
                     "probe_bce": float(bce)})
    return {"x": x.tolist(), "task_labels": labels.tolist(),
            "construction": "specified representations and fixed probe; no feature training",
            "cases": rows}

def make_figures(r, z, x):
    m = r["mle"]; fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    idx = np.arange(3)
    ax[0].bar(idx - .18, m["population"], .36, color=BLUE, label="Population P")
    ax[0].bar(idx + .18, m["empirical"], .36, color=ORANGE, label="10 observations")
    ax[0].set(xticks=idx, xticklabels=["A", "B", "C"], ylim=(0, .72),
              ylabel="Probability / frequency", title="Five A, four B, one C")
    ax[0].legend()
    rows = m["candidates"]
    ax[1].bar(idx - .18, [v["empirical_kl"] for v in rows], .36,
              color=ORANGE, label="KL(empirical || Q)")
    ax[1].bar(idx + .18, [v["population_kl"] for v in rows], .36,
              color=BLUE, label="KL(population || Q)")
    ax[1].set(xticks=idx, xticklabels=["Q = P", "Q = counts/N", "Uniform"],
              ylabel="KL (nats)", title="The two minima use different P")
    ax[1].legend()
    fig.tight_layout(); savefig(fig, "01-finite-sample-mle.png")

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    zz = np.linspace(-1, 1, 401)
    ax[0].plot(zz, zz ** 2, color=BLUE, lw=2)
    ax[0].hlines(.25, -1, 1, color=ORANGE, linestyles="--")
    ax[0].scatter([-.5, .5], [.25, .25], color=ORANGE, s=55, zorder=3)
    ax[0].axvspan(-.5, .5, color=BLUE, alpha=.10, label="Inputs giving x <= 0.25")
    ax[0].set(xlabel="z ~ Uniform[-1, 1]", ylabel="G(z) = z^2",
              title="Two preimages: -sqrt(x), +sqrt(x)")
    xx = np.linspace(.002, 1, 600)
    ax[1].hist(x, bins=np.linspace(0, 1, 41), density=True,
               color=BLUE, alpha=.35, label="20,000 generated samples")
    ax[1].plot(xx, 1 / (2 * np.sqrt(xx)), color=ORANGE, lw=2, label="1 / (2 sqrt(x))")
    ax[1].set(xlabel="x", ylabel="Density", ylim=(0, 8),
              title="Compression of z creates high density near 0")
    ax[1].legend()
    fig.tight_layout(); savefig(fig, "02-implicit-square-law.png")

    pr = r["prior"]; fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].bar(idx - .18, pr["p"], .36, color=BLUE, label="Real P")
    ax[0].bar(idx + .18, pr["q"], .36, color=ORANGE, label="Fake Q")
    ax[0].set(xticks=idx, xticklabels=["A", "B", "C"], ylabel="Probability",
              title="C is rare, but fake C is rarer")
    ax[0].legend()
    for shift, row, color, lab in [
            (-.18, pr["priors"][0], GREEN, "Equal source prior"),
            (.18, pr["priors"][1], ORANGE, "3:1 real/fake prior")]:
        bars = ax[1].bar(idx + shift, row["d_star"], .36, color=color, label=lab)
        ax[1].bar_label(bars, fmt="%.3f", padding=3, fontsize=10)
    ax[1].set(xticks=idx, xticklabels=["A", "B", "C"], ylim=(0, 1.14),
              ylabel="Optimal D(x)", title="The source prior changes the score")
    ax[1].legend(loc="lower right")
    fig.tight_layout(); savefig(fig, "03-relative-score-and-prior.png")

    fs = r["finite_step"]; p = np.array(fs["p"]); d0 = np.array(fs["d0"])
    qa = np.linspace(.15, .85, 501)
    frozen, fresh = [], []
    for a in qa:
        q = np.array([a, 1 - a])
        frozen.append(value(p, q, d0))
        fresh.append(value(p, q, d_star(p, q)))
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].plot(qa, frozen, color=ORANGE, label="Old D held fixed")
    ax[0].plot(qa, fresh, color=BLUE, label="Fresh optimal D")
    ax[0].axvline(.5, color=GREEN, ls=":", label="P(A) = 0.5")
    for rate, color in [(0, "black"), (10, GREEN), (20, RED)]:
        row = next(v for v in fs["steps"] if v["rate"] == rate)
        ax[0].plot([row["q"][0]] * 2, [row["frozen_value"], row["fresh_max_value"]],
                   color=color, ls=":", lw=1.5)
        ax[0].scatter([row["q"][0]], [row["fresh_max_value"]], color=color, zorder=4)
        ax[0].annotate("eta=" + str(rate), (row["q"][0], row["fresh_max_value"]),
                       xytext=(5, 10), textcoords="offset points", color=color)
    ax[0].set(xlabel="Generated probability Q(A)", ylabel="GAN value V",
              title="Same tangent at Q(A)=0.4; different finite moves")
    ax[0].legend(loc="upper left", fontsize=10)
    steps = fs["steps"]
    xpos = np.arange(len(steps))
    ax[1].bar(xpos, [v["js"] for v in steps], color=[BLUE, BLUE, GREEN, GREEN, RED])
    ax[1].axhline(steps[0]["js"], color="black", ls=":", label="Initial JS")
    ax[1].set(xticks=xpos, xticklabels=["0", "1", "exact\nmatch", "10", "20"],
              xlabel="One generator step: learning rate", ylabel="JS(P,Q) (nats)",
              title="The larger step overshoots the target")
    ax[1].legend()
    fig.tight_layout(); savefig(fig, "04-finite-generator-step.png")

    wa = r["warmstart"]; fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for name, color in [("warm", GREEN), ("reset", ORANGE)]:
        rows = wa["branches"][name]["trajectory"]
        ax[0].semilogy([v["step"] for v in rows], [v["max_d_error"] for v in rows],
                       color=color, label=name)
        ax[1].plot([v["step"] for v in rows[:61]], [v["value"] for v in rows[:61]],
                   color=color, label=name)
    ax[0].axhline(.001, color="black", ls=":", label="0.001 criterion")
    ax[0].set(xlabel="Discriminator updates", ylabel="max |D - new D*|",
              title="Same exact-expectation objective; two starting points")
    ax[0].legend()
    ax[1].axhline(value(np.array(wa["p"]), np.array(wa["q_new"]),
                       np.array(wa["target_d"])), color=BLUE, ls=":", label="Optimal value")
    ax[1].set(xlabel="Discriminator updates", ylabel="V(P,Q_new,D)",
              title="Ascent continues from the previous solution")
    ax[1].legend()
    fig.tight_layout(); savefig(fig, "05-warmstart-critic.png")

    fe = r["features"]; fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    colors = [BLUE, BLUE, ORANGE, ORANGE]
    h = np.array(fe["cases"][0]["h"])
    ax[0].scatter(h[:, 0], h[:, 1], c=colors, s=95)
    for t, point in zip(fe["x"], h):
        ax[0].annotate("x=" + str(int(t)), point, xytext=(7, 7), textcoords="offset points")
    ax[0].plot([0, 2.3], [0, 2.3], "--", color=GREEN, label="Probe: h1 - h2 = 0")
    ax[0].set(xlim=(-.2, 2.6), ylim=(-.2, 2.6), xlabel="h1 = ReLU(x)",
              ylabel="h2 = ReLU(-x)", title="Rich features: sign probe is 100%")
    ax[0].legend(loc="upper right", fontsize=10)
    ax[1].scatter([0, 0], [0, 0], s=[260, 100], c=[BLUE, ORANGE], alpha=.75)
    ax[1].annotate("All four x share (0,0)", (0, 0), xytext=(15, 20),
                   textcoords="offset points")
    ax[1].set(xlim=(-.6, 2.0), ylim=(-.6, 2.0), xlabel="h1", ylabel="h2",
              title="Collapsed features: best constant accuracy is 50%")
    fig.suptitle("Both source heads output D(x)=0.5 with zero weights", y=1.0)
    fig.tight_layout(); savefig(fig, "06-flat-head-and-features.png")

def run():
    implicit, z, x = implicit_example()
    result = {"source_video": "DMA4MrNieWo", "seed": 20261113,
              "runtime": "CPU; float64; exact expectations unless explicitly sampled",
              "mle": mle_example(), "implicit": implicit,
              "prior": prior_example(), "finite_step": finite_step_example(),
              "warmstart": warmstart_example(), "features": feature_example()}
    (OUT / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    make_figures(result, z, x)
    print("MLE:", [(v["candidate"], v["total_nll"]) for v in result["mle"]["candidates"]])
    print("Finite step:", [(v["rate"], v["q"][0], v["js"])
                            for v in result["finite_step"]["steps"]])
    print("Warmstart:", {k: v["first_step_below_0001"]
                         for k, v in result["warmstart"]["branches"].items()})
    print("Features:", [(v["representation"], v["probe_accuracy"])
                         for v in result["features"]["cases"]])
    print("Saved results and 6 figures.")
    return result

if __name__ == "__main__":
    run()
