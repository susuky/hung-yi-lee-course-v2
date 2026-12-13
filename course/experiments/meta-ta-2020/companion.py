"""2020 More about Meta Learning：可手算的五組例子。
Run: python companion.py
Requires: torch, numpy, matplotlib. Outputs are saved beside this file.
"""
from pathlib import Path
import json
import math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)
OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

def scalar_maml(alpha, steps):
    # Support and query use deliberately different quadratic centers.
    theta = torch.tensor(1.0, requires_grad=True)
    adapted = theta
    losses = []
    for _ in range(steps):
        support = 0.5 * 4.0 * (adapted - 3.0).square()
        grad = torch.autograd.grad(support, adapted, create_graph=True)[0]
        adapted = adapted - alpha * grad
        losses.append(0.5 * (adapted - 2.0).square())
    full = torch.autograd.grad(losses[-1], theta, retain_graph=True)[0]
    msl = torch.autograd.grad(torch.stack(losses).mean(), theta)[0]
    factor = (1 - 4 * alpha) ** steps
    expected_phi = 3 + factor * (1 - 3)
    expected_gradient = factor * (expected_phi - 2)
    assert math.isclose(adapted.item(), expected_phi, abs_tol=1e-12)
    assert math.isclose(full.item(), expected_gradient, abs_tol=1e-12)
    eps = 1e-6
    objective = lambda start: 0.5 * (3 + factor * (start - 3) - 2) ** 2
    finite_difference = (objective(1 + eps) - objective(1 - eps)) / (2 * eps)
    assert math.isclose(full.item(), finite_difference, abs_tol=1e-8)
    return {
        "alpha": alpha, "steps": steps, "adapted": adapted.item(),
        "query_loss": losses[-1].item(), "query_losses_by_step": [l.item() for l in losses],
        "jacobian": factor, "full_meta_gradient": full.item(),
        "first_order_meta_gradient": adapted.item() - 2,
        "equal_weight_multistep_gradient": msl.item(),
        "finite_difference": finite_difference,
    }

def meta_sgd():
    theta = torch.tensor([1.0, -1.0], requires_grad=True)
    alpha = torch.tensor([0.1, 0.5], requires_grad=True)
    target_support = torch.tensor([3.0, 1.0])
    curvature = torch.tensor([4.0, 1.0])
    support = (0.5 * curvature * (theta - target_support).square()).sum()
    g = torch.autograd.grad(support, theta, create_graph=True)[0]
    adapted = theta - alpha * g
    query = 0.5 * (adapted - torch.tensor([2.0, 0.5])).square().sum()
    dtheta, dalpha = torch.autograd.grad(query, (theta, alpha))
    assert torch.allclose(dtheta, torch.tensor([-0.12, -0.25]))
    assert torch.allclose(dalpha, torch.tensor([-1.6, -1.0]))
    return {"theta": theta.tolist(), "alpha": alpha.tolist(), "support_gradient": g.tolist(),
            "adapted": adapted.tolist(), "query_loss": query.item(),
            "meta_gradient_theta": dtheta.tolist(), "meta_gradient_alpha": dalpha.tolist()}

def implicit_maml(lam):
    # The exact stationary solution makes the implicit derivative directly checkable.
    a, b, c = 4.0, 3.0, 2.0
    theta = torch.tensor(1.0, requires_grad=True)
    phi = (a * b + lam * theta) / (a + lam)
    query = 0.5 * (phi - c).square()
    exact = torch.autograd.grad(query, theta)[0].item()
    jacobian = lam / (a + lam)
    implicit = jacobian * (phi.item() - c)
    stationarity = a * (phi.item() - b) + lam * (phi.item() - theta.item())
    assert abs(stationarity) < 1e-10
    assert math.isclose(implicit, exact, abs_tol=1e-12)
    return {"lambda": lam, "adapted": phi.item(), "jacobian": jacobian,
            "query_gradient": phi.item() - c, "implicit_meta_gradient": implicit,
            "autograd_meta_gradient": exact, "stationarity_residual": stationarity}

def ridge_feature_gradient():
    # A one-parameter feature extractor replaces a CNN to keep the entire example visible.
    # h_omega(x1,x2) = (x1, omega*x2).
    omega = torch.tensor(2.0, requires_grad=True)
    raw_support = torch.eye(2)
    labels = torch.eye(2)
    raw_query = torch.tensor([[1.0, 0.25]])
    scale = torch.stack([torch.ones_like(omega), omega])
    X = raw_support * scale
    Q = raw_query * scale
    lam = 1.0
    W = torch.linalg.solve(X.T @ X + lam * torch.eye(2), X.T @ labels)
    W_dual = X.T @ torch.linalg.solve(X @ X.T + lam * torch.eye(2), labels)
    assert torch.allclose(W, W_dual, atol=1e-12)
    logits = Q @ W
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0]))
    full_grad = torch.autograd.grad(loss, omega, retain_graph=True)[0]
    detached_loss = torch.nn.functional.cross_entropy(Q @ W.detach(), torch.tensor([0]))
    detached_grad = torch.autograd.grad(detached_loss, omega)[0]
    # Hand calculation: class-1 logit = .25*omega^2/(omega^2+1).
    p1 = logits.softmax(-1)[0, 1].item()
    expected = p1 * 0.5 * omega.item() / (omega.item() ** 2 + 1) ** 2
    assert math.isclose(full_grad.item(), expected, abs_tol=1e-12)
    eps = 1e-5
    def objective(w):
        score1 = 0.25 * w * w / (w * w + 1)
        return math.log(math.exp(0.5) + math.exp(score1)) - 0.5
    fd = (objective(2+eps)-objective(2-eps))/(2*eps)
    assert math.isclose(fd, full_grad.item(), abs_tol=1e-9)
    return {"omega": omega.item(), "support_features": X.tolist(),
            "query_features": Q.tolist(), "ridge_weights": W.tolist(),
            "logits": logits.tolist(), "probabilities": logits.softmax(-1).tolist(),
            "query_cross_entropy": loss.item(), "full_feature_gradient": full_grad.item(),
            "detached_solver_gradient": detached_grad.item(), "finite_difference": fd}

def prototypes_and_hypotheses():
    support = {"A": np.array([[-3., 0.], [3., 0.]]),
               "B": np.array([[0., 2.], [0., 4.]])}
    query = np.array([3., 2.])
    centers = {k: v.mean(axis=0) for k, v in support.items()}
    prototype_distance = {k: float(((v-query)**2).sum()) for k, v in centers.items()}
    closest_distance = {k: float(((v-query)**2).sum(axis=1).min()) for k, v in support.items()}
    fig, ax = plt.subplots(figsize=(6.5, 4.7), constrained_layout=True)
    colors = {"A": "#2f6eb5", "B": "#dc6b2f"}
    for name, points in support.items():
        ax.scatter(*points.T, c=colors[name], s=90, label=f"Class {name}: supports")
        ax.scatter(*centers[name], c=colors[name], marker="X", s=180, edgecolor="black", label=f"{name}: one prototype")
    ax.scatter(*query, c="black", marker="*", s=220, label="Query (3,2)")
    ax.set(xlabel="Feature 1", ylabel="Feature 2", title="One center can hide two modes")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(fontsize=8)
    fig.savefig(OUT / "prototype-modes.png", dpi=170)
    plt.close(fig)
    # Hand-chosen hypothesis space, not an implementation of PLATIPUS.
    hypotheses = ["smiling", "wearing_hat", "young"]
    queries = [[1, 1, 0], [0, 0, 1]]
    prior = np.ones(3)/3
    support_attributes = np.array([[1,1,1],[0,0,0]])
    support_labels = np.array([1,0])
    consistent = np.all(support_attributes == support_labels[:,None], axis=0)
    posterior_before = prior * consistent
    posterior_before /= posterior_before.sum()
    def update_posterior(attributes, label):
        weights = posterior_before * (np.asarray(attributes) == label)
        return (weights / weights.sum()).tolist()
    bayes = {"hypotheses": hypotheses, "support": [[1,1,1,1],[0,0,0,0]],
             "posterior": posterior_before.tolist(), "queries": queries,
             "positive_probabilities": [float(posterior_before @ q) for q in queries],
             "posterior_after_110_positive": update_posterior([1,1,0],1),
             "posterior_after_110_negative": update_posterior([1,1,0],0)}
    return {"prototypes": {k: v.tolist() for k,v in centers.items()},
            "query": query.tolist(), "squared_distance_one_prototype": prototype_distance,
            "squared_distance_nearest_support": closest_distance,
            "one_prototype_prediction": min(prototype_distance,key=prototype_distance.get),
            "two_centers_per_class_prediction": min(closest_distance,key=closest_distance.get),
            "bayesian_three_hypotheses": bayes}

def gradient_figure():
    alphas = np.linspace(0, .48, 161)
    factor = 1 - 4*alphas
    phi = 3 - 2*factor
    full = factor*(phi-2)
    first_order = phi-2
    lambdas = np.geomspace(.05,1000,161)
    implicit_phi = (12+lambdas)/(4+lambdas)
    fig, axes = plt.subplots(1,2,figsize=(11.2,4.2),constrained_layout=True)
    axes[0].plot(alphas,full,label="Full MAML")
    axes[0].plot(alphas,first_order,label="First-order approximation",ls="--")
    axes[0].axhline(0,c="gray",lw=.7)
    axes[0].set(xlabel="Inner learning rate alpha",ylabel="Outer gradient",
                title="One support update, same query loss")
    axes[0].legend()
    axes[1].semilogx(lambdas,implicit_phi,label="Adapted parameter phi")
    axes[1].axhline(1,c="gray",ls="--",label="Meta parameter theta = 1")
    axes[1].axhline(3,c="gray",ls=":",label="Support optimum = 3")
    axes[1].set(xlabel="Proximal strength lambda",ylabel="Parameter value",
                title="iMAML: stronger anchor, less adaptation")
    axes[1].legend()
    fig.savefig(OUT/"gradients-and-anchor.png",dpi=170)
    plt.close(fig)

def main():
    result = {"description": "Self-contained illustrative calculations accompanying the 2020 TA videos",
              "maml": [scalar_maml(a,k) for a,k in [(.1,1),(.1,2),(.1,3),(.1,5),(.4,1)]],
              "meta_sgd":meta_sgd(), "imaml":[implicit_maml(lam) for lam in [.1,2,20,1000]],
              "ridge":ridge_feature_gradient(), "metric_and_bayesian":prototypes_and_hypotheses()}
    gradient_figure()
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__ == "__main__":
    main()
