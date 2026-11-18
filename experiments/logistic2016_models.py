"""Recompute the 2016 logistic-regression lecture examples.

Run from the project root:
    python experiments/logistic2016_models.py

Dependencies: numpy, matplotlib.
All extra variants are author-created teaching examples:
a duplicated feature, a finite separator and gradient-descent trajectory,
prior changes with fixed class-conditionals, a three-class Gaussian example,
and explicit weights for the lecture's XOR representation.
"""
from pathlib import Path
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/logistic2016-models"
FIG = ROOT / "assets/figures/logistic2016-models"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

def sigmoid(z):
    z = np.asarray(z, dtype=float)
    return np.exp(-np.logaddexp(0.0, -z))

def mean_bce_from_logits(z, y):
    z, y = np.asarray(z), np.asarray(y)
    return float(np.mean(np.logaddexp(0.0, z) - y * z))

def bernoulli_fit(x, y):
    classes = [0, 1]
    return {
        c: {"prior": float(np.mean(y == c)),
            "feature_probabilities": x[y == c].mean(axis=0)}
        for c in classes
    }

def bernoulli_posterior(model, query):
    query = np.asarray(query)
    scores = np.array([
        model[c]["prior"] * np.prod(
            np.where(query == 1, model[c]["feature_probabilities"],
                     1.0 - model[c]["feature_probabilities"]))
        for c in [0, 1]
    ])
    return float(scores[1] / scores.sum()), scores

def fit_logistic(x, y, steps=20000, learning_rate=0.5):
    w = np.zeros(x.shape[1])
    b = 0.0
    checkpoints = {0, 1, 10, 100, 1000, 5000, steps}
    history = []
    for step in range(steps + 1):
        z = x @ w + b
        p = sigmoid(z)
        if step in checkpoints:
            history.append({
                "step": step, "w": w.tolist(), "b": float(b),
                "mean_bce": mean_bce_from_logits(z, y),
                "training_accuracy": float(np.mean((p >= 0.5) == y)),
                "positive_probability": float(p[0]),
                "parameter_l2": float(np.linalg.norm(np.r_[w, b])),
            })
        if step == steps:
            break
        residual = p - y
        w -= learning_rate * (x.T @ residual / len(y))
        b -= learning_rate * residual.mean()
    return w, b, history

# The 13 observations shown in the lecture; C1 is encoded as y=1.
unique = np.array([[1., 1.], [1., 0.], [0., 1.], [0., 0.]])
counts = np.array([1, 4, 4, 4])
unique_y = np.array([1., 0., 0., 0.])
x13 = np.repeat(unique, counts, axis=0)
y13 = np.repeat(unique_y, counts)
nb = bernoulli_fit(x13, y13)
nb_probability, nb_scores = bernoulli_posterior(nb, [1, 1])
negative = x13[y13 == 0]
order = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
empirical_joint = np.array([
    np.mean(np.all(negative == point, axis=1)) for point in order
])
negative_marginals = nb[0]["feature_probabilities"]
factorized_joint = np.array([
    np.prod(np.where(point == 1, negative_marginals, 1 - negative_marginals))
    for point in order
])
duplicated_x = np.column_stack([x13, x13[:, 0]])
dup_probability, dup_scores = bernoulli_posterior(
    bernoulli_fit(duplicated_x, y13), [1, 1, 1]
)

separator_w = np.array([2., 2.])
separator_b = -3.
separator_logits = unique @ separator_w + separator_b
separator_probabilities = sigmoid(separator_logits)
scale_rows = []
for a in [1., 2., 5., 10., 20.]:
    z = a * (x13 @ separator_w + separator_b)
    scale_rows.append({
        "scale": a,
        "positive_probability": float(sigmoid(a)),
        "mean_bce": mean_bce_from_logits(z, y13),
        "closed_form_mean_bce": float(
            (9 * np.logaddexp(0.0, -a) + 4 * np.logaddexp(0.0, -3*a)) / 13
        ),
        "training_accuracy": float(np.mean((z >= 0) == y13)),
        "parameter_l2": float(np.linalg.norm(np.r_[a*separator_w, a*separator_b])),
    })
gd_w, gd_b, gd_history = fit_logistic(x13, y13)
gd_probability = sigmoid(unique @ gd_w + gd_b)

prior_rows = []
for prior in [1/13, 0.02, 0.10, 0.5]:
    scores = np.array([(1-prior)/9, prior])
    posterior = float(scores[1] / scores.sum())
    prior_rows.append({
        "positive_prior": prior, "positive_posterior_at_11": posterior,
        "prior_log_odds_shift_from_1_over_13": math.log(prior/(1-prior)) - math.log(1/12),
    })

# Shared-variance Gaussian class conditionals, three classes.
means = np.array([0., 1., 2.])
variance = 1.0
query = 1.0
density = np.exp(-0.5 * (query - means)**2 / variance) / math.sqrt(2*math.pi*variance)
multiclass_rows = []
for priors in [np.array([1/3, 1/3, 1/3]), np.array([0.2, 0.3, 0.5])]:
    joint_scores = priors * density
    posterior_bayes = joint_scores / joint_scores.sum()
    linear_scores = query*means/variance - 0.5*means**2/variance + np.log(priors)
    exp_scores = np.exp(linear_scores - linear_scores.max())
    posterior_softmax = exp_scores / exp_scores.sum()
    multiclass_rows.append({
        "priors": priors.tolist(), "density_at_x1": density.tolist(),
        "linear_scores": linear_scores.tolist(), "joint_scores": joint_scores.tolist(),
        "posterior_bayes": posterior_bayes.tolist(),
        "posterior_softmax": posterior_softmax.tolist(),
        "predicted_class_one_based": int(posterior_bayes.argmax()) + 1,
    })

# XOR, in the source's order (00, 01, 10, 11).
xor_x = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
xor_y = np.array([0., 1., 1., 0.])
distances = np.column_stack([
    np.linalg.norm(xor_x, axis=1),
    np.linalg.norm(xor_x - 1, axis=1),
])
squared_distances = np.column_stack([
    (xor_x**2).sum(axis=1), ((xor_x-1)**2).sum(axis=1)
])
distance_threshold = 1.7
distance_prediction = (distances.sum(axis=1) > distance_threshold).astype(int)

# Columns of W1 define the two hidden units.
# These are explicit constructed weights, matching the source's rounded values.
W1 = np.array([[-2., 2.], [2., -2.]])
b1 = np.array([-1., -1.])
w2 = np.array([10., 10.])
b2 = -6.5
hidden = sigmoid(xor_x @ W1 + b1)
xor_logits = hidden @ w2 + b2
xor_probabilities = sigmoid(xor_logits)
xor_loss_before = mean_bce_from_logits(xor_logits, xor_y)

# One simultaneous gradient step on all 9 parameters.
dz = (xor_probabilities - xor_y) / len(xor_y)
grad_w2 = hidden.T @ dz
grad_b2 = float(dz.sum())
dh_input = dz[:, None] * w2[None, :] * hidden * (1-hidden)
grad_W1 = xor_x.T @ dh_input
grad_b1 = dh_input.sum(axis=0)
eta = 0.1
W1_after = W1 - eta*grad_W1
b1_after = b1 - eta*grad_b1
w2_after = w2 - eta*grad_w2
b2_after = b2 - eta*grad_b2
hidden_after = sigmoid(xor_x @ W1_after + b1_after)
xor_logits_after = hidden_after @ w2_after + b2_after
xor_loss_after = mean_bce_from_logits(xor_logits_after, xor_y)

results = {
    "description": "2016 Logistic Regression source examples and labelled author-created variants",
    "runtime": {"numpy": np.__version__, "dtype": "float64", "device": "CPU"},
    "naive_bayes": {
        "unique_x": unique.tolist(), "counts": counts.tolist(),
        "unique_y": unique_y.astype(int).tolist(), "sample_count": len(y13),
        "positive_prior": nb[1]["prior"], "negative_prior": nb[0]["prior"],
        "positive_feature_probabilities": nb[1]["feature_probabilities"].tolist(),
        "negative_feature_probabilities": nb[0]["feature_probabilities"].tolist(),
        "query_11_scores_class0_class1": nb_scores.tolist(),
        "positive_posterior_at_11": nb_probability,
        "negative_joint_order": order.astype(int).tolist(),
        "negative_empirical_joint": empirical_joint.tolist(),
        "negative_factorized_joint": factorized_joint.tolist(),
        "negative_empirical_covariance": np.cov(negative.T, bias=True).tolist(),
        "negative_empirical_correlation": float(np.corrcoef(negative.T)[0, 1]),
        "duplicated_feature_scores_class0_class1": dup_scores.tolist(),
        "duplicated_feature_positive_posterior": dup_probability,
    },
    "separator": {
        "w": separator_w.tolist(), "b": separator_b,
        "unique_logits": separator_logits.tolist(),
        "unique_probabilities": separator_probabilities.tolist(),
        "predictions": (separator_probabilities >= 0.5).astype(int).tolist(),
        "scale_rows": scale_rows,
    },
    "gradient_descent": {
        "initial_w": [0., 0.], "initial_b": 0., "learning_rate": 0.5,
        "steps": 20000, "objective": "mean BCE from logits, no regularizer",
        "history": gd_history, "final_unique_probabilities": gd_probability.tolist(),
        "final_predictions": (gd_probability >= 0.5).astype(int).tolist(),
    },
    "fixed_class_conditional_prior_change": prior_rows,
    "multiclass_shared_gaussian": {
        "query": query, "means": means.tolist(), "common_variance": variance,
        "rows": multiclass_rows,
    },
    "xor": {
        "x": xor_x.astype(int).tolist(), "y": xor_y.astype(int).tolist(),
        "euclidean_distances": distances.tolist(),
        "euclidean_sum": distances.sum(axis=1).tolist(),
        "distance_sum_threshold": distance_threshold,
        "distance_predictions": distance_prediction.tolist(),
        "squared_distances": squared_distances.tolist(),
        "squared_distance_sum": squared_distances.sum(axis=1).tolist(),
        "constructed_network": {
            "W1": W1.tolist(), "b1": b1.tolist(), "w2": w2.tolist(), "b2": b2,
            "parameter_count": 9, "hidden": hidden.tolist(),
            "logits": xor_logits.tolist(), "probabilities": xor_probabilities.tolist(),
            "predictions": (xor_probabilities >= 0.5).astype(int).tolist(),
            "mean_bce": xor_loss_before,
        },
        "one_gradient_step": {
            "learning_rate": eta, "grad_W1": grad_W1.tolist(), "grad_b1": grad_b1.tolist(),
            "grad_w2": grad_w2.tolist(), "grad_b2": grad_b2,
            "W1_after": W1_after.tolist(), "b1_after": b1_after.tolist(),
            "w2_after": w2_after.tolist(), "b2_after": b2_after,
            "hidden_after": hidden_after.tolist(),
            "probabilities_after": sigmoid(xor_logits_after).tolist(),
            "mean_bce_after": xor_loss_after,
        },
    },
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white",
})
red, blue, teal = "#c6463d", "#356bb2", "#19826e"

fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.7), constrained_layout=True)
ax = axes[0]
ax.scatter(unique[1:, 0], unique[1:, 1], s=170, c=blue, label="C2: y=0", zorder=3)
ax.scatter(unique[0, 0], unique[0, 1], s=170, c=red, marker="s", label="C1: y=1", zorder=3)
for point, count in zip(unique, counts):
    ax.annotate(f"n={count}", point, xytext=(8, 10), textcoords="offset points", fontsize=12)
grid = np.linspace(-.2, 1.2, 250)
ax.plot(grid, 1.5-grid, color=teal, lw=2, label=r"$2x_1+2x_2-3=0$")
ax.set(xlim=(-.2, 1.3), ylim=(-.2, 1.3), xlabel=r"$x_1$", ylabel=r"$x_2$",
       title="13 observations and a finite separator")
ax.set_aspect("equal")
ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.17), ncol=3)
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax = axes[1]
positions = np.arange(4)
ax.bar(positions-.19, empirical_joint, width=.36, color=blue, label="C2 empirical joint")
ax.bar(positions+.19, factorized_joint, width=.36, color=teal, label="C2 Naive Bayes product")
for idx, (actual, product) in enumerate(zip(empirical_joint, factorized_joint)):
    ax.text(idx-.19, actual+.012, f"{actual:.3f}", ha="center", fontsize=10)
    ax.text(idx+.19, product+.012, f"{product:.3f}", ha="center", fontsize=10)
ax.set_xticks(positions, ["(0,0)", "(0,1)", "(1,0)", "(1,1)"])
ax.set(ylim=(0, .57), ylabel="Conditional probability given C2",
       title="C2: empirical joint and Naive Bayes")
ax.legend(loc="upper right", fontsize=10)
fig.savefig(FIG / "01-thirteen-points.png", dpi=160)
plt.close(fig)

a_values = np.linspace(0.1, 12, 160)
loss_values = (9*np.logaddexp(0, -a_values) + 4*np.logaddexp(0, -3*a_values))/13
fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7), constrained_layout=True)
axes[0].plot(a_values, loss_values, color=teal, lw=2.5)
axes[0].set_yscale("log")
axes[0].set(xlabel=r"Scale $a$ in $(w,b)=a(2,2,-3)$",
            ylabel="Mean BCE (log scale)", title="Same 13/13 predictions, decreasing loss")
axes[0].grid(alpha=.2)
steps = np.array([r["step"] for r in gd_history])
losses = np.array([r["mean_bce"] for r in gd_history])
axes[1].plot(steps, losses, "o-", color=blue, lw=2)
axes[1].set_xscale("symlog", linthresh=1)
axes[1].set_yscale("log")
axes[1].set(xlabel="Gradient-descent step", ylabel="Mean BCE (log scale)",
            title="Direct conditional training from zero")
axes[1].grid(alpha=.2)
fig.savefig(FIG / "02-separable-likelihood.png", dpi=160)
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(11.5, 10), constrained_layout=True)
def point(ax, coordinate, label, cls, offset=(8, 9)):
    ax.scatter(*coordinate, s=130, c=red if cls else blue,
               marker="s" if cls else "o", edgecolor="white", linewidth=1.2, zorder=4)
    ax.annotate(label, coordinate, xytext=offset, textcoords="offset points", fontsize=11)
ax = axes[0, 0]
for xy, target in zip(xor_x, xor_y):
    point(ax, xy, f"({int(xy[0])}, {int(xy[1])})", target)
ax.set(xlim=(-.2, 1.35), ylim=(-.2, 1.3), xlabel=r"$x_1$", ylabel=r"$x_2$",
       title="Original XOR: opposite corners share a label")
ax.set_xticks([0,1]); ax.set_yticks([0,1]); ax.set_aspect("equal")
ax = axes[0, 1]
point(ax, distances[0], "00", 0)
point(ax, distances[3], "11", 0)
point(ax, distances[1], "01 and 10", 1)
g = np.linspace(-.1, 1.75, 200)
ax.plot(g, 1.7-g, color=teal, lw=2, label=r"$r_1+r_2=1.7$")
ax.set(xlim=(-.15, 1.8), ylim=(-.15, 1.8), xlabel=r"$r_1$: distance to 00",
       ylabel=r"$r_2$: distance to 11", title="Euclidean distances: a line separates")
ax.legend(loc="upper right", fontsize=10); ax.set_aspect("equal")
ax = axes[1, 0]
point(ax, squared_distances[0], "00", 0)
point(ax, squared_distances[3], "11", 0)
point(ax, squared_distances[1], "01 and 10", 1)
ax.plot([0,2],[2,0], "--", color="#777777", lw=1.5, zorder=1)
ax.set(xlim=(-.2, 2.4), ylim=(-.2, 2.4), xlabel=r"$r_1^2$", ylabel=r"$r_2^2$",
       title="Squared distances: red is the midpoint")
ax.set_aspect("equal")
ax = axes[1, 1]
point(ax, hidden[0], "00 and 11", 0, (-62, -23))
point(ax, hidden[1], "01", 1)
point(ax, hidden[2], "10", 1)
g = np.linspace(-.04, .85, 200)
ax.plot(g, .65-g, color=teal, lw=2, label=r"$h_1+h_2=0.65$")
ax.set(xlim=(-.04, .88), ylim=(-.04, .88), xlabel=r"$h_1$", ylabel=r"$h_2$",
       title="Two constructed sigmoid features")
ax.legend(loc="upper right", fontsize=10); ax.set_aspect("equal")
fig.savefig(FIG / "03-xor-representations.png", dpi=160)
plt.close(fig)

results["figures"] = [
    "assets/figures/logistic2016-models/01-thirteen-points.png",
    "assets/figures/logistic2016-models/02-separable-likelihood.png",
    "assets/figures/logistic2016-models/03-xor-representations.png",
]
(OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
print(json.dumps(results, ensure_ascii=False, indent=2))
