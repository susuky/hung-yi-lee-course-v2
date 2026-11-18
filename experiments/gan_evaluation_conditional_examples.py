"""Small, deterministic examples for the GAN evaluation and conditional-generation lesson.

Run: .venv/Scripts/python.exe experiments/gan_evaluation_conditional_examples.py
The feature maps and classifiers below are deliberately tiny teaching examples.
No image model or Inception network is downloaded.
"""
from pathlib import Path
import json
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/gan-evaluation-conditional"
FIG = ROOT / "assets/diagrams/gan-evaluation-conditional"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)


def entropy(p):
    p = np.asarray(p, dtype=float)
    q = p[p > 0]
    return float(-(q * np.log(q)).sum())


def inception_score(probabilities):
    p = np.asarray(probabilities, dtype=float)
    marginal = p.mean(axis=0)
    log_score = entropy(marginal) - np.mean([entropy(row) for row in p])
    return {"marginal": marginal.tolist(), "log_score": float(log_score),
            "score": float(np.exp(log_score))}


def fid_1d(real, generated):
    real, generated = np.asarray(real), np.asarray(generated)
    return float((real.mean() - generated.mean()) ** 2
                 + (real.std(ddof=1) - generated.std(ddof=1)) ** 2)


def diagonal_gaussian_terms(mu_r, variances_r, mu_g, variances_g):
    mean_term = float(np.sum((np.asarray(mu_r)-np.asarray(mu_g))**2))
    spread_term = float(np.sum((np.sqrt(variances_r)-np.sqrt(variances_g))**2))
    return {"mean_term": mean_term, "spread_term": spread_term,
            "fid": mean_term+spread_term}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def train_conditional(steps=3000):
    # Every condition uses exactly the same 65 z values. The distributions of
    # 2*c+z and -2*c+z are therefore identical after discarding c.
    c = np.repeat([-1., 1.], 65)
    z = np.tile(np.linspace(-.5, .5, 65), 2)
    real = 2 * c + z
    a, w, b = -2., 0., 0.
    history = []
    checkpoints = {0, 1, 10, 50, 100, 200, 500, 1000, 2000, 3000}
    for step in range(steps + 1):
        generated = a * c + z
        row = {
            "step": step, "a": float(a), "w": float(w), "b": float(b),
            "global_fid": fid_1d(real, generated),
            "mean_conditional_fid": float(np.mean([
                fid_1d(real[c == k], generated[c == k]) for k in [-1., 1.]])),
            "condition_accuracy": float(np.mean(np.sign(generated) == c)),
        }
        history.append(row)
        if step == steps:
            break
        # D: real (c,y) -> 1; generated (c,G(c,z)) -> 0.
        for _ in range(3):
            dr = sigmoid(w * c * real + b)
            df = sigmoid(w * c * (a * c + z) + b)
            grad_w = np.mean((dr - 1) * c * real + df * c * (a * c + z))
            grad_b = np.mean(dr - 1 + df)
            w -= .05 * grad_w
            b -= .05 * grad_b
        # G: non-saturating loss -mean(log(D(c,G(c,z)))).
        df = sigmoid(w * c * (a * c + z) + b)
        grad_a = w * np.mean(df - 1)
        a -= .03 * grad_a

    # Ablation: D(y)=sigmoid(u*y+v*y^2+b), with the same balanced batch.
    # The matching marginal distributions give zero expected D gradient.
    a_u = -2.
    weights = np.zeros(3)
    for _ in range(steps):
        for _ in range(3):
            generated_u = a_u * c + z
            real_features = np.column_stack([real, real ** 2, np.ones_like(real)])
            fake_features = np.column_stack(
                [generated_u, generated_u ** 2, np.ones_like(generated_u)])
            dr = sigmoid(real_features @ weights)
            df = sigmoid(fake_features @ weights)
            grad = np.mean((dr - 1)[:, None] * real_features
                           + df[:, None] * fake_features, axis=0)
            weights -= .05 * grad
        generated_u = a_u * c + z
        df = sigmoid(np.column_stack(
            [generated_u, generated_u ** 2, np.ones_like(generated_u)]) @ weights)
        grad_a = np.mean((df - 1) * (weights[0] + 2 * weights[1] * generated_u) * c)
        a_u -= .03 * grad_a

    return {
        "setup": {"feature": "phi(y)=y", "classes": [-1, 1],
                  "z_count_per_class": 65, "z_range": [-.5, .5],
                  "real": "y=2*c+z", "generator": "G(c,z)=a*c+z",
                  "conditional_discriminator": "sigmoid(w*c*y+b)",
                  "initial": {"a": -2., "w": 0., "b": 0.},
                  "steps": steps, "D_steps_per_G": 3,
                  "D_learning_rate": .05, "G_learning_rate": .03,
                  "covariance_denominator": "N-1"},
        "checkpoints": [row for row in history if row["step"] in checkpoints],
        "final": history[-1],
        "unconditional": {"a": float(a_u), "weights": weights.tolist(),
                          "global_fid": fid_1d(real, a_u * c + z),
                          "mean_conditional_fid": float((2 - a_u) ** 2),
                          "condition_accuracy": float(np.mean(np.sign(a_u*c+z)==c))},
    }, history, c, z


same_real = np.array([-1., -1., 1., 1.])
same_generated = np.array([-math.sqrt(2), 0., 0., math.sqrt(2)])
soft_rows = np.array([[.8, .1, .1], [.1, .8, .1], [.1, .1, .8]])
p, reward_a, reward_b = .4, .9, .1
reward_grad_a, reward_grad_b = reward_a * (1 - p), -reward_b * p
training, history, conditions, noise = train_conditional()
results = {
    "argmax_and_maxpool": {
        "before": [.51, .49], "after": [.52, .48],
        "argmax_before": int(np.argmax([.51,.49])), "argmax_after": int(np.argmax([.52,.48])),
        "max_before": max([.51,.49]), "max_after": max([.52,.48]),
    },
    "score_function": {
        "p_A": p, "reward_A": reward_a, "reward_B": reward_b,
        "expected_reward": p * reward_a + (1 - p) * reward_b,
        "sample_A_gradient": reward_grad_a,
        "sample_B_gradient": reward_grad_b,
        "weighted_gradient": p * reward_grad_a + (1 - p) * reward_grad_b,
        "direct_gradient": p * (1-p) * (reward_a - reward_b),
    },
    "rare_mode": {"probability": .01, "sample_count": 100,
                  "probability_of_no_example": .99 ** 100,
                  "n_for_under_5_percent_miss": math.ceil(math.log(.05) / math.log(.99))},
    "inception_score": {
        "same_confident_class": inception_score([[.98, .01, .01]] * 3),
        "uniform_uncertain": inception_score([[1/3, 1/3, 1/3]] * 3),
        "balanced_one_hot": inception_score(np.eye(3)),
        "soft_three_classes": inception_score(soft_rows),
        "three_prototypes_repeated": inception_score(np.repeat(np.eye(3), 4, axis=0)),
        "class_proportions_8_1_1": inception_score(
            np.concatenate([np.tile([[1,0,0]], (8,1)), [[0,1,0]], [[0,0,1]]])),
        "split_example": {
            "whole_batch": inception_score(np.repeat(np.eye(3), 4, axis=0))["score"],
            "three_class_separated_splits": float(np.mean([inception_score(part)["score"] for part in np.array_split(np.repeat(np.eye(3),4,axis=0),3)])),
        },
    },
    "fid_diagonal": {
        "one_dimensional": {"real_mean": 0, "real_variance": 1,
                            "fake_mean": 2, "fake_variance": 4,
                            **diagonal_gaussian_terms([0], [1], [2], [4])},
        "two_dimensional": {"real_mean": [0,0], "fake_mean": [1,-1],
                            "real_variances": [1,4], "fake_variances": [4,9],
                            **diagonal_gaussian_terms([0,0], [1,4], [1,-1], [4,9])},
    },
    "same_moments": {
        "real": same_real.tolist(), "generated": same_generated.tolist(),
        "real_mean": float(same_real.mean()),
        "generated_mean": float(same_generated.mean()),
        "real_sample_variance": float(same_real.var(ddof=1)),
        "generated_sample_variance": float(same_generated.var(ddof=1)),
        "fid": fid_1d(same_real, same_generated),
        "empirical_w1": float(np.mean(np.abs(np.sort(same_real)-np.sort(same_generated)))),
    },
    "conditional_training": training,
    "mismatched_pairs": {
        "scores": {"real_match": .8, "generated_match": .3, "real_mismatch": .7},
        "weights": {"real_match": 1., "generated_match": .5, "real_mismatch": .5},
        "D_loss_terms": [-math.log(.8), -.5*math.log(.7), -.5*math.log(.3)],
        "D_loss": -math.log(.8)-.5*math.log(.7)-.5*math.log(.3),
        "D_logit_gradients": [.8-1, .5*(.3-0), .5*(.7-0)],
        "G_loss_at_0_3": -math.log(.3), "G_loss_at_0_6": -math.log(.6),
    },
    "pix2pix": {
        "ambiguous_targets": [0.,0.,1.],
        "squared_error_minimizer": 1/3, "absolute_error_minimizer": 0.,
        "mean_squared_error_at_mean": 2/9,
        "mean_squared_error_at_median": 1/3,
        "mean_absolute_error_at_mean": 4/9,
        "mean_absolute_error_at_median": 1/3,
        "example_lambda": 10.,
        "candidate_A": {"D_score": .8, "mean_L1": .08,
                        "total": -math.log(.8)+10*.08},
        "candidate_B": {"D_score": .6, "mean_L1": .02,
                        "total": -math.log(.6)+10*.02},
    },
}

# Direct arithmetic checks for the numbers used in the lesson.
assert abs(results["score_function"]["weighted_gradient"] - .192) < 1e-12
assert abs(results["inception_score"]["balanced_one_hot"]["score"] - 3) < 1e-12
assert results["fid_diagonal"]["one_dimensional"]["fid"] == 5
assert results["fid_diagonal"]["two_dimensional"]["fid"] == 4
assert abs(results["same_moments"]["fid"]) < 1e-12
assert abs(results["same_moments"]["empirical_w1"] - 1/math.sqrt(2)) < 1e-12
assert training["checkpoints"][0]["global_fid"] == 0
assert training["checkpoints"][0]["mean_conditional_fid"] == 16
assert abs(training["unconditional"]["a"] + 2) < 1e-10
assert abs(training["final"]["a"] - 2) < .01

plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "#fbfaf7",
                     "axes.facecolor": "#fbfaf7"})
blue, orange, green = "#246a9a", "#c55b2c", "#397458"
fig, ax = plt.subplots(figsize=(10.4, 4.2))
ax.scatter(same_real, [1-.05,1+.05,1-.05,1+.05], s=110, color=blue,
           label="Real: -1, -1, 1, 1", zorder=3)
ax.scatter(same_generated, [0,-.05,.05,0], s=110, color=orange,
           label="Generated: -sqrt(2), 0, 0, sqrt(2)", zorder=3)
ax.set(yticks=[0,1], yticklabels=["Generated","Real"], ylim=(-.5,1.5),
       xlim=(-1.8,1.8), xlabel="One-dimensional feature value",
       title="Same mean and variance, different samples")
ax.text(.02,.97,"Both: mean = 0, sample variance = 4/3\nGaussian FID = 0; empirical W1 = 0.7071",
        transform=ax.transAxes, va="top", fontsize=12)
ax.grid(axis="x", alpha=.2)
fig.tight_layout()
for ext in ("png","svg"):
    fig.savefig(FIG / ("same-moments."+ext), dpi=160)
plt.close(fig)

steps = np.array([row["step"] for row in history])
aval = np.array([row["a"] for row in history])
global_fid = np.array([row["global_fid"] for row in history])
conditional_fid = np.array([row["mean_conditional_fid"] for row in history])
fig, axes = plt.subplots(2,1,figsize=(10.4,7.6),gridspec_kw={"height_ratios":[1,1]})
axes[0].plot(steps,aval,color=blue,lw=2,label="Conditional D: learned a")
axes[0].axhline(2,color=green,ls="--",label="Target a = 2")
axes[0].axhline(-2,color=orange,ls=":",label="Unconditional D: a = -2")
axes[0].set(xlabel="Generator updates",ylabel="a",
            title="Learning the condition after swapping both classes")
axes[0].legend(loc="upper right",fontsize=10)
axes[0].grid(alpha=.15)
axes[1].plot(steps[:351],global_fid[:351],color=orange,lw=2,label="Global 1D FID")
axes[1].plot(steps[:351],conditional_fid[:351],color=blue,lw=2,
             label="Mean of the two conditional 1D FIDs")
axes[1].set(xlabel="Generator updates (first 350)",ylabel="Distance",
            title="Global FID starts at zero while both conditions are wrong")
axes[1].legend(fontsize=10)
axes[1].grid(alpha=.15)
fig.tight_layout(pad=2)
for ext in ("png","svg"):
    fig.savefig(FIG / ("conditional-training."+ext), dpi=160)
plt.close(fig)

fig, axes = plt.subplots(1,2,figsize=(10.4,4),sharex=True,sharey=True)
for ax,a,title in zip(axes,[-2.,training["final"]["a"]],["Before: a = -2","After: a = %.5f"%training["final"]["a"]]):
    for c,label,color in [(-1.,"Condition -1",blue),(1.,"Condition +1",orange)]:
        mask=conditions==c
        target=2*c+noise[mask]
        generated=a*c+noise[mask]
        ax.plot(target,np.full_like(target,c-.12),color=green,lw=6,alpha=.45)
        ax.scatter(generated,np.full_like(generated,c+.12),s=8,color=color)
    ax.set(title=title,xlabel="Output feature y",yticks=[-1,1],
           yticklabels=["Condition -1","Condition +1"],ylim=(-1.6,1.6))
    ax.grid(axis="x",alpha=.15)
fig.suptitle("Green bars: real target ranges. Dots: generated samples.",fontsize=12)
fig.tight_layout()
for ext in ("png","svg"):
    fig.savefig(FIG / ("conditional-swap."+ext), dpi=160)
plt.close(fig)

(OUT / "results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
(OUT / "training-history.json").write_text(json.dumps(history,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(results,ensure_ascii=False,indent=2))
