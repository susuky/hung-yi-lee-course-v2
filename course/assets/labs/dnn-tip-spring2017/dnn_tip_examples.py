"""Small calculations accompanying the complete 2017 Spring DNN_tip lecture.
Run: python dnn_tip_examples.py
For numeric output with only the standard library: add --no-plots.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def sigmoid(z: float) -> float:
    if z >= 0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


def softplus(z: float) -> float:
    return max(0.0, z) + math.log1p(math.exp(-abs(z)))


def shifted_sigmoid_sum(z: float, copies: int) -> float:
    return math.fsum(sigmoid(z - i + 0.5) for i in range(1, copies + 1))


def sigmoid_stack_example(copies=(20, 50), points=(-3.0, -1.0, 0.0, 1.0, 3.0, 8.0, 12.0, 30.0)) -> dict:
    copies, points = list(copies), list(points)
    rows = []
    for z in points:
        row = {"z": z, "softplus": softplus(z), "relu": max(0.0, z)}
        for count in copies:
            value = shifted_sigmoid_sum(z, count)
            integral = softplus(z) - softplus(z - count)
            row[f"sum_{count}"] = value
            row[f"finite_integral_{count}"] = integral
            row[f"sum_minus_integral_{count}"] = value - integral
        rows.append(row)
    return {
        "parameters": {"points": points, "copies": copies, "bias_offsets": "-i+0.5", "i_start": 1},
        "rows": rows,
        "interpretation": "The finite sum is the expected count of active independent Bernoulli copies sharing w,b. The integral is a midpoint-rule approximation, not an equality.",
    }


def elu(z: float, alpha: float = 1.0) -> float:
    return z if z > 0 else alpha * math.expm1(z)


def elu_derivative(z: float, alpha: float = 1.0):
    if z > 0:
        return 1.0
    if z < 0:
        return alpha * math.exp(z)
    return 1.0 if alpha == 1.0 else None


def elu_example(alpha=1.0, leaky_alpha=0.01, points=(-5.0, -2.0, -1.0, 0.0, 1.0, 2.0)) -> dict:
    points = list(points)
    leaky_key = "leaky_relu_alpha_" + f"{leaky_alpha:g}".replace(".", "")
    rows = [{
        "z": z,
        "relu": max(0.0, z),
        leaky_key: z if z >= 0 else leaky_alpha * z,
        f"elu_alpha_{alpha:g}": elu(z, alpha),
        f"elu_derivative_alpha_{alpha:g}": elu_derivative(z, alpha),
    } for z in points]
    symmetric_points = [-2.0, -1.0, 0.0, 1.0, 2.0]
    return {
        "parameters": {"points": points, "elu_alpha": alpha, "leaky_alpha": leaky_alpha, "mean_example_points": symmetric_points},
        "rows": rows,
        "symmetric_input_means": {
            "input": math.fsum(symmetric_points) / len(symmetric_points),
            "relu": math.fsum(max(0.0, z) for z in symmetric_points) / len(symmetric_points),
            "elu": math.fsum(elu(z, alpha) for z in symmetric_points) / len(symmetric_points),
        },
        "zero_point": [{
            "alpha": alpha, "value": 0.0, "left_derivative": alpha,
            "right_derivative": 1.0, "two_sided_derivative": elu_derivative(0.0, alpha),
        } for alpha in sorted(set([0.5, 1.0, 2.0, alpha]))],
        f"negative_limit_alpha_{alpha:g}": -alpha,
    }


def decay_example(factor=0.99, steps=(0, 1, 10, 30, 100, 458, 459, 500)) -> dict:
    half_steps = math.ceil(math.log(0.5) / math.log(factor))
    one_percent_steps = math.ceil(math.log(0.01) / math.log(factor))
    return {
        "parameters": {"initial_weight": 1.0, "factor_per_optimizer_step": factor, "data_gradient": 0.0},
        "rows": [{"steps": t, "remaining_weight": factor ** t, "removed_fraction": 1.0 - factor ** t} for t in steps],
        "first_step_at_most_half": half_steps,
        "half_threshold_bracket": [factor ** (half_steps - 1), factor ** half_steps],
        "first_step_at_most_one_percent": one_percent_steps,
        "one_percent_threshold_bracket": [factor ** (one_percent_steps - 1), factor ** one_percent_steps],
    }


def gradient_scale_example() -> dict:
    curvature, optimum = 4.0, 3.0
    rows = [{
        "weight": w, "half_squared_loss": 0.5 * curvature * (w - optimum) ** 2,
        "gradient": curvature * (w - optimum), "hessian": curvature,
    } for w in [1.0, 2.0, 3.0]]
    gradients, eta = [2e-6, 0.2], 0.1
    normalized = []
    for epsilon in [0.0, 1e-8]:
        normalized.append({
            "epsilon": epsilon,
            "delta": [-eta * g / (abs(g) + epsilon) for g in gradients],
        })
    return {
        "parameters": {"curvature": curvature, "optimum": optimum, "small_gradient_pair": gradients, "learning_rate": eta},
        "same_curvature_different_gradient": rows,
        "ordinary_sgd_delta": [-eta * g for g in gradients],
        "first_step_gradient_magnitude_normalization": normalized,
        "negative_first_gradient": {"gradient": -2.0, "sigma_abs_gradient": 2.0, "learning_rate": eta, "delta": eta},
    }


def word_presence_example() -> dict:
    vocabulary = ["stock", "president", "goal"]
    documents = [
        ["president", "president", "speech"],
        ["stock", "stock", "market"],
        ["goal", "match", "goal"],
    ]
    labels = [0, 1, 2]
    count_rows = [[doc.count(word) for word in vocabulary] for doc in documents]
    presence_rows = [[int(word in doc) for word in vocabulary] for doc in documents]
    one_hot = [[int(c == label) for c in range(3)] for label in labels]
    example_index_46 = 3
    return {
        "parameters": {"toy_vocabulary": vocabulary, "toy_documents": documents, "toy_class_order": ["politics", "economy", "sports"]},
        "toy_counts": count_rows,
        "toy_presence": presence_rows,
        "toy_labels": labels,
        "toy_one_hot": one_hot,
        "slide_51_shapes": {"x_train": [8982, 1000], "y_train": [8982, 46], "x_test": [2246, 1000], "y_test": [2246, 46]},
        "self_authored_46_class_index": example_index_46,
        "self_authored_46_class_one_hot": [int(c == example_index_46) for c in range(46)],
    }


def ensemble_example(models=4, variance=4.0, bias=2.0, correlations=(0.0, 0.5, 1.0)) -> dict:
    rows = []
    for correlation in correlations:
        covariance = [[variance if i == j else correlation * variance for j in range(models)] for i in range(models)]
        variance_direct = math.fsum(math.fsum(row) for row in covariance) / models ** 2
        formula = variance * (1.0 / models + (models - 1.0) / models * correlation)
        rows.append({
            "pairwise_correlation": correlation, "covariance": covariance,
            "variance_of_average": variance_direct, "formula": formula,
            "bias_of_average": bias, "mean_squared_error": variance_direct + bias ** 2,
        })
    unequal_biases = [float(i + 1) for i in range(models)]
    return {
        "parameters": {"models": models, "individual_variance": variance, "common_bias": bias, "target_for_bias_definition": "fixed f_star(x)"},
        "rows": rows,
        "unequal_bias_example": {"individual_biases": unequal_biases, "bias_of_average": math.fsum(unequal_biases) / models},
    }


def evaluate(sigmoid_copies=(20, 50), elu_alpha=1.0, leaky_alpha=0.01,
             decay_factor=0.99, ensemble_models=4, ensemble_variance=4.0,
             ensemble_bias=2.0, ensemble_correlations=(0.0, 0.5, 1.0)) -> dict:
    return {
        "source_scope": "2017 Spring DNN_tip; fixed worked examples added to existing verified training lessons.",
        "sigmoid_stack": sigmoid_stack_example(copies=sigmoid_copies),
        "elu": elu_example(alpha=elu_alpha, leaky_alpha=leaky_alpha),
        "weight_decay": decay_example(factor=decay_factor),
        "gradient_scale": gradient_scale_example(),
        "word_presence": word_presence_example(),
        "ensemble_average": ensemble_example(models=ensemble_models, variance=ensemble_variance,
                                             bias=ensemble_bias, correlations=ensemble_correlations),
    }


def make_figures(results: dict, destination: Path) -> list[str]:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#243746", "text.color": "#243746",
        "axes.edgecolor": "#bccbd3", "grid.color": "#dfe7eb",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })
    navy, teal, orange, purple = "#223f63", "#168b85", "#d77535", "#8155a6"
    paths = []
    copies = results["sigmoid_stack"]["parameters"]["copies"]
    near_copies = max(copies)
    elu_alpha = results["elu"]["parameters"]["elu_alpha"]
    leaky_alpha = results["elu"]["parameters"]["leaky_alpha"]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), constrained_layout=True)
    x = np.linspace(-4, 7, 1101)
    axes[0].plot(x, [shifted_sigmoid_sum(float(z), near_copies) for z in x], color=navy, lw=2.2, label=f"{near_copies} shifted sigmoids")
    axes[0].plot(x, [softplus(float(z)) for z in x], color=orange, ls="--", lw=1.7, label="softplus")
    axes[0].plot(x, np.maximum(x, 0), color=teal, lw=1.6, label="ReLU")
    axes[0].set(title="Near zero: the smooth sum keeps a positive value", xlabel="input z", ylabel="output / expected active count")
    axes[0].axvline(0, color="#c9d5dc", lw=1)
    axes[0].scatter([0], [shifted_sigmoid_sum(0, near_copies)], color=navy, zorder=3)
    axes[0].annotate(f"S{near_copies}(0) = {shifted_sigmoid_sum(0,near_copies):.6f}", (0, shifted_sigmoid_sum(0,near_copies)), xytext=(-3.3, 2.6), arrowprops={"arrowstyle":"-", "color":navy}, fontsize=10)
    axes[0].legend(loc="upper left", fontsize=9)
    x2 = np.linspace(-4, 32, 901)
    for i, count in enumerate(copies):
        color = [orange, navy, purple, teal][i % 4]
        axes[1].plot(x2, [shifted_sigmoid_sum(float(z), count) for z in x2], color=color, lw=2, label=f"{count} shifted sigmoids")
    axes[1].plot(x2, np.maximum(x2, 0), color=teal, ls="--", lw=1.4, label="ReLU")
    axes[1].set(title="A finite sum has an upper limit", xlabel="input z", ylabel="output")
    axes[1].axhline(min(copies), color=orange, alpha=.28)
    axes[1].legend(loc="upper left", fontsize=9)
    for ax in axes: ax.grid(alpha=.45)
    path = destination/"01-shifted-sigmoids.png"; fig.savefig(path, dpi=160); plt.close(fig); paths.append(path.name)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), constrained_layout=True)
    x = np.linspace(-6, 3, 901)
    axes[0].plot(x, np.maximum(x, 0), color=orange, lw=1.6, label="ReLU")
    axes[0].plot(x, np.where(x < 0, leaky_alpha*x, x), color=purple, ls="--", lw=1.6, label=f"Leaky ReLU ({leaky_alpha:g})")
    axes[0].plot(x, [elu(float(z), elu_alpha) for z in x], color=teal, lw=2.2, label=f"ELU (alpha = {elu_alpha:g})")
    axes[0].axhline(-elu_alpha, color=teal, ls=":", lw=1)
    axes[0].set(title=f"ELU approaches {-elu_alpha:g} on the negative side", xlabel="input z", ylabel="activation")
    axes[0].legend(loc="upper left", fontsize=9)
    xn, xp = np.linspace(-6, -.0001, 500), np.linspace(.0001, 3, 250)
    axes[1].plot(xn, np.zeros_like(xn), color=orange, lw=1.6, label="ReLU")
    axes[1].plot(xp, np.ones_like(xp), color=orange, lw=1.6)
    axes[1].scatter([0,0], [0,1], facecolors="white", edgecolors=orange, s=35, zorder=5)
    axes[1].plot(xn, leaky_alpha*np.ones_like(xn), color=purple, ls="--", lw=1.6, label=f"Leaky ReLU ({leaky_alpha:g})")
    axes[1].plot(xp, np.ones_like(xp), color=purple, ls="--", lw=1.6)
    if elu_alpha == 1.0:
        axes[1].plot(x, [elu_derivative(float(z), elu_alpha) for z in x], color=teal, lw=2.2, label=f"ELU (alpha = {elu_alpha:g})")
        derivative_title = "ELU derivative is continuous at zero when alpha = 1"
    else:
        axes[1].plot(xn, elu_alpha*np.exp(xn), color=teal, lw=2.2, label=f"ELU (alpha = {elu_alpha:g})")
        axes[1].plot(xp, np.ones_like(xp), color=teal, lw=2.2)
        axes[1].scatter([0,0], [elu_alpha,1], facecolors="white", edgecolors=teal, s=40, zorder=6)
        derivative_title = f"At zero: left derivative {elu_alpha:g}, right derivative 1"
    derivative_top = max(1.0, elu_alpha, leaky_alpha)
    axes[1].set(title=derivative_title, xlabel="input z", ylabel="derivative", ylim=(-.06, 1.12*derivative_top))
    axes[1].legend(loc="lower right", fontsize=9)
    for ax in axes: ax.grid(alpha=.45)
    path = destination/"02-elu-and-derivatives.png"; fig.savefig(path, dpi=160); plt.close(fig); paths.append(path.name)

    fig, ax = plt.subplots(figsize=(8.4, 4.6), constrained_layout=True)
    decay = results["weight_decay"]
    factor = decay["parameters"]["factor_per_optimizer_step"]
    threshold_step = decay["first_step_at_most_one_percent"]
    last_step = max(max(row["steps"] for row in decay["rows"]),
                    math.ceil(threshold_step*1.08/50)*50)
    t = np.arange(last_step+1)
    ax.plot(t, factor**t, color=navy, lw=2.3)
    ax.scatter([30,threshold_step], [factor**30,factor**threshold_step], color=[orange,teal], s=42, zorder=3)
    ax.annotate(f"30 steps: {factor**30:.6f} remains", (30, factor**30), xytext=(.24*last_step,.72), arrowprops={"arrowstyle":"-", "color":orange}, color=orange)
    ax.annotate(f"{threshold_step} steps: {factor**threshold_step:.6f} remains", (threshold_step, factor**threshold_step), xytext=(.34*last_step,.18), arrowprops={"arrowstyle":"-", "color":teal}, color=teal)
    ax.set(title=f"A {factor:g} factor compounds once per optimizer step", xlabel="optimizer steps", ylabel="weight / initial weight", xlim=(0,last_step), ylim=(-.025,1.025))
    ax.grid(alpha=.45)
    path = destination/"03-weight-decay.png"; fig.savefig(path, dpi=160); plt.close(fig); paths.append(path.name)

    fig, ax = plt.subplots(figsize=(8.4,4.6), constrained_layout=True)
    ensemble = results["ensemble_average"]
    models = ensemble["parameters"]["models"]
    variance = ensemble["parameters"]["individual_variance"]
    bias = ensemble["parameters"]["common_bias"]
    rho = np.linspace(min(0.0, min(r["pairwise_correlation"] for r in ensemble["rows"])),1,201)
    var = variance*(1/models + (models-1)/models*rho)
    ax.plot(rho,var,color=teal,lw=2.3)
    for row in ensemble["rows"]:
        r,v = row["pairwise_correlation"], row["variance_of_average"]
        ax.scatter([r],[v],color=navy,s=35,zorder=3)
        ax.annotate(f"({r:g}, {v:g})", (r,v), xytext=(7, -18 if r==1 else 10), textcoords="offset points", fontsize=10, bbox={"facecolor":"white", "edgecolor":"none", "pad":1.2})
    ax.set(title=f"{models} equal-variance models: correlation controls the gain",xlabel="pairwise correlation",ylabel="variance of their average",xlim=(float(rho[0])-.03,1.10),ylim=(float(var.min())-.3*variance/models,variance*1.0875))
    ax.text(.08,.86,f"Individual variance = {variance:g}; common bias = {bias:g}",fontsize=10,transform=ax.transAxes)
    ax.grid(alpha=.45)
    path=destination/"04-ensemble-correlation.png";fig.savefig(path,dpi=160);plt.close(fig);paths.append(path.name)
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = evaluate()
    (args.output/"results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    figures = [] if args.no_plots else make_figures(results, args.output)
    print(json.dumps({"output":str(args.output), "groups":6, "figures":figures,
                      "sigmoid_count_at_zero":shifted_sigmoid_sum(0,max(results["sigmoid_stack"]["parameters"]["copies"])),
                      "elu_mean":results["elu"]["symmetric_input_means"]["elu"],
                      "decay_at_30":results["weight_decay"]["parameters"]["factor_per_optimizer_step"]**30}, ensure_ascii=False))


if __name__ == "__main__":
    main()
