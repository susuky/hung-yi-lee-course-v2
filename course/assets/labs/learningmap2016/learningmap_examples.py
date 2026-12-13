"""Learning Map: exact examples and saved-model inference.
All new examples are authored for this lesson. The two learned models and data
come from the completed 2017 Fall PM2.5 experiment; no training runs occur here.
"""
from pathlib import Path
import argparse, json, math
import numpy as np

HERE = Path(__file__).resolve().parent

def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()

def output_space(vocabulary=10_000, length=10, width=32, height=32):
    words = int(vocabulary) ** int(length)
    horizontal_intervals = width * (width + 1) // 2
    vertical_intervals = height * (height + 1) // 2
    return {
        "vocabulary": int(vocabulary), "length": int(length),
        "strings": words,
        "width": int(width), "height": int(height),
        "grid_boundary_convention": "integer boundaries 0..W and 0..H; nonempty axis-aligned rectangles",
        "horizontal_intervals": horizontal_intervals,
        "vertical_intervals": vertical_intervals,
        "rectangles": horizontal_intervals * vertical_intervals,
    }

def joint_decision(joint=(0.30, 0.35, 0.34, 0.01)):
    pairs = ("AA", "AB", "BA", "BB")
    p = np.asarray(joint, dtype=float)
    assert p.shape == (4,) and np.all(p >= 0) and np.isclose(p.sum(), 1)
    wrong_positions = [[sum(a != b for a, b in zip(guess, truth))
                        for truth in pairs] for guess in pairs]
    exact_error = [[int(guess != truth) for truth in pairs] for guess in pairs]
    hamming = np.asarray(wrong_positions) @ p
    exact = np.asarray(exact_error) @ p
    return {
        "pairs": list(pairs), "joint_probabilities": p.tolist(),
        "position_1": {"A": float(p[0] + p[1]), "B": float(p[2] + p[3])},
        "position_2": {"A": float(p[0] + p[2]), "B": float(p[1] + p[3])},
        "wrong_positions_matrix": wrong_positions, "whole_pair_error_matrix": exact_error,
        "expected_wrong_positions": hamming.tolist(),
        "whole_pair_error": exact.tolist(),
        "best_per_position": pairs[int(np.argmin(hamming))],
        "best_whole_pair": pairs[int(np.argmin(exact))],
    }

def feedback_example(probabilities=(0.2, 0.5, 0.3), target_index=1, step_size=0.1):
    p = np.asarray(probabilities, dtype=float)
    assert np.all(p > 0) and np.isclose(p.sum(), 1)
    target = np.eye(len(p))[target_index]
    rewards = target.copy()
    loss = float(-np.log(p[target_index]))
    ce_gradient = p - target
    score_gradients = np.eye(len(p)) - p[None, :]
    sampled_gradients = rewards[:, None] * score_gradients
    expected_gradient = p @ sampled_gradients
    expected_reward = float(p @ rewards)
    variance = p @ (sampled_gradients - expected_gradient) ** 2
    z = np.log(p)
    after_ce = softmax(z - step_size * ce_gradient)
    after_reward = softmax(z + step_size * expected_gradient)
    return {
        "probabilities": p.tolist(), "target_index": int(target_index),
        "reward_by_action": rewards.tolist(), "cross_entropy": loss,
        "ce_descent_gradient": ce_gradient.tolist(),
        "score_gradients": score_gradients.tolist(),
        "sampled_reward_ascent_gradients": sampled_gradients.tolist(),
        "expected_reward": expected_reward,
        "expected_reward_ascent_gradient": expected_gradient.tolist(),
        "sampled_gradient_variance": variance.tolist(),
        "total_gradient_variance": float(variance.sum()),
        "step_size": float(step_size),
        "after_ce_descent_probabilities": after_ce.tolist(),
        "after_expected_reward_ascent_probabilities": after_reward.tolist(),
    }

def load_artifacts(base=None):
    root = Path(base) if base is not None else HERE / "source-artifacts"
    names = ("data", "linear-all9-lambda0.01", "logistic-all9-seed17")
    output = {}
    for name in names:
        with np.load(root / (name + ".npz")) as arr:
            output[name] = {k: arr[k] for k in arr.files}
    return output

def predict(x, model, classification=False):
    # Channel-major flatten: channel 0's nine hours, then channel 1, etc.
    raw = np.asarray(x, dtype=float).reshape(len(x), -1)
    standardized = (raw - model["mu"]) / model["scale"]
    logits_or_values = model["selected"][0] + standardized @ model["selected"][1:]
    if classification:
        probabilities = np.exp(-np.logaddexp(0.0, -logits_or_values))
        return logits_or_values, probabilities
    return logits_or_values

def binary_counts(labels, decisions, fp_cost=1.0, fn_cost=3.0):
    labels = np.asarray(labels, dtype=bool)
    decisions = np.asarray(decisions, dtype=bool)
    tp = int(np.sum(labels & decisions))
    tn = int(np.sum(~labels & ~decisions))
    fp = int(np.sum(~labels & decisions))
    fn = int(np.sum(labels & ~decisions))
    n = len(labels)
    cost = fp_cost * fp + fn_cost * fn
    return {
        "n": n, "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "accuracy": (tp + tn) / n,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "total_cost": float(cost), "mean_cost": float(cost / n),
    }

def select_threshold(labels, probabilities, fp_cost=1.0, fn_cost=3.0,
                     thresholds=None):
    if thresholds is None:
        thresholds = np.arange(1, 20, dtype=float) / 20
    candidates = sorted(float(x) for x in thresholds)
    rows = []
    for threshold in candidates:
        rows.append({
            "threshold": threshold,
            **binary_counts(labels, probabilities >= threshold, fp_cost, fn_cost),
        })
    # Ascending grid and Python min's first minimum give an explicit tie rule.
    best = min(rows, key=lambda row: row["total_cost"])
    return best.copy(), rows

def saved_model_experiment(artifacts=None, fp_cost=1.0, fn_cost=3.0,
                           sample_index=0, display_threshold=0.5):
    if artifacts is None:
        artifacts = load_artifacts()
    data = artifacts["data"]
    regression = artifacts["linear-all9-lambda0.01"]
    classifier = artifacts["logistic-all9-seed17"]
    parts = {}
    predictions = {}
    for split in ("train", "validation", "test", "official240"):
        y = data[split + "_y"]
        x = data[split + "_x"]
        yhat = predict(x, regression)
        logits, p = predict(x, classifier, classification=True)
        labels = y >= 30
        predictions[split] = {"regression": yhat, "logits": logits,
                              "probability": p, "labels": labels}
        parts[split] = {
            "n": len(y),
            "regression_mse": float(np.mean((yhat - y) ** 2)),
            "regression_rmse": float(np.sqrt(np.mean((yhat - y) ** 2))),
            "classification_cross_entropy": float(np.mean(
                np.logaddexp(0.0, logits) - labels * logits)),
            "at_probability_0_5": binary_counts(labels, p >= 0.5, fp_cost, fn_cost),
            "regression_then_cut_at_30": binary_counts(labels, yhat >= 30,
                                                      fp_cost, fn_cost),
            "prediction_readback_max_difference": {
                "regression": float(np.max(np.abs(yhat - regression["pred_" + split]))),
                "logit": float(np.max(np.abs(logits - classifier["logit_" + split]))),
                "probability": float(np.max(np.abs(p - classifier["pred_" + split]))),
            },
        }
    validation = predictions["validation"]
    best, rows = select_threshold(validation["labels"], validation["probability"],
                                  fp_cost, fn_cost)
    chosen = best["threshold"]
    frozen_test = binary_counts(predictions["test"]["labels"],
                                predictions["test"]["probability"] >= chosen,
                                fp_cost, fn_cost)
    i = int(sample_index)
    assert 0 <= i < len(data["test_y"])
    sample = {
        "test_index": i, "metadata": data["test_meta"][i].tolist(),
        "nine_pm25_values": data["test_x"][i, 9, :].tolist(),
        "target": float(data["test_y"][i]),
        "label_at_30": int(predictions["test"]["labels"][i]),
        "regression": float(predictions["test"]["regression"][i]),
        "logit": float(predictions["test"]["logits"][i]),
        "probability": float(predictions["test"]["probability"][i]),
        "display_threshold": float(display_threshold),
        "display_decision": int(predictions["test"]["probability"][i] >= display_threshold),
    }
    profiles = []
    for cfp, cfn in ((1.0, 1.0), (1.0, 3.0), (3.0, 1.0)):
        b, _ = select_threshold(validation["labels"], validation["probability"],
                                cfp, cfn)
        profiles.append({
            "fp_cost": cfp, "fn_cost": cfn, "chosen_threshold": b["threshold"],
            "validation": b,
            "test": binary_counts(predictions["test"]["labels"],
                                  predictions["test"]["probability"] >= b["threshold"],
                                  cfp, cfn),
        })
    return {
        "models": {"regression": "linear-all9-lambda0.01",
                   "regression_selected_step": 4650,
                   "classifier": "logistic-all9-seed17",
                   "classifier_selected_step": 1300},
        "label_definition": "1 iff next-hour PM2.5 >= 30; an authored exercise cutoff",
        "features": "18 channels x 9 hours; training-only mean/population standard deviation",
        "split_months": {"train": list(range(1, 9)), "validation": [9, 10],
                         "test": [11, 12]},
        "costs": {"FP": float(fp_cost), "FN": float(fn_cost)},
        "selection_rule": "Minimum validation FP_cost*FP + FN_cost*FN on ascending 0.05..0.95 grid; ties use lower threshold",
        "partitions": parts, "validation_threshold_grid": rows,
        "chosen_threshold": chosen, "chosen_validation": best,
        "frozen_test": frozen_test, "cost_profiles": profiles, "sample": sample,
    }

def evaluate(base=None):
    return {
        "status": "computed",
        "groups": {
            "output_space": output_space(),
            "joint_decision": joint_decision(),
            "feedback": feedback_example(),
            "saved_models": saved_model_experiment(load_artifacts(base)),
        },
        "sources": {
            "lesson_recording": "legacy-ml2016-fall-t01-r003-1",
            "course_row": "ml2016-fall-t01-r003",
            "training_script": "experiments/machine_learning_introduction2017.py",
            "training_output": "experiments/output/machine-learning-introduction-2017",
            "data_repository": "https://github.com/ntumlta/2017fall-ml-hw1",
            "new_work": "Three small mathematical examples plus saved-model inference and validation threshold selection",
        },
    }

def plot_joint(result, outpath):
    import matplotlib.pyplot as plt
    g = result["groups"]["joint_decision"] if "groups" in result else result
    x = np.arange(4)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].bar(g["pairs"], g["joint_probabilities"], color="#287d91")
    axes[0].set(title="Probability of each complete answer", ylabel="Probability")
    axes[0].set_ylim(0, max(g["joint_probabilities"]) * 1.24)
    for i, v in enumerate(g["joint_probabilities"]):
        axes[0].text(i, v, f"{v:.2f}", ha="center", va="bottom")
    axes[1].bar(x - .18, g["expected_wrong_positions"], .36,
                label="Expected wrong positions", color="#e5a33e")
    axes[1].bar(x + .18, g["whole_pair_error"], .36,
                label="Probability of wrong pair", color="#375d8c")
    axes[1].set_xticks(x, g["pairs"])
    axes[1].set(title="The evaluation rule changes the best answer",
                ylabel="Expected loss")
    axes[1].legend(loc="upper left", fontsize=8, framealpha=1)
    axes[1].set_ylim(0, max(g["expected_wrong_positions"] + g["whole_pair_error"]) * 1.35)
    fig.savefig(outpath, dpi=150); plt.close(fig)

def plot_feedback(result, outpath):
    import matplotlib.pyplot as plt
    g = result["groups"]["feedback"] if "groups" in result else result
    p = np.asarray(g["probabilities"])
    names = [chr(65 + i) for i in range(len(p))]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    ce_step = -np.array(g["ce_descent_gradient"])
    reward_step = np.array(g["expected_reward_ascent_gradient"])
    x = np.arange(len(p))
    axes[0].bar(x - .18, ce_step, .36, label="Decrease cross-entropy", color="#287d91")
    axes[0].bar(x + .18, reward_step, .36, label="Increase expected reward", color="#e5a33e")
    axes[0].set_xticks(x, names); axes[0].axhline(0, color="black", lw=.8)
    axes[0].set(title="Direction of a logit update", ylabel="Gradient direction")
    axes[0].legend(fontsize=8, framealpha=1)
    matrix = np.asarray(g["sampled_reward_ascent_gradients"])
    bound = max(float(np.max(np.abs(matrix))), 1e-12)
    image = axes[1].imshow(matrix, cmap="RdBu", aspect="auto",
                           vmin=-bound, vmax=bound)
    axes[1].set_xticks(x, names)
    axes[1].set_yticks(x, [f"Draw {a} (p={v:g})" for a, v in zip(names, p)])
    axes[1].set(title="Reward gradient from one sampled action",
                xlabel="Logit component")
    for row in range(len(p)):
        for col in range(len(p)):
            axes[1].text(col, row,
                         f"{float(matrix[row, col]) if abs(matrix[row, col]) > 1e-14 else 0.0:.2f}",
                         ha="center", va="center", color="black",
                         bbox={"facecolor":"white", "alpha":.75, "edgecolor":"none", "pad":1})
    fig.colorbar(image, ax=axes[1], shrink=.8)
    fig.savefig(outpath, dpi=150); plt.close(fig)

def plot_training(artifacts, outpath):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    r = artifacts["linear-all9-lambda0.01"]
    c = artifacts["logistic-all9-seed17"]
    axes[0].plot(r["checkpoint_steps"], np.sqrt(r["checkpoint_train_mse"]), label="Train")
    axes[0].plot(r["checkpoint_steps"], np.sqrt(r["checkpoint_validation_mse"]), label="Validation")
    axes[0].axvline(4650, color="#c84935", ls="--", label="Selected: 4650")
    axes[0].set(title="Saved linear-regression training", xlabel="Update", ylabel="RMSE")
    axes[1].plot(c["checkpoint_steps"], c["checkpoint_train_metric"], label="Train")
    axes[1].plot(c["checkpoint_steps"], c["checkpoint_validation_metric"], label="Validation")
    axes[1].axvline(1300, color="#c84935", ls="--", label="Selected: 1300")
    axes[1].set(title="Saved logistic-classifier training", xlabel="Update", ylabel="Cross-entropy")
    for ax in axes: ax.legend(fontsize=8, framealpha=1)
    fig.savefig(outpath, dpi=150); plt.close(fig)

def plot_sample(experiment, outpath):
    import matplotlib.pyplot as plt
    s = experiment["sample"]
    history = np.asarray(s["nine_pm25_values"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].plot(np.arange(-8, 1), history, "o-", label="Observed nine hours")
    axes[0].scatter([1], [s["target"]], marker="*", s=130, label="True next hour")
    axes[0].scatter([1], [s["regression"]], marker="x", s=70, label="Regression prediction")
    axes[0].axvline(.5, ls=":", color="gray")
    axes[0].set(title=f"Test example {s['test_index']}: numerical output",
                xlabel="Hour relative to last observation", ylabel="PM2.5")
    axes[0].legend(fontsize=8, framealpha=1)
    p = s["probability"]
    axes[1].bar(["Below 30", "At least 30"], [1-p, p], color=["#287d91", "#e5a33e"])
    axes[1].axhline(s["display_threshold"], color="#c84935", ls="--",
                    label=f"Decision threshold = {s['display_threshold']:g}")
    axes[1].set_ylim(0, 1.15)
    axes[1].set(title=f"Class probability = {p:.4f}; decision = {s['display_decision']}",
                ylabel="Predicted probability")
    axes[1].legend(fontsize=8, framealpha=1)
    for i,v in enumerate([1-p,p]):
        axes[1].text(i,v,f"{v:.4f}",ha="center",va="bottom")
    fig.savefig(outpath, dpi=150); plt.close(fig)

def plot_thresholds(experiment, outpath):
    import matplotlib.pyplot as plt
    grid = experiment["validation_threshold_grid"]
    x = np.array([g["threshold"] for g in grid])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].plot(x, [g["total_cost"] for g in grid], "o-", color="#287d91")
    axes[0].axvline(experiment["chosen_threshold"], color="#c84935", ls="--",
                    label=f"Chosen = {experiment['chosen_threshold']:g}")
    costs = experiment["costs"]
    axes[0].set(title=f"Validation cost: FP x {costs['FP']:g} + FN x {costs['FN']:g}",
                xlabel="Probability threshold", ylabel="Total cost")
    axes[0].legend(framealpha=1)
    axes[1].plot(x, [g["FP"] for g in grid], "o-", label="False positives")
    axes[1].plot(x, [g["FN"] for g in grid], "o-", label="False negatives")
    axes[1].set(title="What changes when the threshold moves?",
                xlabel="Probability threshold", ylabel="Count on 942 validation examples")
    axes[1].legend(framealpha=1)
    fig.savefig(outpath, dpi=150); plt.close(fig)

def make_figures(result, artifacts=None, directory=None):
    artifacts = artifacts or load_artifacts()
    directory = Path(directory) if directory else HERE
    directory.mkdir(parents=True, exist_ok=True)
    plot_joint(result, directory / "01-joint-decisions.png")
    plot_feedback(result, directory / "02-feedback-gradients.png")
    plot_training(artifacts, directory / "03-saved-training.png")
    plot_sample(result["groups"]["saved_models"], directory / "04-two-outputs.png")
    plot_thresholds(result["groups"]["saved_models"], directory / "05-thresholds.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base")
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.base)
    (HERE / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.figures:
        make_figures(result, load_artifacts(args.base))
    print(json.dumps({
        "status": result["status"],
        "groups": list(result["groups"]),
        "threshold": result["groups"]["saved_models"]["chosen_threshold"],
        "frozen_test": result["groups"]["saved_models"]["frozen_test"],
        "sample": result["groups"]["saved_models"]["sample"]
    }, ensure_ascii=False))
