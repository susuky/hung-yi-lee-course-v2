"""2015 秋季 VQA：向量、答案打分與小型輸入消融實作。

數值例子由 JSON 的完整輸入計算。小圖訓練使用 NumPy 與明寫的反傳，
每個模型在同一組四筆資料上訓練；輸出 accuracy 指這四筆訓練資料。
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import re
import numpy as np


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def cosine(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def softmax(logits):
    logits = np.asarray(logits, dtype=float)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


def logsumexp(logits):
    logits = np.asarray(logits, dtype=float)
    maximum = np.max(logits, axis=-1)
    return maximum + np.log(np.exp(logits - maximum[..., None]).sum(axis=-1))


def bow_example(config):
    vocab = config["vocabulary"]
    aliases = config.get("normalization", {})
    counts = []
    tokens = []
    for sentence in config["sentences"]:
        words = [aliases.get(w, w) for w in re.findall(r"[A-Za-z]+", sentence)]
        tokens.append(words)
        c = Counter(words)
        counts.append([c.get(w, 0) for w in vocab])
    counts = np.asarray(counts, dtype=int)
    binary = (counts > 0).astype(int)
    return {
        **deepcopy(config),
        "tokens": tokens,
        "count": counts,
        "binary": binary,
        "count_cos": cosine(counts[0], counts[1]),
        "binary_cos": cosine(binary[0], binary[1]),
    }


def embedding_example(config):
    vectors = config["vectors"]
    rows = np.asarray([vectors[w] for w in config["tokens"]], dtype=float)
    return {
        **deepcopy(config),
        "sum": rows.sum(axis=0),
        "mean": rows.mean(axis=0),
        "father_mother_cos": cosine(vectors["father"], vectors["mother"]),
        "father_banana_cos": cosine(vectors["father"], vectors["banana"]),
    }


def regression_step(config):
    x = np.asarray(config["x"], dtype=float)
    W = np.asarray(config["W"], dtype=float)
    b = np.asarray(config["b"], dtype=float)
    target = np.asarray(config["target"], dtype=float)
    candidates = np.asarray(config["candidates"], dtype=float)
    eta = config["eta"]
    pred = W @ x + b
    residual = pred - target
    grad_W = np.outer(residual, x)
    grad_b = residual
    grad_x = W.T @ residual
    new_W, new_b = W - eta * grad_W, b - eta * grad_b
    after = new_W @ x + new_b
    return {
        **deepcopy(config),
        "pred": pred,
        "res": residual,
        "gradW": grad_W,
        "gradb": grad_b,
        "gradx": grad_x,
        "newW": new_W,
        "newb": new_b,
        "after": after,
        "loss_before": 0.5 * np.dot(residual, residual),
        "loss_after": 0.5 * np.dot(after - target, after - target),
        "cos_before": [cosine(pred, a) for a in candidates],
        "cos_after": [cosine(after, a) for a in candidates],
    }


def classification_step(config):
    h = np.asarray(config["h"], dtype=float)
    W = np.asarray(config["W"], dtype=float)
    b = np.asarray(config["b"], dtype=float)
    target = config["target"]
    lr = config["lr"]
    logits = W @ h + b
    prob = softmax(logits)
    grad = prob.copy()
    grad[target] -= 1
    grad_W = np.outer(grad, h)
    grad_b = grad
    grad_h = W.T @ grad
    new_W, new_b = W - lr * grad_W, b - lr * grad_b
    new_logits = new_W @ h + new_b
    new_prob = softmax(new_logits)
    return {
        **deepcopy(config),
        "logits": logits,
        "prob": prob,
        "loss": logsumexp(logits) - logits[target],
        "grad": grad,
        "gradW": grad_W,
        "gradb": grad_b,
        "gradh": grad_h,
        "newW": new_W,
        "newb": new_b,
        "newlogits": new_logits,
        "newprob": new_prob,
        "newloss": logsumexp(new_logits) - new_logits[target],
    }


def parameter_counts(config):
    d, h, k = config["in"], config["hidden"], config["classes"]
    layers = [d * h + h, h * h + h, h * k + k]
    return {
        **deepcopy(config),
        "layers": layers,
        "two_hidden": sum(layers),
        "three_hidden": sum(layers) + h * h + h,
    }


def memory_counts(config):
    n = config["image_count"]
    d = config["image_feature_dim"]
    b = config["bytes_per_value"]
    batch = config["batch_size"]
    pairs = config["all_pair_count"]
    fused = config["fused_dim"]
    return {
        **deepcopy(config),
        "image_bytes": n * d * b,
        "batch128_bytes": batch * fused * b,
        "project_all_pair_bytes": pairs * fused * b,
    }


def agreement_score(matches):
    """照官方 held-out loop：逐一移除十位回答者中的一位。"""
    answers = [True] * matches + [False] * (10 - matches)
    scores = []
    for held_out in range(10):
        others = answers[:held_out] + answers[held_out + 1:]
        scores.append(min(sum(others) / 3.0, 1.0))
    return float(np.mean(scores))


def metric_examples(config):
    factors = np.asarray(config["sequence_factors"], dtype=float)
    return {
        **deepcopy(config),
        "sequence_prob": np.prod(factors),
        "sequence_nll": -np.log(factors).sum(),
        "vqa_human_matches": [
            {"n": n, "display_formula": min(n / 3, 1), "leave_one_out": agreement_score(n)}
            for n in range(11)
        ],
    }


def build_swap_inputs(cases, color_vectors=None):
    color_vectors = color_vectors or {"red": [1, 0], "blue": [0, 1]}
    colors = list(color_vectors)
    question_vectors = {"left": [1, 0], "right": [0, 1]}
    image = np.array([
        color_vectors[c["left"]] + color_vectors[c["right"]] for c in cases
    ], dtype=float)
    question = np.array([question_vectors[c["question"]] for c in cases], dtype=float)
    d = len(next(iter(color_vectors.values())))
    mean_image = (image[:, :d] + image[:, d:]) / 2
    y = np.array([colors.index(c["answer"]) for c in cases], dtype=int)
    return {
        "question_only": question,
        "image_only": image,
        "unordered_mean_image_plus_question": np.concatenate([mean_image, question], axis=1),
        "full_position_and_question": np.concatenate([image, question], axis=1),
    }, y, colors


def input_group_upper_bound(X, y):
    groups = defaultdict(Counter)
    for row, label in zip(X, y):
        groups[tuple(row)][int(label)] += 1
    return sum(max(counts.values()) for counts in groups.values()) / len(y)


def ablation_examples(config):
    avi = deepcopy(config["avi"])
    avi["visual_gain_pp"] = avi["lstm_cnn"] - avi["lstm_blind"]
    avi["sequential_gain_pp"] = avi["lstm_cnn"] - avi["bow_cnn"]
    coco = deepcopy(config["cocoqa"])
    counts = np.asarray(coco["test_counts"], dtype=float)
    rates = np.asarray(coco["full_rates"], dtype=float)
    coco["weighted"] = np.dot(counts, rates) / counts.sum()
    coco["macro"] = rates.mean()
    coco["train_total"] = sum(coco["train_counts"])
    coco["test_total"] = sum(coco["test_counts"])
    ensemble = deepcopy(config["ensemble"])
    ensemble["average"] = np.asarray(ensemble["models"], dtype=float).mean(axis=0)
    Xs, y, _ = build_swap_inputs(config["swap_cases"])
    return {
        "avi": avi,
        "cocoqa": coco,
        "ensemble": ensemble,
        "swap_cases": deepcopy(config["swap_cases"]),
        "swap_equal_weight_optimal_accuracy": {
            name: input_group_upper_bound(X, y) for name, X in Xs.items()
        },
    }


def prior_example(config):
    products = np.asarray(config["image"]) * np.asarray(config["object_given_color"])
    return {**deepcopy(config), "products": products, "posterior": products / products.sum()}


def io_examples(config):
    image_ids = config["image_ids"]
    row_for_id = {key: i for i, key in enumerate(image_ids)}
    rows = [row_for_id[key] for key in config["question_image_ids"]]
    features = np.asarray(config["image_features"], dtype=float)
    h = np.asarray(config["dropout_h"], dtype=float)
    mask = np.asarray(config["dropout_mask"], dtype=float)
    n = np.asarray(config["batch_counts"], dtype=float)
    losses = np.asarray(config["batch_mean_losses"], dtype=float)
    return {
        **deepcopy(config),
        "gather_rows": rows,
        "gather_features": features[rows],
        "dropout_output": mask * h / config["dropout_keep_probability"],
        "sample_weighted_loss": np.dot(n, losses) / n.sum(),
        "unweighted_batch_mean": losses.mean(),
    }


def calculate_examples(config):
    return plain({
        "bow": bow_example(config["bow"]),
        "embedding": embedding_example(config["embedding"]),
        "regression": regression_step(config["regression"]),
        "classification": classification_step(config["classification"]),
        "params": parameter_counts(config["params"]),
        "memory": memory_counts(config["memory"]),
        "ablations": ablation_examples(config["ablations"]),
        "prior": prior_example(config["prior"]),
        "metrics": metric_examples(config["metrics"]),
        "io": io_examples(config["io"]),
    })


def mlp_loss_grad(params, X, y):
    """矩陣方向：X[n,d]、W1[d,h]、W2[h,k]；loss 是每題平均。"""
    W1, b1, W2, b2 = (params[k] for k in ["W1", "b1", "W2", "b2"])
    hidden = np.tanh(X @ W1 + b1)
    logits = hidden @ W2 + b2
    prob = softmax(logits)
    loss = np.mean(logsumexp(logits) - logits[np.arange(len(y)), y])
    dz = prob.copy()
    dz[np.arange(len(y)), y] -= 1
    dz /= len(y)
    dW2 = hidden.T @ dz
    db2 = dz.sum(axis=0)
    dhidden_input = (dz @ W2.T) * (1 - hidden * hidden)
    dW1 = X.T @ dhidden_input
    db1 = dhidden_input.sum(axis=0)
    grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
    info = {
        "hidden": hidden,
        "logits": logits,
        "prob": prob,
        "predicted_class": prob.argmax(axis=1),
        "accuracy": np.mean(prob.argmax(axis=1) == y),
    }
    return float(loss), grads, info


def train_one(X, y, config):
    rng = np.random.default_rng(config["seed"])
    h, k = config["hidden_dim"], config["num_classes"]
    params = {
        "W1": rng.normal(0, config["initial_scale"], (X.shape[1], h)),
        "b1": np.zeros(h),
        "W2": rng.normal(0, config["initial_scale"], (h, k)),
        "b2": np.zeros(k),
    }
    initial = deepcopy(params)
    epochs = config["epochs"]
    selected = {0, 1, 2, 5, 10, 20, 50, 100, 200, epochs}
    history, snapshots = [], []
    for step in range(epochs + 1):
        loss, grads, info = mlp_loss_grad(params, X, y)
        history.append({
            "step": step,
            "loss": loss,
            "accuracy": info["accuracy"],
            "gradient_norm": np.sqrt(sum(np.sum(g * g) for g in grads.values())),
        })
        if step in selected:
            snapshots.append({
                "step": step, "params": deepcopy(params),
                "grads": deepcopy(grads), "loss": loss, **deepcopy(info),
            })
        if step < epochs:
            for name in params:
                params[name] -= config["learning_rate"] * grads[name]
    return plain({
        "inputs": X, "targets": y, "params_initial": initial,
        "params_final": params, "history": history, "snapshots": snapshots,
        "final_loss": loss, "final_accuracy": info["accuracy"],
        "final_probability": info["prob"],
        "final_predicted_class": info["predicted_class"],
        "input_group_upper_bound": input_group_upper_bound(X, y),
    })


def run_training(config):
    Xs, y, labels = build_swap_inputs(config["cases"], config["color_vectors"])
    model_config = {**config["model"], "num_classes": len(labels)}
    return {
        "config": deepcopy(config),
        "answer_labels": labels,
        "evaluation": "accuracy on the explicitly listed training cases",
        "models": {name: train_one(X, y, model_config) for name, X in Xs.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    result = {
        "config": config,
        "examples": calculate_examples(config["examples"]),
        "training": run_training(config["training"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plain(result), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, row in result["training"]["models"].items():
        print(f"{name}: loss={row['final_loss']:.9f}, accuracy={row['final_accuracy']:.3f}")


if __name__ == "__main__":
    main()

