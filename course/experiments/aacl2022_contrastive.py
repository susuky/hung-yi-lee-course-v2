"""AACL 2022 Part 3: small, explicit calculations for sentence representations."""
from pathlib import Path
import json
import platform
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/aacl2022-contrastive"
FIGURES = ROOT / "assets/experiments/aacl2022-contrastive"


def normalize_rows(x):
    x = np.asarray(x, dtype=float)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def contrastive_row(scores, tau, target=0):
    scores = np.asarray(scores, dtype=float)
    logits = scores / tau
    exps = np.exp(logits - logits.max())
    probabilities = exps / exps.sum()
    labels = np.zeros(len(scores))
    labels[target] = 1
    return {
        "scores": scores.tolist(), "temperature": float(tau),
        "probabilities": probabilities.tolist(),
        "loss": float(-np.log(probabilities[target])),
        "gradient_wrt_scores": ((probabilities - labels) / tau).tolist(),
    }


def unit_circle(degrees):
    radians = np.deg2rad(np.asarray(degrees, dtype=float))
    return np.stack([np.cos(radians), np.sin(radians)], axis=1)


def geometry_example(anchor_angles, positive_angles):
    anchor = unit_circle(anchor_angles)
    positive = unit_circle(positive_angles)
    distances = ((anchor[:, None] - anchor[None, :]) ** 2).sum(axis=-1)
    off_diagonal = ~np.eye(len(anchor), dtype=bool)
    return {
        "anchor_angles": anchor_angles, "positive_angles": positive_angles,
        "anchors": anchor.tolist(), "positives": positive.tolist(),
        "alignment": float(((anchor - positive) ** 2).sum(axis=1).mean()),
        "uniformity": float(np.log(np.exp(-2 * distances[off_diagonal]).mean())),
        "uniformity_estimator": "mean over ordered distinct pairs, excluding self-pairs",
    }


def rank_vector(ranks):
    ranks = np.asarray(ranks, dtype=float)
    return (ranks - ranks.mean()) / (np.sqrt(len(ranks)) * ranks.std(ddof=0))


def calculations():
    temperatures = [0.05, 0.1, 0.2, 0.5, 1.0]
    rows = [contrastive_row([0.8, 0.6, 0.0], tau) for tau in temperatures]
    z1 = np.eye(3)
    z2 = np.array([[0.8, 0.6, 0.0], [0.0, 0.8, 0.6], [0.6, 0.0, 0.8]])
    score_matrix = z1 @ z2.T
    batch_rows = [contrastive_row(score_matrix[i], 0.1, i) for i in range(3)]
    geometry = {
        "Collapsed": geometry_example([0, 0, 0], [0, 0, 0]),
        "Narrow cone": geometry_example([0, 5, 10], [2, 7, 12]),
        "Spread, aligned": geometry_example([0, 120, 240], [2, 122, 242]),
        "Spread, wrong pairs": geometry_example([0, 120, 240], [120, 240, 360]),
    }
    raw = np.array([[12., 1.], [12., -1.], [8., 1.], [8., -1.]])
    mean = raw.mean(axis=0)
    centered = raw - mean
    covariance = centered.T @ centered / len(raw)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    whitening_matrix = eigenvectors @ np.diag(eigenvalues ** -0.5) @ eigenvectors.T
    whitened = centered @ whitening_matrix
    rank_inputs = np.array([[1, 2, 3, 4, 5], [1, 3, 2, 4, 5], [5, 4, 3, 2, 1]], dtype=float)
    normalized_ranks = np.stack([rank_vector(row) for row in rank_inputs])
    target_similarity = normalized_ranks @ normalized_ranks.T
    student_similarity = np.array([[1., .7, .2], [.7, 1., .1], [.2, .1, 1.]])
    rank_mse = float(((target_similarity - student_similarity) ** 2).mean())
    filter_ranks = np.vstack([rank_inputs, [1, 3, 4, 2, 5]])
    filter_u = np.stack([rank_vector(row) for row in filter_ranks])
    filter_targets = filter_u @ filter_u.T
    filter_students = np.array([[1., 0., 0.], [0., 1., 0.], [-1., 0., 0.], [.4, .8, np.sqrt(.2)]])
    filter_predictions = filter_students @ filter_students.T
    keep = (filter_targets >= .5) & (filter_targets <= .8)
    filtered_mse = float(((filter_targets - filter_predictions)[keep] ** 2).mean())
    prompt_a, template_a = np.array([3., 2., 1.]), np.array([1., 1., 0.])
    prompt_b, template_b = np.array([2., 4., 1.]), np.array([0., 3., 0.])
    prompt_raw = normalize_rows([prompt_a, prompt_b])
    prompt_denoised = normalize_rows([prompt_a - template_a, prompt_b - template_b])
    q = np.array([.1, .8, .2, .1])
    y = np.array([0., 1., 0., 0.])
    token_losses = -(y * np.log(q) + (1-y) * np.log(1-q))
    return {
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "device": "cpu"},
        "provenance": "All vector coordinates and token probabilities below are specified teaching examples.",
        "temperature_rows": rows,
        "batch": {"z1": z1.tolist(), "z2": z2.tolist(), "scores": score_matrix.tolist(),
                  "row_probabilities": [r["probabilities"] for r in batch_rows],
                  "mean_loss": float(np.mean([r["loss"] for r in batch_rows]))},
        "false_negative": contrastive_row([1, 1, 0], .1),
        "all_identical": contrastive_row([1, 1, 1], .1),
        "geometry": geometry,
        "whitening": {"raw": raw.tolist(), "mean": mean.tolist(), "covariance": covariance.tolist(),
                      "matrix": whitening_matrix.tolist(), "whitened": whitened.tolist(),
                      "cosine_before": (normalize_rows(raw) @ normalize_rows(raw).T).tolist(),
                      "cosine_after": (normalize_rows(whitened) @ normalize_rows(whitened).T).tolist()},
        "ranks": {"corpus_order": ["a", "b", "c", "d", "e"], "ranks": rank_inputs.tolist(),
                  "normalized": normalized_ranks.tolist(), "target_similarity": target_similarity.tolist(),
                  "raw_rank_cosine_first_reverse": float(normalize_rows(rank_inputs)[0] @ normalize_rows(rank_inputs)[2]),
                  "student_similarity": student_similarity.tolist(), "rank_mse": rank_mse,
                  "filtered_example": {"ranks": filter_ranks.tolist(), "target_similarity": filter_targets.tolist(),
                                       "student_vectors": filter_students.tolist(), "student_similarity": filter_predictions.tolist(),
                                       "retained_pairs": np.argwhere(keep).tolist(), "rank_mse": filtered_mse,
                                       "thresholds": [.5, .8], "lambda_rank": .05, "contrastive_loss": .002,
                                       "combined_max_loss": max(.05 * filtered_mse, .002)}},
        "prompt_denoising": {"h_a": prompt_a.tolist(), "template_a": template_a.tolist(),
                             "h_b": prompt_b.tolist(), "template_b": template_b.tolist(),
                             "denoised_a": (prompt_a-template_a).tolist(),
                             "denoised_b": (prompt_b-template_b).tolist(),
                             "cosine_before": float(prompt_raw[0] @ prompt_raw[1]),
                             "cosine_after": float(prompt_denoised[0] @ prompt_denoised[1])},
        "replaced_token_detection": {"original": ["這", "不", "是", "問題"],
                                      "edited": ["這", "就", "是", "問題"],
                                      "masked_positions": [0, 1, 1, 0],
                                      "changed_labels": y.tolist(), "probability_changed": q.tolist(),
                                      "token_losses": token_losses.tolist(),
                                      "sum_loss": float(token_losses.sum()),
                                      "mean_loss": float(token_losses.mean())},
    }


def torch_step():
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(1)
    torch.manual_seed(20221120)
    model = nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Dropout(.1), nn.Linear(6, 3))
    optimizer = torch.optim.SGD(model.parameters(), lr=.05)
    inputs = torch.eye(4)[:3]
    model.train()
    h1 = model(inputs)
    h2 = model(inputs)
    z1 = F.normalize(h1, dim=1)
    z2 = F.normalize(h2, dim=1)
    logits = z1 @ z2.T / .1
    labels = torch.arange(len(inputs))
    loss = F.cross_entropy(logits, labels)
    before = model[0].weight.detach().clone()
    optimizer.zero_grad()
    loss.backward()
    gradient_norm = model[0].weight.grad.norm().item()
    optimizer.step()
    changed = (model[0].weight.detach() - before).abs().max().item()
    model.eval()
    with torch.no_grad():
        evaluation_difference = (model(inputs)-model(inputs)).abs().max().item()
    return {"torch": torch.__version__, "seed": 20221120, "input_shape": list(inputs.shape),
            "h1": h1.detach().tolist(), "h2": h2.detach().tolist(),
            "training_view_max_difference": (h1-h2).abs().max().item(),
            "logits": logits.detach().tolist(), "targets": labels.tolist(), "loss": loss.item(),
            "first_weight_gradient_norm": gradient_norm, "first_weight_max_update": changed,
            "eval_repeated_forward_max_difference": evaluation_difference}


def figures(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11})
    taus = [x["temperature"] for x in result["temperature_rows"]]
    probs = np.array([x["probabilities"] for x in result["temperature_rows"]])
    fig, ax = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
    for i, (label, color, marker) in enumerate([
        ("Positive: cosine 0.8", "#176b5a", "o"),
        ("Hard negative: cosine 0.6", "#a9492b", "s"),
        ("Easy negative: cosine 0.0", "#4b69a0", "^")]):
        ax.plot(taus, probs[:, i], marker=marker, label=label, color=color)
    ax.set(xscale="log", xlabel="Temperature", ylabel="Softmax probability",
           title="One anchor, three candidate sentences", ylim=(-.02, 1.02))
    ax.set_xticks(taus, [str(t) for t in taus])
    ax.grid(axis="y", alpha=.2)
    ax.legend()
    fig.savefig(FIGURES / "temperature.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.4), layout="constrained")
    theta = np.linspace(0, 2*np.pi, 300)
    for ax, (name, data) in zip(axes.flat, result["geometry"].items()):
        ax.plot(np.cos(theta), np.sin(theta), color="#b8bdc7", linewidth=1)
        a, p = np.array(data["anchors"]), np.array(data["positives"])
        for i, color in enumerate(["#176b5a", "#a9492b", "#4b69a0"]):
            ax.plot([a[i,0],p[i,0]], [a[i,1],p[i,1]], color=color, alpha=.7)
            ax.scatter(*a[i], color=color, marker="o", s=65+i*18, facecolors="none")
            ax.scatter(*p[i], color=color, marker="x", s=48)
        ax.set_title(f'{name}\nalignment={data["alignment"]:.4f}; uniformity={data["uniformity"]:.4f}')
        ax.set(xlim=(-1.2,1.2), ylim=(-1.2,1.2), aspect="equal")
        ax.set_xticks([-1,0,1]); ax.set_yticks([-1,0,1])
        ax.grid(alpha=.15)
    fig.suptitle("Specified unit vectors: circles are anchors; crosses are their positive views")
    fig.savefig(FIGURES / "alignment-uniformity.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    for ax, title, coords in zip(axes, ["Before: common direction", "After centering and whitening"],
                                  [result["whitening"]["raw"], result["whitening"]["whitened"]]):
        points = np.array(coords)
        for i, (xy, color) in enumerate(zip(points, ["#176b5a", "#a9492b", "#4b69a0", "#6e4d87"])):
            ax.scatter(*xy, s=70, color=color)
            ax.annotate(chr(65+i), xy, xytext=(6,6), textcoords="offset points")
            ax.plot([0,xy[0]], [0,xy[1]], color=color, alpha=.4)
        ax.set_title(title); ax.axhline(0,color="gray",lw=.6); ax.axvline(0,color="gray",lw=.6)
        ax.set_aspect("equal"); ax.grid(alpha=.15)
    axes[0].set(xlim=(-.5,13),ylim=(-2.2,2.2))
    axes[1].set(xlim=(-1.5,1.5),ylim=(-1.5,1.5))
    fig.savefig(FIGURES / "whitening.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = calculations()
    result["torch_single_step"] = torch_step()
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    figures(result)
    print(json.dumps({"result": str(OUT / "results.json"),
                      "row_tau_0.1": result["temperature_rows"][1],
                      "batch_mean_loss": result["batch"]["mean_loss"],
                      "rank_mse": result["ranks"]["rank_mse"],
                      "rtd_mean_loss": result["replaced_token_detection"]["mean_loss"],
                      "torch_loss": result["torch_single_step"]["loss"],
                      "torch_weight_update": result["torch_single_step"]["first_weight_max_update"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
