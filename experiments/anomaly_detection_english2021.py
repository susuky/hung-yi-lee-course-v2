"""Companion for ML2021 HW8 English: scores, a small AE, and synthetic negatives."""
from __future__ import annotations

import csv
import json
import math
import platform
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from experiments.anomaly_detection_workshop import (
    ConvAE, NpyImages, auc_pairwise, normal_validation_loss,
    procedural_bars, reconstruction_terms, roc_points, train_one_epoch,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/anomaly-detection-english2021"
FIG = ROOT / "assets/figures/anomaly-detection-english2021"


def metric_example(normal_repeats=10):
    scores = np.array([11383., 256676., 862365., 152435., 848171.])
    labels = np.array([0, 1, 1, 0, 0])
    points, auc = roc_points(labels, scores)
    rows = []
    for point in points:
        threshold = point["threshold"]
        prediction = np.zeros(5, dtype=bool) if threshold is None else scores >= threshold
        rows.append({**point, "accuracy": float((prediction == labels).mean())})
    repeats = np.where(labels == 0, normal_repeats, 1)
    y_more = np.repeat(labels, repeats)
    s_more = np.repeat(scores, repeats)
    return {
        "scores": scores.tolist(), "labels": labels.tolist(),
        "descending_ids": np.argsort(-scores).tolist(),
        "threshold_rows": rows, "roc_auc": auc,
        "six_operating_points_mean_accuracy": float(np.mean([r["accuracy"] for r in rows])),
        "pairwise_auc": auc_pairwise(labels, scores),
        "more_normals": {
            "normal_repeats": normal_repeats,
            "normal_count": int((y_more == 0).sum()),
            "anomaly_count": int((y_more == 1).sum()),
            "always_normal_accuracy": float((y_more == 0).mean()),
            "same_scores_auc": auc_pairwise(y_more, s_more),
            "constant_score_auc": auc_pairwise(y_more, np.zeros(len(y_more))),
        },
    }


def score_units():
    pixels = 3 * 64 * 64
    return {
        "pixels": pixels, "maximum_squared_error_per_pixel": 4,
        "mse_upper_bound": 4., "sse_upper_bound": 4 * pixels,
        "l2_upper_bound": math.sqrt(4 * pixels),
        "l2_for_mse_001": math.sqrt(pixels * .01),
        "mse_from_l2_15": 15 ** 2 / pixels,
        "input_output_range": "[-1,1], Tanh decoder",
    }


def prepare_data(n_train=64, n_valid=16, n_test_each=16, seed=2021):
    train = procedural_bars(n_train, seed, "horizontal")
    valid = procedural_bars(n_valid, seed + 1, "horizontal")
    test = np.concatenate([procedural_bars(n_test_each, seed + 2, "horizontal"),
                           procedural_bars(n_test_each, seed + 3, "vertical")])
    labels = np.array([0] * n_test_each + [1] * n_test_each)
    order = np.random.default_rng(seed + 4).permutation(len(test))
    return {
        "train": NpyImages(train), "valid": NpyImages(valid),
        "test": NpyImages(test[order]), "labels": labels[order],
        "seed": seed, "raw_train": train,
    }


def images_from(dataset):
    return torch.stack([dataset[i][0] for i in range(len(dataset))])


def train_autoencoder(data, output_dir, epochs=20, batch_size=8, learning_rate=.001, seed=2021):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = ConvAE()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loader = DataLoader(data["train"], batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed + 5), num_workers=0)
    valid_loader = DataLoader(data["valid"], batch_size=8, shuffle=False, num_workers=0)
    history = []
    best = math.inf
    initial = normal_validation_loss(model, valid_loader)
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, loader, optimizer)
        valid_loss = normal_validation_loss(model, valid_loader)
        history.append({"epoch": epoch, "train_mse": train_loss, "valid_mse": valid_loss})
        checkpoint = {"model": model.state_dict(), "epoch": epoch, "valid_mse": valid_loss,
                      "config": {"batchnorm": False, "score": "l2", "seed": seed}}
        torch.save(checkpoint, output_dir / "last_model.pt")
        if valid_loss < best:
            best = valid_loss
            torch.save(checkpoint, output_dir / "best_model.pt")
    saved = torch.load(output_dir / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"])
    model.eval()
    summary = {
        "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
        "optimizer_updates": epochs * math.ceil(len(data["train"]) / batch_size),
        "parameters": sum(p.numel() for p in model.parameters()),
        "initial_valid_mse": initial, "best_valid_mse": saved["valid_mse"],
        "best_epoch": saved["epoch"], "history": history,
        "checkpoint_selection": "lowest MSE on held-out normal validation images",
    }
    return model, summary


@torch.no_grad()
def evaluate_reconstruction(model, data, quantile=.95):
    model.eval()
    valid_images, test_images = images_from(data["valid"]), images_from(data["test"])
    valid_scores = reconstruction_terms(model(valid_images), valid_images)["l2"].numpy()
    reconstructed = model(test_images)
    terms = reconstruction_terms(reconstructed, test_images)
    scores = terms["l2"].numpy()
    threshold = float(np.quantile(valid_scores, quantile, method="higher"))
    decision = scores > threshold
    labels = data["labels"]
    return {
        "labels": labels.tolist(), "scores": scores.tolist(),
        "test_mse": terms["mse"].tolist(), "valid_scores": valid_scores.tolist(),
        "test_auc": auc_pairwise(labels, scores), "threshold": threshold,
        "quantile": quantile, "decision_rule": "score > threshold",
        "valid_fpr": float((valid_scores > threshold).mean()),
        "test_fpr": float(decision[labels == 0].mean()),
        "test_tpr": float(decision[labels == 1].mean()),
        "normal_mean_l2": float(scores[labels == 0].mean()),
        "anomaly_mean_l2": float(scores[labels == 1].mean()),
        "normal_mean_mse": float(terms["mse"][torch.from_numpy(labels == 0)].mean()),
        "anomaly_mean_mse": float(terms["mse"][torch.from_numpy(labels == 1)].mean()),
    }


@torch.no_grad()
def copy_path_example(model, data, alphas=(0., .5, .9, 1.)):
    """A controlled algebra example: alpha*x+(1-alpha)*AE(x)."""
    images = images_from(data["test"]).double()
    baseline = model(images.float()).double()
    labels = data["labels"]
    rows = []
    for alpha in alphas:
        reconstruction = alpha * images + (1 - alpha) * baseline
        squared = (reconstruction - images).square().flatten(1)
        scores = squared.sum(1).sqrt().numpy()
        rows.append({
            "alpha": alpha, "mse_multiplier": (1 - alpha) ** 2,
            "normal_mse": float(squared.mean(1)[torch.from_numpy(labels == 0)].mean()),
            "anomaly_mse": float(squared.mean(1)[torch.from_numpy(labels == 1)].mean()),
            "auc": auc_pairwise(labels, scores),
        })
    return rows


def bce_one_step(learning_rate=.4):
    logits = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([0., 1.], dtype=torch.float64)
    criterion = nn.BCEWithLogitsLoss()
    before = criterion(logits, labels)
    before.backward()
    gradient = logits.grad.detach().clone()
    with torch.no_grad():
        after_logits = logits - learning_rate * gradient
    return {
        "labels": labels.tolist(), "before_logits": logits.detach().tolist(),
        "before_loss": float(before.detach()), "gradient": gradient.tolist(),
        "learning_rate": learning_rate, "after_logits": after_logits.tolist(),
        "after_probabilities": after_logits.sigmoid().tolist(),
        "after_loss": float(criterion(after_logits, labels)),
    }


class SyntheticClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(8, 8, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 1),
        )

    def forward(self, image):
        return self.layers(image).squeeze(1)


def train_synthetic_classifier(autoencoder, data, noise_std=1., steps=80, learning_rate=.003, seed=2031):
    """Freeze AE, train C on D(E(x))=0 and D(z)=1; score held-out raw images with C."""
    autoencoder.eval()
    normal_images = images_from(data["train"])
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        latent = autoencoder.encoder(normal_images)
        noise = torch.randn(latent.shape, generator=generator) * noise_std
        normal_reconstruction = autoencoder.decoder(latent)
        fake_images = autoencoder.decoder(noise)
    classifier_images = torch.cat([normal_reconstruction, fake_images])
    labels = torch.cat([torch.zeros(len(normal_images)), torch.ones(len(fake_images))])
    torch.manual_seed(seed)
    classifier = SyntheticClassifier()
    optimizer = torch.optim.Adam(classifier.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    history = []
    classifier.train()
    for step in range(1, steps + 1):
        indices = torch.randint(len(classifier_images), (16,), generator=generator)
        output = classifier(classifier_images[indices])
        loss = criterion(output, labels[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    classifier.eval()
    with torch.no_grad():
        train_logits = classifier(classifier_images)
        test_logits = classifier(images_from(data["test"]))
        train_probability = train_logits.sigmoid()
        test_probability = test_logits.sigmoid()
    result = {
        "noise_std": noise_std, "sampling": "independent Normal(0, noise_std^2)",
        "latent_shape": list(latent.shape), "classifier_image_shape": list(classifier_images.shape),
        "normal_count": len(normal_images), "synthetic_anomaly_count": len(fake_images),
        "classifier_parameters": sum(p.numel() for p in classifier.parameters()),
        "steps": steps, "batch_size": 16, "learning_rate": learning_rate,
        "initial_batch_bce": history[0], "last_batch_bce": history[-1],
        "final_full_training_bce": float(criterion(train_logits, labels)),
        "history": history,
        "train_accuracy_at_zero_logit": float(((train_logits >= 0) == labels.bool()).float().mean()),
        "train_auc": auc_pairwise(labels.numpy(), train_logits.numpy()),
        "real_test_auc": auc_pairwise(data["labels"], test_logits.numpy()),
        "test_logits": test_logits.tolist(), "test_probabilities": test_probability.tolist(),
        "mean_train_normal_probability": float(train_probability[:len(normal_images)].mean()),
        "mean_train_fake_probability": float(train_probability[len(normal_images):].mean()),
        "mean_real_normal_probability": float(test_probability[data["labels"] == 0].mean()),
        "mean_real_anomaly_probability": float(test_probability[data["labels"] == 1].mean()),
        "encoded_mean": float(latent.mean()), "encoded_std": float(latent.std(unbiased=False)),
        "random_mean": float(noise.mean()), "random_std": float(noise.std(unbiased=False)),
        "inference_input": "raw normalized test image",
    }
    examples = {
        "original": normal_images[:4], "reconstruction": normal_reconstruction[:4],
        "random_decoded": fake_images[:4],
    }
    return classifier, result, examples


def save_predictions(path, scores):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Id", "Predicted"])
        writer.writerows(enumerate(scores))
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {"rows": len(rows), "columns": list(rows[0]), "first": rows[0], "last": rows[-1]}


def figure_metrics(result, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows = result["threshold_rows"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    axes[0].plot([r["fpr"] for r in rows], [r["tpr"] for r in rows], "o-", color="#0c776f")
    axes[0].fill_between([r["fpr"] for r in rows], [r["tpr"] for r in rows], alpha=.13, color="#0c776f")
    axes[0].plot([0, 1], [0, 1], "--", color="#999")
    axes[0].set(xlim=(-.03, 1.03), ylim=(-.03, 1.06), xlabel="False positive rate",
                ylabel="True positive rate", title=f"ROC area = {result['roc_auc']:.6f}")
    axes[1].bar(np.arange(len(rows)), [r["accuracy"] for r in rows], color="#b9683d")
    axes[1].axhline(result["six_operating_points_mean_accuracy"], linestyle="--", color="#433",
                    label=f"Six-point mean = {result['six_operating_points_mean_accuracy']:.6f}")
    axes[1].set(ylim=(0, 1), xticks=range(6), xlabel="Number predicted as anomaly",
                ylabel="Accuracy", title="Accuracy at the six operating points")
    axes[1].legend(fontsize=9)
    path = directory / "roc-and-accuracy.png"
    fig.savefig(path, dpi=145)
    plt.close(fig)
    return path


def figure_reconstruction(model, data, training, evaluation, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    chosen = np.flatnonzero(data["labels"] == 0)[:2].tolist() + np.flatnonzero(data["labels"] == 1)[:2].tolist()
    images = torch.stack([data["test"][int(i)][0] for i in chosen])
    with torch.no_grad():
        reconstruction = model(images)
    error = (reconstruction - images).square().mean(1)
    fig, axes = plt.subplots(3, 4, figsize=(8.5, 6.5), layout="constrained")
    for col, index in enumerate(chosen):
        axes[0, col].imshow(((images[col] + 1) / 2).permute(1, 2, 0).numpy())
        axes[1, col].imshow(((reconstruction[col] + 1) / 2).permute(1, 2, 0).numpy())
        axes[2, col].imshow(error[col].numpy(), cmap="magma", vmin=0, vmax=float(error.max()))
        axes[0, col].set_title(f"{'Normal' if data['labels'][index] == 0 else 'Anomaly'} Id {index}", fontsize=11)
        axes[2, col].set_xlabel(f"L2 {evaluation['scores'][index]:.2f}")
        for row in range(3):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
    for row, title in enumerate(["Input", "AE reconstruction", "Pixel squared error"]):
        axes[row, 0].set_ylabel(title)
    fig.suptitle("Held-out 64 x 64 images; one common error color scale")
    path = directory / "held-out-reconstruction.png"
    fig.savefig(path, dpi=145)
    plt.close(fig)
    return path


def figure_training(training, copy_rows, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    h = training["history"]
    axes[0].plot([r["epoch"] for r in h], [r["train_mse"] for r in h], label="Normal train")
    axes[0].plot([r["epoch"] for r in h], [r["valid_mse"] for r in h], label="Normal validation")
    axes[0].set(xlabel="Epoch", ylabel="Mean pixel MSE", title="Select the smallest normal validation MSE")
    axes[0].legend(fontsize=9)
    x = [r["alpha"] for r in copy_rows]
    axes[1].plot(x, [r["normal_mse"] for r in copy_rows], "o-", label="Normal MSE")
    axes[1].plot(x, [r["anomaly_mse"] for r in copy_rows], "s-", label="Anomaly MSE")
    axes[1].set(xlabel="Input-copy weight alpha", ylabel="Mean pixel MSE",
                title="Copy more input: both errors shrink")
    axes[1].legend(fontsize=9, loc="upper right")
    for r in copy_rows:
        axes[1].annotate(f"AUC {r['auc']:.2f}", (r["alpha"], r["anomaly_mse"]),
                         xytext=((-24, 29) if .8 <= r["alpha"] < 1 else (0, 9)), textcoords="offset points",
                         ha="center", fontsize=8,
                         arrowprops={"arrowstyle": "-", "lw": .6} if .8 <= r["alpha"] < 1 else None)
    axes[1].margins(x=.12, y=.25)
    path = directory / "training-and-copy-path.png"
    fig.savefig(path, dpi=145)
    plt.close(fig)
    return path


def figure_synthetic(examples, result, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 4, figsize=(8.5, 6.5), layout="constrained")
    for row, key in enumerate(["original", "reconstruction", "random_decoded"]):
        for col in range(4):
            axes[row, col].imshow(((examples[key][col] + 1) / 2).permute(1, 2, 0).numpy().clip(0, 1))
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        axes[row, 0].set_ylabel({"original": "Training normal", "reconstruction": "D(E(x)): label 0",
                                "random_decoded": "D(z): label 1"}[key])
    fig.suptitle(f"Same frozen decoder; random latent standard deviation = {result['noise_std']:g}")
    path = directory / "synthetic-negative-images.png"
    fig.savefig(path, dpi=145)
    plt.close(fig)
    return path


def figure_classifier(result, labels, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    axes[0].plot(range(1, result["steps"] + 1), result["history"], color="#0c776f")
    axes[0].set(xlabel="Classifier update", ylabel="Mini-batch BCE",
                title=f"Synthetic training AUC {result['train_auc']:.4f}")
    labels = np.asarray(labels)
    scores = np.asarray(result["test_logits"])
    bins = np.histogram_bin_edges(scores, bins=8)
    axes[1].hist(scores[labels == 0], bins=bins, alpha=.7, label="Held-out normal", color="#3e829a")
    axes[1].hist(scores[labels == 1], bins=bins, alpha=.7, label="Held-out anomaly", color="#c17741")
    axes[1].set(xlabel="Classifier anomaly logit", ylabel="Image count",
                title=f"Real held-out bar AUC {result['real_test_auc']:.4f}")
    axes[1].legend(fontsize=9)
    path = directory / "synthetic-training-and-held-out-scores.png"
    fig.savefig(path, dpi=145)
    plt.close(fig)
    return path


def run():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    data = prepare_data()
    model, training = train_autoencoder(data, OUT)
    evaluation = evaluate_reconstruction(model, data)
    copy_rows = copy_path_example(model, data)
    classifier, synthetic, examples = train_synthetic_classifier(model, data)
    torch.save({"model": classifier.state_dict(), "noise_std": synthetic["noise_std"]}, OUT / "classifier.pt")
    figures = [
        figure_metrics(metric_example(), FIG),
        figure_reconstruction(model, data, training, evaluation, FIG),
        figure_training(training, copy_rows, FIG),
        figure_synthetic(examples, synthetic, FIG),
        figure_classifier(synthetic, data["labels"], FIG),
    ]
    csv_info = save_predictions(OUT / "mini_predictions.csv", evaluation["scores"])
    restored = ConvAE()
    restored.load_state_dict(torch.load(OUT / "best_model.pt", map_location="cpu", weights_only=True)["model"])
    restored.eval()
    probe = images_from(data["test"])[:3]
    with torch.no_grad():
        reload_difference = float((restored(probe) - model(probe)).abs().max())
    result = {
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "numpy": str(np.__version__), "device": "cpu", "threads": 2},
        "source": "pKMJK2gldiI, official HW08.ipynb; procedural bar experiments",
        "data": {"normal_train": len(data["train"]), "normal_valid": len(data["valid"]),
                 "mixed_test": len(data["test"]), "seed": data["seed"]},
        "metrics": metric_example(), "score_units": score_units(), "training": training,
        "evaluation": evaluation, "input_copy": copy_rows, "bce": bce_one_step(),
        "synthetic_classifier": synthetic, "csv": csv_info,
        "checkpoint_reload_max_difference": reload_difference,
        "figures": [p.relative_to(ROOT).as_posix() for p in figures],
    }
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"training": {k:v for k,v in training.items() if k != "history"},
                      "reconstruction_auc": evaluation["test_auc"],
                      "synthetic_training_auc": synthetic["train_auc"],
                      "synthetic_real_test_auc": synthetic["real_test_auc"],
                      "classifier_loss": synthetic["final_full_training_bce"],
                      "reload_difference": reload_difference, "csv": csv_info}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    run()
