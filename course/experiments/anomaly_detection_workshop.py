"""ML2021 HW8: runnable reconstruction, ROC/AUC, and training examples.

Run from the course project root:
    .qa\\torch-env\\Scripts\\python.exe experiments\\anomaly_detection_workshop.py

The official notebook is kept unchanged. Its model classes and loss are loaded
from cell 22 for the source comparisons. The miniature training data are
procedural 64 x 64 RGB bars; the training loop sees only horizontal bars.
"""
from __future__ import annotations

import ast
import copy
import csv
import json
import math
import platform
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "sources/code/ml2021-hw08.ipynb"
OUT = ROOT / "experiments/output/anomaly-detection-workshop"
FIGURES = ROOT / "assets/experiments/anomaly-detection-workshop"


def source_components():
    notebook = json.loads(SOURCE.read_text(encoding="utf-8"))
    tree = ast.parse("".join(notebook["cells"][22]["source"]))
    wanted = {"fcn_autoencoder", "conv_autoencoder", "VAE", "loss_vae"}
    selected = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                and n.name in wanted]
    namespace = {"torch": torch, "nn": nn, "Variable": torch.autograd.Variable}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), "exec"),
         namespace)
    return {name: namespace[name] for name in wanted}


class NpyImages(Dataset):
    """Return a normalized image and its row index in an HWC npy array."""
    def __init__(self, source, indices=None):
        self.array = (np.load(source, mmap_mode="r", allow_pickle=False)
                      if isinstance(source, (str, Path)) else np.asarray(source))
        if self.array.ndim != 4 or self.array.shape[1:] != (64, 64, 3):
            raise ValueError("Expected (N, 64, 64, 3)")
        self.indices = np.arange(len(self.array)) if indices is None else np.asarray(indices)
        if len(set(map(int, self.indices))) != len(self.indices):
            raise ValueError("Duplicate data indices")
        if len(self.indices) and (self.indices.min() < 0 or self.indices.max() >= len(self.array)):
            raise ValueError("Index outside the original array")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = int(self.indices[item])
        raw = np.array(self.array[index], copy=True)
        if not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 255:
            raise ValueError("This transform expects finite pixels in [0, 255]")
        image = torch.from_numpy(raw).permute(2, 0, 1).float()
        image = 2.0 * image / 255.0 - 1.0
        return image, index


class ConvAE(nn.Module):
    """Three down/up-sampling stages, corresponding to the medium guide."""
    def __init__(self, batchnorm=False):
        super().__init__()
        encoder, decoder = [], []
        for cin, cout in [(3, 12), (12, 24), (24, 48)]:
            encoder.append(nn.Conv2d(cin, cout, 4, stride=2, padding=1))
            if batchnorm:
                encoder.append(nn.BatchNorm2d(cout))
            encoder.append(nn.ReLU())
        for cin, cout in [(48, 24), (24, 12), (12, 3)]:
            decoder.append(nn.ConvTranspose2d(cin, cout, 4, stride=2, padding=1))
            if cout != 3:
                if batchnorm:
                    decoder.append(nn.BatchNorm2d(cout))
                decoder.append(nn.ReLU())
            else:
                decoder.append(nn.Tanh())
        self.encoder, self.decoder = nn.Sequential(*encoder), nn.Sequential(*decoder)
        self.batchnorm = batchnorm

    def forward(self, x):
        return self.decoder(self.encoder(x))


def reconstruction_terms(output, target):
    if output.shape != target.shape:
        raise ValueError(f"Output {tuple(output.shape)} != target {tuple(target.shape)}")
    squared = (output.float() - target.float()).square().flatten(1)
    return {"mse": squared.mean(1), "sse": squared.sum(1),
            "l2": squared.sum(1).sqrt()}


def vae_loss_per_example(reconstruction, target, mu, logvar, beta=1.0):
    reconstruction_loss = reconstruction_terms(reconstruction, target)["mse"]
    kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).flatten(1).sum(1)
    return (reconstruction_loss + beta * kl).mean(), reconstruction_loss, kl


def auc_pairwise(labels, scores):
    y, s = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.shape != y.shape or not np.isfinite(s).all():
        raise ValueError("One finite score per label is required")
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Labels must be 0 or 1")
    positive, negative = s[y == 1], s[y == 0]
    if len(positive) == 0 or len(negative) == 0:
        raise ValueError("AUC requires both normal and anomaly labels")
    comparison = positive[:, None] - negative[None, :]
    return float(((comparison > 0) + 0.5 * (comparison == 0)).mean())


def roc_points(labels, scores):
    """Sweep distinct scores together, so ties use a single threshold."""
    y, s = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    auc_pairwise(y, s)
    n_positive, n_negative = int((y == 1).sum()), int((y == 0).sum())
    points = [{"threshold": None, "tp": 0, "fp": 0, "tpr": 0.0, "fpr": 0.0}]
    for threshold in sorted(set(map(float, s)), reverse=True):
        selected = s >= threshold
        tp = int((selected & (y == 1)).sum())
        fp = int((selected & (y == 0)).sum())
        points.append({"threshold": threshold, "tp": tp, "fp": fp,
                       "tpr": tp / n_positive, "fpr": fp / n_negative})
    area = sum((right["fpr"] - left["fpr"]) *
               (right["tpr"] + left["tpr"]) / 2
               for left, right in zip(points, points[1:]))
    return points, float(area)


def train_one_epoch(model, loader, optimizer, device="cpu"):
    model.train()
    total, count = 0.0, 0
    for images, _ in loader:
        images = images.to(device)
        optimizer.zero_grad(set_to_none=True)
        per_image = reconstruction_terms(model(images), images)["mse"]
        loss = per_image.mean()
        loss.backward()
        optimizer.step()
        total += float(per_image.detach().sum())
        count += len(images)
    if count == 0:
        raise ValueError("Empty training loader")
    return total / count


@torch.no_grad()
def normal_validation_loss(model, loader, device="cpu"):
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    try:
        for images, _ in loader:
            images = images.to(device)
            losses = reconstruction_terms(model(images), images)["mse"]
            total += float(losses.sum())
            count += len(images)
    finally:
        model.train(was_training)
    if count == 0:
        raise ValueError("Empty validation loader")
    return total / count


@torch.no_grad()
def score_images(model, loader, device="cpu", score_kind="l2"):
    was_training = model.training
    model.eval()
    rows = []
    try:
        for images, indices in loader:
            images = images.to(device)
            scores = reconstruction_terms(model(images), images)[score_kind].cpu().tolist()
            rows.extend((int(i), float(s)) for i, s in zip(indices, scores))
    finally:
        model.train(was_training)
    return rows


def write_predictions(path, rows, expected_ids):
    expected_ids = list(map(int, expected_ids))
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError("Expected IDs contain duplicates")
    mapped = {}
    for index, score in rows:
        if index in mapped:
            raise ValueError("Duplicate prediction ID")
        if not math.isfinite(score):
            raise ValueError("Non-finite anomaly score")
        mapped[int(index)] = float(score)
    if set(mapped) != set(expected_ids):
        raise ValueError("Missing or unexpected prediction ID")
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Id", "Predicted"])
        writer.writerows((i, mapped[i]) for i in expected_ids)


def procedural_bars(n, seed, direction="horizontal"):
    rng = np.random.default_rng(seed)
    images = []
    for _ in range(n):
        background = rng.uniform(30, 65)
        image = np.full((64, 64, 3), background, dtype=np.float64)
        position, width = int(rng.integers(18, 44)), int(rng.integers(3, 8))
        color = rng.uniform(170, 235, size=3)
        if direction == "horizontal":
            image[position:position + width, 8:56, :] = color
        elif direction == "vertical":
            image[8:56, position:position + width, :] = color
        else:
            raise ValueError(direction)
        image += rng.normal(0, 2, size=image.shape)
        images.append(np.clip(np.rint(image), 0, 255).astype(np.uint8))
    return np.stack(images)


def trace_shapes(model, images):
    rows, hooks = [], []
    for name, layer in model.named_modules():
        if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            def hook(module, inputs, output, name=name):
                rows.append({"name": name, "kind": type(module).__name__,
                             "input": list(inputs[0].shape), "output": list(output.shape),
                             "parameters": sum(p.numel() for p in module.parameters())})
            hooks.append(layer.register_forward_hook(hook))
    with torch.no_grad():
        result = model(images)
    for hook in hooks:
        hook.remove()
    output = result[0] if isinstance(result, tuple) else result
    return rows, list(output.shape)


def save_figures(model, dataset, labels, curve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGURES.mkdir(parents=True, exist_ok=True)
    selected = np.flatnonzero(labels == 0)[:4].tolist() + np.flatnonzero(labels == 1)[:4].tolist()
    images = torch.stack([dataset[int(i)][0] for i in selected])
    model.eval()
    with torch.no_grad():
        output = model(images)
        scores = reconstruction_terms(output, images)["l2"]
    error = (output - images).square().mean(1).numpy()
    vmax = float(error.max())
    figure, axes = plt.subplots(3, 8, figsize=(15.2, 6.0), layout="constrained")
    for column, index in enumerate(selected):
        axes[0, column].imshow(((images[column] + 1) / 2).permute(1, 2, 0).numpy())
        axes[1, column].imshow(((output[column] + 1) / 2).permute(1, 2, 0).numpy())
        axes[2, column].imshow(error[column], cmap="magma", vmin=0, vmax=vmax)
        axes[0, column].set_title(("Normal" if labels[index] == 0 else "Anomaly") + f" #{index}", fontsize=10)
        axes[2, column].set_xlabel(f"L2 {float(scores[column]):.2f}", fontsize=10)
        for row in range(3):
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
    for row, name in enumerate(["Input", "Reconstruction", "Squared error"]):
        axes[row, 0].set_ylabel(name, fontsize=11)
    figure.suptitle("Procedural 64 x 64 RGB bars: held-out examples", fontsize=14)
    figure.savefig(FIGURES / "toy-reconstructions.png", dpi=150)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(6, 5), layout="constrained")
    axis.plot([p["fpr"] for p in curve], [p["tpr"] for p in curve], marker="o",
              color="#0b766d", linewidth=2, label="Official five-score example: AUC 5/6")
    axis.plot([0, 1], [0, 1], linestyle="--", color="#999999", label="All scores tied: AUC 1/2")
    axis.set(xlabel="False positive rate", ylabel="True positive rate",
             xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), title="Sweep the threshold from high to low")
    axis.legend(fontsize=9, loc="lower right")
    axis.grid(alpha=0.2)
    figure.savefig(FIGURES / "five-image-roc.png", dpi=160)
    plt.close(figure)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(2021)
    original = source_components()
    checks = {"environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                              "numpy": str(np.__version__), "device": "cpu", "threads": 2},
              "source_notebook": "sources/code/ml2021-hw08.ipynb",
              "source_cells": {"models_and_vae_loss": 22, "normalization": 24,
                               "training": [27, 29], "inference": [32, 33]}}
    x = torch.rand(2, 3, 64, 64) * 2 - 1
    models = {"fcn": original["fcn_autoencoder"](), "notebook_cnn": original["conv_autoencoder"](),
              "medium_cnn": ConvAE(), "batchnorm_cnn": ConvAE(True), "notebook_vae": original["VAE"]()}
    shapes = {}
    for name, model in models.items():
        model.eval()
        trace, output_shape = trace_shapes(model, x.flatten(1) if name == "fcn" else x)
        shapes[name] = {"parameters": sum(p.numel() for p in model.parameters()),
                        "layers": trace, "output_shape": output_shape}
    checks["models"] = shapes

    values = torch.tensor([0, 127, 128, 255], dtype=torch.uint8)
    checks["normalization"] = {"pixels": values.tolist(), "normalized": (2 * values.float() / 255 - 1).tolist(),
                               "nchw_image_shape": [3, 64, 64], "elements_per_image": 12288,
                               "original_saved_train_shape": [140001, 64, 64, 3],
                               "original_saved_test_shape": [19999, 64, 64, 3],
                               "raw_bytes_if_uint8": 140001 * 12288,
                               "full_float32_bytes": 140001 * 12288 * 4,
                               "batch10000_float32_input_MiB": 10000 * 12288 * 4 / 2**20}
    error = torch.tensor([[0, 1, -1, 0], [0, 2, -2, 0], [0, .5, -.5, 0]], dtype=torch.float32)
    terms = reconstruction_terms(error, torch.zeros_like(error))
    checks["score_units"] = {key: value.tolist() for key, value in terms.items()}
    checks["score_units"]["rank_low_to_high"] = {key: value.argsort().tolist() for key, value in terms.items()}
    checks["different_image_sizes"] = {"four_pixels_error1": {"sse": 4.0, "mse": 1.0},
                                      "hundred_pixels_error0_3": {"sse": 9.0, "mse": .09}}

    scores = np.array([11383, 256676, 862365, 152435, 848171], dtype=np.float64)
    labels = np.array([0, 1, 1, 0, 0])
    curve, area = roc_points(labels, scores)
    checks["official_auc_example"] = {
        "ids": list(range(5)), "scores": scores.tolist(), "labels": labels.tolist(),
        "descending_ids": np.argsort(-scores).tolist(), "roc": curve, "roc_area": area,
        "pairwise_auc": auc_pairwise(labels, scores), "positive_negative_pairs": 6,
        "winning_pairs": 5, "tied_pairs": 0,
        "sqrt_auc": auc_pairwise(labels, np.sqrt(scores)),
        "scale_down_auc": auc_pairwise(labels, scores * .001),
        "reversed_auc": auc_pairwise(labels, -scores),
        "threshold500000_binary_auc": auc_pairwise(labels, scores >= 500000),
        "all_tied_auc": auc_pairwise(labels, np.ones(5))}
    assert abs(area - 5 / 6) < 1e-12
    checks["batch_score_normalization"] = {
        "scores": [1, 2, 10, 11], "labels": [0, 0, 1, 1],
        "original_auc": auc_pairwise([0, 0, 1, 1], [1, 2, 10, 11]),
        "per_batch_minmax_scores": [0, 1, 0, 1],
        "per_batch_minmax_auc": auc_pairwise([0, 0, 1, 1], [0, 1, 0, 1])}
    try:
        auc_pairwise([0, 0], [1, 2])
    except ValueError:
        checks["normal_only_auc_rejected"] = True

    mu, logvar = torch.tensor([[1.0], [2.0]]), torch.zeros(2, 1)
    target, reconstruction = torch.zeros(2, 1), torch.tensor([[1.0], [3.0]])
    raw_2 = original["loss_vae"](reconstruction, target, mu, logvar, nn.MSELoss())
    raw_4 = original["loss_vae"](reconstruction.repeat(2, 1), target.repeat(2, 1),
                                 mu.repeat(2, 1), logvar.repeat(2, 1), nn.MSELoss())
    corrected_2, rec, kl = vae_loss_per_example(reconstruction, target, mu, logvar)
    corrected_4, _, _ = vae_loss_per_example(reconstruction.repeat(2, 1), target.repeat(2, 1),
                                            mu.repeat(2, 1), logvar.repeat(2, 1))
    checks["vae_batch_reduction"] = {"mse_per_example": rec.tolist(), "kl_per_example": kl.tolist(),
                                    "original_B2": float(raw_2), "original_repeated_B4": float(raw_4),
                                    "per_example_B2": float(corrected_2),
                                    "per_example_repeated_B4": float(corrected_4), "beta": 1.0}
    vae = models["notebook_vae"]
    with torch.no_grad():
        first, m, lv = vae(x)
        second, _, _ = vae(x)
        mean_first, mean_second = vae.decode(m), vae.decode(m)
    checks["vae_eval_sampling"] = {
        "mu_shape": list(m.shape), "logvar_shape": list(lv.shape),
        "minimum_mu": float(m.min()), "minimum_logvar": float(lv.min()),
        "minimum_std": float((lv / 2).exp().min()),
        "two_eval_recon_max_difference": float((first - second).abs().max()),
        "first_l2": reconstruction_terms(first, x)["l2"].tolist(),
        "second_l2": reconstruction_terms(second, x)["l2"].tolist(),
        "decode_mu_repeat_difference": float((mean_first - mean_second).abs().max()),
        "source_noise_device_rule": "torch.cuda.is_available(), independent of input.device"}
    black = torch.tensor(-1.0)
    checks["resnet_output_range"] = {
        "normalized_black": float(black),
        "sigmoid_minus20": float(torch.sigmoid(torch.tensor(-20.0))),
        "sigmoid_black_squared_error": float((torch.sigmoid(torch.tensor(-20.0)) - black).square()),
        "tanh_minus20_black_squared_error": float((torch.tanh(torch.tensor(-20.0)) - black).square()),
        "scope": "Source Resnet sigmoid output range; no torchvision Resnet training executed"}
    checks["epoch_average"] = {"samples": 140001, "batch_size": 10000, "full_batches": 14, "tail": 1,
                               "full_batch_mean": .01, "tail_mean": 1.0,
                               "unweighted_mean_of_batches": (14 * .01 + 1) / 15,
                               "sample_weighted_mean": (140000 * .01 + 1) / 140001}
    bn_base = ConvAE(True)
    same_image, companion = x[:1], torch.full_like(x[:1], .9)
    with torch.no_grad():
        solo = copy.deepcopy(bn_base).train()(same_image)
        together = copy.deepcopy(bn_base).train()(torch.cat([same_image, companion]))[:1]
        eval_solo = copy.deepcopy(bn_base).eval()(same_image)
        eval_together = copy.deepcopy(bn_base).eval()(torch.cat([same_image, companion]))[:1]
    checks["batchnorm"] = {"train_mode_recon_max_difference": float((solo - together).abs().max()),
                           "eval_mode_recon_max_difference": float((eval_solo - eval_together).abs().max())}

    train_array = procedural_bars(64, 2021)
    valid_array = procedural_bars(16, 2022)
    test_array = np.concatenate([procedural_bars(16, 2023),
                                 procedural_bars(16, 2024, "vertical")])
    test_labels = np.array([0] * 16 + [1] * 16)
    order = np.random.default_rng(2025).permutation(len(test_array))
    test_array, test_labels = test_array[order], test_labels[order]
    for name, array in [("normal-train.npy", train_array), ("normal-valid.npy", valid_array),
                        ("mixed-test.npy", test_array)]:
        np.save(OUT / name, array)
    train_set, valid_set, test_set = [NpyImages(OUT / name) for name in
                                     ["normal-train.npy", "normal-valid.npy", "mixed-test.npy"]]
    generator = torch.Generator().manual_seed(2026)
    train_loader = DataLoader(train_set, batch_size=8, shuffle=True, generator=generator, num_workers=0)
    valid_loader = DataLoader(valid_set, batch_size=8, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=7, shuffle=False, num_workers=0)
    torch.manual_seed(2021)
    model = ConvAE()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    initial_valid = normal_validation_loss(model, valid_loader)
    history, best_loss, best_epoch = [], math.inf, None
    for epoch in range(1, 21):
        train_loss = train_one_epoch(model, train_loader, optimizer)
        valid_loss = normal_validation_loss(model, valid_loader)
        history.append({"epoch": epoch, "train_mse": train_loss, "normal_valid_mse": valid_loss})
        if valid_loss < best_loss:
            best_loss, best_epoch = valid_loss, epoch
            torch.save({"model": copy.deepcopy(model.state_dict()),
                        "optimizer": copy.deepcopy(optimizer.state_dict()),
                        "epoch": epoch, "normal_valid_mse": valid_loss,
                        "config": {"model": "ConvAE", "batchnorm": False, "channels": [3, 12, 24, 48],
                                   "input": "HWC [0,255] -> CHW float32 [-1,1]", "score": "l2"},
                        "generator_state": generator.get_state(),
                        "torch_rng_state": torch.get_rng_state()},
                       OUT / "best_model.pt")
    checkpoint = torch.load(OUT / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    rows = score_images(model, test_loader)
    ordered_scores = np.array([dict(rows)[i] for i in range(len(test_set))])
    test_auc = auc_pairwise(test_labels, ordered_scores)
    normal_scores = np.array([s for _, s in score_images(model, valid_loader)])
    threshold = float(np.quantile(normal_scores, .95, method="higher"))
    decisions = ordered_scores > threshold
    write_predictions(OUT / "mini_predictions.csv", reversed(rows), range(len(test_set)))
    restored = ConvAE(checkpoint["config"]["batchnorm"])
    restored.load_state_dict(checkpoint["model"])
    restored.eval()
    probe = torch.stack([test_set[i][0] for i in range(3)])
    with torch.no_grad():
        reload_difference = float((restored(probe) - model(probe)).abs().max())
    scores_bs1 = dict(score_images(model, DataLoader(test_set, batch_size=1, shuffle=False)))
    batch_difference = max(abs(scores_bs1[i] - dict(rows)[i]) for i in range(len(test_set)))
    duplicate_rejected = missing_rejected = False
    try:
        write_predictions(OUT / "invalid.csv", rows + rows[:1], range(len(test_set)))
    except ValueError:
        duplicate_rejected = True
    try:
        write_predictions(OUT / "invalid.csv", rows[:-1], range(len(test_set)))
    except ValueError:
        missing_rejected = True
    checks["mini_experiment"] = {
        "data": "procedural horizontal bars: normal; vertical bars: anomaly",
        "train_normals": 64, "validation_normals": 16, "test_normals": 16, "test_anomalies": 16,
        "image_shape": [64, 64, 3], "data_dtype": str(train_array.dtype), "seed": 2021,
        "epochs": 20, "optimizer_updates": 160, "batch_size": 8, "lr": .001,
        "parameters": sum(p.numel() for p in model.parameters()),
        "checkpoint_selection": "lowest mean pixel MSE on 16 held-out normal images",
        "initial_normal_valid_mse": initial_valid, "best_epoch": best_epoch,
        "best_normal_valid_mse": best_loss, "history": history,
        "test_labels_by_original_id": test_labels.tolist(), "test_scores_by_original_id": ordered_scores.tolist(),
        "test_auc": test_auc, "identity_reconstruction_auc": auc_pairwise(test_labels, np.zeros(32)),
        "threshold_from_normal_valid": threshold, "threshold_quantile": .95,
        "decision_rule": "score > threshold",
        "normal_valid_empirical_fpr": float((normal_scores > threshold).mean()),
        "test_fpr": float(decisions[test_labels == 0].mean()),
        "test_tpr": float(decisions[test_labels == 1].mean()),
        "checkpoint_reload_recon_max_difference": reload_difference,
        "batch1_vs_batch7_score_max_difference": batch_difference,
        "csv_input_rows_reversed": True, "csv_ids_restored": list(range(len(test_set))),
        "duplicate_id_rejected": duplicate_rejected, "missing_id_rejected": missing_rejected}
    save_figures(model, test_set, test_labels, curve)
    checks["figures"] = ["assets/experiments/anomaly-detection-workshop/toy-reconstructions.png",
                         "assets/experiments/anomaly-detection-workshop/five-image-roc.png"]
    (OUT / "checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                     encoding="utf-8")
    print(json.dumps({"passed": True, "model_parameters": {k: v["parameters"] for k, v in shapes.items()},
                      "auc": area, "mini_best_epoch": best_epoch, "mini_valid_mse": best_loss,
                      "mini_test_auc": test_auc, "output": str((OUT / "checks.json").relative_to(ROOT))},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    run()
