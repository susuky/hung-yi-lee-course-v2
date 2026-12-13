"""ML 2022 HW3: real Food-11 mini run, mixup, residual connections and TTA."""
from __future__ import annotations
import ast
import copy
import csv
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".qa/image2022-deps"))
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms as T
from torchvision.transforms import functional as TF, InterpolationMode
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = ROOT / "experiments/output/image-classification-2022"
FIG = ROOT / "assets/experiments/image-classification-2022"
NOTEBOOK = ROOT / "sources/code/ml2022-hw03.ipynb"
LEDGER = ROOT / "sources/notes/catalog-image2022-data-20261110.json"
SEED = 6666
TRAIN_TFM = T.Compose([
    T.RandomResizedCrop(128, scale=(0.7, 1.0), ratio=(0.8, 1.25)),
    T.RandomHorizontalFlip(0.5),
    T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.025),
    T.ToTensor(),
])
TEST_TFM = T.Compose([T.Resize((128, 128)), T.ToTensor()])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_official_class(cell_index, class_name):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    source = "".join(notebook["cells"][cell_index]["source"])
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == class_name)
    namespace = {"torch": torch, "nn": nn}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace[class_name], hashlib.sha256(source.encode()).hexdigest()


def augment(image, seed):
    """Same transform sequence as TRAIN_TFM; also return sampled crop/jitter parameters."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        crop = T.RandomResizedCrop.get_params(image, (0.7, 1.0), (0.8, 1.25))
        image = TF.resized_crop(image, *crop, [128, 128], InterpolationMode.BILINEAR, antialias=True)
        flip = bool(torch.rand(1).item() < 0.5)
        if flip:
            image = TF.hflip(image)
        order, brightness, contrast, saturation, hue = T.ColorJitter.get_params(
            [0.85, 1.15], [0.85, 1.15], [0.85, 1.15], [-0.025, 0.025]
        )
        functions = [TF.adjust_brightness, TF.adjust_contrast, TF.adjust_saturation, TF.adjust_hue]
        factors = [brightness, contrast, saturation, hue]
        for index in order.tolist():
            image = functions[index](image, factors[index])
        tensor = TF.to_tensor(image)
    return tensor, {
        "seed": seed, "crop_top_left_height_width": list(crop), "horizontal_flip": flip,
        "jitter_order": order.tolist(), "brightness": brightness, "contrast": contrast,
        "saturation": saturation, "hue": hue, "tensor_sha256": tensor_sha(tensor),
    }


class FoodDataset(Dataset):
    def __init__(self, records, training=False, epoch=0):
        self.records = records
        self.training = training
        self.epoch = epoch
        self.transform_records = {}

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        path = ROOT / record["path"]
        label = -1 if record["split"] == "test" else int(path.stem.split("_", 1)[0])
        if record["label"] is not None:
            assert label == record["label"]
        with Image.open(path) as source:
            image = source.convert("RGB")
            if self.training:
                tensor, metadata = augment(image, 20000 + self.epoch * 1000 + index)
                self.transform_records[index] = {"path": record["path"], **metadata}
            else:
                tensor = TEST_TFM(image)
        return tensor, label, record["path"], path.stem


def buffers(model):
    return {k: v.detach().clone() for k, v in model.named_buffers()}


def unchanged(before, model):
    return all(torch.equal(v, dict(model.named_buffers())[k]) for k, v in before.items())


@torch.no_grad()
def evaluate(model, records, batch_size=4):
    model.eval()
    before = buffers(model)
    loader = DataLoader(FoodDataset(records), batch_size=batch_size, shuffle=False, num_workers=0)
    losses, logits_all, labels_all, paths_all, batch_records = [], [], [], [], []
    for images, labels, paths, ids in loader:
        logits = model(images)
        loss = F.cross_entropy(logits, labels, reduction="none")
        correct = int((logits.argmax(1) == labels).sum())
        batch_records.append({"n": len(labels), "loss_sum": float(loss.sum()), "correct": correct})
        losses.extend(loss.tolist())
        logits_all.extend(logits.tolist())
        labels_all.extend(labels.tolist())
        paths_all.extend(paths)
    predictions = np.asarray(logits_all).argmax(1).tolist()
    count = len(labels_all)
    return {
        "n": count, "loss": math.fsum(losses) / count,
        "accuracy": sum(a == b for a, b in zip(predictions, labels_all)) / count,
        "per_image_losses": losses, "labels": labels_all, "predictions": predictions,
        "paths": paths_all, "logits": logits_all, "batches": batch_records,
        "unweighted_batch_loss": sum(r["loss_sum"] / r["n"] for r in batch_records) / len(batch_records),
        "batchnorm_buffers_unchanged": unchanged(before, model),
    }


@torch.no_grad()
def predict(model, records, batch_size=2):
    model.eval()
    rows, all_logits, sizes = [], [], []
    for images, labels, paths, ids in DataLoader(FoodDataset(records), batch_size=batch_size, shuffle=False):
        logits = model(images)
        predictions = logits.argmax(dim=1).tolist()
        sizes.append(len(predictions))
        rows.extend({"Id": image_id, "Category": p} for image_id, p in zip(ids, predictions))
        all_logits.extend(logits.tolist())
    return {"rows": rows, "logits": all_logits, "batch_sizes": sizes}


def residual_forward(self, x):
    x1 = self.relu(self.cnn_layer1(x))
    x2 = self.relu(self.cnn_layer2(x1) + x1)
    x3 = self.relu(self.cnn_layer3(x2))
    x4 = self.relu(self.cnn_layer4(x3) + x3)
    x5 = self.relu(self.cnn_layer5(x4))
    x6 = self.relu(self.cnn_layer6(x5) + x5)
    return self.fc_layer(x6.flatten(1))


def residual_features(model, x):
    x1 = model.relu(model.cnn_layer1(x))
    x2 = model.relu(model.cnn_layer2(x1) + x1)
    x3 = model.relu(model.cnn_layer3(x2))
    x4 = model.relu(model.cnn_layer4(x3) + x3)
    x5 = model.relu(model.cnn_layer5(x4))
    x6 = model.relu(model.cnn_layer6(x5) + x5)
    return [x1, x2, x3, x4, x5, x6]


def mixup_example():
    logits = torch.tensor([[2., 0., -1.]], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([[0.7, 0., 0.3]], dtype=torch.float64)
    soft_loss = F.cross_entropy(logits, target)
    manual = -(target * logits.log_softmax(1)).sum(1).mean()
    hard0 = F.cross_entropy(logits, torch.tensor([0]))
    hard2 = F.cross_entropy(logits, torch.tensor([2]))
    weighted = 0.7 * hard0 + 0.3 * hard2
    soft_loss.backward()
    expected = logits.detach().softmax(1) - target
    assert torch.allclose(logits.grad, expected, atol=1e-14, rtol=0)
    assert torch.allclose(soft_loss, manual, atol=1e-14, rtol=0)
    assert torch.allclose(soft_loss, weighted, atol=1e-14, rtol=0)
    return {"logits": logits.detach().tolist()[0], "target": target.tolist()[0],
            "probabilities": logits.detach().softmax(1).tolist()[0],
            "soft_cross_entropy": float(soft_loss.detach()), "manual_cross_entropy": float(manual.detach()),
            "weighted_hard_cross_entropy": float(weighted.detach()),
            "hard_class0_cross_entropy": float(hard0.detach()), "hard_class2_cross_entropy": float(hard2.detach()),
            "gradient": logits.grad.tolist()[0], "analytic_gradient": expected.tolist()[0]}


@torch.no_grad()
def tta_predict(model, records):
    model.eval()
    before = buffers(model)
    output = []
    for i, record in enumerate(records):
        with Image.open(ROOT / record["path"]) as source:
            image = source.convert("RGB")
            views = [TEST_TFM(image)]
            metadata = [{"kind": "fixed_resize", "weight": 0.5}]
            for k in range(4):
                tensor, meta = augment(image, 90000 + i * 100 + k)
                views.append(tensor)
                metadata.append({"kind": "augmentation", "weight": 0.125, **meta})
        logits = model(torch.stack(views))
        probabilities = logits.softmax(1)
        weights = torch.tensor([0.5, 0.125, 0.125, 0.125, 0.125])
        merged = (probabilities * weights[:, None]).sum(0)
        output.append({"path": record["path"], "image_id": record["image_id"], "views": metadata,
                       "logits": logits.tolist(), "probabilities": probabilities.tolist(),
                       "merged_probabilities": merged.tolist(), "prediction": int(merged.argmax())})
    return {"items": output, "batchnorm_buffers_unchanged": unchanged(before, model)}


def save_figures(records, augmentation_records, result):
    FIG.mkdir(parents=True, exist_ok=True)
    representatives = [next(r for r in records if r["split"] == "training" and r["label"] == c) for c in range(11)]
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for ax, record in zip(axes.flat, representatives):
        with Image.open(ROOT / record["path"]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"Class {record['label']} | {Path(record['path']).name}", fontsize=10)
        ax.axis("off")
    axes.flat[-1].axis("off")
    fig.suptitle("Food-11: one actual training image from each class", fontsize=15)
    fig.tight_layout()
    fig.savefig(FIG / "food11-real-classes.jpg", dpi=130)
    plt.close(fig)

    source = next(r for r in representatives if r["label"] == 0)
    with Image.open(ROOT / source["path"]) as im:
        original = im.convert("RGB")
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.6))
    axes.flat[0].imshow(original)
    axes.flat[0].set_title("Original | " + Path(source["path"]).name)
    axes.flat[1].imshow(TEST_TFM(original).permute(1, 2, 0))
    axes.flat[1].set_title("Fixed validation view")
    for i, record in enumerate(augmentation_records):
        tensor, actual = augment(original, record["seed"])
        assert actual == record
        axes.flat[i+2].imshow(tensor.permute(1, 2, 0))
        axes.flat[i+2].set_title(f"Train view {i+1} | seed {record['seed']}")
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("One image, six sampled training views", fontsize=15)
    fig.tight_layout(h_pad=3.0)
    fig.savefig(FIG / "food11-six-views.jpg", dpi=130)
    plt.close(fig)

    second = next(r for r in representatives if r["label"] == 2)
    with Image.open(ROOT / second["path"]) as im:
        b = TEST_TFM(im.convert("RGB"))
    a = TEST_TFM(original)
    mixed = 0.7*a + 0.3*b
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, tensor, title in zip(axes, [a, b, mixed], ["Class 0 | weight 0.7", "Class 2 | weight 0.3", "Mixed image | target [0.7, 0, 0.3, ...]"]):
        ax.imshow(tensor.permute(1, 2, 0))
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "food11-mixup.jpg", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    trace = result["training"]["step_trace"]
    axes[0].plot([r["step"] for r in trace], [r["loss"] for r in trace], "o-", color="#276DA6", label="Augmented training batch CE")
    axes[0].set(xlabel="Optimizer update", ylabel="Cross-entropy", title="18 updates on 33 training images")
    axes[0].set_xticks([1, 3, 6, 9, 12, 15, 18])
    axes[0].grid(alpha=0.2)
    axes[0].legend(fontsize=9)
    history = result["training"]["epochs"]
    for key, color, label in [("train_fixed", "#276DA6", "33 training images, fixed view"), ("validation", "#D26A28", "11 held-out images, fixed view")]:
        axes[1].plot([r["epoch"] for r in history], [r[key]["accuracy"] for r in history], "o-", color=color, label=label)
    axes[1].set(xlabel="Completed epoch", ylabel="Accuracy", ylim=(-0.02, 1.02), title="Same deterministic evaluation view")
    axes[1].set_xticks([0, 1, 2])
    axes[1].grid(alpha=0.2)
    axes[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "food11-mini-training.png", dpi=140)
    plt.close(fig)

    example = result["tta"]["items"][0]
    probs = np.asarray(example["probabilities"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    displayed = np.vstack([probs, example["merged_probabilities"]])
    m = axes[0].imshow(displayed, aspect="auto", vmin=0, vmax=float(displayed.max()), cmap="Blues")
    axes[0].set_xticks(range(11))
    axes[0].set_yticks(range(6), ["Fixed x 0.5", "View 1 x 0.125", "View 2 x 0.125", "View 3 x 0.125", "View 4 x 0.125", "Weighted result"])
    axes[0].set(xlabel="Class", title="Test 0001: each view keeps 11 probabilities")
    fig.colorbar(m, ax=axes[0], label="Probability", fraction=0.046)
    contrast = result["aggregation_counterexample"]
    axes[1].bar(["softmax(mean logits)", "mean(softmax logits)"], [contrast["softmax_mean_logits"][0], contrast["mean_probabilities"][0]], color=["#276DA6", "#D26A28"])
    axes[1].axhline(0.5, color="#555555", linestyle="--", linewidth=1)
    axes[1].set(ylim=(0, 1), ylabel="Probability of class 0", title="Three-view counterexample: [5, -2, -2]")
    for i, val in enumerate([contrast["softmax_mean_logits"][0], contrast["mean_probabilities"][0]]):
        axes[1].text(i, val+0.025, f"{val:.6f}", ha="center")
    fig.tight_layout()
    fig.savefig(FIG / "food11-tta.png", dpi=140)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "results.json").exists():
        raise FileExistsError("results.json already exists; use saved outputs for review, do not rerun training.")
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    seed_all(SEED)
    data = json.loads(LEDGER.read_text(encoding="utf-8"))
    records = data["selected_images"]
    for r in records:
        assert sha(ROOT / r["path"]) == r["sha256"]
    selected_hashes = [r["sha256"] for r in records]
    assert len(set(selected_hashes)) == len(selected_hashes)
    split = {s: [r for r in records if r["split"] == s] for s in ["training", "validation", "test"]}
    assert [len(split[s]) for s in split] == [33, 11, 3]
    Classifier, classifier_source_sha = load_official_class(12, "Classifier")
    model = Classifier()
    initial_first = model.cnn[0].weight.detach().clone()
    shape_trace = []
    model.eval()
    with torch.no_grad():
        x = FoodDataset(split["training"])[0][0][None]
        z = x
        for layer in model.cnn:
            z = layer(z)
            if isinstance(layer, nn.MaxPool2d):
                shape_trace.append(list(z.shape))
        shape_trace.extend([list(z.flatten(1).shape), list(model.fc(z.flatten(1)).shape)])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0003, weight_decay=1e-5)
    history = [{"epoch": 0, "train_fixed": evaluate(model, split["training"]), "validation": evaluate(model, split["validation"])}]
    step_trace, all_augmentation_records = [], []
    best, best_key, best_epoch = None, None, None
    for epoch in [1, 2]:
        train_set = FoodDataset(split["training"], training=True, epoch=epoch)
        loader = DataLoader(train_set, batch_size=4, shuffle=True, num_workers=0, drop_last=False,
                            generator=torch.Generator().manual_seed(SEED + epoch))
        model.train()
        for images, labels, paths, ids in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            norm_before_clip = float(nn.utils.clip_grad_norm_(model.parameters(), 10.0))
            optimizer.step()
            record = {"step": len(step_trace)+1, "epoch": epoch, "n": len(labels), "paths": list(paths),
                      "labels": labels.tolist(), "loss": float(loss.detach()),
                      "accuracy": float((logits.argmax(1) == labels).float().mean()),
                      "gradient_norm_before_clip": norm_before_clip}
            step_trace.append(record)
            print(json.dumps({"phase": "update", **{k: record[k] for k in ["step", "epoch", "n", "loss"]}}), flush=True)
        train_eval = evaluate(model, split["training"])
        validation = evaluate(model, split["validation"])
        history.append({"epoch": epoch, "train_fixed": train_eval, "validation": validation})
        all_augmentation_records.extend({"epoch": epoch, **r} for r in train_set.transform_records.values())
        key = (validation["accuracy"], -validation["loss"])
        if best_key is None or key > best_key:
            best_key, best_epoch = key, epoch
            best = copy.deepcopy(model.state_dict())
    assert len(step_trace) == 18
    last_first_delta = float((model.cnn[0].weight.detach() - initial_first).norm())
    config = {"seed": SEED, "device": "cpu", "threads": 2, "epochs": 2, "batch_size": 4,
              "optimizer": "Adam", "learning_rate": 0.0003, "weight_decay": 1e-5, "clip_gradient_norm": 10.0,
              "train_transform": repr(TRAIN_TFM), "valid_transform": repr(TEST_TFM),
              "sample_order_seeds": [SEED+1, SEED+2], "augmentation_seed_formula": "20000 + epoch * 1000 + original_record_index"}
    torch.save({"model": model.state_dict(), "epoch": 2, "config": config,
                "split_paths": {s: [r["path"] for r in rows] for s, rows in split.items()}}, OUT / "last.pt")
    torch.save({"model": best, "epoch": best_epoch, "config": config,
                "split_paths": {s: [r["path"] for r in rows] for s, rows in split.items()}}, OUT / "best.pt")
    model.load_state_dict(best)
    model.eval()
    best_validation = evaluate(model, split["validation"])
    base_prediction = predict(model, split["test"], 2)
    reloaded = Classifier()
    reloaded.load_state_dict(torch.load(OUT / "best.pt", map_location="cpu", weights_only=True)["model"])
    reloaded_prediction = predict(reloaded, split["test"], 2)
    reload_max = float(np.max(np.abs(np.asarray(base_prediction["logits"]) - np.asarray(reloaded_prediction["logits"]))))
    assert reload_max == 0.0
    assert base_prediction["rows"] == reloaded_prediction["rows"]
    with (OUT / "submission-mini.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Id", "Category"])
        writer.writeheader()
        writer.writerows(base_prediction["rows"])
    with (OUT / "submission-mini.csv").open(newline="", encoding="utf-8") as handle:
        loaded_rows = list(csv.DictReader(handle))
    assert [r["Id"] for r in loaded_rows] == ["0001", "1674", "3347"]
    assert [int(r["Category"]) for r in loaded_rows] == [r["Category"] for r in base_prediction["rows"]]

    with Image.open(ROOT / split["training"][0]["path"]) as im:
        image = im.convert("RGB")
    augmentation_examples = []
    for seed in range(101, 107):
        actual, metadata = augment(image, seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            reference = TRAIN_TFM(image)
        assert torch.equal(actual, reference)
        augmentation_examples.append(metadata)
    assert len({r["tensor_sha256"] for r in augmentation_examples}) == 6

    OriginalResidual, residual_source_sha = load_official_class(22, "Residual_Network")
    ResidualWithSkips = type("ResidualWithSkips", (OriginalResidual,), {"forward": residual_forward})
    seed_all(7000)
    residual_model = ResidualWithSkips().eval()
    with torch.no_grad():
        features = residual_features(residual_model, x)
        residual_logits = residual_model(x)
        feature_output = residual_model.fc_layer(features[-1].flatten(1))
        assert torch.equal(feature_output, residual_logits)
        residual_shapes = [list(t.shape) for t in features]
        for n in [2, 4, 6]:
            for p in getattr(residual_model, f"cnn_layer{n}").parameters():
                p.zero_()
        zero_features = residual_features(residual_model, x)
        zero_deltas = [float((zero_features[i+1] - zero_features[i]).abs().max()) for i in [0, 2, 4]]
        assert zero_deltas == [0., 0., 0.]
    residual_parameters = sum(p.numel() for p in residual_model.parameters())
    residual_first_fc_parameters = sum(p.numel() for p in residual_model.fc_layer[0].parameters())
    scalar = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    h = F.relu(2*scalar)
    skip = F.relu(-0.5*h + h)
    plain = F.relu(-0.5*h)
    grad_skip = float(torch.autograd.grad(skip, scalar, retain_graph=True)[0])
    grad_plain = float(torch.autograd.grad(plain, scalar)[0])
    toy_logits = torch.tensor([[5., 0.], [-2., 0.], [-2., 0.]], dtype=torch.float64)
    mean_logits = toy_logits.mean(0)
    mean_probs = toy_logits.softmax(1).mean(0)

    result = {
        "status": "complete", "source_ledger": str(LEDGER.relative_to(ROOT)).replace("\\", "/"),
        "source_ledger_sha256": sha(LEDGER), "notebook_sha256": sha(NOTEBOOK),
        "classifier_source_sha256": classifier_source_sha, "residual_source_sha256": residual_source_sha,
        "runtime": {"torch": torch.__version__, "torchvision": torchvision.__version__, "numpy": np.__version__},
        "config": config, "split_paths": {s: [r["path"] for r in rows] for s, rows in split.items()},
        "selected_image_sha256_unique": True,
        "model": {"parameters": sum(p.numel() for p in model.parameters()),
                  "first_fc_parameters": sum(p.numel() for p in model.fc[0].parameters()),
                  "shape_trace": shape_trace},
        "augmentation_examples": augmentation_examples,
        "training": {"step_trace": step_trace, "epochs": history, "augmentation_records": all_augmentation_records,
                     "best_epoch": best_epoch, "selection_rule": "highest validation accuracy, then lowest validation CE",
                     "best_validation": best_validation, "first_conv_change_l2_after_18_updates": last_first_delta},
        "predictions": {"fixed_view": base_prediction, "reload_max_abs_logit_difference": reload_max,
                        "csv": "experiments/output/image-classification-2022/submission-mini.csv", "csv_sha256": sha(OUT / "submission-mini.csv")},
        "mixup": mixup_example(),
        "residual": {"shape_trace": residual_shapes, "output_shape": list(residual_logits.shape),
                     "parameters": residual_parameters, "first_fc_parameters": residual_first_fc_parameters,
                     "zero_branch_skip_max_differences": zero_deltas,
                     "scalar_example": {"x": 1.5, "h": float(h.detach()), "plain_output": float(plain.detach()),
                                        "skip_output": float(skip.detach()), "plain_gradient": grad_plain, "skip_gradient": grad_skip}},
        "tta": tta_predict(model, split["test"]),
        "aggregation_counterexample": {"logits": toy_logits.tolist(), "mean_logits": mean_logits.tolist(),
                                     "softmax_mean_logits": mean_logits.softmax(0).tolist(), "mean_probabilities": mean_probs.tolist(),
                                     "prediction_by_mean_logits": int(mean_logits.argmax()), "prediction_by_mean_probabilities": int(mean_probs.argmax())},
        "checkpoints": {"best": {"path": "experiments/output/image-classification-2022/best.pt", "sha256": sha(OUT / "best.pt")},
                        "last": {"path": "experiments/output/image-classification-2022/last.pt", "sha256": sha(OUT / "last.pt")}},
        "elapsed_seconds_before_plots": round(time.monotonic() - started, 3),
    }
    save_figures(records, augmentation_examples, result)
    result["figures"] = [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)} for p in sorted(FIG.glob("*"))]
    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    write_json(OUT / "results.json", result)
    print(json.dumps({"phase": "complete", "results": (OUT / "results.json").relative_to(ROOT).as_posix(),
                      "sha256": sha(OUT / "results.json"), "parameters": result["model"]["parameters"],
                      "best_epoch": best_epoch, "best_validation_loss": best_validation["loss"],
                      "best_validation_accuracy": best_validation["accuracy"], "elapsed_seconds": result["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
