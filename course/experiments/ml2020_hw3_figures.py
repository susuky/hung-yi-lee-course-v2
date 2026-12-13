"""Figures for the ML2020 HW3 follow-along; all values come from saved runs."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageOps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ml2020_hw3_cnn import CLASSES, select_files, confusion_matrix

COLORS = {"cnn4": "#255c99", "cnn2": "#b95034", "dnn": "#5c7a35",
          "raw": "#9c6a15", "augment": "#7c56a3"}
LABELS = {"cnn4": "CNN: 4 conv", "cnn2": "CNN: 2 conv", "dnn": "DNN",
          "raw": "CNN: pixels 0-255", "augment": "CNN: scale + augmentation"}

def save_figure(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    with Image.open(path.with_suffix(".png")) as image:
        image.convert("RGB").save(path.with_suffix(".webp"), quality=92)
    return path.with_suffix(".webp").as_posix()

def make_figures(data_dir, results_dir, figure_dir):
    data_dir, results_dir, figure_dir = map(Path, [data_dir, results_dir, figure_dir])
    results = json.loads((results_dir / "suite.json").read_text(encoding="utf-8"))
    files = [data_dir / "training" / name for name in results["cnn4"]["train_files"]]
    figures = {}
    fig, axes = plt.subplots(3, 4, figsize=(11, 8.4))
    for category, ax in enumerate(axes.flat):
        if category == 11:
            ax.axis("off")
            continue
        path = next(p for p in files if int(p.stem.split("_")[0]) == category)
        with Image.open(path) as image:
            ax.imshow(image.convert("RGB"))
        ax.set_title(f"{category}: {CLASSES[category]}\n{path.name}", fontsize=10)
        ax.axis("off")
    fig.suptitle("Food-11: actual training images", fontsize=16)
    fig.tight_layout()
    figures["classes"] = save_figure(fig, figure_dir / "classes")

    sample = next(p for p in files if int(p.stem.split("_")[0]) == 3)
    with Image.open(sample) as source:
        original = source.convert("RGB").copy()
    resized = original.resize((32, 32), Image.Resampling.BILINEAR)
    panels = [original, resized, ImageOps.mirror(resized),
              resized.rotate(15, resample=Image.Resampling.NEAREST)]
    titles = ["Original RGB", "32 x 32", "Horizontal flip", "+15 degrees"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.7))
    for ax, panel, title in zip(axes, panels, titles):
        ax.imshow(panel)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"Same label 3, different training views: {sample.name}")
    fig.tight_layout()
    figures["augmentation"] = save_figure(fig, figure_dir / "augmentation")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
    rgb = np.asarray(original)
    axes[0].imshow(rgb)
    axes[0].set_title("RGB displayed as RGB")
    axes[1].imshow(rgb[:, :, ::-1])
    axes[1].set_title("BGR array displayed as RGB")
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Channel order travels with the trained checkpoint")
    fig.tight_layout()
    figures["channel_order"] = save_figure(fig, figure_dir / "channel-order")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for key in ["cnn4", "cnn2", "dnn"]:
        history = results[key]["history"]
        epochs = [h["epoch"] for h in history]
        axes[0].plot(epochs, [h["train_accuracy"] * 100 for h in history],
                     color=COLORS[key], label=LABELS[key])
        axes[1].plot(epochs, [h["validation_accuracy"] * 100 for h in history],
                     color=COLORS[key], label=LABELS[key], marker="o", markersize=3)
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=9)
    axes[0].set_title(f'Training: {results["data"]["training_count"]} images')
    axes[1].set_title(f'Validation: {results["data"]["validation_count"]} images')
    fig.tight_layout()
    figures["learning"] = save_figure(fig, figure_dir / "learning")

    keys = ["cnn4", "cnn2", "dnn", "raw", "augment"]
    fig, ax = plt.subplots(figsize=(10.2, 4.5))
    scores = [results[k]["validation"]["accuracy"] * 100 for k in keys]
    ax.barh([LABELS[k] for k in keys], scores, color=[COLORS[k] for k in keys])
    for i, (key, score) in enumerate(zip(keys, scores)):
        n = results[key]["validation"]["count"]
        correct = round(score * n / 100)
        ax.text(score + 0.3, i, f"{score:.2f}% ({correct}/{n}), epoch {results[key]['selected_epoch']}",
                va="center", fontsize=9)
    ax.set_xlim(0, max(scores) + 17)
    ax.set_xlabel("Validation accuracy at the selected checkpoint (%)")
    ax.invert_yaxis()
    fig.tight_layout()
    figures["comparison"] = save_figure(fig, figure_dir / "comparison")

    actual = results["cnn4"]["validation"]["truth"]
    predicted = results["cnn4"]["validation"]["predicted"]
    counts, normalized = confusion_matrix(actual, predicted)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, matrix, title in zip(axes, [counts, normalized], ["Counts", "Row-normalized"]):
        im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=None if title == "Counts" else 1)
        ax.set_xticks(range(11), range(11))
        ax.set_yticks(range(11), range(11))
        for row in range(11):
            for col in range(11):
                text = str(matrix[row, col]) if title == "Counts" else f"{matrix[row, col]:.2f}"
                ax.text(col, row, text, ha="center", va="center", fontsize=7,
                        color="white" if matrix[row, col] > im.norm.vmax * 0.6 else "#17263c")
        ax.set_xlabel("Predicted class ID")
        ax.set_ylabel("True class ID")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"CNN 4 conv, selected epoch {results['cnn4']['selected_epoch']}, {len(actual)} validation images")
    fig.tight_layout()
    figures["confusion"] = save_figure(fig, figure_dir / "confusion")
    errors = [(i, y, p) for i, (y, p) in enumerate(zip(actual, predicted)) if y != p]
    errors = sorted(errors, key=lambda x: (-counts[x[1], x[2]], x[0]))
    picked, seen_pairs = [], set()
    for item in errors:
        pair = item[1:]
        if pair not in seen_pairs:
            picked.append(item)
            seen_pairs.add(pair)
        if len(picked) == 6:
            break
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.7))
    mistake_records = []
    for ax, item in zip(axes.flat, picked):
        i, true, guess = item
        name = results["cnn4"]["validation_files"][i]
        with Image.open(data_dir / "validation" / name) as image:
            ax.imshow(image.convert("RGB"))
        ax.set_title(f"{name}\nTrue {true}: {CLASSES[true]}\nPred {guess}: {CLASSES[guess]}", fontsize=10)
        ax.axis("off")
        mistake_records.append({"file": name, "true": true, "predicted": guess,
                                "pair_count": int(counts[true, guess])})
    for ax in list(axes.flat)[len(picked):]:
        ax.axis("off")
    fig.suptitle("Look at the images behind off-diagonal cells")
    fig.tight_layout()
    figures["mistakes"] = save_figure(fig, figure_dir / "mistakes")
    (results_dir / "mistake-examples.json").write_text(json.dumps(mistake_records, indent=2) + "\n", encoding="utf-8")

    manifest = {"figures": figures, "mistakes": mistake_records,
                "confusion_counts": counts.tolist(), "row_normalized": normalized.tolist()}
    (figure_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
