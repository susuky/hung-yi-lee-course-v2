#!/usr/bin/env python3
"""Redraw the saved HW6 training history; requires matplotlib (training needs only NumPy)."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=HERE / "results" / "training_curve.csv")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    plt.rcParams.update({"font.size": 11, "svg.fonttype": "none"})
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    figure.subplots_adjust(left=0.075, right=0.98, bottom=0.14, top=0.75, wspace=0.25)
    colors = {"BOW+DNN": ("#2357b5", "#648cd1"),
              "tanh RNN": ("#ba4616", "#ed8a4b")}
    for model, palette in colors.items():
        history = sorted((row for row in rows if row["model"] == model),
                         key=lambda row: int(row["epoch"]))
        epochs = [int(row["epoch"]) for row in history]
        for split, color, style in (("train", palette[0], "-"),
                                     ("validation", palette[1], "--")):
            for axis, metric in zip(axes, ("loss", "accuracy")):
                axis.plot(epochs, [float(row[f"{split}_{metric}"]) for row in history],
                          label=f"{model}: {split}", color=color, linestyle=style,
                          linewidth=2.1)
    axes[0].set_title("Binary cross-entropy", loc="left", weight="bold")
    axes[0].set_ylabel("Loss (log scale)")
    axes[0].set_yscale("log")
    axes[1].set_title("Classification accuracy", loc="left", weight="bold")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.04)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.set_xlim(left=0)
        axis.grid(axis="y", alpha=0.2)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    figure.suptitle("Word-order experiment: training history", y=0.97, fontsize=17, weight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91),
                  ncol=4, frameon=False, fontsize=10)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("svg", "webp"):
        output = args.output_dir / f"training_curve.{extension}"
        figure.savefig(output, dpi=100, facecolor="white")
        print(output)
    plt.close(figure)


if __name__ == "__main__":
    main()
