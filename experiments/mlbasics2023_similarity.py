"""Compare three 2x2 images using pixels and an author-chosen row-sum representation."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/mlbasics2023-similarity"
FIG = ROOT / "assets/figures/mlbasics2023-similarity"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

images = {
    "A": np.array([[1, 0], [1, 0]], dtype=int),
    "B": np.array([[0, 1], [0, 1]], dtype=int),
    "C": np.array([[1, 1], [0, 0]], dtype=int),
}
representations = {name: image.sum(axis=1) for name, image in images.items()}
pairs = [("A", "B"), ("A", "C")]
pixel_distances = [int(np.square(images[a] - images[b]).sum()) for a, b in pairs]
row_distances = [int(np.square(representations[a] - representations[b]).sum()) for a, b in pairs]
result = {
    "method": "Author-chosen row-sum representation; no pretrained model is used.",
    "images": {name: image.tolist() for name, image in images.items()},
    "representation": "r(I)[i] = sum_j I[i,j]",
    "row_sums": {name: vector.tolist() for name, vector in representations.items()},
    "distance": "sum of squared coordinate differences",
    "comparisons": [
        {"pair": f"{a}-{b}", "pixel_distance": p, "row_sum_distance": r}
        for (a, b), p, r in zip(pairs, pixel_distances, row_distances)
    ],
    "retained_information": "Number of bright pixels in each row.",
    "discarded_information": "Column positions of bright pixels within a row.",
}
(OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
fig = plt.figure(figsize=(11, 7.7), facecolor="white")
grid = fig.add_gridspec(2, 6, height_ratios=[1.15, 1], hspace=0.75, wspace=1.0)
cmap = ListedColormap(["#eef2f4", "#087e8b"])
labels = {"A": "left column", "B": "right column", "C": "top row"}
for index, (name, pixels) in enumerate(images.items()):
    ax = fig.add_subplot(grid[0, 2*index:2*index+2])
    ax.imshow(pixels, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(pixels[row, col]), ha="center", va="center",
                    fontsize=23, weight="bold",
                    color="white" if pixels[row, col] else "#263744")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xticks([0.5], minor=True); ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color="white", linewidth=4)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"{name}: {labels[name]}", fontsize=15, pad=12)
    ax.text(0.5, -0.14, f"r({name}) = {representations[name].tolist()}",
            transform=ax.transAxes, ha="center", va="top", fontsize=14)

pair_labels = ["A-B", "A-C"]
for columns, values, title, color in [
    (slice(0, 3), pixel_distances, "Squared pixel distance", "#315bb8"),
    (slice(3, 6), row_distances, "Squared row-sum distance", "#087e8b"),
]:
    ax = fig.add_subplot(grid[1, columns])
    y = np.arange(2)
    ax.barh(y, values, height=0.48, color=color)
    ax.set_yticks(y, pair_labels, fontsize=13)
    ax.invert_yaxis()
    ax.set_xlim(0, 4.65)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_title(title, fontsize=15, pad=14)
    for pos, value in zip(y, values):
        if value == 0:
            ax.scatter([0], [pos], s=55, color=color, zorder=3, clip_on=False)
        ax.text(value + 0.10, pos, str(value), va="center", fontsize=15, weight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.18)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#cbd4dc")
    ax.spines["bottom"].set_color("#cbd4dc")
    ax.set_xlabel("Sum of squared differences", labelpad=9)

fig.suptitle("Three images, two ways to describe them", fontsize=20, y=0.98, weight="bold")
fig.text(0.5, 0.49, "Chosen representation: count bright pixels in each row",
         ha="center", fontsize=12, color="#374b57")
fig.subplots_adjust(left=0.08, right=0.96, top=0.89, bottom=0.09)
path = FIG / "01-pixels-and-row-sums.png"
fig.savefig(path, dpi=150, facecolor="white")
plt.close(fig)
print(json.dumps({"results": str((OUT / "results.json").relative_to(ROOT)),
                  "figure": str(path.relative_to(ROOT)),
                  "pixel_distances": pixel_distances,
                  "row_sum_distances": row_distances}))
