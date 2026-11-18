"""Draw p-norm figures from executed numeric results."""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

COLORS = ["#2563a6", "#d05a20", "#19846d", "#7c4fad", "#596776"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                     "axes.titlesize": 15, "axes.labelsize": 12,
                     "figure.facecolor": "white", "savefig.facecolor": "white",
                     "mathtext.fontset": "dejavusans"})


def clean(ax, equal=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.18)
    if equal:
        ax.set_aspect("equal", adjustable="box")


def p_label(p):
    return "∞" if str(p) == "inf" else f"{float(p):g}"


def contour_figure(contours, center=(0, 0), radius=1):
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    for i, (p, points) in enumerate(contours):
        points = np.asarray(points)
        ax.plot(points[:, 0], points[:, 1], color=COLORS[i % len(COLORS)],
                lw=2.3, ls="--" if str(p) == "inf" else "-", label="p = " + p_label(p))
    cx, cy = center
    ax.scatter([cx], [cy], color="#203446", s=25, zorder=4)
    ax.axhline(cy, color="#87949f", lw=.7)
    ax.axvline(cx, color="#87949f", lw=.7)
    ax.set(xlim=(cx-1.25*radius, cx+1.25*radius),
           ylim=(cy-1.25*radius, cy+1.25*radius),
           xlabel="x", ylabel="y", title="Same distance, different p")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    clean(ax, True)
    fig.tight_layout()
    return fig


def shares_figure(data):
    shares = np.asarray(data["shares"], dtype=float)
    positions = np.arange(len(data["ps"]))
    fig, ax = plt.subplots(figsize=(9, 5))
    bottom = np.zeros(len(positions))
    for i, value in enumerate(data["vector"]):
        heights = 100 * shares[:, i]
        ax.bar(positions, heights, bottom=bottom, width=.68,
               color=COLORS[i % len(COLORS)], label=f"|x{i+1}| = {abs(value):g}")
        for pos, low, high in zip(positions, bottom, heights):
            if high >= 10:
                ax.text(pos, low + high / 2, f"{high:.1f}%", ha="center",
                        va="center", color="white", fontsize=11)
        bottom += heights
    ax.set(xticks=positions, xticklabels=[p_label(p) for p in data["ps"]],
           ylim=(0, 103), xlabel="p", ylabel="Share of the power sum (%)",
           title="Larger components take a larger share")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    clean(ax)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def convergence_figure(data):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(data["ps"], data["norms"], color=COLORS[0], lw=2.5, label="p-norm")
    ax.plot(data["ps"], data["upper_bounds"], color=COLORS[1], ls="--",
            lw=1.8, label="Upper bound: n^(1/p) M")
    ax.axhline(data["maximum"], color=COLORS[2], lw=2, label="Maximum component: M")
    ax.set_xscale("log", base=2)
    ticks = [p for p in [1, 2, 4, 8, 16, 32, 64, 128, 256] if p <= max(data["ps"])]
    ax.set(xticks=ticks, xticklabels=[str(p) for p in ticks],
           xlabel="p", ylabel="Norm", title="The p-norm approaches the largest component")
    ax.legend(loc="upper right", frameon=False)
    clean(ax)
    fig.tight_layout()
    return fig


def nearest_figure(data):
    points = np.asarray(data["candidates"])
    query = np.asarray(data["query"])
    if points.shape[1] != 2:
        raise ValueError("最近點示意圖使用二維座標。")
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1, 1.35]})
    names = [chr(ord("A") + i) for i in range(len(points))]
    left.scatter([query[0]], [query[1]], marker="x", s=85, color="#203446", label="Query")
    for i, (point, name) in enumerate(zip(points, names)):
        left.plot([query[0], point[0]], [query[1], point[1]], color=COLORS[i % len(COLORS)], ls=":", lw=1.5)
        left.scatter([point[0]], [point[1]], s=75, color=COLORS[i % len(COLORS)])
        left.annotate(name + " = (" + ", ".join(f"{x:g}" for x in point) + ")",
                      point, xytext=(-12, 12), textcoords="offset points", ha="center")
    all_points = np.vstack([query, points])
    low, high = all_points.min(0), all_points.max(0)
    pad = max(float(np.max(high-low)), 1) * .25
    left.set(xlim=(low[0]-pad, high[0]+pad), ylim=(low[1]-pad, high[1]+pad),
             xlabel="x", ylabel="y", title="The points stay in place")
    clean(left, True)
    width = .75 / len(points)
    xs = np.arange(len(data["rows"]))
    for i, name in enumerate(names):
        heights = [row["distances"][i] for row in data["rows"]]
        offsets = xs - .375 + width * (i + .5)
        right.bar(offsets, heights, width=width, color=COLORS[i % len(COLORS)], label=name)
        for x, h in zip(offsets, heights):
            right.annotate((f"{h:.1f}" if len(points) >= 3 else f"{h:.2f}"), (x, h), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=(8 if len(points) >= 3 else 10))
    maximum = max(d for row in data["rows"] for d in row["distances"])
    right.set(xticks=xs, xticklabels=[p_label(row["p"]) for row in data["rows"]],
              ylim=(0, maximum*1.2), xlabel="p", ylabel="Distance",
              title="The closer point can change")
    right.legend(frameon=False)
    clean(right)
    right.grid(axis="x", visible=False)
    fig.tight_layout(pad=1.5)
    return fig


def draw(source="experiments/output/p-norms-2021/main", out="assets/experiments/p-norms-2021"):
    source, out = Path(source), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads((source / "results.json").read_text("utf-8"))
    with np.load(source / "arrays.npz") as arrays:
        contours = [(p, arrays["contour_" + p]) for p in ["1", "2", "3", "4", "inf"]]
        figures = [
            ("01-unit-contours", contour_figure(contours),
             "同樣距離 1，p=1 畫出菱形，p=2 畫出圓；p=3、4 的輪廓向正方形靠近。虛線是最大分量範數的輪廓。",
             "相同比例的二維座標，疊放 p 為 1、2、3、4 及無窮大的單位等距輪廓。"),
            ("02-power-shares", shares_figure(data["shares"]),
             "u=(2,-3,0) 的第二個分量，在冪次和中的比例由 p=1 的 60% 升到 p=4 約 83.5%；p=16 時超過 99.8%。",
             "固定向量各分量在冪次和中的比例隨 p 改變，最大分量的比例逐步增加。"),
            ("03-maximum-limit", convergence_figure(data["convergence"]),
             "固定 u=(2,-3,0)，範數從 5 往最大絕對分量 3 靠近；上界 3·3^(1/p) 也往 3 靠近。",
             "p 範數、最大分量 3 與 n^(1/p) 倍最大分量的上界曲線。"),
            ("04-nearest-point", nearest_figure(data["nearest"]),
             "從原點量到 A=(3,0)、B=(2,2)。p=1 時 A 比較近，p=2 時 B 比較近，位置都沒有改變。",
             "候選點 A、B 的二維位置，以及四個 p 和最大分量範數下的距離柱狀圖。"),
        ]
        manifest = []
        for name, fig, caption, alt in figures:
            path = out / (name + ".png")
            fig.savefig(path, dpi=145, bbox_inches="tight")
            plt.close(fig)
            w, h = Image.open(path).size
            manifest.append({"id": name, "path": path.as_posix(), "width": w, "height": h,
                             "caption": caption, "alt": alt, "data_source": source.as_posix()})
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", "utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="experiments/output/p-norms-2021/main")
    parser.add_argument("--out", default="assets/experiments/p-norms-2021")
    args = parser.parse_args()
    manifest = draw(args.source, args.out)
    print(json.dumps({"figures": len(manifest), "paths": [x["path"] for x in manifest]}, ensure_ascii=False), flush=True)
