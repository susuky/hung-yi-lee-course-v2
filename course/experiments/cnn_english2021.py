"""Reproduce the padding and input-size examples for the 2021 English CNN lesson."""
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/cnn-english2021"
FIG = ROOT / "assets/figures/cnn-english2021"


def correlate(padded, kernel):
    kh, kw = kernel.shape
    return np.array([
        [np.sum(padded[i:i + kh, j:j + kw] * kernel)
         for j in range(padded.shape[1] - kw + 1)]
        for i in range(padded.shape[0] - kh + 1)
    ])


def padding_examples():
    x = np.arange(1, 10, dtype=float).reshape(3, 3)
    kernel = np.array([[0., 0., 0.], [-1., 0., 1.], [0., 0., 0.]])
    padded = {
        "zero": np.pad(x, 1, constant_values=0),
        "mean": np.pad(x, 1, constant_values=x.mean()),
        "replicate": np.pad(x, 1, mode="edge"),
    }
    tx = torch.tensor(x, dtype=torch.float64)[None, None]
    tk = torch.tensor(kernel, dtype=torch.float64)[None, None]
    torch_inputs = {
        "zero": F.pad(tx, (1, 1, 1, 1), "constant", 0),
        "mean": F.pad(tx, (1, 1, 1, 1), "constant", float(x.mean())),
        "replicate": F.pad(tx, (1, 1, 1, 1), "replicate"),
    }
    cases = {}
    for mode, xp in padded.items():
        y = correlate(xp, kernel)
        yt = F.conv2d(torch_inputs[mode], tk)[0, 0].numpy()
        cases[mode] = {
            "padded": xp.tolist(), "output": y.tolist(),
            "numpy_torch_max_difference": float(np.max(np.abs(y - yt))),
            "left_middle": float(y[1, 0]),
            "center": float(y[1, 1]),
        }

    constant = np.full((3, 3), 5.)
    constant_cases = {
        "zero": correlate(np.pad(constant, 1, constant_values=0), kernel).tolist(),
        "mean": correlate(np.pad(constant, 1, constant_values=constant.mean()), kernel).tolist(),
        "replicate": correlate(np.pad(constant, 1, mode="edge"), kernel).tolist(),
    }
    return {
        "input": x.tolist(), "kernel": kernel.tolist(),
        "mean": float(x.mean()), "stride": 1, "bias": 0,
        "cases": cases, "constant_input": constant.tolist(),
        "constant_outputs": constant_cases,
    }


def build_models():
    torch.manual_seed(2021)
    backbone = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    ).double()
    flat_head = nn.Linear(32 * 8 * 8, 10).double()
    gap_head = nn.Linear(32, 10).double()
    return backbone, flat_head, gap_head


def input_size_examples():
    backbone, flat_head, gap_head = build_models()
    rows = []
    for h, w in [(32, 32), (33, 35), (16, 64), (32, 40), (64, 64)]:
        x = torch.linspace(0., 1., 3 * h * w, dtype=torch.float64).reshape(1, 3, h, w)
        with torch.no_grad():
            features = backbone(x)
            flattened = features.flatten(1)
            gap = F.adaptive_avg_pool2d(features, (1, 1)).flatten(1)
            row = {
                "input_shape": list(x.shape),
                "feature_shape": list(features.shape),
                "flatten_shape": list(flattened.shape),
                "gap_shape": list(gap.shape),
                "gap_output_shape": list(gap_head(gap).shape),
                "conv1_macs": h * w * 16 * 3 * 3 * 3,
                "conv2_macs": (h // 2) * (w // 2) * 32 * 16 * 3 * 3,
            }
            row["convolution_macs"] = row["conv1_macs"] + row["conv2_macs"]
            # Deliberately try the unchanged Linear layer so the example exposes its input contract.
            try:
                row["flat_output_shape"] = list(flat_head(flattened).shape)
                row["flat_error"] = None
            except RuntimeError as error:
                row["flat_output_shape"] = None
                row["flat_error"] = str(error)
            rows.append(row)
    count = lambda model: sum(p.numel() for p in model.parameters())
    return {
        "purpose": "Shape and parameter accounting with fixed random initialization; each input is a numeric fixture.",
        "backbone_parameters": count(backbone),
        "flat_head_parameters": count(flat_head),
        "gap_head_parameters": count(gap_head),
        "flat_total_parameters": count(backbone) + count(flat_head),
        "gap_total_parameters": count(backbone) + count(gap_head),
        "required_flat_features": flat_head.in_features,
        "rows": rows,
    }


def calculate():
    return {
        "torch_version": torch.__version__,
        "dtype": "float64", "device": "cpu",
        "padding": padding_examples(),
        "input_sizes": input_size_examples(),
    }


def draw_matrix(ax, values, title, cmap, lo, hi, source_box=False):
    values = np.asarray(values)
    ax.imshow(values, cmap=cmap, vmin=lo, vmax=hi)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:g}", ha="center", va="center",
                    fontsize=14, color="#172b3a",
                    bbox={"facecolor": "white", "alpha": .74, "edgecolor": "none", "pad": 1.5})
    ax.set_xticks(np.arange(-.5, values.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-.5, values.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.4)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    ax.set_title(title, fontsize=15, pad=12)
    if source_box:
        ax.add_patch(Rectangle((.5, .5), 3, 3, fill=False, edgecolor="#174f75", linewidth=3))


def draw_figures(result):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft JhengHei", "DejaVu Sans"],
        "axes.unicode_minus": False, "font.size": 12,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(3, 2, figsize=(11, 13.5))
    names = {"zero": "補 0", "mean": "補全圖平均 5", "replicate": "複製最近的邊緣"}
    for i, mode in enumerate(names):
        case = result["padding"]["cases"][mode]
        draw_matrix(axes[i, 0], case["padded"], names[mode] + "：補邊後 5×5",
                    "Blues", 0, 9, source_box=True)
        draw_matrix(axes[i, 1], case["output"], "同一個 filter 的 3×3 回應",
                    "RdBu_r", -8, 8)
        axes[i, 1].add_patch(Rectangle((-.5, .5), 1, 1, fill=False,
                                      edgecolor="#b45a12", linewidth=3))
    fig.suptitle("同一張圖、同一個 filter，邊界回應取決於補進來的值", fontsize=18, y=.985)
    fig.text(.5, .945, "原圖 X = [[1,2,3],[4,5,6],[7,8,9]]    K = [[0,0,0],[-1,0,1],[0,0,0]]",
             ha="center", fontsize=12)
    fig.text(.5, .022, "藍框是原圖；橘框追左側中間那格：5-0=5、5-5=0、5-4=1。",
             ha="center", fontsize=13)
    fig.subplots_adjust(top=.90, bottom=.065, hspace=.34, wspace=.12)
    fig.savefig(FIG / "01-padding-values.png", dpi=160)
    plt.close(fig)

    rows = result["input_sizes"]["rows"]
    labels = [f"{r['input_shape'][2]}×{r['input_shape'][3]}" for r in rows]
    lengths = [r["flatten_shape"][1] for r in rows]
    colors = ["#356b91" if r["flat_output_shape"] else "#c97635" for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    ypos = np.arange(len(rows))
    axes[0].barh(ypos, lengths, color=colors)
    axes[0].axvline(2048, color="#4d5964", linestyle="--", linewidth=1.5)
    axes[0].set_yticks(ypos, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 9700)
    axes[0].set_xlabel("Flatten 後的數字個數")
    axes[0].set_ylabel("輸入圖片高×寬")
    axes[0].set_title("固定 Linear(2048, 10) 需要 2,048 個值")
    for i, r in enumerate(rows):
        h, w = r["feature_shape"][2:]
        axes[0].text(lengths[i] + 110, i, f"32×{h}×{w} = {lengths[i]:,}", va="center", fontsize=10.5)
    macs = [r["convolution_macs"] / 1e6 for r in rows]
    axes[1].barh(ypos, macs, color="#4f887c")
    axes[1].set_yticks(ypos, labels)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 7.5)
    axes[1].set_xlabel("兩層卷積的乘加數（百萬 MAC）")
    axes[1].set_title("卷積參數固定 5,088 個；位置變多，計算跟著變多")
    for i, count in enumerate(macs):
        axes[1].text(count + .08, i, f"{count:.3f}M", va="center", fontsize=11)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.16)
        ax.set_axisbelow(True)
    fig.suptitle("換圖片尺寸，沿著每一層追數字", fontsize=18, y=.99)
    fig.text(.5, .025, "藍色可直接接原有 Linear；橘色需要調整輸入或分類頭。GAP 在五種尺寸都整理成 32 個值。",
             ha="center", fontsize=12)
    fig.subplots_adjust(top=.83, bottom=.16, left=.07, right=.98, wspace=.32)
    fig.savefig(FIG / "02-input-sizes.png", dpi=160)
    plt.close(fig)


def main():
    result = calculate()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    draw_figures(result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
