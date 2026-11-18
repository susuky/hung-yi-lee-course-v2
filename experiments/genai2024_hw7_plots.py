"""Plots generated from the saved model outputs for 2024 HW7."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FONT = Path("C:/Windows/Fonts/msjh.ttc")
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = [font_manager.FontProperties(fname=str(FONT)).get_name(), "DejaVu Sans"]
plt.rcParams.update({"font.size": 11, "axes.unicode_minus": False, "figure.dpi": 140,
                     "savefig.facecolor": "white", "axes.spines.top": False,
                     "axes.spines.right": False})
BLUE, ORANGE, GREEN = "#296a9f", "#c36e29", "#2c8265"

def label(token):
    return token.replace("▁", "")

def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    with Image.open(path) as image:
        image.convert("RGB").save(path.with_suffix(".webp"), quality=94)
    return str(path)

def matrix(ax, values, xlabels, ylabels, title, vmax=None, annotate=True):
    values = np.asarray(values, dtype=float)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#f0f0f0")
    vmax = float(np.nanmax(values)) if vmax is None else vmax
    visual = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(xlabels)), xlabels, rotation=40, ha="right")
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.set_title(title, pad=14)
    if annotate:
        for y, row in enumerate(values):
            for x, value in enumerate(row):
                if np.isfinite(value):
                    ax.text(x, y, f"{value:.3f}", ha="center", va="center",
                            color="white" if value > .56 * vmax else "#152533", fontsize=9)
    return visual

def translation_plots(data, outdir):
    outdir = Path(outdir)
    source = [label(x) for x in data["source_tokens"]]
    target = [label(x) for x in data["target_tokens"]]
    focus = data["focus"]
    paths = {}
    for name, key, title in [
        ("01-saliency", "saliency_columns", "Saliency：每個輸出 token 對輸入 embedding 的機率梯度"),
        ("02-attention", "attention_columns", "Cross-attention：平均 6 層、8 個 heads")]:
        fig, ax = plt.subplots(figsize=(10.6, 6.5), layout="constrained")
        vis = matrix(ax, np.asarray(data[key]).T, target, source, title)
        ax.set_xlabel("本次要生成的 token")
        ax.set_ylabel("中文輸入 token")
        fig.colorbar(vis, ax=ax, label="每欄總和 = 1", shrink=.85)
        paths[name] = save(fig, outdir / (name + ".png"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), layout="constrained")
    steps = [0, focus["target_index"]]
    y = np.arange(len(source))
    for ax, step in zip(axes, steps):
        ax.barh(y-.18, data["saliency_columns"][step], .34, label="機率梯度", color=BLUE)
        ax.barh(y+.18, data["logit_saliency_columns"][step], .34, label="logit 梯度", color=ORANGE)
        ax.set_yticks(y, source); ax.invert_yaxis()
        ax.set_xlabel("L2 後按來源位置正規化")
        ax.set_title("預測 " + target[step]); ax.legend(loc="lower right")
    fig.suptitle("先選要解釋的分數，再取梯度", fontsize=15)
    paths["03-objective"] = save(fig, outdir/"03-objective.png")

    fig, ax = plt.subplots(figsize=(10.7, 5.5), layout="constrained")
    values = np.array(data["saliency_raw_norm_sums"])
    bars = ax.bar(range(len(target)), values, color=BLUE)
    ax.bar_label(bars, labels=[f"{x:.4g}" for x in values], padding=4)
    ax.set_xticks(range(len(target)), target, rotation=30, ha="right")
    ax.set_ylim(0, max(values)*1.23)
    ax.set_ylabel("所有來源 token 的梯度 L2 長度相加")
    ax.set_title("正規化前的大小：每欄除以這個數，熱圖欄總和才會變成 1")
    ax.grid(axis="y", alpha=.18); ax.set_axisbelow(True)
    paths["04-raw-scale"] = save(fig, outdir/"04-raw-scale.png")

    finite = focus["finite_differences"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    eps = np.array([x["epsilon"] for x in finite])
    actual = [x["actual_plus_change"] for x in finite]
    linear = [x["linear_plus_change"] for x in finite]
    axes[0].plot(eps, actual, "o-", color=BLUE, label="模型實際變化")
    axes[0].plot(eps, linear, "s--", color=ORANGE, label="梯度線性預測")
    axes[0].set_xlabel("沿單位梯度方向移動的 ε")
    axes[0].set_ylabel("目標 token 機率增量"); axes[0].legend()
    axes[1].semilogx(eps, [x["central_difference"] for x in finite], "o-", color=BLUE, label="中央差分")
    axes[1].axhline(focus["probability_gradient_norm"], color=ORANGE, linestyle="--", label="自動微分梯度長度")
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
    axes[1].set_xlabel("ε（對數座標）"); axes[1].set_ylabel("沿這個方向的導數估計"); axes[1].legend()
    fig.suptitle("微調 " + label(focus["direction_source_token"]) + " 的 embedding，觀察 " + label(focus["target_token"]), fontsize=15)
    paths["05-finite-change"] = save(fig, outdir/"05-finite-change.png")

    rows = focus["deletions"]
    fig, ax = plt.subplots(figsize=(11, 6.0), layout="constrained")
    bars = ax.barh(range(len(rows)), [x["drop"] for x in rows], color=BLUE)
    ax.set_yticks(range(len(rows)), [label(x["removed_token"]) for x in rows]); ax.invert_yaxis()
    for i, row in enumerate(rows):
        ax.annotate(f"剩餘 p={row['fixed_prefix_probability']:.6f}",
                    xy=(max(0.0, row["drop"]), i), xytext=(5, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=10)
    extent = max(abs(x["drop"]) for x in rows) or 1
    ax.set_xlim(min(0,min(x["drop"] for x in rows))-extent*.05, max(0,max(x["drop"] for x in rows))+extent*.58)
    ax.axvline(0, color="#999", lw=.8)
    ax.set_xlabel("原機率 - 刪掉一個 token 後的機率")
    ax.set_title(f"固定英文前綴「{focus['decoder_prefix_text']}」；下一字 {label(focus['target_token'])}\n原機率 {focus['baseline_probability']:.6f}")
    paths["06-token-deletion"] = save(fig, outdir/"06-token-deletion.png")

    cross = np.array(data["cross_attention_by_layer_head"])
    grid = cross[:, :, focus["target_index"], focus["direction_source_index"]]
    fig, ax = plt.subplots(figsize=(9.2, 5.4), layout="constrained")
    vis = matrix(ax, grid, [f"H{i+1}" for i in range(grid.shape[1])],
                 [f"L{i+1}" for i in range(grid.shape[0])],
                 f"同一對 token 的 {grid.size} 個 attention 值\n{label(focus['direction_source_token'])} → {label(focus['target_token'])}；平均 {grid.mean():.6f}")
    ax.set_xlabel("Head"); ax.set_ylabel("Decoder layer")
    fig.colorbar(vis, ax=ax, label="單一 head 的權重")
    paths["07-heads"] = save(fig, outdir/"07-heads.png")
    return paths

def original_gpt2_plots(outdir):
    originals = json.loads((ROOT/"sources/data/genai2024-hw7-original-matrices.json").read_text(encoding="utf-8"))
    tables = {x["name"]: x["tables"][0] for x in originals}
    table = tables["gpt2_saliency"]
    source = [x[0] for x in table[1:]]
    target = table[0][1:]
    values = np.array([[float(x) if x else np.nan for x in row[1:]] for row in table[1:]])
    fig, ax = plt.subplots(figsize=(12.8, 10.1), layout="constrained")
    vis = matrix(ax, values, target, source, "官方 Notebook 已存 GPT-2 XL saliency：灰格是當時尚未出現的 token")
    ax.set_xlabel("接下來生成的 token"); ax.set_ylabel("當時已出現的 token")
    fig.colorbar(vis, ax=ax, label="已存輸出，三位小數", shrink=.6)
    first = save(fig, Path(outdir)/"08-gpt2-history.png")
    column = target.index("Washington")+1
    labels = [row[0] for row in table[1:] if row[column]]
    sal = [float(row[column]) for row in table[1:] if row[column]]
    att = [float(row[column]) for row in tables["gpt2_attention"][1:] if row[column]]
    fig, ax = plt.subplots(figsize=(11, 6.0), layout="constrained")
    y = np.arange(len(labels))
    ax.barh(y-.18, sal, .34, color=BLUE, label="Saliency")
    ax.barh(y+.18, att, .34, color=ORANGE, label="平均 attention")
    ax.set_yticks(y, labels); ax.invert_yaxis(); ax.legend()
    ax.set_xlabel("原 Notebook 已存分數")
    ax.set_title("同一次預測 Washington：Saliency 與平均 attention 的排序不同")
    second = save(fig, Path(outdir)/"09-gpt2-washington.png")
    return {"08-gpt2-history": first, "09-gpt2-washington": second}

def sentiment_plots(data, outdir):
    rows = data["deletions"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 7), layout="constrained",
                             gridspec_kw={"width_ratios": [1.35, 1]})
    values = [x["drop"] for x in rows]
    bars = axes[0].barh(range(len(rows)), values, color=[BLUE if x>=0 else ORANGE for x in values])
    axes[0].set_yticks(range(len(rows)), [f"{x['index']+1} {x['token']}" for x in rows])
    axes[0].invert_yaxis()
    axes[0].axvline(0, color="#999", lw=.8)
    axes[0].ticklabel_format(axis="x", style="sci", scilimits=(-3,3))
    axes[0].set_xlabel("原正向分數 - 刪詞後的正向分數")
    axes[0].set_title("固定分類提示，逐一刪除原文字範圍")
    chosen = data["selected_word_comparison"]
    probs = [data["baseline"]["positive_given_two_labels"],
             chosen["removed"]["positive_given_two_labels"],
             chosen["kept"]["positive_given_two_labels"]]
    bars = axes[1].bar(["原句","刪選詞","只留選詞"], probs, color=[BLUE,ORANGE,GREEN])
    axes[1].bar_label(bars, labels=[f"{x:.6f}" for x in probs], padding=4, fontsize=10)
    axes[1].set_ylim(0,1.12); axes[1].set_ylabel("兩個標籤條件下的 positive 機率")
    axes[1].set_title("選詞："+"\n".join(chosen["selected_tokens"]))
    fig.suptitle("Qwen 的實際 next-token 分數；全文與每次改動保留在結果檔", fontsize=14)
    return {"10-sentiment-deletion": save(fig, Path(outdir)/"10-sentiment-deletion.png")}

def run(translation, sentiment, outdir):
    paths = translation_plots(translation, outdir)
    paths.update(original_gpt2_plots(outdir))
    paths.update(sentiment_plots(sentiment, outdir))
    return paths
