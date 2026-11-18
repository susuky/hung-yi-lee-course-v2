"""Figures derived from the current 2023 HW9 run."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from skimage.segmentation import mark_boundaries

FONT = Path("C:/Windows/Fonts/msjh.ttc")
if FONT.exists():
    fontManager.addfont(str(FONT))
plt.rcParams.update({"font.family": ["Microsoft JhengHei", "DejaVu Sans"], "font.size": 11,
                     "axes.unicode_minus": False, "figure.facecolor": "white"})
BLUE, ORANGE, GREEN, GRAY = "#2766a2", "#c26a24", "#187f66", "#66717f"

def finish(fig, folder, name):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name + ".png")
    fig.savefig(path, dpi=145, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path

def subtitle(fig, text):
    fig.text(.5, .015, text, ha="center", va="bottom", fontsize=9, color="#46515e")

def mask_indices(result, output, folder):
    m = result["mechanics"]["segment_example"]
    original = np.asarray(m["segments"])
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.3))
    for col, (labels, hidden, title) in enumerate([
        (original, np.asarray(m["original_hidden"]), "原區塊 ID：1、2、3"),
        (original - 1, np.asarray(m["relabeled_hidden"]), "改成 ID：0、1、2")]):
        axes[0, col].imshow(labels, cmap="Set2", vmin=0, vmax=3)
        axes[1, col].imshow(hidden, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(3):
                axes[0, col].text(j, i, str(labels[i, j]), ha="center", va="center", fontsize=20)
                axes[1, col].text(j, i, "替換" if hidden[i, j] else "保留",
                                  ha="center", va="center", color="white" if hidden[i, j] else "#17334e")
        axes[0, col].set_title(title)
        axes[1, col].set_title(f"全關 row=[0,0,0]：替換 {int(hidden.sum())}/6 格")
        for ax in axes[:, col]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("同一列遮罩，先確認欄位編號對到了哪些像素", fontsize=16)
    fig.tight_layout(rect=(0, .07, 1, .94))
    subtitle(fig, "逐欄執行 LIME 0.1.1.37 的 segments == z；替換值由該區塊平均 RGB 決定。")
    return finish(fig, folder, "01-mask-indices")

def lime_inputs(result, output, folder):
    r = result["lime"]
    a = np.load(Path(output) / "lime-one_based.npz")
    b = np.load(Path(output) / "lime-zero_based.npz")
    images = [mark_boundaries(a["image"], a["regions"]),
              a["all_off_image"], b["all_off_image"], ~a["all_off_hidden_mask"]]
    lost = r["branches"]["one_based"]["all_off_unreplaced_pixels"]
    titles = [f"實際輸入與 SLIC：{r['branches']['one_based']['mask_columns']} 區",
              f"原編號全關：仍保留 {lost} 像素",
              "重編號全關：每區換成平均色",
              "原編號中未被遮罩控制的區塊"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.8))
    for ax, im, title in zip(axes, images, titles):
        ax.imshow(im, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(title, fontsize=11); ax.axis("off")
    fig.suptitle(f"只改 region ID，圖片與切割形狀相同", fontsize=17)
    fig.tight_layout(rect=(0, .12, 1, .93))
    subtitle(fig, f"{Path(r['input']).name}｜實際 HW3 圖片｜2021 checkpoint epoch {r['model']['epoch']} × 2023 Classifier")
    return finish(fig, folder, "02-lime-input-and-mask")

def lime_fidelity(result, output, folder):
    r = result["lime"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.7))
    for ax, name, title in zip(axes, ["one_based", "zero_based"], ["原編號", "重編號"]):
        a = np.load(Path(output) / f"lime-{name}.npz")
        true = a["heldout_logits"][:, r["target"]]
        predicted = a["heldout_fitted"]
        ax.scatter(a["train_logits"][:, r["target"]], a["train_fitted"],
                   s=13, alpha=.2, color=GRAY, label="擬合用遮罩")
        ax.scatter(true, predicted, s=20, alpha=.7, color=BLUE, label="新抽遮罩")
        low = min(float(true.min()), float(predicted.min()),
                  float(a["train_logits"][:, r["target"]].min()), float(a["train_fitted"].min()))
        high = max(float(true.max()), float(predicted.max()),
                   float(a["train_logits"][:, r["target"]].max()), float(a["train_fitted"].max()))
        ax.plot([low, high], [low, high], "--", color=ORANGE, label="完全相等")
        s = r["branches"][name]
        ax.set_title(f"{title}\n加權 R²：擬合 {s['training_weighted_r2']:.3f}／新遮罩 {s['heldout_weighted_r2']:.3f}")
        ax.set_xlabel(f"CNN 類別 {r['target']} logit")
        ax.set_ylabel("局部線性模型預測")
        ax.legend(fontsize=9)
        ax.grid(alpha=.18)
    fig.suptitle("熱區之外，還可以檢查局部模型跟得多準", fontsize=16)
    fig.tight_layout(rect=(0, .08, 1, .93))
    subtitle(fig, f"每分支 {r['config']['samples']} 個擬合遮罩＋{r['config']['heldout']} 個新遮罩；R² 使用同一距離權重。")
    return finish(fig, folder, "03-lime-fidelity")

def lime_maps(result, output, folder):
    r = result["lime"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.7))
    for ax, name, title in zip(axes, ["one_based", "zero_based"], ["原編號：1 起算", "重編號：0 起算"]):
        a = np.load(Path(output) / f"lime-{name}.npz")
        ax.imshow(a["displayed_image"])
        ax.set_title(title); ax.axis("off")
    fig.suptitle(f"同一張圖、同一類別 {r['target']} 的局部解釋", fontsize=16)
    fig.tight_layout(rect=(0, .11, 1, .93))
    subtitle(fig, "沿用 get_image_and_mask：前 11 項、|weight|≥0.05；正係數染綠、負係數染紅。\n"
                  f"{Path(r['input']).name}｜2021 checkpoint epoch {r['model']['epoch']}｜擬合原碼回傳的 logit")
    return finish(fig, folder, "04-lime-explanations")

def metric_toy(result, output, folder):
    r = result["mechanics"]["ranking_example"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8))
    x = np.arange(2)
    axes[0].bar(x, r["euclidean"], color=[BLUE, ORANGE])
    axes[1].bar(x, r["cosine"], color=[BLUE, ORANGE])
    for ax, values in zip(axes, [r["euclidean"], r["cosine"]]):
        ax.set_xticks(x, ["A=(10,0)", "B=(0.8,0.2)"])
        for i, v in enumerate(values):
            ax.text(i, v, f"{v:.4f}", ha="center", va="bottom")
        ax.set_ylim(0, max(values)*1.2)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_title("Euclidean distance：越小越近")
    axes[1].set_title("Cosine similarity：越大越相似")
    fig.suptitle("查詢 q=(1,0)：兩個指標會排出不同的第一名", fontsize=16)
    fig.tight_layout(rect=(0, .07, 1, .92))
    subtitle(fig, "A 與 q 同方向但長度不同；B 在座標上較近。")
    return finish(fig, folder, "05-distance-and-direction")


def bert_matrices(result, output, folder):
    r = result["bert"]
    values = [np.asarray(r["todo_original_matrices"]["euclidean_distance"]),
              np.asarray(r["selected_matrices"]["euclidean"]),
              np.asarray(r["selected_matrices"]["cosine"])]
    titles = ["原 TODO：全部回傳 0", "補完 Euclidean distance", "補完 cosine similarity"]
    fig, axes = plt.subplots(1, 3, figsize=(15.3, 5.3))
    for ax, matrix, title in zip(axes, values, titles):
        im = ax.imshow(matrix, cmap="viridis")
        ax.set_xticks(range(10)); ax.set_yticks(range(10))
        ax.set_xlabel("句子 ID"); ax.set_ylabel("句子 ID"); ax.set_title(title)
        ax.axhline(4.5, color="white", linewidth=1)
        ax.axvline(4.5, color="white", linewidth=1)
        fig.colorbar(im, ax=ax, shrink=.75)
        for i in range(10):
            for j in range(10):
                frac = float(im.norm(matrix[i, j]))
                ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center",
                        fontsize=6.6, color="white" if frac < .48 else "#132131")
    fig.suptitle(f"原十句｜bert-base-chinese｜第 {r['config']['layer']} 層｜取「{r['config']['pool']}」", fontsize=16)
    fig.tight_layout(rect=(0, .08, 1, .91))
    subtitle(fig, "ID 0–4 是水果語境，5–9 是公司語境；Euclidean 對角線為 0，cosine 對角線為 1。")
    return finish(fig, folder, "06-bert-matrices")

def layer_gaps(result, output, folder):
    r = result["bert"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.5))
    colors = {"蘋": BLUE, "果": ORANGE, "平均": GREEN}
    for pool, color in colors.items():
        rows = [row for row in r["summaries"] if row["pool"] == pool]
        layers = [x["layer"] for x in rows]
        within = np.array([x["cosine"]["within_mean"] for x in rows])
        between = np.array([x["cosine"]["between_mean"] for x in rows])
        axes[0].plot(layers, within, color=color, marker="o", markersize=3, label=pool+"：同組")
        axes[0].plot(layers, between, color=color, linestyle="--", label=pool+"：跨組")
        axes[1].plot(layers, within-between, color=color, marker="o", markersize=3, label=pool)
    axes[0].set_title("同組與跨組平均 cosine")
    axes[1].set_title("同組平均 − 跨組平均")
    axes[1].axhline(0, color=GRAY, linewidth=.8)
    for ax in axes:
        ax.set_xlabel("hidden_states 層索引")
        ax.set_xticks(range(0, 13, 2))
        ax.grid(alpha=.2); ax.legend(fontsize=9)
    axes[0].set_ylabel("Cosine similarity"); axes[1].set_ylabel("差值")
    fig.suptitle("同一批十句，取「蘋」、取「果」、兩字平均會留下不同軌跡", fontsize=16)
    fig.tight_layout(rect=(0, .08, 1, .93))
    subtitle(fig, "每層同組 20 對、跨組 25 對；排除對角線與重複方向。第 0 層為 embedding 輸出。")
    return finish(fig, folder, "07-layer-and-token")

def pca_selection(result, output, folder):
    r = result["bert"]["pca"]
    all_xy = np.asarray(r["all_token_fit"]["coordinates"])
    visible_xy = np.asarray(r["visible_token_fit"]["coordinates"])
    visible = np.asarray(r["special_mask"]) == 0
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.8))
    modes = [(all_xy, np.ones(len(visible), dtype=bool), "全部 token 擬合；補畫特殊 token"),
             (all_xy, visible, "同一個 PCA；隱藏特殊 token"),
             (visible_xy, visible, "移除特殊 token 後重新擬合")]
    for ax, (xy, shown, title) in zip(axes, modes):
        ax.scatter(xy[visible, 0], xy[visible, 1], color=BLUE, s=40)
        if np.any(shown & ~visible):
            special = shown & ~visible
            ax.scatter(xy[special, 0], xy[special, 1], edgecolors=ORANGE,
                       facecolors="none", s=70, linewidth=1.5, label="特殊 token")
            ax.legend(fontsize=9)
        shown_ids = np.flatnonzero(shown)
        span = np.ptp(xy[shown], axis=0)
        label_offsets = [(10, 12), (10, -17), (-25, 12), (-25, -17)]
        for i in shown_ids:
            close = [j for j in shown_ids if j != i
                     and np.all(np.abs(xy[j] - xy[i]) < .1 * span)]
            rank = sum(j < i for j in close)
            offset = label_offsets[rank % 4] if close else (4, 4)
            arrow = {"arrowstyle": "-", "color": "#66717f", "lw": .55} if close else None
            ax.annotate(r["tokens"][i], xy[i], xytext=offset,
                        textcoords="offset points", fontsize=10, arrowprops=arrow)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.grid(alpha=.18)
    # The first two panels share coordinates and limits to show that hiding alone does not refit.
    xlim, ylim = axes[0].get_xlim(), axes[0].get_ylim()
    axes[1].set_xlim(xlim); axes[1].set_ylim(ylim)
    fig.suptitle(f"「{r['input']}」｜bert-base-chinese 第 {r['layer']} 層", fontsize=16)
    fig.tight_layout(rect=(0, .1, 1, .92))
    subtitle(fig, f"擬合資料：全部 {r['full_shape'][0]} 個 token → 可見 {r['visible_count']} 個；"
                  f"兩種擬合的可見點距離 RMSE = {r['projected_distance_rmse_between_fits']:.4f}")
    return finish(fig, folder, "08-pca-special-tokens")

def local_retrieval(result, output, folder):
    r = result["bert"]
    source = r["retrieval"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.4))
    for row, query in enumerate(source["queries"]):
        for col, (key, label) in enumerate([
            ("balanced_corpus", "原 10 句：水果 5、公司 5"),
            ("extra_fruit_copies", "加水果複本：水果 10、公司 5")]):
            item = query[key]; rows = item["rows"]; ax = axes[row, col]
            yy = np.arange(len(rows))
            scores = [x["cosine"] for x in rows]
            labels = [str(x["sentence_id"]) + (" 複本" if x["corpus_row"] >= 10 else "")
                      for x in rows]
            colors = [GREEN if x["category"] == "fruit" else BLUE for x in rows]
            ax.barh(yy, scores, color=colors)
            ax.set_yticks(yy, labels); ax.invert_yaxis()
            ax.set_xlim(min(0., min(scores)-.04), 1.08)
            for i, value in enumerate(scores):
                ax.text(value + .012, i, f"{value:.4f}", va="center", fontsize=9)
            ax.set_xlabel("Cosine similarity"); ax.set_ylabel("原句 ID")
            counts = item["counts"]
            ax.set_title(f"查詢：{query['text']}\n{label}\n前 {item['returned']} 筆：水果 {counts['fruit']}、公司 {counts['company']}", fontsize=11)
            ax.grid(axis="x", alpha=.18)
    fig.suptitle(f"固定查詢向量與第 {r['config']['layer']} 層「{r['config']['pool']}」，改變檢索語料", fontsize=16)
    fig.tight_layout(rect=(0, .07, 1, .91), h_pad=3.5)
    subtitle(fig, "這次本機 BERT 的真實檢索；類別標記依句意人工指定。右欄只增加既有水果句的複本。")
    return finish(fig, folder, "09-local-corpus-retrieval")

def q24_counts(result, output, folder):
    counts = result["mechanics"]["q24_observed_counts"]
    keys = ["punct", "det", "aux", "pron", "propn", "noun"]
    labels = ["標點 PUNCT", "限定詞 DET", "助動詞 AUX", "代名詞 PRON", "專有名詞 PROPN", "名詞 NOUN"]
    colors = ["#4657dc", "#b6d4f5", "#239c9b", "#a577ed", "#ee608f", "#96b47b"]
    fig, ax = plt.subplots(figsize=(11.4, 5.7))
    x = np.arange(len(counts)); bottom = np.zeros(len(counts))
    for key, label, color in zip(keys, labels, colors):
        heights = np.array([row.get(key, 0) for row in counts.values()])
        ax.bar(x, heights, bottom=bottom, color=color, label=label)
        for i, value in enumerate(heights):
            if value >= 3:
                ax.text(i, bottom[i]+value/2, str(value), ha="center", va="center", fontsize=10)
        bottom += heights
    ax.set_xticks(x, ["Layer "+key for key in counts])
    ax.set_ylim(0, 52); ax.set_ylabel("檢索結果筆數")
    ax.set_title("Q24 保存圖：每層 50 筆結果的詞性分布", fontsize=16, pad=14)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.12), fontsize=10)
    ax.grid(axis="y", alpha=.15)
    fig.tight_layout(rect=(0, .1, 1, 1))
    subtitle(fig, "資料為官方 Notebook cell 40 圖片的人工讀數；重繪方便比較 PRON 與 PROPN。")
    return finish(fig, folder, "10-q24-histograms")

ALL_PLOTS = [mask_indices, lime_inputs, lime_fidelity, lime_maps, metric_toy,
             bert_matrices, layer_gaps, pca_selection, local_retrieval, q24_counts]

def render_all(result, output, folder):
    return [str(plot(result, output, folder)) for plot in ALL_PLOTS]
