"""Plot the HW10 Mimi experiment with real, mean-pooled codebook vectors."""
from pathlib import Path
import argparse, json, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".qa/morning-spokenlm2026-deps"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.font_manager import FontProperties
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
import umap

LAYERS = [0, 6, 16, 31]
EMOTIONS = ["Amused", "Angry", "Disgusted", "Neutral", "Sleepy"]
COLORS = ["#d89a1d", "#d75452", "#319487", "#4b83bc", "#9a6db2"]
ZH = ["愉悅", "生氣", "厭惡", "平靜", "睏倦"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="experiments/output/morning-spokenlm2026")
    parser.add_argument("--assets", default="assets/experiments/morning-spokenlm2026")
    args = parser.parse_args()
    source = ROOT / args.input
    assets = ROOT / args.assets
    assets.mkdir(parents=True, exist_ok=True)
    selection = json.loads((source / "emotion-selection.json").read_text(encoding="utf-8"))
    data = np.load(source / "emotion-vectors.npz")
    labels = np.array([row["emotion"] for row in selection["selected"]])
    font = FontProperties(fname="C:/Windows/Fonts/msjh.ttc")
    plt.rcParams.update({"font.family": font.get_name(), "axes.unicode_minus": False,
                         "font.size": 12, "savefig.facecolor": "#fcfcfa"})
    coords, scores = {}, {}
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.4), constrained_layout=True)
    for ax, layer in zip(axes.flat, LAYERS):
        x = data[f"layer_{layer}"]
        y = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2,
                      metric="euclidean", random_state=42, n_jobs=1, compatibility_layout=True).fit_transform(x)
        coords[f"layer_{layer}"] = y
        candidate_neighbors = NearestNeighbors(n_neighbors=6).fit(x).kneighbors(x, return_distance=False)
        nearest = np.array([row[row != i][:5] for i, row in enumerate(candidate_neighbors)])
        purity = float((labels[nearest] == labels[:, None]).mean())
        score = float(silhouette_score(x, labels))
        scores[str(layer)] = {"shape": list(x.shape), "silhouette_in_256d": score,
                              "five_neighbor_same_label_fraction_in_256d": purity}
        for emotion, color, zh in zip(EMOTIONS, COLORS, ZH):
            take = labels == emotion
            ax.scatter(y[take, 0], y[take, 1], s=20 if len(labels) > 100 else 32,
                       alpha=.67, c=color, edgecolor="none", label=f"{zh} {emotion}")
        ax.set_title(f"RVQ 層 {layer}  ·  256 維近鄰同類率 {purity:.1%}", loc="left", pad=10)
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.grid(color="#d9dedf", alpha=.32)
        for spine in ax.spines.values():
            spine.set_visible(False)
    handles, legend_labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncol=5, frameon=False, fontsize=10)
    fig.suptitle(f"Mimi 各層保留了哪些情緒線索？\n{len(labels):,} 段助教提供的 EmoV-DB 音訊；每點是一整段音訊", fontsize=18)
    fig.savefig(assets / "mimi-emotion-umap.png", dpi=150)
    Image.open(assets / "mimi-emotion-umap.png").save(assets / "mimi-emotion-umap.webp", quality=90)
    plt.close(fig)
    np.savez_compressed(source / "umap-coordinates.npz", **coords)
    counts = {e: int((labels == e).sum()) for e in EMOTIONS}
    baseline = float(sum((v/len(labels))**2 for v in counts.values()))
    report = {"samples": len(labels), "counts": counts,
              "input": "each utterance -> selected codebook lookup -> time mean -> 256 dimensions",
              "umap": {"n_neighbors":15, "min_dist":.1, "n_components":2, "random_state":42,
                       "metric":"euclidean", "compatibility_layout":True, "labels_used_during_fit":False},
              "same_label_random_pair_baseline": baseline,
              "layers": scores,
              "assets": [(assets / "mimi-emotion-umap.png").relative_to(ROOT).as_posix()]}
    (source / "plot-results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False),flush=True)

    result = json.loads((source / "results.json").read_text(encoding="utf-8"))
    token_rows = result["audio_reconstruction"][0]["first_eight_indices"]
    fig, ax = plt.subplots(figsize=(13.2, 4.4))
    ax.axis("off")
    cell_text = [[token_rows[str(layer)][i] for i in range(8)] for layer in LAYERS]
    table = ax.table(cellText=cell_text, rowLabels=[f"RVQ {l}" for l in LAYERS],
                     colLabels=[f"{i*80}–{(i+1)*80} ms" for i in range(8)],
                     cellLoc="center", rowLoc="center", loc="center")
    table.auto_set_font_size(False); table.set_fontsize(12); table.scale(1, 2.05)
    for (row,col), cell in table.get_celld().items():
        cell.set_edgecolor("#c4ced3")
        cell.set_facecolor("#e9f0f3" if row == 0 or col == -1 else "#ffffff")
    ax.set_title("同一段英文前 0.64 秒：每個時間格有多個 codebook 編號", fontsize=18,pad=18)
    fig.text(.5,.05,"橫向沿時間前進；直向補上同一時間的資訊。編號是查表位置，數值大小不表示聲音強弱。",
             ha="center", fontsize=12)
    fig.savefig(assets / "mimi-real-token-table.png",dpi=150,bbox_inches="tight")
    plt.close(fig)
    print("plots completed",flush=True)

if __name__ == "__main__":
    main()
