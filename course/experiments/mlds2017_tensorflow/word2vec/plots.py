from pathlib import Path
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
TEAL, ORANGE, PURPLE = "#276d77", "#b65b2e", "#8061a0"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": .15,
                     "figure.facecolor": "#fffdf8", "axes.facecolor": "#fffdf8",
                     "savefig.facecolor": "#fffdf8"})

def make_plots(output=ROOT / "outputs", tsne_iterations=5000):
    output = Path(output)
    figdir = output / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    mechanism = json.loads((output / "mechanisms.json").read_text())
    training = json.loads((output / "full/training.json").read_text())
    vocab = json.loads((output / "full/vocabulary.json").read_text())["words"]
    emb = np.load(output / "full/parameters.npz")["embeddings"]
    normalized = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    dictionary = {w: i for i, w in enumerate(vocab)}
    saved = []
    def save(fig, name):
        fig.savefig(figdir / name, dpi=145, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

    fig, ax = plt.subplots(figsize=(12, 4.1))
    sentence = mechanism["pairs"]["sentence"]
    for row, (center, window, label) in enumerate([(3, 1, "window 1"), (4, 2, "window 2")]):
        yy = 1.5 - row * 1.4
        ax.text(-2.25, yy, label, ha="left", va="center", fontweight="bold")
        for i, word in enumerate(sentence):
            color = ORANGE if i == center else (TEAL if abs(i-center) <= window else "#b8bec1")
            ax.add_patch(Rectangle((i-.46, yy-.27), .92, .54, color=color, alpha=.2))
            ax.text(i, yy, word, ha="center", va="center", fontsize=12, color="#243543")
            ax.text(i, yy-.43, str(i), ha="center", va="center", fontsize=9, color="#65717a")
        contexts = [sentence[i] for i in range(center-window, center+window+1) if i != center]
        ax.text(2.1, yy-.75, sentence[center] + " -> " + ", ".join(contexts), color=TEAL, fontsize=11)
    ax.set_xlim(-2.4, 8.6); ax.set_ylim(-1.1, 2.2); ax.axis("off")
    ax.set_title("One center produces one training pair per chosen context")
    fig.tight_layout(); save(fig, "context-windows.png")

    matrix = np.array([[17, 24, 1], [23, 5, 7], [4, 6, 13], [10, 12, 19], [11, 18, 25]])
    fig, axes = plt.subplots(1, 2, figsize=(9, 5), gridspec_kw={"width_ratios": [3, 2]})
    axes[0].imshow(matrix, cmap="Blues", vmin=0, vmax=25)
    for i in range(5):
        for j in range(3):
            axes[0].text(j, i, str(matrix[i, j]), ha="center", va="center",
                         color="white" if matrix[i, j] > 16 else "#233742", fontsize=16)
    axes[0].add_patch(Rectangle((-.5, 2.5), 3, 1, fill=False, edgecolor=ORANGE, linewidth=4))
    axes[0].set_yticks(range(5), ["ID 0", "ID 1", "ID 2", "cat: ID 3", "ID 4"])
    axes[0].set_xticks(range(3), ["feature 0", "feature 1", "feature 2"])
    axes[0].set_title("W: 5 words x 3 features"); axes[0].grid(False)
    axes[1].axis("off")
    axes[1].text(.05, .70, "[0, 0, 0, 1, 0] @ W", fontsize=16, transform=axes[1].transAxes)
    axes[1].text(.05, .48, "= W[3]", fontsize=20, transform=axes[1].transAxes, color=ORANGE)
    axes[1].text(.05, .27, "= [10, 12, 19]", fontsize=20, transform=axes[1].transAxes)
    fig.tight_layout(); save(fig, "embedding-lookup.png")

    fig, ax = plt.subplots(figsize=(11, 4.3))
    for y, key, title, color in [(1, "original", "v1.0.0 traversal", ORANGE),
                                  (0, "continuous", "With span rewind", TEAL)]:
        data = mechanism["pairs"][key]
        first = sorted(set(data["first_centers"]))
        second = sorted(set(data["second_centers"]))
        ax.scatter(first, [y]*len(first), s=150, color=color, marker="o", label=title)
        ax.scatter(second, [y]*len(second), s=150, color=color, marker="s")
        for pos in first + second:
            ax.text(pos, y+.15, str(pos), ha="center", color=color)
    ax.axvspan(4.5, 7.5, ymin=.50, ymax=.88, color=ORANGE, alpha=.10)
    ax.text(6, 1.37, "centers 5, 6, 7 are skipped", ha="center", fontsize=11, color=ORANGE)
    ax.set(xlim=(.4, 12), ylim=(-.5, 1.75), xlabel="Token index")
    ax.set_yticks([0, 1], ["Continuous", "Original"])
    ax.set_title("Circles: first batch; squares: second batch (8 pairs per batch)")
    ax.legend(loc="lower right", fontsize=10)
    fig.tight_layout(); save(fig, "batch-traversal.png")

    nce = mechanism["nce"]
    raw = [float(np.dot(nce["weights"][i], nce["input"][0])) for i in [2, 0, 4]]
    corrected = [nce["corrected_true_logit"]] + nce["corrected_noise_logits"]
    terms = [math.log1p(math.exp(-corrected[0]))] + [math.log1p(math.exp(z)) for z in corrected[1:]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    xx = np.arange(3)
    axes[0].bar(xx-.18, raw, .36, color=ORANGE, label="Raw dot product")
    axes[0].bar(xx+.18, corrected, .36, color=TEAL, label="After subtracting log expected count")
    axes[0].set_xticks(xx, ["true ID 2\nQ=.4", "noise ID 0\nQ=.8", "noise ID 4\nQ=.2"])
    axes[0].set(title="NCE corrects for how classes are sampled", ylabel="Logit")
    axes[0].legend(fontsize=9, loc="upper left")
    axes[0].set_ylim(-.35, 2.9)
    axes[1].bar(xx, terms, color=[ORANGE, TEAL, TEAL])
    axes[1].set_xticks(xx, ["positive\nsoftplus(-g)", "negative 1\nsoftplus(g)", "negative 2\nsoftplus(g)"])
    for i, value in enumerate(terms):
        axes[1].text(i, value+.06, f"{value:.4f}", ha="center")
    axes[1].set_ylim(0, max(terms)*1.25)
    axes[1].set(title=f"Sum = {nce['tensorflow_loss']:.6f}", ylabel="Loss contribution")
    fig.tight_layout(); save(fig, "nce-terms.png")

    log = training["loss_log"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.semilogy([v["updates"]/1000 for v in log], [v["mean_loss"] for v in log],
                color=ORANGE, linewidth=2.4, marker="o", markersize=3)
    ax.annotate(f"{log[-1]['mean_loss']:.5f}", (log[-1]["updates"]/1000, log[-1]["mean_loss"]),
                xytext=(-68, 17), textcoords="offset points", color=ORANGE, fontsize=13)
    ax.set(title="Full text8 run: 100,001 updates", xlabel="Completed updates (thousands)",
           ylabel="Mean NCE loss (log scale)")
    fig.tight_layout(); save(fig, "text8-loss.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, phase, title, color in [(axes[0], "before", "five: before training", TEAL),
                                     (axes[1], "final", "five: after 100,001 updates", ORANGE)]:
        near = training[phase]["five"]
        ypos = np.arange(len(near))
        ax.barh(ypos, [p["cosine"] for p in near], color=color)
        ax.set_yticks(ypos, [p["word"] for p in near])
        ax.invert_yaxis(); ax.set_xlim(0, 1.05)
        for i, value in enumerate(near):
            ax.text(value["cosine"]+.02, i, f"{value['cosine']:.3f}", va="center", fontsize=10)
        ax.set(title=title, xlabel="Cosine similarity")
    fig.tight_layout(); save(fig, "five-neighbors.png")

    selected = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                "king", "queen", "cat", "dog"]
    ids = [dictionary[w] for w in selected]
    cosine = normalized[ids] @ normalized[ids].T
    fig, ax = plt.subplots(figsize=(10, 8.7))
    im = ax.imshow(cosine, cmap="coolwarm", vmin=-1, vmax=1)
    for i in range(len(ids)):
        for j in range(len(ids)):
            ax.text(j, i, f"{cosine[i,j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(cosine[i,j]) > .75 else "#152b3b")
    ax.set_xticks(range(len(ids)), selected, rotation=45, ha="right")
    ax.set_yticks(range(len(ids)), selected)
    ax.grid(False); ax.set_title("Cosine in the actual 128-dimensional space")
    fig.colorbar(im, ax=ax, shrink=.7); fig.tight_layout()
    save(fig, "cosine-groups.png")

    with threadpool_limits(limits=2):
        projection = TSNE(n_components=2, perplexity=30, init="pca", learning_rate=200.,
                          early_exaggeration=12., max_iter=tsne_iterations,
                          random_state=2017, n_jobs=2).fit_transform(normalized[:500])
    number_words = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"}
    fig, axes = plt.subplots(1, 2, figsize=(15, 8), gridspec_kw={"width_ratios": [1.6, 1]})
    ax, zoom = axes
    ax.scatter(projection[:,0], projection[:,1], s=15, color="#81929b", alpha=.55)
    sparse_labels = {"UNK","people","time","world","war","american","united","new","history",
                     "system","called","up","who","only","of"}
    for i, word in enumerate(vocab[:500]):
        if word in sparse_labels:
            ax.annotate(word, projection[i], xytext=(4, 4), textcoords="offset points",
                        fontsize=9, color="#314958")
    number_ids = [dictionary[w] for w in number_words]
    points = projection[number_ids]
    ax.scatter(points[:,0],points[:,1],s=30,color=ORANGE,zorder=3)
    ax.annotate("number words", (points[:,0].mean(),points[:,1].mean()),
                xytext=(-70,-20),textcoords="offset points",ha="right",color=ORANGE,
                arrowprops={"arrowstyle":"->","color":ORANGE})
    ax.set_title("All 500 vocabulary entries")
    ax.set(xlabel="t-SNE coordinate 1", ylabel="t-SNE coordinate 2")
    zoom.scatter(points[:,0],points[:,1],s=45,color=ORANGE,zorder=3)
    xmin,xmax=points[:,0].min(),points[:,0].max()
    ymin,ymax=points[:,1].min(),points[:,1].max()
    zoom.set_xlim(xmin-.5, xmax+1.9)
    zoom.set_ylim(ymin-.35,ymax+.35)
    ordered = sorted(number_ids, key=lambda i: projection[i,1])
    label_y = np.linspace(ymin-.1,ymax+.1,len(ordered))
    for i, y in zip(ordered,label_y):
        zoom.annotate(vocab[i], xy=projection[i], xytext=(xmax+.65,y),
                      fontsize=11,fontweight="bold",color=ORANGE,va="center",
                      arrowprops={"arrowstyle":"-","color":ORANGE,"lw":.8})
    zoom.set_title("Same projection: number cluster")
    zoom.set(xlabel="t-SNE coordinate 1",ylabel="t-SNE coordinate 2")
    fig.tight_layout(); save(fig, "text8-tsne.png")
    (output / "projection.json").write_text(json.dumps(
        {"method":"t-SNE", "input":"L2-normalized 128D input embeddings, IDs 0..499",
         "seed":2017,"perplexity":30,"learning_rate":200.,"early_exaggeration":12.,
         "iterations":tsne_iterations,"words":vocab[:500],
         "coordinates":projection.tolist()},indent=2),encoding="utf-8")

    # Read the slide's analogy using this exact checkpoint, excluding the three inputs.
    query = normalized[dictionary["king"]] - normalized[dictionary["man"]] + normalized[dictionary["woman"]]
    scores = normalized @ (query / np.linalg.norm(query))
    for word in ["king", "man", "woman"]:
        scores[dictionary[word]] = -np.inf
    order = np.argsort(-scores)
    result = {"analogy_expression":"unit(king) - unit(man) + unit(woman)",
              "top8":[{"word":vocab[int(i)],"cosine":float(scores[i])} for i in order[:8]],
              "queen_rank":int(np.flatnonzero(order == dictionary["queen"])[0] + 1),
              "queen_cosine":float(scores[dictionary["queen"]]),
              "cosine_words":selected,"cosine_matrix":cosine.tolist()}
    (output / "inference.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    (figdir / "figures.json").write_text(json.dumps(saved,indent=2),encoding="utf-8")
    print(json.dumps({"figures":saved,"queen_rank":result["queen_rank"]}),flush=True)
    return saved

if __name__ == "__main__":
    make_plots()
