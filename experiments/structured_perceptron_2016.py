"""Worked examples for Structured Learning 2: Linear Model (HfPw40JPays).
All data below are small, explicitly constructed teaching examples.
Core computations use the Python standard library.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def add(a, b):
    return [x + y for x, y in zip(a, b)]

def subtract(a, b):
    return [x - y for x, y in zip(a, b)]

def example_data(scale=1.0):
    # Candidate order is also the deterministic tie rule: A wins ties.
    return [
        {"id": "document-1", "gold": "B", "candidates": [
            {"id": "A", "sentences": [1, 2], "phi": [2*scale, 0*scale]},
            {"id": "B", "sentences": [1, 3], "phi": [3*scale, 3*scale]},
        ]},
        {"id": "document-2", "gold": "B", "candidates": [
            {"id": "A", "sentences": [1, 3], "phi": [2*scale, 2*scale]},
            {"id": "B", "sentences": [2, 3], "phi": [3*scale, 0*scale]},
        ]},
    ]

def decode(w, example):
    scores = [dot(w, c["phi"]) for c in example["candidates"]]
    # max returns the first index on ties.
    winner = max(range(len(scores)), key=scores.__getitem__)
    return example["candidates"][winner], scores

def train(data, max_passes=20):
    w = [0.0] * len(data[0]["candidates"][0]["phi"])
    history, updates, passes = [], [], []
    for epoch in range(1, max_passes + 1):
        errors = 0
        for example in data:
            predicted, scores = decode(w, example)
            gold = next(c for c in example["candidates"] if c["id"] == example["gold"])
            delta = subtract(gold["phi"], predicted["phi"])
            wrong = predicted["id"] != gold["id"]
            before = w[:]
            if wrong:
                w = add(w, delta)
                errors += 1
            record = {
                "pass": epoch, "example": example["id"],
                "w_before": before, "candidate_scores": scores,
                "predicted": predicted["id"], "gold": gold["id"],
                "wrong": wrong, "delta": delta, "w_after": w[:],
                "gold_minus_predicted_score": dot(before, delta),
            }
            history.append(record)
            if wrong:
                updates.append(dict(record, update=len(updates)+1))
        passes.append({"pass": epoch, "mistakes": errors, "w": w[:]})
        if errors == 0:
            break
    final = []
    for example in data:
        predicted, scores = decode(w, example)
        final.append({"example": example["id"], "scores": scores,
                      "prediction": predicted["id"], "gold": example["gold"]})
    return {"weights": w, "passes": passes, "history": history,
            "updates": updates, "final": final,
            "converged": passes[-1]["mistakes"] == 0,
            "accuracy": sum(r["prediction"] == r["gold"] for r in final) / len(final)}

def geometry(data, result, separator=(1.0, 0.0)):
    norm_u = math.sqrt(dot(separator, separator))
    if abs(norm_u - 1) > 1e-12:
        raise ValueError("The separating direction must have unit length.")
    differences = []
    for example in data:
        gold = next(c for c in example["candidates"] if c["id"] == example["gold"])
        differences.extend(subtract(gold["phi"], c["phi"])
                           for c in example["candidates"] if c["id"] != gold["id"])
    margin = min(dot(separator, d) for d in differences)
    radius_squared = max(dot(d, d) for d in differences)
    rows = []
    for item in result["updates"]:
        k, w = item["update"], item["w_after"]
        norm_squared = dot(w, w)
        alignment = dot(separator, w)
        cosine = alignment / math.sqrt(norm_squared)
        rows.append({
            "update": k, "w": w, "alignment": alignment,
            "alignment_lower_bound": k*margin,
            "norm_squared": norm_squared, "norm_squared_upper_bound": k*radius_squared,
            "cosine": cosine,
            "cosine_lower_bound": math.sqrt(k)*margin/math.sqrt(radius_squared),
            "angle_degrees": math.degrees(math.acos(max(-1.0, min(1.0, cosine)))),
            "previous_w_dot_delta": dot(item["w_before"], item["delta"]),
            "delta_norm_squared": dot(item["delta"], item["delta"]),
        })
    return {"unit_separator": list(separator), "delta": margin,
            "R_squared": radius_squared, "R": math.sqrt(radius_squared),
            "mistake_bound": radius_squared / margin**2, "rows": rows}

def input_only_example():
    data = [{"id": "same-input-features", "gold": "B", "candidates": [
        {"id": "A", "phi": [2.0, 3.0]},
        {"id": "B", "phi": [2.0, 3.0]},
    ]}]
    predicted, scores = decode([1.0, -1.0], data[0])
    return {"w": [1.0, -1.0], "scores": scores, "predicted": predicted["id"],
            "gold_minus_predicted_features": [0.0, 0.0],
            "training": train(data, max_passes=3)}

def inconsistent_data():
    # Same observed input and features, opposite annotations.
    candidates = [{"id": "A", "phi": [1.0, 0.0]},
                  {"id": "B", "phi": [0.0, 1.0]}]
    return [
        {"id": "same-x-label-A", "gold": "A", "candidates": candidates},
        {"id": "same-x-label-B", "gold": "B", "candidates": candidates},
    ]

def compare_orders():
    forward = train(example_data())
    reverse = train(list(reversed(example_data())))
    return {
        "forward": {"weights": forward["weights"], "updates": len(forward["updates"]),
                    "passes": forward["passes"]},
        "reverse": {"weights": reverse["weights"], "updates": len(reverse["updates"]),
                    "passes": reverse["passes"]},
    }

def compute():
    data = example_data()
    base = train(data)
    doubled_data = example_data(2.0)
    doubled = train(doubled_data)
    return {
        "description": "Constructed two-candidate summary examples; candidate A wins ties.",
        "data": data, "training": base, "geometry": geometry(data, base),
        "scaled": {"factor": 2.0, "data": doubled_data, "training": doubled,
                   "geometry": geometry(doubled_data, doubled)},
        "input_only": input_only_example(),
        "inconsistent": train(inconsistent_data(), max_passes=5),
        "order_comparison": compare_orders(),
    }

# PLOT_FUNCTIONS
def make_figures(result, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "#faf8f3",
                         "axes.facecolor": "#faf8f3"})
    colors = ["#32617c", "#dd783d", "#487f63", "#86558c", "#bd514c"]

    fig, ax = plt.subplots(figsize=(12.8, 6.2), dpi=100)
    path = [[0, 0]] + [r["w_after"] for r in result["training"]["updates"]]
    for n, (a, b) in enumerate(zip(path[:-1], path[1:])):
        ax.annotate("", xy=b, xytext=a,
                    arrowprops={"arrowstyle": "->", "color": colors[n], "lw": 2.5})
    offsets = [(-25,-20), (-15,15), (-48,12), (-20,-24), (5,10), (8,-22)]
    for n, (p, offset) in enumerate(zip(path, offsets)):
        ax.scatter(*p, s=85, color="#173a4f", zorder=4)
        ax.annotate(f"$w_{n}$ = ({p[0]:g}, {p[1]:g})", p,
                    xytext=offset, textcoords="offset points", fontsize=13)
    ax.axhline(0, color="#b1a99a", lw=1)
    ax.axvline(0, color="#b1a99a", lw=1)
    ax.set(xlim=(-.7,6), ylim=(-1.65,3.75), xlabel="$w_1$ coordinate",
           ylabel="$w_2$ coordinate", title="Five updates: each arrow adds gold features minus predicted features")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=.15)
    fig.tight_layout()
    path_png = folder/"weight-path.png"
    fig.savefig(path_png)
    Image.open(path_png).save(folder/"weight-path.webp", quality=95)
    path_png.unlink()
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6), dpi=100)
    rows = result["geometry"]["rows"]
    ks = [r["update"] for r in rows]
    axes[0].plot(ks, [r["cosine"] for r in rows], "o-", color="#32617c", lw=2, label="Actual cosine")
    axes[0].plot(ks, [r["cosine_lower_bound"] for r in rows], "s--", color="#dd783d", lw=2,
                 label=r"Lower bound $\sqrt{k}\delta/R$")
    axes[0].annotate("Decrease at update 4", xy=(4, rows[3]["cosine"]),
                     xytext=(2.15,.71), arrowprops={"arrowstyle":"->","color":"#8c4b43"},
                     fontsize=11, color="#8c4b43")
    axes[0].set(xlabel="Number of updates k", ylabel="Cosine with u = (1, 0)", ylim=(.2,1.1),
                title="The bound rises; the actual cosine can fall")
    axes[0].set_xticks(ks)
    axes[0].legend(fontsize=11, loc="lower right")
    axes[1].plot(ks, [r["norm_squared"] for r in rows], "o-", color="#32617c", lw=2,
                 label=r"Actual $\|w_k\|^2$")
    axes[1].plot(ks, [r["norm_squared_upper_bound"] for r in rows], "s--", color="#dd783d", lw=2,
                 label=r"Upper bound $kR^2=10k$")
    axes[1].set(xlabel="Number of updates k", ylabel="Squared norm",
                title="The squared norm stays below the bound")
    axes[1].set_xticks(ks)
    axes[1].legend(fontsize=11)
    for ax in axes: ax.grid(alpha=.15)
    fig.tight_layout()
    png = folder/"proof-bounds.png"
    fig.savefig(png)
    Image.open(png).save(folder/"proof-bounds.webp", quality=95)
    png.unlink()
    plt.close(fig)

def main():
    root = Path(__file__).resolve().parents[1]
    result = compute()
    out = root/"experiments/output/structured-perceptron-2016"
    out.mkdir(parents=True, exist_ok=True)
    (out/"results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    make_figures(result, root/"assets/diagrams/structured-perceptron2016")
    print(json.dumps({
        "updates": len(result["training"]["updates"]),
        "weights": result["training"]["weights"],
        "mistakes_per_pass": [p["mistakes"] for p in result["training"]["passes"]],
        "bound": result["geometry"]["mistake_bound"],
        "cosines": [r["cosine"] for r in result["geometry"]["rows"]],
        "scaled_updates": len(result["scaled"]["training"]["updates"]),
        "scaled_weights": result["scaled"]["training"]["weights"],
        "scaled_bound": result["scaled"]["geometry"]["mistake_bound"],
        "inconsistent_updates": len(result["inconsistent"]["updates"]),
        "inconsistent_accuracy": result["inconsistent"]["accuracy"],
        "order_comparison": result["order_comparison"],
    }, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
