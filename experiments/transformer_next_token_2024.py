"""2024 Transformer lesson: small, fully inspectable forward computations.

The lecture supplies the attention weights. Vectors, BPE corpus, and the
two-block numerical model are author examples. No language-model training.
"""
from pathlib import Path
from collections import Counter
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/transformer-next-token-2024"
FIG = ROOT / "assets/experiments/transformer-next-token-2024"

def softmax(x, axis=-1):
    shifted = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=axis, keepdims=True)

def bpe_example():
    frequency = {"cat": 4, "cats": 2, "car": 3, "cars": 1}
    splits = {word: list(word) for word in frequency}
    history = []
    merges = []
    for _ in range(3):
        counts = Counter()
        for word, parts in splits.items():
            for pair in zip(parts, parts[1:]):
                counts[pair] += frequency[word]
        # The first three winners have distinct frequencies: 10, 6, 4.
        pair = max(counts, key=counts.get)
        merged = "".join(pair)
        merges.append(pair)
        for word, parts in splits.items():
            new, i = [], 0
            while i < len(parts):
                if i + 1 < len(parts) and tuple(parts[i:i+2]) == pair:
                    new.append(merged)
                    i += 2
                else:
                    new.append(parts[i])
                    i += 1
            splits[word] = new
        history.append({
            "pair": list(pair), "frequency": counts[pair], "new_token": merged,
            "splits": {word: list(parts) for word, parts in splits.items()},
            "corpus_tokens": sum(frequency[w] * len(p) for w, p in splits.items()),
        })
    parts = list("cart")
    for pair in merges:
        new, i = [], 0
        while i < len(parts):
            if i + 1 < len(parts) and tuple(parts[i:i+2]) == pair:
                new.append("".join(pair))
                i += 2
            else:
                new.append(parts[i])
                i += 1
        parts = new
    return {
        "corpus_frequency": frequency, "initial_corpus_tokens": 33,
        "initial_alphabet": sorted(set("".join(frequency))),
        "history": history, "new_word": "cart", "new_word_tokens": parts,
    }

def weighted_examples():
    values = np.array([[1, 0], [0, 2], [2, 1], [-1, 1], [1, 3]], dtype=float)
    weights = {
        "query3": np.array([0, .1, .5, 0, .4]),
        "query4": np.array([.3, 0, 0, .3, .4]),
        "causal_query3": np.array([0, .3, .7, 0, 0]),
        "query3_head2": np.array([0, .3, .4, .3, 0]),
    }
    original = np.array([
        [.5, 0, 0, .3, .1],
        [.5, .9, .1, 0, .2],
        [0, 0, .5, 0, .2],
        [0, 0, 0, .3, .2],
        [0, .4, .4, .4, .2],
    ])
    return {
        "value_vectors_author_example": values.tolist(),
        "lecture_weights": {k: w.tolist() for k, w in weights.items()},
        "weighted_outputs": {k: (w @ values).tolist() for k, w in weights.items()},
        "original_slide_matrix_key_rows_query_columns": original.tolist(),
        "original_slide_column_sums": original.sum(axis=0).tolist(),
        "original_slide_matrix_time": 1350,
        "masking_same_weights_example": (weights["query3"][:3] / weights["query3"][:3].sum()).tolist(),
    }

def layer_norm(x):
    return (x - x.mean(axis=-1, keepdims=True)) / np.sqrt(
        x.var(axis=-1, keepdims=True) + 1e-5
    )

def make_model(seed=2024):
    rng = np.random.default_rng(seed)
    blocks = []
    for _ in range(2):
        blocks.append({
            "wq": rng.normal(0, .35, (4, 4)),
            "wk": rng.normal(0, .35, (4, 4)),
            "wv": rng.normal(0, .35, (4, 4)),
            "wo": rng.normal(0, .35, (4, 4)),
            "w1": rng.normal(0, .25, (4, 6)),
            "b1": rng.normal(0, .05, 6),
            "w2": rng.normal(0, .25, (6, 4)),
            "b2": rng.normal(0, .05, 4),
        })
    return blocks

def project(x, w):
    # [tokens, model_dim] -> [heads, tokens, head_dim]
    return (x @ w).reshape(len(x), 2, 2).transpose(1, 0, 2)

def feed_forward(x, block):
    return np.maximum(0, x @ block["w1"] + block["b1"]) @ block["w2"] + block["b2"]

def full_forward(x, blocks, causal=True):
    h = np.array(x, dtype=float)
    caches, states, all_attention = [], [], []
    n = len(h)
    for block in blocks:
        z = layer_norm(h)
        q, k, v = [project(z, block[name]) for name in ("wq", "wk", "wv")]
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(2)
        if causal:
            scores = np.where(np.triu(np.ones((n, n), dtype=bool), 1)[None], -np.inf, scores)
        a = softmax(scores)
        combined = (a @ v).transpose(1, 0, 2).reshape(n, 4)
        h = h + combined @ block["wo"]
        h = h + feed_forward(layer_norm(h), block)
        caches.append({"k": k.copy(), "v": v.copy()})
        states.append(h.copy())
        all_attention.append(a.copy())
    return h, caches, states, all_attention

def cached_step(new_x, blocks, caches):
    h = np.asarray(new_x, dtype=float).reshape(1, 4)
    new_caches, states, all_attention = [], [], []
    for block, cache in zip(blocks, caches):
        z = layer_norm(h)
        q, new_k, new_v = [project(z, block[name]) for name in ("wq", "wk", "wv")]
        k = np.concatenate([cache["k"], new_k], axis=1)
        v = np.concatenate([cache["v"], new_v], axis=1)
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(2)
        a = softmax(scores)
        combined = (a @ v).transpose(1, 0, 2).reshape(1, 4)
        h = h + combined @ block["wo"]
        h = h + feed_forward(layer_norm(h), block)
        new_caches.append({"k": k, "v": v})
        states.append(h.copy())
        all_attention.append(a.copy())
    return h, new_caches, states, all_attention

def cache_example():
    # Six already embedded positions. Appending leaves the first five unchanged.
    x = np.array([
        [1.0, 0.0, .5, -.5], [0, 1, -.5, .5],
        [.5, .2, 1, -.2], [-.3, .7, .1, 1.2],
        [.2, -.1, .8, .4], [1.1, -.8, .3, .6],
    ])
    blocks = make_model()
    old, cache, old_states, _ = full_forward(x[:5], blocks, causal=True)
    full, _, new_states, attention = full_forward(x, blocks, causal=True)
    cached, new_cache, cached_states, cached_attention = cached_step(x[5], blocks, cache)
    bi_old, _, bi_old_states, _ = full_forward(x[:5], blocks, causal=False)
    bi_new, _, bi_new_states, bi_attention = full_forward(x, blocks, causal=False)
    per_layer = []
    for i in range(2):
        per_layer.append({
            "layer": i + 1,
            "causal_prefix_max_abs_difference": float(np.max(np.abs(new_states[i][:5] - old_states[i]))),
            "bidirectional_prefix_max_abs_difference": float(np.max(np.abs(bi_new_states[i][:5] - bi_old_states[i]))),
            "cached_new_token_max_abs_difference": float(np.max(np.abs(cached_states[i][0] - new_states[i][5]))),
            "cache_k_shape": list(new_cache[i]["k"].shape),
            "cache_v_shape": list(new_cache[i]["v"].shape),
        })
    return {
        "input_vectors": x.tolist(), "seed": 2024, "layers": 2, "heads": 2,
        "model_dimension": 4, "head_dimension": 2, "ffn_inner_dimension": 6,
        "normalization": "pre-layer-norm; epsilon=1e-5; no dropout",
        "parameters": [{k: v.tolist() for k, v in block.items()} for block in blocks],
        "per_layer": per_layer,
        "full_last_token": full[-1].tolist(),
        "cached_last_token": cached[0].tolist(),
        "causal_first_layer_head0": attention[0][0].tolist(),
        "bidirectional_first_layer_head0": bi_attention[0][0].tolist(),
        "cached_new_token_first_layer_head0": cached_attention[0][0, 0].tolist(),
        "bidirectional_prefix_per_token_l2": np.linalg.norm(bi_new[:5] - bi_old, axis=1).tolist(),
        "causal_prefix_per_token_l2": np.linalg.norm(full[:5] - old, axis=1).tolist(),
        "pair_counts_for_append": {
            "full_dense_6_tokens_2_layers_2_heads": 6 * 6 * 2 * 2,
            "full_causal_valid_pairs": (6 * 7 // 2) * 2 * 2,
            "cached_new_token_pairs": 6 * 2 * 2,
        },
    }

def output_example():
    h = np.array([1., 2.])
    w = np.array([[1., 0., -1.], [.5, .5, .5]])
    logits = h @ w
    p = softmax(logits)
    return {
        "last_hidden": h.tolist(), "output_matrix": w.tolist(),
        "vocabulary": ["論", "課", "！"], "logits": logits.tolist(),
        "probabilities": p.tolist(), "target_index": 0,
        "target_negative_log_probability": float(-np.log(p[0])),
    }

def run():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    result = {
        "purpose": "Author-created arithmetic examples for the 2024 Transformer lecture",
        "bpe": bpe_example(), "weighted_sums": weighted_examples(),
        "cache": cache_example(), "output": output_example(),
        "long_context": [
            {"tokens": n, "dense_pairs_per_head_layer": n*n,
             "causal_valid_pairs_per_head_layer": n*(n+1)//2,
             "one_new_query_pairs": n}
            for n in [5, 1000, 10000, 100000]
        ],
        "numpy_version": np.__version__,
    }
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    c = result["cache"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, key, title in zip(axes[:2],
            ["causal_first_layer_head0", "bidirectional_first_layer_head0"],
            ["Causal: keys up to each query", "Bidirectional: all six keys"]):
        im = ax.imshow(c[key], cmap="Blues", vmin=0, vmax=1)
        ax.set(xticks=range(6), xticklabels=range(1, 7),
               yticks=range(6), yticklabels=range(1, 7),
               xlabel="Key position", ylabel="Query position", title=title)
        for i, row in enumerate(c[key]):
            for j, a in enumerate(row):
                ax.text(j, i, f"{a:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if a > .55 else "black")
    axes[2].bar(np.arange(5) - .17, c["causal_prefix_per_token_l2"], width=.34, label="Causal", color="#2a7b98")
    axes[2].bar(np.arange(5) + .17, c["bidirectional_prefix_per_token_l2"], width=.34, label="Bidirectional", color="#c9744b")
    axes[2].set(xticks=range(5), xticklabels=range(1, 6), xlabel="Old prefix position",
                ylabel="L2 change after appending token 6", title="Two blocks: old states")
    axes[2].legend()
    fig.savefig(FIG / "causal-prefix-cache.png", dpi=150)
    plt.close(fig)
    n = np.logspace(0, 5, 100)
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    ax.loglog(n, n*n, label="Dense prefill: n squared", color="#2a7b98")
    ax.loglog(n, n*(n+1)/2, label="Causal valid pairs: n(n+1)/2", color="#c9744b")
    ax.loglog(n, n, label="One cached decode query: n", color="#657b3c")
    ax.set(xlabel="Context length n", ylabel="Pairs per layer and head", title="Pair counts, not measured wall-clock time")
    ax.grid(alpha=.2)
    ax.legend()
    fig.savefig(FIG / "pair-counts.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.8), constrained_layout=True)
    p = result["output"]["probabilities"]
    bars = ax.bar(["token A", "token B", "token C"], p, color=["#2a7b98", "#90b3c3", "#bfd3dc"])
    ax.set(ylim=(0, 1), ylabel="Next-token probability", title="Logits [2, 1, 0] through softmax")
    for bar, prob in zip(bars, p):
        ax.text(bar.get_x()+bar.get_width()/2, prob+.02, f"{prob:.6f}", ha="center")
    fig.savefig(FIG / "next-token-softmax.png", dpi=150)
    plt.close(fig)
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    result = run()
    print(json.dumps({
        "bpe_merges": result["bpe"]["history"],
        "weighted_outputs": result["weighted_sums"]["weighted_outputs"],
        "slide_column_sums": result["weighted_sums"]["original_slide_column_sums"],
        "cache": result["cache"]["per_layer"],
        "output_probabilities": result["output"]["probabilities"],
        "long_context": result["long_context"],
    }, ensure_ascii=False, indent=2))
