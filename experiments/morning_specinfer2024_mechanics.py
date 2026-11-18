"""CPU teaching experiments for SpecInfer. NumPy, Matplotlib and Pillow only."""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

PATHS = [
    ["machine", "learning", "algorithm", "is"],
    ["machine", "learning", "system", "design"],
    ["machine", "translation", "models", "are"],
    ["machine", "translation", "system", "design"],
]
TOKENS = ["A", "B", "C", "D"]
DEFAULT_P = np.array([.15, .30, .40, .15])
DEFAULT_QS = [np.array([.50, .20, .20, .10]), np.array([.10, .50, .30, .10])]
PAPER_CP_GREEDY = np.array([2.58, 3.24, 3.46, 3.59, 3.69])
COLORS = ["#177d87", "#ea9756", "#8f79b5", "#d8dee6"]
plt.rcParams.update({
    "font.family": ["Microsoft JhengHei", "DejaVu Sans"],
    "font.size": 11, "axes.unicode_minus": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "#fbfaf7", "axes.facecolor": "#fbfaf7",
    "savefig.facecolor": "#fbfaf7",
})

def make_tree(paths=PATHS):
    prefixes = {}
    nodes = []
    for path in paths:
        for depth in range(len(path)):
            prefix = tuple(path[:depth + 1])
            if prefix not in prefixes:
                index = len(nodes)
                parent = prefixes.get(prefix[:-1], -1)
                prefixes[prefix] = index
                nodes.append({"id": index, "token": prefix[-1], "depth": depth,
                              "parent": parent, "prefix": list(prefix)})
    ancestors = []
    mask = np.zeros((len(nodes), len(nodes)), dtype=bool)
    for n in nodes:
        a = n["id"]
        lineage = []
        while a >= 0:
            lineage.append(a)
            a = nodes[a]["parent"]
        lineage.reverse()
        ancestors.append(lineage)
        mask[n["id"], lineage] = True
    return nodes, ancestors, mask

def expansion(config):
    layer = 1
    levels = []
    for k in config:
        layer *= k
        levels.append(layer)
    return {"config": list(config), "nodes_per_new_depth": levels,
            "speculative_nodes": sum(levels), "with_root": 1 + sum(levels),
            "leaves": levels[-1] if levels else 1}

def softmax(x):
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def attention_experiment(seed=42):
    nodes, ancestors, mask = make_tree()
    n, d = len(nodes), 8
    rng = np.random.default_rng(seed)
    vocab = list(dict.fromkeys(x["token"] for x in nodes))
    embeddings = rng.normal(0, .5, (len(vocab), d))
    positions = rng.normal(0, .25, (n, d))
    token_ids = np.array([vocab.index(x["token"]) for x in nodes])
    depths = np.array([x["depth"] for x in nodes])
    weights = []
    for _ in range(2):
        weights.append([rng.normal(0, 1 / np.sqrt(d), (d, d)) for _ in range(4)]
                       + [rng.normal(0, 1 / np.sqrt(d), (d, 16)),
                          rng.normal(0, .25, (16, d))])
    head = rng.normal(0, .25, (d, len(vocab)))

    def forward(ids, pos, allowed):
        x = embeddings[ids] + positions[pos]
        for wq, wk, wv, wo, w1, w2 in weights:
            q, k, v = x @ wq, x @ wk, x @ wv
            scores = q @ k.T / np.sqrt(d)
            a = softmax(np.where(allowed, scores, -np.inf))
            x = x + .25 * (a @ v) @ wo
            x = x + .1 * np.tanh(x @ w1) @ w2
        return x @ head

    tree = forward(token_ids, depths, mask)
    reference = []
    for path in ancestors:
        m = len(path)
        reference.append(forward(token_ids[path], np.arange(m),
                                 np.tril(np.ones((m, m), dtype=bool)))[-1])
    reference = np.array(reference)
    wrong_mask = forward(token_ids, depths, np.tril(np.ones((n, n), dtype=bool)))
    wrong_positions = forward(token_ids, np.arange(n), mask)
    errors = {
        "tree_and_depth": np.max(np.abs(tree - reference), axis=1),
        "ordinary_triangular": np.max(np.abs(wrong_mask - reference), axis=1),
        "flat_positions": np.max(np.abs(wrong_positions - reference), axis=1),
    }
    v = np.array([1., 2., 100., 200., 4., 8., 3., 5., 7., 6., 9.])
    query = 5
    visible = np.flatnonzero(mask[query])
    flat_visible = np.arange(query + 1)
    return {
        "seed": seed, "layers": 2, "hidden_dim": d, "vocab": vocab,
        "reference_logits": reference.tolist(), "tree_logits": tree.tolist(),
        "max_abs_error": {k: float(x.max()) for k, x in errors.items()},
        "per_node_max_abs_error": {k: x.tolist() for k, x in errors.items()},
        "uniform_attention": {
            "query_node": query, "values": v.tolist(), "tree_visible": visible.tolist(),
            "triangular_visible": flat_visible.tolist(),
            "tree_mean": float(v[visible].mean()),
            "triangular_mean": float(v[flat_visible].mean()),
            "cross_branch_nodes": [int(x) for x in flat_visible if x not in visible],
        },
    }

def greedy_verify(nodes, target_next, eos="<eos>", max_new_tokens=128):
    u, emitted, accepted = 0, [], []
    while len(emitted) < max_new_tokens:
        t = target_next[tuple(nodes[u]["prefix"])]
        child = next((n["id"] for n in nodes
                      if n["parent"] == u and n["token"] == t), None)
        emitted.append(t)
        if child is not None:
            accepted.append(child)
        if t == eos or child is None or len(emitted) == max_new_tokens:
            break
        u = child
    return {"emitted": emitted, "accepted_node_ids": accepted,
            "new_output_count": len(emitted), "accepted_draft_count": len(accepted),
            "evaluated_path_ids": [0] + accepted,
            "appended_token_has_current_tree_kv": len(emitted) == len(accepted)}

def greedy_experiment():
    nodes, _, _ = make_tree()
    target = {
        ("machine",): "learning",
        ("machine", "learning"): "system",
        ("machine", "learning", "algorithm"): "is",
        ("machine", "learning", "algorithm", "is"): "useful",
        ("machine", "learning", "system"): "optimization",
        ("machine", "learning", "system", "design"): "<eos>",
        ("machine", "translation"): "models",
        ("machine", "translation", "models"): "are",
        ("machine", "translation", "models", "are"): "useful",
        ("machine", "translation", "system"): "design",
        ("machine", "translation", "system", "design"): "<eos>",
    }
    tree = greedy_verify(nodes, target)
    line_nodes, _, _ = make_tree([PATHS[0]])
    line = greedy_verify(line_nodes, target)
    eos_nodes, _, _ = make_tree([["machine", "learning", "<eos>", "unused"]])
    eos_target = {("machine",): "learning", ("machine", "learning"): "<eos>"}
    eos_case = greedy_verify(eos_nodes, eos_target)
    capped = greedy_verify(nodes, target, max_new_tokens=1)
    tree["cache_commit"] = [{"tree_id": i, "request_depth": nodes[i]["depth"],
                            "token": nodes[i]["token"]} for i in tree["evaluated_path_ids"]]
    return {"target_next": [{"prefix": list(k), "next": v} for k, v in target.items()],
            "tree": tree, "first_linear_draft": line, "eos_case": eos_case,
            "max_new_tokens_1": capped}

def mss_exact(p, qs):
    """Each proposal is drawn from its own q, independently of earlier proposals."""
    residual = np.array(p, dtype=float)
    reach = 1.
    components, stages = [], []
    for j, q in enumerate(qs):
        q = np.asarray(q, dtype=float)
        overlap = np.minimum(residual, q)
        accepted_cond = float(overlap.sum())
        components.append(reach * overlap)
        remainder = np.maximum(residual - q, 0)
        reject_cond = float(remainder.sum())
        next_residual = remainder / reject_cond if reject_cond > 1e-14 else np.zeros_like(p)
        stages.append({
            "proposal": j + 1, "q": q.tolist(), "target_before": residual.tolist(),
            "reach_probability": reach, "accepted_given_reached": accepted_cond,
            "accepted_unconditional": float(reach * accepted_cond),
            "rejected_given_reached": reject_cond, "residual_after": next_residual.tolist(),
        })
        reach *= reject_cond
        residual = next_residual
        if reach < 1e-14:
            break
    fallback = reach * residual
    out = sum(components, np.zeros_like(p)) + fallback
    return {"p": np.array(p).tolist(), "stages": stages,
            "acceptance_components": [c.tolist() for c in components],
            "fallback_component": fallback.tolist(), "output_distribution": out.tolist(),
            "all_rejected": reach, "draft_retained": 1 - reach}

def mss_enumerate(p, qs):
    """Independent check: sum over every candidate tuple and each accept/reject branch."""
    out = np.zeros_like(p, dtype=float)
    fallback_total = 0.
    for candidates in itertools.product(range(len(p)), repeat=len(qs)):
        tuple_mass = float(np.prod([q[t] for q, t in zip(qs, candidates)]))
        reach = tuple_mass
        residual = np.array(p, dtype=float)
        for q, t in zip(qs, candidates):
            accept = min(1., residual[t] / q[t]) if q[t] > 0 else 0.
            out[t] += reach * accept
            reach *= 1 - accept
            rem = np.maximum(residual - q, 0)
            if rem.sum() > 1e-14:
                residual = rem / rem.sum()
            else:
                reach = 0.
                break
        out += reach * residual
        fallback_total += reach
    return {"candidate_tuples": len(p) ** len(qs),
            "output_distribution": out.tolist(), "all_rejected": float(fallback_total)}

def mss_simulate(p, qs, n=100000, seed=91):
    rng = np.random.default_rng(seed)
    # All draws use the specified proposal distributions, including after a rejection.
    proposals = [rng.choice(len(p), n, p=q) for q in qs]
    uniforms = [rng.random(n) for q in qs]
    output = np.full(n, -1, dtype=int)
    residual = np.array(p, dtype=float)
    for q, candidates, u in zip(qs, proposals, uniforms):
        ratios = np.divide(residual, q, out=np.zeros_like(residual), where=q > 0)
        accepted = (output < 0) & (u < np.minimum(1, ratios[candidates]))
        output[accepted] = candidates[accepted]
        rem = np.maximum(residual - q, 0)
        if rem.sum() <= 1e-14:
            break
        residual = rem / rem.sum()
    rejected = output < 0
    output[rejected] = rng.choice(len(p), int(rejected.sum()), p=residual)
    return {"n": n, "seed": seed, "counts": np.bincount(output, minlength=len(p)).tolist(),
            "frequencies": (np.bincount(output, minlength=len(p)) / n).tolist(),
            "fallback_count": int(rejected.sum())}

def proposal_experiment(p, q):
    picked = int(np.argmax(q))
    wrong_accept = min(1., p[picked] / q[picked])
    residual = np.maximum(p - q, 0)
    residual = residual / residual.sum() if residual.sum() > 1e-14 else np.zeros_like(p)
    wrong = (1 - wrong_accept) * residual
    wrong[picked] += wrong_accept
    delta = np.zeros_like(p)
    delta[picked] = 1.
    correct = mss_exact(p, [delta])
    return {"argmax_token": TOKENS[picked], "actual_proposal": delta.tolist(),
            "wrong_softmax_q_output": wrong.tolist(),
            "correct_point_mass_q_output": correct["output_distribution"]}

def results(seed=42, p=None, qs=None):
    p = DEFAULT_P.copy() if p is None else np.asarray(p, dtype=float)
    qs = [q.copy() for q in DEFAULT_QS] if qs is None else [np.asarray(q, dtype=float) for q in qs]
    nodes, ancestors, mask = make_tree()
    mss = mss_exact(p, qs)
    naive_reject = float(np.dot(p, np.prod(1 - np.array(qs), axis=0)))
    budget = [expansion([1, 1, k, 1, 1, 1, 1, 1]) for k in range(1, 6)]
    bytes_per_token = 32 * 4 * 128 * 2 * 2
    return {
        "kind": "CPU teaching calculations; no GPU latency experiment",
        "tree": {"paths": PATHS, "nodes": nodes, "ancestors": ancestors,
                 "allowed_mask": mask.astype(int).tolist(),
                 "independent_path_slots": sum(map(len, PATHS)),
                 "shared_tree_slots": len(nodes)},
        "expansion_221": expansion([2, 2, 1]),
        "expansion_default": expansion([1, 1, 3, 1, 1, 1, 1, 1]),
        "expansion_all3": expansion([3] * 8),
        "attention": attention_experiment(seed), "greedy": greedy_experiment(),
        "mss": mss, "mss_enumerated": mss_enumerate(p, qs),
        "mss_reverse": mss_exact(p, list(reversed(qs))),
        "naive_sampling": {"all_rejected": naive_reject, "draft_retained": 1 - naive_reject},
        "simulation": mss_simulate(p, qs),
        "actual_proposal": proposal_experiment(p, qs[0]),
        "width": {"configurations": budget, "paper_v4_CP_greedy": PAPER_CP_GREEDY.tolist(),
                  "k3_to_k5_output_ratio": float(PAPER_CP_GREEDY[4] / PAPER_CP_GREEDY[2]),
                  "k3_to_k5_node_ratio": budget[4]["speculative_nodes"] / budget[2]["speculative_nodes"]},
        "kv_example": {"layers": 32, "kv_heads": 4, "head_dim": 128,
                       "key_and_value": 2, "bytes_per_element": 2,
                       "bytes_per_token": bytes_per_token,
                       "speculative_MiB": [b["speculative_nodes"] * bytes_per_token / 2**20 for b in budget]},
    }

def plots(r, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    def save(fig, name):
        fig.tight_layout()
        path = directory / (name + ".png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(path.as_posix())
    nodes = r["tree"]["nodes"]
    xy = [(0, 4.5), (1, 7), (2, 8.25), (3, 8.25), (2, 5.75), (3, 5.75),
          (1, 2), (2, 3.25), (3, 3.25), (2, .75), (3, .75)]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    accepted = set(r["greedy"]["tree"]["accepted_node_ids"]) | {0}
    for n in nodes:
        i, parent = n["id"], n["parent"]
        if parent >= 0:
            color = COLORS[0] if i in accepted and parent in accepted else "#b6b8bf"
            ax.plot([xy[parent][0], xy[i][0]], [xy[parent][1], xy[i][1]], color=color, lw=2, zorder=0)
        ax.text(*xy[i], f'{i}  {n["token"]}', ha="center", va="center",
                bbox=dict(boxstyle="round,pad=.45", fc="#d9edef" if i in accepted else "white",
                          ec=COLORS[0] if i in accepted else "#a9acb2"))
    ax.set_xlim(-.4, 3.6); ax.set_ylim(-.1, 9)
    ax.set_xticks(range(4), [f"深度 {i}" for i in range(4)])
    ax.set_yticks([]); ax.set_title("相同完整前綴共用節點；同字、不同前綴保留兩份")
    ax.text(0, -.08, "綠色：這輪真正走到的節點；system 後追加 optimization", transform=ax.transAxes)
    for s in ax.spines.values(): s.set_visible(False)
    save(fig, "prefix-tree")

    mask = np.array(r["tree"]["allowed_mask"], dtype=bool)
    tril = np.tril(np.ones_like(mask))
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.4))
    for ax, data, title in zip(axes, [mask.astype(int), mask.astype(int) + 2 * (tril & ~mask)],
                                ["依祖先決定可見位置", "普通下三角多讀了其他分支"]):
        ax.imshow(data, cmap=ListedColormap(["#f1f0ea", "#177d87", "#d86c62"]), vmin=0, vmax=2)
        ax.set_xticks(range(len(nodes))); ax.set_yticks(range(len(nodes)))
        ax.set_xlabel("鍵：被讀取的節點 ID"); ax.set_ylabel("查詢：目前節點 ID"); ax.set_title(title)
    fig.legend(handles=[Patch(color="#177d87", label="祖先與自己"),
                        Patch(color="#d86c62", label="多讀的分支")], loc="lower center", ncol=2, bbox_to_anchor=(.5, -.04))
    save(fig, "tree-masks")

    ua = r["attention"]["uniform_attention"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    ids = ua["triangular_visible"]
    axes[0].bar([str(i) for i in ids], np.array(ua["values"])[ids],
                color=[COLORS[0] if i in ua["tree_visible"] else "#d86c62" for i in ids])
    axes[0].set_title(f'查詢節點 {ua["query_node"]}：所有分數設為 0')
    axes[0].set_xlabel("節點 ID"); axes[0].set_ylabel("純量 V")
    means = [ua["tree_mean"], ua["triangular_mean"]]
    axes[1].bar(["祖先遮罩", "普通下三角"], means, color=[COLORS[0], "#d86c62"])
    for i, v in enumerate(means): axes[1].text(i, v + max(means) * .02, f"{v:g}", ha="center")
    axes[1].set_ylim(0, max(means) * 1.2); axes[1].set_ylabel("注意力輸出：可見 V 的平均")
    axes[1].set_title("旁支的兩個值直接改變結果")
    save(fig, "attention-averages")

    fig, ax = plt.subplots(figsize=(10.2, 4.7))
    styles = [("tree_and_depth", "樹遮罩＋深度位置", COLORS[0]),
              ("ordinary_triangular", "普通下三角＋深度位置", "#d86c62"),
              ("flat_positions", "樹遮罩＋攤平位置", COLORS[2])]
    for key, title, color in styles:
        ax.plot(range(len(nodes)), r["attention"]["per_node_max_abs_error"][key], marker="o", color=color, label=title)
    ax.set_xlabel("節點 ID"); ax.set_ylabel("相對於逐路徑計算的最大 logit 差")
    ax.set_title(f'兩層固定權重注意力；正確樹計算最大差 {r["attention"]["max_abs_error"]["tree_and_depth"]:.2g}')
    ax.legend(); save(fig, "operator-errors")

    fig, ax = plt.subplots(figsize=(8.7, 4.9))
    bottom = np.zeros(len(TOKENS))
    components = r["mss"]["acceptance_components"] + [r["mss"]["fallback_component"]]
    names = [f"第 {i+1} 個草稿接受" for i in range(len(components) - 1)] + ["全部拒絕後抽樣"]
    for comp, name, color in zip(components, names, COLORS):
        a = np.array(comp)
        ax.bar(TOKENS, a, bottom=bottom, label=name, color=color)
        for i, v in enumerate(a):
            if v >= .025:
                ax.text(i, bottom[i] + v/2, f"{v:.3f}".rstrip("0").rstrip("."), ha="center", va="center", color="white" if color==COLORS[0] else "#202b35")
            elif v > .001:
                ax.annotate(f"{v:.3f}", xy=(i+.32, bottom[i]+v/2), xytext=(i+.57, bottom[i]+v+.03), fontsize=9, ha="center", arrowprops=dict(arrowstyle="-",color="#68717b"))
        bottom += a
    ax.scatter(range(len(TOKENS)), r["mss"]["p"], marker="_", s=500, color="#202b35", label="目標機率")
    ax.set_xlim(-.6, len(TOKENS)-.15)
    ax.set_ylim(0, max(r["mss"]["p"]) * 1.4); ax.set_ylabel("最後輸出的機率質量")
    ax.set_title("接受與退回的各部分，加起來回到目標分布")
    ax.legend(loc="upper right", fontsize=10)
    save(fig, "mss-mass")

    labels = ["先抽目標再比對", "依序 q1 → q2", "依序 q2 → q1"]
    keep = [r["naive_sampling"]["draft_retained"], r["mss"]["draft_retained"], r["mss_reverse"]["draft_retained"]]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.bar(labels, keep, color=[COLORS[2], COLORS[0], COLORS[1]])
    ax.bar(labels, 1-np.array(keep), bottom=keep, color="#d8dee6")
    for i, k in enumerate(keep):
        ax.text(i, k/2, f"沿用草稿\n{k:.1%}", ha="center", va="center", color="white" if i<2 else "#202b35")
        if 1-k > .04: ax.text(i, (1+k)/2, f"{1-k:.1%}", ha="center", va="center")
    ax.set_ylim(0, 1.04); ax.set_ylabel("這一個位置的機率")
    ax.set_title("相同目標分布，沿用樹中候選的機率不同")
    save(fig, "mss-retention")

    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    x = np.arange(len(TOKENS)); w=.24
    for offset, vals, label, color in [(-w,r["mss"]["p"],"目標 p",COLORS[2]),
            (0,r["actual_proposal"]["wrong_softmax_q_output"],"固定 argmax，卻代入 softmax q","#d86c62"),
            (w,r["actual_proposal"]["correct_point_mass_q_output"],"固定 argmax，代入點質量 q",COLORS[0])]:
        ax.bar(x+offset, vals, width=w, color=color, label=label)
    ax.set_xticks(x,TOKENS); ax.set_ylabel("最後輸出的機率"); ax.set_title("公式中的 q 要對上真正產生草稿的方法")
    ax.legend(fontsize=9); save(fig, "actual-proposal")

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8))
    ks = np.arange(1,6)
    count = [c["speculative_nodes"] for c in r["width"]["configurations"]]
    axes[0].bar(ks, count, color=COLORS[0])
    for k, v, mib in zip(ks,count,r["kv_example"]["speculative_MiB"]):
        axes[0].text(k,v+.5,f"{v} 節點\n{mib:g} MiB",ha="center",fontsize=10)
    axes[0].set_ylim(0,max(count)*1.3); axes[0].set_xlabel("第三層寬度 k"); axes[0].set_ylabel("新增推測位置")
    axes[0].set_title("〈1, 1, k, 1, 1, 1, 1, 1〉\nKV 教學設定：每位置 64 KiB")
    vals=r["width"]["paper_v4_CP_greedy"]
    axes[1].plot(ks,vals,marker="o",color=COLORS[1])
    for k,v in zip(ks,vals): axes[1].text(k,v+.05,f"{v:.2f}",ha="center")
    axes[1].set_ylim(2.2,4);axes[1].set_xlabel("第三層寬度 k");axes[1].set_ylabel("每輪平均 verified tokens")
    axes[1].set_title("論文 v4 Table 2：CP／greedy\nLLaMA-7B 與 LLaMA-68M")
    save(fig, "width-budget")
    return paths

def run(output_dir="experiments/morning_specinfer2024",
        asset_dir="assets/experiments/morning-specinfer2024", **kwargs):
    r = results(**kwargs)
    r["figures"] = plots(r, asset_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return r

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/morning_specinfer2024")
    parser.add_argument("--assets", default="assets/experiments/morning-specinfer2024")
    args = parser.parse_args()
    r = run(args.output, args.assets)
    print(json.dumps({"attention": r["attention"]["max_abs_error"], "mss": r["mss"],
                      "enum": r["mss_enumerated"], "simulation": r["simulation"],
                      "greedy": r["greedy"], "width": r["width"], "figures": r["figures"]},
                     ensure_ascii=False, indent=2))
