# %% [markdown]
# # 同一個 cat，三種對齊時鐘
#
# 本 Notebook 列出 HMM、CTC 與 RNN-T 的合法路徑。先看每一步消耗什麼，
# 再比較重複字母、最短音框數、最後一個 blank 與路徑機率。
# 所有機率表都直接列在程式中；這裡沒有待下載的模型權重。
#
# 從第一格執行即可。數值與路徑清單寫到 experiments/output/asr-alignment-2020/，
# 圖寫到 assets/diagrams/asr-alignment-2020/。

# %%
from pathlib import Path
from itertools import combinations, product, groupby
from math import comb
import csv
import json
import platform
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

ROOT = Path.cwd()
if not (ROOT / "experiments").is_dir():
    ROOT = ROOT.parent
OUT = ROOT / "experiments/output/asr-alignment-2020"
FIG = ROOT / "assets/diagrams/asr-alignment-2020"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
BLANK = "_"
COLORS = {"HMM": "#2563a6", "CTC": "#bc651c", "RNN-T": "#16856f"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white"})
results = {"configuration": {"blank": BLANK, "main_target": "cat", "T": 6,
                            "repeated_target": "see", "probabilities": "explicit toy tables"},
           "environment": {"python": platform.python_version(), "numpy": np.__version__,
                           "matplotlib": matplotlib.__version__}}
def show_figure(name):
    from IPython import get_ipython
    if get_ipython() is not None:
        from IPython.display import display, Image
        display(Image(filename=str(FIG / name)))

print("Blank symbol:", BLANK, "| Frame budget: 6 | Targets: cat, see")

# %% [markdown]
# ## 1. 三個產生器各自守哪條規則？
#
# HMM 用位置編號 0、1、2 表示三個依序通過的狀態。see 的後兩個位置
# 雖然都印成 e，仍是兩個狀態。CTC 先合併相鄰相同值，再刪除 blank。
# RNN-T 只刪除 blank，並且最後一步必須是 blank。

# %%
def ctc_collapse(path):
    return "".join(k for k, _ in groupby(path) if k != BLANK)


def hmm_paths(target, T):
    U = len(target)
    if not (T >= U >= 1):
        return []
    paths = []
    for cuts in combinations(range(1, T), U - 1):
        bounds = (0,) + cuts + (T,)
        paths.append(tuple(u for u in range(U)
                           for _ in range(bounds[u + 1] - bounds[u])))
    return paths


def ctc_paths(target, T):
    alphabet = (BLANK,) + tuple(dict.fromkeys(target))
    return [p for p in product(alphabet, repeat=T) if ctc_collapse(p) == target]


def rnnt_paths(target, T):
    U = len(target)
    if not (T >= 1 and U >= 1):
        return []
    paths = []
    # Keep the final event for the required terminal blank.
    for label_positions in combinations(range(T + U - 1), U):
        p = [BLANK] * (T + U)
        for pos, token in zip(label_positions, target):
            p[pos] = token
        paths.append(tuple(p))
    return paths


def rnnt_trace(path, target, T):
    t, u = 1, 0
    rows = []
    for step, token in enumerate(path, 1):
        if t > T:
            return {"valid": False, "reason": "input already exhausted",
                    "failed_step": step, "frame": t, "rows": rows}
        if token != BLANK and (u == len(target) or token != target[u]):
            return {"valid": False, "reason": "unexpected next label",
                    "failed_step": step, "frame": t, "rows": rows}
        before = (t, u)
        if token == BLANK:
            t += 1
        else:
            u += 1
        rows.append({"step": step, "token": token, "before": list(before),
                     "after": [t, u]})
    valid = t == T + 1 and u == len(target)
    return {"valid": valid, "reason": "accepted" if valid else "unfinished",
            "frame": t, "prefix_length": u, "rows": rows}


def repeated_pairs(target):
    return sum(a == b for a, b in zip(target, target[1:]))


def closed_counts(target, T):
    U, R = len(target), repeated_pairs(target)
    return {"HMM": comb(T - 1, U - 1) if T >= U >= 1 else 0,
            "CTC": comb(T + U - R, 2 * U) if T >= U + R and U >= 1 else 0,
            "RNN-T": comb(T + U - 1, U) if T >= 1 and U >= 1 else 0}


generators = {"HMM": hmm_paths, "CTC": ctc_paths, "RNN-T": rnnt_paths}
main_paths = {word: {name: f(word, 6) for name, f in generators.items()}
              for word in ("cat", "see")}
results["six_frame_counts"] = {word: {name: len(paths) for name, paths in groups.items()}
                              for word, groups in main_paths.items()}
print(json.dumps(results["six_frame_counts"], indent=2))
print("CTC s e e _ _ _ ->", ctc_collapse(tuple("see") + (BLANK,) * 3))
print("CTC s e _ e _ _ ->", ctc_collapse(("s", "e", BLANK, "e", BLANK, BLANK)))

# %% [markdown]
# ## 2. 路徑長度不是同一個量
#
# 先預測：六個音框的 RNN-T，完成三個字母要走幾步？
# 下圖的每一欄仍是一個音框；同一欄可以先輸出字母，再用 blank 移往下一欄。

# %%
hmm_example = (0, 0, 1, 1, 1, 2)
ctc_example = ("c", BLANK, "a", "a", "t", "t")
rnnt_example = (BLANK, "c", BLANK, BLANK, "a", BLANK, "t", BLANK, BLANK)
rnnt_rows = rnnt_trace(rnnt_example, "cat", 6)
assert rnnt_rows["valid"]
results["examples"] = {
    "HMM": {"states": list(hmm_example), "display": [str("cat"[u]) for u in hmm_example]},
    "CTC": {"path": list(ctc_example), "collapsed": ctc_collapse(ctc_example)},
    "RNN-T": {"path": list(rnnt_example), "trace": rnnt_rows}}
fig, axes = plt.subplots(3, 1, figsize=(11, 5.7), constrained_layout=True)
rows_to_draw = [
    ["c", "c", "a", "a", "a", "t"],
    ["c", "_", "a", "a", "t", "t"],
    ["_", "c  _", "_", "a  _", "t  _", "_"]]
for ax, name, labels in zip(axes, generators, rows_to_draw):
    ax.set_xlim(0.5, 6.5); ax.set_ylim(0, 1)
    for t, label in enumerate(labels, 1):
        ax.add_patch(Rectangle((t - .45, .18), .9, .58,
                               facecolor=COLORS[name], alpha=.13, edgecolor=COLORS[name]))
        ax.text(t, .47, label.replace("_", r"$\phi$"), ha="center", va="center",
                fontsize=20, color=COLORS[name])
    ax.set_ylabel(name, rotation=0, labelpad=40, weight="bold")
    ax.set_xticks(range(1, 7), [f"x{t}" for t in range(1, 7)])
    ax.set_yticks([])
    ax.set_title({"HMM": "6 state visits / 6 frames",
                  "CTC": "6 output symbols / 6 frames",
                  "RNN-T": "3 labels + 6 blanks = 9 events / 6 frames"}[name], fontsize=13)
    for s in ax.spines.values(): s.set_visible(False)
axes[-1].set_xlabel("Current input frame (one column)")
fig.savefig(FIG / "01-three-clocks.png", dpi=150, bbox_inches="tight")
plt.close(fig)
show_figure("01-three-clocks.png")
print("HMM events:", len(hmm_example), "CTC events:", len(ctc_example),
      "RNN-T events:", len(rnnt_example))

# %% [markdown]
# ## 3. 把路徑接成格點
#
# 淡線是至少出現在一條合法路徑中的邊；粗線是前一格選出的路徑。
# HMM 每一步前進一框。CTC 每一步也前進一框，但列包含 blank。
# RNN-T 的向下邊增加文字位置，向右邊增加音框位置。

# %%
def hmm_nodes(path):
    return [(0, -1)] + [(t, u) for t, u in enumerate(path, 1)]


def ctc_nodes(path):
    consumed, previous = 0, BLANK
    nodes = [(0, -1)]
    for t, token in enumerate(path, 1):
        if token == BLANK:
            state = 2 * consumed
        else:
            if token != previous:
                consumed += 1
            state = 2 * consumed - 1
        nodes.append((t, state))
        previous = token
    return nodes


def rnnt_nodes(path):
    t, u = 1, 0
    nodes = [(t, u)]
    for token in path:
        if token == BLANK: t += 1
        else: u += 1
        nodes.append((t, u))
    return nodes


def edge_union(paths, converter):
    edges = set()
    for p in paths:
        nodes = converter(p)
        edges.update(zip(nodes, nodes[1:]))
    return edges


fig, axes = plt.subplots(1, 3, figsize=(15, 7), constrained_layout=True)
specs = [
    ("HMM", hmm_nodes, hmm_example, ["start", "c", "a", "t"], [-1, 0, 1, 2]),
    ("CTC", ctc_nodes, ctc_example, ["start", "_", "c", "_", "a", "_", "t", "_"],
     list(range(-1, 7))),
    ("RNN-T", rnnt_nodes, rnnt_example, ["empty", "c", "ca", "cat"], list(range(4)))]
for ax, (name, converter, chosen, labels, positions) in zip(axes, specs):
    edges = edge_union(main_paths["cat"][name], converter)
    for a, b in sorted(edges):
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#d4dce6", lw=.9, zorder=1)
    chosen_nodes = converter(chosen)
    for a, b in zip(chosen_nodes, chosen_nodes[1:]):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12,
                                     color=COLORS[name], lw=2.5, zorder=3))
    all_nodes = sorted({p for e in edges for p in e})
    ax.scatter([p[0] for p in all_nodes], [p[1] for p in all_nodes],
               s=16, color="#8a99aa", zorder=2)
    ax.scatter([chosen_nodes[0][0], chosen_nodes[-1][0]],
               [chosen_nodes[0][1], chosen_nodes[-1][1]], s=65,
               color=COLORS[name], zorder=4)
    ax.set_yticks(positions, [s.replace("_", r"$\phi$") for s in labels])
    ax.set_xticks(range(1, 8) if name == "RNN-T" else range(0, 7))
    ax.invert_yaxis()
    ax.set_title(f'{name}: {len(main_paths["cat"][name])} paths', weight="bold")
    ax.set_xlabel("Current frame" if name == "RNN-T" else "Frames consumed")
    if name == "RNN-T":
        ax.text(7, 2.65, "end", ha="center", color=COLORS[name], fontsize=10)
    ax.grid(axis="x", color="#edf0f5", lw=.5)
fig.savefig(FIG / "02-three-trellises.png", dpi=150, bbox_inches="tight")
plt.close(fig)
show_figure("02-three-trellises.png")
results["trellis_edges"] = {name: len(edge_union(main_paths["cat"][name], conv))
                           for name, conv, *_ in specs}
print("Distinct legal edges:", results["trellis_edges"])

# %% [markdown]
# ## 4. see 的第二個 e 有自己的位置
#
# CTC 要靠 blank 把兩個 e 分開。HMM 以 e₁、e₂ 兩個狀態位置區分；
# RNN-T 每輸出一個 e，文字前綴就增加一個位置。
# 接著直接試「所有 blank 都用完，才補上剩下的字母」會在哪一步停住。

# %%
valid_see = ("s", "e", BLANK, "e", BLANK, BLANK)
invalid_see = ("s", "e", "e", BLANK, BLANK, BLANK)
rnnt_see = ("s", "e", "e") + (BLANK,) * 6
late_invalid = ("c",) + (BLANK,) * 6 + ("a", "t")
late_valid = ("c",) + (BLANK,) * 5 + ("a", "t", BLANK)
results["boundary_examples"] = {
    "ctc_see_valid": {"path": list(valid_see), "text": ctc_collapse(valid_see)},
    "ctc_see_invalid": {"path": list(invalid_see), "text": ctc_collapse(invalid_see)},
    "rnnt_see": rnnt_trace(rnnt_see, "see", 6),
    "rnnt_after_exhaustion": rnnt_trace(late_invalid, "cat", 6),
    "rnnt_on_last_frame": rnnt_trace(late_valid, "cat", 6),
    "rnnt_interleavings_without_terminal_rule": comb(9, 3),
    "rnnt_accepted": len(main_paths["cat"]["RNN-T"]),
    "rnnt_rejected_without_terminal_rule": comb(9, 3) - len(main_paths["cat"]["RNN-T"])}
assert results["boundary_examples"]["ctc_see_invalid"]["text"] == "se"
assert results["boundary_examples"]["rnnt_see"]["valid"]
assert results["boundary_examples"]["rnnt_on_last_frame"]["valid"]
assert not results["boundary_examples"]["rnnt_after_exhaustion"]["valid"]
print("After exhaustion:", results["boundary_examples"]["rnnt_after_exhaustion"])
print("Without terminal rule: 84 interleavings; accepted: 56; rejected: 28")

# %% [markdown]
# ## 5. 用組合公式數，再用原始路徑逐一核對
#
# N 是文字位置數，R 是相鄰位置值相同的對數。
# HMM 選 N−1 個切點；CTC 先保留 N+R 個必要位置，再分配其餘音框；
# RNN-T 先固定最後的 blank，再選其餘位置中的 N 個文字位置。
# 這一格會真的列舉 7 種答案、1–8 框的全部合法路徑。

# %%
check_rows = []
for target in ("a", "aa", "ab", "aba", "cat", "see", "book"):
    for T in range(1, 9):
        expected = closed_counts(target, T)
        for name, generate in generators.items():
            paths = generate(target, T)
            value = len(paths)
            assert value == expected[name], (target, T, name, value, expected[name])
            assert len(set(paths)) == value
            if name == "RNN-T":
                assert all(rnnt_trace(p, target, T)["valid"] for p in paths)
            check_rows.append({"target": target, "T": T, "model": name,
                               "enumerated": value, "formula": expected[name]})
results["enumeration_checks"] = {"count": len(check_rows), "passed": len(check_rows),
                                 "targets": ["a", "aa", "ab", "aba", "cat", "see", "book"],
                                 "T": list(range(1, 9))}
results["count_grid"] = [
    {"target": target, "T": T, "N": len(target), "R": repeated_pairs(target),
     **closed_counts(target, T)}
    for target in ("cat", "see", "aaa", "book") for T in range(1, 21)]
results["enumeration_details"] = check_rows
print("Enumeration/formula checks:", len(check_rows), "/", len(check_rows))
for target in ("cat", "see", "aaa", "book"):
    print(target, "N =", len(target), "R =", repeated_pairs(target),
          "minimum HMM/CTC/RNN-T =", len(target),
          len(target) + repeated_pairs(target), 1)

# %% [markdown]
# ## 6. 一次增加一框，哪些路徑開始出現？
#
# 特別看 T=3、4、6。兩個 e 之間那個必要 blank，讓 see 的 CTC 曲線晚一框起跑。
# 圖使用對數縱軸，零條路徑留空，旁邊另寫最短長度。

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
for ax, target in zip(axes, ("cat", "see")):
    for name, color in COLORS.items():
        vals = [closed_counts(target, T)[name] for T in range(1, 21)]
        ys = [v if v > 0 else np.nan for v in vals]
        ax.plot(range(1, 21), ys, marker="o", ms=3, label=name, color=color)
        ax.scatter([6], [closed_counts(target, 6)[name]], color=color, s=55)
    ax.set_yscale("log")
    ax.set_xticks([1, 3, 4, 6, 10, 15, 20])
    ax.set_xlabel("Input frames T"); ax.set_ylabel("Legal paths (log scale)")
    ax.set_title(f'{target}: N=3, R={repeated_pairs(target)}', weight="bold")
    ax.text(.03, .97, f'Min T: HMM=3 / CTC={3 + repeated_pairs(target)} / RNN-T=1',
            transform=ax.transAxes, va="top", fontsize=10)
    ax.grid(True, alpha=.18); ax.legend(loc="lower right")
fig.savefig(FIG / "03-counts-versus-frames.png", dpi=150, bbox_inches="tight")
plt.close(fig)
show_figure("03-counts-versus-frames.png")
for T in (1, 3, 4, 6):
    print(T, {target: closed_counts(target, T) for target in ("cat", "see")})

# %% [markdown]
# ## 7. 路徑有 84 條，機率要怎麼加？
#
# 這是手填的 CTC 輸出表，每列依序為 blank、c、a、t，總和都是 1。
# 每條路徑取六個對應格子的機率相乘，再把 84 個乘積相加。

# %%
alphabet = [BLANK, "c", "a", "t"]
token_index = {token: i for i, token in enumerate(alphabet)}
ctc_probabilities = np.array([
    [.10, .75, .10, .05],
    [.45, .40, .10, .05],
    [.10, .10, .75, .05],
    [.40, .05, .50, .05],
    [.10, .05, .10, .75],
    [.45, .05, .05, .45]], dtype=np.float64)
assert np.allclose(ctc_probabilities.sum(1), 1)
ctc_weights = np.array([
    np.prod([ctc_probabilities[t, token_index[token]] for t, token in enumerate(path)])
    for path in main_paths["cat"]["CTC"]])
results["ctc_probability_table"] = ctc_probabilities.tolist()
print("CTC probability table [blank,c,a,t]:\n", ctc_probabilities)
print("Sum of 84 path probabilities:", ctc_weights.sum())
print("Largest single path:", ctc_weights.max())

# %% [markdown]
# ## 8. RNN-T 在同一音框換前綴，就換一張輸出表
#
# 表格索引是 [音框, 已輸出的字母數, 下一個符號]。
# c 偏好第 1–2 框、a 偏好第 3–4 框、t 偏好第 5–6 框；
# 其他位置仍保有正機率。前綴完成 cat 後，blank 機率設為 0.9。

# %%
rnnt_probabilities = np.zeros((6, 4, 4), dtype=np.float64)
for t in range(6):
    for u in range(3):
        favored = t // 2 == u
        next_token_prob = ([.65, .60, .70][u] if favored else .20)
        blank_prob = 1 - next_token_prob - .10
        rnnt_probabilities[t, u] = [.0, .05, .05, .05]
        rnnt_probabilities[t, u, 0] = blank_prob
        rnnt_probabilities[t, u, u + 1] = next_token_prob
    rnnt_probabilities[t, 3] = [.9, .1 / 3, .1 / 3, .1 / 3]
assert np.allclose(rnnt_probabilities.sum(2), 1)
def rnnt_weight(path):
    t, u, weight = 0, 0, 1.0
    for token in path:
        weight *= rnnt_probabilities[t, u, token_index[token]]
        if token == BLANK: t += 1
        else: u += 1
    return weight

rnnt_weights = np.array([rnnt_weight(p) for p in main_paths["cat"]["RNN-T"]])
results["rnnt_probability_table"] = rnnt_probabilities.tolist()
print("RNN-T table shape:", rnnt_probabilities.shape)
print("Sum of 56 path probabilities:", rnnt_weights.sum())
print("Largest single path:", rnnt_weights.max())

# %% [markdown]
# ## 9. 所有路徑加總，與最大一條差多少？
#
# 先把每條路徑除以同一答案的總機率，就得到「答案是 cat」條件下的路徑後驗。
# 下圖的兩條累積曲線直接告訴我們，留下前幾條時保留了多少機率質量。

# %%
def probability_summary(paths, weights):
    order = np.argsort(-weights, kind="stable")
    total = float(weights.sum())
    posterior = weights / total
    return {"path_count": len(paths), "sum_probability": total,
            "best_probability": float(weights[order[0]]),
            "best_posterior_share": float(posterior[order[0]]),
            "top5_posterior_share": float(posterior[order[:5]].sum()),
            "negative_log_sum": float(-np.log(total)),
            "negative_log_best": float(-np.log(weights[order[0]])),
            "expected_negative_log_path": float(np.sum(-posterior * np.log(weights))),
            "top_paths": [{"path": list(paths[i]), "probability": float(weights[i]),
                           "posterior": float(posterior[i])} for i in order[:10]],
            "all_weights": weights.tolist()}

results["weighted_paths"] = {
    "CTC": probability_summary(main_paths["cat"]["CTC"], ctc_weights),
    "RNN-T": probability_summary(main_paths["cat"]["RNN-T"], rnnt_weights)}
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8), constrained_layout=True)
for ax, name, weights in zip(axes, ("CTC", "RNN-T"), (ctc_weights, rnnt_weights)):
    ordered = np.sort(weights)[::-1]
    cumulative = np.cumsum(ordered) / weights.sum()
    ax.plot(np.arange(1, len(weights) + 1), cumulative, color=COLORS[name], lw=2.5)
    ax.scatter([1, 5, len(weights)], cumulative[[0, 4, -1]], color=COLORS[name], s=45)
    ax.axhline(1, color="#9ca3af", linestyle=":", lw=1)
    ax.set_ylim(0, 1.04); ax.set_xlim(1, len(weights))
    ax.set_title(f"{name}: {len(weights)} legal paths", weight="bold")
    ax.set_xlabel("Top-k paths retained"); ax.set_ylabel("Posterior mass for cat")
    ax.text(.97, .07, f"Best: {cumulative[0]:.1%}\nTop 5: {cumulative[4]:.1%}",
            transform=ax.transAxes, ha="right", fontsize=12)
    ax.grid(alpha=.18)
fig.savefig(FIG / "04-path-probability-mass.png", dpi=150, bbox_inches="tight")
plt.close(fig)
show_figure("04-path-probability-mass.png")
for name, summary in results["weighted_paths"].items():
    print(name, {k: v for k, v in summary.items() if k not in ("all_weights", "top_paths")})
    print("Best:", summary["top_paths"][0])

# %% [markdown]
# ## 10. 「a 在第幾框出現？」把每條路徑的答案一起留下
#
# CTC 取每個字母第一次出現的音框；RNN-T 取真正輸出那個字母時的音框。
# 每列加總為 1。它們是上述兩份手填機率表對 cat 的後驗分布。

# %%
def label_frames_ctc(path):
    previous, frames = BLANK, []
    for t, token in enumerate(path, 1):
        if token != BLANK and token != previous:
            frames.append(t)
        previous = token
    return frames

def label_frames_rnnt(path):
    t, frames = 1, []
    for token in path:
        if token == BLANK: t += 1
        else: frames.append(t)
    return frames

emission_posteriors = {}
for name, weights, get_frames in (
        ("CTC", ctc_weights, label_frames_ctc),
        ("RNN-T", rnnt_weights, label_frames_rnnt)):
    posterior = np.zeros((3, 6), dtype=np.float64)
    for p, probability in zip(main_paths["cat"][name], weights / weights.sum()):
        for u, t in enumerate(get_frames(p)):
            posterior[u, t - 1] += probability
    assert np.allclose(posterior.sum(1), 1)
    emission_posteriors[name] = posterior
results["emission_posteriors"] = {
    name: {"probabilities": p.tolist(),
           "expected_frames": (p @ np.arange(1, 7)).tolist()}
    for name, p in emission_posteriors.items()}
fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), constrained_layout=True)
for ax, (name, p) in zip(axes, emission_posteriors.items()):
    image = ax.imshow(p, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    for u in range(3):
        for t in range(6):
            ax.text(t, u, f"{p[u,t]:.3f}", ha="center", va="center",
                    color="white" if p[u,t] > .55 else "#172b4d", fontsize=12)
    ax.set_xticks(range(6), range(1, 7)); ax.set_yticks(range(3), list("cat"))
    ax.set_xlabel("Input frame"); ax.set_title(f"{name}: first emission of each label", weight="bold")
    fig.colorbar(image, ax=ax, fraction=.025, pad=.02)
fig.savefig(FIG / "05-label-frame-posteriors.png", dpi=150, bbox_inches="tight")
plt.close(fig)
show_figure("05-label-frame-posteriors.png")
print(json.dumps(results["emission_posteriors"], indent=2))

# %% [markdown]
# ## 11. 把每一條路徑存下來，之後可逐列查
#
# paths.json 留下原始路徑，paths.csv 便於篩選與排序。
# results.json 包含公式核對、邊界例子、兩份機率表與全部路徑權重。

# %%
path_dump = {target: {name: [list(p) for p in paths] for name, paths in models.items()}
             for target, models in main_paths.items()}
(OUT / "paths.json").write_text(json.dumps(path_dump, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8")
with (OUT / "paths.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["target", "model", "index", "path", "position_ids"])
    for target, models in main_paths.items():
        for name, paths in models.items():
            for i, p in enumerate(paths, 1):
                display = " ".join(target[u] for u in p) if name == "HMM" else " ".join(p)
                writer.writerow([target, name, i, display,
                                 " ".join(map(str, p)) if name == "HMM" else ""])
results["artifacts"] = {"path_json": "experiments/output/asr-alignment-2020/paths.json",
                        "path_csv": "experiments/output/asr-alignment-2020/paths.csv",
                        "figures": [p.relative_to(ROOT).as_posix() for p in sorted(FIG.glob("*.png"))]}
(OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
print("Saved", len(results["artifacts"]["figures"]), "figures and 3 data files.")
print("All path records:", sum(len(v) for groups in main_paths.values() for v in groups.values()))

# %% [markdown]
# ## 自己改一個條件
#
# - 先算 book 有幾個相鄰重複，再呼叫 closed_counts("book", 6)。
# - 用 rnnt_trace(("c","a","t","_"), "cat", 1) 看一框吐出三個字母的時鐘。
# - 改 CTC 第 4 列的 blank/a 機率，保持整列加總為 1，從第 7 節重跑。
#   比較總機率與 a 第一次出現的分布；合法路徑數維持 84。
#
# 課堂：Speech Recognition (5/7), 2020。
# https://www.youtube.com/watch?v=5SSVra6IJY4
# 官方 ASR2 (v6) 第 18–37 頁：
# https://speech.ee.ntu.edu.tw/~tlkagk/courses/DLHLP20/ASR2%20(v6).pdf
# CTC：Graves et al., 2006, §3、§4.1。
# RNN-T：Graves, 2012, Figure 1、Eq. (17)。
