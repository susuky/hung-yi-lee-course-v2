"""Figures from the actual 2023 HW7 data and follow-along runs."""
from pathlib import Path
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from ml2023_hw7_mechanics import read_data, prepared, tokenizer

font_manager.fontManager.addfont("C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family": "Microsoft JhengHei", "font.size": 11,
    "axes.unicode_minus": False, "figure.facecolor": "#faf9f5", "axes.facecolor": "#faf9f5",
    "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREEN, GRAY = "#356b91", "#ba5c33", "#39836b", "#777c82"

def save(fig, directory, name):
    p = Path(directory) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=145, bbox_inches="tight")
    plt.close(fig)
    return p

def overlap(a, out):
    o = a["overlap"]
    same = len(o["same_context_question_answer_ids"])
    context_only = len(o["same_context_ids"]) - same
    new = len(o["unseen_context_ids"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.5]})
    axes[0].barh(["train", "dev", "test"], [a["splits"][s]["questions"] for s in ("train", "dev", "test")],
                 color=[BLUE, ORANGE, GRAY])
    for i, s in enumerate(("train", "dev", "test")):
        n = a["splits"][s]["questions"]
        axes[0].text(n + 150, i, f"{n:,}", va="center")
    axes[0].set_xlim(0, a["splits"]["train"]["questions"] * 1.25)
    axes[0].set_title("官方檔案：以問題為一列", loc="left")
    labels = ["文章＋問題＋答案全相同", "文章相同、問題不同", "文章未出現在 train"]
    values = [same, context_only, new]
    axes[1].barh(labels, values, color=[ORANGE, GRAY, GREEN])
    for i, v in enumerate(values):
        axes[1].text(v + 20, i, f"{v:,} / {o['dev_rows']:,}", va="center")
    axes[1].set_xlim(0, o["dev_rows"] * 1.1)
    axes[1].set_title("逐題比對原始字串後的 dev", loc="left")
    fig.tight_layout()
    return save(fig, out, "01-data-overlap.png")

def budget(a, out):
    limits = a["question_limits"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(3)
    for i, k in enumerate(limits):
        v = [a["splits"][s]["question_truncated"][str(k)] for s in ("train", "dev", "test")]
        p = x + (i - .5) * .34
        axes[0].bar(p, v, width=.34, label=f"保留前 {k} tokens", color=[BLUE, ORANGE][i])
        for xx, n in zip(p, v):
            axes[0].text(xx, n + 5, str(n), ha="center", fontsize=10)
    axes[0].set_xticks(x, ["train", "dev", "test"])
    axes[0].set_title("超過問題上限的題數", loc="left")
    axes[0].legend(frameon=False)
    lengths = [a["sequence_pairs"][str(k)]["length"] for k in limits]
    counts = [a["sequence_pairs"][str(k)]["attention_pairs_per_head"] for k in limits]
    axes[1].bar([str(n) for n in lengths], counts, color=[BLUE, ORANGE])
    for i, v in enumerate(counts):
        axes[1].text(i, v * 1.02, f"{v:,}", ha="center")
    axes[1].set_ylim(0, max(counts) * 1.23)
    axes[1].set_xlabel("固定輸入長度（問題＋文章＋3）")
    axes[1].set_title(f"每層每個 head 的位置配對：{counts[1] / counts[0]:.4f} 倍", loc="left")
    fig.tight_layout()
    return save(fig, out, "02-question-budget.png")

def coverage(a, out):
    steps = a["strides"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.1))
    x = np.arange(2)
    for i, step in enumerate(steps):
        y = [len(a["splits"][s]["uncovered"][str(step)]) for s in ("train", "dev")]
        pos = x + (i - .5) * .34
        axes[0].bar(pos, y, width=.34, color=[BLUE, ORANGE][i], label=f"stride {step}")
        for xx, n in zip(pos, y):
            axes[0].text(xx, n + 3, str(n), ha="center")
    axes[0].set_xticks(x, ["train 題目做完整滑窗", "dev"])
    axes[0].set_title(f"沒有任何 {a['width']}-token 視窗包住完整答案", loc="left")
    axes[0].legend(frameon=False)
    x = np.arange(3)
    for i, step in enumerate(steps):
        y = [a["splits"][s]["windows"][str(step)] for s in ("train", "dev", "test")]
        pos = x + (i - .5) * .34
        axes[1].bar(pos, y, width=.34, color=[BLUE, ORANGE][i], label=f"stride {step}")
        for xx, n in zip(pos, y):
            axes[1].text(xx, n + 1000, f"{n:,}", ha="center", fontsize=9)
    axes[1].set_xticks(x, ["train", "dev", "test"])
    axes[1].set_ylim(0, max(a["splits"]["train"]["windows"].values()) * 1.2)
    axes[1].set_title("逐題需要送進模型的視窗數", loc="left")
    fig.tight_layout()
    return save(fig, out, "03-coverage-and-cost.png")

def boundary(a, out):
    d, tok = read_data()["dev"], tokenizer()
    q = next(q for q in d["questions"] if q["id"] == 46)
    r = prepared(q, d["paragraphs"], tok)
    ta, tb = r["answer_tokens"]
    low, high = ta - 12, tb + 12
    fig, ax = plt.subplots(figsize=(12, 4.7))
    yticks, names, y = [], [], 0
    for step, color in zip(a["strides"], [BLUE, ORANGE]):
        for start in range(0, len(r["paragraph_ids"]), step):
            end = min(start + a["width"] - 1, len(r["paragraph_ids"]) - 1)
            if end < low or start > high:
                continue
            ax.plot([start, end], [y, y], color=color, lw=10, solid_capstyle="butt", alpha=.65)
            ax.scatter([max(start, low), min(end, high)], [y, y], color=color, s=20)
            yticks.append(y); names.append(f"stride {step}：[{start}, {end}]")
            y += 1
    ax.axvspan(ta - .4, tb + .4, color=GREEN, alpha=.24)
    ax.set_xlim(low, high); ax.set_ylim(-.7, y + .7)
    ax.set_yticks(yticks, names)
    ax.text((ta + tb) / 2, y + .1, f"正解「{q['answer_text']}」\ntokens {ta}–{tb}",
            ha="center", va="center", fontweight="bold", color=GREEN)
    ax.set_xlabel("完整文章的 token 索引（從 0 起算）")
    ax.set_title(f"官方 dev ID 46：{q['question_text']}", loc="left", pad=25)
    fig.tight_layout()
    return save(fig, out, "04-real-boundary.png")

def updates(replay, schedule, out):
    traces = replay["original_loop"]
    batches = traces[0]["batch_sizes"]
    n = len(batches)
    c = replay["config"]["accumulation"]
    x = np.arange(n + 1)
    original = x
    fixed = np.array([i // c + int(i == n and i % c != 0) for i in x])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.1))
    axes[0].step(x, original, where="post", color=BLUE, lw=2.5,
                 label=f"原迴圈：變數填 1 或 {c}")
    axes[0].step(x, fixed, where="post", color=ORANGE, lw=2.5, label="實作累積並處理尾組")
    axes[0].set_xticks(x, ["0"] + [f"{i}\n({b}題)" for i, b in enumerate(batches, 1)])
    axes[0].set_xlabel("已讀 microbatch")
    axes[0].set_ylabel("optimizer.step 次數")
    axes[0].set_title("真實小 BERT 的 CPU 重播", loc="left")
    axes[0].legend(frameon=False)
    vals = [schedule["original_optimizer_updates"], schedule["implemented_accumulation_updates"]]
    axes[1].bar(["原迴圈", f"每 {schedule['declared_accumulation']} 批更新"], vals, color=[BLUE, ORANGE])
    for i, v in enumerate(vals):
        axes[1].text(i, v + max(vals) * .025, f"{v:,}", ha="center")
    axes[1].set_ylim(0, max(vals) * 1.18)
    axes[1].set_title(f"{schedule['examples']:,} 題、每批 {schedule['batch_size']} 題：逐批計數", loc="left")
    fig.tight_layout()
    return save(fig, out, "05-update-counts.png")

def training(bert, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, color, label in [("centered", BLUE, "答案置中"), ("random", ORANGE, "隨機有效視窗")]:
        r = bert["arms"][name]
        axes[0].plot([h["update"] for h in r["history"]], [h["loss"] for h in r["history"]],
                     "-o", color=color, label=label, markersize=4)
        axes[1].hist(r["sampled_answer_starts_within_paragraph_window"],
                     bins=np.linspace(0, bert["config"]["width"], 21),
                     color=color, alpha=.5, label=label)
    axes[0].set_xlabel("實際更新次數"); axes[0].set_ylabel("當批 QA loss")
    axes[0].set_title("相同初值、題目與更新預算", loc="left")
    axes[1].set_xlabel("答案起點在文章視窗內的位置"); axes[1].set_ylabel("抽到次數")
    axes[1].set_title("每個訓練視窗都記下答案位置", loc="left")
    axes[0].legend(frameon=False); axes[1].legend(frameon=False)
    fig.tight_layout()
    return save(fig, out, "06-training-and-position.png")

def evaluation(bert, out):
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = np.arange(2)
    for i, (name, color) in enumerate([("centered", BLUE), ("random", ORANGE)]):
        rows = [bert["arms"][name][s] for s in ("train", "dev")]
        values = [r["correct"] / r["questions"] for r in rows]
        pos = x + (i - .5) * .34
        ax.bar(pos, values, width=.34, color=color, label=name)
        for p, r, v in zip(pos, rows, values):
            ax.text(p, v + .025, f"{r['correct']} / {r['questions']}", ha="center")
    ax.set_xticks(x, ["本次 train 子集，完整滑窗", "本次 dev 子集，完整滑窗"])
    ax.set_ylim(0, 1.15); ax.set_ylabel("逐題 Exact Match")
    ax.legend(frameon=False)
    ax.set_title(f"最後一次更新的真實預測：seed {bert['config']['seed']}，{bert['config']['steps']} 次更新",
                 loc="left")
    fig.tight_layout()
    return save(fig, out, "07-tiny-bert-evaluation.png")

def xglm_budget(p, out):
    rows = p["prompts"]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    vals = [r["input_tokens"] for r in rows]
    ax.bar(range(len(rows)), vals, color=BLUE, label="原模板＋真實 XGLM tokenizer")
    ax.bar(range(len(rows)), [p["max_new_tokens"]] * len(rows), bottom=vals, color=ORANGE,
           label="預留生成 tokens")
    ax.axhline(2048, color=GRAY, linestyle="--", label="作業採用的 2,048-token 預算")
    ax.set_xticks(range(len(rows)), [str(r["id"]) for r in rows])
    ax.set_xlabel("資料原始 ID（保留跳號）"); ax.set_ylabel("tokens")
    ax.set_ylim(0, max(2048, max(vals) + p["max_new_tokens"]) * 1.15)
    ax.set_title(f"官方提示取樣重播：seed {p['seed']}，K={p['k']}", loc="left", pad=43)
    ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3)
    fig.tight_layout()
    return save(fig, out, "08-xglm-token-budget.png")

def prompt_matrix(result, out):
    ids = result["config"]["target_ids"]
    conditions = result["conditions"]
    rows = {(r["condition"], r["id"]): r for r in result["rows"]}
    values = np.array([[int(rows[(c["id"], q)]["exact_match"]) for q in ids] for c in conditions])
    fig, ax = plt.subplots(figsize=(12, 8.7))
    ax.imshow(values, cmap=matplotlib.colors.ListedColormap(["#f1d9cb", "#c3dfd2"]),
              vmin=0, vmax=1, aspect="auto")
    for i, c in enumerate(conditions):
        for j, q in enumerate(ids):
            r = rows[(c["id"], q)]
            s = r["prediction"] or "（空字串）"
            lines = textwrap.wrap(s, width=12, break_long_words=True, break_on_hyphens=False)
            short = "\n".join(lines[:3])
            if len(lines) > 3:
                short += "\n…（完整原文見結果檔）"
            ax.text(j, i, short, ha="center", va="center", fontsize=9, color="#253b43")
    ax.set_xticks(range(len(ids)), [f"ID {q}\n正解：{rows[(conditions[0]['id'], q)]['gold']}" for q in ids])
    ax.set_yticks(range(len(conditions)), [c["id"] for c in conditions])
    ax.set_title("同一模型的六組真實輸出；綠色為完整字串相同", loc="left", pad=18)
    ax.tick_params(length=0)
    fig.tight_layout()
    return save(fig, out, "09-real-prompt-comparison.png")

def prompt_cost(result, out):
    conditions = result["conditions"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    names = [c["id"] for c in conditions]
    counts = [result["summary"][n]["correct"] for n in names]
    tokens = [result["summary"][n]["mean_input_tokens"] for n in names]
    axes[0].barh(names, counts, color=GREEN)
    for i, n in enumerate(names):
        axes[0].text(counts[i] + .03, i, f"{counts[i]}/{result['summary'][n]['questions']}", va="center")
    axes[0].set_xlim(0, len(result["config"]["target_ids"]) + 1)
    axes[0].set_title("本次固定題目：逐題 Exact Match", loc="left")
    axes[1].barh(names, tokens, color=BLUE)
    for i, n in enumerate(tokens):
        axes[1].text(n + 8, i, f"{n:.1f}", va="center")
    axes[1].set_xlim(0, max(tokens) * 1.2)
    axes[1].set_title("含 chat template 的平均輸入 tokens", loc="left")
    fig.tight_layout()
    return save(fig, out, "10-prompt-accuracy-and-cost.png")

def cleaner(p, out):
    rows = p["normalizer_examples"]
    cells = [[r["input"].replace("\n", " / "), r["decoded"],
              r["official_cleaned"] or "（空字串）"] for r in rows]
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.axis("off")
    table = ax.table(cellText=cells, colLabels=["手寫字串", "真實 XGLM encode→decode", "原 clean_text 結果"],
                     cellLoc="left", colLoc="left", loc="center", colWidths=[.36, .42, .22])
    table.auto_set_font_size(False); table.set_fontsize(10)
    table.scale(1, 2.4)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#d5dadb")
        cell.set_facecolor("#dce6ea" if r == 0 else "#faf9f5")
    ax.set_title("全形冒號會正規化；接著按第一個空白裁切", loc="left", pad=10)
    fig.tight_layout()
    return save(fig, out, "11-output-cleaning.png")
