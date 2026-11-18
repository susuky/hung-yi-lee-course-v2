"""WebGPT preference arithmetic and Toolformer filtering, with frozen local LM scores."""
from pathlib import Path
from itertools import combinations
import argparse
import json
import math
import time

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "sources/models/genai2024-hw2-qwen2.5-0.5b-instruct"
OUT = ROOT / "experiments/output/tools2023-learning"
FIGURES = ROOT / "assets/figures/tools2023-learning"
RAW_WEIGHTS = [1.0, 0.8, 0.6, 0.4, 0.2]
WEIGHTS = [w / sum(RAW_WEIGHTS) for w in RAW_WEIGHTS]


def weighted_loss(probabilities):
    """Natural-log loss on the first five original continuation tokens."""
    return -sum(w * math.log(p) for w, p in zip(WEIGHTS, probabilities))


def filter_result(no_call, call_only, with_result, threshold):
    loss_none = weighted_loss(no_call)
    loss_call = weighted_loss(call_only)
    loss_plus = weighted_loss(with_result)
    loss_minus = min(loss_none, loss_call)
    return {
        "no_call_probabilities": no_call, "call_only_probabilities": call_only,
        "with_result_probabilities": with_result, "L_none": loss_none,
        "L_call_only": loss_call, "L_minus": loss_minus, "L_plus": loss_plus,
        "improvement": loss_minus - loss_plus, "threshold": threshold,
        "keep": loss_minus - loss_plus >= threshold,
    }


def constructed_filter():
    none = [0.1, 0.2, 0.4, 0.5, 0.5]
    candidates = [
        ("helpful", [0.2, 0.25, 0.4, 0.5, 0.5], [0.8, 0.7, 0.6, 0.5, 0.5]),
        ("answer_in_query", [0.7, 0.65, 0.6, 0.5, 0.5], [0.72, 0.67, 0.61, 0.5, 0.5]),
        ("unhelpful", [0.2, 0.25, 0.4, 0.5, 0.5], [0.05, 0.1, 0.2, 0.3, 0.4]),
    ]
    return {
        "kind": "constructed probabilities for hand calculation",
        "raw_weights": RAW_WEIGHTS, "weights": WEIGHTS,
        "single_token_example": {
            "none": -math.log(0.1), "call_only": -math.log(0.2),
            "result": -math.log(0.8), "improvement": math.log(4),
        },
        "candidates": [{"id": name, **filter_result(none, call, result, 0.5)}
                       for name, call, result in candidates],
    }


def candidate_positions(probabilities, threshold=0.05, top_k=3):
    eligible = [(i + 1, p) for i, p in enumerate(probabilities) if p > threshold]
    ranked = sorted(eligible, key=lambda pair: (-pair[1], pair[0]))
    return {
        "probabilities": probabilities, "threshold": threshold, "top_k": top_k,
        "eligible_positions": [i for i, p in eligible],
        "chosen_positions": [i for i, p in ranked[:top_k]],
    }


def preference_example():
    candidates = [
        {"id": "A", "selection_score": 0.1, "heldout_score": 0.4},
        {"id": "B", "selection_score": 1.1, "heldout_score": 0.6},
        {"id": "C", "selection_score": -0.2, "heldout_score": -0.2},
        {"id": "D", "selection_score": 0.8, "heldout_score": 0.9},
    ]
    rows = []
    for n in range(1, len(candidates) + 1):
        picked = [max(group, key=lambda x: x["selection_score"])
                  for group in combinations(candidates, n)]
        rows.append({
            "n": n, "number_of_subsets": len(picked),
            "mean_selection_score": sum(x["selection_score"] for x in picked) / len(picked),
            "mean_heldout_score": sum(x["heldout_score"] for x in picked) / len(picked),
        })
    return {
        "kind": "constructed four-candidate example; equally likely subsets without replacement",
        "candidates": candidates, "selected_id": "B",
        "p_B_preferred_to_A": 1 / (1 + math.exp(-(1.1 - 0.1))),
        "pairwise_loss_if_B_wins": math.log1p(math.exp(-1.0)),
        "rows": rows,
    }


def load_lm(threads=4):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    return model, tokenizer


def score_original_tokens(model, tokenizer, original, answer_start, tool_prefix=""):
    """Keep original token IDs fixed across conditions; prefix API text only for filtering."""
    import torch
    encoded = tokenizer(original, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    first = next(i for i, (_, end) in enumerate(offsets) if end > answer_start)
    last = min(first + 5, len(ids))
    prefix_ids = tokenizer(tool_prefix + "\n", add_special_tokens=False)["input_ids"] if tool_prefix else []
    full = prefix_ids + ids
    tensor = torch.tensor([full], dtype=torch.long)
    with torch.inference_mode():
        logits = model(input_ids=tensor).logits[0]
        positions = torch.arange(len(prefix_ids) + first - 1, len(prefix_ids) + last - 1)
        target = torch.tensor(ids[first:last], dtype=torch.long)
        log_probs = logits[positions].log_softmax(-1).gather(1, target[:, None]).squeeze(1)
    probabilities = log_probs.exp().tolist()
    return {
        "prefix": tool_prefix, "original": original, "answer_start_character": answer_start,
        "first_original_token_index_zero_based": first,
        "target_token_ids": ids[first:last],
        "target_tokens": [tokenizer.decode([i]) for i in ids[first:last]],
        "probabilities": probabilities, "log_probabilities": log_probs.tolist(),
        "weights": WEIGHTS[:last-first],
        "loss": -sum(w * lp for w, lp in zip(WEIGHTS, log_probs.tolist())),
    }


def local_lm_experiment(threads=4):
    import torch
    import transformers
    started = time.perf_counter()
    model, tokenizer = load_lm(threads)
    arithmetic = "The total cost of 17 tickets at 23 dollars each is 391 dollars."
    mountain = "The highest mountain in Taiwan is Yushan, also called Jade Mountain."
    qa = {
        "Which mountain in Taiwan is highest?": "Yushan",
        "What mountain is called Yushan?": "Yushan",
        "Is 391 the value of 17 times 23?": "391",
    }
    # API results below come from these executed local operations or the displayed fixed QA table.
    calls = [
        ("correct_calculator", arithmetic, arithmetic.index("391"),
         "Calculator(17 * 23)", str(17 * 23), 0.5, "Python integer multiplication"),
        ("wrong_expression", arithmetic, arithmetic.index("391"),
         "Calculator(17 + 23)", str(17 + 23), 0.5, "Python integer addition"),
        ("answer_in_arithmetic_query", arithmetic, arithmetic.index("391"),
         'QA("Is 391 the value of 17 times 23?")',
         qa["Is 391 the value of 17 times 23?"], 1.0, "fixed QA table"),
        ("correct_mountain", mountain, mountain.index("Yushan"),
         'QA("Which mountain in Taiwan is highest?")',
         qa["Which mountain in Taiwan is highest?"], 1.0, "fixed QA table"),
        ("irrelevant_calculator", mountain, mountain.index("Yushan"),
         "Calculator(5 * 30)", str(5 * 30), 0.5, "Python integer multiplication"),
        ("answer_in_mountain_query", mountain, mountain.index("Yushan"),
         'QA("What mountain is called Yushan?")',
         qa["What mountain is called Yushan?"], 1.0, "fixed QA table"),
    ]
    rows = []
    for name, original, offset, call, result, threshold, backend in calls:
        none = score_original_tokens(model, tokenizer, original, offset)
        empty = score_original_tokens(model, tokenizer, original, offset, f" [{call}->]")
        full = score_original_tokens(model, tokenizer, original, offset, f" [{call}->{result}]")
        gain = min(none["loss"], empty["loss"]) - full["loss"]
        first = full["first_original_token_index_zero_based"]
        original_ids = tokenizer(original, add_special_tokens=False)["input_ids"]
        reconstructed = (tokenizer.decode(original_ids[:first])
                         + f" [{call}->{result}]"
                         + tokenizer.decode(original_ids[first:]))
        rows.append({
            "id": name, "call": call, "returned_text": result, "backend": backend,
            "threshold": threshold, "none": none, "call_only": empty, "with_result": full,
            "L_minus": min(none["loss"], empty["loss"]), "improvement": gain,
            "keep": gain >= threshold,
            "training_text_if_kept": reconstructed if gain >= threshold else None,
        })
        print(json.dumps({"candidate": name, "gain": round(gain, 6),
                          "keep": gain >= threshold}, ensure_ascii=False), flush=True)
    return {
        "kind": "actual frozen-model forward passes, six author-written candidate API calls",
        "model": "Qwen/Qwen2.5-0.5B-Instruct", "local_model": MODEL.relative_to(ROOT).as_posix(),
        "parameters": sum(p.numel() for p in model.parameters()),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "dtype": "float32", "device": "cpu", "threads": threads,
        "chat_template": False, "model_training": False,
        "scoring_layout": "API call prefix + newline + unchanged original token IDs",
        "qa_table": qa, "rows": rows, "elapsed_seconds": time.perf_counter() - started,
    }


def plot_results(result, directory=FIGURES):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont("C:/Windows/Fonts/msjh.ttc")
    plt.rcParams.update({
        "font.family": font_manager.FontProperties(fname="C:/Windows/Fonts/msjh.ttc").get_name(),
        "font.size": 11, "axes.unicode_minus": False, "axes.spines.top": False,
        "axes.spines.right": False, "figure.facecolor": "white",
    })
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []

    rows = result["constructed_filter"]["candidates"]
    fig, ax = plt.subplots(figsize=(10.4, 4.8))
    x = np.arange(3)
    for offset, field, color, label in [
        (-0.24, "L_none", "#89949c", "無呼叫"), (0, "L_call_only", "#cf824b", "只有呼叫"),
        (0.24, "L_plus", "#347a91", "呼叫＋結果")]:
        bars = ax.bar(x + offset, [r[field] for r in rows], width=.24, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=10)
    ax.set_xticks(x, ["結果有幫助", "問題已透露答案", "結果幫倒忙"])
    ax.set_ylabel("五個 token 的加權負對數機率（nat）")
    ax.set_title("自訂機率算例：完整結果要勝過兩個基線中較好的一個")
    ax.legend(ncol=3, frameon=False, loc="upper left")
    ax.set_ylim(0, 2.9)
    for i, r in enumerate(rows):
        ax.text(i, 2.55, f"Δ={r['improvement']:.3f}，" + ("保留" if r["keep"] else "淘汰"),
                ha="center", fontsize=10)
    fig.tight_layout()
    p=directory/"01-filter-baselines.png"; fig.savefig(p,dpi=145); plt.close(fig); paths.append(p)

    rows = result["preference"]["rows"]
    fig, ax = plt.subplots(figsize=(9.8,4.5))
    ax.plot([r["n"] for r in rows], [r["mean_selection_score"] for r in rows],
            "-o", color="#347a91", label="選答案所用的評分")
    ax.plot([r["n"] for r in rows], [r["mean_heldout_score"] for r in rows],
            "-s", color="#cf824b", label="另一組評分")
    ax.set_xticks([1,2,3,4])
    ax.set_xlabel("從固定四份候選中，不放回選取 n 份，再挑最高分")
    ax.set_ylabel("所有子集合的平均分數")
    ax.set_title("自訂四份答案：選分最高的 B，另一組評分更喜歡 D")
    ax.legend(frameon=False)
    ax.set_ylim(-.05,1.25)
    fig.tight_layout()
    p=directory/"02-best-of-n.png"; fig.savefig(p,dpi=145); plt.close(fig); paths.append(p)

    if result.get("local_lm"):
        rows = result["local_lm"]["rows"]
        labels = ["17×23", "17＋23", "問題含 391", "查玉山", "玉山題查 5×30", "問題含 Yushan"]
        fig, ax = plt.subplots(figsize=(11.3,5.3))
        y = np.arange(len(rows))
        bars = ax.barh(y, [r["improvement"] for r in rows], height=.56,
                       color=["#347a91" if r["keep"] else "#89949c" for r in rows])
        for i,r in enumerate(rows):
            ax.plot([r["threshold"]]*2,[i-.36,i+.36],color="#cf824b",lw=2.5)
            ax.text(r["improvement"]+(0.025 if r["improvement"]>=0 else -.025),i,
                    f"{r['improvement']:.3f}",ha="left" if r["improvement"]>=0 else "right",va="center")
        ax.axvline(0,color="#485660",lw=.8)
        ax.set_yticks(y,labels);ax.invert_yaxis()
        ax.set_xlabel("Δ = min(L無呼叫, L只有呼叫) - L呼叫＋結果（nat）")
        ax.set_title("本機 Qwen 0.5B 的實際評分；橘線是各 API 門檻")
        lo=min(r["improvement"] for r in rows);hi=max([1]+[r["improvement"] for r in rows])
        ax.set_xlim(min(-.2,lo-.3),hi+.4)
        fig.tight_layout()
        p=directory/"03-local-filter.png"; fig.savefig(p,dpi=145); plt.close(fig); paths.append(p)
    return [p.relative_to(ROOT).as_posix() for p in paths]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-model", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    result = {
        "constructed_filter": constructed_filter(),
        "positions": candidate_positions([.01,.07,.21,.03,.14,.051,.11]),
        "preference": preference_example(),
    }
    if not args.skip_model:
        result["local_lm"] = local_lm_experiment(args.threads)
    result["figures"] = plot_results(result)
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/"results.json"
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"output":path.relative_to(ROOT).as_posix(),"figures":result["figures"]},
                     ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
