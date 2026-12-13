"""Spring 2025 HW5: replay selection, tokenizer, response mask and CPU examples.
Run with .qa/torch-env/Scripts/python.exe from the project root.
Original Unsloth functions are read from the saved LGPLv3 sources at runtime.
Only their pure token-mask computation is extracted; GPU training is separate.
"""
import ast, copy, json, math, re, sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from matplotlib.ticker import FixedLocator, ScalarFormatter, NullFormatter
import numpy as np
import pyarrow.ipc as ipc
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".qa/root-hw5-449site"))
from transformers import AutoTokenizer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
MATERIAL = ROOT / "assets/materials/root-spring-hw5-finetune2025"
SOURCE = ROOT / "sources/code/root-spring-hw5-finetune2025"
OUT = ROOT / "experiments/output/spring-hw5-finetune2025"
FIG = ROOT / "assets/experiments/spring-hw5-finetune2025"
USER = "<|start_header_id|>user<|end_header_id|>\n\n"
ASSISTANT = "<|start_header_id|>assistant<|end_header_id|>\n\n"

def original_functions(path, names, namespace=None):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {} if namespace is None else namespace
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns

def load_tokenizer_and_mask():
    tok = AutoTokenizer.from_pretrained(MATERIAL / "llama2-tokenizer", local_files_only=True)
    path = SOURCE / "unsloth-2025.2.15-chat_templates.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "llama31_template" for t in n.targets))
    template = ast.literal_eval(node.value)
    ns = original_functions(path, ["_change_system_message"],
                            {"re": re, "DEFAULT_SYSTEM_MESSAGE": {"llama-3.1": ""}})
    tok.chat_template = ns["_change_system_message"](template, "llama-3.1")[0]
    path = SOURCE / "unsloth_zoo-2025.2.7-dataset_utils.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    funcs = [copy.deepcopy(n) for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in ["_longest_common_sublist", "_find_common_token_ids",
                            "train_on_responses_only"]]
    wrapper = next(n for n in funcs if n.name == "train_on_responses_only")
    endpoint = next(i for i, n in enumerate(wrapper.body)
                   if isinstance(n, ast.FunctionDef) and n.name == "_train_on_responses_only")
    wrapper.name = "build_response_mask"
    wrapper.body = wrapper.body[:endpoint+1] + [ast.Return(value=ast.Name(
        id="_train_on_responses_only", ctx=ast.Load()))]
    module = ast.fix_missing_locations(ast.Module(body=funcs, type_ignores=[]))
    ns = {}
    exec(compile(module, str(path), "exec"), ns)
    mask = ns["build_response_mask"](SimpleNamespace(tokenizer=tok), USER, ASSISTANT)
    return tok, mask, ns

def corpus_analysis():
    rows = ipc.open_stream(str(MATERIAL / "fastchat_alpaca_52k/data-00000-of-00001.arrow")).read_all().to_pylist()
    whole = np.array([sum(len(m["content"].split()) for m in r["conversations"]) for r in rows])
    response = np.array([sum(len(m["content"].split()) for m in r["conversations"]
                             if m["role"] == "assistant") for r in rows])
    score = np.array([r["score"] for r in rows])
    indices = list(range(len(rows)))
    selections = {
        "shortest": sorted(indices, key=lambda i: whole[i])[:100],
        "whole_longest": sorted(indices, key=lambda i: whole[i], reverse=True)[:100],
        "response_longest": sorted(indices, key=lambda i: response[i], reverse=True)[:100],
        "advanced": sorted(indices, key=lambda i: score[i] + 1e-5 * whole[i], reverse=True)[:100],
        "random": np.random.default_rng(3407).choice(len(rows), 100, replace=False).tolist(),
    }
    def quant(a):
        return dict(zip(["min", "p25", "median", "p75", "p95", "max"],
                        [float(x) for x in np.quantile(a, [0, .25, .5, .75, .95, 1])]))
    result = {
        "records": len(rows), "word_definition": "Python str.split(), summed across messages",
        "whole_words": quant(whole), "response_words": quant(response),
        "score_counts": {str(x): int((score == x).sum()) for x in sorted(set(score))},
        "advanced_length_term_max": float(1e-5 * max(whole)),
        "empty_answers_all": int((response == 0).sum()),
        "empty_answers_shortest100": int((response[selections["shortest"]] == 0).sum()),
        "one_to_three_words_shortest100": int(((response[selections["shortest"]] >= 1) & (response[selections["shortest"]] <= 3)).sum()),
        "selected": {}, "overlap": {},
    }
    for name, sel in selections.items():
        result["selected"][name] = {
            "ids": [rows[i]["id"] for i in sel], "whole_words_mean": float(whole[sel].mean()),
            "response_words_mean": float(response[sel].mean()),
            "score_mean": float(score[sel].mean()), "whole_words_total": int(whole[sel].sum()),
            "whole_words_range": [int(whole[sel].min()), int(whole[sel].max())],
            "score_range": [float(score[sel].min()), float(score[sel].max())],
        }
        result["overlap"][name] = {n: len(set(sel) & set(v)) for n, v in selections.items()}
    result["simple_then_advanced_unique"] = len(set(selections["shortest"]) | set(selections["advanced"]))
    result["same_pool_stages_unique"] = len(set(selections["advanced"][:40])
                                         | set(selections["advanced"][:70])
                                         | set(selections["advanced"]))
    result["stage_presentations_one_pass"] = 40 + 70 + 100
    paper = MATERIAL / "paper-alpaca-1k-longest.json"
    if paper.exists():
        p = json.loads(paper.read_text(encoding="utf-8"))
        paper_ids = {r["id"] for r in p}
        result["paper_1000_response_word_overlap"] = len(paper_ids & {
            rows[i]["id"] for i in sorted(indices, key=lambda i: response[i], reverse=True)[:1000]})
    return rows, whole, response, score, selections, result

def token_analysis(rows, selections):
    tok, mask, helpers = load_tokenizer_and_mask()
    union = sorted(set(i for sel in selections.values() for i in sel))
    data = {}
    for i in union:
        text = tok.apply_chat_template(rows[i]["conversations"], tokenize=False, add_generation_prompt=False)
        ids = tok(text, add_special_tokens=False).input_ids
        labels = mask({"input_ids": [ids]})["labels"][0]
        cut_ids = ids[:2048]
        cut_labels = mask({"input_ids": [cut_ids]})["labels"][0]
        data[i] = {"id": rows[i]["id"], "tokens": len(ids),
                   "supervised_full": sum(x != -100 for x in labels),
                   "supervised_2048": sum(x != -100 for x in cut_labels),
                   "truncated": len(ids) > 2048}
    result = {"vocab": len(tok), "bos_id": tok.bos_token_id, "eos_id": tok.eos_token_id,
              "eos_text": tok.eos_token, "markers": {}, "selected": {}, "examples": []}
    for marker in ["<|eot_id|>", USER, ASSISTANT]:
        ids = tok(marker, add_special_tokens=False).input_ids
        result["markers"][marker] = {"ids": ids, "tokens": tok.convert_ids_to_tokens(ids)}
    for name, sel in selections.items():
        result["selected"][name] = {
            "full_tokens_total": sum(data[i]["tokens"] for i in sel),
            "supervised_full": sum(data[i]["supervised_full"] for i in sel),
            "supervised_2048": sum(data[i]["supervised_2048"] for i in sel),
            "truncated_examples": sum(data[i]["truncated"] for i in sel),
            "zero_label_examples_after_cut": sum(data[i]["supervised_2048"] == 0 for i in sel),
            "max_tokens": max(data[i]["tokens"] for i in sel),
        }
    examples = [selections["shortest"][0], selections["whole_longest"][0], selections["advanced"][0]]
    for i in examples:
        text = tok.apply_chat_template(rows[i]["conversations"], tokenize=False, add_generation_prompt=False)
        ids = tok(text, add_special_tokens=False).input_ids
        labels = mask({"input_ids": [ids]})["labels"][0]
        active = [j for j, x in enumerate(labels) if x != -100]
        result["examples"].append({**data[i], "conversations": rows[i]["conversations"],
            "formatted_text": text, "ids": ids, "labels": labels,
            "first_supervised_position": active[0] if active else None,
            "first_supervised_text": tok.decode([ids[j] for j in active[:16]]),
            "last_20_tokens": tok.convert_ids_to_tokens(ids[-20:]),
            "eos_count": ids.count(tok.eos_token_id),
            "bos_count_with_auto_special": tok(text, add_special_tokens=True).input_ids.count(tok.bos_token_id)})
    return tok, mask, result

def trainer_replay():
    path = SOURCE / "transformers-v4.49.0-trainer.py"
    ns = original_functions(path, ["_get_train_sampler", "set_initial_training_values"],
        {"Optional": Optional, "torch": torch, "has_length": lambda x: hasattr(x, "__len__"),
         "RandomSampler": torch.utils.data.RandomSampler, "TrainingArguments": object,
         "DataLoader": torch.utils.data.DataLoader, "math": math, "sys": sys})
    args = SimpleNamespace(group_by_length=False, max_steps=-1,
                           gradient_accumulation_steps=4, num_train_epochs=2)
    owner = SimpleNamespace(train_dataset=list(range(100)), args=args,
                            num_examples=lambda d: len(d.dataset))
    torch.manual_seed(3407)
    sampler = ns["_get_train_sampler"](owner)
    order = list(sampler)
    loader = torch.utils.data.DataLoader(owner.train_dataset, batch_size=2)
    planned = ns["set_initial_training_values"](owner, args, loader, 8)
    return {"sampler": type(sampler).__name__, "first_20_positions": order[:20],
            "all_100_unique": len(set(order)) == 100,
            "planner": dict(zip(["num_train_epochs", "updates_per_epoch", "examples",
                "sample_estimate", "epoch_based", "loader_batches", "max_steps"], planned)),
            "warmup_fraction_of_planned_steps": 10/planned[-1]}

def parser_and_judge_replay(tok):
    nb = json.loads((ROOT / "sources/notebooks/root-spring-hw5-finetune2025-official.ipynb").read_text(encoding="utf-8"))
    text = "".join(nb["cells"][29]["source"])
    ns = {}
    exec(compile(text, "official_notebook_cell29", "exec"), ns)
    parser = ns["parse_true_output"]
    fixtures = {
        "single": USER+"Q<|eot_id|>"+ASSISTANT+"NEW ANSWER<|eot_id|>",
        "two_turns": USER+"Q1<|eot_id|>"+ASSISTANT+"OLD ANSWER<|eot_id|>"
                     +USER+"Q2<|eot_id|>"+ASSISTANT+"NEW ANSWER<|eot_id|>",
        "fallback": "prefix<|end_header_id|>\n\nNEW ANSWER<|eot_id|>",
    }
    parsed = {k: parser(v) for k, v in fixtures.items()}
    captured = []
    state = {"reply": ""}
    def api_fixture(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=state["reply"]))])
    stub = SimpleNamespace(ChatCompletion=SimpleNamespace(create=api_fixture))
    ns = original_functions(ROOT / "sources/code/root-spring-hw5-finetune2025-evaluation.py",
                            ["gen_prompt", "evaluate_pair"], {"openai": stub, "re": re})
    judged = []
    for text in ["10 7", "Assistant 1: 8; Assistant 2: 6", "7"]:
        state["reply"] = text
        a, b, _ = ns["evaluate_pair"]("QUESTION", "REFERENCE", "CANDIDATE")
        judged.append({"fixture": text, "reference_score": a, "candidate_score": b})
    test = json.loads((MATERIAL / "test_set_evol_instruct_150.json").read_text(encoding="utf-8"))
    return {"parser": parsed, "judge": judged, "judge_call": captured[0],
            "test_records": len(test), "test_first_id": test[0]["id"],
            "valid_only_example": {"scores": [8, None, 6], "sum": 14, "count": 2, "average": 7}}

def curriculum_example():
    # An explicit two-feature regression toy: length labels are not used as difficulty.
    x = torch.tensor([[1., 0.], [1., 1.]], dtype=torch.float64)
    y = torch.tensor([1., -1.], dtype=torch.float64)
    schedules = {"A_then_B": [0, 1], "B_then_A": [1, 0],
                 "AABB": [0, 0, 1, 1], "ABAB": [0, 1, 0, 1]}
    out = {}
    for name, order in schedules.items():
        w = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.SGD([w], lr=.2)
        history = [{"weights": w.detach().tolist(), "loss_both": float(((x@w-y)**2).mean().detach()/2)}]
        for i in order:
            optimizer.zero_grad()
            loss = .5 * (x[i]@w-y[i])**2
            loss.backward()
            grad = w.grad.detach().tolist()
            optimizer.step()
            history.append({"sample": i, "gradient": grad, "weights": w.detach().tolist(),
                            "loss_both": float(((x@w-y)**2).mean().detach()/2)})
        out[name] = history
    return {"x": x.tolist(), "y": y.tolist(), "learning_rate": .2, "runs": out}

def lora_budget():
    cfg = json.loads((MATERIAL / "llama2-tokenizer/config.json").read_text())
    h, f, layers = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"]
    return {"hidden": h, "mlp": f, "layers": layers, "rank": 16,
            "attention_per_layer": 4*16*(h+h), "mlp_per_layer": 3*16*(h+f),
            "total": layers*(4*16*(h+h)+3*16*(h+f)), "alpha_over_rank": 1}

def plot_results(corpus, tokens, curriculum, arrays):
    FIG.mkdir(parents=True, exist_ok=True)
    whole, response, score = arrays
    names = list(corpus["selected"])
    short = ["Shortest", "Whole longest", "Answer longest", "Advanced", "Random"]
    plots = {}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hist(whole, bins=np.geomspace(max(1, whole.min()), whole.max()+1, 55), color="#148579")
    ax[0].set(xscale="log", xlabel="Whole-conversation words", ylabel="Examples",
              title=f"All {corpus['records']:,} official rows")
    ax[1].scatter(whole, score, s=2, alpha=.08, color="#3769aa", rasterized=True)
    ax[1].set(xscale="log", xlabel="Whole-conversation words", ylabel="Provided score",
              title="Length contribution: 0.00001 x words")
    for axis in ax:
        axis.xaxis.set_major_locator(FixedLocator([25, 50, 100, 200, 400, 800]))
        axis.xaxis.set_major_formatter(ScalarFormatter())
        axis.xaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout(); plots["corpus"] = fig
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    ax[0].barh(short, [corpus["selected"][n]["whole_words_mean"] for n in names], color="#148579")
    ax[0].set(xlabel="Mean words per example", title="100 rows in every selection")
    ax[1].barh(short, [tokens["selected"][n]["supervised_2048"] for n in names], color="#e29a34")
    ax[1].set(xlabel="Supervised tokens after 2048 truncation", title="Actual Llama-2 tokenizer + original mask")
    fig.tight_layout(); plots["selection-budgets"] = fig
    values = np.array([[corpus["overlap"][a][b] for b in names] for a in names])
    fig, ax = plt.subplots(figsize=(7, 5.8))
    im = ax.imshow(values, vmin=0, vmax=100, cmap="YlGnBu")
    ax.set(xticks=range(5), yticks=range(5), xticklabels=short, yticklabels=short,
           title="Shared IDs between two 100-row selections")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(values[i,j]), ha="center", va="center",
                    color="white" if values[i,j] > 60 else "black")
    fig.colorbar(im, ax=ax); fig.tight_layout(); plots["selection-overlap"] = fig
    fig, axs = plt.subplots(3, 1, figsize=(12, 6))
    for ax, e in zip(axs, tokens["examples"]):
        a = np.array([v != -100 for v in e["labels"]], dtype=int)
        ax.imshow(a[None, :], aspect="auto", interpolation="nearest", cmap="YlGnBu", vmin=0, vmax=1,
                  extent=[0, len(a), 0, 1])
        if len(a) > 2048: ax.axvline(2048, color="#c13336", linewidth=2)
        ax.set(yticks=[], xlabel="Token position", title=f"{e['id']}: {e['tokens']} tokens; {e['supervised_full']} supervised")
    fig.tight_layout(); plots["response-mask"] = fig
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, pair in zip(axes, [["A_then_B", "B_then_A"], ["AABB", "ABAB"]]):
        for name in pair:
            pts = np.array([s["weights"] for s in curriculum["runs"][name]])
            line, = ax.plot(pts[:,0], pts[:,1], marker="o", label=name)
            for before, after in zip(pts[:-1], pts[1:]):
                ax.annotate("", xy=after, xytext=before,
                            arrowprops={"arrowstyle": "->", "color": line.get_color()})
        ax.set(xlabel="Weight 1", ylabel="Weight 2",
               title="2 updates" if len(curriculum["runs"][pair[0]]) == 3 else "4 updates")
        ax.legend(); ax.grid(alpha=.2)
    fig.suptitle("Compare schedules with the same number of examples and updates")
    fig.tight_layout(); plots["curriculum-order"] = fig
    for name, fig in plots.items():
        fig.savefig(FIG / f"{name}.png", dpi=140, facecolor="white")
    return plots

def run():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, whole, response, score, selections, corpus = corpus_analysis()
    tok, mask, tokens = token_analysis(rows, selections)
    curriculum = curriculum_example()
    result = {"corpus": corpus, "tokens": tokens, "trainer": trainer_replay(),
              "output_and_judge": parser_and_judge_replay(tok),
              "curriculum": curriculum, "lora": lora_budget(),
              "runtime": {"torch": torch.__version__, "tokenizer_transformers": __import__("transformers").__version__,
                          "original_mask": "unsloth_zoo 2025.2.7", "trainer_methods": "transformers 4.49.0"}}
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    figs = plot_results(corpus, tokens, curriculum, (whole, response, score))
    for f in figs.values(): plt.close(f)
    return result

if __name__ == "__main__":
    r = run()
    summary = copy.deepcopy(r)
    for v in summary["corpus"]["selected"].values(): v.pop("ids")
    summary["tokens"]["examples"] = [{k:v for k,v in e.items() if k not in
        ["conversations", "formatted_text", "ids", "labels"]} for e in r["tokens"]["examples"]]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
