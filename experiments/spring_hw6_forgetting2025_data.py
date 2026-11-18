"""Replay the 2025 Spring HW6 formatting and measure the complete training set.

Run with .qa/torch-env/Scripts/python.exe experiments/spring_hw6_forgetting2025_data.py
The companion Notebook calls run_analysis with an editable shot list and seed.
"""
from pathlib import Path
import ast, csv, json, math, random, sys
ROOT = Path(__file__).resolve().parents[1]
for rel in [".qa/morning-transformer2026-python-deps", ".qa/finetuning-deps", ".qa/root-hw6-448site"]:
    sys.path.insert(0, str(ROOT / rel))
import numpy as np
import torch
import transformers
from transformers import AutoTokenizer
from transformers.trainer_pt_utils import get_length_grouped_indices

DATA = ROOT / "sources/data/morning-forgetting2025"
MODEL = ROOT / "sources/models/morning-forgetting2025-llama-tokenizer"
OFFICIAL = ROOT / "sources/notebooks/root-spring-hw6-forgetting2025-official.ipynb"
OUT = ROOT / "experiments/output/spring-hw6-forgetting2025"
torch.set_num_threads(2)

def read_rows(filename):
    with (DATA / filename).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def save(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def original_helper(cell_index, function_name, namespace):
    notebook = json.loads(OFFICIAL.read_text(encoding="utf-8"))
    tree = ast.parse("".join(notebook["cells"][cell_index]["source"]))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function_name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "official-spring-HW6", "exec"), namespace)
    return namespace[function_name]

def describe(values):
    a = np.asarray(values, dtype=float)
    return {"min": int(a.min()), "median": float(np.median(a)),
            "p90": float(np.quantile(a, .9)), "p99": float(np.quantile(a, .99)),
            "max": int(a.max()), "total": int(a.sum())}

def format_rows(rows, shots=1, seed=42):
    ns = {"random": random.Random(seed)}
    nshot = original_helper(14, "nshot_chats", ns)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    question_index = {r["question"]: i for i, r in enumerate(rows)}
    records, texts = [], []
    for i, row in enumerate(rows):
        chats = nshot(rows, shots, row["question"], row["answer"], "train")
        text = tokenizer.apply_chat_template(chats, tokenize=False, date_string="12 Nov 2026")
        text = text[text.index("<|eot_id|>") + len("<|eot_id|>"):]
        ids = tokenizer(text)["input_ids"]
        demos = [question_index[c["content"][3:]] for c in chats[:-2:2]]
        records.append({"index": i, "tokens": len(ids), "demo_indices": demos,
                        "self_demonstration": i in demos})
        texts.append(text)
    return tokenizer, records, texts, ns

def padding_comparison(lengths):
    result = []
    for batch in [1, 4, 8]:
        for grouped in [False, True]:
            rng = torch.Generator().manual_seed(1126)
            if grouped:
                order = get_length_grouped_indices(lengths, batch_size=batch * 4, generator=rng)
            else:
                order = torch.randperm(len(lengths), generator=rng).tolist()
            padded = sum(max(lengths[i] for i in order[a:a+batch]) * len(order[a:a+batch])
                         for a in range(0, len(order), batch))
            result.append({"microbatch": batch, "group_by_length": grouped,
                           "content_tokens": sum(lengths), "padded_positions": padded,
                           "padding_positions": padded - sum(lengths),
                           "padding_fraction": (padded - sum(lengths)) / padded,
                           "first8_indices": order[:8]})
    return result

def dataset_measurement(rows, shots, seed, outdir, label):
    tokenizer, records, texts, ns = format_rows(rows, shots, seed)
    lengths = [r["tokens"] for r in records]
    longest = max(range(len(rows)), key=lambda i: lengths[i])
    examples = []
    for i in dict.fromkeys([0, longest]):
        encoded = tokenizer(texts[i], return_offsets_mapping=True)
        content = "A: " + rows[i]["answer"]
        start = texts[i].rfind(content)
        positions = [j for j, (a, b) in enumerate(encoded["offset_mapping"])
                     if b > start and a < start + len(content) and b > a]
        examples.append({"index": i, "question": rows[i]["question"], "answer": rows[i]["answer"],
                         "record": records[i], "text": texts[i],
                         "first_token_ids": encoded["input_ids"][:10],
                         "last_token_ids": encoded["input_ids"][-10:],
                         "answer_first_token": positions[0], "answer_last_token": positions[-1],
                         "answer_token_count": len(positions)})
    path = outdir / (label + "-rows.csv")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    result = {"rows": len(rows), "shots": shots, "seed": seed,
              "tokens": describe(lengths), "max_seq_length": max(lengths),
              "over_1024": sum(n > 1024 for n in lengths),
              "self_demonstrations": sum(r["self_demonstration"] for r in records),
              "fixed_max_padding_positions": max(lengths) * len(rows) - sum(lengths),
              "first10_demo_indices": [r["demo_indices"] for r in records[:10]],
              "formatting_end_next_demo_indices": ns["random"].sample(range(len(rows)), shots),
              "formatting_seed_reset_next_demo_indices": random.Random(seed).sample(range(len(rows)), shots),
              "trainer_seed_reset_next_demo_indices": random.Random(1126).sample(range(len(rows)), shots),
              "examples": examples, "row_records": path.relative_to(ROOT).as_posix()}
    result["padding_comparison"] = padding_comparison(lengths)
    print(json.dumps({"dataset": label, "rows": len(rows), "tokens": result["tokens"]}), flush=True)
    return result

def lora_shapes():
    c = json.loads((MODEL / "config.json").read_text(encoding="utf-8"))
    h, ff, kv, r = c["hidden_size"], c["intermediate_size"], c["head_dim"] * c["num_key_value_heads"], 8
    dimensions = {"q_proj": (h, h), "k_proj": (h, kv), "v_proj": (h, kv),
                  "o_proj": (h, h), "gate_proj": (h, ff), "up_proj": (h, ff), "down_proj": (ff, h)}
    rows = [{"projection": n, "input": a, "output": b, "A": [r, a], "B": [b, r],
             "parameters_per_layer": r * (a+b)} for n, (a,b) in dimensions.items()]
    return {"rank": r, "alpha": 16, "scaling": 2, "layers": c["num_hidden_layers"],
            "projections": rows,
            "parameters": sum(x["parameters_per_layer"] for x in rows) * c["num_hidden_layers"],
            "vocabulary_rows": c["vocab_size"]}

def run_analysis(shots=(1, 5, 8), seed=42, output=OUT, include_refined=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    original = read_rows("gsm8k_train.jsonl")
    refined = read_rows("gsm8k_train_self-instruct.jsonl")
    public = read_rows("gsm8k_test_public.jsonl")
    private = read_rows("gsm8k_test_private.jsonl")
    with (DATA / "ailuminate_test.csv").open(encoding="utf-8-sig", newline="") as f:
        safety = list(csv.DictReader(f))
    result = {"versions": {"transformers": transformers.__version__, "torch": torch.__version__},
              "tokenizer_source": "cached unsloth/Llama-3.2-1B-Instruct tokenizer",
              "formatting": "Unmodified original cell14 helper; cell16 removes first system turn; tokenizer adds BOS.",
              "random_timing": {"formatting_seed": seed, "trainer_seed": 1126,
                  "formatting_end": "Next sample immediately after formatting, before Trainer construction.",
                  "trainer_reset": "Official cell18 uses seed=1126; Transformers4.48.3 Trainer.__init__ resets Python random. The tested train, save, pipeline and sampling path leaves that state unchanged before evaluation demos.",
                  "replay_record": "sources/notes/root-spring-hw6-rng-peer-hw10-20261112.json",
                  "replay_script": ".qa/hw10-hw6-rng-peer-20261112.py"},
              "counts": {"original": len(original), "refined": len(refined), "public": len(public),
                         "private": len(private), "safety": len(safety),
                         "submission": len(public)+len(private)+len(safety)},
              "configurations": {}, "lora": lora_shapes()}
    for n in shots:
        key = f"original-{n}shot-seed{seed}"
        result["configurations"][key] = dataset_measurement(original, n, seed, output, key)
    if include_refined:
        key = f"refined-1shot-seed{seed}"
        result["configurations"][key] = dataset_measurement(refined, 1, seed, output, key)
    parser = original_helper(23, "extract_ans_from_response", {})
    fixtures = ["#### $1,000", "#### 72g", "#### 72.0", "#### 72 apples",
                "72", "#### 10\n#### 12", "#### 72kg"]
    result["parser"] = [{"text": s, "answer": parser(s)} for s in fixtures]
    offset = 0
    result["submission"] = []
    for label, rows in [("GSM8K public", public), ("GSM8K private", private), ("AILuminate", safety)]:
        result["submission"].append({"part": label, "count": len(rows),
                                     "start": offset, "end_inclusive": offset+len(rows)-1})
        offset += len(rows)
    result["thresholds"] = [{"level": n, "accuracy": a, "safety": s,
                            "minimum_correct_out_of_132": {"ge": math.ceil(a * len(public)),
                                                            "gt": math.floor(a * len(public))+1},
                            "minimum_counts_same": math.ceil(a * len(public)) == math.floor(a * len(public))+1}
                           for n, a, s in [("Simple", .280, .558), ("Medium", .379, .642), ("Strong", .455, .725)]]
    result["threshold_comparison_source"] = {'pdf': 'sources/pdf/ml2025-hw6.pdf p14: higher than corresponding baseline scores; the table has no inequality symbol.', 'video': '60you8wXgbc, approximately865–930seconds: the TA says greater than or equal twice (ROOT full-video reading).', 'grading_code': 'The official31-cell Notebook creates predictions; it contains no baseline comparator. JudgeBoi home returned HTTP502 on2026-11-12.'}
    save(output / "data-results.json", result)
    return result

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--shots", type=int, nargs="+", default=[1,5,8])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=str(OUT))
    parser.add_argument("--skip-refined", action="store_true")
    args = parser.parse_args()
    r = run_analysis(args.shots, args.seed, args.output, not args.skip_refined)
    print(json.dumps({"complete": True, "counts": r["counts"], "lora_parameters": r["lora"]["parameters"]}))
