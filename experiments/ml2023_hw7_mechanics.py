"""2023 HW7: original data, windowing and prompt/output mechanics."""
from pathlib import Path
import ast, collections, copy, json, math, random, re
import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = next(p for p in (Path(__file__).resolve().parent, *Path(__file__).resolve().parents)
            if (p / "sources").is_dir() and (p / "experiments").is_dir())
DATA = ROOT / "sources/data/ml2023-hw7"
NOTEBOOK = ROOT / "sources/notebooks/ml2023-hw7-official.ipynb"
BERT_TOKENIZER = ROOT / "sources/code/ml2021-hw07-tokenizer"
XGLM_TOKENIZER = ROOT / "sources/code/ml2023-hw7/xglm-tokenizer"

def read_data():
    return {s: json.loads((DATA / f"hw7_{s}.json").read_text(encoding="utf-8"))
            for s in ("train", "dev", "test")}

def notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))

def tokenizer():
    return AutoTokenizer.from_pretrained(BERT_TOKENIZER, local_files_only=True)

def save_json(value, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p

def data_audit(question_limits=(40, 60), width=150, strides=(150, 75)):
    """Read every official row. Equality below uses complete, unchanged strings."""
    raw, tok = read_data(), tokenizer()
    result = {"question_limits": list(question_limits), "width": width, "strides": list(strides),
              "splits": {}, "equality_rule": "Exact original context/question/answer strings"}
    for split, d in raw.items():
        ps, qs = d["paragraphs"], d["questions"]
        pe = tok(ps, add_special_tokens=False)
        qe = tok([q["question_text"] for q in qs], add_special_tokens=False)
        used = {q["paragraph_id"] for q in qs}
        row = {"questions": len(qs), "paragraphs": len(ps), "used_paragraphs": len(used),
               "unused_paragraphs": len(ps) - len(used),
               "question_truncated": {str(k): sum(len(x) > k for x in qe["input_ids"])
                                      for k in question_limits},
               "question_token_max": max(map(len, qe["input_ids"])),
               "paragraph_token_max": max(map(len, pe["input_ids"])),
               "windows": {str(k): sum(math.ceil(len(pe["input_ids"][q["paragraph_id"]]) / k)
                                       for q in qs) for k in strides},
               "character_mismatches": [], "token_span_mismatches": [], "partial_token_boundaries": [],
               "uncovered": {str(k): [] for k in strides}}
        if split != "test":
            for q in qs:
                pid, a, b = q["paragraph_id"], q["answer_start"], q["answer_end"]
                p, enc = ps[pid], pe.encodings[pid]
                ta, tb = enc.char_to_token(a), enc.char_to_token(b)
                if p[a:b + 1] != q["answer_text"]:
                    row["character_mismatches"].append({
                        "id": q["id"], "given": q["answer_text"], "slice": p[a:b + 1],
                        "range_inclusive": [a, b]})
                if ta is None or tb is None:
                    raise ValueError(f"Unmapped answer boundary: {split} {q['id']}")
                ca, cb = enc.offsets[ta][0], enc.offsets[tb][1]
                if ca != a or cb != b + 1:
                    row["partial_token_boundaries"].append({
                        "id": q["id"], "answer": q["answer_text"],
                        "annotated_characters_inclusive": [a, b],
                        "token_characters_exclusive": [ca, cb]})
                if p[ca:cb] != q["answer_text"]:
                    row["token_span_mismatches"].append({
                        "id": q["id"], "answer": q["answer_text"],
                        "token_span_text": p[ca:cb], "tokens_inclusive": [ta, tb]})
                for step in strides:
                    if not any(s <= ta <= tb < s + width for s in range(0, len(enc.ids), step)):
                        row["uncovered"][str(step)].append({
                            "id": q["id"], "answer": q["answer_text"],
                            "tokens_inclusive": [ta, tb], "paragraph_length": len(enc.ids)})
        result["splits"][split] = row
    tr, dv = raw["train"], raw["dev"]
    contexts, pairs = collections.defaultdict(list), collections.defaultdict(list)
    for q in tr["questions"]:
        p = tr["paragraphs"][q["paragraph_id"]]
        contexts[p].append(q["id"])
        pairs[(p, q["question_text"])].append(q)
    dev_context, dev_pair, dev_triple, unseen, examples = [], [], [], [], []
    for q in dv["questions"]:
        p = dv["paragraphs"][q["paragraph_id"]]
        if p in contexts:
            dev_context.append(q["id"])
        else:
            unseen.append(q["id"])
        matches = pairs.get((p, q["question_text"]), [])
        if matches:
            dev_pair.append(q["id"])
            if any(x["answer_text"] == q["answer_text"] for x in matches):
                dev_triple.append(q["id"])
            if len(examples) < 2:
                examples.append({"dev_id": q["id"], "train_ids": [x["id"] for x in matches],
                                 "context": p, "question": q["question_text"],
                                 "answer": q["answer_text"],
                                 "train_answers": [x["answer_text"] for x in matches]})
    result["overlap"] = {
        "dev_rows": len(dv["questions"]), "same_context_ids": dev_context,
        "same_context_question_ids": dev_pair, "same_context_question_answer_ids": dev_triple,
        "unseen_context_ids": unseen, "examples": examples}
    forbidden = {d["paragraphs"][q["paragraph_id"]]
                 for split, d in raw.items() if split in ("dev", "test") for q in d["questions"]}
    result["train_without_dev_test_context_ids"] = [
        q["id"] for q in tr["questions"] if tr["paragraphs"][q["paragraph_id"]] not in forbidden]
    result["sequence_pairs"] = {str(k): {"length": k + width + 3,
                                        "attention_pairs_per_head": (k + width + 3) ** 2}
                                for k in question_limits}
    return result

def prepared(q, paragraphs, tok):
    p = paragraphs[q["paragraph_id"]]
    enc = tok(p, add_special_tokens=False).encodings[0]
    qids = tok(q["question_text"], add_special_tokens=False)["input_ids"]
    a, b = enc.char_to_token(q["answer_start"]), enc.char_to_token(q["answer_end"])
    return {"id": q["id"], "paragraph_id": q["paragraph_id"],
            "question": q["question_text"], "answer": q["answer_text"], "context": p,
            "paragraph_ids": list(enc.ids), "offsets": [list(x) for x in enc.offsets],
            "question_ids": qids, "answer_tokens": [a, b],
            "answer_chars_inclusive": [q["answer_start"], q["answer_end"]]}

def select_records(audit, seed=2023, train_count=24, dev_count=12, qmax=60, width=150):
    raw, tok, rng = read_data(), tokenizer(), random.Random(seed)
    selected = {}
    ids = {"train": audit["train_without_dev_test_context_ids"],
           "dev": audit["overlap"]["unseen_context_ids"]}
    for split, wanted in (("train", train_count), ("dev", dev_count)):
        pool = list(ids[split])
        rng.shuffle(pool)
        byid = {q["id"]: q for q in raw[split]["questions"]}
        rows, used_contexts = [], set()
        for qid in pool:
            r = prepared(byid[qid], raw[split]["paragraphs"], tok)
            a, b = r["answer_tokens"]
            if a is None or b is None or len(r["question_ids"]) > qmax or b - a + 1 > width:
                continue
            ca, cb = r["offsets"][a][0], r["offsets"][b][1]
            if r["context"][ca:cb] != r["answer"] or r["context"] in used_contexts:
                continue
            used_contexts.add(r["context"])
            rows.append(r)
            if len(rows) == wanted:
                break
        if len(rows) != wanted:
            raise ValueError(f"Only {len(rows)} eligible {split} records")
        selected[split] = rows
    return selected

def center_start(row, width):
    a, b = row["answer_tokens"]
    return max(0, min((a + b) // 2 - width // 2, len(row["paragraph_ids"]) - width))

def random_start(row, width, rng):
    a, b = row["answer_tokens"]
    low = max(0, b - width + 1)
    high = min(a, max(0, len(row["paragraph_ids"]) - width))
    return rng.randint(low, high)

def make_window(row, start, qmax=60, width=150):
    q = [101] + row["question_ids"][:qmax] + [102]
    d = row["paragraph_ids"][start:start + width] + [102]
    padding = qmax + width + 3 - len(q) - len(d)
    return {"input_ids": q + d + [0] * padding,
            "token_type_ids": [0] * len(q) + [1] * len(d) + [0] * padding,
            "attention_mask": [1] * (len(q) + len(d)) + [0] * padding,
            "start_positions": row["answer_tokens"][0] - start + len(q),
            "end_positions": row["answer_tokens"][1] - start + len(q),
            "paragraph_start": start, "paragraph_offset": len(q),
            "paragraph_tokens": len(d) - 1}

def batch(windows):
    keys = ("input_ids", "token_type_ids", "attention_mask", "start_positions", "end_positions")
    return {k: torch.tensor([w[k] for w in windows], dtype=torch.long) for k in keys}

def compare_original_dataset(rows, qmax=60, width=150):
    """Execute the official class; compare its actual tensors with local window construction."""
    src = "".join(notebook()["cells"][17]["source"])
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef))
    env = {"torch": torch, "Dataset": torch.utils.data.Dataset}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                 str(NOTEBOOK) + ":cell17", "exec"), env)
    tok = tokenizer()
    questions = [{"id": r["id"], "paragraph_id": i, "question_text": r["question"],
                  "answer_text": r["answer"], "answer_start": r["answer_chars_inclusive"][0],
                  "answer_end": r["answer_chars_inclusive"][1]} for i, r in enumerate(rows)]
    qe = tok([r["question"] for r in rows], add_special_tokens=False).encodings
    pe = tok([r["context"] for r in rows], add_special_tokens=False).encodings
    ds = env["QA_Dataset"]("train", questions, qe, pe)
    ds.max_question_len, ds.max_paragraph_len = qmax, width
    ds.max_seq_len = qmax + width + 3
    comparisons = []
    for i, r in enumerate(rows):
        actual = ds[i]
        own = make_window(r, center_start(r, width), qmax, width)
        same = all(torch.equal(torch.as_tensor(x), torch.as_tensor(own[k]))
                   for x, k in zip(actual, ("input_ids", "token_type_ids", "attention_mask",
                                           "start_positions", "end_positions")))
        comparisons.append({"id": r["id"], "all_five_equal": same,
                            "length": len(actual[0]), "span": [int(actual[3]), int(actual[4])]})
    return comparisons

def update_schedule(n=26918, batch_size=8, accum=16, logs=100):
    batches = [min(batch_size, n - i) for i in range(0, n, batch_size)]
    printed = [i for i in range(1, len(batches) + 1) if (1 + i) % logs == 0]
    boundaries = [min(i + accum, len(batches)) for i in range(0, len(batches), accum)]
    return {"examples": n, "batch_size": batch_size, "declared_accumulation": accum,
            "microbatch_sizes": batches, "original_optimizer_updates": len(batches),
            "implemented_accumulation_updates": len(boundaries),
            "implemented_update_example_counts": [sum(batches[j:i]) for j, i in
                                                  zip([0] + boundaries[:-1], boundaries)],
            "original_printed_steps": [i + 1 for i in printed],
            "first_log_actual_batches": printed[0] if printed else 0,
            "unprinted_tail_batches": len(batches) - (printed[-1] if printed else 0)}

def official_prompt_audit(seed=2, k=2, max_new_tokens=20):
    """Run the original sampling/prompt statements; use actual XGLM tokenizer, no XGLM inference."""
    pool = json.loads((DATA / "hw7_in-context-learning-examples.json").read_text(encoding="utf-8"))
    nb = notebook()
    tree = ast.parse("".join(nb["cells"][29]["source"]))
    loop = next(n for n in ast.walk(tree) if isinstance(n, ast.For) and
                isinstance(n.target, ast.Tuple) and isinstance(n.target.elts[0], ast.Name) and
                n.target.elts[0].id == "idx")
    body = []
    for statement in loop.body:
        if isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "inputs"
                                                     for t in statement.targets):
            break
        body.append(copy.deepcopy(statement))
    body.append(ast.parse("rows.append({'ordinal':idx,'id':qa['id'],'prompt':prompt,"
                          "'demo_indexes':exist_question_indexs[1:]})").body[0])
    loop = copy.deepcopy(loop)
    loop.body = body
    env = {"test": pool, "question_ids": [q["id"] for q in pool["questions"]],
           "random": random.Random(seed), "K": k, "rows": []}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[loop], type_ignores=[])),
                 str(NOTEBOOK) + ":cell29_prompt", "exec"), env)
    clean_tree = ast.parse("".join(nb["cells"][28]["source"]))
    exec(compile(clean_tree, str(NOTEBOOK) + ":cell28", "exec"), env)
    xt = AutoTokenizer.from_pretrained(XGLM_TOKENIZER, local_files_only=True)
    for row in env["rows"]:
        tokens = xt(row["prompt"], add_special_tokens=False)["input_ids"]
        row.update(input_tokens=len(tokens), input_plus_output_budget=len(tokens) + max_new_tokens,
                   demo_ids=[pool["questions"][i]["id"] for i in row["demo_indexes"]],
                   decoded_prompt=xt.decode(tokens, skip_special_tokens=True))
    text = "".join("".join(o.get("text", [])) if isinstance(o.get("text", []), list)
                   else o.get("text", "") for o in nb["cells"][29]["outputs"])
    pairs = re.findall(r"正確答案: ([^\n]*)\n模型輸出: ([^\n]*)", text)
    archived = [{"ordinal": i, "id": pool["questions"][i]["id"], "answer": a, "prediction": b,
                 "exact_match": a == b} for i, (a, b) in enumerate(pairs)]
    examples = []
    for s in ["文章：台北。\n問題：哪裡？\n答案：台北", "答案：New York",
              "答案: New York", "答案：2007年1月16日"]:
        decoded = xt.decode(xt(s, add_special_tokens=False)["input_ids"], skip_special_tokens=True)
        examples.append({"input": s, "decoded": decoded, "official_cleaned": env["clean_text"](decoded)})
    return {"seed": seed, "k": k, "max_new_tokens": max_new_tokens, "prompts": env["rows"],
            "archived_xglm_predictions": archived, "archived_correct": sum(x["exact_match"] for x in archived),
            "archived_count": len(archived), "normalizer_examples": examples,
            "pool_question_ids": [q["id"] for q in pool["questions"]],
            "scope": "Original prompt construction and real tokenizer; predictions above are saved official outputs."}
