"""CPU examples for ML2021 HW7 extractive question answering.

Run from the project root:
  .qa\\torch-env\\Scripts\\python.exe experiments\\bert_question_answering_workshop.py

The local Chinese tokenizer is from google-bert/bert-base-chinese. Tiny BERT
weights start randomly. The 8 train / 4 dev examples retain DRCD upstream IDs.
"""
from __future__ import annotations

import ast
import copy
import csv
import json
import math
import platform
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import transformers
from torch.utils.data import Dataset
from transformers import BertConfig, BertForQuestionAnswering, BertTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/bert-question-answering-workshop"
TOKENIZER_DIR = ROOT / "sources/code/ml2021-hw07-tokenizer"
NOTEBOOK = ROOT / "sources/code/ml2021-hw07.ipynb"
DATA_DIR = ROOT / "sources/data/drcd-upstream"
MAX_Q, WIDTH, SEQ_LEN = 40, 150, 193


def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_upstream(split):
    raw = json.loads((DATA_DIR / f"DRCD_{split}.json").read_text(encoding="utf-8"))
    examples, paragraphs = [], []
    for article in raw["data"]:
        for paragraph in article["paragraphs"]:
            paragraphs.append({"id": paragraph["id"], "context": paragraph["context"]})
            for qa in paragraph["qas"]:
                # The primary upstream annotation; additional human references remain in answers.
                answer = qa["answers"][0]
                examples.append({
                    "id": qa["id"], "paragraph_id": paragraph["id"],
                    "question": qa["question"], "context": paragraph["context"],
                    "answer_text": answer["text"], "answer_start": answer["answer_start"],
                    "answer_end": answer["answer_start"] + len(answer["text"]) - 1,
                    "answers": qa["answers"],
                })
    return raw["version"], examples, paragraphs


def choose_examples(examples, count, used_contexts, tokenizer):
    selected = []
    for ex in examples:
        if ex["context"] in used_contexts:
            continue
        answer = ex["answer_text"]
        if not (1 <= len(answer) <= 10 and len(ex["question"]) <= 30):
            continue
        if ex["context"][ex["answer_start"]:ex["answer_end"] + 1] != answer:
            continue
        if len(tokenizer(ex["question"], add_special_tokens=False)["input_ids"]) > MAX_Q:
            continue
        selected.append(ex)
        used_contexts.add(ex["context"])
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError("Not enough eligible examples")
    return selected


@dataclass
class Prepared:
    example: dict
    question_ids: list[int]
    paragraph_ids: list[int]
    offsets: list[tuple[int, int]]
    answer_tokens: tuple[int, int] | None


def prepare(ex, tokenizer):
    q = tokenizer(ex["question"], add_special_tokens=False)
    p = tokenizer(ex["context"], add_special_tokens=False, return_offsets_mapping=True)
    answer_tokens = None
    if ex.get("answer_start") is not None and ex.get("answer_end") is not None:
        a = p.char_to_token(ex["answer_start"])
        b = p.char_to_token(ex["answer_end"])
        if a is None or b is None or a > b:
            raise ValueError(f"Unaligned annotated answer in {ex['id']}")
        if ex["context"][ex["answer_start"]:ex["answer_end"] + 1] != ex["answer_text"]:
            raise ValueError(f"Character annotation disagrees with text in {ex['id']}")
        answer_tokens = (a, b)
    return Prepared(ex, q["input_ids"][:MAX_Q], p["input_ids"], p["offset_mapping"], answer_tokens)


def valid_train_starts(length, answer_start, answer_end, width=WIDTH):
    """Inclusive integer interval; every sampled window contains the complete answer."""
    if not (0 <= answer_start <= answer_end < length):
        raise ValueError("Answer positions must lie inside the tokenized paragraph")
    low = max(0, answer_end - width + 1)
    high = min(answer_start, max(0, length - width))
    if low > high:
        raise ValueError("The answer is longer than the paragraph window")
    return low, high


def make_window(prepared, start, tokenizer, with_label=False):
    question = [tokenizer.cls_token_id] + prepared.question_ids + [tokenizer.sep_token_id]
    paragraph = prepared.paragraph_ids[start:start + WIDTH]
    ids = question + paragraph + [tokenizer.sep_token_id]
    types = [0] * len(question) + [1] * (len(paragraph) + 1)
    attention = [1] * len(ids)
    offsets = [None] * len(question) + prepared.offsets[start:start + WIDTH] + [None]
    context_mask = [False] * len(question) + [True] * len(paragraph) + [False]
    pad = SEQ_LEN - len(ids)
    if pad < 0:
        raise ValueError("Sequence exceeds the configured window budget")
    feature = {
        "input_ids": ids + [tokenizer.pad_token_id] * pad,
        "token_type_ids": types + [0] * pad,
        "attention_mask": attention + [0] * pad,
        "offsets": offsets + [None] * pad,
        "context_mask": context_mask + [False] * pad,
        "window_start": start, "example_id": prepared.example["id"],
    }
    if with_label:
        if prepared.answer_tokens is None:
            raise ValueError("Training requires annotated answer positions")
        a, b = prepared.answer_tokens
        local_a, local_b = len(question) + a - start, len(question) + b - start
        if not (0 <= local_a <= local_b < len(ids) and
                context_mask[local_a] and context_mask[local_b]):
            raise ValueError("Training window does not contain the full answer")
        feature.update(start_positions=local_a, end_positions=local_b)
    return feature


def training_window(prepared, tokenizer, rng):
    if prepared.answer_tokens is None:
        raise ValueError("Training requires annotated answer positions")
    low, high = valid_train_starts(len(prepared.paragraph_ids), *prepared.answer_tokens)
    return make_window(prepared, rng.randint(low, high), tokenizer, with_label=True)


def inference_windows(prepared, tokenizer, step=75):
    if not 1 <= step <= WIDTH:
        raise ValueError("Use a step from 1 through WIDTH to avoid uncovered gaps")
    return [make_window(prepared, start, tokenizer)
            for start in range(0, len(prepared.paragraph_ids), step)]


def collate(features, with_labels=False):
    keys = ["input_ids", "token_type_ids", "attention_mask"]
    if with_labels:
        keys += ["start_positions", "end_positions"]
    return {key: torch.tensor([f[key] for f in features], dtype=torch.long) for key in keys}


def best_span(features, start_logits, end_logits, context, max_answer_tokens=30):
    """Maximize the sum of raw logits over legal context spans in all windows."""
    if max_answer_tokens < 1:
        raise ValueError("max_answer_tokens must be positive")
    best = None
    for window_index, feature in enumerate(features):
        mask = feature["context_mask"]
        for i, allowed in enumerate(mask):
            if not allowed:
                continue
            for j in range(i, min(i + max_answer_tokens, len(mask))):
                if not mask[j]:
                    break
                score = float(start_logits[window_index, i] + end_logits[window_index, j])
                if best is None or score > best["score"]:
                    begin = feature["offsets"][i][0]
                    end = feature["offsets"][j][1]
                    best = {"answer": context[begin:end], "score": score,
                            "window": window_index, "start_token": i, "end_token": j,
                            "char_start": begin, "char_end_exclusive": end}
    if best is None:
        raise ValueError("No context token is available")
    return best


@torch.no_grad()
def evaluate_examples(model, prepared_examples, tokenizer, step=75, window_batch_size=8):
    was_training = model.training
    model.eval()
    rows = []
    try:
        for prepared in prepared_examples:
            features = inference_windows(prepared, tokenizer, step)
            starts, ends = [], []
            for i in range(0, len(features), window_batch_size):
                output = model(**collate(features[i:i + window_batch_size]))
                starts.append(output.start_logits.cpu())
                ends.append(output.end_logits.cpu())
            prediction = best_span(features, torch.cat(starts), torch.cat(ends),
                                   prepared.example["context"])
            rows.append({"id": prepared.example["id"], "question": prepared.example["question"],
                         "gold": prepared.example.get("answer_text"), **prediction,
                         "exact_match": (prediction["answer"] == prepared.example["answer_text"]
                                         if prepared.example.get("answer_text") is not None else None),
                         "windows": len(features)})
    finally:
        model.train(was_training)
    labeled = [r for r in rows if r["exact_match"] is not None]
    correct = sum(r["exact_match"] for r in labeled) if labeled else None
    return {"questions": len(rows), "labeled_questions": len(labeled), "correct": correct,
            "exact_match": correct / len(labeled) if labeled else None, "rows": rows}


def write_predictions(path, expected_ids, rows, historical_remove_commas=False):
    expected_ids = list(expected_ids)
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError("Expected IDs contain duplicates")
    mapping = {}
    for row in rows:
        if row["id"] in mapping:
            raise ValueError("Predictions contain duplicate IDs")
        mapping[row["id"]] = row["answer"]
    if set(mapping) != set(expected_ids):
        raise ValueError("Prediction IDs differ from the expected dataset IDs")
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["ID", "Answer"])
        for question_id in expected_ids:
            answer = mapping[question_id]
            if historical_remove_commas:
                answer = answer.replace(",", "")
            writer.writerow([question_id, answer])


def original_definitions(tokenizer):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {"torch": torch, "Dataset": Dataset, "tokenizer": tokenizer}
    for cell_index, name in [(17, "QA_Dataset"), (19, "evaluate")]:
        tree = ast.parse("".join(notebook["cells"][cell_index]["source"]))
        node = next(n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name)
        module = ast.Module(body=[node], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(NOTEBOOK) + f":cell{cell_index}", "exec"), namespace)
    return namespace["QA_Dataset"], namespace["evaluate"]


def audit_split(examples, paragraphs, tokenizer):
    tokens = tokenizer([p["context"] for p in paragraphs], add_special_tokens=False,
                       return_offsets_mapping=True)
    by_id = {p["id"]: i for i, p in enumerate(paragraphs)}
    counts = Counter()
    issues, boundary_examples, uncovered_examples = [], [], []
    answer_lengths = []
    qa_window_counts = Counter()
    for ex in examples:
        p = tokens[by_id[ex["paragraph_id"]]]
        a, b = p.char_to_token(ex["answer_start"]), p.char_to_token(ex["answer_end"])
        text_match = ex["context"][ex["answer_start"]:ex["answer_end"] + 1] == ex["answer_text"]
        counts["text_matches"] += text_match
        counts["text_mismatches"] += not text_match
        if a is None or b is None:
            counts["unmapped_boundaries"] += 1
            if len(issues) < 8:
                issues.append({"id": ex["id"], "kind": "unmapped_boundary"})
            continue
        counts["mapped"] += 1
        restored = ex["context"][p.offsets[a][0]:p.offsets[b][1]]
        counts["exact_token_boundary_text"] += restored == ex["answer_text"]
        counts["token_boundary_expands_answer"] += restored != ex["answer_text"]
        answer_lengths.append(b - a + 1)
        counts["answer_over_150_tokens"] += b - a + 1 > WIDTH
        counts["answer_over_30_tokens"] += b - a + 1 > 30
        if restored != ex["answer_text"] and len(boundary_examples) < 5:
            boundary_examples.append({"id": ex["id"], "question": ex["question"],
                                      "gold": ex["answer_text"], "whole_token_text": restored,
                                      "char_start_end": [ex["answer_start"], ex["answer_end"]],
                                      "token_start_end": [a, b]})
        for step in (150, 75):
            qa_window_counts[str(step)] += math.ceil(len(p) / step)
            covered = any(s <= a <= b < min(s + WIDTH, len(p))
                          for s in range(0, len(p), step))
            counts[f"covered_step_{step}"] += covered
            counts[f"uncovered_step_{step}"] += not covered
            if step == 75 and not covered and len(uncovered_examples) < 5:
                uncovered_examples.append({"id": ex["id"], "question": ex["question"],
                                           "answer": ex["answer_text"], "token_start_end": [a, b],
                                           "answer_tokens": b - a + 1, "paragraph_tokens": len(p)})
    question_tokens = tokenizer([e["question"] for e in examples], add_special_tokens=False)
    counts["question_over_40_tokens"] = sum(len(e) > MAX_Q for e in question_tokens.encodings)
    lengths = [len(p) for p in tokens.encodings]
    return {"questions": len(examples), "paragraphs": len(paragraphs),
            "unique_question_ids": len({e["id"] for e in examples}),
            "paragraph_tokens_min_max": [min(lengths), max(lengths)],
            "window_counts": {str(step): sum(math.ceil(n / step) for n in lengths) for step in (150, 75)},
            "windows_per_unique_paragraph_note": "window_counts counts each paragraph once; model inputs repeat it for every question",
            "per_question_window_counts": dict(qa_window_counts),
            "answer_tokens_min_max": [min(answer_lengths), max(answer_lengths)],
            "primary_annotation_counts": dict(counts), "issue_examples": issues,
            "token_boundary_examples": boundary_examples, "uncovered_at_step75_examples": uncovered_examples}


def toy_examples(tokenizer, original_dataset, original_evaluate):
    ex = {"id": "toy-1970", "question": "哪一年開始使用簡體中文？",
          "context": "新加坡在1970年代開始使用簡體中文。",
          "answer_text": "1970", "answer_start": 4, "answer_end": 7}
    prepared = prepare(ex, tokenizer)
    feature = make_window(prepared, 0, tokenizer, with_label=True)
    old_q = [{"id": 0, "paragraph_id": 0, "question_text": ex["question"],
              "answer_text": "1970", "answer_start": 4, "answer_end": 7}]
    old = original_dataset("train", old_q,
                           tokenizer([ex["question"]], add_special_tokens=False),
                           tokenizer([ex["context"]], add_special_tokens=False))[0]
    assert old[3:] == (feature["start_positions"], feature["end_positions"])
    assert old[0].tolist() == feature["input_ids"]
    encoded = tokenizer("我在 1970 年使用 ML 模型。", add_special_tokens=False, return_offsets_mapping=True)
    token_example = {"text": "我在 1970 年使用 ML 模型。", "tokens": encoded.tokens(),
                     "ids": encoded["input_ids"], "offsets": encoded["offset_mapping"],
                     "space_char_2_maps_to": encoded.char_to_token(2)}
    counter = {"id": "toy-span", "question": "哪", "context": "北京大學",
               "answer_text": "北京", "answer_start": 0, "answer_end": 1}
    cp = prepare(counter, tokenizer)
    cf = make_window(cp, 0, tokenizer)
    start = torch.full((1, SEQ_LEN), -20.0)
    end = torch.full((1, SEQ_LEN), -20.0)
    start[0, 3], start[0, 5], end[0, 4], end[0, 6] = 8, 9, 10, 8
    old_input = (torch.tensor([[cf["input_ids"]]]),)
    bad = original_evaluate(old_input, SimpleNamespace(start_logits=start, end_logits=end))
    fixed = best_span([cf], start, end, counter["context"])
    assert bad == "" and fixed["answer"] == "北京"
    outside_start, outside_end = start.clone(), end.clone()
    outside_start[0, 20] = outside_end[0, 20] = 100
    outside_bad = original_evaluate(old_input, SimpleNamespace(start_logits=outside_start, end_logits=outside_end))
    outside_fixed = best_span([cf], outside_start, outside_end, counter["context"])
    assert outside_bad == "[PAD]" and outside_fixed["answer"] == "北京"
    english = {"id": "toy-offset", "question": "何處？", "context": "New York",
               "answer_text": "New York", "answer_start": 0, "answer_end": 7}
    ep = prepare(english, tokenizer)
    ef = make_window(ep, 0, tokenizer)
    es, ee = torch.full((1, SEQ_LEN), -20.0), torch.full((1, SEQ_LEN), -20.0)
    pos = [i for i, yes in enumerate(ef["context_mask"]) if yes]
    es[0, pos[0]], ee[0, pos[-1]] = 10, 10
    old_english = original_evaluate((torch.tensor([[ef["input_ids"]]]),),
                                   SimpleNamespace(start_logits=es, end_logits=ee))
    fixed_english = best_span([ef], es, ee, english["context"])
    assert old_english == "[UNK][UNK]" and fixed_english["answer"] == "New York"
    coverage = {}
    for step in (150, 75):
        starts = list(range(0, 350, step))
        coverage[str(step)] = {"starts": starts, "windows": len(starts),
                              "answer_148_151_covered": any(s <= 148 and 151 < min(s + 150, 350) for s in starts)}
    assert not coverage["150"]["answer_148_151_covered"] and coverage["75"]["answer_148_151_covered"]
    low, high = valid_train_starts(350, 148, 151)
    center = max(0, min((148 + 151) // 2 - 75, 350 - 150))
    # Adding a constant leaves each window's softmax unchanged but changes a raw-score ranking.
    logits = torch.tensor([[1., 2.], [0., 1.]], dtype=torch.float64)
    shifted = logits.clone()
    shifted[1] += 10
    return {
        "tokenizer": token_example,
        "1970_mapping": {"character_range_inclusive": [4, 7], "paragraph_token_range": list(prepared.answer_tokens),
                         "question_tokens": len(prepared.question_ids),
                         "combined_start_end": [feature["start_positions"], feature["end_positions"]],
                         "sequence_length": len(feature["input_ids"]), "original_dataset_matches": True},
        "independent_argmax": {"original_start_end": [5, 4], "original_answer": bad, "legal": fixed},
        "context_restriction": {"original_answer": outside_bad, "legal": outside_fixed},
        "offset_recovery": {"tokens": tokenizer("New York", add_special_tokens=False).tokens(),
                            "original_answer": old_english, "offset_answer": fixed_english["answer"]},
        "window_boundary": coverage,
        "random_training_window": {"valid_start_min_max": [low, high], "valid_start_count": high - low + 1,
                                   "centered_start": center, "centered_answer_local": [148 - center, 151 - center],
                                   "possible_local_start_min_max": [148 - high, 148 - low]},
        "raw_score_shift": {"softmax_max_difference": float((logits.softmax(-1) - shifted.softmax(-1)).abs().max()),
                            "two_heads_raw_sum_before": (2 * logits.max(-1).values).tolist(),
                            "two_heads_raw_sum_after": (2 * shifted.max(-1).values).tolist()},
    }


def tiny_config(tokenizer):
    return BertConfig(vocab_size=tokenizer.vocab_size, hidden_size=32, num_hidden_layers=2,
                      num_attention_heads=4, intermediate_size=64, max_position_embeddings=SEQ_LEN,
                      type_vocab_size=2, pad_token_id=tokenizer.pad_token_id,
                      hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)


def loss_and_accumulation_checks(model, features):
    batch = collate(features[:3], with_labels=True)
    with torch.no_grad():
        output = model(**batch)
        manual = (F.cross_entropy(output.start_logits, batch["start_positions"]) +
                  F.cross_entropy(output.end_logits, batch["end_positions"])) / 2
    full, weighted, unweighted = [copy.deepcopy(model).double() for _ in range(3)]
    full(**batch).loss.backward()
    for begin, end in [(0, 2), (2, 3)]:
        part = {key: value[begin:end] for key, value in batch.items()}
        (weighted(**part).loss * ((end - begin) / 3)).backward()
        (unweighted(**part).loss / 2).backward()
    def gradient_difference(a, b):
        return max(float((pa.grad - pb.grad).abs().max()) for pa, pb in zip(a.parameters(), b.parameters()))
    exact_difference = gradient_difference(full, weighted)
    wrong_difference = gradient_difference(full, unweighted)
    assert torch.allclose(output.loss, manual)
    assert exact_difference < 1e-9 and wrong_difference > 1e-6
    p = torch.nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.SGD([p], lr=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda updates: max(0., 1. - updates / 4))
    used, after = [], []
    for _ in range(4):
        used.append(optimizer.param_groups[0]["lr"])
        p.grad = torch.tensor(1.0)
        optimizer.step()
        scheduler.step()
        after.append(optimizer.param_groups[0]["lr"])
    return {"batch": list(batch["input_ids"].shape),
            "start_logits": list(output.start_logits.shape), "end_logits": list(output.end_logits.shape),
            "hf_loss": float(output.loss), "manual_mean_of_two_ce": float(manual),
            "microbatch_sizes": [2, 1], "global_questions": 3,
            "weighted_gradient_max_difference": exact_difference,
            "unweighted_gradient_max_difference": wrong_difference,
            "linear_lr_used": used, "linear_lr_after_update": after,
            "official_26935_questions_batch16_updates": math.ceil(26935 / 16)}


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(2021)
    rng = random.Random(2021)
    tokenizer = BertTokenizerFast.from_pretrained(str(TOKENIZER_DIR), local_files_only=True)
    OUT.mkdir(parents=True, exist_ok=True)
    train_version, train_all, train_paragraphs = read_upstream("training")
    dev_version, dev_all, dev_paragraphs = read_upstream("dev")
    used = set()
    train_raw = choose_examples(train_all, 8, used, tokenizer)
    dev_raw = choose_examples(dev_all, 4, used, tokenizer)
    dump(OUT / "selected_examples.json", {"train": train_raw, "dev": dev_raw,
                                         "source": "https://github.com/DRCKnowledgeTeam/DRCD",
                                         "license": "CC BY-SA 3.0", "selection": "first eligible distinct paragraphs in file order"})
    train, dev = [prepare(e, tokenizer) for e in train_raw], [prepare(e, tokenizer) for e in dev_raw]
    source_audit = {
        "upstream_versions": {"training": train_version, "dev": dev_version},
        "training": audit_split(train_all, train_paragraphs, tokenizer),
        "dev": audit_split(dev_all, dev_paragraphs, tokenizer),
        "exact_context_overlap_between_splits": len({p["context"] for p in train_paragraphs} &
                                                    {p["context"] for p in dev_paragraphs}),
        "mini_train_ids": [e["id"] for e in train_raw], "mini_dev_ids": [e["id"] for e in dev_raw],
        "mini_context_overlap": len({e["context"] for e in train_raw} & {e["context"] for e in dev_raw}),
    }
    dump(OUT / "upstream_data_checks.json", source_audit)
    original_dataset, original_evaluate = original_definitions(tokenizer)
    toys = toy_examples(tokenizer, original_dataset, original_evaluate)
    config = tiny_config(tokenizer)
    model = BertForQuestionAnswering(config)
    fixed_features = [training_window(p, tokenizer, random.Random(12)) for p in train]
    numerics = loss_and_accumulation_checks(model, fixed_features)
    before = evaluate_examples(model, train, tokenizer)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    total_updates, batch_size = 120, 4
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda updates: max(0., 1. - updates / total_updates))
    model.train()
    history = []
    for update in range(total_updates):
        picked = rng.sample(train, batch_size)
        features = [training_window(p, tokenizer, rng) for p in picked]
        batch = collate(features, with_labels=True)
        output = model(**batch)
        optimizer.zero_grad(set_to_none=True)
        output.loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr_used = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        if update == 0 or (update + 1) % 20 == 0:
            row = {"update": update + 1, "loss": float(output.loss.detach()), "lr_used": lr_used,
                   "lr_after": optimizer.param_groups[0]["lr"], "gradient_norm_before_clip": float(grad_norm)}
            history.append(row)
            print(json.dumps(row), flush=True)
    after_train = evaluate_examples(model, train, tokenizer)
    after_dev = evaluate_examples(model, dev, tokenizer)
    mode_restored = model.training
    model.eval()
    probe = collate(fixed_features[:2])
    with torch.no_grad():
        expected = model(**probe)
    checkpoint = OUT / "tiny_bert_checkpoint"
    model.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    reloaded = BertForQuestionAnswering.from_pretrained(checkpoint, local_files_only=True).eval()
    loaded_tokenizer = BertTokenizerFast.from_pretrained(checkpoint, local_files_only=True)
    with torch.no_grad():
        actual = reloaded(**probe)
    reload_difference = float((expected.start_logits - actual.start_logits).abs().max())
    assert reload_difference == 0.0
    assert tokenizer("New York")["input_ids"] == loaded_tokenizer("New York")["input_ids"]
    unlabeled = [prepare({k: v for k, v in ex.items() if k not in
                          ("answer_text", "answer_start", "answer_end", "answers")}, tokenizer)
                 for ex in dev_raw]
    unlabeled_predictions = evaluate_examples(reloaded, unlabeled, tokenizer)
    assert unlabeled_predictions["labeled_questions"] == 0
    assert [r["answer"] for r in unlabeled_predictions["rows"]] == [r["answer"] for r in after_dev["rows"]]
    expected_ids = [p.example["id"] for p in dev]
    write_predictions(OUT / "mini_predictions.csv", expected_ids, list(reversed(after_dev["rows"])))
    with (OUT / "mini_predictions.csv").open(encoding="utf-8", newline="") as file:
        csv_rows = list(csv.DictReader(file))
    assert [r["ID"] for r in csv_rows] == expected_ids
    duplicate_rejected = missing_rejected = False
    try:
        write_predictions(OUT / "invalid.csv", expected_ids, after_dev["rows"] + after_dev["rows"][:1])
    except ValueError:
        duplicate_rejected = True
    try:
        write_predictions(OUT / "invalid.csv", expected_ids, after_dev["rows"][:-1])
    except ValueError:
        missing_rejected = True
    assert duplicate_rejected and missing_rejected
    write_predictions(OUT / "comma_preserved.csv", ["example"], [{"id": "example", "answer": "A,B"}])
    write_predictions(OUT / "comma_historical.csv", ["example"], [{"id": "example", "answer": "A,B"}],
                      historical_remove_commas=True)
    result = {
        "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                    "transformers": transformers.__version__, "device": str(next(model.parameters()).device),
                    "dtype": str(next(model.parameters()).dtype), "threads": torch.get_num_threads()},
        "sources": {"notebook": str(NOTEBOOK.relative_to(ROOT)).replace("\\", "/"),
                    "original_cells_executed": [17, 19], "tokenizer_directory": str(TOKENIZER_DIR.relative_to(ROOT)).replace("\\", "/"),
                    "data_audit": "experiments/output/bert-question-answering-workshop/upstream_data_checks.json"},
        "tokenizer_special_ids": {"pad": tokenizer.pad_token_id, "unk": tokenizer.unk_token_id,
                                  "cls": tokenizer.cls_token_id, "sep": tokenizer.sep_token_id},
        "toys": toys, "loss_and_accumulation": numerics,
        "tiny_training": {"initialization": "random; no pretrained model weights",
                          "train_questions": len(train), "dev_questions": len(dev),
                          "train_article_prefixes": sorted({e["id"].split("-")[0] for e in train_raw}),
                          "updates": total_updates, "batch_size": batch_size, "width": WIDTH, "step": 75,
                          "config": config.to_dict(), "parameters": sum(p.numel() for p in model.parameters()),
                          "history": history, "before_train": before, "after_train": after_train, "after_dev": after_dev,
                          "evaluation_restored_train_mode": mode_restored},
        "checkpoint": {"model_and_tokenizer_saved": True, "max_start_logits_reload_difference": reload_difference,
                       "unlabeled_inference_matches": True, "unlabeled_questions": len(unlabeled)},
        "csv": {"header": list(csv_rows[0]), "expected_id_order": expected_ids,
                "written_ids": [r["ID"] for r in csv_rows], "duplicate_rejected": duplicate_rejected,
                "missing_rejected": missing_rejected, "commas_default": "preserved by csv quoting",
                "historical_rule": "remove ASCII comma only when explicitly selected"},
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    dump(OUT / "checks.json", result)
    print(json.dumps({"result": str(OUT / "checks.json"), "parameters": result["tiny_training"]["parameters"],
                      "train_em": after_train["exact_match"], "dev_em": after_dev["exact_match"],
                      "seconds": result["elapsed_seconds"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
