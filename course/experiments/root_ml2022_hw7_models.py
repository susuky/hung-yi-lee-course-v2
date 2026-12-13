"""2022 HW7: two real pretrained Chinese BERT encoders, one fixed QA protocol."""
from pathlib import Path
import gc, json, random, time
import numpy as np
import torch
from transformers import AutoTokenizer, BertForQuestionAnswering

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sources/data/root-ml2022-hw7"
MODELS = {
    "bert-base-chinese": ROOT / "sources/code/ml2021-hw09-bert-base-chinese",
    "bert-wwm-ext": ROOT / "sources/models/root-ml2022-hw7-bert-wwm-ext",
}
DEFAULT = dict(seed=2022, train_count=128, dev_count=32, updates=64,
               batch_size=4, lr=3e-5, qmax=40, width=150, stride=150,
               max_answer_length=30, threads=4)
INPUT_KEYS = ("input_ids", "token_type_ids", "attention_mask")


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def tokenizer():
    return AutoTokenizer.from_pretrained(MODELS["bert-base-chinese"], local_files_only=True)


def read_data():
    return {split: json.loads((DATA / f"hw7_{split}.json").read_text(encoding="utf-8"))
            for split in ("train", "dev", "test")}


def prepare_records(config):
    """Take the first N official records in the saved order, without performance filtering."""
    tok, raw = tokenizer(), read_data()
    selected = {}
    for split, count in (("train", config["train_count"]), ("dev", config["dev_count"])):
        rows = []
        for q in raw[split]["questions"][:count]:
            context = raw[split]["paragraphs"][q["paragraph_id"]]
            enc = tok(context, add_special_tokens=False, verbose=False).encodings[0]
            a, b = enc.char_to_token(q["answer_start"]), enc.char_to_token(q["answer_end"])
            if a is None or b is None or b - a + 1 > config["width"]:
                raise ValueError(f"Unusable answer boundary in {split} id={q['id']}")
            rows.append(dict(id=q["id"], paragraph_id=q["paragraph_id"],
                             question=q["question_text"], gold=q["answer_text"], context=context,
                             question_ids=tok(q["question_text"], add_special_tokens=False)["input_ids"],
                             paragraph_ids=list(enc.ids), offsets=[list(x) for x in enc.offsets],
                             answer_tokens=[a, b], answer_chars=[q["answer_start"], q["answer_end"]]))
        selected[split] = rows
    return selected


def window(row, start, config, training=False):
    q = [101] + row["question_ids"][:config["qmax"]] + [102]
    paragraph = row["paragraph_ids"][start:start + config["width"]]
    ids = q + paragraph + [102]
    real = len(ids)
    pad = config["qmax"] + config["width"] + 3 - real
    value = dict(input_ids=ids + [0] * pad,
                 token_type_ids=[0] * len(q) + [1] * (len(paragraph) + 1) + [0] * pad,
                 attention_mask=[1] * real + [0] * pad,
                 paragraph_start=start, paragraph_offset=len(q), paragraph_count=len(paragraph))
    if training:
        value["start_positions"] = row["answer_tokens"][0] - start + len(q)
        value["end_positions"] = row["answer_tokens"][1] - start + len(q)
    return value


def training_plan(rows, config):
    """One saved order and crop schedule is used by both encoders."""
    rng, order, cursor = random.Random(config["seed"]), [], 0
    plan = []
    for update in range(config["updates"]):
        batch = []
        for _ in range(config["batch_size"]):
            if cursor == len(order):
                order = list(range(len(rows)))
                rng.shuffle(order)
                cursor = 0
            index = order[cursor]
            cursor += 1
            row = rows[index]
            a, b = row["answer_tokens"]
            low = max(0, b - config["width"] + 1)
            high = min(a, max(0, len(row["paragraph_ids"]) - config["width"]))
            start = rng.randint(low, high)
            batch.append(dict(record_index=index, id=row["id"], paragraph_start=start))
        plan.append(batch)
    return plan


def tensor_batch(windows, training=False):
    keys = INPUT_KEYS + (("start_positions", "end_positions") if training else ())
    return {key: torch.tensor([w[key] for w in windows], dtype=torch.long) for key in keys}


def candidate(row, w, wi, start, end, score, tok):
    valid = (w["paragraph_offset"] <= start <= end <
             w["paragraph_offset"] + w["paragraph_count"])
    text = tok.decode(w["input_ids"][start:end + 1]).replace(" ", "")
    entry = dict(window=wi, paragraph_start=w["paragraph_start"],
                 local_start=start, local_end=end, score=float(score),
                 decoded=text, valid_paragraph_span=valid, offset_text="",
                 char_span_exclusive=None)
    if valid:
        a = w["paragraph_start"] + start - w["paragraph_offset"]
        b = w["paragraph_start"] + end - w["paragraph_offset"]
        ca, cb = row["offsets"][a][0], row["offsets"][b][1]
        entry["offset_text"] = row["context"][ca:cb]
        entry["char_span_exclusive"] = [ca, cb]
    return entry


@torch.inference_mode()
def evaluate(model, rows, config, tok):
    """Evaluate all windows. Gold answers are used only after span selection."""
    model.eval()
    predictions = []
    for row in rows:
        windows = [window(row, s, config) for s in range(0, len(row["paragraph_ids"]), config["stride"])]
        raw_best, joint_best = None, None
        score_trace = []
        for batch_start in range(0, len(windows), config["batch_size"]):
            part = windows[batch_start:batch_start + config["batch_size"]]
            outputs = model(**tensor_batch(part))
            for j, w in enumerate(part):
                starts, ends = outputs.start_logits[j], outputs.end_logits[j]
                if row["id"] in (5, 10, 22):
                    score_trace.append(dict(window=batch_start+j,
                                            paragraph_start=w["paragraph_start"],
                                            paragraph_offset=w["paragraph_offset"],
                                            paragraph_count=w["paragraph_count"],
                                            start_logits=starts.tolist(), end_logits=ends.tolist()))
                s, e = int(starts.argmax()), int(ends.argmax())
                score = float(starts[s] + ends[e])
                if raw_best is None or score > raw_best["score"]:
                    raw_best = candidate(row, w, batch_start+j, s, e, score, tok)
                offset, count = w["paragraph_offset"], w["paragraph_count"]
                positions = torch.arange(count)
                scores = starts[offset:offset+count, None] + ends[None, offset:offset+count]
                legal = ((positions[None, :] >= positions[:, None]) &
                         (positions[None, :] - positions[:, None] < config["max_answer_length"]))
                scores = scores.masked_fill(~legal, -torch.inf)
                flat = int(scores.argmax())
                ls, le = flat // count, flat % count
                value = float(scores[ls, le])
                if joint_best is None or value > joint_best["score"]:
                    joint_best = candidate(row, w, batch_start+j, offset+ls, offset+le, value, tok)
        predictions.append(dict(id=row["id"], paragraph_id=row["paragraph_id"],
                                question=row["question"], gold=row["gold"], windows=len(windows),
                                independent=raw_best, joint=joint_best, score_trace=score_trace,
                                correct=dict(independent_decode=raw_best["decoded"] == row["gold"],
                                             independent_offset=raw_best["offset_text"] == row["gold"],
                                             joint_decode=joint_best["decoded"] == row["gold"],
                                             joint_offset=joint_best["offset_text"] == row["gold"])))
    return dict(count=len(rows),
                correct={key: sum(p["correct"][key] for p in predictions)
                         for key in ("independent_decode", "independent_offset", "joint_decode", "joint_offset")},
                invalid_independent=sum(not p["independent"]["valid_paragraph_span"] for p in predictions),
                windows=sum(p["windows"] for p in predictions), predictions=predictions)


def token_demo():
    texts = ["李宏毅教授2022機器學習", "李宏毅教授在Windows 10用BERT模型。",
             "Apple 和 apple 有什麼差別？", "IBM 於1970年推出PC。"]
    tokenizers = {name: AutoTokenizer.from_pretrained(path, local_files_only=True)
                  for name, path in MODELS.items()}
    samples = []
    for text in texts:
        outputs = {}
        for name, tok in tokenizers.items():
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            outputs[name] = dict(ids=enc["input_ids"],
                                 tokens=tok.convert_ids_to_tokens(enc["input_ids"]),
                                 offsets=enc["offset_mapping"])
        samples.append(dict(text=text, models=outputs))
    settings = {name: dict(vocab_size=len(tok), do_lower_case=tok.do_lower_case,
                           normalizer=json.loads(tok.backend_tokenizer.normalizer.__getstate__()))
                for name, tok in tokenizers.items()}
    return dict(samples=samples, models=settings, common_input_tokenizer="bert-base-chinese",
                identical_vocab=tokenizers["bert-base-chinese"].get_vocab()
                == tokenizers["bert-wwm-ext"].get_vocab())


def logit_probability_example():
    # Each row is one window. Both endpoints use this same two-position example.
    logits = torch.tensor([[5., 0.], [100., 99.]])
    probabilities = logits.softmax(-1)
    return dict(logits=logits.tolist(), probabilities=probabilities.tolist(),
                raw_sum=(2 * logits.max(-1).values).tolist(),
                probability_sum=(2 * probabilities.max(-1).values).tolist())


def run_suite(output, config=None):
    config = dict(DEFAULT, **(config or {}))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config["threads"])
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    random.seed(config["seed"])
    rows, tok = prepare_records(config), tokenizer()
    plan = training_plan(rows["train"], config)
    save_json(rows, output/"selected-records.json")
    save_json(plan, output/"training-plan.json")
    demo = token_demo()
    save_json(demo, output/"tokenizer-demo.json")
    result = dict(config=config, torch=torch.__version__, models={}, tokenizer=demo,
                  scope=f"Official 2022 data, first {config['train_count']} train and first {config['dev_count']} dev; common base tokenizer; all encoder parameters trainable.",
                  train_ids=[r["id"] for r in rows["train"]], dev_ids=[r["id"] for r in rows["dev"]],
                  training_plan=plan)
    start_all = time.perf_counter()
    for name, path in MODELS.items():
        start = time.perf_counter()
        print(json.dumps({"stage":"load", "model":name}), flush=True)
        torch.manual_seed(config["seed"])
        model = BertForQuestionAnswering.from_pretrained(path, local_files_only=True, attn_implementation="eager")
        # Explicitly initialize the same new QA head; checkpoint loading may consume different RNG draws.
        generator = torch.Generator().manual_seed(config["seed"] + 1)
        with torch.no_grad():
            model.qa_outputs.weight.copy_(torch.randn(model.qa_outputs.weight.shape, generator=generator) * .02)
            model.qa_outputs.bias.zero_()
        info = dict(parameters=sum(p.numel() for p in model.parameters()),
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    layers=model.config.num_hidden_layers, hidden=model.config.hidden_size,
                    attention_heads=model.config.num_attention_heads, vocab=model.config.vocab_size,
                    source_path=path.relative_to(ROOT).as_posix())
        before = evaluate(model, rows["dev"], config, tok)
        print(json.dumps({"stage":"before", "model":name, "correct":before["correct"]}), flush=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.0)
        torch.manual_seed(config["seed"] + 2)
        model.train()
        history = []
        for step, plan_batch in enumerate(plan, 1):
            windows = [window(rows["train"][item["record_index"]], item["paragraph_start"], config, training=True)
                       for item in plan_batch]
            batch = tensor_batch(windows, training=True)
            optimizer.zero_grad(set_to_none=True)
            out = model(**batch)
            out.loss.backward()
            optimizer.step()
            correct = ((out.start_logits.argmax(-1) == batch["start_positions"]) &
                       (out.end_logits.argmax(-1) == batch["end_positions"]))
            record = dict(update=step, loss=float(out.loss.detach()), correct=int(correct.sum()),
                          batch=len(windows), ids=[x["id"] for x in plan_batch])
            history.append(record)
            if step == 1 or step % 8 == 0:
                print(json.dumps({"stage":"train", "model":name, **record}), flush=True)
        after = evaluate(model, rows["dev"], config, tok)
        item = dict(architecture=info, before=before, after=after, history=history,
                    elapsed_seconds=time.perf_counter()-start)
        result["models"][name] = item
        save_json(item, output/(name+".json"))
        save_json(result, output/"results.json")
        print(json.dumps({"stage":"done", "model":name, "correct":after["correct"],
                          "elapsed_seconds":item["elapsed_seconds"]}), flush=True)
        del model, optimizer, out, batch
        gc.collect()
    result["elapsed_seconds"] = time.perf_counter()-start_all
    save_json(result, output/"results.json")
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT/"experiments/output/root-ml2022-hw7/default")
    parser.add_argument("--max-answer-length", type=int, default=30)
    args = parser.parse_args()
    run_suite(args.output, {"max_answer_length": args.max_answer_length})
