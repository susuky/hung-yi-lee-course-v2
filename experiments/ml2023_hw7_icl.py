"""Real local causal-LM runs for the three controlled 2023 HW7 prompt comparisons."""
from pathlib import Path
import csv, gc, json, random, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from ml2023_hw7_mechanics import ROOT, DATA, save_json, official_prompt_audit

MODEL_DIR = ROOT / "sources/models/genai2024-hw2-qwen2.5-0.5b-instruct"
CONDITIONS = [
    {"id": "language_zh", "pair": "language", "language": "zh", "format": "fields", "shots": 2},
    {"id": "language_en", "pair": "language", "language": "en", "format": "fields", "shots": 2},
    {"id": "format_fields", "pair": "format", "language": "zh", "format": "fields", "shots": 2},
    {"id": "format_json", "pair": "format", "language": "zh", "format": "json", "shots": 2},
    {"id": "examples_0", "pair": "examples", "language": "zh", "format": "fields", "shots": 0},
    {"id": "examples_2", "pair": "examples", "language": "zh", "format": "fields", "shots": 2},
]

def build_prompt(pool, target, demos, condition):
    instruction = ("請只輸出最後一題的答案，照抄文章中的文字，不要解釋。"
                   if condition["language"] == "zh" else
                   "Answer only the last question using an exact span from its context. Do not explain.")
    chosen = demos[:condition["shots"]]
    examples = [{"文章": pool["paragraphs"][q["paragraph_id"]], "問題": q["question_text"],
                 "答案": q["answer_text"]} for q in chosen]
    final = {"文章": pool["paragraphs"][target["paragraph_id"]], "問題": target["question_text"]}
    if condition["format"] == "json":
        return instruction + "\n" + json.dumps(examples + [final], ensure_ascii=False) + "\n答案："
    lines = [instruction]
    for d in examples:
        lines += [f"文章：{d['文章']}", f"問題：{d['問題']}", f"答案：{d['答案']}"]
    lines += [f"文章：{final['文章']}", f"問題：{final['問題']}", "答案："]
    return "\n".join(lines)

def run(config, output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config.get("threads", 2))
    pool = json.loads((DATA / "hw7_in-context-learning-examples.json").read_text(encoding="utf-8"))
    byid = {q["id"]: q for q in pool["questions"]}
    # Exactly replay the official sampler once for all targets; preserve the chosen examples across pairs.
    audit = official_prompt_audit(seed=config["prompt_seed"], k=2, max_new_tokens=20)
    demo_ids = {r["id"]: r["demo_ids"] for r in audit["prompts"]}
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, local_files_only=True, dtype=torch.float32, attn_implementation="eager").eval()
    generation = GenerationConfig(
        do_sample=False, max_new_tokens=config["max_new_tokens"], repetition_penalty=1.0,
        bos_token_id=tok.bos_token_id, eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tok.pad_token_id)
    results = {"model": "Qwen/Qwen2.5-0.5B-Instruct", "local_model_path": MODEL_DIR.relative_to(ROOT).as_posix(),
               "dtype": "float32", "attention": "eager", "device": "cpu",
               "decoding": "greedy, repetition_penalty=1.0", "config": dict(config),
               "conditions": CONDITIONS, "rows": [],
               "pool_scope": "The official 16-question practice pool is a subset of the official training set."}
    for condition in CONDITIONS:
        for qid in config["target_ids"]:
            target = byid[qid]
            demos = [byid[x] for x in demo_ids[qid]]
            prompt = build_prompt(pool, target, demos, condition)
            rendered = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                                tokenize=False, add_generation_prompt=True)
            inputs = tok(rendered, add_special_tokens=False, return_tensors="pt")
            length = inputs["input_ids"].shape[-1]
            before = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(**inputs, generation_config=generation)
            new_ids = generated[0, length:]
            continuation = tok.decode(new_ids, skip_special_tokens=True)
            full = tok.decode(generated[0], skip_special_tokens=True)
            prediction = continuation.strip()
            row = {"condition": condition["id"], "pair": condition["pair"], "id": qid,
                   "demo_ids": demo_ids[qid][:condition["shots"]],
                   "question": target["question_text"], "gold": target["answer_text"],
                   "prompt": prompt, "rendered_chat": rendered,
                   "input_tokens": int(length), "new_token_ids": new_ids.tolist(),
                   "new_tokens": len(new_ids), "continuation": continuation,
                   "prediction": prediction, "exact_match": prediction == target["answer_text"],
                   "prediction_occurs_in_context": prediction != "" and
                       prediction in pool["paragraphs"][target["paragraph_id"]],
                   "official_cleaner_on_full_decode": full.split("答案:")[-1].split(" ")[0],
                   "ended_eos": int(new_ids[-1]) in model.generation_config.eos_token_id,
                   "seconds": time.perf_counter() - before}
            results["rows"].append(row)
            save_json(results, out / "icl-results.json")
            print(json.dumps({k: row[k] for k in
                              ("condition", "id", "input_tokens", "new_tokens", "prediction", "exact_match")},
                             ensure_ascii=False), flush=True)
    results["summary"] = {
        c["id"]: {"correct": sum(r["exact_match"] for r in results["rows"] if r["condition"] == c["id"]),
                  "questions": len(config["target_ids"]),
                  "mean_input_tokens": sum(r["input_tokens"] for r in results["rows"] if
                                           r["condition"] == c["id"]) / len(config["target_ids"])}
        for c in CONDITIONS}
    results["duplicate_baseline_predictions_equal"] = all(
        len({r["prediction"] for r in results["rows"] if r["id"] == qid and
             r["condition"] in ("language_zh", "format_fields", "examples_2")}) == 1
        for qid in config["target_ids"])
    save_json(results, out / "icl-results.json")
    with (out / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Condition", "ID", "GroundTruth", "Prediction", "ExactMatch"])
        for r in results["rows"]:
            writer.writerow([r["condition"], r["id"], r["gold"], r["prediction"], int(r["exact_match"])])
    del model
    gc.collect()
    return results
