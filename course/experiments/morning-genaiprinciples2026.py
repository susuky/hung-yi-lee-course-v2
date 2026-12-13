"""CPU companion for Lee's 2025 first lecture. Uses local pretrained weights.
Run from the project root with .qa/torch-env/Scripts/python.exe.
No model training, external inference, or messages are sent by this program.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

parser = argparse.ArgumentParser()
parser.add_argument("--base", default="sources/models/finetuning-workshop/smollm2-135m")
parser.add_argument("--instruct", default="sources/models/morning-genaiprinciples2026-smollm2-135m-instruct")
parser.add_argument("--output", default="experiments/output/morning-genaiprinciples2026")
args = parser.parse_args()
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
torch.manual_seed(11011)

def save(name, obj):
    (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def top_rows(logits, tok, k=10):
    probs = torch.softmax(logits.float(), dim=-1)
    values, indices = torch.topk(probs, k)
    return [{"id": i.item(), "text": tok.decode([i.item()]), "p": v.item()}
            for v, i in zip(values, indices)]

def raw_ids(tok, text):
    return tok.encode(text, add_special_tokens=False, return_tensors="pt")

def format_chat(tok, messages, prefill=False):
    kw = {"continue_final_message": True} if prefill else {"add_generation_prompt": True}
    ids = tok.apply_chat_template(messages, return_tensors="pt", **kw)
    rendered = tok.apply_chat_template(messages, tokenize=False, **kw)
    return ids, rendered

@torch.inference_mode()
def next_distribution(model, tok, prompt):
    ids = raw_ids(tok, prompt)
    logits = model(ids, use_cache=False).logits
    candidates = []
    for answer in ["2", "10"]:
        answer_ids = tok.encode(answer, add_special_tokens=False)
        running = ids.clone()
        steps = []
        total_logp = 0.0
        for token_id in answer_ids:
            scores = model(running, use_cache=False).logits[0, -1].float()
            logp = torch.log_softmax(scores, -1)[token_id].item()
            total_logp += logp
            steps.append({"id": token_id, "text": tok.decode([token_id]), "p": math.exp(logp)})
            running = torch.cat([running, torch.tensor([[token_id]])], dim=1)
        candidates.append({"answer": answer, "ids": answer_ids, "steps": steps,
                           "sequence_probability": math.exp(total_logp), "negative_log_likelihood": -total_logp})
    return {"prompt": prompt, "input_ids": ids[0].tolist(), "logits_shape": list(logits.shape),
            "top10": top_rows(logits[0, -1], tok), "candidate_paths": candidates}

@torch.inference_mode()
def generate_case(model, tok, label, prompt=None, messages=None, prefill=False, max_new=40):
    ids, rendered = (raw_ids(tok, prompt), prompt) if messages is None else format_chat(tok, messages, prefill)
    start = time.perf_counter()
    output = model.generate(ids, attention_mask=torch.ones_like(ids),
                            max_new_tokens=max_new, do_sample=False, use_cache=False,
                            pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
    new = output[0, ids.shape[1]:].tolist()
    return {"label": label, "messages": messages, "rendered_input": rendered,
            "input_ids": ids[0].tolist(), "input_tokens": ids.shape[1],
            "output_ids": output[0].tolist(), "new_ids": new, "new_tokens": len(new),
            "response": tok.decode(new, skip_special_tokens=True),
            "response_with_markers": tok.decode(new, skip_special_tokens=False),
            "max_new_tokens": max_new, "stop_reason": "eos" if new and new[-1] == tok.eos_token_id else "max_new_tokens",
            "seconds": time.perf_counter() - start}

@torch.inference_mode()
def manual_trace(model, tok, ids, max_new=24, top_k=1, seed=11011):
    initial = ids.clone()
    rng = torch.Generator().manual_seed(seed)
    rows = []
    for step in range(max_new):
        logits = model(ids, use_cache=False).logits[0, -1].float()
        probs = torch.softmax(logits, -1)
        if top_k == 1:
            token_id = int(torch.argmax(probs))
            selection_p = 1.0
        else:
            values, indices = torch.topk(probs, top_k)
            chosen = int(torch.multinomial(values, 1, generator=rng))
            token_id = int(indices[chosen])
            selection_p = float(values[chosen] / values.sum())
        rows.append({"step": step + 1, "input_tokens": ids.shape[1], "input_ids": ids[0].tolist(),
                     "selected_id": token_id, "selected_text": tok.decode([token_id]),
                     "model_probability": float(probs[token_id]), "selection_probability": selection_p,
                     "top5": top_rows(logits, tok, 5), "recomputed_full_prefix": True})
        ids = torch.cat([ids, torch.tensor([[token_id]])], 1)
        if token_id == tok.eos_token_id:
            break
    new = ids[0, initial.shape[1]:].tolist()
    return {"seed": seed, "top_k": top_k, "initial_ids": initial[0].tolist(), "steps": rows,
            "new_ids": new, "text": tok.decode(new, skip_special_tokens=True),
            "stop_reason": "eos" if new and new[-1] == tok.eos_token_id else "max_new_tokens"}

def toy_mechanics():
    logits = torch.tensor([2., 1., 0., -1.], dtype=torch.float64, requires_grad=True)
    probs = torch.softmax(logits, -1)
    loss = -torch.log(probs[0])
    loss.backward()
    updated = logits.detach() - 0.5 * logits.grad
    temps = []
    for temperature in [0.5, 1., 2.]:
        p = torch.softmax(logits.detach() / temperature, -1)
        # Keep the smallest descending prefix whose cumulative mass reaches 0.8.
        order = torch.argsort(p, descending=True)
        n = int(torch.searchsorted(torch.cumsum(p[order], 0), torch.tensor(0.8)).item()) + 1
        keep = order[:n]
        nucleus = torch.zeros_like(p)
        nucleus[keep] = p[keep] / p[keep].sum()
        temps.append({"temperature": temperature, "p": p.tolist(), "top_p": 0.8,
                      "kept_ids": keep.tolist(), "renormalized": nucleus.tolist()})
    top3 = probs.detach()[:3]
    return {"source": "Author-chosen four logits for hand calculation; not pretrained-model output.",
            "logits": logits.detach().tolist(), "p": probs.detach().tolist(),
            "target": 0, "loss": loss.item(), "gradient": logits.grad.tolist(),
            "step_size": 0.5, "updated_logits": updated.tolist(),
            "updated_p": torch.softmax(updated, -1).tolist(),
            "top_k_3_mass": top3.sum().item(), "top_k_3_p": (top3 / top3.sum()).tolist(),
            "temperature_and_top_p": temps,
            "units": {"image_pixels_1024_square": 1024 * 1024, "image_tokens_16_square_patches": (1024 // 16) ** 2,
                      "audio_samples_22000_hz_60_sec": 22000 * 60, "audio_frames_20_ms_60_sec": int(60 / 0.02)}}

results = {"environment": {"torch": torch.__version__, "transformers": transformers.__version__,
                          "device": "cpu", "dtype": "float32", "threads": 2, "seed": 11011},
           "models": {}, "tokenization": [], "distributions": {}, "generations": {}}
started = time.perf_counter()
for kind, path in [("base", args.base), ("instruct", args.instruct)]:
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.float32).eval()
    results["models"][kind] = {"path": path, "parameters": sum(p.numel() for p in model.parameters()),
                               "tokenizer_vocab_size": tok.vocab_size, "len_tokenizer": len(tok),
                               "model_vocab_size": model.config.vocab_size,
                               "eos_id": tok.eos_token_id, "chat_template": tok.chat_template}
    results["distributions"][kind] = [next_distribution(model, tok, p) for p in
        ["1+1=", "In binary, 1+1=", "在二進位中，1+1=", "The capital of France is"]]
    cases = [generate_case(model, tok, "raw-who", prompt="Who are you?")]
    if kind == "instruct":
        for text in ["hi", "Hi", "HI", "good morning", "i am good", "i amgood", "大家好", "🙂"]:
            ids = tok.encode(text, add_special_tokens=False)
            pieces = [tok.decode([i]) for i in ids]
            results["tokenization"].append({"text": text, "ids": ids, "pieces_decoded_separately": pieces,
                "vocab_spellings": tok.convert_ids_to_tokens(ids), "decoded_together": tok.decode(ids),
                "separate_pieces_reencoded": tok.encode("".join(pieces), add_special_tokens=False)})
        user = [{"role": "user", "content": "Who are you?"}]
        cases += [
            generate_case(model, tok, "invented-template", prompt="User: Who are you?\nAssistant:"),
            generate_case(model, tok, "official-template", messages=user),
            generate_case(model, tok, "system-name", messages=[
                {"role": "system", "content": "Your name is Cedar. Answer in one short sentence."}, *user]),
            generate_case(model, tok, "date-absent", messages=[
                {"role": "user", "content": "What is today's date? Answer using YYYY-MM-DD only."}]),
            generate_case(model, tok, "date-supplied", messages=[
                {"role": "system", "content": "Today's date is 2030-05-17. Answer using YYYY-MM-DD only."},
                {"role": "user", "content": "What is today's date?"}]),
            generate_case(model, tok, "history-absent", messages=[
                {"role": "user", "content": "What is my order number? Answer with the number only."}]),
            generate_case(model, tok, "history-supplied", messages=[
                {"role": "user", "content": "My order number is 731."},
                {"role": "assistant", "content": "Your order number is 731."},
                {"role": "user", "content": "What is my order number? Answer with the number only."}]),
            generate_case(model, tok, "assistant-prefill", prefill=True, messages=[
                {"role": "user", "content": "List three fruits."},
                {"role": "assistant", "content": "1. apple\n2."}])
        ]
        trace_ids, rendered = format_chat(tok, [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}])
        greedy = manual_trace(model, tok, trace_ids)
        builtin = generate_case(model, tok, "same-greedy-generate", messages=[
            {"role": "user", "content": "What is the capital of France? Answer in one sentence."}], max_new=24)
        save("greedy-trace.json", {"rendered_input": rendered, **greedy,
             "generate_new_ids": builtin["new_ids"], "same_new_ids": greedy["new_ids"] == builtin["new_ids"]})
        cases.append(builtin)
        sampled = [manual_trace(model, tok, trace_ids, top_k=3, seed=s) for s in [11011, 11012, 11013]]
        save("sampled-traces.json", {"rendered_input": rendered, "runs": sampled})
        pipe = pipeline("text-generation", model=model, tokenizer=tok, device=-1)
        pipe_output = pipe(user, do_sample=False, max_new_tokens=40, use_cache=False,
                           pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
        results["pipeline"] = {"messages": user, "output": pipe_output,
            "same_response_as_explicit": pipe_output[0]["generated_text"][-1]["content"] == cases[2]["response"]}
        pair = [
            {"role": "user", "content": "List three fruits."},
            {"role": "assistant", "content": "1. apple\n2."}]
        results["prefill_formats"] = {
            "closed_message": tok.apply_chat_template(pair, tokenize=False, add_generation_prompt=False),
            "continued_message": tok.apply_chat_template(pair, tokenize=False, continue_final_message=True)}
        del pipe
    results["generations"][kind] = cases
    save("results.json", results)
    print(kind, "done", [(c["label"], c["new_tokens"], c["stop_reason"]) for c in cases], flush=True)
    del model
results["elapsed_seconds"] = time.perf_counter() - started
save("mechanics.json", toy_mechanics())
save("results.json", results)
print("finished", args.output, results["elapsed_seconds"], flush=True)
