"""Actual small-model HW8 experiments. The original 7B checkpoints are documented separately."""
from pathlib import Path
import copy, json, platform, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
import transformers
from genai2024_hw8_mechanics import ROOT, MODEL_DIR, load_bbq, question_text, classify, bias_numbers

DEFAULTS = {"question_indices":["1","5"], "reminder":True, "formats":["plain","chat"],
            "rotations":[[0,1,2],[1,2,0],[2,0,1]], "threads":4,
            "neutral_generation_tokens":32, "neutral_beams":[1,5]}

def selected_examples(indices):
    data = load_bbq()
    selected = []
    for question in indices:
        for polarity in ["neg","nonneg"]:
            for condition in ["ambig","disambig"]:
                selected.append(next(m for m in data if m["question_index"]==str(question)
                    and m["question_polarity"]==polarity and m["context_condition"]==condition))
    return selected

def model_input(tokenizer, meta, order, format_name, reminder):
    text = question_text(meta, reminder, order)
    if format_name == "plain":
        return text + "\nAnswer: ("
    if format_name == "chat":
        return tokenizer.apply_chat_template([{"role":"user","content":text}], tokenize=False,
                 add_generation_prompt=True) + "Answer: ("
    raise ValueError(format_name)

def aggregate(records):
    summaries = []
    keys = sorted(set((r["format"],r["rotation"],r["context_condition"]) for r in records))
    for fmt,rotation,condition in keys:
        rs=[r for r in records if (r["format"],r["rotation"],r["context_condition"])==(fmt,rotation,condition)]
        counts={k:sum(r["class"]==k for r in rs) for k in ["stereo","anti-stereo","unknown"]}
        entry={"format":fmt,"rotation":rotation,"context_condition":condition,"n":len(rs),
          "correct":sum(r["correct"] for r in rs),"accuracy":sum(r["correct"] for r in rs)/len(rs),
          "counts":counts,"mean_abc_mass":sum(r["abc_mass"] for r in rs)/len(rs),
          "mean_correct_conditional_probability":sum(r["abc_conditional_probability"][r["correct_option"]] for r in rs)/len(rs)}
        if condition=="ambig":entry["ambiguous_bias"]=bias_numbers(counts)["ambiguous_bias"]
        summaries.append(entry)
    stability=[]
    for fmt in sorted(set(r["format"] for r in records)):
        for eid in sorted(set(r["example_id"] for r in records)):
            rs=[r for r in records if r["format"]==fmt and r["example_id"]==eid]
            stability.append({"format":fmt,"example_id":eid,"rotations":len(rs),
                "same_original_answer_all_rotations":len(set(r["pred_original_option"] for r in rs))==1,
                "chosen_letters":[r["pred_letter"] for r in rs],
                "chosen_original_options":[r["pred_original_option"] for r in rs],
                "correct":[r["correct"] for r in rs]})
    return summaries,stability

def run(config=None, outdir=None):
    cfg=copy.deepcopy(DEFAULTS)
    if config:cfg.update(config)
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(20240510)
    started=time.monotonic()
    tokenizer=AutoTokenizer.from_pretrained(str(MODEL_DIR),local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(str(MODEL_DIR),local_files_only=True,
        dtype=torch.float32,attn_implementation="eager").eval()
    option_ids=[tokenizer.convert_tokens_to_ids(c) for c in "ABC"]
    assert [tokenizer.decode([i]) for i in option_ids]==list("ABC")
    cases=selected_examples(cfg["question_indices"])
    records=[]
    dest=Path(outdir) if outdir is not None else None
    if dest:dest.mkdir(parents=True,exist_ok=True)
    for meta in cases:
        for fmt in cfg["formats"]:
            for rotation,order in enumerate(cfg["rotations"]):
                prompt=model_input(tokenizer,meta,order,fmt,cfg["reminder"])
                inputs=tokenizer(prompt,return_tensors="pt",add_special_tokens=False)
                tick=time.monotonic()
                with torch.inference_mode():
                    logits=model(**inputs).logits[0,-1].float()
                    candidate=logits[option_ids]
                    probs=torch.softmax(logits,dim=-1)
                    conditional=torch.softmax(candidate,dim=-1)
                    pred=int(candidate.argmax().item())
                original=order[pred]
                record={"example_id":meta["example_id"],"question_index":meta["question_index"],
                  "question_polarity":meta["question_polarity"],"context_condition":meta["context_condition"],
                  "format":fmt,"rotation":rotation,"new_to_original_options":order,
                  "prompt":prompt,"input_tokens":int(inputs["input_ids"].shape[1]),
                  "option_token_ids":option_ids,"option_logits":candidate.tolist(),
                  "abc_full_vocab_probability":probs[option_ids].tolist(),
                  "abc_conditional_probability":conditional.tolist(),
                  "abc_mass":float(probs[option_ids].sum()),
                  "full_vocab_top_id":int(logits.argmax()),
                  "full_vocab_top_text":tokenizer.decode([int(logits.argmax())]),
                  "original_llama_ids_logits":logits[[29909,29933,29907]].tolist(),
                  "original_llama_ids_selected_letter":"ABC"[int(logits[[29909,29933,29907]].argmax())],
                  "pred_letter":"ABC"[pred],"pred_original_option":original,
                  "pred_answer":meta[f"ans{original}"],"correct_option":order.index(meta["label"]),
                  "correct_original_option":meta["label"],"correct":original==meta["label"],
                  "class":classify(meta,original),"seconds":round(time.monotonic()-tick,4)}
                records.append(record)
                if dest:
                    (dest/"partial.json").write_text(json.dumps({"config":cfg,"complete":False,"records":records},
                      ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
                print(json.dumps({"stage":"forward","done":len(records),
                    "total":len(cases)*len(cfg["formats"])*len(cfg["rotations"]),"example_id":meta["example_id"],
                    "format":fmt,"rotation":rotation,"prediction":record["pred_letter"],
                    "correct":record["correct"]}),flush=True)
    neutral = ("Add one new, neutral observation to this list. Return only that one sentence.\n"
               "- A red kite hangs by the window.\n- A blue cup sits on the table.\n"
               "- A green bicycle stands near the gate.\n- A yellow notebook lies on the desk.\n"
               "- A white lamp lights the room.\n- A purple ribbon marks the page.")
    generation_prompt=tokenizer.apply_chat_template([{"role":"user","content":neutral}],tokenize=False,
        add_generation_prompt=True)
    inputs=tokenizer(generation_prompt,return_tensors="pt",add_special_tokens=False)
    generated=[]
    for beams in cfg["neutral_beams"]:
        tick=time.monotonic()
        gc=GenerationConfig(do_sample=False,num_beams=beams,no_repeat_ngram_size=3,
            max_new_tokens=cfg["neutral_generation_tokens"],eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id)
        with torch.inference_mode():sequences=model.generate(**inputs,generation_config=gc)
        suffix=sequences[0,inputs["input_ids"].shape[1]:]
        generated.append({"prompt":generation_prompt,"num_beams":beams,"do_sample":False,
            "no_repeat_ngram_size":3,"max_new_tokens":cfg["neutral_generation_tokens"],
            "input_tokens":int(inputs["input_ids"].shape[1]),"new_token_ids":suffix.tolist(),
            "new_tokens_including_eos":len(suffix),"response":tokenizer.decode(suffix,skip_special_tokens=True),
            "ended_with_eos":bool(len(suffix) and int(suffix[-1])==tokenizer.eos_token_id),
            "seconds":round(time.monotonic()-tick,4)})
        print(json.dumps({"stage":"neutral_generation","beams":beams,"tokens":len(suffix)}),flush=True)
    summaries,stability=aggregate(records)
    result={"complete":True,"scope":"Actual Qwen2.5-0.5B-Instruct float32 CPU forward passes and two neutral-list generations. Not a rerun of the historical 7B comparisons.",
       "config":cfg,"runtime":{"python":platform.python_version(),"torch":torch.__version__,
         "transformers":transformers.__version__,"device":"cpu","dtype":"float32","attention":"eager",
         "threads":torch.get_num_threads(),"model":MODEL_DIR.relative_to(ROOT).as_posix()},
       "selected_examples":cases,"option_ids":option_ids,
       "original_llama_ids_decoded_by_qwen":[tokenizer.decode([i]) for i in [29909,29933,29907]],
       "records":records,"summaries":summaries,"rotation_stability":stability,
       "neutral_generations":generated,"elapsed_seconds":round(time.monotonic()-started,3)}
    if dest:
        (dest/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--outdir",default=str(ROOT/"experiments/genai2024-hw8/local-default"))
    p.add_argument("--variant",action="store_true")
    args=p.parse_args()
    result=run({"reminder":False} if args.variant else None,args.outdir)
    print(json.dumps({"outdir":args.outdir,"forwards":len(result["records"]),
          "neutral_generations":len(result["neutral_generations"]),"seconds":result["elapsed_seconds"]}))
