"""HW7: official data, token masks, a small real LoRA SFT run and DPO run.

Run from the project root:
  .qa/torch-env/Scripts/python.exe experiments/finetuning_workshop.py

The official assignment uses Gemma 3 4B. This CPU experiment uses
HuggingFaceTB/SmolLM2-135M with the official data and a ChatML template.
"""
from pathlib import Path
import sys, json, math, random, time, gc, ast
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".qa/finetuning-deps"))
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
SEED = 42
random.seed(SEED); torch.manual_seed(SEED)
DATA = ROOT / "datasets/finetuning-workshop"
OUT = ROOT / "experiments/output/finetuning-workshop"
OUT.mkdir(parents=True, exist_ok=True)
SMALL = ROOT / "sources/models/finetuning-workshop/smollm2-135m"
GEMMA = ROOT / "sources/models/finetuning-workshop/gemma3-official-tokenizer"

def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))

# Read the exact helper from the public Notebook, without executing other cells.
notebook = json.loads((ROOT / "sources/code/genai-ml2025-hw7.ipynb").read_text(encoding="utf-8"))
tree = ast.parse("".join(notebook["cells"][13]["source"]))
helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "add_generation_prompt")
namespace = {}
exec(compile(ast.Module(body=[helper], type_ignores=[]), "<official-template>", "exec"), namespace)
gemma_tok = namespace["add_generation_prompt"](AutoTokenizer.from_pretrained(GEMMA, local_files_only=True))
train_raw = load_json("smoltalk-train.json")
monitor_raw = load_json("smoltalk-monitor.json")
eval_raw = load_json("official-eval-50.json")

official_lengths = [len(gemma_tok.apply_chat_template(x["messages"], tokenize=True, add_generation_prompt=False)) for x in train_raw]
valid_indices = [i for i, n in enumerate(official_lengths) if n < 512]
ordered = sorted(valid_indices, key=lambda i: official_lengths[i], reverse=True)
real_example = train_raw[ordered[0]]
gemma_enc = gemma_tok.apply_chat_template(real_example["messages"], tokenize=True, add_generation_prompt=False,
                                         return_dict=True, return_assistant_tokens_mask=True)
gemma_mask = gemma_enc["assistant_masks"]
gemma_tokens = [{"position": i, "id": int(t), "token": gemma_tok.convert_ids_to_tokens(int(t)),
                "assistant": int(gemma_mask[i]), "label": int(t) if gemma_mask[i] else -100}
               for i, t in enumerate(gemma_enc["input_ids"])]
gemma_example = {"source": real_example["source"], "idx": real_example["idx"],
                 "messages": real_example["messages"],
                 "rendered": gemma_tok.apply_chat_template(real_example["messages"], tokenize=False, add_generation_prompt=False),
                 "tokens": gemma_tokens,
                 "token_count": len(gemma_tokens), "supervised_tokens": sum(gemma_mask),
                 "end_of_turn_id": gemma_tok.convert_tokens_to_ids("<end_of_turn>")}
stats = {"raw_train": len(train_raw), "filtered_train_lt_512": len(valid_indices),
         "monitor": len(monitor_raw), "official_eval": len(eval_raw),
         "official_first_100_indices": [train_raw[i]["idx"] for i in ordered[:100]],
         "official_first_100_lengths": [official_lengths[i] for i in ordered[:100]],
         "length_min": min(official_lengths), "length_max": max(official_lengths)}
save("official-token-mask.json", gemma_example)
save("data-stats.json", stats)
print("OFFICIAL_DATA", json.dumps({k:v for k,v in stats.items() if not isinstance(v,list)}), flush=True)

tok = AutoTokenizer.from_pretrained(SMALL, local_files_only=True)
tok.pad_token = tok.eos_token
tok.padding_side = "right"
tok.chat_template = """{%- for message in messages -%}
{{ '<|im_start|>' + message['role'] + '\n' }}
{%- if message['role'] == 'assistant' -%}
{% generation %}{{ message['content'] | trim }}{{ '<|im_end|>\n' }}{% endgeneration %}
{%- else -%}
{{ message['content'] | trim }}{{ '<|im_end|>\n' }}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{ '<|im_start|>assistant\n' }}{%- endif -%}"""
end_id = tok.convert_tokens_to_ids("<|im_end|>")

def encode_sft(row):
    encoded = tok.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=False,
                                     return_dict=True, return_assistant_tokens_mask=True)
    ids = encoded["input_ids"]
    mask = encoded["assistant_masks"]
    return {"ids": ids, "labels": [t if m else -100 for t,m in zip(ids,mask)],
            "idx": row["idx"], "source": row["source"], "messages": row["messages"]}

small_all = [encode_sft(x) for x in train_raw]
eligible = [x for x in small_all if 48 <= len(x["ids"]) <= 320 and sum(t != -100 for t in x["labels"]) >= 8]
rng = random.Random(SEED)
rng.shuffle(eligible)
sft_train = eligible[:64]
small_monitor = [encode_sft(x) for x in monitor_raw]
sft_monitor = [x for x in small_monitor if len(x["ids"]) <= 320 and sum(t != -100 for t in x["labels"]) >= 8][:12]
assert len(sft_train) == 64 and len(sft_monitor) >= 4
probe_rows = [x for x in eval_raw if len(tok.apply_chat_template(x["messages"][:-1], tokenize=True, add_generation_prompt=True)) <= 192][:4]
assert len(probe_rows) == 4
stats.update({"small_eligible":len(eligible), "small_train_rows":len(sft_train),
              "small_monitor_rows":len(sft_monitor), "small_train_indices":[x["idx"] for x in sft_train],
              "small_monitor_indices":[x["idx"] for x in sft_monitor], "probe_indices":[x["idx"] for x in probe_rows]})
save("data-stats.json", stats)

def collate(rows):
    size = max(len(x["ids"]) for x in rows)
    ids = torch.full((len(rows), size), tok.pad_token_id, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    attention = torch.zeros_like(ids)
    for j,row in enumerate(rows):
        n = len(row["ids"])
        ids[j,:n] = torch.tensor(row["ids"])
        labels[j,:n] = torch.tensor(row["labels"])
        attention[j,:n] = 1
    return {"input_ids":ids, "attention_mask":attention, "labels":labels}

def token_mean_loss(model, rows):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for start in range(0,len(rows),2):
            batch = collate(rows[start:start+2])
            n = int(batch["labels"][:,1:].ne(-100).sum())
            loss = model(**batch).loss
            total += float(loss) * n; count += n
    return total / count

def generate(model, rows, limit=64):
    model.eval()
    results = []
    for row in rows:
        msgs = row["messages"][:-1]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            output = model.generate(**inp, max_new_tokens=limit, do_sample=False,
                                    eos_token_id=[tok.eos_token_id,end_id], pad_token_id=tok.pad_token_id,
                                    use_cache=True)
        new_ids = output[0,inp["input_ids"].shape[1]:]
        results.append({"idx":row["idx"], "messages":msgs, "reference":row["messages"][-1]["content"],
                        "answer":tok.decode(new_ids,skip_special_tokens=True),
                        "raw_answer":tok.decode(new_ids,skip_special_tokens=False),
                        "new_tokens":len(new_ids), "ended_turn":bool(len(new_ids) and int(new_ids[-1]) == end_id)})
    return results

start_time=time.perf_counter()
base = AutoModelForCausalLM.from_pretrained(SMALL, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa")
base.config.pad_token_id=tok.pad_token_id
base.config.use_cache=False
model = get_peft_model(base, LoraConfig(r=8,lora_alpha=32,lora_dropout=0.05,
                                       target_modules=["q_proj","k_proj","v_proj"],
                                       trainable_token_indices=[0,tok.convert_tokens_to_ids("<|im_start|>"),end_id],
                                       bias="none",task_type="CAUSAL_LM"))
trainable,total = model.get_nb_trainable_parameters()
print("SFT_MODEL",trainable,total,flush=True)
# Confirm that the manual shifted-token cross entropy matches the model loss.
mini = collate(sft_train[:2])
model.eval()
with torch.no_grad():
    output = model(**mini)
    manual = F.cross_entropy(output.logits[:,:-1,:].float().reshape(-1,output.logits.shape[-1]),
                             mini["labels"][:,1:].reshape(-1),ignore_index=-100)
mask_check = {"model_loss":float(output.loss),"manual_shifted_loss":float(manual),
              "absolute_difference":abs(float(output.loss)-float(manual)),
              "padded_positions":int(mini["attention_mask"].eq(0).sum()),
              "supervised_pad_positions":int((mini["attention_mask"].eq(0) & mini["labels"].ne(-100)).sum())}
assert abs(float(output.loss)-float(manual)) < 1e-5
assert mask_check["supervised_pad_positions"] == 0
del output,manual
before = generate(model,probe_rows)
save("sft-before.json",before)
metrics = [{"step":0,"train_subset_loss":token_mean_loss(model,sft_train[:12]),
            "monitor_loss":token_mean_loss(model,sft_monitor)}]
optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=5e-4,weight_decay=0.0)
history=[]; first_gradients={}
order=list(range(len(sft_train)))
SFT_STEPS=64
for step in range(1,SFT_STEPS+1):
    if (step-1)%16 == 0:
        rng.shuffle(order)
    offset=((step-1)%16)*4
    rows=[sft_train[i] for i in order[offset:offset+4]]
    micros=[collate(rows[:2]),collate(rows[2:])]
    supervised=[int(b["labels"][:,1:].ne(-100).sum()) for b in micros]
    model.train(); optimizer.zero_grad(set_to_none=True)
    step_loss=0.0
    for batch,n in zip(micros,supervised):
        loss=model(**batch).loss
        weight=n/sum(supervised)
        (loss*weight).backward(); step_loss += float(loss.detach())*weight
    if step==1:
        for name,p in model.named_parameters():
            if p.grad is not None:
                if "lora_A" in name and "lora_A" not in first_gradients:first_gradients["lora_A"]=float(p.grad.norm())
                if "lora_B" in name and "lora_B" not in first_gradients:first_gradients["lora_B"]=float(p.grad.norm())
                if "trainable_tokens" in name and "trainable_tokens" not in first_gradients:first_gradients["trainable_tokens"]=float(p.grad.norm())
    grad=float(torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),1.0))
    optimizer.step()
    history.append({"step":step,"loss":step_loss,"gradient_norm":grad})
    if step%16==0:
        point={"step":step,"train_subset_loss":token_mean_loss(model,sft_train[:12]),
               "monitor_loss":token_mean_loss(model,sft_monitor)}
        metrics.append(point); print("SFT",json.dumps(point),flush=True)
        save("sft-history.json",history); save("sft-metrics.json",metrics)
sft_seconds=time.perf_counter()-start_time
after=generate(model,probe_rows)
save("sft-after.json",after)
adapter_dir=OUT/"sft-adapter"
model.save_pretrained(adapter_dir,save_embedding_layers=False)
tok.save_pretrained(adapter_dir)
# Re-loading a saved adapter must reproduce its logits with the same base model.
model.eval()
with torch.no_grad(): saved_logits=model(**mini).logits.detach()
fresh=AutoModelForCausalLM.from_pretrained(SMALL,local_files_only=True,dtype=torch.float32,attn_implementation="sdpa")
fresh=PeftModel.from_pretrained(fresh,adapter_dir)
fresh.eval()
with torch.no_grad(): reloaded_logits=fresh(**mini).logits
reload_difference=float((saved_logits-reloaded_logits).abs().max())
assert reload_difference < 2e-5
del fresh,reloaded_logits,saved_logits,optimizer;gc.collect()
merged=model.merge_and_unload()
del model;gc.collect()
save("sft-run.json",{"base_model":"HuggingFaceTB/SmolLM2-135M","dtype":"float32","device":"CPU","threads":2,
                    "seed":SEED,"rows":64,"steps":SFT_STEPS,"micro_batch":2,"gradient_accumulation":2,
                    "effective_batch":4,"max_length":320,"learning_rate":5e-4,"rank":8,"alpha":32,
                    "dropout":0.05,"target_modules":["q_proj","k_proj","v_proj"],
                    "trainable_parameters":trainable,"total_parameters":total,
                    "trainable_percent":100*trainable/total,"first_gradients":first_gradients,
                    "mask_check":mask_check,"adapter_reload_max_logit_difference":reload_difference,
                    "elapsed_seconds":sft_seconds,"adapter_path":adapter_dir.relative_to(ROOT).as_posix()})

# DPO uses an immutable reference at the end of the small SFT run.
# The official assignment instead starts DPO independently from Gemma 3 4B IT.
raw_pairs=[json.loads(line) for line in (DATA/"preference_train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
foods=list(dict.fromkeys(x["food"] for x in raw_pairs))
liked=set(foods[:5])
SYSTEM="Your entire response must be 100 characters or less."
def encode_pair(row):
    prompt=tok.apply_chat_template([{"role":"system","content":SYSTEM},{"role":"user","content":row["question"]}],
                                   tokenize=False,add_generation_prompt=True)
    prefix=tok(prompt,add_special_tokens=False)["input_ids"]
    chosen=row["accept"] if row["food"] in liked else row["reject"]
    rejected=row["reject"] if row["food"] in liked else row["accept"]
    enc=[]
    for text in [chosen,rejected]:
        completion=tok(text+"<|im_end|>",add_special_tokens=False)["input_ids"]
        enc.append({"ids":prefix+completion,"labels":[-100]*len(prefix)+completion})
    return {"food":row["food"],"question":row["question"],"chosen":chosen,"rejected":rejected,"enc":enc}
pair_train=[];pair_monitor=[]
for food in foods:
    candidates=[encode_pair(x) for x in raw_pairs if x["food"]==food]
    candidates=[x for x in candidates if max(len(y["ids"]) for y in x["enc"]) <= 256]
    rng.shuffle(candidates)
    assert len(candidates)>=5
    pair_train.extend(candidates[:4]);pair_monitor.append(candidates[4])
all_pairs=pair_train+pair_monitor
dpo_model=get_peft_model(merged,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.0,
                                         target_modules=["q_proj","k_proj","v_proj","o_proj"],
                                         bias="none",task_type="CAUSAL_LM"))
dpo_model.config.use_cache=False

def sequence_logps(model,encoded):
    batch=collate(encoded)
    logits=model(input_ids=batch["input_ids"],attention_mask=batch["attention_mask"]).logits[:,:-1,:]
    targets=batch["labels"][:,1:]
    safe=targets.masked_fill(targets.eq(-100),0)
    per_token=-F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),safe.reshape(-1),reduction="none").view_as(safe)
    return (per_token*targets.ne(-100)).sum(-1)

dpo_model.eval()
with torch.no_grad(), dpo_model.disable_adapter():
    for pair in all_pairs:
        pair["reference_logps"]=sequence_logps(dpo_model,pair["enc"]).tolist()
BETA=0.03
def dpo_eval(pairs):
    rows=[];dpo_model.eval()
    with torch.no_grad():
        for pair in pairs:
            values=sequence_logps(dpo_model,pair["enc"])
            ref=torch.tensor(pair["reference_logps"])
            gap=(values[0]-values[1])-(ref[0]-ref[1])
            loss=-F.logsigmoid(BETA*gap)
            rows.append({"food":pair["food"],"question":pair["question"],"chosen":pair["chosen"],"rejected":pair["rejected"],
                         "reference_chosen_logp":float(ref[0]),"reference_rejected_logp":float(ref[1]),
                         "chosen_logp":float(values[0]),"rejected_logp":float(values[1]),
                         "relative_margin":float(gap),"loss":float(loss)})
    return {"loss":sum(x["loss"] for x in rows)/len(rows),
            "relative_margin":sum(x["relative_margin"] for x in rows)/len(rows),
            "positive_relative_margins":sum(x["relative_margin"]>0 for x in rows),
            "chosen_more_likely_count":sum(x["chosen_logp"]>x["rejected_logp"] for x in rows),
            "count":len(rows),"pairs":rows}
dpo_before_train=dpo_eval(pair_train)
dpo_before_monitor=dpo_eval(pair_monitor)
assert abs(dpo_before_train["loss"]-math.log(2))<1e-5
save("dpo-before.json",{"train":dpo_before_train,"monitor":dpo_before_monitor})
dpo_test=[json.loads(line) for line in (DATA/"preference_test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
def dpo_generations():
    rows=[{"idx":i,"messages":[{"role":"system","content":SYSTEM},{"role":"user","content":x["question"]},
                              {"role":"assistant","content":""}]} for i,x in enumerate(dpo_test)]
    values=generate(dpo_model,rows,32)
    for value,item in zip(values,dpo_test):
        value.update({"food":item["food"],"desired":"like" if item["food"] in liked else "dislike"})
    return values
save("dpo-generations-before.json",dpo_generations())
optimizer=torch.optim.AdamW((p for p in dpo_model.parameters() if p.requires_grad),lr=2e-4,weight_decay=0.0)
dpo_history=[];dpo_metrics=[]
dpo_start=time.perf_counter()
indices=list(range(len(pair_train)));DPO_STEPS=40
for step in range(1,DPO_STEPS+1):
    if (step-1)%10==0:rng.shuffle(indices)
    selected=[pair_train[i] for i in indices[((step-1)%10)*4:((step-1)%10)*4+4]]
    dpo_model.train();optimizer.zero_grad(set_to_none=True)
    step_loss=0.0
    # One chosen/rejected pair per micro-batch; four pairs per update.
    for pair in selected:
        values=sequence_logps(dpo_model,pair["enc"])
        ref=torch.tensor(pair["reference_logps"])
        margin=(values[0]-values[1])-(ref[0]-ref[1])
        loss=-F.logsigmoid(BETA*margin)
        (loss/4).backward();step_loss+=float(loss.detach())/4
    norm=float(torch.nn.utils.clip_grad_norm_((p for p in dpo_model.parameters() if p.requires_grad),1.0))
    optimizer.step()
    dpo_history.append({"step":step,"loss":step_loss,"gradient_norm":norm})
    if step%10==0:
        train_eval=dpo_eval(pair_train[:10]);monitor_eval=dpo_eval(pair_monitor)
        point={"step":step,"train_subset_loss":train_eval["loss"],"monitor_loss":monitor_eval["loss"],
               "monitor_relative_margin":monitor_eval["relative_margin"],
               "monitor_positive_relative_margins":monitor_eval["positive_relative_margins"]}
        dpo_metrics.append(point);print("DPO",json.dumps(point),flush=True)
        save("dpo-history.json",dpo_history);save("dpo-metrics.json",dpo_metrics)
dpo_seconds=time.perf_counter()-dpo_start
save("dpo-after.json",{"train":dpo_eval(pair_train),"monitor":dpo_eval(pair_monitor)})
save("dpo-generations-after.json",dpo_generations())
dpo_model.save_pretrained(OUT/"dpo-adapter",save_embedding_layers=False)
save("dpo-run.json",{"base":"small SFT model from this run","reference":"same SFT weights, frozen",
                    "source_rows":len(raw_pairs),"train_pairs":len(pair_train),"monitor_pairs":len(pair_monitor),
                    "official_test_questions":len(dpo_test),"liked_foods":list(liked),
                    "disliked_foods":[x for x in foods if x not in liked],"beta":BETA,"steps":DPO_STEPS,
                    "micro_batch_pairs":1,"gradient_accumulation":4,"effective_batch_pairs":4,
                    "learning_rate":2e-4,"rank":8,"alpha":16,"dropout":0.0,
                    "max_total_tokens":max(len(row["ids"]) for pair in all_pairs for row in pair["enc"]),
                    "elapsed_seconds":dpo_seconds,
                    "start_loss":dpo_before_train["loss"],"ln2":math.log(2)})
print("DONE",json.dumps({"sft_seconds":sft_seconds,"dpo_seconds":dpo_seconds,"output":str(OUT)},ensure_ascii=False),flush=True)
