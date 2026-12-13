"""2025 HW8 CPU learning experiment: paired LoRA runs with/without warmup."""
from pathlib import Path
import ast,csv,gc,json,math,random,sys,time
ROOT=Path(__file__).resolve().parents[1]
for rel in [".qa/morning-transformer2026-python-deps",".qa/finetuning-deps",".qa/morning-forgetting2026-python-deps"]:
 sys.path.insert(0,str(ROOT/rel))
import torch
import torch.nn.functional as F
import transformers,peft
from transformers import AutoTokenizer,AutoModelForCausalLM,get_linear_schedule_with_warmup
from peft import LoraConfig,get_peft_model
torch.set_num_threads(2)
OUT=ROOT/"experiments/output/morning-forgetting2025";OUT.mkdir(parents=True,exist_ok=True)
MODEL=ROOT/"sources/models/morning-genaiprinciples2026-smollm2-135m-instruct"
DATA=ROOT/"sources/data/morning-forgetting2025"
def save(name,obj):(OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def jsonl(name):
 with (DATA/name).open(encoding="utf-8") as f:return [json.loads(x) for x in f if x.strip()]
original=jsonl("gsm8k_train.jsonl");public=jsonl("gsm8k_test_public.jsonl")[:100]
selected=json.loads((OUT/"selected-indices.json").read_text(encoding="utf-8"))["random1-seed42"]
with (OUT/"random1-seed42-row-lengths.csv").open(encoding="utf-8",newline="") as f:row_records={int(r["index"]):r for r in csv.DictReader(f)}
nb=json.loads((ROOT/"sources/notebooks/morning-forgetting2025-official.ipynb").read_text(encoding="utf-8"))
node=next(n for n in ast.parse("".join(nb["cells"][29]["source"])).body if isinstance(n,ast.FunctionDef) and n.name=="extract_ans_from_response")
namespace={};exec(compile(ast.Module(body=[node],type_ignores=[]),"official-HW8-cell29","exec"),namespace)
extract_answer=namespace["extract_ans_from_response"]
tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
if tok.pad_token is None:tok.pad_token=tok.eos_token
def messages(row,demo_index,with_answer):
 demo=original[demo_index]
 chats=[{"role":"user","content":"Q: "+demo["question"]},{"role":"assistant","content":"A: "+demo["answer"]},
        {"role":"user","content":"Q: "+row["question"]+" Let's think step by step. At the end, you MUST write the answer as an integer after '####'."}]
 if with_answer:chats.append({"role":"assistant","content":"A: "+row["answer"]})
 return chats
def make_item(row,index,demo_index):
 chats=messages(row,demo_index,True)
 text=tok.apply_chat_template(chats,tokenize=False)
 encoded=tok(text,add_special_tokens=False,return_offsets_mapping=True)
 content=chats[-1]["content"].strip();a=text.rfind(content);b=a+len(content)
 targets=[j for j,(left,right) in enumerate(encoded["offset_mapping"]) if j>0 and right>a and left<b and right>left]
 return {"source_index":index,"demo_index":demo_index,"question":row["question"],"reference":row["answer"],
         "input_ids":encoded["input_ids"],"answer_positions":targets}
eligible=[]
for i in selected:
 demo_indices=ast.literal_eval(row_records[i]["demo_indices"]);item=make_item(original[i],i,demo_indices[0])
 if len(item["input_ids"])<=384 and i!=demo_indices[0]:eligible.append(item)
random.Random(1126).shuffle(eligible);train=eligible[:32]
dev=[make_item(r,i,1) for i,r in enumerate(public)]
dev=[x for x in dev if len(x["input_ids"])<=384][:16]
assert len(train)==32 and len(dev)==16
assert not ({x["question"] for x in train}&{x["question"] for x in dev})
probes_raw=[
 ("The capital of France is ","Paris."),
 ("Water freezes at zero degrees ","Celsius."),
 ("The opposite of hot is ","cold."),
 ("A dog is an animal, and a rose is a ","flower."),
 ("The sky on a clear day is usually ","blue."),
 ("There are seven days in a ","week."),
 ("The plural of child is ","children."),
 ("People use their eyes to ","see."),
 ("The Earth travels around the ","Sun."),
 ("To thank someone politely, say ","thank you.")]
probes=[]
for prefix,suffix in probes_raw:
 text=prefix+suffix;enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
 positions=[i for i,(a,b) in enumerate(enc["offset_mapping"]) if i>0 and b>len(prefix) and b>a]
 probes.append({"prefix":prefix,"expected":suffix,"input_ids":enc["input_ids"],"positions":positions})
rng=random.Random(2025);order=[]
for epoch in range(4):
 ids=list(range(32));rng.shuffle(ids);order.extend(ids)
batches=[order[i:i+4] for i in range(0,len(order),4)]
settings={"model":"HuggingFaceTB/SmolLM2-135M-Instruct","device":"cpu","dtype":"float32","threads":2,
 "train_examples":32,"heldout_public_examples":16,"old_task_probes":10,"max_training_sequence_tokens":384,
 "selection":"32 eligible rows from official random1-seed42 shortest 2491, shuffled with 1126",
 "train_demonstrations":"one original random example per row, exactly from the seed42 selection trace",
 "dev_demonstration":"fixed original training row 1 (Weng), identical in both runs",
 "steps":32,"microbatch":1,"accumulation":4,"seed":1126,"batch_order_seed":2025,
 "optimizer":"torch.optim.AdamW","learning_rate":3e-4,"weight_decay":0.,"max_grad_norm":1.,
 "scheduler":"transformers linear schedule; warmup 0 versus 8; scheduler.step follows optimizer.step",
 "loss":"all next-token targets; sum of cross entropy divided by all active targets in each 4-sequence window",
 "lora":{"r":8,"alpha":16,"dropout":0.,"target_modules":["q_proj","k_proj","v_proj","o_proj","up_proj","down_proj","gate_proj"]},
 "generations":{"public_items":"first 4 of the fixed 16 heldout rows","do_sample":False,"max_new_tokens":128},
 "old_task_metric":"mean NLL on constructed English continuation targets, no safety judge",
 "versions":{"torch":torch.__version__,"transformers":transformers.__version__,"peft":peft.__version__}}
save("cpu-dataset.json",{"settings":settings,"train":train,"dev":dev,"probes":probes,"batches":batches})
def losses(model,item):
 ids=torch.tensor([item["input_ids"]],dtype=torch.long)
 logits=model(input_ids=ids,use_cache=False).logits[0,:-1]
 return F.cross_entropy(logits,ids[0,1:],reduction="none")
@torch.no_grad()
def evaluate(model):
 model.eval();totals={}
 for name,items,field in [("train_full_nll",train,None),("dev_answer_nll",dev,"answer_positions"),("old_english_nll",probes,"positions")]:
  loss_sum=0.;count=0
  for item in items:
   loss=losses(model,item)
   if field:loss=loss[torch.tensor([j-1 for j in item[field]],dtype=torch.long)]
   loss_sum+=loss.sum().item();count+=loss.numel()
  totals[name]=loss_sum/count;totals[name+"_targets"]=count
 return totals
@torch.no_grad()
def generate(model):
 model.eval();out=[]
 for item in dev[:4]:
  row={"question":item["question"],"answer":item["reference"]}
  ids=tok.apply_chat_template(messages(row,1,False),tokenize=True,add_generation_prompt=True,return_tensors="pt")
  result=model.generate(ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=128,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,use_cache=True)
  generated=tok.decode(result[0,ids.shape[1]:],skip_special_tokens=True)
  prediction=extract_answer(generated);reference=extract_answer(item["reference"])
  out.append({"source_index":item["source_index"],"question":item["question"],"reference":item["reference"],
              "generated":generated,"parsed":prediction,"reference_final":reference,"correct":prediction==reference,
              "prompt_tokens":ids.shape[1],"generated_tokens":int(result.shape[1]-ids.shape[1])})
 return out
result={"settings":settings,"data_counts":{"eligible_in_selected":len(eligible),"train":32,"dev":16,
 "train_token_min":min(len(x["input_ids"]) for x in train),"train_token_max":max(len(x["input_ids"]) for x in train),
 "train_token_sum":sum(len(x["input_ids"]) for x in train)},"runs":{}}
base_generation=None;total_start=time.perf_counter()
for warmup in [0,8]:
 name=f"warmup-{warmup}";start=time.perf_counter();torch.manual_seed(1126)
 base=AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype=torch.float32,local_files_only=True,attn_implementation="sdpa")
 model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,bias="none",task_type="CAUSAL_LM",target_modules=settings["lora"]["target_modules"]))
 params=[p for p in model.parameters() if p.requires_grad]
 optimizer=torch.optim.AdamW(params,lr=3e-4,weight_decay=0.)
 scheduler=get_linear_schedule_with_warmup(optimizer,num_warmup_steps=warmup,num_training_steps=32)
 run={"warmup_steps":warmup,"trainable_parameters":sum(p.numel() for p in params),"history":[],"updates":[]}
 row={"step":0,**evaluate(model)};run["history"].append(row)
 if base_generation is None:base_generation=generate(model)
 run["before_generations"]=base_generation
 print(json.dumps({"run":name,**row}),flush=True)
 for step,batch in enumerate(batches,1):
  model.train();optimizer.zero_grad(set_to_none=True)
  total_targets=sum(len(train[i]["input_ids"])-1 for i in batch);window_loss=0.
  for i in batch:
   loss=losses(model,train[i]).sum()/total_targets;window_loss+=loss.item();loss.backward()
  grad_norm=torch.nn.utils.clip_grad_norm_(params,1.).item();used_lr=optimizer.param_groups[0]["lr"]
  optimizer.step();scheduler.step()
  run["updates"].append({"step":step,"examples":[train[i]["source_index"] for i in batch],"active_targets":total_targets,
    "full_token_loss":window_loss,"used_lr":used_lr,"next_lr":optimizer.param_groups[0]["lr"],"gradient_norm_before_clip":grad_norm})
  if step in [8,16,32]:
   row={"step":step,**evaluate(model)};run["history"].append(row)
   checkpoint=OUT/name/f"checkpoint-{step}";model.save_pretrained(checkpoint)
   print(json.dumps({"run":name,**row}),flush=True)
   result["runs"][name]=run;save("cpu-training-progress.json",result)
 run["after_generations"]=generate(model)
 run["elapsed_seconds"]=time.perf_counter()-start
 run["used_lr_sum"]=sum(x["used_lr"] for x in run["updates"])
 result["runs"][name]=run;save("cpu-training.json",result)
 print(json.dumps({"run_complete":name,"elapsed_seconds":run["elapsed_seconds"],"correct_after":sum(x["correct"] for x in run["after_generations"])}),flush=True)
 del model,base,optimizer,scheduler,params;gc.collect()
result["elapsed_seconds"]=time.perf_counter()-total_start
save("cpu-training.json",result);print(json.dumps({"complete":True,"elapsed_seconds":result["elapsed_seconds"]}),flush=True)
