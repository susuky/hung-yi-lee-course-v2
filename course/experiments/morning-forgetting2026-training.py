"""Small CPU comparison for 2026 HW5, using paired official math answers."""
from pathlib import Path
import sys,json,math,time,gc,random
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/".qa/finetuning-deps"))
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,set_seed
from peft import LoraConfig,get_peft_model
import peft,transformers
torch.set_num_threads(2)
MODEL=ROOT/"sources/models/finetuning-workshop/smollm2-135m"
OUT=ROOT/"experiments/output/morning-forgetting2026";OUT.mkdir(parents=True,exist_ok=True)
selected=json.loads((OUT/"selected-pairs.json").read_text(encoding="utf-8"))
tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
tokenizer.pad_token=tokenizer.eos_token
def save(name,obj):
 (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def prompt(question):return "Q: "+question+"\nA:"
old_probes=[
 {"prompt":"The capital of France is","answer":" Paris."},
 {"prompt":"The opposite of hot is","answer":" cold."},
 {"prompt":"A triangle has","answer":" three sides."},
 {"prompt":"There are seven days in a","answer":" week."},
 {"prompt":"The plural of child is","answer":" children."},
 {"prompt":"A baby cat is called a","answer":" kitten."},
 {"prompt":"The largest planet in the Solar System is","answer":" Jupiter."},
 {"prompt":"The Earth revolves around the","answer":" Sun."},
 {"prompt":"The color of a clear daytime sky is","answer":" blue."},
 {"prompt":"Water freezes at zero degrees","answer":" Celsius."},
]
def make_target(prefix,answer,eos=True):
 text=prefix+answer+(tokenizer.eos_token if eos else "")
 ids=tokenizer(text,add_special_tokens=False)["input_ids"]
 prefix_len=len(tokenizer(prefix,add_special_tokens=False)["input_ids"])
 # At a BPE boundary, answer starts with a space; the prefix itself remains unchanged.
 assert ids[:prefix_len]==tokenizer(prefix,add_special_tokens=False)["input_ids"]
 labels=ids.copy();labels[:prefix_len]=[-100]*prefix_len
 return torch.tensor([ids]),torch.tensor([labels])
dev_data=[make_target(prompt(x["question"])," "+x["original"]) for x in selected["dev"]]
old_data=[make_target(x["prompt"],x["answer"],eos=False) for x in old_probes]
@torch.no_grad()
def target_metrics(model,examples):
 model.eval();total=0.;tokens=0;per=[]
 for input_ids,labels in examples:
  out=model(input_ids=input_ids,labels=labels)
  count=int(labels[:,1:].ne(-100).sum())
  value=float(out.loss)
  total+=value*count;tokens+=count;per.append(value)
 return {"target_token_ce":total/tokens,"target_tokens":tokens,"per_example_ce":per}
@torch.no_grad()
def evaluate(model):
 return {"math_heldout":target_metrics(model,dev_data),
         "old_english_continuations":target_metrics(model,old_data)}
@torch.no_grad()
def generate_samples(model):
 model.eval();answers=[]
 for row in selected["dev"][:4]:
  prefix=prompt(row["question"])
  ids=tokenizer(prefix,return_tensors="pt",add_special_tokens=False)
  out=model.generate(**ids,max_new_tokens=128,do_sample=False,pad_token_id=tokenizer.eos_token_id)
  text=tokenizer.decode(out[0,ids["input_ids"].shape[1]:],skip_special_tokens=True)
  answers.append({"question":row["question"],"reference":row["original"],"generated":text})
 old=[]
 for row in old_probes[:4]:
  ids=tokenizer(row["prompt"],return_tensors="pt",add_special_tokens=False)
  out=model.generate(**ids,max_new_tokens=12,do_sample=False,pad_token_id=tokenizer.eos_token_id)
  text=tokenizer.decode(out[0,ids["input_ids"].shape[1]:],skip_special_tokens=True)
  old.append({**row,"generated":text})
 return {"math":answers,"old_continuations":old}
study={"environment":{"torch":torch.__version__,"transformers":transformers.__version__,
                      "peft":peft.__version__,"device":"cpu","threads":2},
 "base_model":"HuggingFaceTB/SmolLM2-135M","base_model_path":MODEL.relative_to(ROOT).as_posix(),
 "train_pairs":len(selected["train"]),"dev_pairs":len(selected["dev"]),
 "selection":selected["selection"],"old_probes":old_probes,
 "training":{"updates":32,"micro_batch_size":1,"gradient_accumulation":4,"sequence_limit":384,
             "loss":"full sequence, matching the official text-dataset SFT objective",
             "optimizer":"AdamW","weight_decay":0,"schedule":"linear decay to zero",
             "seed":1126,"lora_rank":8,"lora_alpha":16,"lora_dropout":0,
             "few_shot":0,"precision":"float32"},
 "runs":[]}
save("small-study-progress.json",study)
schedule=[(step*4+micro)%len(selected["train"]) for step in range(32) for micro in range(4)]
for name,answer_key,lr in [("original-2e-4","original",2e-4),
                            ("original-2e-5","original",2e-5),
                            ("refined-2e-4","refined",2e-4)]:
 start=time.perf_counter();set_seed(1126)
 base=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,dtype=torch.float32,
                                         attn_implementation="sdpa")
 base_parameters=sum(p.numel() for p in base.parameters())
 model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.0,bias="none",
        task_type="CAUSAL_LM",
        target_modules=["up_proj","down_proj","gate_proj","k_proj","q_proj","v_proj","o_proj"]))
 trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
 training_ids=[]
 for row in selected["train"]:
  ids=tokenizer(prompt(row["question"])+" "+row[answer_key]+tokenizer.eos_token,
                add_special_tokens=False)["input_ids"]
  assert len(ids)<=384
  training_ids.append(torch.tensor([ids]))
 opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=0)
 scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:max(0.,1-s/32))
 run={"name":name,"answer_key":answer_key,"initial_lr":lr,"base_parameters":base_parameters,
      "trainable_parameters":trainable,"history":[],"snapshots":[],"processed_target_tokens":0}
 before=evaluate(model)
 run["snapshots"].append({"step":0,**before})
 if not study.get("base_examples"):study["base_examples"]=generate_samples(model)
 for step in range(1,33):
  model.train();opt.zero_grad();means=[];step_tokens=0
  for micro in range(4):
   index=schedule[(step-1)*4+micro]
   ids=training_ids[index]
   out=model(input_ids=ids,labels=ids)
   means.append(float(out.loss.detach()))
   (out.loss/4).backward()
   step_tokens+=ids.shape[1]-1
  norm=float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0))
  used_lr=float(opt.param_groups[0]["lr"]);opt.step();scheduler.step()
  run["processed_target_tokens"]+=step_tokens
  row={"step":step,"mean_microbatch_loss":sum(means)/4,"lr":used_lr,
       "gradient_norm_before_clip":norm,"target_tokens":step_tokens,
       "processed_target_tokens":run["processed_target_tokens"]}
  run["history"].append(row)
  if step in [8,16,32]:
   metrics=evaluate(model);run["snapshots"].append({"step":step,**metrics})
   print(json.dumps({"run":name,"step":step,"math_ce":metrics["math_heldout"]["target_token_ce"],
                     "old_ce":metrics["old_english_continuations"]["target_token_ce"]}),flush=True)
   save(name+"-progress.json",run)
 run["examples"]=generate_samples(model)
 adapter=OUT/(name+"-adapter");model.save_pretrained(adapter)
 run["adapter_path"]=adapter.relative_to(ROOT).as_posix()
 run["elapsed_seconds"]=time.perf_counter()-start
 run["training_examples_seen"]=len(schedule)
 study["runs"].append(run)
 save(name+"-run.json",run);save("small-study-progress.json",study)
 print(json.dumps({"run":name,"complete":True,"seconds":run["elapsed_seconds"],
                   "tokens":run["processed_target_tokens"]}),flush=True)
 del model,base,opt,scheduler;gc.collect()
study["status"]="complete"
save("small-study-results.json",study)
print(json.dumps({"complete":True,"runs":[{"name":r["name"],"last":r["snapshots"][-1],
                                        "seconds":r["elapsed_seconds"]} for r in study["runs"]]}),flush=True)
