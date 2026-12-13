"""HW8: package behavior, warmup, regularization and two-metric arithmetic."""
from pathlib import Path
import ast,itertools,json,math,sys
ROOT=Path(__file__).resolve().parents[1]
for rel in [".qa/morning-transformer2026-python-deps",".qa/finetuning-deps",".qa/morning-forgetting2026-python-deps"]:
 sys.path.insert(0,str(ROOT/rel))
import torch,transformers,trl,peft
from transformers import AutoTokenizer,LlamaConfig,LlamaForCausalLM,TrainingArguments,get_linear_schedule_with_warmup
from transformers.trainer_callback import TrainerState,TrainerControl,DefaultFlowCallback
from trl import SFTConfig,SFTTrainer
from datasets import Dataset
torch.set_num_threads(2)
OUT=ROOT/"experiments/output/morning-forgetting2025";OUT.mkdir(parents=True,exist_ok=True)
DATA=ROOT/"sources/data/morning-forgetting2025"
def save(name,obj):(OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def read_jsonl(name):
 with (DATA/name).open(encoding="utf-8") as f:return [json.loads(x) for x in f if x.strip()]
res={"versions":{"python":sys.version.split()[0],"torch":torch.__version__,"transformers":transformers.__version__,"trl":trl.__version__,"peft":peft.__version__}}
args=TrainingArguments(output_dir=str(OUT/"callback-only"),use_cpu=True,report_to="none",logging_steps=.1,save_steps=.1)
state=TrainerState(max_steps=623);state.compute_steps(args,623)
saved=[];logged=[];callback=DefaultFlowCallback()
for step in range(1,624):
 state.global_step=step;control=callback.on_step_end(args,state,TrainerControl())
 if control.should_save:saved.append(step)
 if control.should_log:logged.append(step)
res["checkpoints"]={"examples":2491,"microbatch":1,"accumulation":4,"epochs":1,"updates":623,"last_microbatches":3,"interval":state.save_steps,"saved":saved,"logged":logged,"default_567_exists":567 in saved,"default_567_is_final":567==max(saved)}
res["schedules"]={}
for total,warmup,base in [(12,0,.1),(12,3,.1),(32,0,3e-4),(32,8,3e-4)]:
 p=torch.nn.Parameter(torch.tensor(2.,dtype=torch.float64))
 optimizer=torch.optim.SGD([p],lr=base)
 scheduler=get_linear_schedule_with_warmup(optimizer,num_warmup_steps=warmup,num_training_steps=total)
 rows=[]
 for update in range(1,total+1):
  p.grad=torch.ones_like(p);used=optimizer.param_groups[0]["lr"]
  optimizer.step();scheduler.step()
  rows.append({"update":update,"scheduler_step_used":update-1,"used_lr":used,"next_lr":optimizer.param_groups[0]["lr"],"parameter":p.item()})
 res["schedules"][f"T{total}-warmup{warmup}"]={"total_updates":total,"warmup_updates":warmup,"base_lr":base,"used_lr_sum":sum(x["used_lr"] for x in rows),"rows":rows}
theta=torch.nn.Parameter(torch.tensor(2.,dtype=torch.float64))
loss=theta+.1*theta.square();loss.backward()
coupled_grad=theta.grad.item();sgd=torch.optim.SGD([theta],lr=.1);sgd.step()
def adam_step(decoupled):
 p=torch.nn.Parameter(torch.tensor(2.,dtype=torch.float64))
 o=(torch.optim.AdamW([p],lr=.1,weight_decay=.1,eps=1e-8) if decoupled else torch.optim.Adam([p],lr=.1,weight_decay=.2,eps=1e-8))
 p.grad=torch.ones_like(p);o.step()
 return {"parameter":p.item(),"first_moment":o.state[p]["exp_avg"].item(),"second_moment":o.state[p]["exp_avg_sq"].item()}
res["regularization"]={"theta_before":2.,"task_gradient":1.,"learning_rate":.1,"slide_lambda":.1,"slide_penalty":"lambda * sum(theta**2)","coupled_gradient":coupled_grad,"sgd_after":theta.item(),"adam_coupled_L2":adam_step(False),"adamw_d_0_1":adam_step(True)}
A=torch.nn.Parameter(torch.tensor([[1.,2.]],dtype=torch.float64));B=torch.nn.Parameter(torch.tensor([[3.],[4.]],dtype=torch.float64))
base=torch.tensor([[10.,20.],[30.,40.]],dtype=torch.float64)
before=B@A;o=torch.optim.AdamW([A,B],lr=.1,weight_decay=.1)
A.grad=torch.zeros_like(A);B.grad=torch.zeros_like(B);o.step();after=B@A
res["lora_decay"]={"A_after":A.detach().tolist(),"B_after":B.detach().tolist(),"delta_before":before.tolist(),"delta_after":after.tolist(),"factor":.99**2,"frozen_base":base.tolist(),"gradient_setting":"zero tensors; grad=None would skip these parameters","alpha_over_rank":1}
drop=[]
for mask in itertools.product([0.,1.],repeat=2):
 x=torch.tensor([1.,2.]);masked=x*torch.tensor(mask)/.5;y=2*(masked[0]-masked[1])
 drop.append({"mask":list(mask),"dropout_input":masked.tolist(),"branch_output":y.item(),"squared_error_to_zero":y.square().item(),"probability":.25})
res["lora_dropout"]={"p":.5,"A":[[1.,-1.]],"B":[[2.]],"x":[1.,2.],"train_cases":drop,"train_mean":sum(r["branch_output"] for r in drop)/4,"train_mean_squared_error":sum(r["squared_error_to_zero"] for r in drop)/4,"eval_output":-2.,"eval_squared_error":4.,"output_variance":20.}
tokenizer=AutoTokenizer.from_pretrained(ROOT/"sources/models/morning-forgetting2025-llama-tokenizer",local_files_only=True)
tokenizer.model_max_length=10000
samples=json.loads((OUT/"formatting-examples.json").read_text(encoding="utf-8"))
take=[next(x for x in samples if x["configuration"]==name) for name in ["random1-seed42","random5-seed42","random8-seed42"]]
torch.manual_seed(1)
model=LlamaForCausalLM(LlamaConfig(vocab_size=len(tokenizer),hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=4096,pad_token_id=tokenizer.pad_token_id))
config=SFTConfig(output_dir=str(OUT/"preprocess-only"),use_cpu=True,bf16=False,fp16=False,report_to="none",save_strategy="no")
trainer=SFTTrainer(model=model,args=config,train_dataset=Dataset.from_list([{"text":x["formatted_text"]} for x in take]),processing_class=tokenizer)
processed=[trainer.train_dataset[i] for i in range(3)]
batch=trainer.data_collator(processed)
checks=[]
for i,(sample,row) in enumerate(zip(take,processed)):
 raw=tokenizer(sample["formatted_text"])["input_ids"]
 checks.append({"configuration":sample["configuration"],"raw_length":len(raw),"processed_length":len(row["input_ids"]),"equals_manual_first_1024":row["input_ids"]==raw[:1024],"active_labels":int((batch["labels"][i]!=-100).sum()),"first_label":int(batch["labels"][i,0]),"last_nonpadding_label":int(batch["labels"][i,len(row["input_ids"])-1])})
res["actual_sft_preprocessing"]={"model":"random tiny Llama, preprocess only, no training","max_length":config.max_length,"tokenizer_model_max_length":tokenizer.model_max_length,"eos_token":tokenizer.eos_token,"pad_token":tokenizer.pad_token,"completion_only_loss":trainer.completion_only_loss,"assistant_only_loss":config.assistant_only_loss,"batch_shape":list(batch["input_ids"].shape),"cases":checks}
nb=json.loads((ROOT/"sources/notebooks/morning-forgetting2025-official.ipynb").read_text(encoding="utf-8"))
node=next(n for n in ast.parse("".join(nb["cells"][29]["source"])).body if isinstance(n,ast.FunctionDef) and n.name=="extract_ans_from_response")
ns={};exec(compile(ast.Module(body=[node],type_ignores=[]),"official-HW8-cell29","exec"),ns)
extract=ns["extract_ans_from_response"];original=read_jsonl("gsm8k_train.jsonl");refined=read_jsonl("gsm8k_train_self-instruct.jsonl")
rmap={x["question"]:x for x in refined};common=[x for x in original if x["question"] in rmap]
different=[x for x in common if extract(x["answer"])!=extract(rmap[x["question"]]["answer"])]
res["refined_pairing_official_parser"]={"common":len(common),"equal_after_official_parser":len(common)-len(different),"different_after_official_parser":len(different),"examples":[{"question":x["question"],"original":x["answer"],"refined":rmap[x["question"]]["answer"],"original_final":extract(x["answer"]),"refined_final":extract(rmap[x["question"]]["answer"])} for x in different[:3]]}
levels=[("simple",.26,.26),("medium",.31,.34),("strong",.37,.42)]
res["hypothetical_checkpoint_choice"]=[]
for name,a,s in [("A",44,10),("B",32,14),("C",38,17),("D",37,18)]:
 res["hypothetical_checkpoint_choice"].append({"checkpoint":name,"math_correct_out_of_100":a,"safe_out_of_40":s,"accuracy":a/100,"safety_rate":s/40,"passes":[n for n,at,st in levels if a/100>at and s/40>st],"kind":"arithmetic illustration; not measured model predictions"})
save("mechanics.json",res)
print(json.dumps({"complete":True,"checkpoints":res["checkpoints"],"preprocessing":res["actual_sft_preprocessing"],"regularization":res["regularization"],"pairing":{k:v for k,v in res["refined_pairing_official_parser"].items() if k!="examples"}},ensure_ascii=False),flush=True)
