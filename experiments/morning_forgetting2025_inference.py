"""Trace the official checkpoint references with real local LoRA weights."""
from pathlib import Path
import ast,json,sys,warnings
ROOT=Path(__file__).resolve().parents[1]
for rel in [".qa/morning-transformer2026-python-deps",".qa/finetuning-deps",".qa/morning-forgetting2026-python-deps"]:
 sys.path.insert(0,str(ROOT/rel))
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,pipeline
from peft import LoraConfig,get_peft_model,PeftModel,set_peft_model_state_dict
from peft.utils.save_and_load import load_peft_weights
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/morning-forgetting2025"
MODEL=ROOT/"sources/models/morning-genaiprinciples2026-smollm2-135m-instruct"
torch.set_num_threads(2)
tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
base=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,torch_dtype=torch.float32)
cfg=LoraConfig.from_pretrained(OUT/"warmup-0/checkpoint-32")
peft_model=get_peft_model(base,cfg)
set_peft_model_state_dict(peft_model,load_peft_weights(OUT/"warmup-0/checkpoint-32",device="cpu"))
peft_model.eval()
generator=pipeline("text-generation",model=base,tokenizer=tok,device=-1,pad_token_id=tok.eos_token_id)
inputs=tok("Q: A bag holds 8 apples. We eat 3. How many are left?\nA:",return_tensors="pt")
with torch.no_grad():before=generator.model(**inputs).logits[:,-1,:].clone()
before_reference={"generator_is_base":generator.model is base,"generator_class":type(generator.model).__name__,"peft_model_class":type(peft_model).__name__}
with warnings.catch_warnings(record=True) as caught:
 warnings.simplefilter("always")
 pipeline.model=PeftModel.from_pretrained(base,OUT/"warmup-0/checkpoint-8",torch_dtype=torch.float32)
 pipeline.model.eval()
with torch.no_grad():after=generator.model(**inputs).logits[:,-1,:].clone()
actual={"references_before":before_reference,
 "generator_is_base_after":generator.model is base,
 "generator_is_pipeline_function_model":generator.model is pipeline.model,
 "pipeline_model_base_is_generator":pipeline.model.base_model.model is generator.model,
 "max_next_token_logit_change":float((after-before).abs().max()),
 "warnings":[str(w.message) for w in caught],
 "interpretation":"The function attribute does not redirect generator.model. Here PeftModel.from_pretrained mutates the same base object, so the existing generator nevertheless sees changed LoRA weights."}
del generator,peft_model,base
delattr(pipeline,"model")
fresh=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,torch_dtype=torch.float32)
chosen=PeftModel.from_pretrained(fresh,OUT/"warmup-0/checkpoint-8",torch_dtype=torch.float32)
chosen.eval()
fixed=pipeline("text-generation",model=chosen,tokenizer=tok,device=-1,pad_token_id=tok.eos_token_id)
with torch.no_grad():clean=fixed.model(**inputs).logits[:,-1,:]
actual["clean_load"]={"generator_is_chosen_peft_model":fixed.model is chosen,
 "difference_from_shared_base_checkpoint8":float((clean-after).abs().max()),
 "adapter_source":str(OUT/"warmup-0/checkpoint-8")}
nb=json.loads((ROOT/"sources/notebooks/morning-forgetting2025-official.ipynb").read_text(encoding="utf-8"))
source="".join(nb["cells"][29]["source"])
tree=ast.parse(source)
fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="extract_ans_from_response")
namespace={}
exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),"official-parser","exec"),namespace)
values=["A: 48+24=72\n#### 72","#### $1,000","#### 72g","#### 72.0","#### 72 apples","72","Let's end with '####'.","#### 10\nI mean #### 12"]
actual["official_parser_cases"]=[{"raw":s,"parsed":namespace["extract_ans_from_response"](s)} for s in values]
actual["model"]="HuggingFaceTB/SmolLM2-135M-Instruct"
actual["purpose"]="Trace aliasing and parser behavior using actual saved CPU adapters; no training or leaderboard submission."
(OUT/"inference-wiring.json").write_text(json.dumps(actual,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(actual,ensure_ascii=False,indent=2))
