"""Follow the official 2025 HW8 LoRA config and inspect special-token training.
CPU toy model; no pretrained weights are downloaded.
"""
from pathlib import Path
import ast, json, sys
ROOT=Path(__file__).resolve().parents[1]
for rel in [".qa/morning-transformer2026-python-deps",".qa/finetuning-deps",".qa/morning-forgetting2026-python-deps"]:
 sys.path.insert(0,str(ROOT/rel))
import torch, transformers, peft, trl
from transformers import AutoTokenizer,LlamaConfig,LlamaForCausalLM
from peft import LoraConfig,get_peft_model
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
torch.manual_seed(42);torch.set_num_threads(1)
nb=json.loads((ROOT/"sources/notebooks/morning-forgetting2025-official.ipynb").read_text(encoding="utf-8"))
config_call=next(n.value for n in ast.parse("".join(nb["cells"][13]["source"])).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="peft_config" for t in n.targets))
kwargs={x.arg:ast.literal_eval(x.value) for x in config_call.keywords}
tokenizer=AutoTokenizer.from_pretrained(ROOT/"sources/models/morning-forgetting2025-llama-tokenizer",local_files_only=True)
if tokenizer.pad_token is None:tokenizer.add_special_tokens({"pad_token":"[PAD]"})
cfg=LlamaConfig(vocab_size=len(tokenizer),hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,tie_word_embeddings=True,pad_token_id=tokenizer.pad_token_id)
cfg._attn_implementation="eager"
model=get_peft_model(LlamaForCausalLM(cfg),LoraConfig(**kwargs)).eval()
trainable=[{"name":n,"shape":list(p.shape),"numel":p.numel()} for n,p in model.named_parameters() if p.requires_grad]
embedding=model.get_input_embeddings().weight
head=model.get_output_embeddings().weight
special_id=tokenizer.convert_tokens_to_ids("<|eot_id|>")
ids=torch.tensor([[tokenizer.bos_token_id,10,11,special_id]])
collator=DataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id,completion_only_loss=False)
batch=collator([{"input_ids":ids[0].tolist()}])
# Isolate the final eot target to check its gradient path.
labels=ids.clone();labels[:,:-1]=-100
out=model(input_ids=ids,labels=labels,use_cache=False)
out.loss.backward()
adapter_gradients=[{"name":n,"norm":float(p.grad.norm())} for n,p in model.named_parameters() if p.requires_grad and p.grad is not None]
res={"environment":{"torch":torch.__version__,"transformers":transformers.__version__,"peft":peft.__version__,"trl":trl.__version__,"seed":42,"threads":1},
"official_notebook":"sources/notebooks/morning-forgetting2025-official.ipynb","official_cell_zero_based":13,
"lora_config":kwargs,"toy_model":{"layers":1,"hidden_size":16,"intermediate_size":32,"heads":2,"vocab_size":len(tokenizer),"quantized":False},
"input_embedding_requires_grad":embedding.requires_grad,"lm_head_requires_grad":head.requires_grad,"embedding_and_head_tied":embedding is head,
"trainable_parameters":trainable,"trainable_elements":sum(x["numel"] for x in trainable),
"special_token":{"text":"<|eot_id|>","id":special_id,"tokenizer_eos":tokenizer.eos_token,"tokenizer_eos_id":tokenizer.eos_token_id},
"collator_input_ids":batch["input_ids"].tolist(),"collator_labels":batch["labels"].tolist(),
"isolated_eot_example":{"input_ids":ids.tolist(),"labels":labels.tolist(),"loss":float(out.loss.detach()),"embedding_gradient_is_none":embedding.grad is None,"lm_head_gradient_is_none":head.grad is None,"nonzero_adapter_gradient_tensors":sum(x["norm"]>0 for x in adapter_gradients),"adapter_gradient_norms":adapter_gradients},
"interpretation":"The official seven projection modules receive LoRA adapters. Base embedding and head remain frozen. A retained end-of-turn target contributes loss and gradients to the trainable adapters."}
dest=ROOT/"sources/notes/post2025-special-token-trainability-results.json"
dest.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({k:res[k] for k in ["environment","lora_config","input_embedding_requires_grad","lm_head_requires_grad","trainable_elements","special_token","collator_labels"]},ensure_ascii=False))
print(json.dumps(res["isolated_eot_example"],ensure_ascii=False))
