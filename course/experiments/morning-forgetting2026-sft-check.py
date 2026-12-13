from pathlib import Path
import sys, json, time
ROOT=Path(__file__).resolve().parents[1]
for rel in [".qa/morning-transformer2026-python-deps",".qa/finetuning-deps",".qa/morning-forgetting2026-python-deps"]:
    sys.path.insert(0,str(ROOT/rel))
import torch, transformers, peft, trl, datasets
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, LlamaConfig, LlamaForCausalLM
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
torch.set_num_threads(2)
torch.manual_seed(1126)
out=ROOT/"experiments/output/morning-forgetting2026"
out.mkdir(parents=True,exist_ok=True)
vocab={w:i for i,w in enumerate(["[PAD]","[UNK]","[BOS]","[EOS]","Q",":","A","one","two","three","four","five","plus"])}
backend=Tokenizer(WordLevel(vocab=vocab,unk_token="[UNK]"))
backend.pre_tokenizer=Whitespace()
tok=PreTrainedTokenizerFast(tokenizer_object=backend,pad_token="[PAD]",unk_token="[UNK]",bos_token="[BOS]",eos_token="[EOS]")
model=LlamaForCausalLM(LlamaConfig(vocab_size=len(tok),hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=64,bos_token_id=2,eos_token_id=3,pad_token_id=0))
ds=datasets.Dataset.from_dict({"text":["Q: two plus three A: five [EOS]","Q: one plus two A: three [EOS]"]})
cfg=SFTConfig(output_dir=str(out/"tiny-sft"),use_cpu=True,bf16=False,fp16=False,max_steps=1,per_device_train_batch_size=2,gradient_accumulation_steps=1,optim="adamw_torch",learning_rate=2e-4,lr_scheduler_type="linear",max_length=32,dataset_text_field="text",dataset_num_proc=1,report_to="none",save_strategy="no",logging_steps=1,disable_tqdm=True,dataloader_num_workers=0,seed=1126,data_seed=1126)
lc=LoraConfig(r=8,lora_alpha=16,lora_dropout=0,bias="none",task_type="CAUSAL_LM",target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
trainer=SFTTrainer(model=model,args=cfg,train_dataset=ds,processing_class=tok,peft_config=lc)
batch=next(iter(trainer.get_train_dataloader()))
full_tokens=tok.convert_ids_to_tokens(batch["input_ids"][0].tolist())
full_labels=batch["labels"][0].tolist()
fit=trainer.train()
collator=DataCollatorForLanguageModeling(pad_token_id=0)
masked=collator([{"input_ids":[4,5,8,6,5,11,3],"completion_mask":[0,0,0,0,0,1,1]},{"input_ids":[4,5,7,6,5,9],"completion_mask":[0,0,0,0,0,1]}])
assert all(v>=0 for v in full_labels)
assert masked["labels"].tolist()==[[-100,-100,-100,-100,-100,11,3],[-100,-100,-100,-100,-100,9,-100]]
res={"environment":{"torch":torch.__version__,"transformers":transformers.__version__,"peft":peft.__version__,"trl":trl.__version__,"datasets":datasets.__version__},"full_text":{"tokens":full_tokens,"labels":full_labels,"trainable_label_tokens":int((batch["labels"]!=-100).sum())},"completion_example":{"input_ids":masked["input_ids"].tolist(),"attention_mask":masked["attention_mask"].tolist(),"labels":masked["labels"].tolist()},"trainer_one_update":{"global_step":fit.global_step,"loss":fit.training_loss,"metrics":fit.metrics}}
(out/"sft-mask-check.json").write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(res,ensure_ascii=False),flush=True)
