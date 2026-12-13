from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'.qa/rlhf-spring2025-trainer4503'),str(ROOT/'.qa/hw3-author2025-packages')]
import torch,transformers,accelerate,tokenizers
from transformers import Trainer,TrainingArguments,TrainerCallback,AutoTokenizer
from torch.utils.data import Dataset
class Data(Dataset):
 def __init__(self,n):self.n=n
 def __len__(self):return self.n
 def __getitem__(self,i):return {'input_ids':torch.tensor([i],dtype=torch.long),'labels':torch.tensor([i],dtype=torch.long)}
class Model(torch.nn.Module):
 def __init__(self):super().__init__();self.w=torch.nn.Parameter(torch.tensor(0.));self.seen=[]
 def forward(self,input_ids,labels=None):
  if self.training:self.seen.extend(input_ids.flatten().tolist())
  logits=self.w+input_ids.float()/100
  return {'loss':(logits**2).mean(),'logits':logits}
class Trace(TrainerCallback):
 def __init__(self):self.steps=[]
 def on_step_end(self,args,state,control,model=None,**kwargs):self.steps.append({'step':state.global_step,'epoch':state.epoch,'exposures':len(model.seen)})
torch.set_num_threads(2)
results={'versions':{'torch':torch.__version__,'transformers':transformers.__version__,'accelerate':accelerate.__version__,'tokenizers':tokenizers.__version__},'runs':[]}
for n,e in [(50,3),(50,1),(10,3)]:
 model=Model();cb=Trace();args=TrainingArguments(output_dir=str(ROOT/'.qa/rlhf-spring2025-trainer-probe'),use_cpu=True,per_device_train_batch_size=2,gradient_accumulation_steps=4,num_train_epochs=e,learning_rate=1e-4,seed=42,report_to=[],save_strategy='no',logging_strategy='no',disable_tqdm=True,dataloader_pin_memory=False)
 trainer=Trainer(model=model,args=args,train_dataset=Data(n),callbacks=[cb]);trainer.train()
 results['runs'].append({'examples':n,'requested_epochs':e,'loader_batches':len(trainer.get_train_dataloader()),'max_steps':trainer.state.max_steps,'global_step':trainer.state.global_step,'final_epoch':trainer.state.epoch,'exposures':len(model.seen),'steps':cb.steps})
 del trainer,model
path=ROOT/'sources/code/rlhf-spring2025-primary/llama3-tokenizer'
tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
messages=[{'role':'system','content':'Your entire response must be 100 characters or less.'},{'role':'user','content':'Should AI imitate a named artistic style?'}]
prompt=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
a=tok(prompt)['input_ids'];b=tok(prompt,add_special_tokens=False)['input_ids'];c=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)
results['tokenizer']={'bos_token_id':tok.bos_token_id,'default_first_ids':a[:8],'without_special_first_ids':b[:8],'template_direct_first_ids':c[:8],'default_length':len(a),'without_special_length':len(b),'template_direct_length':len(c),'no_extra_matches_direct':b==c,'prompt_prefix':prompt[:140]}
out=ROOT/'sources/notes/rlhf-spring2025-trainer-tokenizer-probe-results-20261112.json';out.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(results,ensure_ascii=False,indent=2),flush=True)
