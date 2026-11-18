from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.qa/root-hw5-438site'));sys.path.append(str(ROOT/'.qa/finetuning-deps'))
import torch
from transformers import Trainer,TrainingArguments,TrainerCallback
torch.set_num_threads(2)
class Rows(torch.utils.data.Dataset):
 def __init__(self,n):self.n=n
 def __len__(self):return self.n
 def __getitem__(self,i):return {'input_ids':torch.tensor([i]),'labels':torch.tensor([float(i%5)])}
class Tiny(torch.nn.Module):
 def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.tensor([.1]));self.seen=[]
 def forward(self,input_ids,labels):
  if self.training:self.seen.extend(input_ids[:,0].tolist())
  pred=self.weight.expand_as(labels);loss=((pred-labels)**2).mean()
  return {'loss':loss,'logits':pred}
class Clock(TrainerCallback):
 def __init__(self):self.used_lr=[]
 def on_step_begin(self,args,state,control,optimizer=None,**kwargs):self.used_lr.append(optimizer.param_groups[0]['lr'])
def run(n,out):
 model=Tiny();clock=Clock()
 args=TrainingArguments(output_dir=str(out),per_device_train_batch_size=4,gradient_accumulation_steps=4,num_train_epochs=1,warmup_steps=50,learning_rate=3e-4,save_strategy='steps',save_steps=65,save_total_limit=3,report_to=[],disable_tqdm=True,logging_strategy='no',use_cpu=True,seed=42,dataloader_pin_memory=False)
 trainer=Trainer(model=model,args=args,train_dataset=Rows(n),callbacks=[clock]);trainer.train()
 checkpoints=sorted([int(p.name.split('-')[-1]) for p in out.glob('checkpoint-*') if p.is_dir()])
 return {'n':n,'global_step':trainer.state.global_step,'epochs_at_stop':trainer.state.epoch,'microbatches_seen':len(model.seen)//4,'sample_exposures':len(model.seen),'unique_rows_seen':len(set(model.seen)),'unseen_indices':sorted(set(range(n))-set(model.seen)),'checkpoints_retained':checkpoints,'latest_saved_step':checkpoints[-1] if checkpoints else None,'used_learning_rates':clock.used_lr}
if __name__=='__main__':
 out=ROOT/'experiments/root_genai2024_hw5/trainer-clock';out.mkdir(parents=True,exist_ok=True)
 results=[run(n,out/str(n)) for n in [1040,5000]]
 p=out/'results.json';p.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps([{k:v for k,v in x.items() if k!='used_learning_rates'} for x in results],ensure_ascii=False))
