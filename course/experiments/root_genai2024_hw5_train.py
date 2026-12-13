"""Small actual LoRA run on the course Tang-poem data; base weights are read only."""
from pathlib import Path
import sys,json,argparse,time,re,math
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.qa/root-hw5-438site'))
sys.path.append(str(ROOT/'.qa/finetuning-deps'))
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,set_seed
from peft import LoraConfig,get_peft_model,PeftModel
torch.set_num_threads(4)
MODEL=ROOT/'sources/models/genai2024-hw2-qwen2.5-0.5b-instruct'
DATA=ROOT/'sources/data/root-genai2024-hw5'
SYSTEM='你是一位擅長寫唐詩的助手。接續題目中的詩句，直接寫詩。'
def split_lines(text):
 return [s for s in re.split(r'[，。！？；、\n\r]+',text) if s.strip()]
def form(text):
 lines=split_lines(text)
 lengths=[len(re.findall(r'[\u3400-\u9fff]',s)) for s in lines]
 return {'lines':lines,'lengths':lengths,'line_count':len(lines),'uniform_5_or_7':len(lines) in [4,8] and len(set(lengths))==1 and lengths[0] in [5,7]}
def make_example(tok,row,cutoff):
 msgs=[{'role':'system','content':SYSTEM},{'role':'user','content':row['instruction']+'\n'+row['input']}]
 prefix=tok.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True)
 full=tok.apply_chat_template(msgs+[{'role':'assistant','content':row['output']}],tokenize=True,add_generation_prompt=False)
 if full[:len(prefix)]!=prefix:raise ValueError('The adopted chat template does not preserve the prompt prefix')
 ids=full[:cutoff];labels=[-100]*min(len(prefix),len(ids))+ids[len(prefix):]
 return {'input_ids':torch.tensor([ids]),'attention_mask':torch.ones(1,len(ids),dtype=torch.long),'labels':torch.tensor([labels]),'prompt_tokens':len(prefix),'total_tokens':len(full),'answer_targets':sum(x!=-100 for x in labels)}
def loss_on(model,examples):
 total=0.;count=0
 model.eval()
 with torch.no_grad():
  for e in examples:
   n=int((e['labels'][:,1:]!=-100).sum())
   if not n:continue
   loss=model(**{k:e[k] for k in ['input_ids','attention_mask','labels']}).loss
   total+=float(loss)*n;count+=n
 return {'token_mean_loss':total/count,'targets':count,'samples':len(examples)}
def generate(model,tok,rows,seed,max_new_tokens=80):
 model.eval();answers=[]
 for i,(tag,row) in enumerate(rows):
  msgs=[{'role':'system','content':SYSTEM},{'role':'user','content':row['instruction']+'\n'+row['input']}]
  enc=tok.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True,return_tensors='pt')
  set_seed(seed+i)
  with torch.no_grad():
   output=model.generate(input_ids=enc,attention_mask=torch.ones_like(enc),do_sample=False,max_new_tokens=max_new_tokens,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,use_cache=True,repetition_penalty=1.0)
  text=tok.decode(output[0,enc.shape[1]:],skip_special_tokens=True)
  answers.append({'tag':tag,'input':row['input'],'completion':text,'combined':row['input']+text,'generated_tokens':output.shape[1]-enc.shape[1],'ended_eos':int(output[0,-1])==tok.eos_token_id,'format':form(row['input']+text)})
  print(json.dumps({'stage':'generate','tag':tag,'completion':text},ensure_ascii=False),flush=True)
 return answers
def run(output,steps=24,lr=3e-4,seed=42,n_train=64,cutoff=192,accum=2):
 output=Path(output);output.mkdir(parents=True,exist_ok=True);started=time.monotonic();set_seed(seed)
 tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
 if tok.pad_token_id is None:tok.pad_token=tok.eos_token
 raw=json.loads((DATA/'Tang_training_data.json').read_text(encoding='utf-8'));tests=json.loads((DATA/'Tang_testing_data.json').read_text(encoding='utf-8'))
 train=[make_example(tok,r,cutoff) for r in raw[:n_train]]
 heldout=[make_example(tok,r,cutoff) for r in raw[n_train:n_train+8]]
 if any(e['answer_targets']==0 for e in train+heldout):raise ValueError('Increase cutoff to include a continuation target')
 model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,torch_dtype=torch.float32,attn_implementation='eager')
 model.config.use_cache=False
 config=LoraConfig(r=8,lora_alpha=16,target_modules=['q_proj','k_proj','v_proj','o_proj','up_proj','gate_proj','down_proj'],lora_dropout=0.0,bias='none',task_type='CAUSAL_LM')
 model=get_peft_model(model,config)
 params={'base_plus_adapter':sum(p.numel() for p in model.parameters()),'trainable':sum(p.numel() for p in model.parameters() if p.requires_grad)}
 eval_rows=[('train_0',raw[0]),('heldout_'+str(n_train),raw[n_train]),('official_test_12',tests[11]),('new_couplet',{'instruction':raw[0]['instruction'],'input':'春雨敲窗細，孤燈照卷明。'})]
 initial={'train':loss_on(model,train[:8]),'heldout':loss_on(model,heldout),'answers':generate(model,tok,eval_rows,seed)}
 print(json.dumps({'stage':'initial','params':params,'train_loss':initial['train'],'heldout_loss':initial['heldout']},ensure_ascii=False),flush=True)
 optimiser=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=0.0)
 generator=torch.Generator().manual_seed(seed);order=torch.randperm(n_train,generator=generator).tolist();cursor=0;exposures=[];history=[]
 for step in range(steps):
  model.train();optimiser.zero_grad(set_to_none=True);ls=[];seen=[]
  for micro in range(accum):
   if cursor==len(order):order=torch.randperm(n_train,generator=generator).tolist();cursor=0
   idx=order[cursor];cursor+=1;e=train[idx];seen.append(idx);exposures.append(idx)
   loss=model(**{k:e[k] for k in ['input_ids','attention_mask','labels']}).loss
   (loss/accum).backward();ls.append(float(loss.detach()))
  grad_norm=float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0));optimiser.step()
  row={'step':step+1,'microbatch_mean_loss':sum(ls)/len(ls),'training_indices':seen,'preclip_gradient_norm':grad_norm,'lr':lr};history.append(row)
  print(json.dumps({'stage':'update',**row,'elapsed':round(time.monotonic()-started,2)},ensure_ascii=False),flush=True)
 final={'train':loss_on(model,train[:8]),'heldout':loss_on(model,heldout),'answers':generate(model,tok,eval_rows,seed)}
 adapter=output/'adapter';model.save_pretrained(adapter,safe_serialization=True)
 result={'model':'Qwen/Qwen2.5-0.5B-Instruct','runtime':{'torch':str(torch.__version__),'transformers':__import__('transformers').__version__,'peft':__import__('peft').__version__,'device':'CPU','dtype':'float32','threads':4},'settings':{'steps':steps,'lr':lr,'seed':seed,'n_train':n_train,'cutoff':cutoff,'microbatch_size':1,'gradient_accumulation':accum,'rank':8,'alpha':16,'dropout':0.,'scheduler':'constant','labels':'response-only','decoding':'greedy','max_new_tokens':80},'parameters':params,'training_indices':list(range(n_train)),'heldout_indices':list(range(n_train,n_train+8)),'exposure_order':exposures,'history':history,'initial':initial,'final':final,'sample_lengths':[{'prompt_tokens':e['prompt_tokens'],'total_tokens':e['total_tokens'],'answer_targets':e['answer_targets']} for e in train],'elapsed_seconds':round(time.monotonic()-started,2),'adapter_path':adapter.as_posix()}
 (output/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 # A fresh base load plus the saved adapter must reproduce the actual trained logits.
 probe=train[0]['input_ids'];model.eval()
 with torch.no_grad():reference=model(input_ids=probe,attention_mask=torch.ones_like(probe)).logits[:,-1].detach().clone()
 del model
 base=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,torch_dtype=torch.float32,attn_implementation='eager')
 restored=PeftModel.from_pretrained(base,str(adapter));restored.eval()
 with torch.no_grad():observed=restored(input_ids=probe,attention_mask=torch.ones_like(probe)).logits[:,-1]
 result['adapter_reload']={'probe_input':raw[0]['input'],'max_abs_logit_difference':float((reference-observed).abs().max())}
 (output/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'stage':'complete','path':(output/'results.json').as_posix(),'initial':{k:v for k,v in initial.items() if k!='answers'},'final':{k:v for k,v in final.items() if k!='answers'},'reload':result['adapter_reload'],'elapsed':result['elapsed_seconds']},ensure_ascii=False),flush=True)
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',default='experiments/root_genai2024_hw5/local-default');p.add_argument('--steps',type=int,default=24);p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--seed',type=int,default=42);p.add_argument('--n-train',type=int,default=64);p.add_argument('--cutoff',type=int,default=192);p.add_argument('--accum',type=int,default=2);a=p.parse_args()
 run(ROOT/a.output,a.steps,a.lr,a.seed,a.n_train,a.cutoff,a.accum)
