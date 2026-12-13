"""Replay GenAI2024 HW5 with its official tokenizer and Transformers 4.38.2."""
from pathlib import Path
import sys,json,ast,argparse,math,collections,contextlib,io,os,re
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.qa/root-hw5-438site'))
import torch,numpy as np,transformers
from transformers import AutoTokenizer,DataCollatorForLanguageModeling,GenerationConfig,get_linear_schedule_with_warmup
from transformers.generation.logits_process import TemperatureLogitsWarper,TopKLogitsWarper,TopPLogitsWarper,NoRepeatNGramLogitsProcessor
torch.set_num_threads(4)
DATA=ROOT/'sources/data/root-genai2024-hw5'
def prompt(row):
 return '[INST] <<SYS>>\nYou are a helpful assistant and good at writing Tang poem. 你是一個樂於助人的助手且擅長寫唐詩。\n<</SYS>>\n\n'+row['instruction']+'\n'+row['input']+'\n[/INST]'
def run(cutoff=256,temperature=.1,top_p=.3):
 rows=json.loads((DATA/'Tang_training_data.json').read_text(encoding='utf-8'))
 tests=json.loads((DATA/'Tang_testing_data.json').read_text(encoding='utf-8'))
 tok=AutoTokenizer.from_pretrained(str(ROOT/'sources/models/root-genai2024-hw5-breeze-tokenizer'),local_files_only=True,add_eos_token=True);tok.pad_token_id=0
 nb=json.loads((ROOT/'sources/notebooks/root-genai2024-hw5-official.ipynb').read_text(encoding='utf-8'))
 source=''.join(nb['cells'][18]['source']);tree=ast.parse(source)
 fn=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='generate_training_data'][0]
 scope={'tokenizer':tok,'CUTOFF_LEN':cutoff};exec(compile(ast.Module(body=[fn],type_ignores=[]),'official_cell18','exec'),scope)
 helper=scope['generate_training_data'];examples=[helper(r) for r in rows[:4]]
 batch=DataCollatorForLanguageModeling(tok,mlm=False)(examples)
 padded=examples[0];raw=tok(prompt(rows[0])+' '+rows[0]['output']+'</s>')['input_ids']
 inference_tok=AutoTokenizer.from_pretrained(str(ROOT/'sources/models/root-genai2024-hw5-breeze-tokenizer'),local_files_only=True)
 pids=tok(prompt(rows[0]))['input_ids'];inferids=inference_tok(prompt(rows[0]))['input_ids']
 prompts=[prompt(r) for r in rows]
 allids=tok([p+' '+r['output']+'</s>' for p,r in zip(prompts,rows)],add_special_tokens=True)['input_ids']
 promptids=tok(prompts,add_special_tokens=True)['input_ids']
 lengths=np.array([len(x) for x in allids]);plens=np.array([len(x) for x in promptids])
 # The literal EOS and automatically added EOS both occupy positions in the full sequence.
 masks={'cutoff':cutoff,'helper_scored':sum(x!=-100 for x in padded['labels']),'collator_scored':int((batch['labels'][0]!=-100).sum()),'causal_shift_scored':int((batch['labels'][0,1:]!=-100).sum()),'all_attention_ones':all(x==1 for x in padded['attention_mask']),'padding_positions':sum(x==0 for x in padded['input_ids']),'input_ids':padded['input_ids'],'helper_labels':padded['labels'],'collator_labels':batch['labels'][0].tolist(),'tokens':tok.convert_ids_to_tokens(padded['input_ids']),'raw_ids':raw,'raw_length':len(raw),'raw_eos_positions':[i for i,t in enumerate(raw) if t==tok.eos_token_id],'prompt_train_ids':pids,'prompt_inference_ids':inferids,'prompt_length_train':len(pids),'prompt_length_inference':len(inferids),'add_eos_train':tok.add_eos_token,'add_eos_inference':inference_tok.add_eos_token}
 stats={'records':len(rows),'instruction_counts':dict(collections.Counter(r['instruction'] for r in rows)),'input_length_chars':dict(collections.Counter(len(r['input']) for r in rows)),'output_lengths_chars':[len(r['output']) for r in rows],'token_lengths':lengths.tolist(),'prompt_token_lengths':plens.tolist(),'length_quantiles':dict(zip(['min','p25','p50','p75','p95','max'],map(float,np.quantile(lengths,[0,.25,.5,.75,.95,1])))),'unknown_nonpadding_tokens':sum(x.count(0) for x in allids),'cutoffs':{str(n):{'over_length':int((lengths>n).sum()),'prompt_reaches_cutoff':int((plens>=n).sum())} for n in [128,256,512]},'prefix_subsets':{},'official_test_prefix_in_training':[]}
 for n in [1040,5000,len(rows)]:
  part=rows[:n];stats['prefix_subsets'][str(n)]={'first':part[0]['input'],'last':part[-1]['input'],'over_256':int((lengths[:n]>256).sum())}
 for i,t in enumerate(tests):
  ix=[j for j,r in enumerate(rows) if r['input']==t['input']]
  stats['official_test_prefix_in_training'].append({'test_index':i+1,'training_indices':ix})
 sched=[]
 for total in [65,312]:
  par=torch.nn.Parameter(torch.tensor(0.));optim=torch.optim.SGD([par],lr=3e-4);scheduler=get_linear_schedule_with_warmup(optim,50,total)
  lrs=[]
  for step in range(total):
   lrs.append(optim.param_groups[0]['lr']);optim.step();scheduler.step()
  sched.append({'updates':total,'warmup':50,'used_learning_rates':lrs,'post_final_lr':optim.param_groups[0]['lr']})
 # Apply the same warper order as generation: temperature, top-k, then top-p.
 logits=torch.tensor([[2.0,1.8,1.5,1.0,.3,-.2]],dtype=torch.float32);prefix=torch.tensor([[1,2,3,1,2]])
 no_repeat=NoRepeatNGramLogitsProcessor(3)(prefix,logits.clone())
 stages=[];x=no_repeat
 stages.append({'stage':'no_repeat_ngram_3','probs':x.softmax(-1)[0].tolist(),'retained':torch.where(torch.isfinite(x[0]))[0].tolist()})
 for label,warper in [('temperature',TemperatureLogitsWarper(temperature)),('top_k_50',TopKLogitsWarper(50)),('top_p',TopPLogitsWarper(top_p))]:
  x=warper(prefix,x);stages.append({'stage':label,'probs':x.softmax(-1)[0].tolist(),'retained':torch.where(torch.isfinite(x[0]))[0].tolist()})
 cfg=json.loads((ROOT/'sources/models/root-genai2024-hw5-breeze-tokenizer/config.json').read_text(encoding='utf-8'))
 h=cfg['hidden_size'];inner=cfg['intermediate_size'];layers=cfg['num_hidden_layers'];kv=h//cfg['num_attention_heads']*cfg['num_key_value_heads'];rank=8
 sizes={'q_proj':[h,h],'k_proj':[h,kv],'v_proj':[h,kv],'o_proj':[h,h],'up_proj':[h,inner],'gate_proj':[h,inner],'down_proj':[inner,h]}
 params={k:rank*(a+b)*layers for k,(a,b) in sizes.items()}
 return {'versions':{'torch':str(torch.__version__),'transformers':transformers.__version__},'settings':{'cutoff':cutoff,'temperature':temperature,'top_p':top_p,'top_k_default':GenerationConfig().top_k},'mask':masks,'data':stats,'schedules':sched,'sampling':{'logits':logits[0].tolist(),'prefix':prefix[0].tolist(),'stages':stages},'lora':{'rank':rank,'alpha':16,'scaling':2,'layers':layers,'module_sizes':sizes,'parameters_by_module':params,'total':sum(params.values())}}
def score_cases(destination):
 nb=json.loads((ROOT/'sources/notebooks/root-genai2024-hw5-score-official.ipynb').read_text(encoding='utf-8'))
 original=''.join(nb['cells'][2]['source']);code='\n'.join(l for l in original.splitlines() if not l.startswith('!'))
 tests=json.loads((DATA/'Tang_testing_data.json').read_text(encoding='utf-8'));gts=(DATA/'Tang_testing_gt.txt').read_text(encoding='utf-8').splitlines()
 out=[]
 for name,passed,overlap,fence in [('zero',0,0,''),('one',1,0,''),('two',2,0,''),('nine',9,0,''),('ten',10,0,''),('all',15,0,''),('seven_original',10,7,''),('eight_original',10,8,''),('json_language_tag',10,0,'json')]:
  folder=destination/name;(folder/'GenAI-Hw5').mkdir(parents=True,exist_ok=True)
  for file in ['Tang_testing_data.json','Tang_testing_gt.txt']:(folder/'GenAI-Hw5'/file).write_text((DATA/file).read_text(encoding='utf-8'),encoding='utf-8')
  poems='\n'.join(f"{i+1}. "+t['input']+(gts[i].split('\t')[0]+'。' if i<overlap else '春風吹碧水，山月照歸人。') for i,t in enumerate(tests))
  scores={str(i+1):{'content':7 if i<passed else 6,'format':8 if i<passed else 7} for i in range(15)}
  evaluation='Final scores:\n'+'\x60'*3+fence+'\n'+json.dumps(scores,ensure_ascii=False)+'\n'+'\x60'*3
  history={'history':[{'messages':[{'content':poems},{'content':evaluation}]}]}
  (folder/'demo.json').write_text(json.dumps(history,ensure_ascii=False),encoding='utf-8')
  old=os.getcwd();cap=io.StringIO();err=None;scope={'student_ID':'demo'}
  try:
   os.chdir(folder)
   with contextlib.redirect_stdout(cap):exec(compile(code,'official_score_cell2','exec'),scope)
  except Exception as exc:err=f'{type(exc).__name__}: {exc}'
  finally:os.chdir(old)
  out.append({'name':name,'synthetic_fixture':True,'passing_poems':passed,'original_continuation_poems':overlap,'output':cap.getvalue(),'error':err,'count':scope.get('cnt'),'gt_overlap_count':scope.get('gtOverlapCnt')})
 return out
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--cutoff',type=int,default=256);ap.add_argument('--temperature',type=float,default=.1);ap.add_argument('--top-p',type=float,default=.3);ap.add_argument('--output',default='experiments/root_genai2024_hw5/mechanics-default.json');args=ap.parse_args()
 path=ROOT/args.output;path.parent.mkdir(parents=True,exist_ok=True);result=run(args.cutoff,args.temperature,args.top_p);result['score_cases']=score_cases(path.parent/'score-fixtures')
 path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'output':path.as_posix(),'settings':result['settings'],'mask':{k:v for k,v in result['mask'].items() if not isinstance(v,list)},'records':result['data']['records'],'quantiles':result['data']['length_quantiles'],'cutoffs':result['data']['cutoffs'],'lora':result['lora']['total'],'score_cases':result['score_cases']},ensure_ascii=False))
