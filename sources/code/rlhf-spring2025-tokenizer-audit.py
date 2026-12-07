from pathlib import Path
import sys,json,ast,re,logging
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'.qa/rlhf-spring2025-trainer4503'),str(ROOT/'.qa/hw3-author2025-packages')]
from transformers import AutoTokenizer
import numpy as np
base=ROOT/'sources/code/rlhf-spring2025-primary/llama3-tokenizer'
original=ROOT/'sources/code/rlhf-spring2025-primary/unsloth-2025.3.19/unsloth/tokenizer_utils.py'
module=ast.parse(original.read_text(encoding='utf-8'))
selected=['_load_correct_tokenizer','load_correct_tokenizer','_find_end_position','_fix_chat_template','fix_chat_template','assert_same_tokenization']
node=ast.Module(body=[n for n in module.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in selected],type_ignores=[])
ns={'AutoTokenizer':AutoTokenizer,'IS_COLAB_ENVIRONMENT':False,'IS_KAGGLE_ENVIRONMENT':False,'IGNORED_TOKENIZER_NAMES':[],'np':np,'re':re,'logger':logging.getLogger('probe')}
exec(compile(node,str(original),'exec'),ns)
tok=ns['load_correct_tokenizer'](str(base),model_max_length=512)
rawtok=AutoTokenizer.from_pretrained(base,local_files_only=True)
train=json.loads((ROOT/'sources/data/rlhf-spring2025/train.json').read_text(encoding='utf-8'))
test=json.loads((ROOT/'sources/data/rlhf-spring2025/test.json').read_text(encoding='utf-8'))
rows=[]
for d in train:
 messages=[{'role':'system','content':'Your entire response must be 100 characters or less.'},{'role':'user','content':d['prompt']}]
 prompt=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
 pi=tok(prompt,add_special_tokens=False)['input_ids']
 rows.append({'id':d['id'],'prompt_tokens':len(pi),'support_characters':len(d['support']),'oppose_characters':len(d['oppose']),'support_completion_tokens_with_eot':len(tok(d['support'],add_special_tokens=False)['input_ids'])+1,'oppose_completion_tokens_with_eot':len(tok(d['oppose'],add_special_tokens=False)['input_ids'])+1,'prompt_default_prefix_ids':tok(prompt)['input_ids'][:3]})
summary={}
for kind in ['support','oppose']:
 lengths=[r[kind+'_characters'] for r in rows];total=[r['prompt_tokens']+r[kind+'_completion_tokens_with_eot'] for r in rows]
 summary[kind]={'characters_min':min(lengths),'characters_max':max(lengths),'characters_mean':sum(lengths)/len(lengths),'over100':sum(x>100 for x in lengths),'sequence_tokens_min':min(total),'sequence_tokens_max':max(total),'sequence_tokens_mean':sum(total)/len(total),'over512':sum(x>512 for x in total)}
out={'method':'Executed original Unsloth 2025.3.19 tokenizer loading/chat-template functions extracted with AST, without GPU model loading; exact Transformers 4.50.3 and tokenizer files fetched 2026-11-12.','source_functions':selected,'same_template_as_raw':tok.chat_template==rawtok.chat_template,'tokenizer_class':type(tok).__name__,'bos_token_id':tok.bos_token_id,'eos_token_id':tok.eos_token_id,'train_count':len(train),'test_count':len(test),'summary':summary,'rows':rows}
(ROOT/'sources/notes/rlhf-spring2025-data-tokenizer-audit-20261112.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in out.items() if k!='rows'},ensure_ascii=False,indent=2),flush=True)
