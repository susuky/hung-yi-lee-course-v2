"""Run the official HW7 merging pattern on two local 19,464-parameter Mistrals."""
from pathlib import Path
import ast,copy,json,re,subprocess,sys,time,importlib.metadata
import torch,yaml
from transformers import MistralConfig,MistralForCausalLM,PreTrainedTokenizerFast,AutoTokenizer
from tokenizers import Tokenizer,models,pre_tokenizers,processors
from mergekit.config import ConditionalParameter,evaluate_setting
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/morning-merging2026/tiny-cli'
OUT.mkdir(exist_ok=True,parents=True)
torch.set_num_threads(2);torch.manual_seed(2026)
cfg=MistralConfig(vocab_size=32,hidden_size=8,intermediate_size=16,num_hidden_layers=32,
    num_attention_heads=2,num_key_value_heads=1,head_dim=4,max_position_embeddings=128,
    pad_token_id=0,bos_token_id=1,eos_token_id=2,tie_word_embeddings=False)
model=MistralForCausalLM(cfg)
A={k:v.detach().clone() for k,v in model.state_dict().items()}
B={}
for index,(k,v) in enumerate(A.items()):
    shift=.01*torch.sin(torch.arange(v.numel(),dtype=v.dtype).reshape(v.shape)+index)
    B[k]=v+shift
vocab={'[PAD]':0,'[BOS]':1,'[EOS]':2,'[UNK]':3}
vocab.update({f'w{i}':i+4 for i in range(28)})
core=Tokenizer(models.WordLevel(vocab,unk_token='[UNK]'))
core.pre_tokenizer=pre_tokenizers.Whitespace()
core.post_processor=processors.TemplateProcessing(single='[BOS] $A',
    special_tokens=[('[BOS]',1)])
tokenizer=PreTrainedTokenizerFast(tokenizer_object=core,pad_token='[PAD]',
    bos_token='[BOS]',eos_token='[EOS]',unk_token='[UNK]')
paths={}
for name,state in [('A',A),('B',B)]:
    p=OUT/name;model.load_state_dict(state);model.save_pretrained(p,safe_serialization=True)
    tokenizer.save_pretrained(p);paths[name]=p.resolve().as_posix()
nb=json.loads((ROOT/'sources/code/morning-merging2026-hw7.ipynb').read_text(encoding='utf-8'))
cell=ast.parse(''.join(nb['cells'][40]['source']))
assignment=next(n for n in cell.body if isinstance(n,ast.Assign) and
                any(isinstance(t,ast.Name) and t.id=='config' for t in n.targets))
official=eval(compile(ast.Expression(assignment.value),'<HW7 config literal>','eval'),{'__builtins__':{}})
profile_text=official.replace('augmxnt/shisa-gamma-7b-v1',paths['A']).replace(
    'WizardLMTeam/WizardMath-7B-V1.1',paths['B']).replace('float16','float32')
def two_model(method,bparams,shared=None):
    return {'models':[{'model':paths['A']},{'model':paths['B'],'parameters':bparams}],
            'base_model':paths['A'],'merge_method':method,
            'parameters':shared or {},'dtype':'float32','tokenizer_source':'base'}
recipes={
 'linear_70_30':{'models':[{'model':paths['A'],'parameters':{'weight':.7}},
                           {'model':paths['B'],'parameters':{'weight':.3}}],
                'base_model':paths['A'],'merge_method':'linear','dtype':'float32',
                'parameters':{'normalize':True},'tokenizer_source':'base'},
 'slerp_profile':yaml.safe_load(profile_text),
 'ties_A_half':two_model('ties',{'weight':.2,'density':.5},{'normalize':True}),
 'dare_A_half':two_model('dare_linear',{'weight':.5,'density':.5},
                        {'normalize':False,'rescale':True}),
 'sce_A_half':two_model('sce',{}, {'select_topk':.5}),
 'sce_A_all':two_model('sce',{}, {'select_topk':1.}),
}
cli=Path(sys.executable).with_name('mergekit-yaml.exe')
records=[]
for name,recipe in recipes.items():
    yp=OUT/(name+'.yml');yp.write_text(yaml.safe_dump(recipe,sort_keys=False),encoding='utf-8')
    dest=OUT/name
    command=[str(cli),str(yp),str(dest),'--random-seed','2026','--num-threads','2',
             '--no-write-model-card','--quiet']
    start=time.perf_counter()
    p=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
    elapsed=time.perf_counter()-start
    (OUT/(name+'.log')).write_text(p.stdout+'\n'+p.stderr,encoding='utf-8')
    if p.returncode:
        print(name,'FAILED',p.returncode,p.stderr[-3500:],flush=True)
        raise SystemExit(p.returncode)
    merged=MistralForCausalLM.from_pretrained(dest,local_files_only=True).eval()
    mtok=AutoTokenizer.from_pretrained(dest,local_files_only=True)
    inputs=mtok('w1 w2 w3',return_tensors='pt')
    with torch.no_grad():
        logits=merged(**inputs).logits
        generated=merged.generate(**inputs,max_new_tokens=8,do_sample=False,
                                  pad_token_id=mtok.pad_token_id,eos_token_id=mtok.eos_token_id)
    state=merged.state_dict()
    record={'recipe':name,'merge_seconds':elapsed,'parameter_count':sum(v.numel() for v in merged.parameters()),
        'tensor_count':len(state),'all_logits_finite':bool(torch.isfinite(logits).all()),
        'generated_ids':generated[0].tolist(),'output_directory':dest.relative_to(ROOT).as_posix()}
    if name=='linear_70_30':
        record['max_abs_error_vs_0.7A_plus_0.3B']=max((state[k]-(.7*A[k]+.3*B[k])).abs().max().item() for k in A)
    if name.startswith('sce_'):
        ref=A if name.endswith('half') else B
        record['max_abs_error_vs_A' if name.endswith('half') else 'max_abs_error_vs_B']=max(
            (state[k]-ref[k]).abs().max().item() for k in A)
    if name=='slerp_profile':
        probes=[]
        setting=[ConditionalParameter(**x) for x in recipe['parameters']['t']]
        for layer in [0,7,8,15,16,23,24,31]:
            for part in ['self_attn.q_proj','mlp.up_proj']:
                key=f'model.layers.{layer}.{part}.weight'
                t=evaluate_setting(key,setting,layer/31,validate=float)
                x=A[key].double().flatten();y=B[key].double().flatten()
                cosine=float(torch.dot(x,y)/(x.norm()*y.norm()))
                if abs(cosine)>.9995:expected=(1-t)*x+t*y
                else:
                    angle=torch.acos(torch.tensor(cosine,dtype=torch.float64))
                    expected=torch.sin((1-t)*angle)/torch.sin(angle)*x+torch.sin(t*angle)/torch.sin(angle)*y
                probes.append({'layer':layer,'part':part,'resolved_t':t,
                    'max_abs_error_vs_formula':float((state[key].double().flatten()-expected).abs().max())})
        record['layer_probes']=probes
    records.append(record)
    print(json.dumps({k:v for k,v in record.items() if k!='layer_probes'},ensure_ascii=False),flush=True)
# Read the real experts' configs and tokenizers without loading their 7B weights.
real=[]
for name in ['shisa-gamma-7b-v1','WizardMath-7B-V1.1']:
    path=ROOT/'sources/code/morning-merging2026-model-metadata'/name
    c=json.loads((path/'config.json').read_text(encoding='utf-8'))
    t=AutoTokenizer.from_pretrained(path,local_files_only=True)
    real.append({'name':name,'config':c,'vocabulary':t.get_vocab(),
                 'bos_token_id':t.bos_token_id,'eos_token_id':t.eos_token_id})
vocabulary_equal=real[0]['vocabulary']==real[1]['vocabulary']
for r in real:r['vocabulary_size']=len(r.pop('vocabulary'))
summary={'versions':{k:importlib.metadata.version(k) for k in ['mergekit','torch','transformers']},
         'device':'cpu','seed':2026,'threads':2,'input_architecture':cfg.to_dict(),
         'input_parameter_count':sum(v.numel() for v in model.parameters()),
         'input_count':2,'recipes':records,'real_expert_metadata':real,
         'real_expert_vocabulary_equal':vocabulary_equal,
         'real_mistral_parameter_count_from_config':7241732096,
         'float16_weight_bytes_per_real_model':7241732096*2}
(OUT/'results.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print('COMPLETE',len(records),'recipes',flush=True)
