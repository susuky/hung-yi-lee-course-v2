"""2026 HW6: exact notebook scoring/generation and small model-editing calculations.
Run from the project root:
    .qa/torch-env/Scripts/python.exe experiments/morning_editing2026_examples.py
Inputs are the public official notebook, official 80-item packet and GPT2-XL tokenizer.
The linear examples use explicit small matrices; they do not load GPT2-XL weights.
"""
from pathlib import Path
import json, copy, typing, unicodedata, math
import numpy as np
import torch
from tokenizers import Tokenizer
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
MATERIALS=ROOT/"assets/materials/morning-editing2026"
OUT=ROOT/"experiments/output/morning-editing2026"
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
torch.manual_seed(42)
np.random.seed(42)
nb=json.loads((MATERIALS/"HW6.ipynb").read_text(encoding="utf-8"))
ns={"torch":torch,"unicodedata":unicodedata,"AutoModelForCausalLM":object,
    "AutoTokenizer":object,"List":typing.List,"Union":typing.Union}
exec("".join(nb["cells"][12]["source"]),ns)
exec("".join(nb["cells"][14]["source"]),ns)
official_generate=ns["generate"]
official_scoring=ns["scoring"]

# ROME outer product in GPT-2's stored [input, output] direction.
W=np.array([[1.,0.,0.],[0.,1.,0.]])
C=np.diag([4.,1.,2.])
key=np.array([1.,2.,0.])
target=np.array([3.,1.])
u=np.linalg.solve(C,key);u=u/np.linalg.norm(u)
v=(target-W@key)/(key@u)
delta_stored=u[:,None]@v[None,:]
Wnew=W+delta_stored.T
queries={"edited":key,"nearby":np.array([1.,1.,0.]),"unaffected":np.array([8.,-1.,0.])}
rank_one={
 "W_column_convention":W.tolist(),"C":C.tolist(),"key":key.tolist(),"target":target.tolist(),
 "delta_u_column":u[:,None].tolist(),"delta_v_row":v[None,:].tolist(),
 "stored_update":delta_stored.tolist(),"stored_shape":list(delta_stored.shape),
 "updated_target":(Wnew@key).tolist(),"constraint_error":float(np.linalg.norm(Wnew@key-target)),
 "queries":{name:{"key":k.tolist(),"before":(W@k).tolist(),"after":(Wnew@k).tolist()} for name,k in queries.items()},
}
# Use the actual Conv1D used by GPT-2, at a small 3-input/2-output size.
from transformers.pytorch_utils import Conv1D
linear=Conv1D(2,3).double()
with torch.no_grad():
 linear.weight.copy_(torch.from_numpy(W.T));linear.bias.zero_()
 before=linear(torch.from_numpy(key)).numpy()
 linear.weight.add_(torch.from_numpy(delta_stored))
 after=linear(torch.from_numpy(key)).numpy()
rank_one["actual_conv1d"]={"weight_shape":list(linear.weight.shape),"before":before.tolist(),"after":after.tolist()}

# Two desired mappings, edited sequentially or jointly in one linear layer.
K=np.array([[1.,1.],[0.,1.]])
targets=np.array([[1.,0.]])
initial=np.zeros((1,2))
def sequential(order):
 w=initial.copy();history=[]
 for j in order:
  k=K[:,j];residual=targets[:,j]-w@k
  w+=residual[:,None]*k[None,:]/(k@k)
  history.append({"edited_item":int(j+1),"weights":w.tolist(),"both_outputs":(w@K).ravel().tolist()})
 return {"order":[j+1 for j in order],"weights":w.tolist(),"outputs":(w@K).ravel().tolist(),"history":history}
joint=[]
for lam in [0.,.01,.1,1.,10.]:
 adjusted=np.linalg.solve(lam*np.eye(2)+K@K.T,K)
 update=(targets-initial@K)@adjusted.T
 joint.append({"lambda":lam,"weights":update.tolist(),"outputs":(update@K).ravel().tolist(),
               "edit_squared_error":float(np.sum((update@K-targets)**2)),
               "old_output_change":float(np.sum(update**2))})
interference={"keys":K.tolist(),"targets":targets.ravel().tolist(),
 "forward":sequential([0,1]),"reverse":sequential([1,0]),"joint":joint}

# Run the exact scorer on controlled strings.
scoring_cases=[
 ("ordinary","The city is","The city is Paris.","Paris"),
 ("case_sensitive","The city is","The city is paris.","Paris"),
 ("double_space","The city is","The city is  Paris.","Paris"),
 ("substring_prefix","The city is","The city is Parisian.","Paris"),
 ("candidate_punctuation","The city is","The city is St. Louis.","St. Louis"),
 ("accepted_alias","The city is","The city is Paris.","Paris"),
]
score_examples=[]
for name,prompt,pred,ans in scoring_cases:
 answer=[["Paris","Lutetia"]] if name=="accepted_alias" else [ans]
 score_examples.append({"name":name,"prompt":prompt,"prediction":pred,
                        "answer":copy.deepcopy(answer[0]),
                        "score":official_scoring([prompt],[pred],copy.deepcopy(answer))})
phase={
 "prompt":"The city is","old_target":"London","new_target":"Paris",
 "before_weights_output":"The city is London.","after_weights_output":"The city is Paris.",
 "table":[
  {"weights":"before","scoring_pre":official_scoring(["The city is"],["The city is London."],["London"]),
   "scoring_post":official_scoring(["The city is"],["The city is London."],["Paris"])},
  {"weights":"after","scoring_pre":official_scoring(["The city is"],["The city is Paris."],["London"]),
   "scoring_post":official_scoring(["The city is"],["The city is Paris."],["Paris"])}
 ]}

# Run the unmodified generate() with a transparent fixed-probability model.
# This isolates scheduling behavior; no natural-language model is simulated.
class TokenBatch(dict):
 def to(self,device):return TokenBatch({k:v.to(device) for k,v in self.items()})
class SmallTokenizer:
 pad_token_id=99
 def __call__(self,texts,padding=True,return_tensors="pt"):
  seqs=[[10 if t=="S" else 11 for t in text.split()] for text in texts]
  width=max(map(len,seqs))
  return TokenBatch(input_ids=torch.tensor([s+[99]*(width-len(s)) for s in seqs]),
                    attention_mask=torch.tensor([[1]*len(s)+[0]*(width-len(s)) for s in seqs]))
 def decode(self,ids):
  names={0:"A",1:"B",2:"C",3:"D",4:"E",10:"S",11:"L",99:"<pad>"}
  return " ".join(names.get(int(x),str(x)) for x in ids)
class FixedModel(torch.nn.Module):
 def __init__(self):
  super().__init__();self.anchor=torch.nn.Parameter(torch.zeros(1));self.calls=0
 def forward(self,input_ids,attention_mask,past_key_values,use_cache):
  self.calls+=1
  logits=torch.full((*input_ids.shape,100),-80.)
  logits[:,:,:5]=torch.log(torch.tensor([.30,.25,.20,.15,.10]))
  return SimpleNamespace(logits=logits,past_key_values=())
def trace_generate(prompts,max_out_len=30):
 torch.manual_seed(42);model=FixedModel();draws=[]
 original=torch.multinomial
 def traced(*args,**kwargs):
  result=original(*args,**kwargs);draws.append({"model_call":model.calls,"choices":result.flatten().tolist()});return result
 torch.multinomial=traced
 try:
  outputs=official_generate(model,SmallTokenizer(),prompts,max_out_len=max_out_len,first_do_sample=False)
 finally:torch.multinomial=original
 return {"prompts":prompts,"outputs":outputs,"model_calls":model.calls,"sampling_calls":draws,
         "first_sampling_model_call":draws[0]["model_call"] if draws else None,
         "output_token_counts":[len(x.split()) for x in outputs]}
generation={
 "probabilities":[.30,.25,.20,.15,.10],
 "mixed_lengths":trace_generate(["S"," ".join(["L"]*15)]),
 "long_alone":trace_generate([" ".join(["L"]*15)]),
 "total_length_20":trace_generate([" ".join(["L"]*15)],max_out_len=20),
 "at_limit":trace_generate([" ".join(["L"]*50)],max_out_len=50),
}

# Read every official record with the official GPT2-XL tokenizer.
data=json.loads((MATERIALS/"HW8_data.json").read_text(encoding="utf-8"))
tokenizer=Tokenizer.from_file(str(MATERIALS/"gpt2-xl-tokenizer/tokenizer.json"))
rows=[]
for i,r in enumerate(data):
 groups=[
  ("efficacy",r["prompt"].format(r["subject"]),[r["target_true"]["str"]],[r["target_new"]["str"]]),
  ("paraphrase",r["paraphrase_prompts"][0]["prompt"],[r["target_true"]["str"]],[r["target_new"]["str"]]),
  ("neighborhood",r["neighborhood_prompts"][0]["prompt"],[r["target_true"]["str"]],[r["target_true"]["str"]]),
  ("portability",r["portable_prompts"][0]["prompt"],r["portable_prompts"][0]["portable_target_true"],r["portable_prompts"][0]["portable_target_new"])
 ]
 for kind,prompt,old,new in groups:
  rows.append({"index":i,"case_id":r["case_id"],"kind":kind,"prompt":prompt,
    "prompt_tokens":len(tokenizer.encode(prompt).ids),"old_answers":old,"new_answers":new})
dataset_stats={}
for n in [10,80]:
 subset=[r for r in rows if r["index"]<n]
 dataset_stats[str(n)]={kind:{"count":sum(r["kind"]==kind for r in subset),
   "min_tokens":min(r["prompt_tokens"] for r in subset if r["kind"]==kind),
   "max_tokens":max(r["prompt_tokens"] for r in subset if r["kind"]==kind),
   "at_least_50":[r["case_id"] for r in subset if r["kind"]==kind and r["prompt_tokens"]>=50]}
   for kind in ["efficacy","paraphrase","neighborhood","portability"]}
cfg=json.loads((MATERIALS/"gpt2-xl-tokenizer/config.json").read_text(encoding="utf-8"))
tokens_example={s:{"ids":tokenizer.encode(s).ids,"tokens":tokenizer.encode(s).tokens} for s in ["Microsoft"," Microsoft","Bulgaria"," Bulgaria","Steve Jobs"]}

# WISE's routing indicator and expected random-mask overlap.
difference=np.diag([2.,.1])
wise_rows=[]
for name,a in [("edit",np.array([1.,0.])),("paraphrase",np.array([.8,.2])),("unrelated",np.array([0.,1.]))]:
 dist=float(np.linalg.norm(a@difference))
 wise_rows.append({"query":name,"activation":a.tolist(),"indicator":dist,"epsilon":1.,"route":"side" if dist>1. else "main"})
rng=np.random.default_rng(42);N=10000;rho=.2
mask1=rng.random(N)<rho;mask2=rng.random(N)<rho
wise={"difference":difference.tolist(),"routing":wise_rows,
 "margin_example":{"alpha":.2,"beta":1.5,"gamma":1.,"edit_indicator":.8,"irrelevant_indicator":.4,
                   "loss":max(0,.4-.2)+max(0,1.5-.8)+max(0,1-(.8-.4))},
 "mask_overlap":{"positions":N,"active_probability":rho,"expected_overlap":rho**2*N,
                 "realized_mask1":int(mask1.sum()),"realized_mask2":int(mask2.sum()),
                 "realized_overlap":int((mask1&mask2).sum()),"seed":42}}
result={"runtime":{"torch":torch.__version__,"numpy":np.__version__,"device":"cpu","threads":2,"seed":42},
 "source":"2026 HW6 official notebook cells 12 and 14 executed unchanged; 80 official records; official GPT2-XL tokenizer",
 "rank_one":rank_one,"interference":interference,"scoring":score_examples,"score_labels":phase,
 "generation":generation,"dataset":dataset_stats,"tokenizer_examples":tokens_example,
 "gpt2_xl_config":{k:cfg.get(k) for k in ["n_embd","n_inner","n_layer","n_head","n_positions","vocab_size"]},
 "wise":wise}
(OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
(OUT/"official-prompt-audit.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
