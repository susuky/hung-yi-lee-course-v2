"""One-position Patchscopes mechanics on a random tiny Llama.
No pretrained model is downloaded. Run with the project's torch environment.
"""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/".qa/hw3-author2025-packages"))
import torch,transformers,numpy as np
from transformers import LlamaConfig,LlamaForCausalLM
torch.manual_seed(42);torch.set_num_threads(1)
config=LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=3,
 num_attention_heads=4,num_key_value_heads=2,head_dim=4,tie_word_embeddings=True,attention_dropout=0.0)
config._attn_implementation="eager"
model=LlamaForCausalLM(config).eval()
target_ids=torch.tensor([[1,5,7,9]])
source_ids=torch.tensor([[1,20,21,22]])
with torch.inference_mode():
 baseline=model(target_ids,output_hidden_states=True,use_cache=False)
 source=model(source_ids,output_hidden_states=True,use_cache=False)
# Source states [1] and [2] are outputs of block 0 and block 1 respectively.
source_vectors={0:source.hidden_states[1][:,-1,:].clone(),1:source.hidden_states[2][:,-1,:].clone()}
def run(spec):
 calls=[];immediate=[];hooks=[]
 def make_hook(block,positions):
  def hook(module,args,output):
   before=output[0] if isinstance(output,tuple) else output
   changed=before.clone()
   for position in positions:changed[:,position,:]=source_vectors[block]
   calls.append({"block":block,"positions":positions})
   immediate.append({"block":block,"max_abs_change_by_position":(changed-before).abs().amax(dim=-1)[0].tolist()})
   return (changed,)+output[1:] if isinstance(output,tuple) else changed
  return hook
 for block,positions in spec.items():hooks.append(model.model.layers[block].register_forward_hook(make_hook(block,positions)))
 try:
  with torch.inference_mode():output=model(target_ids,output_hidden_states=True,use_cache=False)
 finally:
  for h in hooks:h.remove()
 return output,{"hooks":calls,"immediate":immediate,
 "final_state_max_abs_change_by_position":(output.hidden_states[-1]-baseline.hidden_states[-1]).abs().amax(dim=-1)[0].tolist(),
 "logits_max_abs_change_by_position":(output.logits-baseline.logits).abs().amax(dim=-1)[0].tolist()}
specs={"last_position_once":{0:[3]},"all_positions_once":{0:[0,1,2,3]},"middle_position_once":{0:[2]},"last_position_at_two_layers":{0:[3],1:[3]}}
runs={};outs={}
for name,spec in specs.items():outs[name],runs[name]=run(spec)
res={"environment":{"torch":torch.__version__,"transformers":transformers.__version__,"seed":42,"threads":1},
 "model":{"type":"random Llama","layers":3,"hidden_size":16,"vocab_size":32,"query_heads":4,"kv_heads":2},
 "target_ids":target_ids.tolist(),"source_ids":source_ids.tolist(),"target_hidden_shape":list(baseline.hidden_states[1].shape),
 "source_vector_shape":list(source_vectors[0].shape),"source_vectors":{str(k):v.tolist() for k,v in source_vectors.items()},"runs":runs,
 "once_vs_two_layer_patch_final_logit_max_difference":float((outs["last_position_once"].logits[:,-1,:]-outs["last_position_at_two_layers"].logits[:,-1,:]).abs().max()),
 "note":"Each run starts from the same target prompt. A layer hook executes once during this prefill. Generation is not used in this mechanics example."}
dest=ROOT/"sources/notes/inside-live2025-patch-mechanics-results.json"
dest.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding="utf-8")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],"axes.unicode_minus":False,"font.size":12})
fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout="constrained")
for ax,key,title in zip(axes,["last_position_once","all_positions_once"],["只替換位置 3","同一向量覆蓋四個位置"]):
 values=runs[key]["final_state_max_abs_change_by_position"]
 ax.bar(range(4),values,color=["#526978","#526978","#526978","#bc683e"])
 ax.set_xticks(range(4),["位置 0","位置 1","位置 2","位置 3"])
 ax.set_title(title,pad=16,fontweight="bold");ax.set_ylim(0,3.6)
 ax.set_ylabel("最後 hidden state 的最大分量變化")
 for i,value in enumerate(values):ax.text(i,value+.10,f"{value:.4f}",ha="center",va="bottom",fontsize=11)
 ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True)
fig.suptitle("同一份目標提示，改動範圍由索引決定",fontsize=16,fontweight="bold")
outdir=ROOT/"assets/figures/inside-live2025";outdir.mkdir(parents=True,exist_ok=True)
fig.savefig(outdir/"patch-position-changes.png",dpi=160);plt.close(fig)
print(json.dumps({"result":str(dest.relative_to(ROOT)),"runs":runs,"once_vs_two_layer_patch_final_logit_max_difference":res["once_vs_two_layer_patch_final_logit_max_difference"]},ensure_ascii=False))
