"""Lecture 3 mechanics. Run from the project: python experiments/llm-anatomy-mechanics.py
Dependencies used: torch 2.15.0+cpu, transformers 4.55.2, numpy, matplotlib.
Full model parameter counts use the meta device (shapes only); the forward pass uses a random tiny Llama.
"""
from pathlib import Path
import sys,json,math,shutil
ROOT=Path(__file__).resolve().parents[1]
PIN=ROOT/".qa/hw3-author2025-packages"
if PIN.exists():sys.path.insert(0,str(PIN))
import torch,numpy as np,transformers
from transformers import LlamaConfig,LlamaForCausalLM,Gemma3TextConfig,Gemma3Config,Gemma3ForConditionalGeneration,SiglipVisionConfig
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb,repeat_kv
torch.manual_seed(42);torch.set_num_threads(2)
OUT=ROOT/"assets/notes/inside-author2025";OUT.mkdir(parents=True,exist_ok=True)
REC=ROOT/"sources/notes/inside-author2025-mechanics-results.json"
r={"environment":{"torch":torch.__version__,"transformers":transformers.__version__,"seed":42,"device":"cpu"}}
# Count distinct parameter objects with the same dimensions shown in the original video.
lc=LlamaConfig(vocab_size=128256,hidden_size=3072,intermediate_size=8192,num_hidden_layers=28,
 num_attention_heads=24,num_key_value_heads=8,head_dim=128,tie_word_embeddings=True)
gt=Gemma3TextConfig(vocab_size=262208,hidden_size=2560,intermediate_size=10240,num_hidden_layers=34,
 num_attention_heads=8,num_key_value_heads=4,head_dim=256,sliding_window=1024,tie_word_embeddings=True)
gv=SiglipVisionConfig(hidden_size=1152,intermediate_size=4304,num_hidden_layers=27,num_attention_heads=16,
 image_size=896,patch_size=14,vision_use_head=False)
gc=Gemma3Config(text_config=gt,vision_config=gv,tie_word_embeddings=True)
with torch.device("meta"):
 lm=LlamaForCausalLM(lc)
 gm=Gemma3ForConditionalGeneration(gc)
def summary(m):
 names=dict(m.named_parameters())
 emb=m.get_input_embeddings().weight;head=m.get_output_embeddings().weight
 return {"parameters":m.num_parameters(),"embedding_shape":list(emb.shape),
 "input_output_same_parameter":emb is head,"named_parameters_contains_lm_head": "lm_head.weight" in names,
 "state_dict_contains_lm_head":"lm_head.weight" in m.state_dict(),
 "first_layer":[{"name":n,"shape":list(p.shape),"parameters":p.numel()} for n,p in names.items() if ".layers.0." in n]}
r["llama3b_architecture"]=summary(lm);r["gemma4b_architecture"]=summary(gm)
r["gemma4b_architecture"]["text_parameters"]=gm.model.language_model.num_parameters()
r["gemma4b_architecture"]["vision_parameters"]=gm.model.vision_tower.num_parameters()
r["gemma4b_architecture"]["projector_parameters"]=sum(p.numel() for p in gm.model.multi_modal_projector.parameters())
del lm,gm
# Actual forward pass: 2 layers, 16 hidden dimensions, 4 query heads, 2 KV heads, 32 tokens.
cfg=LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
 num_attention_heads=4,num_key_value_heads=2,head_dim=4,tie_word_embeddings=True,attention_dropout=0.0)
cfg._attn_implementation="eager"
model=LlamaForCausalLM(cfg).eval()
with torch.no_grad():model.model.norm.weight.copy_(torch.linspace(.5,1.8,16))
ids=torch.tensor([[1,5,7,9]]);changed=torch.tensor([[1,5,7,10]])
captured={}
def capture(name):
 def hook(mod,args,out):captured[name]=out[0].detach().clone() if isinstance(out,tuple) else out.detach().clone()
 return hook
hooks=[model.model.layers[0].self_attn.register_forward_hook(capture("attn0")),
 model.model.layers[-1].register_forward_hook(capture("last_block"))]
with torch.inference_mode():
 outputs=model(ids,output_hidden_states=True,output_attentions=True,use_cache=False)
for h in hooks:h.remove()
with torch.inference_mode():
 changed_out=model(changed,output_hidden_states=True,output_attentions=True,use_cache=False)
 h=model.model.layers[0].input_layernorm(model.model.embed_tokens(ids))
 att=model.model.layers[0].self_attn
 q=att.q_proj(h).view(1,4,4,4).transpose(1,2)
 k=att.k_proj(h).view(1,4,2,4).transpose(1,2)
 v=att.v_proj(h).view(1,4,2,4).transpose(1,2)
 cos,sin=model.model.rotary_emb(h,torch.arange(4).unsqueeze(0))
 q,k=apply_rotary_pos_emb(q,k,cos,sin)
 kr,vr=repeat_kv(k,2),repeat_kv(v,2)
 scores=(q@kr.transpose(-2,-1))/math.sqrt(4)
 mask=torch.triu(torch.ones(4,4,dtype=torch.bool),diagonal=1)
 scores=scores.masked_fill(mask,float("-inf"))
 probs=torch.softmax(scores,dim=-1)
 manual=att.o_proj((probs@vr).transpose(1,2).contiguous().reshape(1,4,16))
 final=model.model.norm(captured["last_block"])
 pre=model(ids[:,:3],use_cache=True)
 one=model(ids[:,3:],past_key_values=pre.past_key_values,use_cache=True)
 r["tiny_forward"]={
 "config":{"layers":2,"hidden_size":16,"query_heads":4,"kv_heads":2,"head_dim":4,"vocab_size":32},
 "input_ids":ids.tolist(),"changed_suffix_input_ids":changed.tolist(),
 "hidden_shapes":[list(x.shape) for x in outputs.hidden_states],
 "attention_shapes":[list(x.shape) for x in outputs.attentions],
 "same_prefix_max_difference_by_state":[(a[:,:3]-b[:,:3]).abs().max().item() for a,b in zip(outputs.hidden_states,changed_out.hidden_states)],
 "changed_last_max_difference_by_state":[(a[:,-1]-b[:,-1]).abs().max().item() for a,b in zip(outputs.hidden_states,changed_out.hidden_states)],
 "q_shape":list(q.shape),"k_shape":list(k.shape),"v_shape":list(v.shape),"repeated_k_shape":list(kr.shape),
 "query_to_kv_head":[0,0,1,1],
 "manual_attention_output_max_error":(manual-captured["attn0"]).abs().max().item(),
 "manual_attention_weights_max_error":(probs-outputs.attentions[0]).abs().max().item(),
 "upper_triangle_max":outputs.attentions[0].masked_select(mask.unsqueeze(0).unsqueeze(0)).abs().max().item(),
 "row_sum_max_error":(outputs.attentions[0].sum(-1)-1).abs().max().item(),
 "norm_of_last_block_vs_last_hidden_max_error":(final-outputs.hidden_states[-1]).abs().max().item(),
 "head_of_last_hidden_vs_logits_max_error":(model.lm_head(outputs.hidden_states[-1])-outputs.logits).abs().max().item(),
 "kv_cache_last_logits_max_error":(one.logits[:,-1]-outputs.logits[:,-1]).abs().max().item(),
 "first_head_attention":outputs.attentions[0][0,0].tolist()}
logits=torch.tensor([2.,1.,0.],dtype=torch.float64)
r["temperature"]=[{"T":t,"probabilities":torch.softmax(logits/t,dim=-1).tolist()} for t in [.5,1.,2.]]
s=torch.tensor([0.,-.5,2.5,3.,1.],dtype=torch.float64)
a=s.softmax(-1);values=torch.tensor([[2.,0.],[1.,0.],[0.,3.],[0.,2.],[1.,1.]],dtype=torch.float64)
weighted=(a[:,None]*values).sum(0)
r["five_token_attention"]={"tokens":["兩","顆","青","蘋","果"],"scores":s.tolist(),"weights":a.tolist(),
 "slide_rounded_weights":[.03,.02,.33,.55,.07],"values":values.tolist(),"weighted_sum":weighted.tolist(),
 "residual":[1.,1.],"sum_with_residual":(weighted+1).tolist()}
E=torch.tensor([[1.,0.],[0.,1.],[1.,1.]],dtype=torch.float64);h=torch.tensor([1.,.5],dtype=torch.float64)
r["embedding_example"]={"table":E.tolist(),"ids":[2,0],"lookup":E[[2,0]].tolist(),"hidden":h.tolist(),"logits":(E@h).tolist()}
r["shared_direction"]=[]
for common in [0.,1.,2.,4.]:
 x=np.array([1.,1.+common]);y=np.array([-1.,1.+common])
 r["shared_direction"].append({"common_vertical":common,"x":x.tolist(),"y":y.tolist(),
 "cosine":float(x@y/(np.linalg.norm(x)*np.linalg.norm(y))),"distance":float(np.linalg.norm(x-y))})
x=torch.tensor([2.,-1.]);w=torch.tensor([[1.,2.],[-1.,1.],[2.,0.]]);b=torch.tensor([1.,0.,-1.])
down=torch.tensor([[1.,0.,1.],[0.,1.,-1.]])
r["ffn_example"]={"x":x.tolist(),"W":w.tolist(),"bias":b.tolist(),"pre_activation":(w@x+b).tolist(),
 "relu":(w@x+b).relu().tolist(),"down":down.tolist(),"output":(down@(w@x+b).relu()).tolist()}
def rot(t):
 c,s=math.cos(t),math.sin(t);return np.array([[c,-s],[s,c]])
r["rope_example"]={"theta":math.pi/6,"positions":[1,3],"shifted_positions":[5,7],
 "dot_original":float((rot(math.pi/6)@np.array([1.,0.]))@(rot(math.pi/2)@np.array([1.,0.]))),
 "dot_shifted":float((rot(5*math.pi/6)@np.array([1.,0.]))@(rot(7*math.pi/6)@np.array([1.,0.])))}
REC.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")
# Figures from recorded numbers, with the same data exported above.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname="C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family":font.get_name(),"font.size":13,"axes.unicode_minus":False,"figure.facecolor":"white","axes.spines.top":False,"axes.spines.right":False})
from PIL import Image
def save(fig,name):
 p=OUT/(name+".png");fig.savefig(p,dpi=170,bbox_inches="tight");plt.close(fig)
 Image.open(p).convert("RGB").save(OUT/(name+".webp"),quality=92);p.unlink()
fig,axs=plt.subplots(1,3,figsize=(13.5,4.4),sharey=True)
for ax,row in zip(axs,r["temperature"]):
 bars=ax.bar(["分數 2","分數 1","分數 0"],row["probabilities"],color=["#176e8b","#b36d22","#638651"])
 ax.set_ylim(0,1);ax.set_title(f"T = {row['T']:g}");ax.bar_label(bars,labels=[f"{v:.1%}" for v in row["probabilities"]],padding=5)
axs[0].set_ylabel("抽到該 token 的機率");fig.suptitle("相同 logits = (2, 1, 0)，調整溫度",fontsize=17);fig.tight_layout();save(fig,"temperature-example")
fig,axs=plt.subplots(1,2,figsize=(13,5),gridspec_kw={"width_ratios":[1,1.1]})
bars=axs[0].bar(r["five_token_attention"]["tokens"],a.tolist(),color="#176e8b")
axs[0].bar_label(bars,labels=[f"{v:.3f}" for v in a.tolist()],padding=5)
axs[0].set_ylim(0,.65);axs[0].set_ylabel("softmax 後的權重");axs[0].set_title("「果」分配給五個位置的權重")
con=a[:,None]*values
axs[1].bar(np.arange(5)-.18,con[:,0],width=.36,label="value 第 1 維",color="#b36d22")
axs[1].bar(np.arange(5)+.18,con[:,1],width=.36,label="value 第 2 維",color="#176e8b")
axs[1].set_xticks(np.arange(5),r["five_token_attention"]["tokens"]);axs[1].set_ylabel("權重 × value 分量")
axs[1].set_title(f"相加得到 ({weighted[0]:.3f}, {weighted[1]:.3f})");axs[1].legend()
fig.tight_layout();save(fig,"attention-value-example")
fig,axs=plt.subplots(1,2,figsize=(12,5))
for common,color in [(0,"#b36d22"),(4,"#176e8b")]:
 for sign in [-1,1]:
  v=np.array([sign,1+common]);axs[0].arrow(0,0,*v,color=color,width=.018,head_width=.12,length_includes_head=True)
 axs[0].plot([-1,1],[1+common,1+common],color=color,linestyle="--",label=f"共同位移 {common}：兩點距離 2")
axs[0].set_xlim(-1.8,1.8);axs[0].set_ylim(0,5.7);axs[0].set_aspect("equal");axs[0].legend(fontsize=10,loc="upper left")
axs[0].set_title("兩個向量一起朝同方向移動")
xx=np.arange(0,4.01,.05);yy=((1+xx)**2-1)/((1+xx)**2+1)
axs[1].plot(xx,yy,color="#176e8b",linewidth=3);axs[1].scatter([z["common_vertical"] for z in r["shared_direction"]],[z["cosine"] for z in r["shared_direction"]],color="#b36d22",zorder=3)
axs[1].set_xlabel("加上的共同分量 c");axs[1].set_ylabel("cos((1,1+c), (-1,1+c))");axs[1].set_ylim(-.05,1)
axs[1].set_title("cosine 從 0 升到 0.923");axs[1].grid(alpha=.25)
fig.tight_layout();save(fig,"cosine-common-direction")
fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(np.array(r["tiny_forward"]["first_head_attention"]),vmin=0,vmax=1,cmap="viridis")
for i in range(4):
 for j in range(4):ax.text(j,i,f"{r['tiny_forward']['first_head_attention'][i][j]:.3f}",ha="center",va="center",color="black" if r["tiny_forward"]["first_head_attention"][i][j]>.65 else "white")
ax.set_xticks(range(4),["位置 0","位置 1","位置 2","位置 3"]);ax.set_yticks(range(4),["位置 0","位置 1","位置 2","位置 3"])
ax.set_xlabel("key：提供內容的位置");ax.set_ylabel("query：接收內容的位置");ax.set_title("隨機小模型的 Layer 1 / Head 1")
fig.colorbar(im,ax=ax,label="attention weight");fig.tight_layout();save(fig,"causal-attention-example")
# Retain the exact library implementation used by this experiment.
dest=ROOT/"sources/code/inside-author2025"
for modelname,filename in [("llama","modeling_llama.py"),("gemma3","modeling_gemma3.py"),("gemma3","configuration_gemma3.py")]:
 src=Path(transformers.__file__).parent/"models"/modelname/filename
 shutil.copyfile(src,dest/f"transformers-4.55.2-{filename}")
print(json.dumps({"results":str(REC.relative_to(ROOT)),"llama_parameters":r["llama3b_architecture"]["parameters"],
 "gemma_parameters":r["gemma4b_architecture"]["parameters"],"tiny":r["tiny_forward"],"figures":[p.name for p in OUT.glob("*example.webp")]+["cosine-common-direction.webp"]},ensure_ascii=False))
