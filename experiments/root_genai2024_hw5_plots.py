from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
ROOT=Path(__file__).resolve().parents[1]
COLORS=["#176B75","#D35B37","#8070B5","#B49B42"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"#FCFAF5","axes.facecolor":"#FCFAF5","axes.titleweight":"bold","axes.labelcolor":"#25323A","text.color":"#25323A","grid.alpha":.18})
def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def render(mechanics_path,default_path,variant_path,out,*,comparison_mechanics_path=None,run_names=("Default","Variant")):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 m=read(mechanics_path);a=read(default_path);b=read(variant_path);clock=read(ROOT/"experiments/root_genai2024_hw5/trainer-clock/results.json")
 files=[]
 def save(fig,name):
  path=out/(name+".png");fig.savefig(path,dpi=150,bbox_inches="tight",facecolor=fig.get_facecolor());plt.close(fig);files.append(path)
 # Actual first example, through the original helper and the original collator.
 mask=m["mask"];L=mask["cutoff"];ids=np.array(mask["input_ids"]);labs=np.array(mask["collator_labels"])
 fig,ax=plt.subplots(figsize=(11,4.2),layout="constrained")
 image=np.array([[0 if x==-100 else 1 for x in mask["helper_labels"]],[0 if x==-100 else 1 for x in labs]])
 ax.imshow(image,cmap=ListedColormap(["#DDDCD7",COLORS[0]]),aspect="auto",interpolation="nearest",vmin=0,vmax=1,extent=[0,L,1.5,-.5])
 ax.set_yticks([0,1],["Helper labels","After LM collator"]);ax.set_xlabel("Token position (zero based)");ax.set_xticks(sorted(set(x for x in [0,mask["prompt_length_inference"],mask["raw_length"],L] if x<=L)))
 ax.set_title("Which token labels enter the training loss?")
 ax.text(.01,-.35,f'Helper: {mask["helper_scored"]} targets   |   Collator: {mask["collator_scored"]}   |   After causal shift: {mask["causal_shift_scored"]}',transform=ax.transAxes)
 save(fig,"01-label-mask")
 # Lengths measured with the Breeze tokenizer on all original records.
 lengths=np.array(m["data"]["token_lengths"])
 fig,ax=plt.subplots(figsize=(11,4.5),layout="constrained");ax.hist(lengths,bins=np.arange(80,142,2),color=COLORS[0],edgecolor="#FCFAF5")
 ax.axvline(128,color=COLORS[1],ls="--",lw=2,label=f'128 tokens: {int((lengths>128).sum())} over length')
 ax.axvline(256,color=COLORS[2],ls="--",lw=2,label=f'256 tokens: {int((lengths>256).sum())} over length')
 if m["settings"]["cutoff"] not in (128,256):
  active_cutoff=m["settings"]["cutoff"]
  ax.axvline(active_cutoff,color=COLORS[3],ls="-.",lw=2,label=f'Current {active_cutoff}: {int((lengths>active_cutoff).sum())} over length')
 ax.set(xlabel="Full training sequence length (tokens)",ylabel="Original records",title=f"How much of the {len(lengths):,}-poem dataset fits?")
 ax.set_xlim(min(78,m["settings"]["cutoff"]-5),max(265,m["settings"]["cutoff"]+9));ax.legend(loc="upper right");ax.grid(axis="y")
 save(fig,"02-sequence-lengths")
 # Use the learning rates observed by the actual 4.38.2 Trainer.
 fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
 for ax,c in zip(axes,clock):
  rates=np.array(c["used_learning_rates"])*1e4;steps=np.arange(1,len(rates)+1)
  ax.plot(steps,rates,color=COLORS[0],lw=2);ax.axvspan(.5,50.5,color=COLORS[3],alpha=.16)
  ax.set(title=f'{c["n"]:,} records / {c["global_step"]} updates',xlabel="Optimizer update",ylabel="Learning rate (x 0.0001)",ylim=(0,3.2));ax.grid();ax.text(.04,.92,"50 warmup updates",transform=ax.transAxes,va="top")
 save(fig,"03-learning-rate")
 fig,ax=plt.subplots(figsize=(11,4.1),layout="constrained")
 for i,c in enumerate(clock):
  ax.hlines(i,0,c["global_step"],color="#CBD0CD",lw=6)
  saved=list(range(65,c["global_step"]+1,65))
  ax.scatter(saved,[i]*len(saved),s=80,color=COLORS[0],zorder=3)
  ax.scatter([c["global_step"]],[i],s=110,marker="D",color=COLORS[1],zorder=4)
  for s in saved:ax.annotate(str(s),(s,i),xytext=(0,13),textcoords="offset points",ha="center",fontsize=10)
  ax.annotate("final "+str(c["global_step"]),(c["global_step"],i),xytext=(0,-23),textcoords="offset points",ha="center",fontsize=10,color=COLORS[1])
 ax.set_yticks([0,1],["1,040 records","5,000 records"]);ax.set_ylim(-.65,1.65);ax.set_xlim(0,330)
 ax.set(xlabel="Optimizer update",title="The latest checkpoint folder can precede the final adapter")
 ax.text(.01,-.28,"Circles: saved every 65 updates    Diamonds: final model.save_pretrained()    Retention limit: 3 folders",transform=ax.transAxes,fontsize=10)
 save(fig,"04-checkpoint-timing")
 # Synthetic six-logit example; the probabilities are calculated by Transformers.
 variants=[m]
 if comparison_mechanics_path is not None:variants.append(read(comparison_mechanics_path))
 fig,axes=plt.subplots(len(variants),2,figsize=(11,3.5*len(variants)),layout="constrained",squeeze=False)
 for i,v in enumerate(variants):
  for j,index in enumerate([1,3]):
   st=v["sampling"]["stages"][index];ax=axes[i,j];ax.bar(range(6),st["probs"],color=COLORS[i]);ax.set_ylim(0,1.05);ax.set_xticks(range(6),list("ABCDEF"))
   ax.set(title=f'{run_names[i]} T={v["settings"]["temperature"]}, p={v["settings"]["top_p"]}: '+("temperature" if index==1 else "after top-p"),ylabel="Probability",xlabel="Candidate token");ax.grid(axis="y")
 fig.suptitle("Six-token calculation: no-repeat -> temperature -> top-k -> top-p")
 save(fig,"05-sampling")
 params=m["lora"]["parameters_by_module"];fig,ax=plt.subplots(figsize=(11,4.5),layout="constrained")
 names=list(params);values=[params[k]/1e6 for k in names];bars=ax.barh(names,values,color=COLORS[0]);ax.invert_yaxis();ax.bar_label(bars,fmt="%.3f M",padding=5)
 ax.set(xlim=(0,5.7),xlabel="Trainable LoRA parameters (millions, 32 layers)",title=f'Breeze r=8 on seven projections: {m["lora"]["total"]:,} parameters')
 ax.grid(axis="x");save(fig,"06-lora-parameters")
 fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
 for ax,group,label in zip(axes,["train","heldout"],["training candidates","held-out poems"]):
  values=[a["initial"][group]["token_mean_loss"],a["final"][group]["token_mean_loss"],b["final"][group]["token_mean_loss"]]
  bars=ax.bar([f"Before\n{run_names[0]}",f'{run_names[0]}\nLR {a["settings"]["lr"]}',f'{run_names[1]}\nLR {b["settings"]["lr"]}'],values,color=["#ABB4B0",COLORS[0],COLORS[1]])
  ax.bar_label(bars,fmt="%.3f",padding=4);ax.set(title=f'Fixed {a["final"][group]["samples"]} {label}',ylabel="Token-weighted response loss",ylim=(0,max(6,max(values)*1.2)));ax.grid(axis="y");ax.tick_params(axis="x",labelsize=10)
 fig.suptitle(f'{run_names[0]}: {a["settings"]["steps"]} updates | {run_names[1]}: {b["settings"]["steps"]} updates')
 save(fig,"07-fixed-loss")
 fig,ax=plt.subplots(figsize=(11,4.7),layout="constrained")
 for r,color,name in zip([a,b],COLORS,run_names):
  ax.plot([x["step"] for x in r["history"]],[x["microbatch_mean_loss"] for x in r["history"]],marker="o",ms=3,color=color,label=f'{name}: LR {r["settings"]["lr"]}, accum {r["settings"]["gradient_accumulation"]}')
 ax.set(xlabel="Optimizer update",ylabel="Mean microbatch loss within update",title="Actual update losses: each point uses different training poems")
 ax.legend();ax.grid();save(fig,"08-update-loss")
 # Sentence lengths for all four generated outputs in each run.
 fig,axes=plt.subplots(2,2,figsize=(11,7.8),layout="constrained")
 for ax,index in zip(axes.flat,range(4)):
  for off,(r,color) in enumerate(zip([a,b],COLORS)):
   ans=r["final"]["answers"][index];ls=ans["format"]["lengths"];x=np.arange(len(ls))+.2*off
   ax.plot(x,ls,"o-",ms=3,lw=1.4,color=color,label=f'{run_names[off]}: LR {r["settings"]["lr"]}')
  ax.axhline(5,color="#A8A8A8",ls=":",lw=1);ax.axhline(7,color="#A8A8A8",ls=":",lw=1)
  ax.set(title=a["final"]["answers"][index]["tag"],xlabel="Clause index (includes two given clauses)",ylabel="Chinese characters",ylim=(0,10));ax.grid(alpha=.13)
 axes[0,0].legend(fontsize=9);fig.suptitle("Count the complete poem, including the two given clauses")
 save(fig,"09-poem-lengths")
 return files
if __name__=="__main__":
 paths=render(ROOT/"experiments/root_genai2024_hw5/mechanics-default.json",ROOT/"experiments/root_genai2024_hw5/local-default/results.json",ROOT/"experiments/root_genai2024_hw5/local-variant/results.json",ROOT/"assets/experiments/root-genai2024-hw5",comparison_mechanics_path=ROOT/"experiments/root_genai2024_hw5/mechanics-variant.json")
 print(json.dumps([p.relative_to(ROOT).as_posix() for p in paths]))
