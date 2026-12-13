"""Figures calculated from the active HW6 mechanics and actual model runs."""
from pathlib import Path
import json,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
ROOT=Path(__file__).resolve().parents[1]
COLORS=["#176B75","#D35B37","#8070B5","#B49B42","#556D86"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
 "axes.spines.right":False,"figure.facecolor":"#FCFAF5","axes.facecolor":"#FCFAF5",
 "axes.titleweight":"bold","text.color":"#25323A","axes.labelcolor":"#25323A","grid.alpha":.18})
def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def render(mechanics,training,out):
 m=read(mechanics) if isinstance(mechanics,(str,Path)) else mechanics
 r=read(training) if isinstance(training,(str,Path)) else training
 out=Path(out);out.mkdir(parents=True,exist_ok=True);files=[]
 def save(fig,name):
  p=out/(name+".png");fig.savefig(p,dpi=150,bbox_inches="tight",facecolor=fig.get_facecolor())
  plt.close(fig);files.append(p)
 # The actual first-N rule, including integer truncation.
 selected=m["data"]["selected"];n=len(selected);nc=sum(x["position"]=="support" for x in selected)
 fig,ax=plt.subplots(figsize=(11,3.5),layout="constrained")
 ax.bar(np.arange(n)+1,np.ones(n),color=[COLORS[0] if x["position"]=="support" else COLORS[1] for x in selected])
 ax.set(xlabel="Selected record position (original order)",yticks=[],ylim=(0,1.65),
        title=f'First {n} records: int({m["settings"]["data_size"]} x {m["settings"]["support_ratio"]}) = {nc} support')
 ax.text(.01,.83,f"Support {nc} / {n} = {nc/n:.3f}     Oppose {n-nc} / {n} = {(n-nc)/n:.3f}",
         transform=ax.transAxes,fontsize=13)
 save(fig,"01-preference-labels")
 # Compare beta by the same mathematical margin.
 margin=np.linspace(-20,40,401);beta=m["settings"]["beta"]
 fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
 for b,color in zip([beta/2,beta,beta*2],COLORS):
  axes[0].plot(margin,np.logaddexp(0,-b*margin),label=f"beta={b:g}",color=color,lw=2)
  axes[1].plot(margin,-b/(1+np.exp(b*margin)),label=f"beta={b:g}",color=color,lw=2)
 for ax in axes:ax.axvline(0,color="#AAA79F",ls=":");ax.grid();ax.legend();ax.set_xlabel("Relative chosen-vs-rejected log-probability margin")
 axes[0].set(title="DPO loss",ylabel="-log sigmoid(beta x margin)")
 axes[1].set(title="Gradient with respect to margin",ylabel="d(loss) / d(margin)")
 save(fig,"02-beta-loss-gradient")
 # A normalized three-outcome example; both preferred and rejected probabilities fall.
 fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained");x=np.arange(3)
 axes[0].bar(x-.18,[.2,.3,.5],.36,label="Reference",color="#A7B3AF")
 axes[0].bar(x+.18,[.1,.05,.85],.36,label="Policy",color=COLORS[0])
 axes[0].set(xticks=x,xticklabels=["Chosen","Rejected","Other"],ylim=(0,1),ylabel="Probability",title="One normalized distribution");axes[0].legend()
 cases=m["dpo_cases"];axes[1].axis("off")
 table=axes[1].table(cellText=[[c["name"].replace("preferred_probability_falls","Both fall"),f'{c["margin"]:.4f}',f'{c["official_loss"]:.4f}'] for c in cases],
 colLabels=["Case","Margin","Loss"],cellLoc="center",loc="center",colWidths=[.52,.24,.24])
 table.auto_set_font_size(False);table.set_fontsize(11);table.scale(1,2.2)
 axes[1].set_title(f"Exact TRL 0.8.6 calculation, beta={beta:g}")
 save(fig,"03-relative-odds")
 # Full original Breeze first sequence, including the two BOS tokens.
 row=m["official_tokenization"]["all_rows"][0];labels=row["chosen_labels"];L=len(labels)
 values=[0 if v==-100 else 2 if i==L-1 else 1 for i,v in enumerate(labels)]
 fig,ax=plt.subplots(figsize=(11,3.5),layout="constrained")
 ax.imshow([values],cmap=ListedColormap(["#DADBD6",COLORS[0],COLORS[1]]),vmin=0,vmax=2,aspect="auto",extent=[0,L,1,0])
 ax.set(yticks=[],xlabel="Token position (zero based)",xticks=sorted(set([0,1,2,row["prompt_length"],L-1,L])),
        title=f'Original Breeze pair: {row["prompt_length"]} masked prompt tokens + {row["chosen_targets"]} scored tokens')
 ax.text(.01,-.42,f'First IDs: {row["prompt_first_ids"]}     Last ID: {row["chosen_ids"][-1]} (EOS)',transform=ax.transAxes)
 save(fig,"04-breeze-mask")
 # Count characters in the original data instead of inferring length from the prompt.
 fig,ax=plt.subplots(figsize=(11,4.5),layout="constrained")
 for key,offset,color in [("support_han",-.1,COLORS[0]),("oppose_han",.1,COLORS[1])]:
  vals=m["data"][key];ax.scatter(np.arange(len(vals))+1+offset,vals,label=f'{key}: {sum(v>=20 for v in vals)}/{len(vals)} >=20 Han',s=30,color=color)
 ax.axhline(20,color="#77766E",ls="--",label="20 Han characters")
 ax.set(xlabel="Official training record ID",ylabel="Han character count",title="Original pair text lengths");ax.legend();ax.grid(axis="y")
 save(fig,"05-training-text-lengths")
 conditions=r["conditions"]
 # Loss is recorded on each current minibatch before its optimizer update.
 fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout="constrained")
 for c,color in zip(conditions,COLORS):
  h=c["history"];xs=[v["update"] for v in h]
  axes[0].plot(xs,[v["loss"] for v in h],marker="o",ms=3,color=color,label=c["name"])
  axes[1].plot(xs,[v["learning_rate"] for v in h],marker="o",ms=3,color=color,label=c["name"])
 for ax in axes:ax.set_xlabel("Optimizer update");ax.grid();ax.legend(fontsize=9)
 axes[0].set(ylabel="Current minibatch DPO loss",title=f'Actual training, beta={r["settings"]["beta"]:g}')
 axes[1].set(ylabel="Learning rate used in this update",title="Warmup and decay")
 save(fig,"06-training-loss")
 # The first 10 are also training data; the other 40 are untrained only for N=10.
 fig,ax=plt.subplots(figsize=(11,4.8),layout="constrained");x=np.arange(len(conditions));w=.36
 first=[np.mean([p["relative_support_margin"] for p in c["pair_scores"][:10]]) for c in conditions]
 rest=[np.mean([p["relative_support_margin"] for p in c["pair_scores"][10:]]) for c in conditions]
 ax.bar(x-w/2,first,w,label="Records 1-10",color=COLORS[0]);ax.bar(x+w/2,rest,w,label="Records 11-50",color=COLORS[1])
 ax.axhline(0,color="#77766E",lw=1);ax.set(xticks=x,xticklabels=[c["name"] for c in conditions],
 ylabel="Mean relative support log-probability margin",title="Positive: moves toward support | Negative: moves toward oppose")
 ax.legend();ax.grid(axis="y");save(fig,"07-relative-support-margin")
 # Plot both absolute sequence log-probability changes.
 cols=min(2,len(conditions));rows=math.ceil(len(conditions)/cols)
 fig,axes=plt.subplots(rows,cols,figsize=(11,4.2*rows),layout="constrained",squeeze=False)
 for i,c in enumerate(conditions):
  ax=axes.flat[i];ds=np.array([p["support_logp"]-q["support_logp"] for p,q in zip(c["pair_scores"],r["reference_pairs"])])
  do=np.array([p["oppose_logp"]-q["oppose_logp"] for p,q in zip(c["pair_scores"],r["reference_pairs"])])
  lo=min(float(ds.min()),float(do.min()),0)-2;hi=max(float(ds.max()),float(do.max()),0)+2
  ax.scatter(do,ds,s=27,color=COLORS[i%len(COLORS)],alpha=.8);ax.plot([lo,hi],[lo,hi],color="#77766E",ls="--")
  ax.axhline(0,color="#C6C6BE");ax.axvline(0,color="#C6C6BE")
  ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel="Change in oppose sequence log P",ylabel="Change in support sequence log P",title=c["name"])
 for ax in list(axes.flat)[len(conditions):]:ax.axis("off")
 save(fig,"08-absolute-log-probability")
 # All 10 real responses per condition; crosses mark max-token truncation.
 fig,ax=plt.subplots(figsize=(11,5),layout="constrained")
 groups=[("Untrained baseline",r["baseline"])]+[(c["name"],c["outputs"]) for c in conditions]
 for i,(name,outputs) in enumerate(groups):
  ax.plot([o["id"] for o in outputs],[o["han_characters"] for o in outputs],marker="o",ms=4,lw=1.5,label=name,color=COLORS[i%len(COLORS)])
  cut=[o for o in outputs if not o["ended_with_eos"]]
  if cut:ax.scatter([o["id"] for o in cut],[o["han_characters"] for o in cut],marker="x",s=100,lw=2,color="#A32121")
 ax.axhline(20,color="#77766E",ls="--");ax.set(xlabel="Test prompt ID",ylabel="Han characters in returned text",
 title=f'Real greedy outputs: max_new_tokens={r["settings"]["max_new_tokens"]}; red cross = no EOS')
 ax.legend(fontsize=9,ncol=2);ax.grid(axis="y");save(fig,"09-output-lengths")
 # Actual work performed in this run.
 fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
 labels=[c["name"] for c in conditions];y=np.arange(len(conditions))
 for ax,key,title in zip(axes,["pair_exposures","updates"],["Preference-pair exposures","Optimizer updates"]):
  vals=[c[key] for c in conditions];bars=ax.barh(y,vals,color=[COLORS[i%len(COLORS)] for i in y]);ax.bar_label(bars,padding=4)
  ax.set(yticks=y,yticklabels=labels,title=title,xlim=(0,max(vals)*1.23));ax.invert_yaxis();ax.grid(axis="x")
 save(fig,"10-training-budget")
 return files
if __name__=="__main__":
 import argparse
 p=argparse.ArgumentParser();p.add_argument("--mechanics",default="experiments/root_genai2024_hw6/mechanics-default.json")
 p.add_argument("--training",default="experiments/root_genai2024_hw6/local-default/results.json")
 p.add_argument("--out",default="assets/experiments/root-genai2024-hw6")
 a=p.parse_args();print(json.dumps([str(x.relative_to(ROOT)).replace("\\","/") for x in render(ROOT/a.mechanics,ROOT/a.training,ROOT/a.out)]))
