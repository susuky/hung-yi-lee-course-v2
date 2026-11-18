"""Figures from saved compression experiments; no training."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/network-compression-2019"
FIG=ROOT/"assets/experiments/network-compression-2019";FIG.mkdir(parents=True,exist_ok=True)
read=lambda p:json.loads(Path(p).read_text(encoding="utf-8"))
A=read(OUT/"analysis.json");M=read(OUT/"mechanisms.json")
N=np.load(OUT/"mechanisms.npz");AA=np.load(OUT/"analysis-arrays.npz")
C=["#147d92","#d96532","#6258a5","#397852","#ac416f","#80734e"]
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":160,
 "axes.titlepad":12,"savefig.facecolor":"white"})
manifest=[]
def save(name,fig,purpose):
 fig.tight_layout(pad=1.5);path=FIG/(name+".png");fig.savefig(path,dpi=160,bbox_inches="tight");plt.close(fig)
 from PIL import Image
 with Image.open(path) as im:w,h=im.size
 manifest.append({"name":name,"path":str(path.relative_to(ROOT)).replace("\\","/"),"width":w,"height":h,"purpose":purpose})
def cond(name):return next(r for r in A["conditions"] if r["condition"]==name)
def heat(ax,a,title,cmap="coolwarm",numbers=False,fmt=".2f",vmin=None,vmax=None):
 a=np.asarray(a);im=ax.imshow(a,cmap=cmap,aspect="auto",vmin=vmin,vmax=vmax);ax.set_title(title)
 if numbers:
  for i in range(a.shape[0]):
   for j in range(a.shape[1]):
    rgba=im.cmap(im.norm(a[i,j]));lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
    ax.text(j,i,format(a[i,j],fmt),ha="center",va="center",color="black" if lum>.53 else "white",fontsize=10)
 return im
def seed_lines(ax,names,labels):
 vals=np.array([cond(c)["test_accuracy_values"] for c in names])*100
 for j,s in enumerate([17,29,43]):ax.plot(range(len(names)),vals[:,j],"o--",color=C[j],label=f"seed {s}",lw=1.5)
 ax.set_xticks(range(len(names)),labels);ax.set_ylabel("Test accuracy (%)");ax.legend();ax.grid(axis="y",alpha=.2)
 return vals
# 01
fig,axs=plt.subplots(1,2,figsize=(11,4.6))
for kind,col in zip(["standard","depthwise"],C):
 rr=[cond(f"{kind}-c{c}") for c in [4,8,16]]
 models=[next(r for r in A["models"] if r["condition"]==f"{kind}-c{c}") for c in [4,8,16]]
 for ax,key in zip(axs,["parameters","macs"]):
  ax.errorbar([r[key] for r in models],[r["test_accuracy_mean"]*100 for r in rr],
   yerr=[r["test_accuracy_sample_sd"]*100 for r in rr],fmt="o-",capsize=4,label=kind,color=col)
  for r,m,c in zip(rr,models,[4,8,16]):
   offset=(-22,13) if key=="parameters" and kind=="standard" and c==8 else ((10,-20) if key=="parameters" and kind=="depthwise" and c==16 else (5,6))
   ax.annotate(f"c={c}",(m[key],r["test_accuracy_mean"]*100),xytext=offset,textcoords="offset points",fontsize=9)
for ax,xlab in zip(axs,["Parameters, including bias","Conv + linear MAC / image"]):
 ax.set(xscale="log",xlabel=xlab,ylabel="Test accuracy (%)");ax.legend();ax.grid(alpha=.2)
from matplotlib.ticker import NullLocator
axs[0].set_xticks([2000,4000,8000,16000,32000],["2k","4k","8k","16k","32k"])
axs[1].set_xticks([50000,100000,250000,500000,1000000,2000000],["50k","100k","250k","500k","1M","2M"])
for ax in axs:ax.xaxis.set_minor_locator(NullLocator())
save("01-width-frontier",fig,"Three widths, three seeds; mean and sample SD.")
# 02
fig,axs=plt.subplots(1,2,figsize=(11,4.6));names=["Conv 1","Stage 2","Stage 3","Classifier"]
for ax,mode in zip(axs,["parameters","macs"]):
 for idx,(kind,c) in enumerate([("standard",16),("depthwise",16)]):
  if kind=="standard":
   p=[9*c+c,18*c*c+2*c,72*c*c+4*c,360*c+10];mac=[784*9*c,196*18*c*c,49*72*c*c,360*c]
  else:
   p=[9*c+c,9*c+c+2*c*c+2*c,18*c+2*c+8*c*c+4*c,360*c+10];mac=[784*9*c,196*(9*c+2*c*c),49*(18*c+8*c*c),360*c]
  ax.bar(np.arange(4)+(idx-.5)*.34,p if mode=="parameters" else mac,width=.34,label=kind,color=C[idx])
 ax.set_xticks(range(4),names,rotation=15);ax.set_ylabel("Count");ax.set_title(mode.title());ax.legend()
save("02-layer-costs",fig,"Exact per-layer counts at width16.")
# 03
fig,axs=plt.subplots(1,2,figsize=(11,4.6))
for kind,col in zip(["standard","depthwise"],C):
 for c,style in zip([4,8,16],[":","--","-"]):
  r=read(OUT/f"{kind}-c{c}-s17.json");h=r["history"]
  axs[0].plot([x["epoch"] for x in h],[x["val"]["ce"] for x in h],style,color=col,label=f"{kind} c{c}")
  axs[1].plot([x["epoch"] for x in h],[x["val"]["accuracy"]*100 for x in h],style,color=col,label=f"{kind} c{c}")
axs[0].set(xlabel="Epoch",ylabel="Validation CE",yscale="log");axs[1].set(xlabel="Epoch",ylabel="Validation accuracy (%)")
axs[0].legend(fontsize=9,ncol=2);axs[1].grid(alpha=.2)
save("03-learning-curves",fig,"Seed17 validation histories; every epoch including initialization.")
# 04
fig,axs=plt.subplots(1,2,figsize=(11,4.6))
imm=[r["immediate_comparison"]["test"]["metrics"]["accuracy"] for r in A["channel_pruning_immediate"]]
v=np.array([imm,cond("structured-half")["test_accuracy_values"],cond("standard-c8")["test_accuracy_values"]])*100
for j,s in enumerate([17,29,43]):axs[0].plot(range(3),v[:,j],"o--",label=f"seed {s}",color=C[j])
axs[0].set_xticks(range(3),["Just pruned","Fine-tuned","Scratch c8"]);axs[0].set_ylabel("Test accuracy (%)");axs[0].legend()
axs[1].bar(["Teacher c16","Physical c8"],[29066,8778],color=C[:2]);axs[1].set_ylabel("Dense parameter slots")
save("04-channel-pruning",fig,"Abrupt loss after channel deletion, then fine-tuning; physically smaller parameter arrays.")
# 05
fig,ax=plt.subplots(figsize=(11,4.6))
seed_lines(ax,["unstructured-inherited","unstructured-reset-original","unstructured-reset-random","unstructured-reset-original-new-order"],
 ["Trained values","Original init","New init","Original + new order"])
save("05-mask-initialization",fig,"Same mask and retraining budget; seed-paired results.")
# 06
fig,axs=plt.subplots(1,2,figsize=(11,4.6));meta=read(OUT/"standard-c16-s17.json")
mask=np.load(OUT/"followups/unstructured-mask-s17.npz")["mask"]
entry=next(e for e in meta["layout"] if e["name"]=="p.wf")
heat(axs[0],mask[entry["start"]:entry["end"]].reshape(10,576),"Classifier mask (10 × 576)","Blues",vmin=0,vmax=1)
axs[0].images[-1].set_interpolation("nearest")
axs[0].set(xlabel="Flattened feature",ylabel="Class")
rr=A["unstructured_masks"][0]["layers"];rr=[r for r in rr if len(r["shape"])>1]
axs[1].bar([r["name"].replace("p.","") for r in rr],[100*r["retained_slots"]/r["slots"] for r in rr],color=C[:4]);axs[1].set_ylabel("Weights retained (%)");axs[1].axhline(20,ls="--",color="grey")
save("06-mask-distribution",fig,"Global 20% threshold produces different retention by layer.")
# 07
fig,axs=plt.subplots(1,2,figsize=(10.5,4.5))
axs[0].bar(["|w1| = 0.1","|w2| = 1"],[.5,.05],color=C[:2]);axs[0].set(ylabel="Actual deletion loss",title="Curvature changes the ranking")
axs[1].bar(["Delete w1","Delete w2","Sum of\nsingles","Delete both"],[.5,.5,1,2],color=[C[0],C[1],C[2],C[3]]);axs[1].set(ylabel="Loss increase",title="Off-diagonal interaction")
save("07-curvature-pruning",fig,"Two exact quadratic examples of OBD saliency and correlated deletion.")
# 08
fig,axs=plt.subplots(1,2,figsize=(10.5,4.5));kd=M["distillation"]
for ax,T in zip(axs,[1,100]):
 r=next(x for x in kd if x["T"]==T)
 ax.bar(["1","7","9"],r["teacher_p"],color=C[:3]);ax.set(ylim=(0,1.05),title=f"Teacher logits (100, 10, 1)\nT={T}",ylabel="Probability")
 for i,p in enumerate(r["teacher_p"]):ax.text(i,p+.025,f"{p:.4f}",ha="center")
save("08-temperature",fig,"Teacher distribution at T1 and T100.")
# 09
fig,axs=plt.subplots(1,2,figsize=(11,4.5))
for j in range(3):
 axs[0].plot([r["T"] for r in kd],[r["gradient"][j] for r in kd],"o-",label=f"class {j}")
 axs[1].plot([r["T"] for r in kd],[r["gradient_times_T2"][j] for r in kd],"o-",label=f"class {j}")
 axs[1].axhline(kd[0]["centered_high_T_gradient"][j],ls=":",alpha=.5)
for ax,title in zip(axs,["Exact CE gradient","T squared × exact gradient"]):
 ax.set(xscale="log",xlabel="T",title=title);ax.legend();ax.grid(alpha=.2)
save("09-temperature-gradient",fig,"Exact gradient and high-temperature centered-logit limit.")
# 10
fig,ax=plt.subplots(figsize=(9.5,4.5));seed_lines(ax,["depthwise-c4","distill-T1","distill-T4"],["Hard labels","KD T=1","KD T=4"])
save("10-distillation-results",fig,"Paired seed results keep mixed gains and losses.")
# 11
fig,axs=plt.subplots(2,4,figsize=(10,5.3))
for row,key in enumerate(["improved","hurt"]):
 for j in range(4):
  ax=axs[row,j];prefix=f"kdT4_{key}"
  ax.imshow(AA[prefix+"_images"][j],cmap="gray");y=int(AA[prefix+"_truth"][j]);h=int(AA[prefix+"_hard_logits"][j].argmax());d=int(AA[prefix+"_kd_logits"][j].argmax())
  ax.set_title(f"{key}: truth {y}\nhard {h} → KD {d}",fontsize=10);ax.axis("off")
save("11-distillation-examples",fig,"First four test-index ordered improved and hurt examples, seed17 T4.")
# 12
fig,axs=plt.subplots(1,3,figsize=(11,4))
weight_lim=max(np.abs(AA["classroom_weights"]).max(),np.abs(AA["classroom_codebook"][AA["classroom_codes"]]).max())
for ax,a,title in zip(axs,[AA["classroom_weights"],AA["classroom_codes"],AA["classroom_codebook"][AA["classroom_codes"]]],
 ["Original values","Four cluster indices","Codebook reconstruction"]):
 is_index=title=="Four cluster indices"
 heat(ax,a,title,cmap="viridis" if is_index else "coolwarm",numbers=True,fmt=".0f" if is_index else ".1f",vmin=0 if is_index else -weight_lim,vmax=3 if is_index else weight_lim);ax.set_xticks([]);ax.set_yticks([])
save("12-codebook",fig,"Lecture matrix and rounded cluster means, exactly from frame50.")
# 13
fig,axs=plt.subplots(1,2,figsize=(11,4));r=M["codebook"]
axs[0].bar(range(16),r["weight_gradient"],color=[C[i] for i in r["assignments"]]);axs[0].set(xlabel="Weight index",ylabel="Gradient of shared weight")
axs[1].bar(range(4),r["centroid_gradient_sum"],color=C[:4]);axs[1].set(xlabel="Centroid",ylabel="Sum of gradients",xticks=range(4))
save("13-centroid-gradients",fig,"Repeated use of one centroid adds gradients.")
# 14
fig,axs=plt.subplots(1,2,figsize=(10.5,4.3))
axs[0].bar(["Dense float32","Fixed indices\n+ codebook","Huffman indices\n+ codebook"],[64,20,20],color=C[:3]);axs[0].set_ylabel("Payload bytes")
axs[1].bar(["Fixed","Huffman"],[32,28],color=C[:2]);axs[1].set_ylabel("Index bits");axs[1].set_title("Both round up to four bytes")
save("14-huffman-overhead",fig,"Small example bit savings and byte rounding; tree description separate.")
# 15
fig,axs=plt.subplots(1,2,figsize=(11,4.8))
for ax,kind in zip(axs,["standard-c16","depthwise-c4"]):
 for seed,col in zip([17,29,43],C):
  rr=[next(r for r in A["deployment"]["models"] if r["name"]==f"{kind}-s{seed}" and r["format"]==f) for f in ["int4","int8","fp16","fp32"]]
  ax.plot([r["total_bytes"] for r in rr],[r["test"]["accuracy"]*100 for r in rr],"o-",color=col,label=f"seed {seed}")
  if seed==17:
   for r in rr:ax.annotate(r["format"],(r["total_bytes"],r["test"]["accuracy"]*100),xytext=(2,8),textcoords="offset points",fontsize=9)
 ax.set(xscale="log",xlabel="Actual bytes (weights + metadata)",ylabel="Test accuracy (%)",title=kind);ax.legend();ax.grid(alpha=.2)
for ax,ticks,labels in zip(axs,[[15000,30000,60000,120000],[2000,4000,8000]],[["15k","30k","60k","120k"],["2k","4k","8k"]]):
 ax.set_xticks(ticks,labels);ax.xaxis.set_minor_locator(NullLocator())
save("15-storage-accuracy",fig,"Actual reloaded format accuracy, three seeds for two models.")
# 16
fig,axs=plt.subplots(1,2,figsize=(11,4.3))
for ax,kind in zip(axs,["standard-c16","depthwise-c4"]):
 rr=[r for r in A["deployment"]["models"] if r["name"].startswith(kind)]
 for f,col in zip(["fp16","int8","int4"],C):
  x=[r for r in rr if r["format"]==f]
  ax.plot([17,29,43],[r["changed_predictions"] for r in x],"o-",label=f,color=col)
 ax.set(xticks=[17,29,43],xlabel="Seed",ylabel="Changed test predictions / 10,000",title=kind);ax.legend()
save("16-quantized-predictions",fig,"Changed labels after actual file reload, relative to each float32 checkpoint.")
# 17
fig,ax=plt.subplots(figsize=(9.5,4.4));rr=[r for r in A["sparse_storage"]["models"] if r["seed"]==17]
ax.bar([r["encoding"] for r in rr],[r["weight_bytes"] for r in rr],label="Weight payload",color=C[0])
ax.bar([r["encoding"] for r in rr],[r["metadata_bytes"] for r in rr],bottom=[r["weight_bytes"] for r in rr],label="Metadata",color=C[1])
for i,r in enumerate(rr):ax.text(i,r["total_bytes"]+2000,f'{r["total_bytes"]:,}',ha="center")
ax.set(ylabel="Bytes",ylim=(0,132000));ax.legend()
save("17-sparse-storage",fig,"Same 5911 retained positions serialized four ways.")
# 18
fig,axs=plt.subplots(1,2,figsize=(11,4.4));r=N["binary_training"][:30]
axs[0].plot(r[:,0],r[:,1],"o-",color=C[0],label="Real shadow");axs[0].axhline(0,color="grey",lw=.8)
axs[1].step(r[:,0],r[:,2],where="post",color=C[1],label="Binary forward");axs[1].axhline(.3,ls="--",color=C[2],label="Target 0.3")
for ax in axs:ax.set_xlabel("Update");ax.legend();ax.grid(alpha=.2)
save("18-real-shadow",fig,"Real-valued accumulator and binary forward values.")
# 19
fig,axs=plt.subplots(1,2,figsize=(11,3.8));w=N["binary_dot_w"];x=N["binary_dot_x"]
heat(axs[0],np.stack([w,x,w*x]),"Eight signed products",numbers=True,fmt="+.0f",vmin=-1,vmax=1);axs[0].set_yticks(range(3),["w","x","w × x"]);axs[0].set_xticks(range(8))
axs[1].bar(["Matches","Mismatches","Dot product"],[6,2,4],color=C[:3]);axs[1].set_title("2 × 6 − 8 = 4")
save("19-xnor-popcount",fig,"Popcount converted back to a signed inner product.")
# 20
fig,axs=plt.subplots(1,2,figsize=(11,4.4));lr=read(OUT/"low-rank/results.json");rr=lr["ranks"]
axs[0].plot([r["rank"] for r in rr],[r["model_parameters"] for r in rr],"o-",color=C[0]);axs[0].axhline(29066,ls="--",color="grey",label="Original");axs[0].set(xlabel="Classifier rank",ylabel="Whole-model parameters");axs[0].legend()
axs[1].plot([r["rank"] for r in rr],[r["test"]["accuracy"]*100 for r in rr],"o-",color=C[1]);axs[1].axhline(lr["full_test"]["accuracy"]*100,ls="--",color="grey");axs[1].set(xlabel="Classifier rank",ylabel="Test accuracy (%)")
save("20-low-rank-classifier",fig,"SVD factors actually evaluated through two linear layers.")
# 21
fig,axs=plt.subplots(1,3,figsize=(11,3.9))
arrays=[N["separable_full_output"][0],N["separable_output"][0],N["separable_relu_output"][0]]
lim=max(float(np.abs(a).max()) for a in arrays);lo=-lim;hi=lim
for ax,a,title in zip(axs,arrays,["Constructed full kernel","Depthwise + pointwise","Intermediate ReLU"]):
 heat(ax,a,title,numbers=True,vmin=lo,vmax=hi);ax.set_xticks(range(3));ax.set_yticks(range(3))
save("21-separable-equivalence",fig,"Linear factorization agrees; inserting ReLU changes the operation.")
# 22
fig,axs=plt.subplots(1,2,figsize=(10,4.4))
for ax,a,title in zip(axs,[N["shuffle_without"],N["shuffle_with"]],["Same groups twice","Shuffle between groups"]):
 heat(ax,(a!=0).astype(int),title,"Blues",vmin=0,vmax=1);ax.set(xlabel="Input channel",ylabel="Output channel");ax.set_xticks(range(9));ax.set_yticks(range(9))
save("22-shuffle-connectivity",fig,"Binary dependency map, two group pointwise layers.")
# 23
fig,axs=plt.subplots(1,2,figsize=(10.5,4.3))
axs[0].bar(["Full 3×3\n64 → 64","Fire\n64 → 16 → 64"],[36864,6144],color=C[:2]);axs[0].set_ylabel("Weights, excluding bias")
axs[1].bar(["Squeeze 1×1","Expand 1×1","Expand 3×3"],[1024,512,4608],color=C[:3]);axs[1].set_ylabel("Fire weight breakdown")
save("23-fire-count",fig,"A concrete Fire block; spatial area controls resulting MAC.")
# 24
fig,axs=plt.subplots(1,2,figsize=(11,4.5))
for ax,split in zip(axs,["val","test"]):
 for seed,col in zip([17,29,43],C):
  info=read(OUT/f"early-exit/heads-s{seed}.json");rr=info["curves"][split]
  ax.plot([r["mean_conv_linear_macs"]/1e6 for r in rr],[r["accuracy"]*100 for r in rr],"-",label=f"seed {seed}",color=col)
  r=info["selected_"+split];ax.scatter(r["mean_conv_linear_macs"]/1e6,r["accuracy"]*100,s=70,facecolor="white",edgecolor=col,zorder=4)
 ax.set(xlabel="Mean conv + linear MAC (million)",ylabel="Accuracy (%)",title=split);ax.legend();ax.grid(alpha=.2)
save("24-early-exit-frontier",fig,"Circles are validation-selected thresholds, retained on test.")
# 25
fig,axs=plt.subplots(1,2,figsize=(11,4.3));rr=A["early_exit"];base=np.zeros(3)
for i,label in enumerate(["Head 1","Head 2","Final"]):
 y=np.array([r["selected_test"]["exit_counts"][i]/100 for r in rr]);axs[0].bar([17,29,43],y,bottom=base,width=7,color=C[i],label=label);base+=y
axs[0].set(xticks=[17,29,43],xlabel="Seed",ylabel="Test examples (%)");axs[0].legend()
cost=rr[0]["selected_test"]["exit_macs"]
axs[1].bar(["Head 1","Head 2","Full path"],cost,color=C[:3]);axs[1].axhline(1924992,ls="--",color="grey",label="Original full model");axs[1].set_ylabel("MAC including preceding heads");axs[1].legend(fontsize=9)
save("25-exit-distribution",fig,"Real routing frequency and cost of each path.")
# 26
fig,axs=plt.subplots(1,2,figsize=(12,5))
for ax,b in zip(axs,[1,64]):
 rr=[r for r in A["timing"]["measurements"] if r["batch"]==b]
 y=np.array([r["median_ms_per_batch"]/b for r in rr]);lo=np.array([r["p25_ms_per_batch"]/b for r in rr]);hi=np.array([r["p75_ms_per_batch"]/b for r in rr])
 ax.errorbar(range(len(rr)),y,yerr=np.stack([y-lo,hi-y]),fmt="o",capsize=4,color=C[0])
 labels=[r["name"].replace("-s17","").replace("unstructured-inherited","Sparse zeros").replace("structured-half","Pruned channels") for r in rr]
 ax.set_xticks(range(len(rr)),labels,rotation=45,ha="right");ax.set(title=f"Batch {b}",ylabel="Milliseconds / image");ax.grid(alpha=.2)
save("26-cpu-timing",fig,"360 observations per case; median and interquartile interval; one CPU thread.")
# 27
fig,axs=plt.subplots(1,2,figsize=(11,4.3));rows=M["low_rank"]["rows"]
axs[0].plot([r["rank"] for r in rows],[r["factor_parameters"] for r in rows],"o-",label="Factors");axs[0].axhline(24,ls="--",color=C[1],label="Original 6 × 4");axs[0].set(xlabel="Rank",ylabel="Weight count",xticks=[1,2,3,4]);axs[0].legend()
axs[1].semilogy([r["rank"] for r in rows],[max(r["relative_error"],1e-16) for r in rows],"o-");axs[1].set(xlabel="Rank",ylabel="Relative Frobenius error",xticks=[1,2,3,4])
save("27-low-rank-budget",fig,"Rank below min dimension can still use more parameters: rank3 uses30 versus24.")
(ROOT/"sources/notes/20261116-twentyninth-compression2019-computed-assets.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"figures":len(manifest),"paths":[x["path"] for x in manifest]}),flush=True)
