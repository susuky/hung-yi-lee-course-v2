"""Plots drawn from saved HW3 results. Call make_all() after regenerating results."""
from pathlib import Path
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from face_lab import LAB,OUT,LABELS
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":11,"figure.dpi":120})
COLORS=["#236b8e","#c55735","#299568","#8060aa"]
def finish(fig,name):
 fig.savefig(LAB/name,dpi=150,bbox_inches="tight",facecolor="white");plt.close(fig)
def cellplot(ax,a,title="",cmap="Blues",fmt=".2f",vmin=None,vmax=None):
 a=np.array(a);im=ax.imshow(a,cmap=cmap,vmin=vmin,vmax=vmax)
 lo=float(a.min()) if vmin is None else vmin; hi=float(a.max()) if vmax is None else vmax
 for (i,j),v in np.ndenumerate(a):
  rgb=im.cmap(im.norm(v))[:3]
  luminance=.2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2]
  ax.text(j,i,format(v,fmt),ha="center",va="center",fontsize=10,color="white" if luminance<.48 else "#152b35")
 ax.set_title(title);ax.set_xticks(range(a.shape[1]));ax.set_yticks(range(a.shape[0]))
 return im
def make_all():
 n=json.loads((LAB/"results.json").read_text(encoding="utf-8"))["groups"]
 s=json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
 d=np.load(OUT/"data.npz");a=np.load(OUT/"diagnostics.npz")
 dg=json.loads((OUT/"diagnostics.json").read_text(encoding="utf-8"))
 selected=s["selected"];models=list(s["models"])
 # Raw pixels and real examples.
 fig,ax=plt.subplots(2,4,figsize=(12,6))
 for c in range(7):
  i=int(d["train"][np.flatnonzero(d["labels"][d["train"]]==c)[0]])
  ax.flat[c].imshow(d["pixels"][i],cmap="gray",vmin=0,vmax=255)
  ax.flat[c].set_title(f"{c}: {LABELS[c]}\nFER row {i}");ax.flat[c].axis("off")
 cellplot(ax.flat[7],n["pixels"]["toy_image"],"Nine slide values\n(separate 3 x 3 toy)",fmt=".0f",cmap="gray",vmin=0,vmax=255)
 fig.tight_layout();finish(fig,"01-pixels.png")
 # Hand calculation complete chain.
 q=n["convolution"];fig,ax=plt.subplots(1,4,figsize=(13,3.4))
 for axis,key,title in zip(ax,["input","kernel","activation","input_gradient"],["Input","Shared 2 x 2 filter","ReLU output","d loss / d input"]):
  val=q.get(key)
  if val is None:
   aliases={"input":"x","kernel":"kernel","activation":"relu","input_gradient":"input_gradient"}
   val=q.get(aliases[key])
  cellplot(axis,val,title,cmap="coolwarm" if key=="input_gradient" else "Blues",fmt=".3f")
 fig.tight_layout();finish(fig,"02-convolution.png")
 # All epoch curves; pre-update sample training loss and post-epoch validation.
 fig,axes=plt.subplots(1,2,figsize=(12,4.2))
 for i,name in enumerate(models):
  h=json.loads((OUT/name/"history.json").read_text(encoding="utf-8"))
  axes[0].plot([x["epoch"] for x in h],[x["validation"]["accuracy"] for x in h],label=name,color=COLORS[i])
  axes[1].plot([x["epoch"] for x in h[1:]],[x["sampled_training"]["mean_loss"] for x in h[1:]],label=name,color=COLORS[i])
 axes[0].set(title="Validation after each epoch",xlabel="Epoch",ylabel="Accuracy",ylim=(0,.6))
 axes[1].set(title="Training loss before each batch update",xlabel="Epoch",ylabel="Mean cross entropy")
 axes[0].legend(loc="lower right");axes[1].legend(loc="upper right")
 for axis in axes:axis.grid(alpha=.2)
 fig.tight_layout();finish(fig,"03-learning-curves.png")
 # Best checkpoint split table bars, last validation separately.
 fig,axes=plt.subplots(1,2,figsize=(12.8,4.6))
 x=np.arange(len(models));w=.19
 for j,split in enumerate(["train","valid","public","private"]):
  vals=[s["models"][m]["evaluations"]["best"]["splits"][split]["accuracy"] for m in models]
  axes[0].bar(x+(j-1.5)*w,vals,w,label=split)
 axes[0].set(xticks=x,xticklabels=models,ylim=(0,.72),ylabel="Accuracy",title="Best-by-validation checkpoint")
 axes[0].legend(ncol=4,loc="upper center",fontsize=8)
 for j,tag in enumerate(["best","last"]):
  vals=[s["models"][m]["evaluations"][tag]["splits"]["valid"]["accuracy"] for m in models]
  bars=axes[1].bar(x+(j-.5)*.3,vals,.3,label=tag)
  axes[1].bar_label(bars,labels=[f"{v:.3f}" for v in vals],padding=2,fontsize=8)
 axes[1].set(xticks=x,xticklabels=models,ylim=(0,.62),title="Validation: chosen vs last",ylabel="Accuracy")
 axes[1].legend(loc="upper center",ncol=2)
 for axis in axes:axis.tick_params(axis="x",rotation=20)
 fig.tight_layout();finish(fig,"04-model-results.png")
 # Validation confusion counts and normalized values.
 cm=np.array(s["models"][selected]["evaluations"]["best"]["splits"]["valid"]["confusion"])
 shares=cm/cm.sum(1,keepdims=True)
 fig,ax=plt.subplots(1,2,figsize=(13,5.7))
 cellplot(ax[0],cm,"Validation counts",fmt=".0f",vmin=0,vmax=int(cm.max()))
 cellplot(ax[1],shares,"Each true-class row sums to 1",fmt=".2f",vmin=0,vmax=1)
 for axis in ax:
  axis.set_xticks(range(7),LABELS,rotation=45,ha="right");axis.set_yticks(range(7),LABELS)
  axis.set(xlabel="Predicted class",ylabel="True class")
 fig.tight_layout();finish(fig,"05-confusion.png")
 # Representative and high-confidence errors.
 fig,ax=plt.subplots(2,7,figsize=(15,6.7))
 for j,e in enumerate(dg["examples"]):
  axis=ax.flat[j];axis.imshow(a["example_pixels"][j],cmap="gray",vmin=0,vmax=255)
  axis.set_title(f"row {e['original_row']}\ntrue {LABELS[e['true']]}\npred {LABELS[e['predicted']]} {max(e['probabilities']):.3f}",fontsize=9)
  axis.axis("off")
 fig.suptitle("Top: first correct per class   |   Bottom: most-confident errors",fontsize=12)
 fig.tight_layout(h_pad=3,rect=(0,0,1,.94));finish(fig,"06-face-examples.png")
 # Saliency: probability target matches TA; score target matches Simonyan.
 show=[0,3,7];fig,ax=plt.subplots(len(show),5,figsize=(12.8,7.8))
 titles=["Original","|d logit / dx|","|d probability / dx|","Mean mask (threshold .5)","8 x 8 occlusion"]
 for row,j in enumerate(show):
  vals=[a["example_pixels"][j]/255.,a["example_heatmaps"][j,0],a["example_heatmaps"][j,1],a["example_masked"][j],a["example_occlusion_logit_drop"][j]]
  for col,v in enumerate(vals):
   cmap="gray" if col in [0,3] else ("coolwarm" if col==4 else "magma")
   if col==4:
    limit=max(float(np.abs(v).max()),1e-9)
    im=ax[row,col].imshow(v,cmap=cmap,vmin=-limit,vmax=limit)
    fig.colorbar(im,ax=ax[row,col],fraction=.046,pad=.02)
   else:ax[row,col].imshow(v,cmap=cmap,vmin=0,vmax=1)
   ax[row,col].axis("off")
   if row==0:ax[row,col].set_title(titles[col],fontsize=9)
  ax[row,0].text(-.15,.5,f"row {dg['examples'][j]['original_row']}\ntarget class {dg['examples'][j]['predicted']}",transform=ax[row,0].transAxes,ha="right",va="center")
 fig.tight_layout();finish(fig,"07-saliency.png")
 # Actual feature maps for one saved example.
 for layer,count,number in [("conv1",8,8),("conv2",16,9)]:
  vals=a["example_"+layer][3];fig,ax=plt.subplots(2 if count==8 else 4,4,figsize=(9,5.9 if count==8 else 10.8))
  for j,axis in enumerate(ax.flat):
   axis.imshow(vals[j],cmap="viridis",vmin=0,vmax=max(float(vals.max()),1e-9));axis.set_title(f"filter {j} / mean {vals[j].mean():.3f}",fontsize=9);axis.axis("off")
  fig.suptitle(f"{layer}: same face row {dg['examples'][3]['original_row']}");fig.tight_layout(h_pad=1.8,rect=(0,0,1,.95))
  finish(fig,f"{number:02d}-{layer}-outputs.png")

 # Initial/best filter maximization starts from identical noise per filter.
 for layer,count,number in [("conv1",8,10),("conv2",16,11)]:
  rows=count//4;fig,axes=plt.subplots(rows,8,figsize=(16,2.55*rows+1))
  for k in range(count):
   rr=k//4;cc=k%4
   for tag,offset in [("initial",0),("best",4)]:
    axis=axes[rr,cc+offset]
    axis.imshow(a[tag+"_"+layer+"_snapshots"][k,-1],cmap="gray",vmin=0,vmax=1)
    val=a[tag+"_"+layer+"_objective"][k,-1]
    axis.set_title(f"{tag}: filter{k}\nmean={val:.3f}",fontsize=9);axis.axis("off")
  fig.suptitle(layer+": input after 200 ascent steps; fixed 0..1 display")
  fig.tight_layout(h_pad=2,rect=(0,0,1,.95));finish(fig,f"{number:02d}-{layer}-ascent.png")
 # A real sequence of ascent frames and the objective after every step.
 layer="conv2";k=11;steps=[0,1,10,50,100,200]
 fig=plt.figure(figsize=(13,5.8));gs=fig.add_gridspec(2,6,height_ratios=[1,1.3])
 for j,step in enumerate(steps):
  axis=fig.add_subplot(gs[0,j]);axis.imshow(a["best_conv2_snapshots"][k,j],cmap="gray",vmin=0,vmax=1)
  axis.set_title(f"step{step}\n{a['best_conv2_objective'][k,step]:.3f}",fontsize=9);axis.axis("off")
 axis=fig.add_subplot(gs[1,:])
 axis.plot(a["best_conv2_objective"][k],color=COLORS[0]);axis.set(xlabel="Ascent step",ylabel="Mean ReLU activation",title=f"Fixed best CNN, conv2 filter{k}");axis.grid(alpha=.2)
 fig.tight_layout();finish(fig,"12-ascent-steps.png")
 # Class maximization.
 fig,axes=plt.subplots(1,7,figsize=(14,3))
 for c,axis in enumerate(axes):
  axis.imshow(a["class_max_images"][c],cmap="gray",vmin=0,vmax=1)
  axis.set_title(f"{LABELS[c]}\nlogit {a['class_max_logit_trace'][c,-1]:.2f}",fontsize=10);axis.axis("off")
 fig.suptitle("Optimize input for a fixed class logit: 100 steps, pixels clipped to [0,1]")
 fig.tight_layout();finish(fig,"13-class-max.png")
 # FGSM evidence and random-sign comparison.
 fg=dg["fgsm"]["results"];fig,axes=plt.subplots(1,2,figsize=(12,4))
 xx=[r["epsilon_gray_levels"] for r in fg]
 axes[0].plot(xx,[r["accuracy"] for r in fg],"-o",label="FGSM",color=COLORS[1])
 axes[0].scatter([4],[dg["fgsm"]["random_sign_control"]["accuracy"]],marker="D",label="Random sign (seed5117)",color=COLORS[0],s=60)
 axes[0].set(xlabel="Maximum perturbation: gray levels / 255",ylabel="Accuracy",ylim=(-.02,1),title="First 256 FER PrivateTest examples")
 axes[0].legend(loc="upper right")
 axes[1].plot(xx,[r["loss"] for r in fg],"-o",color=COLORS[1])
 axes[1].set(xlabel="Maximum perturbation: gray levels / 255",ylabel="Mean true-class NLL",title="Same inputs and fixed model")
 for axis in axes:axis.grid(alpha=.2)
 fig.tight_layout();finish(fig,"14-fgsm-curves.png")
 logits=a["fgsm_logits"];pr=logits.argmax(2);truth=a["fgsm_labels"]
 examples=np.flatnonzero((pr[0]==truth)&(pr[3]!=truth))[:3]
 fig,axes=plt.subplots(3,3,figsize=(8,8))
 for row,j in enumerate(examples):
  clean=a["fgsm_images"][0,j];adv=a["fgsm_images"][3,j];delta=(adv-clean)*255
  axes[row,0].imshow(clean,cmap="gray",vmin=0,vmax=1)
  axes[row,1].imshow(delta,cmap="coolwarm",vmin=-4,vmax=4)
  axes[row,2].imshow(adv,cmap="gray",vmin=0,vmax=1)
  titles=[f"row {a['fgsm_indices'][j]}\ntrue/pred {LABELS[truth[j]]}","Actual delta\ncolor range -4..4",f"After FGSM\npred {LABELS[pr[3,j]]}"]
  for axis,title in zip(axes[row],titles):axis.set_title(title,fontsize=10);axis.axis("off")
 fig.tight_layout();finish(fig,"15-fgsm-examples.png")
 # Actual training augmentation and separately labeled toy.
 fig,axes=plt.subplots(2,4,figsize=(11,5.2))
 for j in range(4):
  axes[0,j].imshow(a["augmentation_original"][j],cmap="gray",vmin=0,vmax=1)
  axes[0,j].set_title(f"row {a['augmentation_indices'][j]}")
  axes[1,j].imshow(a["augmentation_transformed"][j],cmap="gray",vmin=0,vmax=1)
  f,dy,dx=a["augmentation_codes"][j];axes[1,j].set_title(f"flip={f}; dy={dy}, dx={dx}")
  axes[0,j].axis("off");axes[1,j].axis("off")
 fig.suptitle("First four actual training transformations; zero fill; label unchanged")
 fig.tight_layout();finish(fig,"16-augmentation.png")
 # Saliency hand calculation, all target definitions.
 q=n["saliency_targets"]
 keys=["score_gradient","probability_gradient","log_probability_gradient"]
 fig,ax=plt.subplots(figsize=(9,4));x=np.arange(4);width=.23
 for j,key in enumerate(keys):
  vals=q[key];ax.bar(x+(j-1)*width,vals,width,label=key.replace("_gradient",""))
 ax.axhline(0,color="#555",lw=.6);ax.set(xticks=x,xticklabels=[f"x{i}" for i in x],ylabel="Derivative",title="Same linear classifier, three scalar targets")
 ax.legend(loc="upper left",bbox_to_anchor=(1.01,1))
 fig.tight_layout();finish(fig,"17-saliency-targets.png")
 print("Saved17figures",flush=True)

if __name__=="__main__":make_all()
