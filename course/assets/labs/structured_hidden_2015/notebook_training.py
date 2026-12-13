"""Plots from a completed saved training run."""
import numpy as np
from notebook_tools import *
def training_figures(folder,summary,out,part):
 folder=Path(folder);manifest=[];models={m["id"]:m for m in summary["models"]}
 selected={family:models[name] for family,name in summary["selected"].items()}
 def save(f,name,title,ids):save_figure(f,out,name,title,manifest,ids)
 families=["single","independent","joint","sampled","latent"]
 splits=["train","valid","test","low_contrast_test","brightness_test","larger_test"]
 names=["train","valid","test","low contrast","brightness +0.1","larger target"]
 A=[[selected[k]["stages"]["best"]["metrics"][s]["mean_iou"] for s in splits] for k in families]
 f,a=plt.subplots(figsize=(10,4.3),layout="constrained");im=matrix(a,A,families,names,"Mean IoU of validation-selected models",fmt=".3f",vmin=0,vmax=1)
 f.colorbar(im,ax=a,label="Mean IoU",shrink=.8)
 save(f,"34-six-splits.png","五種訓練方式在六個資料集上的平均 IoU",["training"])
 with np.load(folder/summary["data_files"]["test"]) as d:
  image=d["images"][0].copy();gold=d["gold_boxes"][0].copy();domain=d["boxes"].copy()
 f,aa=plt.subplots(2,3,figsize=(10.5,7),layout="constrained");a=aa.ravel()
 a[0].imshow(image,cmap="gray",vmin=image.min(),vmax=image.max());draw_box(a[0],gold,COLORS[2],"gold",lw=2.5);a[0].set_title("Test image 0 · gold");a[0].legend(fontsize=8)
 for ax,family in zip(a[1:],families):
  m=selected[family];stage=folder/Path(m["path"]).parent/m["stages"]["best"]["file"]
  with np.load(stage) as z:box=domain[int(z["test_box_indices"][0])];overlap=float(z["test_iou"][0]);head=int(z["test_heads"][0])
  ax.imshow(image,cmap="gray",vmin=image.min(),vmax=image.max());draw_box(ax,gold,COLORS[2],"gold","--",2);draw_box(ax,box,COLORS[1],"prediction","-",2)
  ax.set_title(f"{family}: IoU {overlap:.3f}, h={head}\n{m['id']}",fontsize=10)
 a[1].legend(fontsize=8,loc="upper right")
 for ax in aa.flat:ax.set_xticks(range(image.shape[1]));ax.set_yticks(range(image.shape[0]));ax.tick_params(labelsize=8)
 save(f,"35-same-image-predictions.png","同一張測試圖，五個模型分別畫在哪裡",["training"])
 if part=="localization":
  m=selected["joint"];tr=read_json(folder/m["path"])["trace"];xs=[z["step"] for z in tr]
  f,a=plt.subplots(2,2,figsize=(10,7),layout="constrained")
  a[0,0].plot(xs,[z["primal"] for z in tr],"o-",color=COLORS[0]);a[0,0].set_ylabel("Restricted QP optimum");a[0,0].set_title("Working-set objective")
  for split,color in [("train",COLORS[0]),("valid",COLORS[1])]:a[0,1].plot(xs,[z[split]["mean_iou"] for z in tr],"o-",label=split,color=color)
  a[0,1].set_ylim(-.03,1.03);a[0,1].set_ylabel("Mean IoU");a[0,1].legend();a[0,1].set_title("Validation can move in both directions")
  a[1,0].step(xs,[z["constraint_count"] for z in tr],where="mid",color=COLORS[2]);a[1,0].set_ylabel("Constraints");a[1,0].set_title("Working-set size")
  a[1,1].plot(xs,[z["max_violation"] for z in tr],"o-",color=COLORS[3]);a[1,1].axhline(0,c="gray",lw=.8);a[1,1].set_ylabel("Maximum violation");a[1,1].set_title("Complete inference oracle")
  for ax in a.flat:ax.set_xlabel("Saved cutting-plane step");ax.grid(alpha=.15)
  f.suptitle(m["id"],fontsize=12)
  save(f,"36-training-trajectory.png","完整訓練中，限制增加與驗證表現的實際軌跡",["training"])
 else:
  latent=[m for m in summary["models"] if m["mode"]=="latent"]
  zero=next((m for m in latent if m["latent_seed"] is None),None)
  seeded=sorted((m for m in latent if m["latent_seed"] is not None),key=lambda m:(-m["stages"]["best"]["metrics"]["valid"]["mean_iou"],m["C"],m["latent_seed"]))[0]
  chosen=[m for m in [zero,seeded] if m is not None]
  f,a=plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
  for j,m in enumerate(chosen):
   xx=np.arange(3);a[0].plot(xx,[m["stages"][s]["metrics"]["test"]["mean_iou"] for s in ["initial","best","last"]],"o-",color=COLORS[j],label=m["id"])
   tr=read_json(folder/m["path"]);outer=tr["outer_trace"];last=outer[-1]["gold_heads_after"]
   counts=np.bincount(last,minlength=2);a[1].bar(j,counts[0],color=COLORS[0],label="head 0" if j==0 else None);a[1].bar(j,counts[1],bottom=counts[0],color=COLORS[1],label="head 1" if j==0 else None)
  a[0].set_xticks(range(3),["initial","selected outer","last"]);a[0].set_ylim(-.03,1.03);a[0].set_ylabel("Test mean IoU");a[0].set_title("Zero and random initialization");a[0].legend(fontsize=8)
  a[1].set_xticks(range(len(chosen)),[m["id"] for m in chosen],rotation=12);a[1].set_ylabel("Training examples");a[1].set_title("Completed gold heads after the last outer loop");a[1].legend(fontsize=8)
  save(f,"37-initialization-collapse.png","零初始化與隨機初始化的框選表現和類型分配",["training"])
 return manifest
