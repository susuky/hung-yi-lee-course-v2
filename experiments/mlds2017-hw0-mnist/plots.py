"""Render figures directly from the saved HW0 runs and original IDX data."""
import json,time,shutil
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mnist_lab import ROOT,load_data,read_images,tensors,load_checkpoint,evaluate,write_predictions
torch.set_num_threads(4)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"figure.dpi":120,"savefig.dpi":140})
FIG=ROOT/"figures";FIG.mkdir(exist_ok=True)
records=[]
def save(fig,name,caption,data):
    fig.savefig(FIG/name,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    records.append({"file":"figures/"+name,"caption":caption,"data":data})

images,labels,test_images,test_labels=load_data()
result=json.loads((ROOT/"outputs/training-results.json").read_text())
fixed=json.loads((ROOT/"outputs/fixed-calculations.json").read_text())
stored={name:dict(np.load(ROOT/f"outputs/{name}-standard-test.npz")) for name in ["mlp","cnn"]}
cnn,saved=load_checkpoint(ROOT/"outputs/cnn-best.pt")
course=read_images(ROOT/"data/course-test-images-idx3-ubyte")
started=time.perf_counter()
course_result=evaluate(cnn,tensors(course))
write_predictions(ROOT/"outputs/course-predictions.csv",course_result["predictions"])
np.savez_compressed(ROOT/"outputs/course-predictions.npz",logits=course_result["logits"],predictions=course_result["predictions"])
course_meta={"input":"data/course-test-images-idx3-ubyte","checkpoint":"outputs/cnn-best.pt",
             "checkpoint_epoch":saved["epoch"],"count":len(course),"id_start":0,"id_end":len(course)-1,
             "first_20_predictions":course_result["predictions"][:20].tolist(),
             "prediction_class_counts":np.bincount(course_result["predictions"],minlength=10).tolist(),
             "seconds":time.perf_counter()-started,"output":"outputs/course-predictions.csv"}
(ROOT/"outputs/course-prediction-summary.json").write_text(json.dumps(course_meta,indent=2)+"\n")

fig,axs=plt.subplots(10,5,figsize=(6,10),layout="constrained")
sample_ids=[]
for k in range(10):
    chosen=np.flatnonzero(labels==k)[:5];sample_ids.append(chosen.tolist())
    for j,idx in enumerate(chosen):
        ax=axs[k,j];ax.imshow(images[idx],cmap="gray_r",vmin=0,vmax=255)
        ax.set_xticks([]);ax.set_yticks([])
        if j==0:ax.set_ylabel(str(k),rotation=0,labelpad=12,fontsize=15)
        ax.set_title("train "+str(idx),fontsize=8)
fig.suptitle("Same label, different handwriting",fontsize=15)
save(fig,"01-digits.png","同一數字的筆畫、傾斜與粗細：每類取訓練檔中最先出現的五張。",{"train_indices":sample_ids})

img=images[0];r0,c0=8,8;patch=img[r0:r0+8,c0:c0+8]
fig,axs=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
axs[0].imshow(img,cmap="gray_r",vmin=0,vmax=255)
axs[0].add_patch(Rectangle((c0-.5,r0-.5),8,8,fill=False,edgecolor="#d95f02",linewidth=2))
axs[0].set(title="Training image 0; label 5",xlabel="column c",ylabel="row r")
axs[1].imshow(patch,cmap="gray_r",vmin=0,vmax=255)
axs[1].set_xticks(range(8),range(c0,c0+8));axs[1].set_yticks(range(8),range(r0,r0+8))
axs[1].set(title="Raw uint8 values in the orange box",xlabel="column c",ylabel="row r")
for r in range(8):
 for c in range(8):axs[1].text(c,r,str(patch[r,c]),ha="center",va="center",fontsize=8,color="white" if patch[r,c]>130 else "black")
save(fig,"02-pixels.png","第一張訓練圖是5；橘框放大成8×8原始數值，列、欄皆從0起。",{"image_index":0,"row_start":r0,"column_start":c0,"patch":patch.tolist()})

cfg=result["config"]
fig,axs=plt.subplots(1,2,figsize=(11,3.8),layout="constrained")
x=np.arange(10)
axs[0].bar(x,cfg["train_class_counts"],color="#2a6f97",label="train")
axs[0].bar(x,cfg["validation_class_counts"],bottom=cfg["train_class_counts"],color="#e9a23b",label="validation")
axs[0].set(xticks=x,xlabel="digit label",ylabel="images",title="Original 60,000 training images",ylim=(0,8000))
axs[0].legend(frameon=False)
axs[1].bar(x,cfg["validation_class_counts"],color="#e9a23b")
axs[1].set(xticks=x,xlabel="digit label",ylabel="images",title="Validation: 500 of each digit",ylim=(0,600))
for k in x:axs[1].text(k,510,"500",ha="center",fontsize=9)
save(fig,"03-split.png","60,000張訓練資料依類別抽出500張，形成5,000張validation，剩55,000張供模型更新。",{"train_counts":cfg["train_class_counts"],"validation_counts":cfg["validation_class_counts"]})

fig,axs=plt.subplots(2,2,figsize=(11,8),layout="constrained")
for col,name in enumerate(["mlp","cnn"]):
 m=result["models"][name];hist=m["history"];epochs=[r["epoch"] for r in hist]
 for split,color in [("train","#2a6f97"),("validation","#d95f02")]:
  axs[0,col].plot(epochs,[r[split]["nll"] for r in hist],marker="o",markersize=3,label=split,color=color)
  axs[1,col].plot(epochs[1:],[100*r[split]["accuracy"] for r in hist[1:]],marker="o",markersize=3,label=split,color=color)
 axs[0,col].axvline(m["selected_epoch"],color="#666666",linestyle=":",label="selected checkpoint")
 axs[1,col].axvline(m["selected_epoch"],color="#666666",linestyle=":")
 axs[0,col].set(title=name.upper()+" cross-entropy",yscale="log",xlabel="epoch",ylabel="mean CE (log axis)")
 axs[1,col].set(title=name.upper()+" accuracy",xlabel="epoch",ylabel="accuracy (%)",ylim=(90,100.3))
 axs[0,col].legend(fontsize=8);axs[1,col].legend(fontsize=8)
 axs[0,col].grid(alpha=.2);axs[1,col].grid(alpha=.2)
save(fig,"04-training.png","每個epoch結束後，以當下同一份權重評估完整train與validation；虛線標出validation CE最低的checkpoint。",{"source":"outputs/training-results.json","selected_epochs":{k:result["models"][k]["selected_epoch"] for k in ["mlp","cnn"]}})

fig,axs=plt.subplots(1,2,figsize=(12,5.5),layout="constrained")
for ax,name in zip(axs,["mlp","cnn"]):
 mat=stored[name]["confusion"]
 ax.imshow(mat,cmap="Blues",vmin=0,vmax=mat.max())
 ax.set(title=f'{name.upper()}: {result["models"][name]["standard_test"]["correct"]}/10,000',xlabel="predicted digit",ylabel="true digit",xticks=range(10),yticks=range(10))
 for r in range(10):
  for c in range(10):
   ax.text(c,r,str(mat[r,c]),ha="center",va="center",fontsize=7.7,color="white" if mat[r,c]>.5*mat.max() else "#222222")
save(fig,"05-confusion.png","列是真實數字，欄是預測；對角線以外的數字是辨識錯誤的張數。",{"source":"outputs/{mlp,cnn}-standard-test.npz"})

mlp_pred=stored["mlp"]["predictions"];cnn_pred=stored["cnn"]["predictions"]
fixed_by_cnn=np.flatnonzero((mlp_pred!=test_labels)&(cnn_pred==test_labels))[:6]
fig,axs=plt.subplots(2,3,figsize=(9,6),layout="constrained")
for ax,i in zip(axs.flat,fixed_by_cnn):
 ax.imshow(test_images[i],cmap="gray_r",vmin=0,vmax=255)
 ax.set_xticks([]);ax.set_yticks([])
 ax.set_title(f"test {i} | true {test_labels[i]}\nMLP {mlp_pred[i]} / CNN {cnn_pred[i]}",fontsize=11)
fig.suptitle("Examples the CNN gets right and the MLP misses",fontsize=14)
save(fig,"06-model-differences.png","取標準test順序最前面的六張MLP答錯、CNN答對的圖片；標題列出兩個模型的實際預測。",{"test_indices":fixed_by_cnn.tolist(),"selection":"First six standard-test indices where MLP is wrong and CNN is right."})

errors=result["models"]["cnn"]["highest_confidence_errors"][:12]
fig,axs=plt.subplots(3,4,figsize=(11,8.5),layout="constrained")
for ax,item in zip(axs.flat,errors):
 i=item["index"];ax.imshow(test_images[i],cmap="gray_r",vmin=0,vmax=255)
 ax.set_xticks([]);ax.set_yticks([])
 ax.set_title(f'test {i} | true {item["label"]} | predicted {item["prediction"]}\np(predicted) = {100*item["probability"]:.2f}%',fontsize=9)
fig.suptitle("CNN errors with the highest predicted probabilities",fontsize=14)
save(fig,"07-cnn-errors.png","把CNN錯誤依預測類別的機率由高到低排列，讀圖時同時看資料標籤與模型預測。",{"examples":errors})

input_tensor=tensors(test_images[:1])
stages=[("input",input_tensor[0,0].numpy())]
with torch.no_grad():
 h=input_tensor
 for i,layer in enumerate(cnn.net):
  h=layer(h)
  if i in [0,1,2,4,5]:
   label={0:"conv1, channel 0",1:"ReLU1, channel 0",2:"pool1, channel 0",4:"ReLU2, channel 0",5:"pool2, channel 0"}[i]
   stages.append((label,h[0,0].numpy()))
fig,axs=plt.subplots(2,3,figsize=(11,7),layout="constrained")
for ax,(label,array) in zip(axs.flat,stages):
 ax.imshow(array,cmap="viridis")
 ax.set_title(f"{label}\n{array.shape[0]} x {array.shape[1]} | range [{array.min():.2f}, {array.max():.2f}]",fontsize=10)
 ax.set_xticks([]);ax.set_yticks([])
fig.suptitle("One image through the selected CNN (test index 0)",fontsize=14)
save(fig,"08-cnn-stages.png","標準test第0張圖逐層前向：卷積保留空間大小，2×2池化將28縮為14，再縮為7；每格各自使用完整色階。",{"test_index":0,"stages":[{"name":n,"shape":list(a.shape),"min":float(a.min()),"max":float(a.max())} for n,a in stages]})

fig,axs=plt.subplots(3,5,figsize=(11,7),layout="constrained")
for i,ax in enumerate(axs.flat):
 ax.imshow(course[i],cmap="gray_r",vmin=0,vmax=255)
 ax.set_xticks([]);ax.set_yticks([])
 ax.set_title(f'CSV id {i}\npredicted {course_result["predictions"][i]}',fontsize=10)
fig.suptitle("Course test images → course-predictions.csv",fontsize=14)
save(fig,"09-course-predictions.png","課程測試檔前15張，依檔案順序直接對應CSV的id 0至14；每格下方是本次CNN預測。",{"ids":list(range(15)),"predictions":course_result["predictions"][:15].tolist(),"source":"data/course-test-images-idx3-ubyte"})

ce=fixed["cross_entropy"]
fig,axs=plt.subplots(1,2,figsize=(11,3.8),layout="constrained")
x=np.arange(10)
axs[0].bar(x-.18,ce["probabilities"],width=.36,label="before",color="#2a6f97")
axs[0].bar(x+.18,ce["probabilities_after"],width=.36,label="after one SGD step",color="#e9a23b")
axs[0].set(xticks=x,xlabel="digit class",ylabel="probability",title="Target class 7 gains probability",ylim=(0,.25))
axs[0].legend(fontsize=8)
colors=["#d95f02" if k==7 else "#2a6f97" for k in x]
axs[1].bar(x,ce["gradient_logits"],color=colors)
axs[1].axhline(0,color="#777777",linewidth=.7)
axs[1].set(xticks=x,xlabel="digit class",ylabel="dL / dz",title="Cross-entropy gradient: p - one-hot(7)")
fig.suptitle(f'Fixed example: CE {ce["loss"]:.6f} → {ce["loss_after"]:.6f}',fontsize=14)
save(fig,"10-ce-update.png","兩維教學輸入的一次SGD：正確類別7的機率由2/11升至0.214244，CE由1.704748降至1.540641。",{"source":"outputs/fixed-calculations.json"})

(ROOT/"outputs/figure-manifest.json").write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
repo=ROOT.parents[1]
publish=repo/"assets/plots/mlds2017-hw0-mnist"
publish.mkdir(parents=True,exist_ok=True)
for item in records:shutil.copyfile(ROOT/item["file"],publish/Path(item["file"]).name)
print(json.dumps({"figures":len(records),"published":str(publish),"course":course_meta},indent=2))
