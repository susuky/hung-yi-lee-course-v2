"""Render saved CPU training results; does not train a model."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"experiments/output/morning-visualtokens2026"
FIG = ROOT/"assets/diagrams/morning-visualtokens2026"
FIG.mkdir(parents=True,exist_ok=True)
font_manager.fontManager.addfont("C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family":"Microsoft JhengHei","font.size":14,
                     "axes.unicode_minus":False,"figure.facecolor":"#f8fafc",
                     "axes.facecolor":"#ffffff","savefig.facecolor":"#f8fafc"})
results=json.loads((OUT/"results.json").read_text(encoding="utf-8"))
trace=json.loads((OUT/"image-trace.json").read_text(encoding="utf-8"))
history=json.loads((OUT/"history.json").read_text(encoding="utf-8"))
arrays=np.load(OUT/"test-arrays.npz")
def save(fig,name):
    fig.savefig(FIG/name,dpi=150,bbox_inches="tight")
    plt.close(fig)
    print(name)
def show(ax,array,title,cmap="gray",vmin=0,vmax=1):
    im=ax.imshow(array,cmap=cmap,vmin=vmin,vmax=vmax,interpolation="nearest")
    ax.set_title(title,pad=12)
    ax.set_xticks([]);ax.set_yticks([])
    return im

fig,axes=plt.subplots(2,2,figsize=(9,9),layout="constrained")
x=np.array(trace["input_normalized"]);rec=np.array(trace["reconstruction"])
show(axes[0,0],x,"輸入：資料 #1615，數字 0")
codes=np.array(trace["index_grid"])
show(axes[0,1],codes,"16 個索引排成 4 × 4","Blues",0,15)
for row in range(4):
    for col in range(4):
        axes[0,1].text(col,row,str(codes[row,col]),ha="center",va="center",
                      color="white" if codes[row,col]>9 else "#102a43",fontsize=23)
axes[0,1].add_patch(Rectangle((.5,.5),1,1,fill=False,edgecolor="#ef4444",linewidth=3))
show(axes[1,0],rec,"重建：MSE = "+format(trace["reconstruction_mse"],".6f"))
im=show(axes[1,1],np.abs(rec-x),"每個像素的絕對差","magma",0,.6)
fig.colorbar(im,ax=axes[1,1],shrink=.8,label="亮度差（0–1）")
save(fig,"image-to-indices.png")

fig,axes=plt.subplots(2,1,figsize=(9,8),layout="constrained")
epochs=[h["epoch"] for h in history]
axes[0].plot(epochs,[h["train"]["reconstruction_mse"] for h in history],label="訓練集",linewidth=2)
axes[0].plot(epochs,[h["validation"]["reconstruction_mse"] for h in history],label="驗證集",linewidth=2)
axes[0].set(xlabel="Epoch",ylabel="像素 MSE",title="80 epochs：驗證 MSE 由 0.1782 降到 0.0091")
axes[0].legend();axes[0].grid(alpha=.2)
axes[1].bar(np.arange(16),results["code_counts"],color="#2563eb")
axes[1].set(xlabel="碼本索引",ylabel="使用次數",title="270 張測試圖，共 4,320 個 token")
axes[1].set_xticks(np.arange(16))
axes[1].text(.98,.95,"16 碼全使用\nPerplexity = 13.399",transform=axes[1].transAxes,
             ha="right",va="top",bbox={"facecolor":"white","edgecolor":"#cbd5e1","pad":8})
save(fig,"training-and-usage.png")

changed=np.array(trace["intervention"]["reconstruction"])
fig,axes=plt.subplots(2,2,figsize=(9,9),layout="constrained")
show(axes[0,0],x,"原圖")
show(axes[0,1],rec,"最近碼 7：MSE 0.013960")
show(axes[1,0],changed,"只把 (1,1) 改成碼 10\nMSE 0.012517")
im=show(axes[1,1],np.abs(changed-rec),"兩張重建圖的絕對差","magma",0,.26)
fig.colorbar(im,ax=axes[1,1],shrink=.8,label="亮度變化（0–1）")
save(fig,"single-token-change.png")

fig,axes=plt.subplots(3,3,figsize=(9,9),layout="constrained")
for r,offset in enumerate(results["worst_three_offsets"]):
    xi=arrays["inputs"][offset,0];yi=arrays["reconstructions"][offset,0]
    ix=int(arrays["dataset_indices"][offset]);label=int(arrays["labels"][offset])
    mse=float(arrays["mse"][offset])
    show(axes[r,0],xi,f"#{ix}，數字 {label}")
    show(axes[r,1],yi,f"重建 MSE {mse:.5f}")
    show(axes[r,2],np.abs(xi-yi),"絕對差（同一色階）","magma",0,.6)
save(fig,"largest-reconstruction-errors.png")
