"""Draw the saved continuous-token experiment results; no training or sampling."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/morning-continuous2026"
FIG=ROOT/"assets/diagrams/morning-continuous2026"
FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.family":FontProperties(fname="C:/Windows/Fonts/msjh.ttc").get_name(),
                     "font.size":11,"axes.unicode_minus":False,"figure.facecolor":"white"})
def read(name):return json.loads((OUT/name).read_text(encoding="utf-8"))
def picture(ax,a,title=None):
    ax.imshow(np.squeeze(a),cmap="gray",vmin=0,vmax=1,interpolation="nearest")
    ax.set_xticks([]);ax.set_yticks([])
    if title:ax.set_title(title,fontsize=11)
def save(fig,name):
    fig.savefig(FIG/name,dpi=150,bbox_inches="tight",facecolor="white");plt.close(fig)

a=np.load(OUT/"generation-arrays.npz");f=np.load(OUT/"features.npz")
summary=read("probe-results.json");seeds=read("same-prefix-seeds.json")
rows=read("test-completion-per-image.json");selected=a["selected_offsets"]
fig,axes=plt.subplots(4,3,figsize=(7.4,9.8))
for row,idx in enumerate([1615,1402,988,766]):
    original=f["images"][idx]
    for col,(name,key)in enumerate([("原圖","images"),("連續 ze","reconstruction_ze"),("碼本 zq","reconstruction_zq")]):
        pic=f[key][idx];mse=float(np.mean((pic-original)**2))
        picture(axes[row,col],pic,f"{name}  MSE {mse:.4f}")
    axes[row,0].set_ylabel(f"索引 {idx}\n類別 {int(f['labels'][idx])}",fontsize=11)
fig.suptitle("同一個固定 decoder：送入 ze 與 zq",fontsize=15)
fig.tight_layout(rect=(0,0,1,.97));save(fig,"codec-baselines.png")

fig,axes=plt.subplots(2,1,figsize=(8,7))
for ax,kind,title in zip(axes,["point","flow"],["直接預測終點向量","預測流動速度"]):
    history=read(kind+"-history.json");selection=read(kind+"-selection.json")
    print(kind,"history keys",list(history[0]),"selection",selection,flush=True)
    epochs=[x["epoch"]for x in history]
    train_key="train_mse_during_updates"
    val_key="validation_mse"
    # History epoch 0 has no training objective because no update has happened.
    ax.plot([x["epoch"]for x in history if x.get(train_key)is not None],
            [x[train_key]for x in history if x.get(train_key)is not None],label="訓練")
    ax.plot(epochs,[x[val_key]for x in history],label="驗證")
    chosen=selection.get("selected_epoch",selection.get("epoch"))
    ax.axvline(chosen,color="#b45309",linestyle="--",label=f"選入 epoch {chosen}")
    ax.set_title(title);ax.set_ylabel("各自訓練目標的 MSE");ax.set_xlabel("Epoch");ax.legend();ax.grid(alpha=.2)
fig.suptitle("依各自驗證目標選模",fontsize=15)
fig.tight_layout(rect=(0,0,1,.96));save(fig,"training-curves.png")

for start in [0,5]:
    fig,axes=plt.subplots(5,4,figsize=(8.2,11))
    for row,offset in enumerate(selected[start:start+5]):
        idx=int(a["test_indices"][offset]);record=rows[int(offset)]
        images=[a["test_images"][offset],f["reconstruction_ze"][idx],
                a["test_point_images"][offset],a["test_flow_images"][offset]]
        titles=["原圖","全部真實 ze",f"Point\nMSE {record['point_pixel_mse']:.4f}",
                f"Flow\nMSE {record['flow_pixel_mse']:.4f}"]
        for col,(pic,title)in enumerate(zip(images,titles)):picture(axes[row,col],pic,title)
        axes[row,0].set_ylabel(f"類別 {record['label']}\n索引 {idx}",fontsize=11)
    fig.suptitle(f"同類別＋同前 4 個 token：測試集各類第一筆（{start}–{start+4}）",fontsize=13)
    fig.tight_layout(rect=(0,0,1,.97));save(fig,f"test-completion-{start}-{start+4}.png")

fig,axes=plt.subplots(2,5,figsize=(10,6.4))
pics=[f["images"][1615],a["same_prefix_point_image"]]+list(a["same_prefix_flow_images"])
titles=["原圖  #1615",f"Point\nMSE {seeds['point_pixel_mse']:.4f}"]+[
    f"Seed {r['seed']}\nMSE {r['pixel_mse']:.4f}"for r in seeds["flow_all_seeds"]]
for ax,pic,title in zip(axes.flat,pics,titles):picture(ax,pic,title)
fig.suptitle("固定類別 0 與前 4 個 token；Flow 的 8 個預定 seeds 全列",fontsize=13)
fig.tight_layout(rect=(0,0,1,.93),h_pad=2.5);save(fig,"same-prefix-eight-seeds.png")

inner=read("flow-inner-trace.json")
one=[r for r in inner if r["outer_position_zero_based"]==4]
states=np.array([one[0]["x_before"]]+[r["x_after"]for r in one])
truth=f["normalized"][1615,4]
fig,(ax1,ax2)=plt.subplots(2,1,figsize=(8,7),gridspec_kw={"height_ratios":[1.1,1]})
im=ax1.imshow(states.T,aspect="auto",cmap="coolwarm",vmin=-2,vmax=2,interpolation="nearest")
ax1.set_yticks(range(8));ax1.set_ylabel("向量 channel");ax1.set_xlabel("內層更新完成次數")
ax1.set_xticks([0,4,8,12,16]);fig.colorbar(im,ax=ax1,label="標準化數值",fraction=.03)
for c,color in [(0,"#0369a1"),(1,"#b45309")]:
    ax2.plot(range(17),states[:,c],marker="o",markersize=3,color=color,label=f"channel {c}")
    ax2.axhline(truth[c],color=color,linestyle=":",label=f"原圖 channel {c}")
ax2.set_xticks([0,4,8,12,16]);ax2.set_xlabel("同一位置內的 Euler 更新次數")
ax2.set_ylabel("標準化數值");ax2.legend(ncol=2,fontsize=10);ax2.grid(alpha=.2)
fig.suptitle("外層位置 4：固定同一個 64 維 context，內層走 16 步",fontsize=13)
fig.tight_layout(rect=(0,0,1,.95));save(fig,"first-token-euler-trace.png")

steps=read("euler-step-comparison.json")["results"]
fig,axes=plt.subplots(1,5,figsize=(10,2.7))
picture(axes[0],f["images"][1615],"原圖 #1615")
for ax,pic,r in zip(axes[1:],a["euler_step_images"],steps):
    picture(ax,pic,f"{r['steps']} 步／token\nMSE {r['pixel_mse']:.5f}")
fig.suptitle("同一模型、前綴和 seed 6026；改變 Euler 步數",fontsize=13)
fig.tight_layout(rect=(0,0,1,.89));save(fig,"euler-step-comparison.png")

fig,axes=plt.subplots(4,5,figsize=(9,9))
for digit in range(10):
    group=digit//5;col=digit%5
    for method,key,delta in [("Point","class_only_point_images",0),("Flow","class_only_flow_images",1)]:
        picture(axes[2*group+delta,col],a[key][digit],f"{method}：類別 {digit}")
fig.suptitle("只給數字類別，從 BOS 生成全部 16 個 token",fontsize=14)
fig.tight_layout(rect=(0,0,1,.96));save(fig,"class-only-generation.png")
print("Saved",sorted(p.name for p in FIG.glob("*.png")),flush=True)
