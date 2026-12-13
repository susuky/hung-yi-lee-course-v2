"""Render the saved imageAR runs. This file does not train either generator."""
from pathlib import Path
import importlib.util, json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/morning-imagear2026"
FIG=ROOT/"assets/diagrams/morning-imagear2026"
FIG.mkdir(parents=True,exist_ok=True)
fontManager.addfont("C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family":"Microsoft JhengHei","font.size":13,"axes.titlesize":15,
                     "axes.labelsize":13,"figure.facecolor":"#f8fafc","savefig.facecolor":"#f8fafc"})
read=lambda name:json.loads((OUT/name).read_text(encoding="utf-8"))
results=read("results.json")
data=np.load(OUT/"samples.npz")

def finish(fig,name):
    fig.savefig(FIG/name,dpi=150,bbox_inches="tight",pad_inches=.22)
    plt.close(fig)

def pixels(ax,array,title=None):
    ax.imshow(np.asarray(array).squeeze(),cmap="gray",vmin=0,vmax=1,interpolation="nearest")
    ax.set_xticks([]);ax.set_yticks([])
    if title:ax.set_title(title,pad=10)
    for sp in ax.spines.values():sp.set_visible(False)

def tokens(ax,values,known=(),title=None):
    grid=np.array(values).reshape(4,4)
    ax.imshow(np.where(grid==16,0,1),cmap=ListedColormap(["#dbe3ed","#eff6ff"]),vmin=0,vmax=1)
    for y in range(4):
        for x in range(4):
            v=int(grid[y,x]);j=y*4+x
            ax.text(x,y,"?" if v==16 else str(v),ha="center",va="center",
                    fontsize=15,fontweight="bold" if j in known else "normal",color="#0f172a")
            if j in known:ax.add_patch(Rectangle((x-.49,y-.49),.98,.98,fill=False,edgecolor="#16a34a",lw=2))
    ax.set_xticks(np.arange(-.5,4,1),minor=True);ax.set_yticks(np.arange(-.5,4,1),minor=True)
    ax.grid(which="minor",color="#ffffff",lw=2);ax.tick_params(which="both",bottom=False,left=False,labelbottom=False,labelleft=False)
    if title:ax.set_title(title,pad=10)
    for sp in ax.spines.values():sp.set_visible(False)

fig,axes=plt.subplots(2,1,figsize=(9.5,9),constrained_layout=True)
for ax,kind,name in zip(axes,["ar","masked"],["逐格 AR","雙向遮罩模型"]):
    h=read(kind+"-history.json");sel=results["selection"][kind]
    ax.plot([r["epoch"] for r in h[1:]],[r["train_nll_during_updates"] for r in h[1:]],label="訓練中各 batch 的平均 NLL",color="#2563eb")
    ax.plot([r["epoch"] for r in h],[r["validation_nll"] for r in h],label="固定驗證條件的 NLL",color="#e11d48")
    ax.axvline(sel["epoch"],ls="--",color="#475569",alpha=.8)
    ax.scatter([sel["epoch"]],[sel["validation_nll"]],c="#e11d48",s=50,zorder=4)
    ax.set_title(f'{name}：選第 {sel["epoch"]} epoch，驗證 NLL {sel["validation_nll"]:.4f}')
    ax.set_xlabel("epoch");ax.set_ylabel("每個目標 token 的 NLL");ax.grid(alpha=.2);ax.legend(fontsize=11)
fig.suptitle("用驗證資料選模型，再評估測試資料",fontsize=19)
finish(fig,"learning-curves.png")

for start in [0,5]:
    fig,axes=plt.subplots(5,4,figsize=(11.5,15.5),constrained_layout=True)
    for r in range(5):
        i=start+r
        for c,key in enumerate(["original","codec","ar_completed","masked_completed"]):
            pixels(axes[r,c],data[key][i])
            if r==0:axes[r,c].set_title(["原圖","真實 16 碼重建","AR 補後 12 碼","遮罩補後 12 碼"][c])
            if c==0:axes[r,c].set_ylabel(f'類別 {i}\n索引 {int(data["dataset_indices"][i])}',fontsize=13)
            if c:
                value=results["completion"]["ar" if c<3 else "masked"]["per_image"][i]
                mse=value["codec_mse_to_original"] if c==1 else value["mse_to_original"]
                label=f"MSE {mse:.4f}"
                if c>1:label+=f'\n對上 {value["correct_unknown_tokens"]}/12 碼'
                axes[r,c].set_xlabel(label,fontsize=12)
    fig.suptitle("給定相同的前 4 個真實 token 與數字類別",fontsize=18)
    finish(fig,f"completion-{start}-{start+4}.png")

fig,axes=plt.subplots(4,5,figsize=(11.5,9.5),constrained_layout=True)
for i in range(10):
    block=i//5;c=i%5
    for offset,kind,name in [(0,"ar","AR"),(1,"masked","遮罩")]:
        pixels(axes[block*2+offset,c],data[kind+"_generated"][i],f"{name}｜條件 {i}")
fig.suptitle("只給類別：從空白 token 開始生成\n固定 seed 7026、同一 batch 的 10 張輸出",fontsize=18)
finish(fig,"class-conditioned-generation.png")

spec=importlib.util.spec_from_file_location("vq",ROOT/"experiments/morning-visualtokens2026.py")
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
codec=mod.SmallVQ()
codec.load_state_dict(torch.load(ROOT/"experiments/output/morning-visualtokens2026/model.pt",map_location="cpu",weights_only=False)["state_dict"])
codec.eval().requires_grad_(False)
trace=read("masked-trace.json")["completion_trace"]
fig,axes=plt.subplots(5,3,figsize=(10.5,16),constrained_layout=True)
for i,row in enumerate(trace):
    tokens(axes[i,0],row["input"],range(4),f'第 {i+1} 輪輸入：{row["input"].count(16)} 個 ?')
    tokens(axes[i,1],row["candidate_before_remask"],range(4),"本輪完整候選")
    with torch.no_grad():im=codec.decode_ids(torch.tensor(row["candidate_before_remask"]).reshape(1,4,4))
    pixels(axes[i,2],im[0],f'候選解碼｜下輪留 {row["mask_len"]} 個 ?')
    if i==4:axes[i,2].set_xlabel("最後回傳這份完整候選",color="#b91c1c",fontweight="bold")
fig.suptitle("資料集索引 1615：5 輪遮罩補齊\n綠框固定保留前 4 碼；? 的 ID 是 16",fontsize=18)
finish(fig,"masked-rounds.png")

ms=np.load(OUT/"multiscale-arrays.npz")
trace=read("multiscale-trace.json")
fig,axes=plt.subplots(2,3,figsize=(11.5,8),constrained_layout=True)
for j,row in enumerate(trace["stages"]):
    n=row["scale"];a=np.array(row["indices"])
    axes[0,j].imshow(np.ones_like(a),cmap=ListedColormap(["#eff6ff"]),vmin=0,vmax=1)
    for y in range(n):
        for x in range(n):axes[0,j].text(x,y,str(a[y,x]),ha="center",va="center",fontsize=16)
    axes[0,j].set_title(f"{n}×{n}：本輪殘差的索引")
    axes[0,j].set_xticks([]);axes[0,j].set_yticks([])
    axes[0,j].set_xlabel(f'特徵殘差 MSE {row["feature_residual_mse"]:.4f}')
    pixels(axes[1,j],ms[f"scale_{n}_decoded"],"累加至本輪後解碼")
    axes[1,j].set_xlabel(f'影像 MSE {row["decoded_mse_to_original"]:.4f}')
fig.suptitle("重用單尺度碼本，逐輪量化殘差\n實際凍結特徵；φ = identity，沒有另訓練多尺度 codec",fontsize=18)
finish(fig,"residual-scales.png")

fig,ax=plt.subplots(figsize=(7.5,7))
mask=ms["block_attention_visible"]
ax.imshow(mask,cmap=ListedColormap(["#e2e8f0","#2563eb"]),vmin=0,vmax=1)
for p in [.5,4.5]:ax.axhline(p,color="white",lw=2);ax.axvline(p,color="white",lw=2)
ax.set_xticks([0,2.5,12.5],["1×1","2×2","4×4"])
ax.set_yticks([0,2.5,12.5],["1×1","2×2","4×4"])
ax.set_xlabel("可讀取的輸入位置（key）");ax.set_ylabel("正在預測的位置（query）")
ax.set_title("藍格允許注意力：同尺度也互相可見\n各尺度輸入來自更早尺度，目標另存",pad=16)
finish(fig,"scale-attention.png")
print(json.dumps({"figures":[str(p.relative_to(ROOT)) for p in sorted(FIG.glob("*.png"))]},ensure_ascii=False))
