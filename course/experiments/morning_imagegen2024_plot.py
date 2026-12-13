"""Figures generated from the follow-along results, including edited inputs."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

FONT=Path("C:/Windows/Fonts/msjh.ttc")
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(FONT)).get_name()
plt.rcParams.update({"axes.unicode_minus":False,"font.size":11,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "figure.facecolor":"white","axes.facecolor":"white",
                     "savefig.facecolor":"white"})
BLUE="#2563a6"; TEAL="#138a7c"; ORANGE="#d87924"; DARK="#263746"; GRAY="#64748b"

def finish(fig,path):
    fig.savefig(path,dpi=120,bbox_inches="tight")
    plt.close(fig)
    return path

def matrix_panel(ax,matrix,title,labels):
    a=np.array(matrix)
    ax.imshow(a,vmin=0,vmax=1,cmap="Blues")
    ax.set_xticks(range(4),labels,rotation=35,ha="right")
    ax.set_yticks(range(4),labels)
    ax.set_xticks(np.arange(-.5,4,1),minor=True)
    ax.set_yticks(np.arange(-.5,4,1),minor=True)
    ax.grid(which="minor",color="white",linewidth=2)
    ax.tick_params(which="minor",bottom=False,left=False)
    for i in range(4):
        for j in range(4):
            v=a[i,j]
            ax.text(j,i,f"{v:.3g}",ha="center",va="center",
                    color="white" if v>.55 else DARK,fontsize=11)
    ax.set_title(title,pad=12)
    ax.set_xlabel("讀取的來源位置")
    ax.set_ylabel("輸出位置")

def render_all(r,directory):
    d=Path(directory);d.mkdir(parents=True,exist_ok=True);paths={}
    b=r["budget"]["base"]
    fig,ax=plt.subplots(figsize=(11,5.4),layout="constrained")
    keys=["dense","spatial","temporal","factorized"]
    labels=["完整時空","空間","時間","空間＋時間"]
    vals=[b[k] for k in keys]
    bars=ax.bar(labels,vals,color=[GRAY,BLUE,TEAL,ORANGE],width=.58)
    ax.set_yscale("log")
    ax.set_ylim(min(vals)/3,max(vals)*8)
    for bar,v in zip(bars,vals):
        ax.text(bar.get_x()+bar.get_width()/2,v*1.18,f"{v:,}",ha="center",fontsize=10)
    ax.set_ylabel("每個 head 的 attention 分數項數（對數刻度）")
    ax.set_title(f'{b["frames"]:,} 幀 × {b["height"]}×{b["width"]} 位置；'
                 f'完整／分開 = {b["dense_over_factorized"]:,.2f} 倍')
    ax.grid(axis="y",alpha=.18)
    paths["attention_budget"]=finish(fig,d/"attention_budget.png")

    fig,axes=plt.subplots(1,2,figsize=(12,5.4),layout="constrained")
    curve=r["budget"]["duration_curve"]
    for k,label,color in [("dense","完整時空",GRAY),("spatial","空間",BLUE),
                           ("temporal","時間",TEAL),("factorized","空間＋時間",ORANGE)]:
        axes[0].plot([x["seconds"] for x in curve],[x[k] for x in curve],
                     "o-",label=label,color=color)
    axes[0].set_xscale("log");axes[0].set_yscale("log")
    axes[0].set_xlabel("影片秒數（對數刻度）")
    axes[0].set_ylabel("分數項數（對數刻度）")
    axes[0].set_title(f'固定 {r["config"]["fps"]} fps、{b["height"]}×{b["width"]} 位置')
    axes[0].legend(fontsize=9);axes[0].grid(alpha=.15)
    cases=r["budget"]["compression"]
    x=np.arange(len(cases))
    axes[1].bar(x-.18,[v["token_reduction"] for v in cases],.36,
                label="token 數縮減",color=BLUE)
    axes[1].bar(x+.18,[v["dense_reduction"] for v in cases],.36,
                label="完整時空分數縮減",color=ORANGE)
    for i,v in enumerate(cases):
        axes[1].text(i-.18,v["token_reduction"]+.7,f'{v["token_reduction"]:g}×',ha="center")
        axes[1].text(i+.18,v["dense_reduction"]+.7,f'{v["dense_reduction"]:g}×',ha="center")
    axes[1].set_xticks(x,[v["name"] for v in cases],rotation=12)
    axes[1].set_ylim(0,max(v["dense_reduction"] for v in cases)*1.22)
    axes[1].set_ylabel("相對原網格的縮減倍數")
    axes[1].set_title(f'寬高各÷{r["config"]["spatial_compression"]}；'
                      f'時間÷{r["config"]["temporal_compression"]}')
    axes[1].legend(fontsize=9)
    paths["compression_budget"]=finish(fig,d/"compression_budget.png")

    a=r["attention"];labs=a["location_order"]
    fig,axes=plt.subplots(1,3,figsize=(12.5,4.8),layout="constrained")
    matrix_panel(axes[0],a["spatial"],"空間權重 S",labs)
    matrix_panel(axes[1],a["temporal"],"時間權重 T",labs)
    matrix_panel(axes[2],a["spatial_then_temporal"],"先 S 再 T：合成權重 T S",labs)
    paths["attention_masks"]=finish(fig,d/"attention_masks.png")

    fig,ax=plt.subplots(figsize=(11,5.4),layout="constrained")
    x=np.arange(4)
    for offset,key,label,color in [(-.25,"values","原值 x",GRAY),
            (0,"output_spatial_then_temporal","先空間再時間：T S x",BLUE),
            (.25,"output_temporal_then_spatial","先時間再空間：S T x",ORANGE)]:
        vals=a[key]
        bars=ax.bar(x+offset,vals,.24,label=label,color=color)
        ax.bar_label(bars,labels=[f"{v:g}" for v in vals],padding=4,fontsize=10)
    ax.set_xticks(x,labs);ax.set_xlabel("輸出位置")
    ax.set_ylabel("標量數值")
    ax.set_title("同一組固定權重，交換加權順序")
    ax.set_ylim(min(0,min(a["values"]))*1.2,max(max(a[k]) for k in
        ["values","output_spatial_then_temporal","output_temporal_then_spatial"])*1.25)
    ax.legend(loc="upper left",fontsize=10);ax.grid(axis="y",alpha=.15)
    paths["attention_order"]=finish(fig,d/"attention_order.png")

    rows=r["frame_order"]["sequences"]
    n=len(rows[0]["order"])
    fig,axes=plt.subplots(2,n,figsize=(12,6),layout="constrained")
    for row,seq in enumerate(rows):
        for col,(p,score) in enumerate(zip(seq["positions"],seq["cosines"])):
            img=np.zeros((3,n+2));img[1,int(p)+1]=1
            ax=axes[row,col];ax.imshow(img,cmap="Blues",vmin=0,vmax=1,interpolation="nearest")
            ax.set_xticks([]);ax.set_yticks([])
            ax.set_title(f'播放第 {col+1} 格：x={p:g}',fontsize=11)
            ax.set_xlabel(f'與文字的 cosine = {score:.2f}',fontsize=11)
            for sp in ax.spines.values():sp.set_visible(False)
        axes[row,0].set_ylabel(
            f'{seq["name"]}\n平均 = {seq["mean_cosine"]:.2f}\n倒退 {seq["backward_steps"]} 次',
            rotation=0,labelpad=65,va="center",fontsize=11)
    fig.suptitle(f"同一組 {n} 張圖換順序，逐格分數的平均相同",fontsize=15)
    paths["frame_order"]=finish(fig,d/"frame_order.png")

    stages=r["cascade"]["stages"]
    fig,ax=plt.subplots(figsize=(12.5,5.8),layout="constrained")
    values=[v["pixel_positions"] for v in stages]
    ax.plot(range(len(stages)),values,"o-",color=BLUE,linewidth=2,markersize=8)
    ax.set_yscale("log");ax.set_ylim(min(values)/2,max(values)*5)
    for i,v in enumerate(values):
        ax.text(i,v*1.25,f"{v:,}",ha="center",fontsize=10)
    ax.set_xticks(range(len(stages)),
        [f'{v["name"]}\n{v["frames"]} 幀\n{v["width"]}×{v["height"]}' for v in stages])
    ax.set_ylabel("幀 × 寬 × 高（對數刻度）")
    ax.set_title(f'Imagen Video：每級播放長度 {stages[0]["playback_seconds"]:.3f} 秒；'
                 f'末級位置數為起點 {r["cascade"]["final_over_base"]:g} 倍')
    ax.grid(axis="y",alpha=.2)
    paths["cascade_volume"]=finish(fig,d/"cascade_volume.png")

    p=r["interpolation"]
    fig,axes=plt.subplots(1,4,figsize=(12,4),layout="constrained")
    plots=[("endpoint_a",f'起點 x={p["endpoint_x"][0]}'),
           ("pixel_blend",f'像素平均\n峰值 {p["blend"]["peak"]:g}，亮點 {p["blend"]["nonzero_positions"]} 個'),
           ("constant_speed_midpoint",f'固定速度的中間位置\nx={p["midpoint_x"]}，峰值 {p["motion_midpoint"]["peak"]:g}'),
           ("endpoint_b",f'終點 x={p["endpoint_x"][1]}')]
    for ax,(key,title) in zip(axes,plots):
        ax.imshow(p[key],cmap="Blues",vmin=0,vmax=1,interpolation="nearest")
        ax.set_title(title,fontsize=11);ax.set_xticks(range(p["side"]))
        ax.set_yticks([]);ax.set_xlabel("水平位置")
    fig.suptitle("插入中間影格：畫面混合與物件位移",fontsize=15)
    paths["interpolation"]=finish(fig,d/"interpolation.png")
    return paths
