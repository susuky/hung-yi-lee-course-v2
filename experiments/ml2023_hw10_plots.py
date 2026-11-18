"""Draw figures from the current HW10 run; labels follow the saved results."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import ml2023_hw10_attack as attack

plt.rcParams.update({"font.family":"Microsoft JhengHei","axes.unicode_minus":False,
                     "font.size":11,"axes.spines.top":False,"axes.spines.right":False})
COLORS=["#355C9A","#D47835","#3A8F82","#7659A6","#BB4A62"]
LABELS={"clean":"原圖","fgsm":"官方 FGSM","ifgsm":"I-FGSM","mifgsm":"MI-FGSM",
        "difgsm":"DI-FGSM","mdifgsm":"M-DI-FGSM","ensemble_mdi":"兩模型 + M-DI"}
SHORT={"resnet110_cifar10":"ResNet-110\n代理 1","resnet20_cifar10":"ResNet-20\n代理 2",
       "resnet56_cifar10":"ResNet-56\n留出模型"}


def make_all(r,m,output,figures):
    output,figures=Path(output),Path(figures)
    figures.mkdir(parents=True,exist_ok=True)
    arrays=np.load(output/"images.npz")
    files=[]
    def save(fig,name):
        p=figures/name
        fig.savefig(p,dpi=140,bbox_inches="tight")
        plt.close(fig);files.append(p.as_posix())
        return p
    # 1：同一批影像、同一個 PNG 回讀階段。
    methods=["clean"]+list(attack.METHODS)
    models=attack.MODEL_NAMES
    n=r["data"]["count"]
    value=np.array([[r["clean"][j]["correct"] if a=="clean" else r["methods"][a]["metrics"][j]["correct"]
                     for j in models] for a in methods])
    fig,ax=plt.subplots(figsize=(8.2,7),layout="constrained")
    im=ax.imshow(value,vmin=0,vmax=n,cmap="YlGnBu")
    for (i,j),v in np.ndenumerate(value):
        ax.text(j,i,f"{v}/{n}\n{v/n:.1%}",ha="center",va="center",
                color="white" if v>.6*n else "#222222")
    ax.set_xticks(range(len(models)),[SHORT[j] for j in models])
    ax.set_yticks(range(len(methods)),[LABELS[a] for a in methods])
    ax.set_title("PNG 寫入後重新讀取：模型還答對多少張？")
    fig.colorbar(im,ax=ax,label="答對張數")
    save(fig,"01-transfer-matrix.png")
    # 2：看轉移，不只看總數。
    compare=[("ifgsm","mifgsm"),("ifgsm","difgsm"),("mifgsm","mdifgsm"),("mdifgsm","ensemble_mdi")]
    target=r["held_out_model"];y=np.array(r["data"]["labels"])
    gained,lost=[],[]
    for a,b in compare:
        pa=np.array(r["predictions"][a][target])==y
        pb=np.array(r["predictions"][b][target])==y
        gained.append(int((pa&~pb).sum()))
        lost.append(int((~pa&pb).sum()))
    fig,ax=plt.subplots(figsize=(10,4.4),layout="constrained")
    pos=np.arange(len(compare))
    a=ax.barh(pos+.18,gained,.32,color=COLORS[0],label="新增答錯：攻擊增加效果")
    b=ax.barh(pos-.18,-np.array(lost),.32,color=COLORS[1],label="恢復答對：攻擊失去效果")
    ax.bar_label(a,padding=4);ax.bar_label(b,labels=[str(v) for v in lost],padding=4)
    ax.axvline(0,color="#777777",lw=.8)
    ax.set_yticks(pos,[LABELS[a]+" → "+LABELS[b] for a,b in compare])
    ax.set_xlabel("同一張圖的預測變化（張數）")
    ax.set_xlim(-max(lost+[1])*1.3,max(gained+[1])*1.3)
    ax.set_title("ResNet-56：把淨變化拆成兩個方向")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.17),ncol=2,frameon=False)
    save(fig,"02-paired-transfers.png")
    # 3：實際更新方向，不把它寫成論文量測的累積擾動 cosine。
    fig,ax=plt.subplots(figsize=(8.5,4.8),layout="constrained")
    for color,method in zip(COLORS,["ifgsm","mifgsm","difgsm","mdifgsm","ensemble_mdi"]):
        rows=r["methods"][method]["histories"][0]["steps"][1:]
        ax.plot([v["step"] for v in rows],[100*v["direction_flip_fraction"] for v in rows],
                label=LABELS[method],color=color,marker=".",lw=1.5)
    ax.set(xlabel="第幾次更新",ylabel="相鄰 sign(g) 改變的座標比例（%）",
           title=f"第一批 {r['methods']['ifgsm']['histories'][0]['count']} 張圖：方向如何變動")
    ax.legend(ncol=3,loc="upper center",bbox_to_anchor=(.5,-.17),frameon=False)
    save(fig,"03-direction-flips.png")
    # 4：抽到的幾何參數套在原圖，顯示 normalized zero 的底色。
    rows=r["methods"]["mdifgsm"]["histories"][0]["steps"]
    geoms=[];seen=set()
    for row in rows:
        g=row["geometry"];key=(g["size"],g["top"],g["left"])
        if g["applied"] and g["size"]<32 and key not in seen:
            geoms.append((row["step"],g));seen.add(key)
        if len(geoms)==4:break
    x=attack.old.array_pixels(arrays["clean"][:1]);z=attack.normalized(x)
    fig,axes=plt.subplots(1,1+len(geoms),figsize=(2.7*(1+len(geoms)),3.4),squeeze=False,layout="constrained")
    axes=axes[0];axes[0].imshow(arrays["clean"][0],interpolation="nearest")
    axes[0].set_title("原圖\n"+r["data"]["names"][0],fontsize=10)
    for ax,(step,g) in zip(axes[1:],geoms):
        v=F.interpolate(z,size=(g["size"],g["size"]),mode="nearest")
        v=F.pad(v,(g["left"],g["right"],g["top"],g["bottom"]),value=0)
        ax.imshow(attack.to_pixels(v)[0].permute(1,2,0).numpy().clip(0,1),interpolation="nearest")
        ax.set_title(f"第 {step} 步的幾何參數\n{g['size']}×{g['size']}，上 {g['top']}／左 {g['left']}",fontsize=10)
    for ax in axes:ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle("將實際抽到的縮放／填充套在原圖；邊框還原後是資料平均色")
    save(fig,"04-diverse-inputs.png")
    # 5：動量的每一步可用手算追蹤。
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for color,(mu,trace) in zip(COLORS,m["traces"].items()):
        for j,ax in enumerate(axes):
            ax.plot([v["step"] for v in trace],[v["velocity"][j] for v in trace],marker="o",label=f"μ = {mu}",color=color)
    for j,ax in enumerate(axes):
        ax.axhline(0,color="#777777",lw=.8);ax.set_xticks([1,2,3])
        ax.set(xlabel="步驟",ylabel="累積梯度",title=f"第 {j+1} 個座標")
    axes[0].legend(frameon=False);fig.suptitle("先把本步梯度除以 L1，再加入前一步的動量")
    save(fig,"05-momentum-numbers.png")
    # 6：將整個 batch 放在同一個分母，會改變個別圖片的歷史權重。
    scopes=m["normalization_scope"]
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    for ax,key,title in zip(axes,["mu_one_per_image_velocity","mu_one_batch_velocity"],
                            ["每張圖各自除以 L1","整個 batch 共用 L1"]):
        a=np.array(scopes[key]);ax.imshow(a,vmin=-.8,vmax=.8,cmap="RdBu")
        for (i,j),v in np.ndenumerate(a):ax.text(j,i,f"{v:+.4f}",ha="center",va="center",fontsize=14,color="white" if abs(v)>.5 else "#222222")
        ax.set_xticks([0,1],["座標 1","座標 2"]);ax.set_yticks([0,1],["圖 A","圖 B"])
        ax.set_title(title)
    fig.suptitle("相同兩步梯度、μ = 1：圖 A 的第一個座標翻了方向")
    save(fig,"06-normalization-scope.png")
    # 7：相同 argmax，仍可能有相反的輸入梯度。
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    for i,(kind,title) in enumerate([("sum_logits","加總 logits"),("mean_logits","平均 logits")]):
        v=m["sum_versus_mean"][kind]
        axes[0].bar(np.arange(3)+(i-.5)*.32,v["probabilities"],.32,label=title,color=COLORS[i])
    axes[0].set_xticks(range(3),["正確類別 0","類別 1","類別 2"])
    axes[0].set(ylabel="softmax 機率",title="兩種方法都預測類別 0");axes[0].legend(frameon=False)
    gradients=[m["sum_versus_mean"][k]["input_gradient"] for k in ["sum_logits","mean_logits"]]
    bars=axes[1].bar(["加總 logits","平均 logits"],gradients,color=COLORS[:2])
    axes[1].bar_label(bars,fmt="%+.6f",padding=4);axes[1].axhline(0,color="#777777",lw=.8)
    axes[1].set(ylabel="交叉熵對 u 的梯度",title="FGSM 的更新方向相反",ylim=(-.055,.09))
    save(fig,"07-logit-scale.png")
    # 8：作業指定 dog2 的三階段。
    dog=r["jpeg"]["report_dog"];i=dog["index"]
    fig,axes=plt.subplots(1,3,figsize=(10,3.8),layout="constrained")
    for ax,key,field,title in zip(axes,["clean","fgsm","fgsm_jpeg"],["clean","fgsm_png","jpeg"],
                                 ["原圖","官方 FGSM → PNG",f"JPEG compression={r['jpeg']['compression']}"]):
        row=dog[field];ax.imshow(arrays[key][i],interpolation="nearest")
        ax.set_title(f"{title}\n{row['class_name']}：{row['probability']:.2%}",fontsize=12)
        ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle("dog/dog2.png；JPEG 由 imgaug 0.4.0 原始函式執行")
    save(fig,"08-dog-report.png")
    # 9：JPEG 對原圖與受擾圖片各自造成什麼改變。
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    for ax,kind,title in zip(axes,["clean","fgsm"],["原圖 → JPEG","FGSM PNG → JPEG"]):
        trans=r["jpeg"]["cohorts"][kind]["transitions"];pos=np.arange(3)
        before=[trans[n]["before_correct"] for n in models];after=[trans[n]["after_correct"] for n in models]
        a=ax.bar(pos-.18,before,.34,label="壓縮前",color=COLORS[0])
        b=ax.bar(pos+.18,after,.34,label="壓縮後",color=COLORS[2])
        ax.bar_label(a,padding=3);ax.bar_label(b,padding=3)
        ax.set_xticks(pos,[SHORT[n]+f"\n救回 {trans[n]['wrong_to_right']}／失去 {trans[n]['right_to_wrong']}" for n in models])
        ax.set_ylim(0,n+max(12,n*.08));ax.set_ylabel(f"答對張數／{n}")
        ax.set_title(title)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside upper center",ncol=2,frameon=False)
    save(fig,"09-jpeg-cohorts.png")
    # 10：原始函式的 compression 對 quality 換算。
    xs=np.arange(101);ys=[attack.jpeg_quality(int(c)) for c in xs]
    fig,ax=plt.subplots(figsize=(7.6,4.5),layout="constrained")
    ax.plot(xs,ys,color=COLORS[0]);c=r["jpeg"]["compression"];q=r["jpeg"]["pillow_quality"]
    ax.scatter([c],[q],s=60,color=COLORS[1],zorder=4)
    ax.annotate(f"compression={c}\nquality={q}",(c,q),xytext=(-55,90),textcoords="offset points",
                arrowprops={"arrowstyle":"->","color":COLORS[1]},fontsize=12)
    ax.set(xlabel="imgaug compression",ylabel="Pillow quality",title="compression 越高，存檔 quality 越低",xlim=(-2,102),ylim=(-2,104))
    save(fig,"10-jpeg-mapping.png")
    # 11：梯度回到原始格點。
    fig,axes=plt.subplots(1,4,figsize=(12,3.5),layout="constrained")
    for ax,key,title in zip(axes,["original","resized","padded","gradient_original_grid"],
                            ["原始 3×3","nearest 縮成 2×2","左一格、下一格填零","原始格點的梯度"]):
        a=np.array(m["transform_gradient"][key]);ax.imshow(a,cmap="Blues",vmin=0,vmax=10)
        for (i,j),v in np.ndenumerate(a):ax.text(j,i,f"{v:g}",ha="center",va="center",color="white" if v>6 else "#222222",fontsize=15)
        ax.set_xticks([]);ax.set_yticks([]);ax.set_title(title,fontsize=11)
    fig.suptitle("L = 變換後各格平方相加 = "+str(m["transform_gradient"]["loss"]))
    save(fig,"11-transform-gradient.png")
    return files
