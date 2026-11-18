"""Figures driven only by the selected HW13 run's stored inputs and measurements."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image
import ml2023_hw13_models as M

COLORS=["#287895","#e48b35","#467d49","#a95a68","#7b64a5"]
plt.rcParams.update({"font.family":"Microsoft JhengHei","axes.unicode_minus":False,
                     "font.size":11,"axes.titlesize":14,"axes.labelsize":11,
                     "figure.facecolor":"#fffdf8","axes.facecolor":"#fffdf8",
                     "axes.spines.top":False,"axes.spines.right":False})

def finish(fig,path,title=None):
    if title:fig.suptitle(title,fontsize=17,fontweight="bold")
    fig.tight_layout(pad=1.6)
    fig.savefig(path,dpi=155,bbox_inches="tight")
    plt.close(fig)

def bar_labels(ax, bars, labels=None):
    ax.bar_label(bars,labels=labels,padding=4,fontsize=10)
    bottom,top=ax.get_ylim();ax.set_ylim(bottom,top*1.20)

def make_figures(outdir,figdir):
    outdir=Path(outdir);figdir=Path(figdir);figdir.mkdir(parents=True,exist_ok=True)
    mechanics=M.read_json(outdir/"mechanics.json")
    local=M.read_json(outdir/"local-results.json")
    lottery=M.read_json(outdir/"lottery.json")
    paths=[]
    def save(fig,name,title):
        path=figdir/(name+".png");finish(fig,path,title);paths.append(path)

    geometry=mechanics["geometry"]
    names=["影片起始模型","公開改版學生","刪減前段通道","刪減末段通道"]
    counts=[geometry["video_starter"]["parameters"],geometry["archived_student"]["parameters"],
            local["structured"]["early"]["slim_cost"]["parameters"],
            local["structured"]["late"]["slim_cost"]["parameters"]]
    fig,ax=plt.subplots(figsize=(10,5.2));bars=ax.barh(names,counts,color=COLORS[:4])
    for bar,value in zip(bars,counts):
        xpos=max(value+600,61000) if 54000<value<62000 else value+600
        ax.text(xpos,bar.get_y()+bar.get_height()/2,f"{value:,}",va="center")
    ax.axvline(60000,color="#a13c3c",ls="--",label="作業上限 60,000")
    ax.set_xlim(0,max(max(counts),60000)*1.18);ax.invert_yaxis()
    ax.set_xlabel("參數個數（包含 bias 與 BatchNorm 可學參數）");ax.legend(loc="lower right")
    save(fig,"parameter-budget","把實際部署的模型逐一數清楚")

    q=mechanics["q3"];rr=q["rows"]
    vals=[r["masked"]/r["weights"]*100 for r in rr]+[q["all_parameter_fraction_masked"]*100]
    labs=[r["layer"]+" 的 weight" for r in rr]+["模型全部參數"]
    nums=[f"{r['masked']} / {r['weights']}" for r in rr]+[f"{q['masked']} / {q['parameters_before']:,}"]
    fig,ax=plt.subplots(figsize=(10,4.8));bars=ax.barh(labs,vals,color=[COLORS[0],COLORS[0],COLORS[1]])
    ax.bar_label(bars,labels=[f"{v:.4f}%  ({n})" for v,n in zip(vals,nums)],padding=5)
    ax.set_xlim(0,max(vals)*1.7);ax.invert_yaxis();ax.set_xlabel("被遮罩的比例（%）")
    save(fig,"q3-denominators",f"官方 Q3：逐層 amount = {mechanics['settings']['q3_ratio']:g}")

    r=mechanics["ranking"];weights=np.asarray(r["weights"]).flatten()
    masks=np.array([np.asarray(r["local_masks"]).flatten(),np.asarray(r["global_masks"]).flatten()])
    fig,ax=plt.subplots(figsize=(12,3.8))
    ax.imshow(masks,cmap=ListedColormap(["#e8e4db",COLORS[0]]),vmin=0,vmax=1,aspect="auto")
    for i in range(2):
        for j in range(len(weights)):
            ax.text(j,i,f"{weights[j]:g}\n"+("保留" if masks[i,j] else "遮掉"),ha="center",va="center",
                    color="white" if masks[i,j] else "#4c4c4c",fontsize=10)
    ax.set_xticks(range(len(weights)),[f"A{j+1}" for j in range(5)]+[f"B{j+1}" for j in range(5)])
    ax.set_yticks([0,1],["每層各排","全部一起排"]);ax.axvline(4.5,color="#fffdf8",lw=4)
    save(fig,"local-global-mask",f"指定 amount = {r['ratio']:g}：逐層與全域排序")

    rows=local["pruning"];x=[r["requested_ratio"]*100 for r in rows]
    y=[r["validation"]["accuracy"]*100 for r in rows]
    fig,ax=plt.subplots(figsize=(10,5.7));ax.plot(x,y,"o-",color=COLORS[0],lw=2.5)
    for a,b,r in zip(x,y,rows):
        ax.annotate(f"{r['validation']['correct']}/{r['validation']['n']}",(a,b),
                    xytext=(0,9),textcoords="offset points",ha="center",fontsize=11)
    ax.set_xlabel("每一層 Conv2d weight 的指定剪枝比例（%）");ax.set_ylabel("驗證正確率（%）")
    ax.set_ylim(0,max(y)+14);ax.set_xticks(x);ax.grid(alpha=.22)
    save(fig,"teacher-pruning",f"同一份教師，重新開始每個比例；驗證 {local['teacher']['baseline']['n']} 張")

    masked=next(r for r in rows if "after_remove" in r)
    base=next(r for r in rows if r["requested_ratio"]==0)
    state=[base["cost"],masked["cost"],masked["after_remove"]["cost"]]
    timing=[base["latency"],masked["latency"],masked["after_remove"]["latency"]]
    names=["原模型",f"遮罩 {masked['requested_ratio']:.0%}","移除遮罩掛鉤"]
    fig,axs=plt.subplots(1,3,figsize=(15,5.5))
    values=[[r["parameters"]/1e6 for r in state],[r["state_tensor_bytes"]/2**20 for r in state],
            [r["median_ms"] for r in timing]]
    titles=["參數（百萬）","state_dict tensor（MiB）","batch 1 中位時間（ms）"]
    for ax,v,title in zip(axs,values,titles):
        bars=ax.bar(names,v,color=COLORS[:3]);bar_labels(ax,bars,[f"{a:.3f}" for a in v])
        ax.set_title(title);ax.tick_params(axis="x",labelsize=9)
    save(fig,"mask-storage-speed","零值、遮罩資料與密集運算的實測成本")

    fig,axs=plt.subplots(1,2,figsize=(12,5.3))
    for color,(arm,row) in zip(COLORS,local["students"].items()):
        h=row["history"];epochs=[r["epoch"] for r in h]
        axs[0].plot(epochs,[r["train_ce"] for r in h],"o-",color=color,label=arm)
        axs[1].plot(epochs,[r["validation"]["accuracy"]*100 for r in h],"o-",color=color,label=arm)
        best=next(r for r in h if r["epoch"]==row["best_epoch"])
        axs[1].scatter([row["best_epoch"]],[best["validation"]["accuracy"]*100],marker="*",s=220,color=color,zorder=5)
    axs[0].set_ylabel("訓練 CE（兩組皆用同一指標）");axs[1].set_ylabel("驗證正確率（%）")
    for ax in axs:ax.set_xlabel("epoch");ax.set_xticks(epochs);ax.legend();ax.grid(alpha=.2)
    save(fig,"student-learning",f"相同初始值與批次；KD α={local['settings']['alpha']:g}、T={local['settings']['temperature']:g}")

    names=["原 KD 學生","刪減前段","刪減末段"]
    costs=[local["students"]["KD"]["cost"]]+[local["structured"][p]["slim_cost"] for p in ["early","late"]]
    times=[local["students"]["KD"]["latency"]]+[local["structured"][p]["slim_latency"] for p in ["early","late"]]
    fig,axs=plt.subplots(1,3,figsize=(14.5,5.4))
    vals=[[r["parameters"] for r in costs],[r["conv_linear_macs"]/1e6 for r in costs],
          [r["median_ms"] for r in times]]
    for ax,v,title in zip(axs,vals,["全部參數","Conv / Linear MAC（百萬）","batch 1 中位時間（ms）"]):
        bars=ax.bar(names,v,color=[COLORS[0],COLORS[2],COLORS[1]])
        bar_labels(ax,bars,[f"{a:,.0f}" if title=="全部參數" else f"{a:.3f}" for a in v])
        ax.set_title(title);ax.tick_params(axis="x",labelsize=9)
    original_channels = {r["name"]: r["output_shape"][1] for r in local["students"]["KD"]["cost"]["layers"]}
    early = local["structured"]["early"]["kept_channels"]
    late = local["structured"]["late"]["kept_channels"]
    save(fig,"channel-cost",f"指定保留 {local['settings']['keep_fraction']:.0%}；前段 {early}/{original_channels['cnn.0']}、末段 {late}/{original_channels['cnn.7.3']}")

    manifest=M.read_json(M.MANIFEST);valid=[r for r in manifest["images"] if r["split"]=="validation"]
    teacher=local["teacher"]["baseline"]["predictions"];student=local["students"]["KD"]["best"]["predictions"]
    fig,axs=plt.subplots(3,4,figsize=(12,10))
    for label,ax in enumerate(axs.flat):
        if label==11:
            ax.axis("off");ax.text(.03,.8,"各類第一張驗證圖\n\n真：檔名標籤\n師：教師 argmax\n生：選定 KD checkpoint\n\n類別 ID 0–10",transform=ax.transAxes,va="top",fontsize=13)
            continue
        index=next(i for i,r in enumerate(valid) if r["label"]==label)
        im=Image.open(M.ROOT/valid[index]["path"]).convert("RGB")
        ax.imshow(im);ax.axis("off")
        ax.set_title(f"真 {label}  師 {teacher[index]}  生 {student[index]}\n{Path(valid[index]['path']).name}",fontsize=11)
    save(fig,"food11-sample","實際驗證圖片與當次預測")
    Image.open(figdir/"food11-sample.png").save(figdir/"food11-sample.webp",quality=91)

    aliases={"dense":"密集網路","fine_tune":"沿用訓練後權重","original_init":"原始初始化",
             "fresh_init":"新抽初始化","signed_init":"保留原符號"}
    fig,axs=plt.subplots(1,2,figsize=(13,5.5))
    for color,(name,hist) in zip(COLORS,lottery["histories"].items()):
        steps=[r["step"] for r in hist]
        axs[0].plot(steps,[r["valid"]["loss"] for r in hist],color=color,label=aliases[name],lw=2)
        axs[1].plot(steps,[r["valid"]["accuracy"]*100 for r in hist],color=color,label=aliases[name],lw=2)
    axs[0].set_ylabel("驗證 CE");axs[1].set_ylabel("驗證正確率（%）")
    for ax in axs:ax.set_xlabel("此分支的更新次數");ax.grid(alpha=.2);ax.legend(fontsize=9)
    save(fig,"lottery-curves",f"同一張遮罩剪 {lottery['settings']['prune_ratio']:.0%}；先用 {lottery['dense_training_steps_for_mask']} 步找遮罩")

    fig,axs=plt.subplots(2,3,figsize=(12,8.5));xx=np.asarray(lottery["valid"]["x"]);yy=np.asarray(lottery["valid"]["y"])
    axis=np.asarray(lottery["grid_axis"])
    axs.flat[0].scatter(xx[:,0],xx[:,1],c=yy,cmap=ListedColormap(["#287895","#e48b35"]),s=12,alpha=.65)
    axs.flat[0].set_title("驗證資料")
    for ax,(name,grid) in zip(list(axs.flat)[1:],lottery["decision_grids"].items()):
        ax.contourf(axis,axis,np.asarray(grid),levels=[-.5,.5,1.5],colors=["#c5dfe7","#f7d8b5"],alpha=.9)
        ax.scatter(xx[:,0],xx[:,1],c=yy,cmap=ListedColormap(["#287895","#e48b35"]),s=7,alpha=.6)
        end=lottery["histories"][name][-1]["valid"]
        ax.set_title(f"{aliases[name]}：{end['correct']}/{end['n']}",fontsize=11)
    for ax in axs.flat:ax.set_aspect("equal");ax.set_xlim(-1,1);ax.set_ylim(-1,1);ax.set_xticks([-1,0,1]);ax.set_yticks([-1,0,1])
    save(fig,"lottery-boundaries","完整網路與四種剪枝起點的分類邊界")

    saved=M.read_json(M.ROOT/"sources/notes/ml2023-hw13-archive-training-metrics.json")["epochs"]
    fig,axs=plt.subplots(1,2,figsize=(13,5.4));epochs=[r["epoch"] for r in saved]
    for ax,key,title,color,selector in zip(axs,["accuracy","loss"],["驗證正確率","驗證 KD loss"],
                                      COLORS,[max,min]):
        values=[r["valid"][key] for r in saved];ax.plot(epochs,values,color=color,lw=1.5)
        target=selector(saved,key=lambda r:r["valid"][key]);e=target["epoch"];v=target["valid"][key]
        ax.scatter(e,v,color="#a13c3c",s=55,zorder=5)
        ax.annotate(f"epoch {e}\n{v:.5f}",(e,v),xytext=(12,15 if key=="loss" else -35),
                    textcoords="offset points",fontsize=11,bbox=dict(facecolor="#fffdf8",edgecolor="none",alpha=.95))
        ax.set_xlabel("epoch");ax.set_ylabel(title);ax.grid(alpha=.2)
    save(fig,"archive-selection","公開改版已保存的 300 epochs：選模型的兩種指標")

    index=[{"path":str(p),"width":Image.open(p).width,"height":Image.open(p).height} for p in paths]
    M.save_json(outdir/"figures.json",index)
    return paths

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--outdir",required=True);p.add_argument("--figdir",required=True)
    a=p.parse_args();print([str(p) for p in make_figures(a.outdir,a.figdir)])
