"""Figures read the actual HW4 data and saved run results."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],
                     "axes.unicode_minus":False,"font.size":12,
                     "axes.spines.top":False,"axes.spines.right":False})
COLORS={"sigmoid":"#356a8a","relu":"#c76735"}

def save(fig, folder, name):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    path=folder/name
    fig.savefig(path,dpi=140,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    return path

def data_lengths(audit, folder):
    fig,ax=plt.subplots(1,2,figsize=(12,4.4),layout="constrained")
    edges=np.geomspace(min(audit["train_lengths"]+audit["test_lengths"]),
                       max(audit["train_lengths"]+audit["test_lengths"]),35)
    ax[0].hist(audit["train_lengths"],bins=edges,color="#356a8a",alpha=.75,label=f'訓練 {audit["train_count"]:,} 句')
    ax[0].hist(audit["test_lengths"],bins=edges,color="#c76735",alpha=.7,label=f'測試 {audit["test_count"]:,} 句')
    ax[0].set_xscale("log");ax[0].axvline(128,color="black",ls="--",lw=1,label="128 frames")
    ax[0].set(xlabel="完整長度（frames，對數刻度）",ylabel="句數",title="檔案裡保留完整長度")
    ax[0].legend(fontsize=10)
    ax[1].hist(audit["speaker_counts"],bins=range(min(audit["speaker_counts"]),max(audit["speaker_counts"])+2),
               color="#356a8a")
    ax[1].set(xlabel="每位說話者的訓練句數",ylabel="說話者數",title=f'原資料的 {audit["speakers"]} 個類別')
    return save(fig,folder,"01-data-lengths.png")

def real_mels(data, folder):
    selection=data["selection"];chosen=[]
    for speaker in selection["selected_speakers"][:2]:
        chosen.append(next(r for r in selection["train"] if r["speaker"]==speaker))
    arrays=[data["cache"][r["feature_path"]].numpy() for r in chosen]
    low,high=np.percentile(np.concatenate([a.ravel() for a in arrays]),[2,98])
    fig,axes=plt.subplots(2,1,figsize=(12,6.2),layout="constrained")
    segment=data["cfg"]["segment_len"]
    for ax,row,mel in zip(axes,chosen,arrays):
        im=ax.imshow(mel.T,origin="lower",aspect="auto",cmap="magma",vmin=low,vmax=high)
        start=max(0,(len(mel)-segment)//2);end=min(len(mel),start+segment)
        ax.axvline(start,color="#67e8f9",lw=2);ax.axvline(end-.5,color="#67e8f9",lw=2)
        label=data["mapping"]["speaker2id"][row["speaker"]]
        ax.set(title=f'{row["speaker"]} → 類別 {label}；{len(mel)} frames；中央區間 [{start},{end})',
               xlabel="音框位置",ylabel="Mel bin")
    fig.colorbar(im,ax=axes,label="原始 Mel 特徵值",shrink=.8)
    return save(fig,folder,"02-real-mels.png")

def activations(folder):
    x=np.linspace(-6,6,501);sigmoid=1/(1+np.exp(-x))
    fig,ax=plt.subplots(1,2,figsize=(11.5,4.5),layout="constrained")
    ax[0].plot(x,sigmoid,label="Sigmoid",color=COLORS["sigmoid"],lw=2)
    ax[0].plot(x,np.maximum(0,x),label="ReLU",color=COLORS["relu"],lw=2)
    ax[0].set(xlabel="分類頭第一個 Linear 的輸出 z",ylabel="activation(z)",title="相同 z，送往最後一層的數值不同")
    ax[1].plot(x,sigmoid*(1-sigmoid),label="Sigmoid derivative",color=COLORS["sigmoid"],lw=2)
    ax[1].plot(x,(x>0).astype(float),label="ReLU derivative",color=COLORS["relu"],lw=2)
    ax[1].set(xlabel="z",ylabel="局部導數",title="反向傳播也走過這一段")
    for a in ax:a.legend(fontsize=10);a.grid(axis="y",alpha=.2)
    return save(fig,folder,"03-activation-curves.png")

def initial_gradients(probe, folder):
    sig=np.array(probe["activations"]["sigmoid"]["first_logits"])
    rel=np.array(probe["activations"]["relu"]["first_logits"])
    target=probe["targets"][0]
    ids=sorted(set([target]+np.argsort(sig)[-3:].tolist()+np.argsort(rel)[-3:].tolist()))
    fig,ax=plt.subplots(1,2,figsize=(12,5.2),layout="constrained")
    y=np.arange(len(ids))
    ax[0].barh(y-.18,sig[ids],height=.35,color=COLORS["sigmoid"],label="Sigmoid")
    ax[0].barh(y+.18,rel[ids],height=.35,color=COLORS["relu"],label="ReLU")
    ax[0].set_yticks(y,[str(i)+("（正解）" if i==target else "") for i in ids])
    ax[0].set(xlabel="第一句的 logit",ylabel="原來的類別 ID",title="相同權重、相同第一批聲音")
    keys=["preactivation_gradient_norm","first_head_weight_gradient_norm","prenet_weight_gradient_norm"]
    labels=["z 的梯度","分類頭第一層權重","輸入投影權重"]
    x=np.arange(3)
    for i,(name,color) in enumerate(COLORS.items()):
        vals=[probe["activations"][name][k] for k in keys]
        bars=ax[1].bar(x+(i-.5)*.34,vals,width=.32,color=color,
                      label=f'{name}，CE={probe["activations"][name]["loss"]:.4f}')
        ax[1].bar_label(bars,fmt="%.3g",padding=3,fontsize=9)
    ax[1].set_yscale("log")
    ax[1].yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:g}"))
    ax[1].yaxis.set_minor_formatter(NullFormatter())
    ax[1].set_xticks(x,labels,rotation=12)
    ax[1].set(ylabel="梯度 L2 norm（對數刻度）",title="同一個 loss 反傳到不同位置")
    for a in ax:a.legend(fontsize=9)
    return save(fig,folder,"04-initial-gradients.png")

def training_traces(training, folder):
    fig,ax=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    for name,arm in training.items():
        trace=arm["train"];steps=np.array([r["step"] for r in trace]);loss=np.array([r["loss"] for r in trace])
        ax[0].plot(steps,loss,color=COLORS[name],alpha=.18,lw=.7)
        window=min(20,len(loss))
        ax[0].plot(steps[window-1:],np.convolve(loss,np.ones(window)/window,mode="valid"),
                   color=COLORS[name],label=name,lw=2)
    trace=next(iter(training.values()))["train"]
    ax[1].plot([r["step"] for r in trace],[r["learning_rate"] for r in trace],color="#356a8a",lw=2)
    ax[0].set(xlabel="已做的更新",ylabel="訓練 batch CE",title="淡線：每批；粗線：最近 20 批平均")
    ax[1].set(xlabel="這次 optimizer 更新的步數",ylabel="實際使用的 learning rate",title="兩組用同一條 warmup＋cosine")
    ax[0].legend()
    for a in ax:a.grid(axis="y",alpha=.2)
    return save(fig,folder,"05-training-traces.png")

def validation_curves(training, folder):
    fig,ax=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    count=next(iter(training.values()))["best"]["count"]
    for name,arm in training.items():
        values=arm["validation"];steps=[r["step"] for r in values]
        ax[0].plot(steps,[r["loss"] for r in values],"o-",label=name,color=COLORS[name])
        ax[1].plot(steps,[r["correct"] for r in values],"o-",label=name,color=COLORS[name])
        best=arm["best"];ax[1].scatter([best["step"]],[best["correct"]],s=160,facecolors="none",edgecolors=COLORS[name],lw=2)
    ax[0].set(xlabel="更新次數",ylabel="驗證 CE",title=f"同一批 {count} 句、同一個中央裁切")
    ax[1].set(xlabel="更新次數",ylabel=f"答對句數 / {count}",title="空心圈：這一組保存的最佳步數",ylim=(-1,count+1))
    for a in ax:a.legend();a.grid(axis="y",alpha=.2)
    return save(fig,folder,"06-validation-curves.png")

def confusion(training, selection, folder):
    labels=selection["selected_labels"];lookup={v:i for i,v in enumerate(labels)}
    size=len(labels);matrices={}
    for name,arm in training.items():
        matrix=np.zeros((size,size+1),int)
        for row in arm["best"]["predictions"]:
            matrix[lookup[row["target"]],lookup.get(row["prediction"],size)]+=1
        matrices[name]=matrix
    maximum=max(m.max() for m in matrices.values())
    fig,axes=plt.subplots(1,2,figsize=(14,6.3),layout="constrained")
    for ax,(name,matrix) in zip(axes,matrices.items()):
        im=ax.imshow(matrix,cmap="Blues",vmin=0,vmax=maximum,aspect="equal")
        for row,col in zip(*np.where(matrix)):
            ax.text(col,row,str(matrix[row,col]),ha="center",va="center",fontsize=8,
                    color="white" if matrix[row,col] > maximum*.6 else "#17314a")
        ax.set_xticks(range(size+1),[str(x) for x in labels]+["其他"],rotation=90,fontsize=8)
        ax.set_yticks(range(size),[str(x) for x in labels],fontsize=8)
        best=training[name]["best"]
        ax.set(title=f'{name}，step {best["step"]}，{best["correct"]}/{best["count"]}',
               xlabel="預測的原類別 ID",ylabel="正確的原類別 ID")
    fig.colorbar(im,ax=axes,shrink=.7,label="句數")
    return save(fig,folder,"07-best-confusion.png")

def full_vs_center(full, folder):
    fig,axes=plt.subplots(1,2,figsize=(13,5.5),layout="constrained")
    for ax,(name,rows) in zip(axes,full.items()):
        x=np.arange(len(rows))
        ax.plot(x,[r["center_loss"] for r in rows],"o-",color="#356a8a",label="中央裁切")
        ax.plot(x,[r["full_loss"] for r in rows],"s-",color="#c76735",label="完整句子")
        ax.set_xticks(x,[f'{r["target"]}\n{r["mel_len"]}f' for r in rows],fontsize=9)
        correct_center=sum(r["center_prediction"]==r["target"] for r in rows)
        correct_full=sum(r["full_prediction"]==r["target"] for r in rows)
        ax.set(title=f'{name}：中央 {correct_center}/{len(rows)}，整句 {correct_full}/{len(rows)}',
               xlabel="正確類別 ID／原句 frames",ylabel="該句對正確類別的 CE")
        ax.legend();ax.grid(axis="y",alpha=.2)
    return save(fig,folder,"08-full-vs-center.png")
