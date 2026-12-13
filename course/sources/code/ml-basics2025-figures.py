"""Make figures from the saved lecture-5 CPU reproduction."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT=Path(__file__).resolve().parents[2]
d=json.loads((ROOT/"sources/notes/ml-basics2025-reproduction-20261112.json").read_text(encoding="utf-8"))
out=ROOT/"assets/experiments/ml-basics2025"
font=FontProperties(fname="C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family":font.get_name(),"font.size":13,"axes.unicode_minus":False,
                     "figure.facecolor":"white","axes.spines.top":False,"axes.spines.right":False})
blue="#2864b4";orange="#d06a24";green="#21856a";purple="#7b4ab5";ink="#1c2838"
data=d["dataset"]
fig,axes=plt.subplots(1,2,figsize=(12.8,5.4),layout="constrained")
for ax,year,idx in zip(axes,[2021,2024],[0,2]):
    x=np.asarray(data[f"page_{year}"]);y=np.asarray(data[f"duration_{year}"])
    v=np.asarray(data["page_2025"]);target=np.asarray(data["duration_2025"])
    w,b=d["linear"][idx]["parameters"]
    ax.scatter(x,y,s=36,color=blue,label=f"{year} 訓練資料",alpha=.85)
    ax.scatter(v,target,s=75,marker="D",color=green,label="2025 驗證資料")
    grid=np.linspace(8,100,200)
    ax.plot(grid,w*grid+b,color=orange,label="訓練資料的最小平方法")
    ax.set(title=f"用 {year} 年資料找一條直線",xlabel="投影片頁數",ylabel="課程時長（分鐘）",xlim=(5,102),ylim=(0,180))
    ax.grid(alpha=.18);ax.legend(loc="upper left",fontsize=10)
    ax.text(.97,.06,f"驗證 MSE = {d['linear'][idx]['validation_mse']:.2f}",transform=ax.transAxes,ha="right",color=ink)
fig.savefig(out/"year-shift.png",dpi=150)
plt.close(fig)

h=d["neural_network"]["history_500"];epochs=np.arange(1,501)
best=d["neural_network"]["validation_selected_epoch"];bestloss=d["neural_network"]["best"]["validation_mse"]
fig,axes=plt.subplots(1,2,figsize=(12.8,5.2),layout="constrained")
for ax in axes:
    ax.plot(epochs,h["train_mse"],color=blue,label="訓練 MSE")
    ax.plot(epochs,h["validation_mse"],color=orange,label="驗證 MSE")
    ax.scatter([best],[bestloss],s=65,color=green,zorder=5)
    ax.set(xlabel="已完成的更新次數（本例每 epoch 更新一次）",ylabel="MSE（分鐘²）")
    ax.grid(alpha=.2)
axes[0].set(title="訓練往前走，驗證誤差後來升高",yscale="log",xlim=(1,500))
axes[0].legend(loc="upper right")
axes[1].set(title="放大前 60 次更新",xlim=(1,60),ylim=(0,500))
axes[1].annotate(f"第 {best} 次更新\n驗證 MSE {bestloss:.2f}",(best,bestloss),xytext=(33,160),
 arrowprops={"arrowstyle":"->","color":green},color=green,fontsize=12)
fig.savefig(out/"early-stopping.png",dpi=150)
plt.close(fig)

nn=d["neural_network"]
target=np.asarray(data["duration_2025"])
model_labels=["2024 線性 GD","神經網路：第 24 次更新","神經網路：第 1,000 次更新"]
preds=[d["linear"][3]["validation_predictions"],nn["best"]["validation_predictions"],nn["epoch1000"]["validation_predictions"]]
fig,axes=plt.subplots(1,3,figsize=(12.8,5.0),layout="constrained",sharey=True)
for ax,label,pred,color in zip(axes,model_labels,preds,[purple,green,orange]):
    ax.plot(np.arange(5),target,"o-",color=ink,label="實際時長",linewidth=2)
    ax.plot(np.arange(5),pred,"s--",color=color,label="模型預測",linewidth=2)
    ax.set(title=label,xlabel="2025 年課程",xticks=np.arange(5),xticklabels=[f"第 {i} 講" for i in range(5)],ylim=(0,190))
    ax.grid(alpha=.18);ax.tick_params(axis="x",labelsize=10)
    err=np.mean((np.asarray(pred)-target)**2)
    ax.text(.05,.92,f"MSE {err:.2f}",transform=ax.transAxes,color=color)
axes[0].set_ylabel("課程時長（分鐘）")
axes[-1].legend(loc="lower right",fontsize=10)
fig.savefig(out/"validation-predictions.png",dpi=150)
plt.close(fig)
print(json.dumps({"figures":[p.name for p in out.glob("*.png")]},ensure_ascii=False))
