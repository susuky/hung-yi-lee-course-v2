"""Plot the recorded HW9 CPU runs. No training is performed here."""
from pathlib import Path
import json,math,io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"experiments/output/morning-flow2026"
OUT=ROOT/"assets/experiments/morning-flow2026"
OUT.mkdir(parents=True,exist_ok=True)
FONT=FontProperties(fname="C:/Windows/Fonts/msjh.ttc")
plt.rcParams["font.family"]=FONT.get_name()
plt.rcParams["axes.unicode_minus"]=False
plt.rcParams["font.size"]=11
plt.rcParams["axes.spines.top"]=False
plt.rcParams["axes.spines.right"]=False
plt.rcParams["figure.facecolor"]="white"
res=json.loads((DATA/"results.json").read_text(encoding="utf-8"))
samples=np.load(DATA/"samples.npz")
blue="#1764a4"; orange="#c96513"; green="#21846a"
def save(fig,name):
    fig.savefig(OUT/(name+".png"),dpi=150,bbox_inches="tight",facecolor="white")
    with Image.open(OUT/(name+".png")) as im:im.save(OUT/(name+".webp"),quality=92)
    plt.close(fig)
    print(name,flush=True)
def scatter(ax,x,title,color=blue):
    ax.scatter(x[:,0],x[:,1],s=2.0,alpha=.45,c=color,rasterized=True)
    ax.set(xlim=(-4,4),ylim=(-4,4),title=title,xticks=[-4,-2,0,2,4],yticks=[-4,-2,0,2,4])
    ax.set_aspect("equal")
    ax.grid(alpha=.15)
def footer(fig,text):
    fig.text(.5,.015,text,ha="center",va="bottom",fontsize=10,color="#405260")

fig,axes=plt.subplots(1,3,figsize=(11.8,4.3))
scatter(axes[0],samples["target"],"目標：Swiss Roll",green)
scatter(axes[1],samples["flow_euler_1"],"Flow Matching：Euler 1 步\nJS = 0.692922")
scatter(axes[2],samples["meanflow_meanflow_1"],"MeanFlow：1 步\nJS = 0.390043",orange)
fig.suptitle("相同 1 NFE，模型學的是哪種速度？",fontsize=15,y=1.01)
footer(fig,"固定相同 5,000 個起始雜訊；資料 seed 2026、採樣 seed 7001；座標範圍固定 [-4, 4]。")
fig.tight_layout(rect=(0,.065,1,.97));save(fig,"one-step")

fig,axes=plt.subplots(2,4,figsize=(13.4,9.4))
for row,kind,label,color in [(0,"flow","Flow Matching",blue),(1,"meanflow","MeanFlow",orange)]:
    state=res["training"][kind]
    epochs=[1,50,state["epochs"]]
    scatter(axes[row,0],samples["target"],f"{label}\n訓練目標",green)
    for col,epoch in enumerate(epochs,1):
        arr=np.load(DATA/f"{kind}-epoch{epoch:04d}.npz")["samples"]
        check=next(c for c in state["checkpoints"] if c["epoch"]==epoch)
        scatter(axes[row,col],arr,f"epoch {epoch}\nJS = {check['histogram_js']:.4f}",color)
fig.suptitle("把雜訊逐漸搬成螺旋：每次都用固定評分設定",fontsize=15,y=1.01)
footer(fig,"上排：FM 使用 Euler 50 步；下排：MeanFlow 使用 1 步。每格 5,000 點。")
fig.tight_layout(rect=(0,.05,1,.975),h_pad=3.0);save(fig,"training-progress")

fig,axes=plt.subplots(1,2,figsize=(12.0,4.5))
for kind,label,color in [("flow","Flow Matching",blue),("meanflow","MeanFlow",orange)]:
    state=res["training"][kind];hist=state["history"];checks=state["checkpoints"]
    axes[0].plot(np.arange(1,len(hist)+1),hist,label=label,c=color,lw=1.8)
    axes[1].plot([x["epoch"] for x in checks],[x["histogram_js"] for x in checks],
                 marker="o",label=label,c=color,lw=1.8)
axes[0].set(title="每個 epoch 的平均回歸 loss",xlabel="Epoch",ylabel="MSE")
axes[1].set(title="固定設定下的 Histogram JS",xlabel="Epoch",ylabel="JS divergence",ylim=(0,.58))
axes[1].axhline(.1,c=blue,ls=":",lw=1.3,label="FM 門檻 0.10")
axes[1].axhline(.4,c=orange,ls=":",lw=1.3,label="MeanFlow 門檻 0.40")
for ax in axes:ax.grid(alpha=.18);ax.legend(fontsize=9)
fig.suptitle("MeanFlow 的目標會變：loss 與生成品質一起看",fontsize=15,y=1.01)
footer(fig,"batch 512、AdamW lr=0.001；FM 150 epochs，MeanFlow 100 epochs；兩者使用不同回歸目標。")
fig.tight_layout(rect=(0,.075,1,.96));save(fig,"loss-and-js")

fig,axes=plt.subplots(2,3,figsize=(11.2,7.2))
scatter(axes.flat[0],samples["target"],"目標：Swiss Roll",green)
for ax,n in zip(list(axes.flat)[1:],[1,5,10,20,50]):
    key=f"flow_euler_{n}";row=next(x for x in res["comparison"] if x["key"]==key)
    scatter(ax,samples[key],f"Euler {n} 步／{n} NFE\nJS = {row['histogram_js']:.4f}")
fig.suptitle("同一個 FM 模型：增加 Euler 步數會把什麼補回來？",fontsize=15,y=1.01)
footer(fig,"模型固定為 150-epoch checkpoint，所有採樣從相同 5,000 點開始。")
fig.tight_layout(rect=(0,.045,1,.97));save(fig,"euler-sweep")

fig,axes=plt.subplots(1,2,figsize=(12.0,4.7))
for solver,label,color,marker in [("euler","Euler",blue,"o"),("rk4","RK4",orange,"s")]:
    rows=[x for x in res["comparison"] if x["method"]=="flow" and x["solver"]==solver]
    rows.sort(key=lambda x:x["nfe"])
    axes[0].plot([x["nfe"] for x in rows],[x["histogram_js"] for x in rows],
                 marker=marker,label=label,c=color)
    axes[1].plot([x["nfe"] for x in rows],[x["rms_endpoint_vs_rk4_256"] for x in rows],
                 marker=marker,label=label,c=color)
axes[0].set(title="生成分布接近目標多少",xlabel="模型呼叫次數 NFE",ylabel="Histogram JS")
axes[1].set(title="積分接近同一速度場的細步解多少",xlabel="模型呼叫次數 NFE",ylabel="終點 RMS 位移差")
axes[1].set_yscale("log")
axes[1].set_yticks([1e-4,1e-3,1e-2,1e-1,1],labels=["1e-4","1e-3","1e-2","1e-1","1"])
for ax in axes:
    ax.set_xscale("log");ax.set_xticks([1,5,10,20,50,80],labels=["1","5","10","20","50","80"])
    ax.grid(alpha=.18);ax.legend()
fig.suptitle("把同樣的 20 NFE 花在 Euler 或 RK4",fontsize=15,y=1.01)
footer(fig,"細步參考：同一模型、同一起點，RK4 256 步／1,024 NFE；RMS 先算每點二維距離平方，再對 5,000 點平均開根號。")
fig.tight_layout(rect=(0,.08,1,.96));save(fig,"solver-cost")

fig,ax=plt.subplots(figsize=(9.5,5.0))
t=np.linspace(0,1,400);exact=2*np.exp(t-1)
end=2/math.e;average=2-end
ax.plot(t,exact,c=blue,lw=2.4,label="真實軌跡 z(t) = 2 exp(t-1)")
ax.plot(t,end+average*t,c=green,lw=1.8,ls="--",label=f"平均速度 u = {average:.6f}")
ax.plot(t,2*t,c=orange,lw=1.8,ls=":",label="t=1 的瞬時速度 v = 2")
ax.scatter([1,0,0],[2,end,0],c=[blue,green,orange],s=60,zorder=5)
ax.annotate("從 z(1)=2 出發",xy=(1,2),xytext=(.64,2.13),arrowprops={"arrowstyle":"->","color":blue},color=blue)
ax.annotate(f"平均速度一步：{end:.6f}",xy=(0,end),xytext=(.04,1.20),color=green,bbox={"facecolor":"white","edgecolor":"none","alpha":.9},
            arrowprops={"arrowstyle":"->","color":green})
ax.annotate("Euler 一步：0",xy=(0,0),xytext=(.15,.13),color=orange,
            arrowprops={"arrowstyle":"->","color":orange})
ax.set(xlim=(-.04,1.04),ylim=(-.08,2.38),xlabel="時間 t；採樣由右往左 1 → 0",ylabel="位置 z",title="同一段位移：切線近似與平均速度")
ax.legend(loc="upper left",fontsize=10);ax.grid(alpha=.15)
footer(fig,"固定數學例：dz/dt=z。平均速度公式來自積分；圖中數字由 morning_flow2026_examples.py 計算。")
fig.tight_layout(rect=(0,.06,1,1));save(fig,"average-velocity")

fig,axes=plt.subplots(2,2,figsize=(9.4,9.0))
scatter(axes[0,0],samples["target"],"目標：Swiss Roll",green)
for ax,key,title in [(axes[0,1],"flow_euler_20","Euler 20 步 / 20 NFE"),(axes[1,0],"flow_rk4_5","RK4 5 步 / 20 NFE"),(axes[1,1],"flow_rk4_20","RK4 20 步 / 80 NFE")]:
    row=next(x for x in res["comparison"] if x["key"]==key)
    scatter(ax,samples[key],f"{title}\nJS = {row['histogram_js']:.6f}",blue if "euler" in key else orange)
fig.suptitle("固定模型與起始雜訊，看看不同 solver 把點送到哪裡",fontsize=15,y=1.01)
footer(fig,"FM 150 epochs；每格相同 5,000 個起始點；所有座標軸都是 [-4,4]。")
fig.tight_layout(rect=(0,.05,1,.975),h_pad=2.0);save(fig,"solver-samples")
