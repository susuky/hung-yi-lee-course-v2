"""Figures drawn from the completed DDPM batch/training results; no training."""
from pathlib import Path
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, NullFormatter

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"assets/experiments/morning-diffusionbase2026"
DATA=ROOT/"experiments/output/morning-diffusionbase2026"
OUT.mkdir(parents=True,exist_ok=True)
m=json.loads((DATA/"mechanics.json").read_text(encoding="utf-8"))
r=json.loads((DATA/"training.json").read_text(encoding="utf-8"))
local=json.loads((DATA/"local-slopes.json").read_text(encoding="utf-8"))
samples=np.load(DATA/"samples.npy")
font_manager.fontManager.addfont("C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],
                     "font.size":12,"axes.titlesize":15,"axes.labelsize":12,
                     "axes.unicode_minus":False,"mathtext.fontset":"dejavusans",
                     "axes.spines.top":False,"axes.spines.right":False})
BLUE,ORANGE,GREEN,RED,PURPLE="#176980","#c96e20","#358066","#b54346","#765a9e"
made=[]
def save(fig,name):
    path=OUT/name
    fig.savefig(path,dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    made.append(str(path.relative_to(ROOT)).replace("\\","/"))
def density(x,mean,var):
    return np.exp(-(x-mean)**2/(2*var))/np.sqrt(2*np.pi*var)
def clean_axis(ax):
    ax.grid(alpha=.18)
    ax.set_axisbelow(True)

# All six 2x2 tables share the same numeric colour scale.
fig,axs=plt.subplots(2,3,figsize=(11.8,7.1),layout="constrained")
tables=[("乾淨資料 X₀","x0"),("目標雜訊 E","epsilon"),("帶噪輸入 Xₜ","xt"),
        ("更新前預測","prediction"),("更新後預測","prediction_after"),("更新前誤差：預測 − 目標","error")]
for ax,(title,key) in zip(axs.flat,tables):
    arr=np.array(m["batch"][key])
    im=ax.imshow(arr,cmap="RdBu_r",vmin=-1.1,vmax=1.1)
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f"{arr[i,j]:.6f}".rstrip("0").rstrip("."),ha="center",va="center",
                    color="white" if abs(arr[i,j])>.72 else "#13232d",fontsize=14)
    ax.set_xticks([0,1],["座標 1","座標 2"])
    ax.set_yticks([0,1],["資料 1","資料 2"])
    ax.set_title(title)
    for spine in ax.spines.values():spine.set_visible(False)
fig.suptitle("同一批資料：平均 MSE  0.21365625 → 0.16761812",fontsize=17)
save(fig,"fixed-batch.png")

x=np.linspace(-4,6,900);a=m["data_scale"]["paper_abar_1000"]
fig,ax=plt.subplots(figsize=(10,5))
ax.plot(x,density(x,0,1),color="#222e36",lw=2.3,ls="--",label="生成起點 N(0, 1)")
ax.plot(x,density(x,np.sqrt(a),1-a),color=BLUE,lw=2.2,label="白色像素先縮成 1：中心 0.006353")
ax.plot(x,density(x,255*np.sqrt(a),1-a),color=ORANGE,lw=2.6,label="直接使用 255：中心 1.619969")
ax.axvline(255*np.sqrt(a),color=ORANGE,ls=":",lw=1)
ax.set(xlabel="第 1000 步的座標值",ylabel="機率密度",title="同一條排程，輸入尺度改變末端分布")
ax.legend(loc="upper right",fontsize=11)
clean_axis(ax);save(fig,"pixel-scale.png")

fig,axs=plt.subplots(2,2,figsize=(11,7.8),layout="constrained",sharex=True,sharey=True)
x=np.linspace(-3.6,3.6,900)
for ax,t in zip(axs.flat,(0,50,100,200)):
    row=next((z for z in m["toy_schedule"]["rows"] if z["t"]==t),None)
    a=1. if t==0 else row["abar"]
    s=np.sqrt(a);v=a*.25**2+1-a
    left=.5*density(x,-s,v);right=.5*density(x,s,v)
    ax.plot(x,left,color=BLUE,ls="--",lw=1.4)
    ax.plot(x,right,color=ORANGE,ls="--",lw=1.4)
    ax.plot(x,left+right,color="#233843",lw=2.4,label="兩群混合後的密度")
    ax.set_title(f"t = {t}，累積比例 = {a:.6f}")
    ax.set(xlabel="xₜ",ylabel="機率密度",ylim=(0,.9));clean_axis(ax)
axs[0,0].legend(loc="upper right",fontsize=10)
fig.suptitle("乾淨資料的兩個峰，逐步混成接近標準常態",fontsize=17)
save(fig,"forward-mixture.png")

fig,axs=plt.subplots(2,2,figsize=(11,8.2),layout="constrained")
for ax,row in zip(axs.flat,r["curves"]):
    ax.plot(row["x"],row["oracle"],color="#263740",lw=2.2,label="解析條件平均")
    ax.plot(row["x"],row["learned"],color=BLUE,lw=2,ls="--",label="訓練後 MLP")
    ax.set_title(f"無條件，累積比例 = {row['abar']}")
    ax.set(xlabel="帶噪輸入 xₜ",ylabel="預測雜訊",xlim=(-3,3));clean_axis(ax)
    ax.legend(fontsize=10)
ax=axs[1,1]
for row,color in zip(r["conditional_curves"],(BLUE,ORANGE)):
    c=int(row["condition"])
    ax.plot(row["x"],row["oracle"],color=color,lw=2,label=f"解析：c={c:+d}")
    ax.plot(row["x"],row["learned"],color=color,lw=1.7,ls="--",label=f"MLP：c={c:+d}")
ax.set(xlabel="帶噪輸入 xₜ",ylabel="預測雜訊",xlim=(-3,3),title="給定類別，累積比例 = 0.5")
ax.legend(fontsize=9,ncol=2);clean_axis(ax)
fig.suptitle("相同的輸入數字，依噪聲程度與條件得到不同答案",fontsize=17)
save(fig,"denoiser-curves.png")

history=r["history"];step=[z["step"] for z in history]
fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
for label,key,oracle,color in [("無條件","unconditional","oracle_unconditional_noise_mse",BLUE),
                              ("有條件","conditional","oracle_conditional_noise_mse",ORANGE)]:
    axs[0].plot(step,[z[key+"_noise_mse"] for z in history],color=color,lw=2.2,label=label+" MLP")
    axs[0].axhline(history[0][oracle],color=color,ls="--",lw=1.4,label=label+" 解析條件平均")
    axs[1].plot(step,[z[key+"_prediction_mse_to_oracle"] for z in history],color=color,lw=2.2,label=label)
axs[0].axhline(history[0]["copy_input_noise_mse"],color="#777",ls=":",lw=1.6,label="直接複製 xₜ")
axs[0].set(xlabel="參數更新次數",ylabel="對實抽 ε 的平均平方誤差",title="固定 8192 道驗證題")
axs[0].legend(fontsize=9)
axs[1].set_yscale("log")
axs[1].yaxis.set_major_formatter(FuncFormatter(lambda value,pos:f"{value:.0e}".replace("e+00","").replace("e-0","e-")))
axs[1].yaxis.set_minor_formatter(NullFormatter())
axs[1].set(xlabel="參數更新次數",ylabel="對解析預測器的平均平方誤差",title="模型學到的函數，離條件平均多遠")
axs[1].legend(fontsize=10)
for ax in axs:clean_axis(ax)
save(fig,"training-curves.png")

fig,axs=plt.subplots(1,2,figsize=(12,6.1),layout="constrained")
x=np.linspace(-2.4,2.4,800);bins=np.linspace(-2.4,2.4,97)
order=r["samples"]["row_order"]
for name,color,label in [("copy_input",ORANGE,"直接複製 xₜ"),("unconditional_mlp",BLUE,"無條件 MLP"),
                         ("unconditional_oracle",GREEN,"解析預測器，同一取樣器")]:
    axs[0].hist(samples[order.index(name)],bins=bins,density=True,histtype="step",color=color,lw=1.8,label=label)
axs[0].plot(x,.5*density(x,-1,.0625)+.5*density(x,1,.0625),color="#202e36",ls="--",lw=2,label="目標雙峰分布")
axs[0].set(title="每組 10000 筆；固定相同初始噪聲與每步 z",xlabel="生成的 x₀",ylabel="機率密度")
axs[0].legend(fontsize=9,loc="upper center",bbox_to_anchor=(.5,-.14),ncol=2)
for c,color,name,oracle in [(-1,BLUE,"conditional_left_mlp","conditional_left_oracle"),
                           (1,ORANGE,"conditional_right_mlp","conditional_right_oracle")]:
    axs[1].hist(samples[order.index(name)],bins=bins,density=True,histtype="step",color=color,lw=1.8,label=f"MLP：c={c:+d}")
    axs[1].hist(samples[order.index(oracle)],bins=bins,density=True,histtype="step",color=color,lw=1.2,ls=":",label=f"解析：c={c:+d}")
    axs[1].plot(x,density(x,c,.0625),color="#202e36",ls="--",lw=1.7,
                label="各條件目標 N(c, 0.25²)" if c==-1 else None)
axs[1].set(title="類別選對了，還要看峰寬",xlabel="生成的 x₀",ylabel="機率密度")
axs[1].legend(fontsize=9,loc="upper center",bbox_to_anchor=(.5,-.14),ncol=2)
for ax in axs:clean_axis(ax)
save(fig,"generated-modes.png")

fig,axs=plt.subplots(3,1,figsize=(11,10.2),layout="constrained",sharex=True,sharey=True)
colors=[BLUE,ORANGE,GREEN,RED,PURPLE]
for ax,name,title in zip(axs,("unconditional_mlp","conditional_left_mlp","conditional_right_mlp"),
                         ("無條件","固定 c = -1","固定 c = +1")):
    rows=r["sampling"][name]["path"];times=[z["t"] for z in rows];values=np.array([z["first_five"] for z in rows])
    for i,col in enumerate(colors):ax.plot(times,values[:,i],color=col,lw=1.5,alpha=.9,label=f"樣本 {i+1}")
    ax.axhline(-1,color="#777",ls=":",lw=1);ax.axhline(1,color="#777",ls=":",lw=1)
    ax.set(title=title,ylabel="目前的 xₜ",xlim=(200,0),ylim=(-3.2,3.2));clean_axis(ax)
axs[0].legend(ncol=5,fontsize=10,loc="upper center")
axs[-1].set_xlabel("反向生成的時間 t：200 → 0")
fig.suptitle("相同初始值與每步雜訊，比較無條件與兩種條件",fontsize=17)
save(fig,"paired-conditions.png")

fig,axs=plt.subplots(1,2,figsize=(12,4.9),layout="constrained")
times=[z["t"] for z in r["per_time"]]
for key,color,label in [("unconditional",BLUE,"無條件"),("conditional",ORANGE,"有條件")]:
    axs[0].plot(times,[z[key+"_prediction_mse_to_oracle"] for z in r["per_time"]],color=color,marker="o",lw=2,label=label)
axs[0].axhline(history[-1]["conditional_prediction_mse_to_oracle"],color=ORANGE,ls="--",lw=1.3,label="有條件：全時間平均 0.005686")
axs[0].set_yscale("log")
axs[0].yaxis.set_major_formatter(FuncFormatter(lambda value,pos:f"{value:.0e}".replace("e+00","").replace("e-0","e-")))
axs[0].yaxis.set_minor_formatter(NullFormatter())
axs[0].set(xlabel="時間 t",ylabel="對解析預測器的 MSE",title="t=1 的有條件誤差 = 0.191200")
axs[0].legend(fontsize=9)
rows=[z for z in local["rows"] if z["t"]==1 and z["condition"]==1]
x=np.array([z["x"] for z in rows])
for kind,color,label in [("learned",ORANGE,"MLP"),("exact",BLUE,"解析條件平均")]:
    values=np.array([z["reverse_mean_"+kind] for z in rows])-x
    axs[1].plot(x,values,color=color,lw=2,marker="o",label=label)
axs[1].axhline(0,color="#888",lw=1)
axs[1].set(xlabel="最後一步輸入 x₁（c=+1）",ylabel="最後一步的改動 μ(x₁,1) − x₁",title="三個輸入點：模型在末步更強地縮小間距")
axs[1].legend(fontsize=10)
for ax in axs:clean_axis(ax)
save(fig,"local-width.png")
print(json.dumps({"figures":made,"count":len(made)},ensure_ascii=False,indent=2))
