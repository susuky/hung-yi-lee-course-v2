"""Render saved sampling results. Training and sampling are not repeated."""
from pathlib import Path
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, NullFormatter
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"experiments/output/morning-sampling2026"
OUT = ROOT/"assets/experiments/morning-sampling2026"
OUT.mkdir(parents=True, exist_ok=True)
d = json.loads((DATA/"ddim.json").read_text(encoding="utf-8"))
m = json.loads((DATA/"masked.json").read_text(encoding="utf-8"))
c = json.loads((DATA/"token-choices.json").read_text(encoding="utf-8"))
font = Path("C:/Windows/Fonts/msjh.ttc")
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"] = [font_manager.FontProperties(fname=str(font)).get_name(), "DejaVu Sans"]
plt.rcParams.update({"font.size":13,"axes.titlesize":16,"axes.labelsize":13,
                     "legend.fontsize":11,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.unicode_minus":False,"figure.facecolor":"#fcfbf7",
                     "axes.facecolor":"#fcfbf7","savefig.facecolor":"#fcfbf7"})
colors = ["#176f77","#bb6234","#67509b"]
figures = []


def save(fig, name):
    fig.savefig(OUT/(name+".png"), dpi=145, bbox_inches="tight")
    with Image.open(OUT/(name+".png")) as im:
        im.convert("RGB").save(OUT/(name+".webp"), quality=91)
    plt.close(fig)
    figures.append(str((OUT/(name+".webp")).relative_to(ROOT)).replace("\\","/"))


# The eta=0 coefficient is an inner product of two unit vectors.
fig, ax = plt.subplots(figsize=(7.5,6.1), constrained_layout=True)
angle = np.linspace(0, math.pi/2, 300)
ax.plot(np.cos(angle), np.sin(angle), color="#a9adb0", lw=2)
vectors = np.array(d["geometry"]["unit_vectors"])
for idx, t in enumerate(d["geometry"]["times"]):
    v = vectors[idx]
    color = {0:"#92979b",100:colors[0],500:colors[1],1000:"#92979b"}[t]
    ax.annotate("",xy=v,xytext=(0,0),arrowprops={"arrowstyle":"->","color":color,"lw":2.5})
    offsets = {0:(-8,-18),100:(8,1),500:(7,5),1000:(7,8)}
    ax.annotate(f"t = {t}",v,xytext=offsets[t],textcoords="offset points",color=color)
u_s, u_t = vectors[1], vectors[2]
b = d["geometry"]["jump_500_100_factor"]
foot = b*u_s
ax.plot([u_t[0],foot[0]],[u_t[1],foot[1]],":",color=colors[1],lw=1.8)
ax.plot([0,foot[0]],[0,foot[1]],color=colors[0],lw=7,alpha=.36)
ax.scatter(*foot,color=colors[0],zorder=4)
ax.text(.07,-.16,"500 → 100：內積 = 0.573548\n0.7 × 0.573548 = 0.401483",fontsize=14)
ax.set(xlim=(-.03,1.17),ylim=(-.22,1.13),aspect="equal",
       xlabel=r"訊號係數 $\sqrt{\bar\alpha_t}$",ylabel=r"噪聲係數 $\sqrt{1-\bar\alpha_t}$",
       title="η = 0：每一跳乘上兩方向夾角的 cosine")
ax.grid(alpha=.15)
save(fig,"ddim-angle")

fig, ax = plt.subplots(figsize=(10,5.8), constrained_layout=True)
for eta,color in zip((0.,.5,1.),colors):
    rows = [r for r in d["ddim"] if r["eta"] == eta]
    x = [r["nfe"] for r in rows]
    ax.plot(x,[r["exact_variance"] for r in rows],"-",color=color,lw=2.3,label=f"η = {eta:g}，解析")
    ax.scatter(x,[r["sample_variance_ddof0"] for r in rows],marker="x",s=45,color=color)
ax.axhline(1,color="#42484a",ls="--",lw=1.5,label="目標變異數 = 1")
ax.set(xscale="log",xlim=(.85,1200),ylim=(-.02,1.09),xticks=[1,2,5,10,20,50,100,1000],
       xticklabels=["1","2","5","10","20","50","100","1000"],
       xlabel="模型呼叫次數；1000 → 0 等時間間隔",ylabel="最終變異數",
       title="相同 50,000 筆起始樣本，換步數與 η")
ax.text(2.3,.12,"×：實際樣本變異數\n線：逐步計算 B²V + σ²",fontsize=12)
ax.legend(loc="lower right")
ax.grid(alpha=.18)
save(fig,"ddim-variance")

fig, axes = plt.subplots(1,3,figsize=(12,4.8),sharey=True,constrained_layout=True)
line_colors = ["#176f77","#bb6234","#67509b","#438345","#bd6894"]
for ax,eta in zip(axes,(0.,.5,1.)):
    row = next(r for r in d["ddim"] if r["eta"]==eta and r["nfe"]==20)
    times = [p["t"] for p in row["path"]]
    values = np.array([p["first_x"] for p in row["path"]])
    for j in range(5):
        ax.plot(times,values[:,j],color=line_colors[j],lw=1.5)
    ax.set(xlim=(1000,0),xlabel="時間 t",title=f"η = {eta:g}",xticks=[1000,500,0])
    ax.grid(alpha=.15)
axes[0].set_ylabel("同一筆樣本的狀態 x")
fig.suptitle("20 次更新：三欄的同色曲線從相同 x₁₀₀₀ 出發",fontsize=18)
save(fig,"ddim-paired-paths")

small = d["small_schedule"]
vals = [small["fixed_beta_continuous_decoder"]["exact_variance"],
        small["fixed_beta_mean_last"]["exact_variance"],
        next(r["exact_variance"] for r in small["ddim"] if r["eta"]==1),
        next(r["exact_variance"] for r in small["ddim"] if r["eta"]==0),
        small["mean_only_variance"]]
labels = ["固定 β；含最後 decoder 抽樣","固定 β；最後取均值",
          "DDIM η=1；最後回傳 x̂₀","DDIM η=0；最後回傳 x̂₀","每步只取 DDPM 均值"]
fig,ax=plt.subplots(figsize=(10,5.4),constrained_layout=True)
ax.barh(np.arange(5),vals,color=["#176f77","#68a4a9","#67509b","#bb6234","#a1a5a8"],height=.65)
for i,v in enumerate(vals):
    ax.text(v+.015,i,f"{v:.6f}",va="center",fontsize=13)
ax.set(yticks=np.arange(5),yticklabels=labels,xlim=(0,1.16),xlabel="解析最終變異數",
       title="同一最佳預測器；β = (0.05, 0.1, 0.6)")
ax.invert_yaxis()
ax.grid(axis="x",alpha=.15)
save(fig,"ddim-decoder")

hist=m["training"]["history"]
steps=np.array([r["step"] for r in hist])
loss=np.array([r["loss"] for r in hist])
opt=m["training"]["population_optimum"]
fig,axes=plt.subplots(1,2,figsize=(11,4.8),constrained_layout=True)
axes[0].plot(steps,loss,color=colors[0],lw=2)
axes[0].axhline(opt,color=colors[1],ls="--",label=f"理論最小 {opt:.6f}")
axes[0].set(xscale="symlog",xlim=(0,2100),xticks=[0,10,100,2000],
            xticklabels=["0","10","100","2000"],xlabel="Adam 更新次數（symlog）",
            ylabel="加權 masked CE",title="180 參數 MLP 的實際訓練")
axes[0].legend()
axes[1].semilogy(steps,loss-opt,color=colors[2],lw=2)
axes[1].set(xlim=(0,2050),xlabel="Adam 更新次數",ylabel="loss − 理論最小值",
            title="接近最佳值後的小幅波動")
axes[1].yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:.0e}".replace("e+00", "").replace("e-0", "e-")))
axes[1].yaxis.set_minor_formatter(NullFormatter())
for ax in axes: ax.grid(alpha=.16)
fig.suptitle("00：0.7，11：0.3；六個 data × mask 組合",fontsize=18)
save(fig,"mask-training")

fig,axes=plt.subplots(1,2,figsize=(11,4.8),constrained_layout=True)
exact=m["finite_chain_exact"]
axes[0].plot([r["steps"] for r in exact],[r["valid_probability"] for r in exact],
             "o-",color=colors[0],label="精確條件分布：1 − 0.42/T")
sample_rows=[r for r in m["finite_chain_learned"] if "monte_carlo" in r]
axes[0].scatter([r["steps"] for r in sample_rows],
                [r["monte_carlo"]["probabilities"][0]+r["monte_carlo"]["probabilities"][3] for r in sample_rows],
                color=colors[1],marker="x",s=65,label="MLP，20,000 次實抽")
axes[0].set(xscale="log",xticks=[1,2,5,10,20,50],xticklabels=["1","2","5","10","20","50"],
            xlabel="平行揭露輪數 T",ylabel="有效答案率 P(00 或 11)",ylim=(.53,1.03),title="錯配隨輪數減少")
axes[0].legend(loc="lower right")
selected=[r for r in exact if r["steps"] in (1,2,5,20)]
bottom=np.zeros(4)
for j,(label,color) in enumerate(zip(("00","01","10","11"),("#176f77","#d58b57","#dcb795","#67509b"))):
    heights=np.array([r["clean_probabilities"][j] for r in selected])
    axes[1].bar(np.arange(4),heights,bottom=bottom,color=color,label=label)
    bottom+=heights
axes[1].set(xticks=np.arange(4),xticklabels=["1","2","5","20"],xlabel="輪數 T",
            ylabel="完整答案的機率",ylim=(0,1.1),title="目標比例：00 為 0.7，11 為 0.3")
axes[1].legend(ncol=4,loc="upper center",fontsize=10)
for ax in axes: ax.grid(axis="y",alpha=.14)
save(fig,"mask-reveal")

mat=np.array([[.7,0,0,.3]]+[r["probabilities"] for r in m["refill_exact"]])
fig,ax=plt.subplots(figsize=(9.3,4.8),constrained_layout=True)
im=ax.imshow(mat,cmap="YlGnBu",vmin=0,vmax=1,aspect="auto")
for i in range(4):
    for j in range(4):
        ax.text(j,i,f"{mat[i,j]:.2f}",ha="center",va="center",
                color="white" if mat[i,j]>.6 else "#222",fontsize=18)
ax.set(xticks=np.arange(4),xticklabels=["00","01","10","11"],
       yticks=np.arange(4),yticklabels=["資料分布","兩格獨立抽樣","固定留第一格，重填另一格","留信心較高的格，再重填"],
       title="重填規則改變 00 / 11 的比例")
fig.colorbar(im,ax=ax,label="機率",shrink=.85)
save(fig,"mask-refill")

fig,axes=plt.subplots(1,2,figsize=(11,5.1),constrained_layout=True)
xx=np.arange(4)
for j,(key,label,color) in enumerate([
    ("original","原始分布",colors[0]),("renormalized","top-p = 0.8",colors[1]),
    ("temperature_probabilities","temperature = 0.5",colors[2])]):
    axes[0].bar(xx+(j-1)*.24,c["nucleus"][key],width=.23,label=label,color=color)
axes[0].set(xticks=xx,xticklabels=["A","B","C","D"],ylim=(0,.9),ylabel="抽樣機率",
            title="文字抽樣：改變候選分布")
axes[0].legend(loc="upper right",fontsize=10)
vec=np.array(c["embedding"]["vectors"])
pred=np.array(c["embedding"]["prediction"])
for j,(v,label) in enumerate(zip(vec,("A","B","C"))):
    axes[1].plot([pred[0],v[0]],[pred[1],v[1]],"--",color="#999",lw=1)
    axes[1].scatter(*v,s=75,color=colors[0])
    axes[1].annotate(label, v, xytext=(6,6),textcoords="offset points",fontsize=14)
axes[1].scatter(*pred,s=95,color=colors[1],marker="x")
axes[1].annotate("預測 (1.2, 0.4)",pred,xytext=(-25,15),textcoords="offset points",fontsize=12)
axes[1].annotate("",xy=vec[1],xytext=pred,arrowprops={"arrowstyle":"->","color":colors[1],"lw":2.8})
axes[1].text(.02,1.15,"距離平方\nA：1.6\nB：0.8\nC：4.0",fontsize=12)
axes[1].set(xlim=(-.25,2.4),ylim=(-.3,2.35),aspect="equal",title="clamping：移到最近詞向量 B",
            xlabel="embedding 第 1 維",ylabel="第 2 維")
for ax in axes: ax.grid(alpha=.13)
save(fig,"token-choices")

(OUT/"figure-list.json").write_text(json.dumps(figures,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(figures,ensure_ascii=False,indent=2))
