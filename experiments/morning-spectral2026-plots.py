"""Figures for the actually computed spectral and SVD examples."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT=Path("assets/experiments/morning-spectral2026");OUT.mkdir(parents=True,exist_ok=True)
d=json.loads(Path("experiments/output/morning-spectral2026/mechanics-results.json").read_text(encoding="utf-8"))
plt.rcParams.update({"font.family":["DejaVu Sans","Microsoft JhengHei"],"font.size":16,
                     "axes.titlesize":19,"axes.labelsize":16,"legend.fontsize":14,
                     "figure.facecolor":"#fbfaf6","axes.facecolor":"#fbfaf6",
                     "savefig.facecolor":"#fbfaf6"})
blue="#21667d";green="#21765f";red="#a44848";gold="#ae6a13";purple="#79529a"
files=[]
def save(fig,name):
    fig.savefig(OUT/name,dpi=160,bbox_inches="tight")
    plt.close(fig);files.append(str(OUT/name).replace("\\","/"))
def plane(ax,lim):
    ax.axhline(0,color="#b5b0a6",lw=.8);ax.axvline(0,color="#b5b0a6",lw=.8)
    ax.set_aspect("equal");ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim);ax.grid(alpha=.18)
def arrow(ax,v,color,label=None):
    ax.annotate("",xy=v,xytext=(0,0),arrowprops={"arrowstyle":"->","lw":2.8,"color":color})
    if label:ax.text(v[0]*1.08,v[1]*1.08,label,color=color,fontsize=17,ha="center",va="center")

Q=np.array([[-1,2],[2,1]])/np.sqrt(5)
theta=np.linspace(0,np.pi,500)
R=6*np.cos(theta)**2+np.sin(theta)**2
fig,ax=plt.subplots(figsize=(8,5.6))
ax.plot(theta*180/np.pi,R,lw=3,color=blue)
for deg in [0,30,45,60,90,180]:
    value=6*np.cos(deg*np.pi/180)**2+np.sin(deg*np.pi/180)**2
    ax.scatter([deg],[value],color=gold,zorder=3,s=55)
    if deg not in [180]:
        ax.annotate(f"({deg}°, {value:g})",(deg,value),xytext=(8,10),textcoords="offset points",fontsize=14)
ax.set(xlabel="與最大特徵方向 q₁ 的夾角 θ",ylabel="單位方向的二次型值",
       title=r"$R(x)=6\cos^2\theta+\sin^2\theta$",xlim=(-8,190),ylim=(.6,6.6))
ax.grid(alpha=.25);fig.tight_layout();save(fig,"rayleigh-directions.png")

S=np.array(d["symmetric"]["square_root_numeric"]);W=np.array(d["symmetric"]["inverse_square_root_numeric"])
X=np.array(d["symmetric"]["X_rows"]);Y=np.array(d["symmetric"]["whitened_rows"])
tt=np.linspace(0,2*np.pi,500);circle=np.stack((np.cos(tt),np.sin(tt)))
source=np.sqrt(2)*S@circle;white=np.sqrt(2)*circle
fig,axes=plt.subplots(2,1,figsize=(7,11))
colors=[blue,blue,gold,gold]
for ax,curve,pts,title,lim in [(axes[0],source,X,"四筆樣本：共變異矩陣 C=A",3.8),
                               (axes[1],white,Y,"右乘 A⁻¹ᐟ²：共變異矩陣變成 I",2.0)]:
    ax.plot(curve[0],curve[1],lw=2.3,color=green)
    for i,p in enumerate(pts):
        ax.scatter(*p,color=colors[i],s=100,zorder=3)
        ax.text(p[0]+.09,p[1]+.09,f"{i+1}",fontsize=15)
    plane(ax,lim);ax.set_title(title,pad=12);ax.set_xlabel("第一個分量");ax.set_ylabel("第二個分量")
fig.tight_layout(h_pad=2.5);save(fig,"square-root-whitening.png")

rho=np.linspace(0,5,500)
fig,ax=plt.subplots(figsize=(8,5.8))
for lam,color in [(6,blue),(1,gold)]:
    vals=lam/(lam+rho);ax.plot(rho,vals,lw=3,color=color,label=f"λ={lam}：λ/(λ+ρ)")
    v=lam/(lam+1);ax.scatter([1],[v],color=color,s=70,zorder=3)
    ax.annotate("6/7" if lam==6 else "1/2",(1,v),xytext=(12,12 if lam==6 else -24),textcoords="offset points",color=color,fontsize=17)
ax.axvline(1,color="#999",ls="--",lw=1)
ax.set(xlabel="ridge 強度 ρ",ylabel="相對於未加 ridge 的解，方向座標保留比例",
       title="加上 ρI，低特徵值方向縮得更多",xlim=(0,5),ylim=(0,1.05))
ax.legend();ax.grid(alpha=.2);fig.tight_layout();save(fig,"ridge-directions.png")

gu=np.array(d["geometry"]["U"]);gv=np.array(d["geometry"]["V"]);gs=np.diag([4.,1.])
stages=[np.eye(2),gv.T,gs@gv.T,gu@gs@gv.T]
titles=["1  輸入空間 x","2  用 Vᵀ 換座標","3  沿座標縮放 4 與 1 倍","4  用 U 組回輸出空間"]
probes=[gv[:,0],gv[:,1],np.array([1.,0.])]
fig,axes=plt.subplots(2,2,figsize=(10,10))
for j,(ax,M,title) in enumerate(zip(axes.flat,stages,titles)):
    curve=M@circle;ax.plot(*curve,color=blue,lw=2.5)
    for p,color in zip(probes,[gold,purple,green]):arrow(ax,M@p,color)
    plane(ax,1.4 if j<2 else 4.8);ax.set_title(title,pad=12)
    ax.set_xlabel("第一個座標");ax.set_ylabel("第二個座標")
fig.suptitle("同一批方向經過三個矩陣；橘、紫為兩個奇異方向",fontsize=18,y=1.02)
fig.tight_layout(h_pad=2,w_pad=1.5);save(fig,"svd-three-maps.png")

AA=np.array([[2,2,0,0],[2,2,0,0],[0,0,2,0]],dtype=float)
A1=AA.copy();A1[2]=0
fig,axes=plt.subplots(3,1,figsize=(7,10))
for ax,M,title in zip(axes,[AA,A1,AA-A1],["原矩陣 A：σ = 4, 2","只留第一項 A₁：σ = 4","剩下 A−A₁：平方誤差 2² = 4"]):
    ax.imshow(M,vmin=0,vmax=2,cmap="Blues",aspect="equal")
    for i in range(3):
        for j in range(4):ax.text(j,i,f"{M[i,j]:g}",ha="center",va="center",color="white" if M[i,j]>1 else "#222",fontsize=24)
    ax.set_xticks(range(4),["1","2","3","4"]);ax.set_yticks(range(3),["1","2","3"])
    ax.set_xlabel("column");ax.set_ylabel("row");ax.set_title(title,pad=12)
fig.tight_layout(h_pad=2.0);save(fig,"svd-rectangular-components.png")

fig,ax=plt.subplots(figsize=(7,7))
ax.plot([0,2.7],[0,2.7],color=blue,lw=2.5,label="column space 的切面：b₁=b₂")
b=np.array([1.,2.]);proj=np.array([1.5,1.5])
ax.scatter(*b,color=gold,s=110,zorder=4);ax.scatter(*proj,color=green,s=110,zorder=4)
ax.annotate("",xy=b,xytext=proj,arrowprops={"arrowstyle":"->","lw":3,"color":red})
ax.text(.25,2.16,"目標 (1, 2, 3)",color=gold,fontsize=17)
ax.text(1.58,1.24,"可到達 (1.5, 1.5, 3)",color=green,fontsize=16)
ax.text(.33,1.38,"殘差 (−0.5, 0.5, 0)",color=red,fontsize=15)
ax.set(xlim=(0,3.1),ylim=(0,2.65),xlabel="輸出第一個分量 b₁",ylabel="輸出第二個分量 b₂",
       title="第三個分量固定為 3，前兩個分量取平均")
ax.set_aspect("equal");ax.grid(alpha=.2);ax.legend(loc="lower right",fontsize=13)
fig.tight_layout();save(fig,"svd-least-squares.png")

im=np.load("experiments/output/morning-spectral2026/synthetic-array.npy")
parts=np.load("experiments/output/morning-spectral2026/synthetic-svd.npz")
iu,isv,ivt=parts["U"],parts["s"],parts["Vt"]
rows={r["rank"]:r for r in d["image"]["rows"]}
fig,axes=plt.subplots(3,2,figsize=(10,10.8))
for ax,k in zip(axes.flat,[None,1,2,8,24,48]):
    shown=im if k is None else (iu[:,:k]*isv[:k])@ivt[:k]
    ax.imshow(np.clip(shown,0,1),cmap="gray",vmin=0,vmax=1)
    if k is None:title="原始 96×144 矩陣"
    else:title=f"rank {k}｜能量 {rows[k]['energy_fraction']*100:.2f}%\nSSE = {rows[k]['sse']:.3f}"
    ax.set_title(title,fontsize=20,pad=10);ax.axis("off")
fig.tight_layout(h_pad=2,w_pad=1);save(fig,"svd-image-reconstruction.png")
plt.imsave(OUT/"synthetic-input.png",im,cmap="gray",vmin=0,vmax=1)

fig,axes=plt.subplots(2,1,figsize=(8,9))
axes[0].semilogy(np.arange(1,65),isv[:64],lw=2.5,color=blue)
axes[0].set(xlabel="奇異值索引 i",ylabel="σᵢ（對數刻度）",title="前 64 個奇異值：看需要保留多少方向")
ks=np.arange(1,65)
tail=np.array([np.sum(isv[k:]**2) for k in ks])
axes[1].semilogy(ks,tail,color=green,lw=2.5,label="尾端奇異值平方和")
selected=[1,2,4,8,16,24,48]
axes[1].scatter(selected,[rows[k]["sse"] for k in selected],s=58,color=gold,label="逐格相減算出的 SSE",zorder=3)
axes[1].set(xlabel="保留 rank k",ylabel="平方誤差（對數刻度）",title="兩種誤差算法落在同一條曲線")
for ax in axes:ax.grid(alpha=.25)
axes[1].legend();fig.tight_layout(h_pad=2.5);save(fig,"svd-spectrum-error.png")

Path("sources/notes/morning-spectral2026-plot-list-20261111.json").write_text(json.dumps({"figures":files,"data":"experiments/output/morning-spectral2026/mechanics-results.json","image_error_convention":d["image"]["error_convention"]},ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"figures":files},ensure_ascii=False),flush=True)
