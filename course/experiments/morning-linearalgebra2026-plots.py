"""Create exact-example diagrams from mechanics-results.json.
Run: .venv/Scripts/python.exe experiments/morning-linearalgebra2026-plots.py
"""
from pathlib import Path
from fractions import Fraction
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Polygon

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"assets/experiments/morning-linearalgebra2026"
OUT.mkdir(parents=True,exist_ok=True)
data=json.loads((ROOT/"experiments/output/morning-linearalgebra2026/mechanics-results.json").read_text(encoding="utf-8"))
font_manager.fontManager.addfont("C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({
 "font.family":["DejaVu Sans",font_manager.FontProperties(fname="C:/Windows/Fonts/msjh.ttc").get_name()],
 "font.size":13,"axes.unicode_minus":False,
 "figure.facecolor":"#f8fafc","axes.facecolor":"#f8fafc","savefig.facecolor":"#f8fafc",
 "axes.spines.top":False,"axes.spines.right":False,
 "axes.edgecolor":"#b8c4cf","text.color":"#173247",
 "axes.labelcolor":"#173247","xtick.color":"#435968","ytick.color":"#435968"})
BLUE="#246f9a";TEAL="#258472";ORANGE="#d5703d";RED="#b84451";GREY="#8c9ca9"
created=[]
def arr(x):
 return np.array([[float(Fraction(v)) for v in row] for row in x])
def vec(x):
 return arr(x).ravel()
def save(fig,name):
 path=OUT/(name+".png")
 fig.savefig(path,dpi=150,bbox_inches="tight",pad_inches=.22)
 plt.close(fig);created.append(path.relative_to(ROOT).as_posix())
def axes(ax,lim):
 ax.axhline(0,color=GREY,lw=.9);ax.axvline(0,color=GREY,lw=.9)
 ax.set(xlim=lim,ylim=lim,xlabel="x",ylabel="y",aspect="equal")
 ax.grid(alpha=.17)
def arrow(ax,v,c,label=None,offset=(5,5),origin=(0,0)):
 v=np.array(v);origin=np.array(origin)
 ax.annotate("",origin+v,origin,arrowprops={"arrowstyle":"-|>","color":c,"lw":2.5,"mutation_scale":15})
 if label:
  ax.annotate(label,origin+v,xytext=offset,textcoords="offset points",color=c,fontsize=12,
              bbox={"facecolor":"#f8fafc","edgecolor":"none","alpha":.85,"pad":1})

# The same input vectors before and after A. Axes use the same physical scale.
A=arr(data["matrices"]["A"]["matrix"])
fig,axs=plt.subplots(1,2,figsize=(11.2,5.3),layout="constrained")
inputs=[(np.array([1.,1.]),TEAL,"v₁ = (1, 1)"),
        (np.array([1.,-1.]),ORANGE,"v₂ = (1, −1)"),
        (np.array([1.,0.]),BLUE,"u = (1, 0)")]
for ax in axs:axes(ax,(-1.6,3.7))
axs[0].set_title("輸入：三個向量",pad=14)
axs[1].set_title("乘上 A = [[2, 1], [1, 2]]",pad=14)
for v,c,label in inputs:arrow(axs[0],v,c,label,offset=(6,7 if v[1]>=0 else -14))
for v,c,label in inputs:
 w=A@v
 name=("Av₁ = (3, 3)" if c==TEAL else "Av₂ = (1, −1)" if c==ORANGE else "Au = (2, 1)")
 arrow(axs[1],w,c,name,offset=(6,5 if w[1]>=0 else -14))
axs[1].plot([-1.5,3.5],[-1.5,3.5],ls="--",color=TEAL,alpha=.4)
axs[1].plot([-1.5,1.5],[1.5,-1.5],ls="--",color=ORANGE,alpha=.4)
save(fig,"eigen-directions")

# E_3 for B3 is an entire plane, with two independent basis directions.
fig=plt.figure(figsize=(8.5,6.5),layout="constrained")
ax=fig.add_subplot(111,projection="3d")
s,u=np.meshgrid(np.linspace(-1.7,1.7,9),np.linspace(-1.4,1.4,9))
ax.plot_surface(s,u,u,color=TEAL,alpha=.16,edgecolor=TEAL,linewidth=.35)
basis=[(np.array([1,0,0]),BLUE,"(1, 0, 0)"),(np.array([0,1,1]),ORANGE,"(0, 1, 1)")]
for v,c,label in basis:
 ax.quiver(0,0,0,*v,color=c,linewidth=3,arrow_length_ratio=.16)
 ax.text(*(v*1.15),label,color=c,fontsize=12)
samples=[(1,.5,.5),(-1,1,1),(.5,-1,-1)]
B3=arr(data["matrices"]["B3"]["matrix"])
for v in samples:
 v=np.array(v);assert np.allclose(B3@v,3*v)
 ax.scatter(*v,color=TEAL,s=40)
ax.set(xlim=(-1.8,1.8),ylim=(-1.6,1.6),zlim=(-1.6,1.6),
       xlabel="x₁",ylabel="x₂",zlabel="x₃")
ax.set_title("E₃ = {(s, t, t)}：平面裡每個非零向量都乘 3",pad=18,fontsize=14)
ax.view_init(elev=22,azim=-48);ax.set_box_aspect((1,1,1))
save(fig,"eigenspace-plane")

# Identity and a shear have the same characteristic polynomial but different eigenspaces.
fig,axs=plt.subplots(1,2,figsize=(11,5.2),layout="constrained")
square=np.array([[0,0],[1,0],[1,1],[0,1]])
J=arr(data["matrices"]["J"]["matrix"])
for ax,mat,title in [(axs[0],np.eye(2),"I：兩個獨立方向，dim E₁ = 2"),
                     (axs[1],J,"J：只剩水平線，dim E₁ = 1")]:
 axes(ax,(-.5,2.5))
 ax.add_patch(Polygon(square,closed=True,fill=False,ls="--",lw=2,edgecolor=GREY))
 ax.add_patch(Polygon(square@mat.T,closed=True,facecolor=TEAL,alpha=.13,edgecolor=TEAL,lw=2))
 arrow(ax,mat@np.array([1.,0.]),BLUE,("Ie₁ = (1, 0)" if title.startswith("I") else "Je₁ = (1, 0)"),(5,-17))
 if title.startswith("I"):
  arrow(ax,mat@np.array([0.,1.]),ORANGE,"Ie₂ = (0, 1)",(5,10))
  ax.text(.05,2.05,"每個方向都保持原樣",color=TEAL,fontsize=12)
 else:
  arrow(ax,np.array([0.,1.]),GREY,"e₂",(5,-15))
  arrow(ax,mat@np.array([0.,1.]),ORANGE,"Je₂ = (1, 1)",(7,7))
  ax.plot([-.4,2.4],[0,0],color=BLUE,alpha=.3,lw=5)
 ax.set_title(title,fontsize=14,pad=16)
fig.suptitle("兩者的特徵多項式都是 (t − 1)²",fontsize=16)
save(fig,"same-polynomial")

# Decompose the nonsymmetric B's input and output in an oblique eigenbasis.
b=data["oblique"];P=arr(b["P"]);D=arr(b["D"])
coords=vec(b["coordinates"]);scaled=vec(b["scaled_coordinates"])
fig,axs=plt.subplots(1,2,figsize=(11.5,5.5),layout="constrained")
for ax,co,title,limit in [(axs[0],coords,"輸入：x = P c = (1, 0)",(-1.1,1.6)),
                         (axs[1],scaled,"輸出：Bx = P D c = (−4, 3)",(-5.1,4.4))]:
 axes(ax,limit)
 u=P[:,0]*co[0];v=P[:,1]*co[1];total=u+v
 arrow(ax,u,TEAL,"第一方向",(6,-18))
 arrow(ax,v,ORANGE,"第二方向",(6,7))
 ax.plot([u[0],total[0]],[u[1],total[1]],"--",color=ORANGE,lw=1.8)
 ax.plot([v[0],total[0]],[v[1],total[1]],"--",color=TEAL,lw=1.8)
 arrow(ax,total,BLUE,"相加後",(6,8))
 ax.set_title(title,fontsize=14,pad=15)
axs[0].text(.02,.98,"c = (−3/8, −1/8)",transform=axs[0].transAxes,va="top",fontsize=12)
axs[1].text(.02,.98,"Dc = (9/8, −5/8)",transform=axs[1].transAxes,va="top",fontsize=12)
save(fig,"oblique-coordinates")

# Distinct eigenvalues select a limiting direction; shear produces linear drift.
fig,axs=plt.subplots(1,2,figsize=(11.5,5.3),layout="constrained")
states=np.array([vec(data["two_axis"]["states"][str(k)]) for k in range(6)])
normed=states/np.linalg.norm(states,axis=1)[:,None]
ax=axs[0];axes(ax,(-.12,1.16))
theta=np.linspace(0,np.pi/2,100);ax.plot(np.cos(theta),np.sin(theta),color=GREY,ls="--",alpha=.5)
ax.plot(normed[:,0],normed[:,1],"o-",color=TEAL,lw=2)
for k,offset in [(0,(-45,9)),(1,(8,-3)),(2,(10,-9)),(5,(-70,15))]:
 ax.annotate(f"m = {k}",normed[k],xytext=offset,textcoords="offset points",fontsize=12,color=TEAL)
ax.scatter([1/np.sqrt(2)],[1/np.sqrt(2)],marker="*",s=170,color=ORANGE,zorder=5)
ax.set_title("Aᵐe₁ 的方向靠近 (1, 1)\n每點先除以自己的長度",fontsize=14,pad=12)
ax=axs[1];axes(ax,(-.5,5.8))
jstates=np.array([vec(data["jordan_powers"][str(k)]["e2"]) for k in [0,1,2,3,5]])
ax.plot(jstates[:,0],jstates[:,1],"o-",color=BLUE,lw=2)
for k,xy in zip([0,1,2,3,5],jstates):
 ax.annotate(str(k),xy,xytext=(-4,10),textcoords="offset points",fontsize=12,color=BLUE)
ax.set_title("Jᵐe₂ = (m, 1)\n每一步都向右移 1",fontsize=14,pad=12)
ax.text(.04,.92,"所有特徵值都是 1",transform=ax.transAxes,fontsize=12)
save(fig,"matrix-powers")

fig,axs=plt.subplots(1,2,figsize=(12.2,5.4),layout="constrained")
records=data["markov"]["trajectories"];colors=[BLUE,ORANGE,TEAL,RED]
for start,c in zip([0,.25,.5,1],colors):
 rows=[r for r in records if r["start_study"]==start]
 axs[0].plot([r["step"] for r in rows],[r["study"] for r in rows],color=c,lw=2,
             label=f"起始讀書機率 {start:g}")
axs[0].axhline(1/6,color=GREY,ls="--",lw=1.5)
axs[0].text(31,.205,"極限 1/6",color=GREY,fontsize=12)
axs[0].set(xlabel="更新步數 m",ylabel="讀書機率",ylim=(-.02,1.04),xlim=(0,50))
axs[0].set_title("不同起點，偏差每步乘 0.82",fontsize=14,pad=12)
axs[0].legend(fontsize=10,frameon=False,loc="upper right")
steps=np.arange(51);error=5/6*.82**steps
axs[1].semilogy(steps,error,color=RED,lw=2.5)
for eps,k,col in [(.01,23,BLUE),(.001,34,TEAL)]:
 axs[1].axhline(eps,color=col,ls="--",lw=1.1)
 axs[1].plot(k,error[k],"o",color=col)
 axs[1].annotate(f"第 {k} 步 ≤ {eps:g}",(k,error[k]),xytext=(9,10),textcoords="offset points",fontsize=12,color=col)
axs[1].set(xlabel="更新步數 m",ylabel="與 1/6 的絕對差（對數刻度）",xlim=(0,50))
axs[1].set_title("從一定在讀書開始：誤差 = (5/6) 0.82ᵐ",fontsize=14,pad=12)
for ax in axs:ax.grid(alpha=.17)
save(fig,"markov-convergence")

# Reflection: its parallel component stays, perpendicular component reverses.
R=data["reflection"];rp=arr(R["P"]);rc=vec(R["coordinates"])
u=rp[:,0]*rc[0];v=rp[:,1]*rc[1]
fig,ax=plt.subplots(figsize=(8,6.2),layout="constrained");axes(ax,(-1.5,3))
xx=np.linspace(-1.4,2.8,2);ax.plot(xx,xx/2,color=GREY,lw=2,label="鏡面 y = x / 2")
arrow(ax,vec(R["x"]),BLUE,"原向量 (1, 2)",(7,10))
arrow(ax,vec(R["output"]),ORANGE,"鏡射後 (11/5, −2/5)",(-135,-22))
arrow(ax,u,TEAL,"平行分量 (8/5, 4/5)",(7,8))
ax.annotate("",u+v,u,arrowprops={"arrowstyle":"-|>","color":BLUE,"lw":2,"ls":"--"})
ax.annotate("",u-v,u,arrowprops={"arrowstyle":"-|>","color":ORANGE,"lw":2,"ls":"--"})
ax.plot([u[0]+v[0],u[0]-v[0]],[u[1]+v[1],u[1]-v[1]],color=GREY,ls=":",lw=1)
ax.set_title("平行方向乘 1，垂直方向乘 −1",fontsize=15,pad=16)
ax.legend(loc="upper left",frameon=False,fontsize=12)
save(fig,"reflection")

(ROOT/"sources/notes/morning-linearalgebra2026-plot-list-20261111.json").write_text(
 json.dumps({"figures":created,"data":"experiments/output/morning-linearalgebra2026/mechanics-results.json"},
            ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"figures":created},ensure_ascii=False))
