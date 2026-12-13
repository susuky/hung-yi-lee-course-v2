r"""讀取已算出的結果，畫出行列式與正交投影講義的八張圖。
.qa\torch-env\Scripts\python.exe experiments\morning_mathgeometry2026_plots.py
"""
from pathlib import Path
from io import BytesIO
import json
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Polygon, FancyArrowPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image

root = Path("experiments/output/morning-mathgeometry2026")
data = json.loads((root/"results.json").read_text(encoding="utf-8"))
assets = Path("assets/experiments/morning-mathgeometry2026")
assets.mkdir(parents=True, exist_ok=True)
font_manager.fontManager.addfont("C:/Windows/Fonts/msjh.ttc")
font_name = font_manager.FontProperties(fname="C:/Windows/Fonts/msjh.ttc").get_name()
plt.rcParams.update({
    "font.family": [font_name, "DejaVu Sans"], "font.size": 13, "axes.titlesize": 16,
    "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "mathtext.fontset": "dejavusans", "axes.unicode_minus": False,
    "figure.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
})
blue, teal, orange, ink, gray = "#3478BD", "#14846E", "#D26935", "#203447", "#718096"
records = []
def arr(x):
    return np.array([[float(sp.sympify(v)) for v in row] for row in x])
def vec(x):
    return arr(x).ravel()
def save(fig, name, source_keys):
    b = BytesIO()
    fig.savefig(b, format="png", dpi=160, bbox_inches="tight", facecolor="white")
    b.seek(0)
    im = Image.open(b).convert("RGB")
    path = assets/(name+".webp")
    im.save(path, quality=95)
    records.append({"path": str(path).replace("\\","/"), "size": list(im.size), "source_keys": source_keys})
    plt.close(fig)
def arrow(ax, start, end, color, width=2.2, style="-"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=17,
        linewidth=width, color=color, linestyle=style, zorder=5))
def clean(ax, xlim, ylim):
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal", adjustable="box")
    ax.axhline(0,color="#BBC7D1",lw=.8); ax.axvline(0,color="#BBC7D1",lw=.8)
    ax.grid(alpha=.17)
def line3(ax, a, b, color, **kwargs):
    a=np.asarray(a);b=np.asarray(b)
    ax.plot([a[0],b[0]],[a[1],b[1]],[a[2],b[2]],color=color,**kwargs)

# 1. 相同座標尺度比較正向、反向、剪切與壓成一直線。
u = vec(data["signed_area"]["u"]); v = vec(data["signed_area"]["v"])
fig, axs = plt.subplots(2,2,figsize=(9.2,8.6),layout="constrained")
cases = [
    (u,v,"原來的兩條邊","det = +5"),
    (v,u,"交換兩條邊","det = −5"),
    (u,v+u,"第二條邊加上第一條邊","det = +5"),
    (u,2*u,"第二條邊改成第一條邊的兩倍","det = 0"),
]
for k,(ax,(a,b,title,det_text)) in enumerate(zip(axs.flat,cases)):
    vertices = np.array([[0,0],a,a+b,b])
    ax.add_patch(Polygon(vertices,closed=True,facecolor=blue if k!=1 else orange,alpha=.15,edgecolor="none"))
    ax.plot(*np.vstack([vertices,vertices[0]]).T,color=blue if k!=1 else orange,lw=1.5)
    arrow(ax,[0,0],a,teal); arrow(ax,[0,0],b,orange)
    ax.annotate("第一條邊",a,xytext=(4,-19),textcoords="offset points",color=teal,fontsize=12)
    ax.annotate("第二條邊",b,xytext=(5,8),textcoords="offset points",color=orange,fontsize=12)
    if k==0:
        foot=a*np.dot(a,b)/np.dot(a,a)
        ax.plot([foot[0],b[0]],[foot[1],b[1]],"--",color=ink,lw=1.7)
        ax.text(.35,1.95,r"高 $\sqrt{5}$",color=ink,fontsize=12)
    clean(ax,(-.5,6.7),(-.5,5.9))
    ax.set_title(title,pad=11)
    ax.text(.98,.04,det_text,transform=ax.transAxes,ha="right",fontsize=15,fontweight="bold",color=ink)
    ax.set_xlabel("x");ax.set_ylabel("y")
save(fig,"signed-area",["signed_area"])

# 2. 同一個三階例子的每一步，不省略交換造成的符號。
initial = data["permutation_three"]["matrix"]
swapped = data["lu"]["PA"]
middle = [["1","1","0"],["0","2","1"],["0","1","4"]]
upper = data["lu"]["U"]
fig,axs=plt.subplots(2,2,figsize=(9.0,7.6),layout="constrained")
states=[
    ("1　原矩陣 M",initial,"det = −7",None),
    ("2　交換 R₁ 與 R₂",swapped,"det = +7",[0,1]),
    ("3　R₃ ← R₃ − 2R₁",middle,"det = +7",[2]),
    ("4　R₃ ← R₃ − ½R₂",upper,"det = +7",[2]),
]
for ax,(title,matrix,label,changed) in zip(axs.flat,states):
    ax.axis("off");ax.set_title(title,loc="left",pad=4)
    table=ax.table(cellText=matrix,cellLoc="center",bbox=[.12,.23,.76,.62])
    table.auto_set_font_size(False);table.set_fontsize(24)
    for (i,j),cell in table.get_celld().items():
        cell.set_edgecolor("#D4DDE5");cell.set_linewidth(.8)
        cell.set_facecolor("#E7F3EF" if changed and i in changed else "#F5F8FA")
    ax.text(.5,.09,label,transform=ax.transAxes,ha="center",fontsize=18,color=ink,fontweight="bold")
fig.suptitle("先記交換的負號，再乘最後的對角線",fontsize=19)
save(fig,"elimination-states",["permutation_three","lu"])

# 3. 3D的兩條邊與平面內正交座標，面積都為sqrt(6)。
g=data["gram_area"]; c=arr(g["C"]);u=c[:,0];v=c[:,1]
fig=plt.figure(figsize=(9.7,5.0),layout="constrained")
ax=fig.add_subplot(121,projection="3d")
vertices=np.array([np.zeros(3),u,u+v,v])
ax.add_collection3d(Poly3DCollection([vertices],facecolor=blue,alpha=.18,edgecolor=blue,linewidth=1.5))
line3(ax,np.zeros(3),u,teal,lw=3);line3(ax,np.zeros(3),v,orange,lw=3)
line3(ax,-u,v,ink,lw=1.7,ls="--")
ax.scatter(*u,c=teal,s=28);ax.scatter(*v,c=orange,s=28)
ax.text(*u," u",color=teal,fontsize=14);ax.text(*v," v",color=orange,fontsize=14)
ax.set(xlim=(-2.5,1.7),ylim=(-1.5,2),zlim=(-.3,1.5),xlabel="x",ylabel="y",zlabel="z")
ax.view_init(elev=24,azim=-61);ax.set_title("原來的三維座標",pad=12)
ax.text2D(.87,.83,"z",transform=ax.transAxes,fontsize=12)
ax=fig.add_subplot(122)
a=np.array([np.sqrt(2),0]);b=np.array([-np.sqrt(2),np.sqrt(3)])
vertices=np.array([[0,0],a,a+b,b])
ax.add_patch(Polygon(vertices,closed=True,facecolor=blue,alpha=.15,edgecolor=blue,lw=1.7))
arrow(ax,[0,0],a,teal);arrow(ax,[0,0],b,orange)
ax.plot([-np.sqrt(2),-np.sqrt(2)],[0,np.sqrt(3)],"--",color=ink,lw=1.7)
ax.plot([-np.sqrt(2),0],[0,0],":",color=gray)
ax.text(-1.7,.83,r"高 $\sqrt{3}$",rotation=90,ha="center",va="center")
ax.text(.65,-.32,r"底 $\sqrt{2}$",ha="center")
ax.text(-.38,.85,r"面積 $\sqrt{6}$",ha="center",fontsize=16,color=ink)
ax.text(-1.47,1.9,r"$v=(-\sqrt{2},\sqrt{3})$",fontsize=12)
clean(ax,(-2.05,1.85),(-.6,2.2))
ax.set_title("改用平面內的正交座標",pad=12)
ax.set_xlabel("沿第一條邊");ax.set_ylabel("平面內的垂直方向")
save(fig,"gram-area",["gram_area"])

# 4. 同一個目標子空間，兩種投射方向。
fig,ax=plt.subplots(figsize=(7.0,5.2),layout="constrained")
ax.axhline(0,color=ink,lw=2.2,label="目標：x 軸")
arrow(ax,[0,1],[0,0],teal,style="--")
arrow(ax,[0,1],[1,0],orange,style="--")
ax.scatter([0,0,1],[1,0,0],c=[ink,teal,orange],s=[65,65,65],zorder=7)
ax.text(.04,1.08,"v = (0, 1)",color=ink,fontsize=15)
ax.text(-.08,-.14,"Pv = (0, 0)",ha="right",color=teal,fontsize=14)
ax.text(1.04,-.14,"Ev = (1, 0)",ha="left",color=orange,fontsize=14)
ax.text(-.16,.5,"距離 1",ha="right",color=teal,fontsize=15)
ax.text(.64,.6,r"距離 $\sqrt{2}$",color=orange,fontsize=15)
ax.text(.68,1.15,"E² = E；P² = P",fontsize=13,color=ink)
ax.set(xlim=(-.6,1.7),ylim=(-.3,1.4),xlabel="x",ylabel="y")
ax.set_aspect("equal");ax.grid(alpha=.15);ax.set_title("落點與殘差方向一起看",pad=12)
save(fig,"orthogonal-oblique",["oblique"])

# 5. 同一個法向量，平面從d=0平移到d=3。
n=np.array([1.,-1.,2.]);v=np.array([1.,3.,4.])
fig=plt.figure(figsize=(10.0,5.1),layout="constrained")
xx,yy=np.meshgrid(np.linspace(-1,2.3,9),np.linspace(1,5,9))
for i,(d,title,w,dist) in enumerate([
    (0,"x − y + 2z = 0",vec(data["qr_basis"]["projected"]),"距離平方 = 6"),
    (3,"x − y + 2z = 3",vec(data["affine_plane"]["projected"]),"距離平方 = 3/2")
]):
    ax=fig.add_subplot(1,2,i+1,projection="3d")
    zz=(d-xx+yy)/2
    ax.plot_surface(xx,yy,zz,color=blue,alpha=.23,edgecolor="none",shade=False)
    line3(ax,w,v,orange,lw=3,ls="--")
    ax.scatter(*v,c=ink,s=45,depthshade=False);ax.scatter(*w,c=teal,s=45,depthshade=False)
    ax.text(v[0]+.08,v[1],v[2]+.13,"v = (1,3,4)",fontsize=11,color=ink)
    label="w = (0,4,2)" if d==0 else "w = (½,3½,3)"
    ax.text2D(.02,.86,label,transform=ax.transAxes,fontsize=11,color=teal)
    ax.set(xlim=(-1,2.5),ylim=(1,5),zlim=(0,4.8),xlabel="x",ylabel="y",zlabel="z")
    ax.set_title(title+"\n"+dist,pad=8)
    ax.view_init(elev=24,azim=-61)
save(fig,"affine-plane",["qr_basis","affine_plane"])

# 6. 左圖的三個垂直誤差，在右圖合成一條正交殘差。
reg=data["centered_regression"];x=vec(reg["x"]);y=vec(reg["y"]);pred=vec(reg["predictions"])
fig=plt.figure(figsize=(10.0,5.1),layout="constrained")
ax=fig.add_subplot(121)
xx=np.linspace(-.2,2.2,100);ax.plot(xx,7/6+xx/2,color=teal,lw=2,label="擬合直線")
ax.scatter(x,y,c=ink,s=50,zorder=5,label="觀察值")
for i in range(3):
    ax.plot([x[i],x[i]],[pred[i],y[i]],color=orange,lw=3)
    ax.scatter(x[i],pred[i],c=teal,s=32,zorder=6)
labels=[r"$r_1=-1/6$",r"$r_2=1/3$",r"$r_3=-1/6$"]
positions=[(.06,.98),(.80,2.08),(1.43,2.25)]
for label,pos in zip(labels,positions):ax.text(*pos,label,color=orange,fontsize=13)
ax.set(xlim=(-.25,2.3),ylim=(.8,2.45),xlabel="輸入 x",ylabel="目標 y")
ax.grid(alpha=.15);ax.legend(loc="upper left",fontsize=11);ax.set_title("散點圖：固定 x，量 y 的差")
ax=fig.add_subplot(122,projection="3d")
a0,a1=np.meshgrid(np.linspace(.85,1.4,9),np.linspace(.2,.8,9))
z1=a0;z2=a0+a1;z3=a0+2*a1
ax.plot_surface(z1,z2,z3,color=blue,alpha=.23,edgecolor="none",shade=False)
line3(ax,pred,y,orange,lw=3)
ax.scatter(*y,c=ink,s=55,depthshade=False);ax.scatter(*pred,c=teal,s=55,depthshade=False)
ax.text(y[0]-.03,y[1]+.03,y[2]+.08,"y = (1,2,2)",fontsize=11,color=ink)
ax.text(pred[0]+.02,pred[1]-.15,pred[2]-.08,"ŷ = (7/6,5/3,13/6)",fontsize=10,color=teal)
ax.set(xlabel="第 1 筆預測",ylabel="第 2 筆預測",zlabel="第 3 筆預測")
ax.set(xlim=(.8,1.45),ylim=(1.05,2.25),zlim=(1.3,3.05))
ax.view_init(elev=23,azim=-62)
ax.set_title("資料空間：三個差組成 r\n平面 = Col([1, x])")
save(fig,"regression-two-spaces",["centered_regression"])

# 7. 同一批資料，第三筆改成四倍權重。
wreg=data["weighted_regression"];wpred=vec(wreg["predictions"])
fig,axs=plt.subplots(1,2,figsize=(10.0,4.8),layout="constrained")
ax=axs[0]
xx=np.linspace(-.2,2.2,100)
ax.plot(xx,7/6+xx/2,color=teal,lw=2,label="等權重")
ax.plot(xx,25/21+3*xx/7,color=orange,lw=2,label="第三筆權重 4")
ax.scatter(x,y,c=ink,s=48,zorder=5)
ax.scatter([2],[2],facecolors="none",edgecolors=orange,s=270,linewidth=1.6,zorder=6)
ax.text(1.65,1.85,"權重 4",color=orange,fontsize=12)
ax.set(xlim=(-.2,2.25),ylim=(.9,2.45),xlabel="x",ylabel="y")
ax.grid(alpha=.15);ax.legend(loc="upper left",fontsize=11);ax.set_title("直線往第三筆靠近")
ax=axs[1];idx=np.arange(3);width=.34
r=vec(reg["residuals"]);wr=vec(wreg["residuals"])
ax.bar(idx-width/2,r,width,color=teal,label="等權重的殘差")
ax.bar(idx+width/2,wr,width,color=orange,label="加權後的殘差")
ax.axhline(0,color=gray,lw=.8)
ax.set_xticks(idx,["第 1 筆","第 2 筆","第 3 筆"])
ax.set_ylim(-.27,.48);ax.set_ylabel("y − ŷ")
for i,(v1,v2) in enumerate(zip(r,wr)):
    ax.text(i-width/2,v1+(.015 if v1>0 else -.015),["−1/6","1/3","−1/6"][i],
        ha="center",va="bottom" if v1>0 else "top",fontsize=11,color=teal)
    ax.text(i+width/2,v2+(.015 if v2>0 else -.015),["−4/21","8/21","−1/21"][i],
        ha="center",va="bottom" if v2>0 else "top",fontsize=11,color=orange)
ax.set_title("加權目標改了，三個殘差一起移動")
save(fig,"weighted-regression",["centered_regression","weighted_regression"])

# 8. 在常數欄與中心化欄形成的正交座標中，展示中心化的方向變化。
fig,axs=plt.subplots(1,2,figsize=(9.5,5.2),layout="constrained")
for i,ax in enumerate(axs):
    a=np.array([np.sqrt(3),0.])
    b=np.array([np.sqrt(3),np.sqrt(2)]) if i==0 else np.array([0.,np.sqrt(2)])
    arrow(ax,[0,0],a,teal);arrow(ax,[0,0],b,orange)
    ax.text(1.76,-.1,"常數欄 1",color=teal,fontsize=13,va="top")
    ax.text(b[0]+.05,b[1]+.07,"x 欄" if i==0 else "中心化 x 欄",color=orange,fontsize=13)
    if i==0:
        ax.plot([b[0],b[0]],[0,b[1]],"--",color=gray,lw=1.4)
        gram_text="Gram = [[3, 3], [3, 5]]\n條件數 ≈ 8.55"
    else:
        ax.plot([0,.15,.15],[.15,.15,0],color=gray,lw=1.4)
        gram_text="Gram = [[3, 0], [0, 2]]\n條件數 = 1.5"
    ax.text(.02,.03,gram_text,transform=ax.transAxes,fontsize=13,color=ink,
        bbox={"facecolor":"white","edgecolor":"#DCE4EA","pad":8})
    clean(ax,(-.25,2.7),(-.6,2.1))
    ax.set_title("原來的設計矩陣" if i==0 else "x 減去平均後",pad=10)
    ax.set_xlabel("沿常數欄的單位方向")
    ax.set_ylabel("沿中心化 x 的單位方向")
save(fig,"centered-columns",["centered_regression"])

target=Path("sources/notes/morning-mathgeometry2026-plot-list-20261111.json")
target.write_text(json.dumps({"generated_by":"experiments/morning_mathgeometry2026_plots.py",
    "results":"experiments/output/morning-mathgeometry2026/results.json","figures":records},
    ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(records,ensure_ascii=False,indent=2))
