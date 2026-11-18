"""Figures from the exact Subspace2016 result files; no new algebra or fitting."""
from pathlib import Path
from fractions import Fraction as F
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

OUT=Path("experiments/output/subspace2016")
DEST=Path("assets/diagrams/subspace-2016")
BASE="20261116-thirtyninth-subspace2016"
D=json.loads((OUT/"results.json").read_text(encoding="utf-8"))
Z=np.load(OUT/"arrays.npz")
plt.rcParams.update({"font.size":12,"axes.titlesize":14,"axes.labelsize":12,"figure.dpi":140,
                     "savefig.dpi":140,"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False})
BLUE="#2b6cb0";ORANGE="#c7681b";GREEN="#23846b";RED="#b83247";PURPLE="#7756a5"
manifest=[]
def save(fig,name,alt,caption,keys):
    DEST.mkdir(parents=True,exist_ok=True)
    fig.savefig(DEST/name,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    w,h=Image.open(DEST/name).size
    manifest.append({"key":name[:-4],"path":(DEST/name).as_posix(),"kind":"computed","width":w,"height":h,
                     "alt":alt,"caption":caption,"data":"experiments/output/subspace2016/arrays.npz","data_keys":keys})
def vec3(ax,x,color,label,offset=(0,0,0)):
    x=np.asarray(x,float);ax.quiver(0,0,0,*x,color=color,arrow_length_ratio=.08,lw=2)
    y=x+np.asarray(offset)
    ax.scatter(*x,color=color,s=30)
    ax.text(*y,label,color=color,fontsize=11,bbox={"fc":"white","ec":"none","alpha":.78,"pad":1})
def setup3(ax,lim=(-3,3)):
    ax.set_xlabel("$x_1$");ax.set_ylabel("$x_2$");ax.set_zlabel("$x_3$")
    ax.set_xlim(*lim);ax.set_ylim(*lim);ax.set_zlim(*lim);ax.set_box_aspect((1,1,1));ax.view_init(elev=23,azim=-58)
def param_plane(ax,c1,c2,srange=(-1,1),trange=(-1,1),color=BLUE,alpha=.12,center=None):
    ss,tt=np.meshgrid(np.linspace(*srange,11),np.linspace(*trange,11))
    p=ss[...,None]*np.asarray(c1)+tt[...,None]*np.asarray(c2)
    if center is not None:p+=np.asarray(center)
    ax.plot_surface(p[:,:,0],p[:,:,1],p[:,:,2],color=color,alpha=alpha,linewidth=.25,edgecolor=color,shade=False)
def mtable(ax,a,title,cols=None,rows=None,tint_cols=None,highlight_row=None):
    ax.axis("off");ax.set_title(title,pad=12)
    vals=[[str(v) for v in row] for row in a]
    tab=ax.table(cellText=vals,cellLoc="center",colLabels=cols,rowLabels=rows,loc="center",bbox=[.02,.05,.96,.78])
    tab.auto_set_font_size(False);tab.set_fontsize(15)
    for (i,j),cell in tab.get_celld().items():
        cell.set_edgecolor("#cad2db");cell.set_linewidth(.7)
        cell.set_facecolor("#f8fafc" if i%2==0 else "#ffffff")
        data_i=i-(1 if cols else 0)
        if tint_cols and j in tint_cols:cell.set_facecolor(tint_cols[j])
        if highlight_row is not None and data_i==highlight_row:cell.set_facecolor("#ffe8e7")
    return tab

# 01: a homogeneous plane closes under addition and scalar multiplication.
wu=np.array(D["closure"]["u"],float);wv=np.array(D["closure"]["v"],float)
fig=plt.figure(figsize=(12,5.3))
ax=fig.add_subplot(121,projection="3d")
param_plane(ax,wu,wv,(-.15,1.15),(-.15,1.15))
vec3(ax,wu,BLUE,"u = (5, 6, 0)",(.1,0,.15));vec3(ax,wv,ORANGE,"v = (-2, 0, 3)",(-.4,0,.2))
vec3(ax,wu+wv,GREEN,"u + v = (3, 6, 3)",(.1,0,.3))
ax.plot(*np.stack([wu,wu+wv]).T,"--",color=ORANGE);ax.plot(*np.stack([wv,wu+wv]).T,"--",color=BLUE)
setup3(ax);ax.set_xlim(-3,6);ax.set_ylim(-1,7);ax.set_zlim(-1,4);ax.set_title("Addition stays on W")
ax=fig.add_subplot(122,projection="3d")
param_plane(ax,wu,wv,(-2.1,1.1),(-.4,.4),alpha=.1)
vec3(ax,wu,BLUE,"u",(.3,0,.2));vec3(ax,-2*wu,PURPLE,"-2u = (-10, -12, 0)",(.3,0,.3))
setup3(ax);ax.set_xlim(-11,6);ax.set_ylim(-13,7);ax.set_zlim(-2,2);ax.set_title("Negative scaling stays on W")
fig.subplots_adjust(wspace=.15)
save(fig,"01-plane-closure.png","兩個三維圖顯示 W 平面內的 u、v、u+v，以及反方向的 −2u。",
     "W 的條件是 6x₁−5x₂+4x₃＝0。u＝(5,6,0)、v＝(−2,0,3) 的和仍在同一平面，−2u 也在；一般證明把線性式展開即可。",["W_basis","W_normal"])

# 02: lecture counterexamples.
fig,axs=plt.subplots(1,2,figsize=(10.5,4.8))
for ax in axs:
    ax.axhline(0,color="#7d8791",lw=.8);ax.axvline(0,color="#7d8791",lw=.8)
    ax.set_xlim(-2.3,2.3);ax.set_ylim(-2.3,2.6);ax.set_aspect("equal");ax.set_xlabel("$x_1$");ax.set_ylabel("$x_2$")
ax=axs[0];ax.fill_between([0,2.3],0,2.6,color=BLUE,alpha=.15)
for p,c,label in [(Z["S1_u"],BLUE,"u = (1,1)"),(Z["S1_negative"],RED,"-u = (-1,-1)")]:
    ax.annotate("",xy=p,xytext=(0,0),arrowprops={"arrowstyle":"->","lw":2,"color":c})
    ax.text(p[0]+.08,p[1]+.12,label,color=c)
ax.set_title("$S_1$: negative scaling leaves the set")
ax=axs[1];t=np.linspace(-2.3,2.3,50);ax.plot(t,t,color="#8295ad");ax.plot(t,-t,color="#8295ad")
for p,c,label,off in [(Z["S2_u"],BLUE,"u",(0.12,-.15)),(Z["S2_v"],ORANGE,"v",(-.25,-.15)),(Z["S2_sum"],RED,"u+v = (0,2)",(.12,.1))]:
    ax.annotate("",xy=p,xytext=(0,0),arrowprops={"arrowstyle":"->","lw":2,"color":c})
    ax.text(p[0]+off[0],p[1]+off[1],label,color=c)
ax.plot([1,0],[1,2],"--",color=ORANGE);ax.plot([-1,0],[1,2],"--",color=BLUE)
ax.set_title("$S_2$: addition leaves both diagonals")
fig.tight_layout()
save(fig,"02-two-counterexamples.png","左圖第一象限中的 (1,1) 取負後離開集合；右圖兩條對角線上的向量相加落到 (0,2)。",
     "S₁ 有零向量，也容許相加，卻容不下 −u。S₂ 對任何實數倍都封閉，u＋v＝(0,2) 仍會離開兩條對角線；兩個反例各抓到不同的封閉條件。",["S1_u","S1_negative","S2_u","S2_v","S2_sum"])

# 03: homogeneous versus affine plane.
normal=Z["W_normal"];e1=wu/np.linalg.norm(wu);e2=np.cross(normal,e1);e2/=np.linalg.norm(e2)
fig=plt.figure(figsize=(11,5.2))
for k,rhs in enumerate([0,6]):
    ax=fig.add_subplot(1,2,k+1,projection="3d")
    center=rhs*normal/(normal@normal)
    param_plane(ax,e1,e2,(-2,2),(-2,2),color=BLUE if rhs==0 else PURPLE,center=center,alpha=.16)
    setup3(ax,(-2.1,2.1));ax.scatter(0,0,0,color="black",s=30);ax.text(0,0,.18,"0")
    if rhs==6:
        vec3(ax,[1,0,0],GREEN,"p",(.1,0,.1));vec3(ax,[2,0,0],RED,"2p",(-.2,0,.2))
    ax.set_title("$6x_1-5x_2+4x_3="+str(rhs)+"$")
fig.subplots_adjust(wspace=.2)
save(fig,"03-homogeneous-affine.png","左側齊次平面通過原點，右側常數為 6 的仿射平面不通過原點，p 在右平面而 2p 不在。",
     "把右側常數從 0 改成 6，得到另一個平面。p＝(1,0,0) 滿足等式，2p 的左側卻是 12；這個平移後的集合不具純量乘法封閉性。",["W_normal"])

# 04: nullspace and a fiber.
fig=plt.figure(figsize=(11,5))
ax=fig.add_subplot(121,projection="3d")
tt=np.linspace(-2.5,2.5,80);direction=Z["B_null_basis"][:,0]
kernel=tt[:,None]*direction;part=Z["B_fiber_inputs"][2]
fiber=part+kernel
ax.plot(*kernel.T,color=BLUE,lw=2,label="$Bx=0$");ax.plot(*fiber.T,color=ORANGE,lw=2,label="$Bx=(1,0)$")
ax.scatter(*Z["B_fiber_inputs"].T,color=ORANGE,s=28);ax.scatter(0,0,0,color=BLUE,s=28)
setup3(ax,(-3,6));ax.set_ylim(-3,3);ax.set_zlim(-1.7,.7);ax.set_title("Input space: parallel lines");ax.legend(loc="upper left",fontsize=10)
ax=fig.add_subplot(122);ax.axhline(0,color="#a0a8b0",lw=.8);ax.axvline(0,color="#a0a8b0",lw=.8)
ax.scatter([0,1],[0,0],c=[BLUE,ORANGE],s=120)
ax.text(0,.14,"every kernel point\nmaps to (0,0)",ha="center",color=BLUE)
ax.text(1,.14,"every orange point\nmaps to (1,0)",ha="center",color=ORANGE)
ax.set_xlim(-.6,1.6);ax.set_ylim(-.5,.7);ax.set_aspect("equal");ax.set_xlabel("output 1");ax.set_ylabel("output 2");ax.set_title("Output space")
fig.tight_layout()
save(fig,"04-null-line-and-fiber.png","左側輸入空間有通過原點的零空間直線，以及平行的 Bx=(1,0) 解線；右側各條線被送到一個固定輸出。",
     "課堂的 2×3 矩陣 B 把 (1,1,0) 送到零。沿這個方向移動，輸出保持相同：橘線上的輸入都得到 (1,0)，藍線上的輸入都得到 (0,0)。",["B","B_null_basis","B_fiber_inputs","B_fiber_outputs"])

# 05: exact elimination.
steps=D["lecture_A"]["row_operations"]
fig,axs=plt.subplots(2,3,figsize=(12.8,7))
for ax,step in zip(axs.flat,steps):
    mtable(ax,step["matrix"],step["label"])
mtable(axs.flat[5],D["lecture_A"]["left_matrix"],"Combined row operation: E")
fig.tight_layout(h_pad=2)
save(fig,"05-row-reduction.png","前五個小表依序列出原矩陣與四次列運算，最後一表是把所有運算合成的可逆矩陣 E。",
     "四次列運算得到 R＝EA。每一格都以分數計算；最後的 E 可逆，因此也能由 A＝E⁻¹R 走回原矩陣。",["A","R","E","A_step_00","A_step_01","A_step_02","A_step_03","A_step_04"])

# 06: ambient dimensions.
fig,axs=plt.subplots(2,2,figsize=(10.8,6.4))
mtable(axs[0,0],D["lecture_A"]["matrix"],"A: 3 outputs, 4 inputs",cols=["1","2","3","4"],tint_cols={0:"#e5f1ff",2:"#e5f5ec"})
mtable(axs[0,1],D["lecture_A"]["column_basis"],"Col(A) in R^3: two basis columns",cols=["column 1","column 3"])
mtable(axs[1,0],D["lecture_A"]["row_basis"],"Row(A) in R^4: two basis rows",cols=["1","2","3","4"])
mtable(axs[1,1],D["lecture_A"]["null_basis"]["columns"],"Null(A) in R^4: two basis columns",cols=["direction 1","direction 2"])
fig.tight_layout(h_pad=2)
save(fig,"06-three-spaces.png","原矩陣的三個輸出、四個輸入，對應 Col A 的三維座標與 Row A、Null A 的四維座標；表中列出三者的基底。",
     "Col A 的向量有 3 個座標；Row A 與 Null A 的向量各有 4 個座標。本例三個空間的維度都是 2，座標所在的環境則不同。",["A","column_basis","row_basis","null_basis"])

# 07: two augmented systems.
fig,axs=plt.subplots(1,2,figsize=(11.6,3.9))
mtable(axs[0],D["consistency"]["u"]["augmented_rref"],"RREF([A | u]), u=(2,1,1)",cols=["x1","x2","x3","x4","rhs"],tint_cols={4:"#eee9f7"},highlight_row=2)
mtable(axs[1],D["consistency"]["v"]["augmented_rref"],"RREF([A | v]), v=(2,1,3)",cols=["x1","x2","x3","x4","rhs"],tint_cols={4:"#eee9f7"})
fig.tight_layout()
save(fig,"07-two-right-hand-sides.png","左側增廣矩陣最後一列是 0=1；右側最後一列全零，前兩列的右側分別是 1/2 與 3/2。",
     "u 與 v 只差第三個座標，解的狀態卻改變。左邊的矛盾列給出無解；右邊留下 x₂、x₄ 兩個自由變數。",["augmented_u_rref","augmented_v_rref"])

# 08: range plane and membership.
c=Z["column_basis"];fig=plt.figure(figsize=(8.2,6));ax=fig.add_subplot(111,projection="3d")
param_plane(ax,c[:,0],c[:,1],(-.4,1.7),(-.4,1.9),alpha=.14)
vec3(ax,c[:,0],BLUE,"a1=(1,2,0)",(-.65,.1,-.55));vec3(ax,c[:,1],GREEN,"a3=(1,0,2)",(.1,0,.15))
vec3(ax,Z["v"],PURPLE,"v=(2,1,3)",(.1,0,.15));vec3(ax,Z["u"],RED,"u=(2,1,1)",(.15,0,.25))
setup3(ax,(-1,4));ax.set_title("Col(A): -2b1 + b2 + b3 = 0")
save(fig,"08-column-membership.png","欄空間是由原矩陣第 1、3 欄張成的平面；v 在平面上，u 位於平面外。",
     "v＝(1/2)a₁＋(3/2)a₃，所以它是可達輸出。平面條件 −2b₁＋b₂＋b₃＝0 對 v 得到 0，對 u 得到 −2。",["column_basis","u","v"])

# 09: row operations move the range.
fig=plt.figure(figsize=(11.4,5.1))
for i,(basis,target,title) in enumerate([(c,Z["v"],"Col(A), with v"),(np.eye(3)[:,:2],Z["E"]@Z["v"],"Col(R), with Ev")]):
    ax=fig.add_subplot(1,2,i+1,projection="3d")
    param_plane(ax,basis[:,0],basis[:,1],(-.5,1.8),(-.5,1.8),color=BLUE if i==0 else GREEN,alpha=.16)
    vec3(ax,basis[:,0],BLUE,"basis 1",(.05,0,.1) if i==0 else (.05,0,-.35));vec3(ax,basis[:,1],GREEN,"basis 2",(.05,0,.1) if i==0 else (-.7,.2,-.3))
    vec3(ax,target,PURPLE,"v" if i==0 else "Ev=(1/2,3/2,0)",(.1,0,.12) if i==0 else (.1,0,.4))
    setup3(ax,(-1,3.8));ax.set_title(title)
fig.subplots_adjust(wspace=.2)
save(fig,"09-column-space-after-rref.png","左側原欄空間是一個傾斜平面，右側 R 的欄空間是第三座標為零的平面；同一列運算 E 也把 v 移成 Ev。",
     "本例 Col A 與 Col R 確實不同，兩者透過可逆的 E 對應。原欄之間的係數關係則保留：E(Σcᵢaᵢ)＝ΣcᵢEaᵢ。",["column_basis","E","v","R"])

# 10: source factorization carries both row and column coefficients.
fig,axs=plt.subplots(1,3,figsize=(12.5,3.8),gridspec_kw={"width_ratios":[1,1.35,1.35]})
mtable(axs[0],D["lecture_A"]["rank_factorization"]["C"],"C: original columns 1 and 3",cols=["a1","a3"])
mtable(axs[1],D["lecture_A"]["rank_factorization"]["D"],"D: nonzero rows of R",cols=["1","2","3","4"])
mtable(axs[2],D["lecture_A"]["matrix"],"C D = A",cols=["1","2","3","4"])
fig.tight_layout()
save(fig,"10-rank-factorization.png","三張表列出原矩陣的 pivot 欄 C、R 的非零列 D，以及乘積 A。",
     "A＝CD 把同一組數字接起來。從 D 的第 2、4 欄讀到 a₂＝2a₁、a₄＝−4a₁＋3a₃；從 C 的三列讀到原矩陣每列如何由 D 的兩列組成。",["column_basis","row_basis","A"])

# 11: free coefficients change x, not Ax.
inputs=D["solution_family"]["inputs"];outputs=D["solution_family"]["outputs"]
labels=[f"s={s}, t={t}" for s,t in D["solution_family"]["parameters"]]
fig,axs=plt.subplots(1,2,figsize=(11.7,4.5))
mtable(axs[0],inputs,"Different inputs x",cols=["x1","x2","x3","x4"],rows=labels)
mtable(axs[1],outputs,"Same output Ax = (2,1,3)",cols=["output 1","output 2","output 3"],rows=labels)
fig.tight_layout(w_pad=3)
save(fig,"11-free-coefficients.png","左表改變兩個 null 方向的係數而得到五個不同輸入；右表的 Ax 每列都等於 (2,1,3)。",
     "從特解 (1/2,0,3/2,0) 出發，加 s(−2,1,0,0)＋t(4,0,−3,1)。兩個新增方向都被 A 送到零，所以 s、t 改變時輸出保持 v。",["solution_parameters","solution_inputs","solution_outputs","null_basis"])

# 12: row constraints annihilate each null direction.
fig,axs=plt.subplots(1,3,figsize=(11.5,3.9),gridspec_kw={"width_ratios":[1.4,1,1]})
mtable(axs[0],D["lecture_A"]["row_basis"],"D: row constraints",cols=["1","2","3","4"])
mtable(axs[1],D["lecture_A"]["null_basis"]["columns"],"N: null directions",cols=["n1","n2"])
mtable(axs[2],D["row_null_dot_products"],"D N = 0",cols=["n1","n2"],rows=["row 1","row 2"])
fig.tight_layout()
save(fig,"12-row-null-products.png","兩個 row 基底分別與兩個 null 基底做內積，右側四個結果全為零。",
     "每個 null 方向都同時滿足兩條 row 方程。以第二個方向為例，第一列給 4−4＝0，第二列給 −3＋3＝0。",["row_basis","null_basis","row_null_dot"])

# 13: intersection and union using the same plane.
fig=plt.figure(figsize=(8.2,6));ax=fig.add_subplot(111,projection="3d")
param_plane(ax,wu/3,wv,(-1,1),(-.6,1.1),color=BLUE,alpha=.15)
param_plane(ax,[1,0,0],[0,1,0],(-2.2,2.2),(-2.2,2.2),color=ORANGE,alpha=.12)
t=np.linspace(-.4,.4,30);line=t[:,None]*wu;ax.plot(*line.T,color=GREEN,lw=3,label="intersection")
for p,color,label,offset in [([-2,0,3],BLUE,"u in W",(.05,0,.1)),([1,0,0],ORANGE,"v in z=0",(.1,0,.1)),([-1,0,3],RED,"u+v outside both",(.1,0,.2))]:
    vec3(ax,p,color,label,offset)
setup3(ax,(-3.3,3.3));ax.set_title("Intersection is a line; union fails addition");ax.legend(loc="upper left")
save(fig,"13-intersection-union.png","藍色 W 平面與橘色 z=0 平面交於綠線；各取一個向量後，它們的和位於兩個平面之外。",
     "交集同時滿足 6x₁−5x₂＋4x₃＝0 與 x₃＝0，所以是 span{(5,6,0)}。聯集包含 (−2,0,3) 與 (1,0,0)，卻沒有它們的和 (−1,0,3)。",["W_basis","W_normal"])

# 14: the lecture's B is already a counterexample to always-changing column space.
fig,axs=plt.subplots(1,2,figsize=(10.8,4.8))
for ax,m,title in [(axs[0],Z["B"],"Col(B) = R^2"),(axs[1],Z["B_R"],"Col(R_B) = R^2")]:
    ax.set_facecolor("#f4f7fb");ax.axhline(0,color="#a0a8b0",lw=.8);ax.axvline(0,color="#a0a8b0",lw=.8)
    for j,color in enumerate([BLUE,ORANGE,GREEN]):
        p=m[:,j];ax.annotate("",xy=p,xytext=(0,0),arrowprops={"arrowstyle":"->","color":color,"lw":2.3})
        off=np.array([.10,.12]) if j!=1 else np.array([-.2,.15])
        ax.text(*(p+off),f"col {j+1}",color=color,fontsize=11)
    ax.set_xlim(-3.5,3.5);ax.set_ylim(-3.5,2.5);ax.set_aspect("equal");ax.set_xlabel("output 1");ax.set_ylabel("output 2");ax.set_title(title)
fig.tight_layout()
save(fig,"14-full-row-rank-case.png","課堂的 2×3 矩陣 B 與其 RREF 各畫出三個欄向量，兩組都張成整個二維輸出空間。",
     "列運算可能改變欄空間，這個 B 則保留同一個 R²：原矩陣與 RREF 都有兩個獨立欄。本例同時保留第 2 欄等於第 1 欄負值的關係。",["B","B_R"])

Path("sources/notes").mkdir(parents=True,exist_ok=True)
Path(f"sources/notes/{BASE}-computed-assets.json").write_text(json.dumps({"images":manifest,"count":len(manifest),"source":(OUT/"results.json").as_posix(),"new_exact_runs":0},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"figures":len(manifest),"directory":str(DEST)},ensure_ascii=False))
