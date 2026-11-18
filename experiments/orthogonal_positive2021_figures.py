"""Figures from saved exact packets for orthogonal operators and positive forms."""
from pathlib import Path
import argparse,json,math,textwrap
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

LESSON="orthogonal-operators-positive-definite-exercises-2021"
for family in ("Microsoft JhengHei","Noto Sans CJK TC","Microsoft YaHei","DejaVu Sans"):
    if any(f.name==family for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"]=[family,"DejaVu Sans"];break
plt.rcParams.update({"axes.unicode_minus":False,"figure.facecolor":"#f5f8fc",
                    "axes.facecolor":"white","savefig.facecolor":"#f5f8fc","font.size":13})
BLUE="#2468ad";RED="#bf4059";GREEN="#15836b";GOLD="#a36c11";INK="#23374e";GREY="#64768b"
COLORS=[BLUE,RED,GREEN,GOLD,"#7857a3"]
def numeric(M):
    c=any(v.is_real is False for v in M)
    return np.array([complex(v.evalf()) if c else float(v.evalf()) for v in M],dtype=complex if c else float).reshape(M.rows,M.cols)
def from_packet(p):
    return {"kind":p["kind"],"facts":p["facts"],"settings":p["settings"],
            "matrices":{k:numeric(M) for k,M in p["matrices"].items()},
            "labels":{k:[[str(M[i,j]) for j in range(M.cols)] for i in range(M.rows)] for k,M in p["matrices"].items()}}
def load_cases(path):
    raw=json.loads(Path(path).read_text(encoding="utf-8"));out={}
    for name,p in raw["cases"].items():
        matrices={k:sp.Matrix(v["shape"][0],v["shape"][1],[sp.sympify(x) for row in v["data"] for x in row]) for k,v in p["matrices"].items()}
        out[name]=from_packet({**p,"matrices":matrices})
    return out
def canvas(title,rows=1,cols=2,figsize=None):
    fig,axs=plt.subplots(rows,cols,figsize=figsize or (5.25*cols,4.8*rows),squeeze=False)
    fig.suptitle(title,fontsize=21,fontweight="bold",color=INK,y=.975)
    fig.subplots_adjust(left=.07,right=.965,bottom=.19 if rows==1 else .10,top=.79 if rows==1 else .88,wspace=.31,hspace=.43)
    return fig,axs.ravel()
def footer(fig,text):
    fig.text(.5,.025,"\n".join(textwrap.wrap(str(text),width=83)),ha="center",va="bottom",fontsize=12,color=INK)
def matrix(ax,d,key,title=None):
    A=d["matrices"][key];ax.axis("off");ax.set_title(title or key,fontsize=15,color=INK,pad=12)
    if not A.size:
        ax.text(.5,.5,f"{A.shape[0]} × {A.shape[1]}\n空矩陣",ha="center",va="center",color=GREY,fontsize=16);return
    labels=[[s.replace("**","^") for s in row] for row in d["labels"][key]]
    longest=max(len(s) for row in labels for s in row)
    fontsize=min(18,100/max(5,A.shape[1]),145/max(7,A.shape[0]),190/max(10,longest))
    tab=ax.table(cellText=labels,cellLoc="center",bbox=[.01,.13,.98,.72])
    tab.auto_set_font_size(False);tab.set_fontsize(fontsize)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor("#c9d6e5");cell.set_linewidth(.8)
        cell.set_facecolor("#e8f1fb" if abs(A[r,c])>1e-14 else "#f3f6fa")
        cell.get_text().set_color(BLUE if abs(A[r,c])>1e-14 else GREY)
    ax.text(.5,.02,f"{A.shape[0]} × {A.shape[1]}",ha="center",fontsize=11,color=GREY)
def mats(d,keys,title,titles=None,note=""):
    cols=2 if len(keys)==4 else min(3,len(keys));rows=math.ceil(len(keys)/cols)
    fig,axs=canvas(title,rows,cols)
    for ax,key,head in zip(axs,keys,titles or keys):matrix(ax,d,key,head)
    for ax in axs[len(keys):]:ax.axis("off")
    footer(fig,note);return fig
def vec(d,key):return "("+", ".join(row[0] for row in d["labels"][key])+")"
def axes2(ax,title,vectors,minimum=1):
    lim=max(minimum,max((np.max(np.abs(v)) for v in vectors if np.size(v)),default=1))*1.35
    ax.set_title(title,fontsize=15,color=INK,pad=12);ax.set_aspect("equal")
    ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim);ax.axhline(0,color="#becbd9",lw=.8);ax.axvline(0,color="#becbd9",lw=.8)
    ax.grid(alpha=.18);return lim
def arrow(ax,v,color,label,style="-",start=None,lw=2):
    v=np.asarray(v,dtype=float).ravel();start=np.zeros(2) if start is None else np.asarray(start,dtype=float).ravel();end=start+v
    ax.plot([start[0],end[0]],[start[1],end[1]],style,color=color,lw=lw,label=label)
    if np.linalg.norm(v)>1e-12:ax.annotate("",xy=end,xytext=start,arrowprops={"arrowstyle":"->","color":color,"lw":lw})
    ax.scatter(end[0],end[1],color=color,s=28,zorder=4)
def legend(ax):ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2,fontsize=10,frameon=False)
def orthogonal(d):
    a=d["matrices"]
    if a["Q"].shape!=(2,2):return mats(d,["Q","QtQ","metrics"],"檢查長度、內積與距離",[ "Q","QᵀQ","前／後數值"],"各列依序是兩個長度平方、內積、距離平方。")
    fig,axs=canvas("同一個變換，檢查三種幾何量",figsize=(11.8,6.5))
    for ax,keys,title in [(axs[0],["x","y"],"作用前"),(axs[1],["Qx","Qy"],"作用後")]:
        axes2(ax,title,[a[k] for k in ["x","y","Qx","Qy"]])
        arrow(ax,a[keys[0]],BLUE,"第一個向量");arrow(ax,a[keys[1]],RED,"第二個向量");legend(ax)
    f=d["labels"]["metrics"]
    footer(fig,f"長度平方 {f[0][0]} → {f[0][1]}、{f[1][0]} → {f[1][1]}；內積 {f[2][0]} → {f[2][1]}；正交：{d['facts']['orthogonal']}")
    return fig
def norm_tests(d):
    vals=d["matrices"]["norm_squared"];labels=d["facts"]["labels"]
    fig,axs=canvas("先看單一基底，再看兩支基底的和",cols=1,figsize=(11.4,5.8));ax=axs[0];k=np.arange(len(labels))
    ax.bar(k-.18,vals[:,0],.36,color=BLUE,label="作用前長度平方")
    ax.bar(k+.18,vals[:,1],.36,color=RED,label="作用後長度平方")
    ax.set_xticks(k,labels,rotation=20 if len(labels)>6 else 0);ax.set_ylabel("長度平方");ax.set_ylim(0,max(1,float(vals.max()))*1.25);ax.grid(axis="y",alpha=.18);ax.legend()
    footer(fig,"各欄長度加上兩欄和的長度，能讀出整個 AᵀA。");return fig
def reflection(d):
    a=d["matrices"]
    if a["x"].shape[0]!=2:return mats(d,["W","P","H","x","w","Hx"],"保持子空間分量，把垂直分量反向",["子空間基底 W","投影 P","反射 H","輸入 x","沿 W 的分量","反射後 Hx"],"Hx = w - z；(x + Hx)/2 = w。")
    fig,axs=canvas("沿子空間的部分留下，垂直部分反向",figsize=(12,7.1))
    vectors=[a[k].ravel() for k in ["x","w","z","Hx"]]
    for ax in axs:
        lim=axes2(ax,"",vectors)
        if a["W"].shape[1]==1:
            u=a["W"][:,0];u=u/np.linalg.norm(u);ax.plot([-lim*u[0],lim*u[0]],[-lim*u[1],lim*u[1]],color=GREY,lw=1.5,alpha=.7)
    axs[0].set_title("x = w + z",fontsize=16);arrow(axs[0],a["x"],BLUE,"原向量 x",style="--")
    arrow(axs[0],a["w"],GREEN,"沿 W 的 w");arrow(axs[0],a["z"],GOLD,"垂直部分 z",start=a["w"])
    axs[1].set_title("Hx = w - z",fontsize=16);arrow(axs[1],a["x"],BLUE,"原向量 x",style="--")
    arrow(axs[1],a["Hx"],RED,"反射後 Hx");axs[1].scatter(*a["w"].ravel(),color=GREEN,s=50,zorder=5,label="中點 w")
    axs[1].plot([a["x"][0,0],a["Hx"][0,0]],[a["x"][1,0],a["Hx"][1,0]],":",color=GREY)
    for ax in axs:legend(ax)
    footer(fig,f"x={vec(d,'x')}；w={vec(d,'w')}；Hx={vec(d,'Hx')}");return fig
def reflection_identities(d):
    return mats(d,["P","H","H_squared","HtH"],"同一組投影與反射，逐項直接相乘",
                ["P","H = 2P - I","H²","HᵀH"],"H 對稱、H²=I，因此 H⁻¹=Hᵀ=H。")
def eigen_circle(d):
    vals=d["matrices"]["eigenvalues"].ravel().astype(complex)
    fig,axs=canvas("正交矩陣的特徵值落在單位圓上",cols=1,figsize=(8,6.7));ax=axs[0]
    theta=np.linspace(0,2*np.pi,361);ax.plot(np.cos(theta),np.sin(theta),color=GREY,lw=1.2)
    ax.axhline(0,color="#becbd9",lw=.8);ax.axvline(0,color="#becbd9",lw=.8)
    for i,v in enumerate(vals):
        ax.scatter(v.real,v.imag,s=65,color=COLORS[i%len(COLORS)],zorder=3)
        ax.annotate(d["labels"]["eigenvalues"][0][i].replace("*I","i"),(v.real,v.imag),
                    xytext=(10,9 if v.imag>=0 else -17),textcoords="offset points",fontsize=13,
                    bbox={"facecolor":"white","edgecolor":"none","alpha":.85})
    ax.set_aspect("equal");ax.set_xlim(-1.55,1.65);ax.set_ylim(-1.3,1.3);ax.set_xlabel("實部");ax.set_ylabel("虛部");ax.grid(alpha=.15)
    footer(fig,"實特徵值位於圓與實軸的交點：+1、-1。");return fig
def basis_map(d):
    a=d["matrices"]
    if a["V"].shape!=(2,2):return mats(d,["V","W","T","TV"],"把指定的正交單位基底逐支對應",["輸入基底 V","輸出基底 W","T=WVᵀ","TV"])
    fig,axs=canvas("座標係數相同，換到指定的輸出基底",figsize=(12,6.8))
    for ax,key,vkey,title in [(axs[0],"V","x","輸入基底 V"),(axs[1],"W","Tx","輸出基底 W")]:
        axes2(ax,title,[a["x"],a["Tx"],a["V"],a["W"]])
        for j in range(2):arrow(ax,a[key][:,j],COLORS[j],f"基底第 {j+1} 支")
        arrow(ax,a[vkey],GREEN,"向量",style="--");legend(ax)
    footer(fig,"共同座標 "+vec(d,"coordinates")+"；T = WVᵀ。");return fig
def basis_images(d):
    return mats(d,["T","V","images","image_gram"],"檢查一組正交單位基底的像",
                ["線性作用 T","輸入基底 V","像 TV","(TV)ᵀ(TV)"],"像仍為正交單位基底："+str(d["facts"]["images_orthonormal"]))
def coordinate_orthogonality(d):
    return mats(d,["Q","B","M","G","MtM","MtGM"],"任意基底的係數，用 Gram 矩陣計算內積",
                ["標準矩陣 Q","基底 B","M=B⁻¹QB","G=BᵀB","MᵀM","MᵀGM"],"MᵀGM = G；標準空間中的長度保持原樣。")
def symmetric_parts(d):
    return mats(d,["C","symmetric_part","skew_part","quadratic_values"],"二次型由對稱部分決定",
                ["原矩陣 C","S=(C+Cᵀ)/2","K=(C-Cᵀ)/2","xᵀCx ／ xᵀSx ／ xᵀKx"],"x="+vec(d,"x")+"；反對稱部分的二次型為零。")
def quadratic_angles(d):
    a=d["matrices"];A=a.get("A",a.get("C"));S=(A+A.T)/2
    if A.shape!=(2,2):
        return symmetric_parts(d) if "C" in a else mats(d,["A","eigenvalues","quadratic"],"逐方向檢查二次型")
    theta=np.linspace(0,2*np.pi,481);X=np.vstack([np.cos(theta),np.sin(theta)])
    q=np.einsum("ij,ij->j",X,S@X);fig,axs=canvas("沿單位圓走一圈，讀出每個方向的二次型",cols=1,figsize=(11,5.8));ax=axs[0]
    ax.plot(theta,q,color=BLUE,lw=2);ax.fill_between(theta,0,q,where=q>=0,color=GREEN,alpha=.18);ax.fill_between(theta,0,q,where=q<0,color=RED,alpha=.22)
    ax.axhline(0,color=GREY,lw=.8);ax.set_xticks(np.arange(5)*np.pi/2,["0","π/2","π","3π/2","2π"])
    lo=min(0,q.min());hi=max(0,q.max());pad=max(.3,(hi-lo)*.15);ax.set_ylim(lo-pad,hi+pad);ax.set_xlim(0,2*np.pi)
    ax.set_xlabel("方向角");ax.set_ylabel("單位向量的二次型");ax.grid(alpha=.15)
    note="綠色為正，紅色為負；橫軸上的方向取值為零。"
    if np.allclose(q,0,rtol=0,atol=1e-14):note="此矩陣的二次型在所有方向都為零。"
    footer(fig,note);return fig
def level_plot(ax,A,x,title):
    A=np.asarray(A,float);x=np.asarray(x,float).ravel();ev=np.linalg.eigvalsh(A)
    lim=max(2,1.35*np.max(np.abs(x)))
    if np.min(ev)>1e-10:lim=max(lim,2.2/np.sqrt(np.min(ev)))
    xx=np.linspace(-lim,lim,171);X,Y=np.meshgrid(xx,xx);Z=A[0,0]*X**2+2*A[0,1]*X*Y+A[1,1]*Y**2
    ax.set_title(title,fontsize=15,pad=12,color=INK);ax.set_aspect("equal");ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim)
    if np.max(np.abs(A))<1e-14:
        ax.set_title(title+"\n所有方向的二次型均為 0",fontsize=13,pad=12,color=INK)
    else:
        bound=np.max(np.abs(Z));levels=np.linspace(-bound,bound,11) if ev.min()<0<ev.max() else np.linspace(Z.min(),Z.max(),9)
        ax.contourf(X,Y,Z,levels=levels,cmap="RdBu_r",alpha=.22)
        wanted=[-4,-2,-1,0,1,2,4]
        visible=[v for v in wanted if Z.min()<v<Z.max()]
        if visible:
            cs=ax.contour(X,Y,Z,levels=visible,colors=GREY,linewidths=.9);ax.clabel(cs,inline=True,fontsize=10,fmt="%g")
    ax.axhline(0,color="#bac7d8",lw=.7);ax.axvline(0,color="#bac7d8",lw=.7)
    ax.scatter(x[0],x[1],s=55,color=RED,zorder=5,label="指定 x");ax.grid(alpha=.12)
def quadratic_level(d):
    a=d["matrices"]
    if a["A"].shape!=(2,2):return mats(d,["A","eigenvalues","quadratic","kernel"],"對稱矩陣的特徵值決定二次型符號",
        ["A","特徵值","指定 x 的二次型","核空間基底"],d["facts"]["classification"])
    fig,axs=canvas("同一個二次型，從矩陣與等值線一起讀",figsize=(12,6.5))
    level_plot(axs[0],a["A"],a["x"],d["facts"]["classification"]);matrix(axs[1],d,"A","對稱矩陣 A")
    footer(fig,"x="+vec(d,"x")+"；xᵀAx="+str(d["facts"]["quadratic_value"])+"；特徵值："+", ".join(d["labels"]["eigenvalues"][0]));return fig
def completed_square(d):
    keys=["A","square_matrix","square_weights","square_coordinates"] if "square_matrix" in d["matrices"] else ["A","eigenvalues","quadratic"]
    titles=["A","y=Lx 的 L","平方項係數 D","新座標 y"] if len(keys)==4 else ["A","特徵值","二次型"]
    return mats(d,keys,"把二次型改寫成平方項",titles,"a≠0 時，A=LᵀDL；若 a=0，直接讀特徵值與二次型。")
def congruence(d):
    return mats(d,["B","S","A","quadratic_values"],"換到 Sᵀx 後，計算同一個二次型",
                ["原正定矩陣 B","變換 S","A=SBSᵀ","xᵀAx ／ (Sᵀx)ᵀB(Sᵀx)"],
                "S 可逆："+str(d["facts"]["S_invertible"])+"；A 的分類："+d["facts"]["classification"])
def inverse_pd(d):
    return mats(d,["A","inverse","quadratic_values"],"正定矩陣的逆仍保留正二次型",
                ["原矩陣 A","A⁻¹","xᵀA⁻¹x ／ yᵀAy"],"取 y=A⁻¹x；x=Ay。")
def gram(d):
    f=d["facts"]
    return mats(d,["A","AtA","AAt"],"同一個長方形矩陣，得到兩個 Gram 矩陣",
                ["A","AᵀA","AAᵀ"],f"rank(A)={f['rank']}；AᵀA 正定：{f['AtA_positive_definite']}；AAᵀ 正定：{f['AAt_positive_definite']}")
def gram_kernel(d):
    return mats(d,["kernel_A","kernel_At","quadratic_values"],"二次型為零的方向，正好落在對應的核",
                ["ker(A) 的基底","ker(Aᵀ) 的基底","二次型 ／ 變換後長度平方"],
                "ker(AᵀA)=ker(A)；ker(AAᵀ)=ker(Aᵀ)。")
def gram_regularized(d):
    a=d["matrices"];before=a["gram_eigenvalues"].ravel();after=a["regularized_eigenvalues"].ravel();k=np.arange(len(before))
    fig,axs=canvas("加上 alpha I，所有特徵值一起平移",cols=1,figsize=(10.5,5.8));ax=axs[0]
    ax.bar(k-.18,before,.36,color=BLUE,label="AᵀA");ax.bar(k+.18,after,.36,color=RED,label="AᵀA + alpha I")
    ax.axhline(0,color=GREY,lw=.8);ax.set_xticks(k,[str(i+1) for i in k]);ax.set_xlabel("依大小排列的特徵值");ax.set_ylabel("數值");ax.legend();ax.grid(axis="y",alpha=.15)
    top=max(1,float(after.max()),float(before.max()));ax.set_ylim(0,top*1.2)
    if np.all(before==0) and np.all(after==0):
        ax.scatter(k-.18,before,color=BLUE,s=42,zorder=5)
        ax.scatter(k+.18,after,color=RED,s=42,zorder=5)
        ax.set_ylim(-.15,.6)
    footer(fig,"alpha="+str(d["facts"]["alpha"])+"；正定："+str(d["facts"]["positive_definite"]));return fig
def weighted_norm(d):
    a=d["matrices"]
    if a["A"].shape!=(2,2):return mats(d,["A","R","RtR","inner_products"],"把加權內積化成普通內積")
    fig,axs=canvas("先乘 R，再用普通內積量長度與角度",figsize=(12,6.8))
    for ax,keys,title in [(axs[0],["x","y"],"原座標；內積使用 A"),(axs[1],["Rx","Ry"],"乘 R 後；普通內積")]:
        axes2(ax,title,[a[k] for k in ["x","y","Rx","Ry"]]);arrow(ax,a[keys[0]],BLUE,"第一個向量");arrow(ax,a[keys[1]],RED,"第二個向量");legend(ax)
    footer(fig,"A=RᵀR；xᵀAy = (Rx)ᵀ(Ry) = "+str(d["facts"]["weighted_inner_product"]));return fig
def spectral(d):
    a=d["matrices"]
    if a["A"].shape!=(2,2):return mats(d,["U","D","A","components","weighted_components","Ax"],"先投影到各特徵方向，再分別乘倍率",
        ["正交單位基底 U","各方向倍率 D","A=UDUᵀ","Pᵢx，各欄一個分量","λᵢPᵢx","Ax"])
    fig,axs=canvas("先分解向量，再沿同一方向乘倍率",figsize=(12,7))
    vectors=[a["x"],a["Ax"],a["components"],a["weighted_components"]]
    for ax,key,total,title in [(axs[0],"components","x","x = 各投影分量之和"),(axs[1],"weighted_components","Ax","Ax = 各加權分量之和")]:
        axes2(ax,title,vectors)
        for j in range(2):arrow(ax,a[key][:,j],COLORS[j],f"第 {j+1} 個方向")
        arrow(ax,a[total],GREEN,"相加結果",style="--");legend(ax)
    footer(fig,"各方向倍率："+", ".join(d["labels"]["D"][i][i] for i in range(2)));return fig
def projectors(d):
    n=d["matrices"]["U"].shape[0];keys=["P"+str(i+1) for i in range(n)]+["sum_projectors"]
    return mats(d,keys,"每個外積取回一個正交方向",[f"P{i+1}=u{i+1}u{i+1}ᵀ" for i in range(n)]+["全部相加 = I"],
                "Pᵢ²=Pᵢ；不同方向的 PᵢPⱼ=0。")
def spectral_power(d):
    return mats(d,["power_diagonal","direct_power","from_spectrum"],"矩陣次方：保持方向，改變倍率",
                ["每個倍率的指定次方","直接計算 A^s","U D^s Uᵀ"],"s="+str(d["facts"]["power"])+"；s=0 時得到 I。")
def spectral_root(d):
    return mats(d,["D","root_diagonal","C","C_cubed"],"對每個倍率取實立方根，再放回原方向",
                ["原倍率 D","實立方根倍率","C","C³"],"C 保持對稱；直接相乘三次得到原矩陣 A。")
def root_values(d):
    a=d["matrices"];vals=np.diag(a["D"]);roots=np.diag(a["root_diagonal"]);n=len(vals)
    fig,axs=canvas("負數、零、正數，各自取實立方根",figsize=(11.5,5.8))
    for ax,v,title in [(axs[0],vals,"原特徵值"),(axs[1],roots,"實立方根")]:
        ax.bar(np.arange(n),v,color=[COLORS[i%len(COLORS)] for i in range(n)]);ax.axhline(0,color=GREY,lw=.8)
        ax.set_xticks(range(n),[str(i+1) for i in range(n)]);ax.set_xlabel("同一支特徵向量");ax.set_title(title,fontsize=16)
        lo=min(0,float(v.min()));hi=max(0,float(v.max()));pad=max(1,(hi-lo)*.18);ax.set_ylim(lo-pad,hi+pad);ax.grid(axis="y",alpha=.15)
    footer(fig,"各方向保持配對；使用實數分支 real_root。");return fig
def spectral_polynomial(d):
    return mats(d,["D","f_D","f_A","from_spectrum"],"多項式先作用在倍率，再組回矩陣",
                ["D","f(D)","直接計算 f(A)","U f(D) Uᵀ"],"f(t)="+d["facts"]["polynomial"])
def spectral_characteristic(d):
    return mats(d,["A","coefficients","f_A"],"把特徵多項式代回原矩陣",
                ["A","最高次至常數的係數","f(A)"],"f(t)="+d["facts"]["characteristic"]+"；常數項乘 I。")
def repeated_projectors(d):
    a=d["matrices"];keys=["P1","new_P1","grouped_P1","new_grouped_P1"]
    return mats(d,keys,"重複倍率的方向可以合併成整個子空間",
                ["原來第一支方向的投影","新第一支方向的投影","原來第一組倍率的總投影","新的總投影"],
                "H 與 D 可交換："+str(d["facts"]["commutes_with_D"])+"；A 保持相同："+str(d["facts"]["same_operator"]))
def unit_projection(d):
    return mats(d,["u","raw_outer","P","Px"],"方向未必為單位長度：外積要除以長度平方",
                ["方向 u","uuᵀ","P=uuᵀ/(uᵀu)","Px"],
                "uᵀu="+str(d["facts"]["u_norm_squared"])+"；uᵀ(x-Px)=0。")
RENDERERS={f.__name__:f for f in [orthogonal,norm_tests,reflection,reflection_identities,eigen_circle,basis_map,basis_images,
    coordinate_orthogonality,symmetric_parts,quadratic_angles,quadratic_level,completed_square,congruence,inverse_pd,gram,
    gram_kernel,gram_regularized,weighted_norm,spectral,projectors,spectral_power,spectral_root,root_values,
    spectral_polynomial,spectral_characteristic,repeated_projectors,unit_projection]}
def render(d,renderer=None):return RENDERERS[renderer or d["kind"]](d)
META=[
("01-length-inner-product","orthogonal_rotation","orthogonal","旋轉前後，兩個長度平方、內積和距離平方都相同。","旋轉矩陣作用前後的兩向量，以及長度平方與內積數值。"),
("02-finite-norm-tests","unit_columns_not_orthogonal","norm_tests","兩欄各自都是單位向量；相加後長度改變，顯示兩欄並未互相垂直。","e1、e2 和 e1+e2 的作用前後長度平方比較。"),
("03-reflection-line","line_reflection","reflection","x=(3,1) 分成 w=(1,2) 與 z=(2,-1)，反射後得到 (-1,3)。","沿 (1,2) 方向投影後，將垂直分量反向的幾何圖。"),
("04-reflection-identities","line_reflection","reflection_identities","P 的分母是5；H=2P-I 直接相乘後，H² 和 HᵀH 都是 I。","投影 P、反射 H、H² 與 HᵀH 的精確矩陣。"),
("05-plane-reflection","plane_reflection","reflection","對 xy 平面反射，(2,-1,3) 的第三分量變成 -3。","xy 平面的投影與反射矩陣，以及原向量、投影與反射結果。"),
("06-complex-eigenvalues","rational_rotation","eigen_circle","旋轉的兩個特徵值為 3/5±4i/5，長度都是1。","複數平面中的單位圓與旋轉矩陣的兩個共軛特徵值。"),
("07-orthonormal-basis-map","basis_map","basis_map","把 V 的每支基底送到 W，向量原本的座標係數會沿用到輸出基底。","兩組正交單位基底與同一組座標係數重建的輸入、輸出向量。"),
("08-check-basis-images","basis_images_stretch","basis_images","T 拉長一個方向後，(TV)ᵀ(TV) 出現非單位對角與非零交叉項。","伸長作用下，正交單位基底的像及其 Gram 矩陣。"),
("09-coordinate-metric","oblique_coordinates","coordinate_orthogonality","改用斜基底後，用 G=BᵀB 量座標長度，仍有 MᵀGM=G。","標準旋轉矩陣、斜基底、座標矩陣與加權內積保持式。"),
("10-symmetric-skew-parts","nonsymmetric_original","symmetric_parts","原課矩陣的對稱部分是 I，反對稱部分對二次型的貢獻為0。","C=[[1,1],[-1,1]] 的對稱部分、反對稱部分與三個二次型值。"),
("11-positive-eigen-counterexample","positive_eigen_counterexample","quadratic_angles","新增算例的特徵值為1、2，單位圓上仍有二次型為負的方向。","非對稱矩陣 [[1,4],[0,2]] 沿各單位方向的二次型曲線。"),
("12-positive-levels","positive_definite","quadratic_level","A=[[3,1],[1,3]] 的特徵值為2、4；正的等值線圍成橢圓。","正定二次型的橢圓等值線與對稱矩陣。"),
("13-semidefinite-levels","semidefinite","quadratic_level","A=[[1,1],[1,1]] 沿 (1,-1) 方向取值0，另外的方向取非負值。","半正定二次型的平行等值線及零方向上的指定向量。"),
("14-indefinite-levels","indefinite","quadratic_level","A=[[1,2],[2,1]] 有正、負特徵值，二次型等值線呈現正負兩側。","不定二次型的等值線與向量 (1,-1) 的負值。"),
("15-completed-square","completed_square","completed_square","2x²+2xy+2y² 可改寫成 2(x+y/2)²+3y²/2。","完成平方的座標矩陣、平方項係數與指定新座標。"),
("16-orthogonal-congruence","orthogonal_congruence","congruence","取 y=Qᵀx，xᵀ(QBQᵀ)x 和 yᵀBy 算出相同的正值。","正定矩陣 B、正交矩陣 Q、QBQᵀ 與兩條二次型計算。"),
("17-positive-inverse","inverse_positive","inverse_pd","A⁻¹ 的分母為8；取 y=A⁻¹x 後，兩邊的二次型數值相同。","A=[[3,1],[1,3]]、其逆矩陣與逆矩陣正定性的實算。"),
("18-two-gram-matrices","gram_tall","gram","3×2 的 A 有滿欄秩，因此 AᵀA 正定；AAᵀ 有一個零方向。","同一個三列兩欄矩陣及兩種不同尺寸的 Gram 矩陣。"),
("19-gram-zero-directions","gram_tall","gram_kernel","ker(A) 只有零向量；ker(Aᵀ) 由 (1,-1,1) 生成。","兩個核的基底與 Gram 二次型、變換後長度平方的對照。"),
("20-gram-regularization","gram_regularized","gram_regularized","加入 I/2 後，原本為0與25的特徵值變成1/2與51/2。","秩不足 Gram 矩陣加上 I/2 前後的特徵值柱圖。"),
("21-weighted-inner-product","weighted_geometry","weighted_norm","選 R 使 A=RᵀR，原來的加權內積可由 Rx、Ry 的普通內積算出。","加權內積中的兩向量與乘 R 後的兩向量。"),
("22-spectral-components","spectral_plane","spectral","先把 x 分到兩個正交特徵方向，再分別乘2、5並相加。","x 的兩個正交分量與加權後組成 Ax 的兩個分量。"),
("23-rank-one-projectors","spectral_mixed","projectors","三個外積各取回一個方向；把它們全部相加得到 I。","三個正交單位向量的外積投影矩陣及其總和。"),
("24-spectral-mixed","spectral_mixed","spectral","倍率 -8、0、27 分別反向放大、消去、正向放大各自的分量。","三維譜分解的 U、D、A、投影分量與最終 Ax。"),
("25-spectral-power","spectral_power","spectral_power","四次方將倍率換成4096、0、531441；直接連乘與譜分解得到同一矩陣。","A 的四次方、對角倍率四次方與譜分解重建。"),
("26-symmetric-cube-root","spectral_cube","spectral_root","把 -8、0、27 換成 -2、0、3，得到對稱矩陣 C，且 C³=A。","原倍率、實立方根倍率、對稱根 C 與 C³。"),
("27-real-cube-root-values","spectral_cube","root_values","負、零、正三個倍率分別對應到負、零、正的實立方根。","-8、0、27 與其實立方根 -2、0、3 的柱圖。"),
("28-spectral-polynomial","spectral_polynomial","spectral_polynomial","f(t)=t²-3t+2 在兩個特徵值2、5上取值0、12。","矩陣多項式在原矩陣與特徵倍率上計算的相同結果。"),
("29-cayley-hamilton","spectral_characteristic","spectral_characteristic","f(t)=-t³+19t²+216t，代回 A 後得到零矩陣。","特徵多項式係數與 f(A) 的精確零矩陣。"),
("30-repeated-eigenspace","repeated_projectors","repeated_projectors","在特徵值2的二維空間內旋轉，單支方向的投影改變，整個空間的投影相同。","重複特徵值空間換正交基底前後的單支投影與合併投影。"),
("31-unit-outer-product","unit_projection","unit_projection","u=(1/3,2/3,2/3) 是單位向量，uuᵀ 直接給出投影矩陣。","三維單位方向的外積、投影矩陣與對 (3,0,0) 的投影。"),
("32-nonunit-projection","nonunit_projection","unit_projection","u=(1,2) 的長度平方為5，因此用 uuᵀ/5 取回正確投影。","非單位方向 (1,2) 的原外積、除以5的投影矩陣與投影結果。")
]
def build(data_path,outdir):
    cases=load_cases(data_path);outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True);manifest=[]
    from PIL import Image
    for key,case,renderer,caption,alt in META:
        fig=render(cases[case],renderer);p=outdir/(key+".png");fig.savefig(p,dpi=130,bbox_inches="tight");plt.close(fig)
        with Image.open(p) as im:w,h=im.size
        manifest.append({"key":key,"case":case,"renderer":renderer,"path":p.as_posix(),"width":w,"height":h,"caption":caption,"alt":alt})
    (outdir/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return manifest
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--data",default="output/"+LESSON+"/main/results.json");parser.add_argument("--output",default="assets/diagrams/"+LESSON)
    args=parser.parse_args();manifest=build(args.data,args.output)
    print(json.dumps({"status":"rendered","images":len(manifest),"manifest":str(Path(args.output)/"manifest.json")},ensure_ascii=False))
