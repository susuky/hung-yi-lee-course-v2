"""Exact-data figures for eigenbasis exercises."""
from pathlib import Path
import argparse,json,math,textwrap
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
LESSON="eigenbasis-diagonalization-exercises-2021"
for family in ("Microsoft JhengHei","Noto Sans CJK TC","Microsoft YaHei","DejaVu Sans"):
    if any(f.name==family for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"]=[family,"DejaVu Sans"];break
plt.rcParams.update({"axes.unicode_minus":False,"figure.facecolor":"#f6f8fc",
    "axes.facecolor":"white","font.size":13,"savefig.facecolor":"#f6f8fc"})
BLUE="#2468ad";RED="#bf4059";GREEN="#15836b";GOLD="#ab7213";INK="#23374e";GREY="#687b8d"
COLORS=[BLUE,RED,GREEN,GOLD,"#7758a6"]

def from_packet(p):
    return {"kind":p["kind"],"facts":p["facts"],
        "matrices":{k:np.array([float(v.evalf()) for v in M]).reshape(M.rows,M.cols) for k,M in p["matrices"].items()},
        "labels":{k:[[str(M[i,j]) for j in range(M.cols)] for i in range(M.rows)] for k,M in p["matrices"].items()}}
def load_cases(path):
    raw=json.loads(Path(path).read_text(encoding="utf-8"))
    return {name:{"kind":p["kind"],"facts":p["facts"],
        "matrices":{k:np.array([float(sp.sympify(v)) for row in m["data"] for v in row]).reshape(m["shape"]) for k,m in p["matrices"].items()},
        "labels":{k:m["data"] for k,m in p["matrices"].items()}} for name,p in raw["cases"].items()}
def yes(x):return "是" if x else "否"
def canvas(title,rows=1,cols=3,figsize=None):
    fig,axs=plt.subplots(rows,cols,figsize=figsize or (5.1*cols,4.7*rows),squeeze=False)
    fig.suptitle(title,fontsize=21,fontweight="bold",color=INK,y=.97)
    fig.subplots_adjust(left=.055,right=.965,bottom=.17 if rows==1 else .10,
        top=.79 if rows==1 else .88,wspace=.28,hspace=.43)
    return fig,axs.ravel()
def footer(fig,text):
    fig.text(.5,.025,"\n".join(textwrap.wrap(str(text),width=88)),ha="center",va="bottom",fontsize=12,color=INK)
def matrix(ax,d,key,title=None):
    a=d["matrices"][key];ax.axis("off");ax.set_title(title or key,fontsize=15,color=INK,pad=12)
    if not a.size:
        ax.text(.5,.5,f"{a.shape[0]} × {a.shape[1]}\n空矩陣",ha="center",va="center",fontsize=16,color=GREY);return
    labels=[[s.replace("**","^") for s in row] for row in d["labels"][key]]
    longest=max(len(v) for row in labels for v in row)
    size=min(18,95/max(5,a.shape[1]),135/max(7,a.shape[0]),155/max(8,longest))
    tab=ax.table(cellText=labels,cellLoc="center",bbox=[.02,.12,.96,.73])
    tab.auto_set_font_size(False);tab.set_fontsize(size)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor("#cbd8e7");cell.set_linewidth(.8)
        cell.set_facecolor("#e8f1fb" if abs(a[r,c])>1e-14 else "#f4f7fb")
        cell.get_text().set_color(BLUE if abs(a[r,c])>1e-14 else GREY)
    ax.text(.5,.02,f"{a.shape[0]} × {a.shape[1]}",ha="center",fontsize=11,color=GREY)
def mats(d,keys,title,titles=None,note=""):
    cols=min(3,len(keys));rows=math.ceil(len(keys)/cols)
    fig,axs=canvas(title,rows,cols)
    for ax,key,title in zip(axs,keys,titles or keys):matrix(ax,d,key,title)
    for ax in axs[len(keys):]:ax.axis("off")
    footer(fig,note);return fig
def vec(d,key):
    return "("+", ".join(row[0] for row in d["labels"][key])+")"
def axes2(ax,title,vectors):
    lim=max(1,max((np.max(np.abs(v)) for v in vectors if np.size(v)),default=1))*1.25
    ax.set_title(title,fontsize=15,color=INK,pad=12);ax.set_aspect("equal")
    ax.axhline(0,color="#b9c7d7",lw=.8);ax.axvline(0,color="#b9c7d7",lw=.8)
    ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim);ax.grid(alpha=.18)
    return lim
def arrow(ax,v,color,label,style="-",lw=2):
    v=np.asarray(v).ravel()
    ax.plot([0,v[0]],[0,v[1]],style,color=color,lw=lw,label=label)
    if np.linalg.norm(v)>1e-12:ax.annotate("",xy=v,xytext=(0,0),arrowprops={"arrowstyle":"->","color":color,"lw":lw})
    ax.scatter(*v,color=color,s=22,zorder=4)

def eigen_directions(d):
    a=d["matrices"]
    if a["A"].shape!=(2,2):
        return mats(d,["P","D","AP","PD"],"每支基底的輸出，等於該方向乘上倍率",["特徵基底 V","倍率 D","AV","VD"])
    fig,axs=canvas("沿特徵方向，各自乘上對應倍率",cols=2,figsize=(12,5.8))
    P=a["P"];D=a["D"]
    for j,ax in enumerate(axs):
        v=P[:,j];w=D[j,j]*v
        axes2(ax,f"第 {j+1} 個方向；倍率 "+d["labels"]["D"][j][j],[v,w])
        arrow(ax,v,BLUE,"原方向",style="--",lw=3);arrow(ax,w,RED,"作用後",lw=1.7)
        ax.legend(loc="best",fontsize=11)
    footer(fig,"方向向量可以縮放；配對的特徵值保持原樣。");return fig
def eigen_route(d):
    a=d["matrices"]
    if a["A"].shape!=(2,2):
        return mats(d,["P","D","A","coordinates","x","Ax"],"先換到特徵座標，再逐項乘倍率",
            ["特徵基底 V","倍率 D","A=VDV⁻¹","輸入座標","標準輸入","標準輸出"])
    fig,axs=canvas("同一個作用，在兩組座標中計算",cols=2,figsize=(12,5.8))
    for ax,keys,title in [(axs[0],["x","Ax"],"標準空間"),(axs[1],["coordinates","output_coordinates"],"特徵座標")]:
        axes2(ax,title,[a[k] for k in keys])
        arrow(ax,a[keys[0]],BLUE,"作用前",style="--",lw=3)
        arrow(ax,a[keys[1]],RED,"作用後",lw=1.7);ax.legend(loc="best",fontsize=11)
    footer(fig,f"x={vec(d,'x')}；Ax={vec(d,'Ax')}");return fig
def eigen_power(d):
    return mats(d,["A_power","diagonal_power","power_output"],"把每個特徵倍率提升到指定次方",
        ["直接計算 A^k","V D^k V⁻¹","A^k x"],
        "k=0 時，各個倍率的零次方組成單位矩陣。")

def eigen_columns(d):
    return mats(d,["P","AP","PD"],"把所有特徵向量排成欄，就得到 AV=VD",
        ["特徵基底 V","逐欄作用 AV","逐欄縮放 VD"])
def similarity(d):
    return mats(d,["A","S","B","P","transported_basis","diagonal_B"],"換座標時，把整組特徵基底一起搬過去",
        ["原矩陣 A","換座標矩陣 P","B=P⁻¹AP","A 的特徵基底 V","B 的特徵基底 P⁻¹V","共同對角矩陣 D"],
        "A 與 B 的特徵值及各特徵空間維度相同。")
def cube_root(d):
    return mats(d,["D","root_diagonal","A","C","C_squared","C_cubed"],"先對各個特徵值取實立方根",
        ["A 的各方向倍率","每個倍率的實立方根","原矩陣 A","立方根 C","C²","C³"],
        "直接乘三次，回到原矩陣 A。")
def root_values(d):
    a=d["matrices"];lam=np.diag(a["D"]);roots=np.diag(a["root_diagonal"]);n=len(lam)
    fig,axs=canvas("負數、零與正數，都有實立方根",cols=2,figsize=(12,5.8))
    for ax,vals,title in [(axs[0],lam,"原來的特徵值"),(axs[1],roots,"立方根的各方向倍率")]:
        ax.bar(np.arange(n),vals,color=[COLORS[i%len(COLORS)] for i in range(n)])
        ax.axhline(0,color=GREY,lw=.8);ax.set_xticks(np.arange(n),[str(i+1) for i in range(n)])
        ax.set_xlabel("同一支特徵向量");ax.set_title(title,fontsize=15,color=INK,pad=12);ax.grid(axis="y",alpha=.18)
        lo=min(0,float(min(vals)));hi=max(0,float(max(vals)));pad=max(1,(hi-lo)*.2);ax.set_ylim(lo-pad,hi+pad)
    footer(fig,"每一欄的配對保持原來順序；負倍率的實立方根也為負。");return fig
def cube_alternatives(d):
    note="兩個根不同，但各自三次相乘都得到 A。" if d["facts"]["distinct"] else "此參數下，兩個構造都得到零矩陣。"
    return mats(d,["A","first_root","second_root","first_cube","second_cube"],"直接檢查矩陣立方根",
        ["原矩陣 A","第一個構造","第二個構造","第一個構造的三次方","第二個構造的三次方"],note)
def polynomial(d):
    return mats(d,["A","coefficients","f_A","D","f_D","from_diagonal"],"對角化後，多項式作用在各個倍率上",
        ["原矩陣 A","最高次至常數的係數","直接計算 f(A)","D","f(D)","V f(D) V⁻¹"],
        "f(t) = "+d["facts"]["polynomial"])
def polynomial_values(d):
    a=d["matrices"];lam=np.diag(a["D"]);out=np.diag(a["f_D"]);n=len(lam)
    fig,axs=canvas("同一方向，換成 f(λ) 這個倍率",cols=2,figsize=(12,5.8))
    for ax,vals,title in [(axs[0],lam,"λ"),(axs[1],out,"f(λ)")]:
        ax.bar(np.arange(n),vals,color=[COLORS[i%len(COLORS)] for i in range(n)])
        ax.axhline(0,color=GREY,lw=.8);ax.set_xticks(range(n),[str(i+1) for i in range(n)])
        ax.set_xlabel("特徵方向編號");ax.set_title(title,fontsize=16,color=INK)
        ax.grid(axis="y",alpha=.18)
        lo=min(0,float(min(vals)));hi=max(0,float(max(vals)));pad=max(1,(hi-lo)*.2);ax.set_ylim(lo-pad,hi+pad)
    footer(fig,"f(t) = "+d["facts"]["polynomial"]);return fig
def characteristic(d):
    return mats(d,["A","coefficients","f_A"],"把特徵多項式代回矩陣",
        ["原矩陣 A","係數：最高次到常數","f(A)"],
        "f(t)="+d["facts"]["polynomial"]+"；常數項乘 I。")
def coefficient_map(d):
    c=d["matrices"]["coefficients"].ravel();n=len(c)-1
    fig,axs=canvas("同一排係數，讀出維度、跡與行列式",cols=1,figsize=(10.6,5.1))
    ax=axs[0];ax.axis("off")
    powers=[f"t^{n-i}" if n-i>1 else ("t" if n-i==1 else "常數") for i in range(n+1)]
    tab=ax.table(cellText=[d["labels"]["coefficients"][0]],colLabels=powers,cellLoc="center",bbox=[.02,.37,.96,.43])
    tab.auto_set_font_size(False);tab.set_fontsize(18)
    for (r,j),cell in tab.get_celld().items():
        cell.set_edgecolor("#cbd8e7");cell.set_facecolor("#e8f1fb" if r else "#dce7f5")
        cell.get_text().set_color(INK)
    ax.text(.5,.12,f"tr(A) = {d['facts']['trace']}；det(A) = {d['facts']['determinant']}",ha="center",fontsize=17,color=INK)
    footer(fig,"此處採 f(t)=det(A−tI)；tⁿ⁻¹ 的係數為 (−1)ⁿ⁻¹ tr(A)。");return fig
def reduction(d):
    return mats(d,["A","remainder_coefficients","direct","reduced"],"用低次多項式算出同一個矩陣次方",
        ["A","餘式係數：最高次到常數","直接算 Aᵏ","把餘式代入 A"],
        f"k={d['facts']['power']}；餘式 r(t)="+d["facts"]["remainder"])
def inverse_polynomial(d):
    return mats(d,["A","inverse_from_polynomial","inverse_direct","left_product","right_product"],
        "從特徵多項式整理出 A 的逆",
        ["A","多項式求得的逆","直接求逆","A 乘求得的逆","求得的逆乘 A"],
        "特徵多項式常數項："+str(d["facts"]["constant"]))
def trace_product(d):
    return mats(d,["X","Y","paired_terms","XY","YX"],"把對角和展開成同一批乘積",
        ["X","Y","各項 xᵢⱼ yⱼᵢ","XY","YX"],
        f"tr(XY)={d['facts']['trace_XY']}；tr(YX)={d['facts']['trace_YX']}")
def multiplicity(d):
    keys=["known_geometric","algebraic_candidates"]
    titles=["已知幾何維度（−1 表未指定）","每一列是一組代數重數"]
    count=d["facts"]["candidate_count"]
    for k in range(min(2,count)):keys.append("witness_"+str(k+1));titles.append("可實現的矩陣 "+str(k+1))
    vals=", ".join(d["labels"]["values"][0])
    return mats(d,keys,"先分配總維度，再列出符合條件的重數",titles,
        f"特徵值順序：{vals}；符合條件的重數組數：{count}")
def simultaneous(d):
    return mats(d,["A","B","P","D_A","D_B","commutator"],"同一組基底，讓兩個作用都逐項縮放",
        ["A","B","共同特徵基底 V","V⁻¹AV","V⁻¹BV","AB−BA"],
        "沿每個共同方向，兩次倍率相乘的順序可互換。")
def commuting(d):
    keys=["A","B","commutator"];titles=["A","B","AB−BA"]
    if "joint_vectors" in d["matrices"]:
        keys.append("joint_vectors");titles.append("找到的共同特徵向量")
    if "diagonal_A" in d["matrices"]:
        keys+=["diagonal_A","diagonal_B"];titles+=["共同基底下的 A","共同基底下的 B"]
    return mats(d,keys,"檢查交換性，再找共同特徵基底",titles,
        "AB=BA："+yes(d["facts"]["commuting"])+"；完整實共同特徵基底："+yes(d["facts"]["common_real_eigenbasis"]))
def products(d):
    return mats(d,["AB","BA","commutator"],"直接比較兩個作用的先後順序",["AB","BA","AB−BA"],
        "AB=BA："+yes(d["facts"]["commuting"]))
def repeated_common(d):
    keys=["original_basis","A_in_original_basis","B_in_original_basis"]
    titles=["先選 A 的特徵基底","A 在這組基底下","B 在這組基底下"]
    if "common_basis" in d["matrices"]:
        keys+=["common_basis","diagonal_A","diagonal_B"];titles+=["再選共同特徵基底","共同基底下的 A","共同基底下的 B"]
    else:keys.append("joint_vectors");titles.append("找到的共同特徵向量")
    return mats(d,keys,"在重根空間內，接著處理另一個作用",titles,
        "完整實共同基底："+yes(d["facts"]["common_real_eigenbasis"]))
def invariant_geometry(d):
    a=d["matrices"];W=a["W"];H=a["history"];n=H.shape[0]
    if n!=3 or W.shape[1] not in (1,2):
        keys=["W","AW"]+(["restriction"] if "restriction" in a else ["A"])
        return mats(d,keys,"檢查 W 中向量的作用結果",note="W 不變："+yes(d["facts"]["invariant"]))
    fig=plt.figure(figsize=(12.8,6.6));fig.suptitle("作用後是否仍留在 W："+yes(d["facts"]["invariant"]),fontsize=21,color=INK,y=.96,fontweight="bold")
    ax=fig.add_subplot(1,2,1,projection="3d");ax2=fig.add_subplot(1,2,2)
    fig.subplots_adjust(left=.02,right=.97,top=.81,bottom=.14,wspace=.22)
    lim=max(1,float(np.max(np.abs(H))),float(np.max(np.abs(W))))*1.2
    Q,_=np.linalg.qr(W)
    if W.shape[1]==2:
        s,t=np.meshgrid(np.linspace(-lim,lim,7),np.linspace(-lim,lim,7))
        surf=Q[:,0,None,None]*s+Q[:,1,None,None]*t
        ax.plot_surface(*surf,color="#91b7d5",alpha=.20,linewidth=0)
    else:
        ends=np.array([-lim*Q[:,0],lim*Q[:,0]])
        ax.plot(*ends.T,color=GREY,lw=2,label="W")
    ax.plot(*H,color=GREEN,lw=1.8,marker="o",ms=4,label="x, Ax, A²x, …")
    ax.scatter(*H[:,0],color=RED,s=45,label="起點",zorder=5)
    ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim);ax.set_zlim(-lim,lim);ax.set_box_aspect((1,1,1))
    ax.set_xlabel("x");ax.set_ylabel("y");ax.set_zlabel("z");ax.view_init(elev=23,azim=-55);ax.legend(loc="upper left",fontsize=10)
    matrix(ax2,d,"restriction" if "restriction" in a else "AW","W 內的表示矩陣 T" if "restriction" in a else "A 作用到 W 的各欄")
    footer(fig,"平面／直線表示 W；點依次記錄同一個輸入的反覆作用。");return fig
def restriction(d):
    keys=["W","AW"];titles=["W 的基底欄","A 作用後"]
    if "restriction" in d["matrices"]:
        keys+=["restriction","extended_basis","block_matrix"];titles+=["限制映射 T","把 W 補成全空間基底 Q","Q⁻¹AQ"]
    return mats(d,keys,"用 AW=WT 表示留在 W 內的作用",titles,
        "W 不變："+yes(d["facts"]["invariant"])+"；dim(W)="+str(d["facts"]["dimension"]))
def eigenspace(d):
    return mats(d,["A_minus_lambda_I","basis","A_basis","lambda_basis"],"特徵空間中的每個向量，作用後仍留在其中",
        ["A−λI","核空間基底 W","AW","λW"],
        "λ="+str(d["facts"]["eigenvalue"])+"；空間維度="+str(d["facts"]["dimension"]))
def orbit(d):
    a=d["matrices"];H=a["history"]
    if H.shape[0]!=2:
        return mats(d,["history","rank_history","W"],"把反覆作用得到的向量收進同一個空間",
            ["x、Ax、A²x、…","依序加入後的秩","目前張成空間的基底"],
            "目前張成空間不變："+yes(d["facts"]["invariant"]))
    fig,axs=canvas("每次作用的結果，都放回同一張座標圖",cols=2,figsize=(12.3,5.8))
    axes2(axs[0],"作用次數的軌跡",[H])
    axs[0].plot(H[0],H[1],"-o",color=BLUE,lw=1.8,ms=5)
    for k in range(H.shape[1]):
        axs[0].annotate(str(k),H[:,k],xytext=(5,7 if k%2==0 else -15),textcoords="offset points",
            color=INK,fontsize=10,bbox=dict(facecolor="#f6f8fc",edgecolor="none",alpha=.8,pad=1))
    matrix(axs[1],d,"history","每欄為一次作用後的向量")
    footer(fig,"張成空間維度："+str(d["facts"]["orbit_span_dimension"])+"；目前空間不變："+yes(d["facts"]["invariant"]));return fig
def projectors(d):
    n=d["facts"]["projector_count"];keys=["projector_"+str(i+1) for i in range(n)]
    titles=["λ="+str(d["facts"]["eigenvalues"][i])+" 的分量投影" for i in range(n)]
    keys+=["sum_projectors","weighted_sum"];titles+=["投影總和","依 λ 加權後的總和"]
    return mats(d,keys,"用多項式挑出各個特徵空間",titles,
        "各投影和為 I；按特徵值加權後得到 A。")
def projector_components(d):
    return mats(d,["x","components","reconstructed_x"],"將向量拆到各個特徵空間",
        ["原向量","各特徵空間的分量（逐欄）","把所有分量相加"],
        "特徵值順序："+", ".join(map(str,d["facts"]["eigenvalues"])))
def basis_freedom(d):
    return mats(d,["P","H","new_basis","D","new_coordinates","reconstructed_A"],"更換基底後，直接看新的座標矩陣",
        ["原特徵基底 V","基底內的組合 H","新基底 VH","原 D","H⁻¹DH","還原後的 A"],
        "新座標矩陣仍為對角矩陣："+yes(d["facts"]["new_matrix_diagonal"]))
def invariant_pair(d):
    flags=d["facts"]["invariant"]
    status="、".join(yes(flags[k]) for k in ["W1","W2","sum","intersection"])
    return mats(d,["W1","W2","sum_basis","intersection_basis"],"兩個子空間的和與交集",
        ["第一個空間的基底","第二個空間的基底","兩空間之和","兩空間交集"],
        "維度（第一、第二、和、交）："+str(d["facts"]["dimensions"])
        +"；不變性（同一順序）："+status)
def diagonalizability(d):
    keys=["A","real_eigenvalue_table","real_eigenvectors"];titles=["A","各列：λ、代數重數、幾何重數","找到的實特徵向量"]
    if "diagonal" in d["matrices"]:keys.append("diagonal");titles.append("特徵基底下的矩陣")
    return mats(d,keys,"數一數，特徵向量是否足夠排成基底",titles,
        "實數上可對角化："+yes(d["facts"]["diagonalizable_over_R"]))
RENDERERS={f.__name__:f for f in [eigen_directions,eigen_route,eigen_power,eigen_columns,similarity,cube_root,root_values,cube_alternatives,
    polynomial,polynomial_values,characteristic,coefficient_map,reduction,inverse_polynomial,trace_product,multiplicity,
    simultaneous,commuting,products,repeated_common,invariant_geometry,restriction,eigenspace,orbit,projectors,
    projector_components,basis_freedom,invariant_pair,diagonalizability]}
def render(d,name=None):return RENDERERS[name or d["kind"]](d)

META=[
("01-eigen-directions","eigen_route_2d","eigen_directions","沿特徵方向縮放","兩支方向 (1,−1)、(2,−1) 分別乘上 1、2。"),
("02-eigen-route","eigen_route_2d","eigen_route","標準與特徵座標","輸入的特徵座標為 (2,−1)，作用後成為 (2,−2)。"),
("03-eigen-columns","eigen_route_3d","eigen_columns","逐欄得到 AV=VD","把三支特徵向量排成 V，每一欄都符合 A vⱼ=λⱼvⱼ。"),
("04-transported-basis","similarity_official","similarity","相似矩陣的特徵基底","換座標矩陣 P 把 A 接到 B=P⁻¹AP，新的特徵基底為 P⁻¹V。"),
("05-basis-freedom","basis_freedom","basis_freedom","重根空間內換基底","在特徵值 2 的二維空間內改寫基底，對角倍率仍為 2、2、5。"),
("06-real-cube-root","cube_mixed","cube_root","實矩陣立方根","特徵值 −8、0、27 對應實立方根 −2、0、3；矩陣 C 連乘三次回到 A。"),
("07-root-values","cube_irrational","root_values","非整數立方根","兩個特徵值 2 與 −2 的實立方根互為相反數，方向配對保持原順序。"),
("08-root-alternatives","cube_alternatives","cube_alternatives","兩個立方根","I 與矩陣 [[0,−1],[1,−1]] 都是二階單位矩陣的立方根。"),
("09-polynomial-values","polynomial","polynomial_values","多項式改變倍率","f(t)=t²−3t+2 將特徵值 2、−1 變成 0、6。"),
("10-matrix-polynomial","polynomial","polynomial","逐方向計算 f(A)","直接代入 A 與先算 f(D) 再換回原座標，得到同一個矩陣。"),
("11-constant-polynomial","constant_polynomial","polynomial","常數項乘單位矩陣","常數多項式 f(t)=5 作用到矩陣時，結果為 5I。"),
("12-cayley-hamilton","characteristic_3d","characteristic","特徵多項式代回 A","f(t)=−t³+4t²−t−6；代回 A 後，各項相加得到零矩陣。"),
("13-jordan-polynomial","characteristic_jordan","characteristic","重根的直接代入","A=[[2,1],[0,2]] 滿足 (A−2I)²=0。"),
("14-power-reduction","power_seven","reduction","把高次方降到低次","t⁷ 除以 A 的特徵多項式後，餘式代入 A 與直接計算 A⁷ 相同。"),
("15-inverse-polynomial","inverse","inverse_polynomial","由多項式求逆","特徵多項式的常數項為 −6，可將等式整理成 A 的逆矩陣。"),
("16-trace-products","trace_rectangular","trace_product","相同乘積的兩種加總","X 為 2×3、Y 為 3×2；XY 與 YX 的尺寸不同，對角和都是 3。"),
("17-coefficient-map","characteristic_3d","coefficient_map","係數與跡、行列式","採 det(A−tI) 時，係數為 −1、4、−1、−6，對應 trace 4 與 det −6。"),
("18-review55-a","review55_a","multiplicity","維度條件補齊五維","特徵空間維度 2、至少 1、2 已用滿五維，代數重數只能是 (2,1,2)。"),
("19-review55-b","review55_b","multiplicity","兩組可能重數","可對角化且特徵值 5 的空間維度為 2 時，其餘兩個維度可為 (1,2) 或 (2,1)。"),
("20-common-basis","simultaneous","simultaneous","共同特徵基底","同一組基底讓 A、B 都對角化；逐方向的倍率相乘，AB−BA 為零。"),
("21-repeated-block","repeated_common","repeated_common","重根區塊再選方向","A 的重根空間內，B 仍有一個 2×2 作用；在該空間繼續選基底。"),
("22-commuting-jordan","commuting_jordan","commuting","可交換的 Jordan 例子","I 與 [[1,1],[0,1]] 可交換，但只找到一支共同特徵方向。"),
("23-order-of-products","noncommuting","products","作用順序","對角縮放與交換兩軸的作用相乘後，AB 與 BA 的非對角元素不同。"),
("24-invariant-plane","invariant_plane","invariant_geometry","留在平面內的軌跡","起點 (1,−1,0) 經 A 反覆作用，每個結果仍在 z=0 平面。"),
("25-leaving-plane","noninvariant_plane","invariant_geometry","離開原平面的作用","W=span(e₁,e₃) 中的輸入作用後出現第二分量，軌跡離開原平面。"),
("26-restricted-block","invariant_plane","restriction","限制映射與分塊","W=span(e₁,e₂) 的限制矩陣為 [[2,1],[0,3]]，全矩陣左下區塊為零。"),
("27-eigenspace-invariant","eigenspace_repeat","eigenspace","特徵空間的不變性","特徵值 2 的整個二維空間都滿足 AW=2W。"),
("28-jordan-orbit","orbit_jordan","orbit","多支方向組成的不變空間","從 (0,1) 出發，Jordan 矩陣依次得到 (1,1)、(2,1)、(3,1)、(4,1)。"),
("29-spectral-projectors","projectors","projectors","以多項式選取特徵空間","三個多項式投影加總為 I，按 2、3、−1 加權則還原 A。"),
("30-sum-intersection","invariant_pair","invariant_pair","不變子空間的和與交","xy 平面與 yz 平面的和是三維空間，交集是 y 軸。"),
("31-eigenvector-count","defective","diagonalizability","特徵向量數量","矩陣 [[2,1],[0,2]] 的特徵值 2 有代數重數 2、幾何重數 1。")]
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data",default="output/"+LESSON+"/main/results.json")
    ap.add_argument("--out",default="assets/diagrams/"+LESSON);args=ap.parse_args()
    cases=load_cases(args.data);out=Path(args.out);out.mkdir(parents=True,exist_ok=True);manifest=[]
    from PIL import Image
    for key,case,renderer,title,caption in META:
        fig=render(cases[case],renderer);path=out/(key+".png")
        fig.savefig(path,dpi=120,bbox_inches="tight");plt.close(fig)
        with Image.open(path) as im:width,height=im.size
        manifest.append(dict(key=key,case=case,renderer=renderer,title=title,caption=caption,alt=caption,path=path.as_posix(),width=width,height=height))
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":"rendered","figures":len(manifest),"manifest":str(out/"manifest.json")},ensure_ascii=False))
if __name__=="__main__":main()
