"""Figures rendered only from saved exact coordinate-map packets."""
from pathlib import Path
from fractions import Fraction
import json,math,argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

LESSON="coordinates-and-linear-maps-exercises-2021"
for name in ("Microsoft JhengHei","Noto Sans CJK TC","Microsoft YaHei","DejaVu Sans"):
    if any(f.name==name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"]=[name,"DejaVu Sans"];break
plt.rcParams.update({"axes.unicode_minus":False,"figure.facecolor":"#f6f8fc",
    "axes.facecolor":"white","font.size":13,"savefig.facecolor":"#f6f8fc"})
BLUE="#2468ad";RED="#bf4059";GREEN="#15836b";GOLD="#ab7213";INK="#23374e";GREY="#687b8d"
COLORS=[BLUE,RED,GREEN,GOLD]

def from_packet(p):
    return dict(kind=p["kind"],facts={k:str(v) if not isinstance(v,(bool,list)) else v for k,v in p["facts"].items()},
        matrices={k:np.array(m.tolist(),dtype=float).reshape(m.shape) for k,m in p["matrices"].items()},
        labels={k:[[str(m[i,j]) for j in range(m.cols)] for i in range(m.rows)] for k,m in p["matrices"].items()})

def load_cases(path):
    data=json.loads(Path(path).read_text(encoding="utf-8"))
    return {name:dict(kind=p["kind"],facts=p["facts"],
        matrices={k:np.array([[float(Fraction(x)) for x in row] for row in m["data"]]).reshape(m["shape"]) for k,m in p["matrices"].items()},
        labels={k:m["data"] for k,m in p["matrices"].items()}) for name,p in data["cases"].items()}

def canvas(title,rows=1,cols=3,figsize=None):
    fig,axs=plt.subplots(rows,cols,figsize=figsize or (5.0*cols,4.8*rows),squeeze=False)
    fig.suptitle(title,fontsize=21,fontweight="bold",color=INK,y=.97)
    fig.subplots_adjust(left=.055,right=.96,bottom=.16 if rows==1 else .09,
        top=.79 if rows==1 else .88,wspace=.27,hspace=.45)
    return fig,axs.ravel()

def footer(fig,text):
    fig.text(.5,.025,text,ha="center",va="bottom",fontsize=13,color=INK)

def matrix(ax,d,key,title=None):
    a=d["matrices"][key];ax.axis("off");ax.set_title(title or key,fontsize=15,color=INK,pad=12)
    if not a.size:
        ax.text(.5,.5,f"{a.shape[0]} × {a.shape[1]}\n空矩陣",ha="center",va="center",fontsize=16,color=GREY);return
    labels=d["labels"][key];size=min(18,90/max(5,a.shape[1]),130/max(7,a.shape[0]))
    tab=ax.table(cellText=labels,cellLoc="center",bbox=[.02,.12,.96,.73])
    tab.auto_set_font_size(False);tab.set_fontsize(size)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor("#cbd8e7");cell.set_linewidth(.8)
        cell.set_facecolor("#e8f1fb" if a[r,c]!=0 else "#f4f7fb")
        cell.get_text().set_color(BLUE if a[r,c]!=0 else GREY)
    ax.text(.5,.02,f"{a.shape[0]} × {a.shape[1]}",ha="center",fontsize=11,color=GREY)

def mats(d,keys,title,titles=None,note=""):
    cols=min(3,len(keys));rows=math.ceil(len(keys)/cols)
    fig,axs=canvas(title,rows,cols)
    for ax,k,t in zip(axs,keys,titles or keys):matrix(ax,d,k,t)
    for ax in axs[len(keys):]:ax.axis("off")
    footer(fig,note);return fig

def vt(d,k):
    return "(" + ", ".join(row[0] for row in d["labels"][k]) + ")"

def axes2(ax,title,vectors):
    lim=max(1,max((float(np.max(np.abs(v))) for v in vectors if np.size(v)),default=1))*1.35
    ax.set_title(title,fontsize=15,color=INK,pad=12)
    ax.axhline(0,color="#b9c7d7",lw=.8);ax.axvline(0,color="#b9c7d7",lw=.8)
    ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim);ax.set_aspect("equal");ax.grid(alpha=.18)
    return lim

def arrow(ax,v,color,label,start=None,style="-"):
    v=np.asarray(v).reshape(-1);start=np.zeros(2) if start is None else np.asarray(start).reshape(-1)
    ax.plot([start[0],v[0]],[start[1],v[1]],color=color,lw=2,label=label,linestyle=style)
    if np.linalg.norm(v-start)>1e-12:
        ax.annotate("",xy=v,xytext=start,arrowprops={"arrowstyle":"->","color":color,"lw":2})
    else:ax.scatter(*v,s=40,color=color,zorder=5)

def coordinates(d):
    a=d["matrices"]
    if a["B"].shape!=(2,2):return mats(d,["B","x","coordinates"],"用基底的欄向量還原 x",["基底 B","標準向量 x","座標 [x]B"])
    fig,axs=canvas("同一個向量，可以用不同的係數描述",cols=2,figsize=(12,5.6))
    b=a["B"];v=a["x"].ravel();c=a["coordinates"].ravel()
    axes2(axs[0],"標準座標中的基底與 x",[b,v,a["terms"]])
    arrow(axs[0],b[:,0],BLUE,"第一支基底");arrow(axs[0],b[:,1],RED,"第二支基底")
    arrow(axs[0],v,GREEN,"x")
    first=a["terms"][:,0]
    axs[0].plot([0,first[0],v[0]],[0,first[1],v[1]],"--",color=GOLD,lw=1.8,label="按係數相加")
    axes2(axs[1],"B 座標中的係數",[c,np.eye(2)])
    arrow(axs[1],c,GREEN,"[x]B")
    for ax in axs:ax.legend(loc="best",fontsize=10)
    footer(fig,f"x = {vt(d,'x')}；[x]B = {vt(d,'coordinates')}");return fig

def change(d):
    return mats(d,["B","C","change","a","x","b"],"先還原向量，再讀成新座標",
        ["來源基底 B","目的基底 C","C⁻¹B","來源座標 a","共同向量 x","目的座標 b"],
        "B a = x = C b；b = C⁻¹B a")

def augmented(d):
    return mats(d,["augmented","rref","change"],"一次消去，求出所有基底向量的新座標",
        ["增廣矩陣 [C | B]","消去後 [I | C⁻¹B]","換座標矩陣"],"每一欄都在解 C z = 一支來源基底")

def scaled(d):
    return mats(d,["B","D","C","a","scales","b"],"基底乘倍率，座標除以相同倍率",
        ["原基底 B","縮放矩陣 D","新基底 BD","舊座標","各基底倍率","新座標"],"各倍率非零；D⁻¹ a 還原同一個向量")

def sum_first(d):
    return mats(d,["B","E","C","a","inverse_E","b"],"把第一支基底改成所有基底的總和",
        ["原基底","欄組合矩陣 E","新基底 BE","原座標 a","E⁻¹","新座標"],"第一個係數保留；其餘係數減去 a₁")

def reordered(d):
    return mats(d,["permutation","a","b"],"基底換順序，座標跟著換位置",
        ["欄排列矩陣","原座標","新座標"],"座標的每個位置，都對應同位置的基底向量")

def nonbasis(d):
    return mats(d,["B","a","other_coordinates","kernel_direction","x","other_x"],"沿核方向改寫生成係數",
        ["生成矩陣 B","第一組係數","另一組係數","核方向","第一組的結果","另一組的結果"],
        f"rank = {d['facts']['rank']}；係數是否唯一：{d['facts']['unique']}")

def outputs(d):
    return mats(d,["B","Y","A"],"先指定基底輸出，就能組出整個線性映射",
        ["輸入基底 B","指定輸出 Y","標準矩陣 YB⁻¹"],
        f"輸出可以重複或相依；rank = {d['facts']['rank']}")

def path(d):
    fig=plt.figure(figsize=(11.5,6.7));ax=fig.add_axes([.03,.08,.94,.80]);ax.axis("off")
    fig.suptitle("沿兩條路，都到相同的輸出座標",fontsize=22,color=INK,y=.96,fontweight="bold")
    nodes=[(.18,.78,"輸入座標 a\n"+vt(d,"a")),(.82,.78,"輸出座標\n"+vt(d,"output_coordinates")),
           (.18,.19,"標準向量 x\n"+vt(d,"x")),(.82,.19,"標準輸出 Ax\n"+vt(d,"output"))]
    for x,y,s in nodes:ax.text(x,y,s,ha="center",va="center",fontsize=16,color=INK,
        bbox=dict(boxstyle="round,pad=.7",facecolor="#e8f1fb",edgecolor="#a9c1dd"))
    routes=[((.33,.78),(.67,.78),"M = C⁻¹AB",(.5,.87)),((.18,.63),(.18,.35),"B",(.12,.49)),
        ((.33,.19),(.67,.19),"A",(.5,.28)),((.82,.35),(.82,.63),"C⁻¹",(.89,.49))]
    for start,end,s,pos in routes:
        ax.annotate("",xy=end,xytext=start,arrowprops={"arrowstyle":"->","lw":2.6,"color":BLUE})
        ax.text(*pos,s,ha="center",va="center",fontsize=16,color=BLUE)
    footer(fig,"左側用 B 還原輸入向量，右側用 C⁻¹ 讀取輸出座標");return fig

def operator(d):
    return mats(d,["A","B","M"],"把映射放進一組新的座標系",
        ["標準矩陣 A","基底 B","B⁻¹AB"],"第 j 欄記錄 A bⱼ 在 B 基底下的座標")

def identity(d):
    return mats(d,["B","C","M"],"恆等映射採兩組基底時，矩陣負責換座標",
        ["輸入基底 B","輸出基底 C","表示矩陣 C⁻¹B"],"輸入與輸出採同一組基底時，這個矩陣就是 I")

def similarity(d):
    return mats(d,["M","S","A"],"同一個算子，換一組基底來描述",
        ["新座標中的矩陣 M","基底 S","標準矩陣 SMS⁻¹"],
        f"共同 trace = {d['facts']['trace']}；共同 det = {d['facts']['determinant']}")

def line(d):
    a=d["matrices"];u=a["direction"].ravel();x=a["x"].ravel();y=a["reflected"].ravel();p=a["parallel"].ravel()
    fig,axs=canvas("沿軸分量保留，垂直分量反向",cols=2,figsize=(12,5.8))
    lim=axes2(axs[0],"標準座標中的直線反射",[x,y,u,p])
    un=u/np.linalg.norm(u);axs[0].plot([-lim*un[0],lim*un[0]],[-lim*un[1],lim*un[1]],color=GREY,lw=1.4,label="反射軸")
    arrow(axs[0],x,BLUE,"輸入 x");arrow(axs[0],y,RED,"反射後 Hx");arrow(axs[0],p,GREEN,"沿軸分量")
    axs[0].plot([x[0],y[0]],[x[1],y[1]],"--",color=GOLD,label="垂直方向")
    axs[0].legend(loc="upper left",fontsize=10)
    matrix(axs[1],d,"reflection","標準反射矩陣 H")
    footer(fig,f"x = {vt(d,'x')}；Hx = {vt(d,'reflected')}；det(H) = {d['facts']['determinant']}");return fig

def affine(d):
    a=d["matrices"]
    if a["x"].shape[0]!=2:return mats(d,["linear_part","translation","reflected"],"平移反射軸後，加入固定平移量")
    n=a["normal"].ravel();x=a["x"].ravel();y=a["reflected"].ravel();z=a["zero_image"].ravel()
    offset=float(Fraction(str(d["facts"]["plane_offset"])));q=offset*n/np.dot(n,n);u=np.array([-n[1],n[0]]);u/=np.linalg.norm(u)
    fig,axs=canvas("反射軸的位置也會進入輸出公式",cols=2,figsize=(12,5.8))
    lim=axes2(axs[0],"反射軸 nᵀx = d",[x,y,z,q])
    end=np.array([q-lim*u,q+lim*u]);axs[0].plot(end[:,0],end[:,1],color=GREY,label="反射軸")
    arrow(axs[0],x,BLUE,"輸入");arrow(axs[0],y,RED,"反射後");arrow(axs[0],z,GREEN,"原點的映像")
    axs[0].legend(loc="upper left",fontsize=10)
    matrix(axs[1],d,"translation","固定平移量")
    footer(fig,f"F(0) = {vt(d,'zero_image')}；線性：{d['facts']['linear']}");return fig

def plane_plot(ax,d,mode="projection"):
    a=d["matrices"];n=a["normal"].ravel();w=a["W"];v=a["x"].ravel()
    out=a["projected" if mode=="projection" else "reflected"].ravel()
    vectors=[v,out,a["projected"].ravel(),w[:,0],w[:,1]]
    lim=max(1,max(float(np.max(np.abs(z))) for z in vectors))*1.25
    u=w[:,0]/np.linalg.norm(w[:,0]);v2=np.cross(n,u);v2/=np.linalg.norm(v2)
    s,t=np.meshgrid(np.linspace(-lim,lim,9),np.linspace(-lim,lim,9))
    surface=u[:,None,None]*s+v2[:,None,None]*t
    ax.plot_surface(*surface,color="#91b7d5",alpha=.18,linewidth=0)
    handles=[]
    plotted=[(a["x"].ravel(),BLUE,"輸入 x"),(out,RED,"投影 Px" if mode=="projection" else "反射 Hx")]
    if mode=="reflection":
        plotted.append((a["projected"].ravel(),GREEN,"平面內分量"))
    for vec,c,label in plotted:
        ax.quiver(0,0,0,*vec,color=c,linewidth=2.3,arrow_length_ratio=.09)
        ax.scatter(*vec,color=c,s=24)
        handles.append(Line2D([0],[0],color=c,lw=2.5,label=label))
    p=a["projected"].ravel();x=a["x"].ravel()
    ax.plot([x[0],out[0]],[x[1],out[1]],[x[2],out[2]],"--",color=GOLD,lw=1.5)
    ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim);ax.set_zlim(-lim,lim);ax.set_box_aspect((1,1,1))
    ax.set_xlabel("x");ax.set_ylabel("y");ax.set_zlabel("z")
    ax.view_init(elev=24,azim=-53);ax.legend(handles=handles,loc="upper left",fontsize=10)
    ax.set_title("平面 nᵀx = 0",fontsize=15,pad=13,color=INK)

def plane(d,mode="projection"):
    fig=plt.figure(figsize=(12.5,6.3));fig.suptitle("保留平面內分量，去掉法向分量" if mode=="projection" else "保留平面內分量，把法向分量反向",
        fontsize=21,color=INK,y=.965,fontweight="bold")
    ax=fig.add_subplot(1,2,1,projection="3d");ax2=fig.add_subplot(1,2,2)
    fig.subplots_adjust(top=.82,bottom=.13,left=.02,right=.97,wspace=.22)
    plane_plot(ax,d,mode);matrix(ax2,d,mode,"投影矩陣 P" if mode=="projection" else "反射矩陣 H")
    key="projected" if mode=="projection" else "reflected"
    footer(fig,f"x = {vt(d,'x')}；結果 = {vt(d,key)}");return fig

def plane_basis(d):
    return mats(d,["G","gram","inverse_G"],"平面內兩支方向，加上一支法向量",
        ["適合平面的基底 G","GᵀG","G⁻¹"],
        f"det(G) = {d['facts']['determinant_G']}；平面內的兩支方向可以不互相垂直")

def plane_coordinates(d):
    return mats(d,["coordinates","projection_diagonal","projection_coordinates","coordinates","reflection_diagonal","reflection_coordinates"],
        "同一組座標，投影與反射只改第三個分量",
        ["原座標","投影的座標矩陣","投影座標","原座標","反射的座標矩陣","反射座標"])

def metric(d):
    a=d["matrices"]
    if a["B"].shape!=(2,2):return mats(d,["B","gram","a"],"用 Gram 矩陣在座標中計算內積",
        ["基底","BᵀB","座標"],f"實際內積 = {d['facts']['physical_dot']}")
    fig,axs=canvas("用 BᵀB，從座標算出實際內積",cols=2,figsize=(12,5.6))
    for ax,keys,title in [(axs[0],["a","b"],"座標向量"),(axs[1],["x","y"],"標準空間中的實際向量")]:
        vectors=[a[k].ravel() for k in keys];axes2(ax,title,vectors)
        arrow(ax,vectors[0],BLUE,keys[0]);arrow(ax,vectors[1],RED,keys[1]);ax.legend(fontsize=11)
    footer(fig,f"aᵀb = {d['facts']['coordinate_dot']}；(Ba)ᵀ(Bb) = aᵀ(BᵀB)b = {d['facts']['physical_dot']}");return fig

def adapted(d):
    return mats(d,["B","D","A","x","output_coordinates","output"],
        "沿選定基底的每個方向，分別乘上倍率",
        ["基底 B","各方向倍率 D","標準矩陣 BDB⁻¹","標準輸入","輸出座標","標準輸出"],
        f"A²=A：{d['facts']['idempotent']}；Aᵀ=A：{d['facts']['symmetric']}")

def columns(d):
    return mats(d,["Y","inverse_C","M"],"先算每支基底的輸出，再翻成輸出座標",
        ["標準輸出 AB","輸出座標轉換 C⁻¹","逐欄得到 C⁻¹AB"])

def recover(d):
    return mats(d,["C","M","inverse_B","A"],"從座標矩陣還原標準映射",
        ["還原輸出：C","座標中的映射：M","讀取輸入座標：B⁻¹","標準矩陣 CMB⁻¹"],
        "輸入 x 依序經過 B⁻¹、M、C")

def composition(d):
    return mats(d,["M","N","product","a","middle_coordinates","output_coordinates"],
        "中間基底相同時，矩陣可以直接相乘",
        ["第一個映射 M","第二個映射 N","組合 NM","輸入座標","中間座標 Ma","輸出座標 NMa"])

def mismatch(d):
    return mats(d,["M","bridge","N_other","wrong_product","corrected_product","direct"],
        "中間換了基底，就補上一個座標轉換",
        ["前段矩陣","中間轉換 E⁻¹C","後段矩陣","直接相乘","補入轉換後","標準路徑的結果"],
        "後段先讀 E 座標；前段輸出 C 座標，所以中間乘 E⁻¹C")

def linearity(d):
    return mats(d,["M","N","sum_rep","scaled_rep","sum_of_reps","scaled_matrix"],
        "固定同一對基底，再做相加與純量倍數",
        ["T 的矩陣","U 的矩陣","T+U 的矩陣","sT 的矩陣","兩矩陣相加","s 乘矩陣"],
        f"s = {d['facts']['scalar']}")

def inverse(d):
    return mats(d,["M","inverse_rep","inverse_M","b","input_coordinates","returned"],
        "把輸入與輸出基底互換，反映射由 M⁻¹ 給出",
        ["原映射 M","B⁻¹A⁻¹C","直接計算 M⁻¹","給定輸出座標","找回輸入座標","再作用一次"])

def kernels(d):
    return mats(d,["M","kernel_coordinates","kernel_mapped","A","kernel_residual","image_mapped"],
        "把核的座標基底還原到標準空間",
        ["座標矩陣 M","ker(M) 的基底","B 乘核座標","標準矩陣 A","A 作用後的零矩陣","像的標準基底"],
        f"rank = {d['facts']['rank']}；nullity = {d['facts']['nullity']}")

def powers(d):
    return mats(d,["power_standard","power_coordinates","transformed_power"],
        "反覆作用時，中間的基底轉換彼此抵消",
        ["A 的次方","M 的次方","B⁻¹ Aᵏ B"],f"k = {d['facts']['exponent']}")

RENDERERS={f.__name__:f for f in [coordinates,change,augmented,scaled,sum_first,reordered,nonbasis,
    outputs,path,operator,identity,similarity,line,affine,plane,plane_basis,plane_coordinates,metric,
    adapted,columns,recover,composition,mismatch,linearity,inverse,kernels,powers]}

META=[
("01-coordinate-arrows","coordinates_2d","coordinates","基底與座標","標準空間中的向量 (5,−1)，在這組基底下的座標是 (2,3)。"),
("02-coordinate-change","coordinate_change","change","換座標的兩段路","從 B 座標先還原 (5,−1)，再用 C 基底讀成 (6,−7)。"),
("03-augmented-columns","coordinate_change","augmented","增廣矩陣求轉換","把 C 與 B 並排消去，就同時求出 B 的每支向量在 C 中的座標。"),
("04-scale-basis","basis_scaling","scaled","縮放基底","兩個倍率為 2 與 −3，座標由 (2,3) 改成 (1,−1)。"),
("05-sum-first-basis","basis_sum","sum_first","改寫第一支基底","原座標 (2,−1,4) 改成 (2,−3,2)，共同向量保持原樣。"),
("06-basis-order","basis_order","reordered","基底順序","把基底順序改成第三、第一、第二支，係數也跟著換成 (4,2,−1)。"),
("07-dependent-generators","nonbasis","nonbasis","相依生成向量","兩欄成比例時，沿核方向改係數，還原的向量仍相同。"),
("08-prescribed-outputs","basis_outputs","outputs","指定基底輸出","兩支基底都送到 (2,1)，仍會決定唯一的線性映射。"),
("09-rectangular-outputs","rectangular_outputs","outputs","不同維度的輸出","二維輸入基底可以送到三維；各指定輸出排成 Y，再乘 B⁻¹。"),
("10-operator-route","operator","path","映射與座標的兩條路","先做標準映射再換座標，與先在座標中作用會得到相同結果。"),
("11-identity-two-bases","identity_mixed","identity","恆等映射的兩組基底","向量保持原樣，輸入與輸出使用不同基底時，矩陣為 C⁻¹B。"),
("12-similar-operators","similarity","similarity","相似表示","新基底 S 把 M 與 SMS⁻¹ 接起來，兩者的跡與行列式相同。"),
("13-line-reflection","line_reflection","line","直線反射","反射軸沿 (2,1)，輸入 (1,3) 的沿軸分量保留，垂直分量反向。"),
("14-affine-reflection","affine_reflection","affine","移動反射軸","關於 x=2 的反射會把原點送到 (4,0)，公式多出固定平移量。"),
("15-plane-basis","plane_official","plane_basis","適合平面的基底","前兩欄位於平面，第三欄是法向量；det(G)=14，G 可逆。"),
("16-plane-projection","plane_official","plane","平面投影","把 (2,1,0) 投影到 x+2y−3z=0，得到 (12/7,3/7,6/7)。"),
("17-plane-reflection","plane_official","plane_reflection","平面反射","同一輸入反射後為 (10/7,−1/7,12/7)，中點恰是投影點。"),
("18-plane-coordinates","plane_official","plane_coordinates","座標中的投影與反射","投影把第三個座標改成零；反射把第三個座標改成相反數。"),
("19-coordinate-inner-product","metric","metric","座標與內積","兩個座標向量的普通內積為零，但實際向量的內積是 3；用 BᵀB 連回幾何。"),
("20-oblique-projection","oblique","adapted","沿指定方向投影","在斜基底中刪除第二個座標，會沿第二支基底的方向壓到第一支方向。"),
("21-official-101-route","official_101","path","第 101 題的向量路徑","把原題三維輸入沿兩條路計算，得到相同的二維輸出座標。"),
("22-official-101-columns","official_101","columns","第 101 題逐欄計算","先求 AB，再左乘 C⁻¹，得到兩列分別為 (−2,14,−16) 與 (2,−8,10)。"),
("23-official-102-recover","official_102d","recover","第 102(d) 題還原","依序相乘 C、M、B⁻¹，標準矩陣為兩列 (−1,15/2,1/2) 與 (−1,12,0)。"),
("24-composition","composition","composition","組合映射","第一段輸出與第二段輸入都採 C 座標，兩個表示矩陣依作用順序相乘。"),
("25-middle-basis","mismatch","mismatch","中間基底轉換","兩段採不同中間基底時，插入 E⁻¹C，便能與標準座標路徑對上。"),
("26-inverse-map","inverse_mixed","inverse","反映射","反映射從 C 座標回到 B 座標，其矩陣恰為原表示矩陣的逆。"),
("27-linearity","linearity","linearity","表示矩陣的線性性","相同輸入輸出基底下，相加與純量倍數可以直接在表示矩陣上做。"),
("28-kernel-coordinates","kernel_coordinates","kernels","核空間的座標","座標矩陣的核經 B 還原後，標準矩陣 A 仍把每支向量送到零。"),
("29-repeated-action","operator_power","powers","反覆作用","三次作用的座標矩陣等於 (B⁻¹AB)³，也等於 B⁻¹A³B。")
]

def render(d,name=None):
    name=name or d["kind"]
    if name=="plane_reflection":return plane(d,"reflection")
    if name in ("representation","recover_path"):name="path"
    if name=="inverse_map":name="inverse"
    return RENDERERS[name](d)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data",default="output/"+LESSON+"/main/results.json")
    ap.add_argument("--out",default="assets/diagrams/"+LESSON);args=ap.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);cases=load_cases(args.data);manifest=[]
    from PIL import Image
    for slug,case,kind,title,caption in META:
        fig=render(cases[case],kind);path=out/(slug+".png")
        fig.savefig(path,dpi=120,bbox_inches="tight");plt.close(fig)
        with Image.open(path) as im:width,height=im.size
        manifest.append(dict(key=slug,case=case,renderer=kind,path=path.as_posix(),width=width,height=height,
            title=title,caption=caption,alt=caption))
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"manifest":str(out/"manifest.json")},ensure_ascii=False))
if __name__=="__main__":main()
