"""Exact-data figures for images, preimages, equalizers and subspace sums."""
from pathlib import Path
import argparse,json
from fractions import Fraction
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from mpl_toolkits.mplot3d import Axes3D

LESSON="subspace-image-preimage-exercises-2021"
for name in ("Microsoft JhengHei","Noto Sans CJK TC","Microsoft YaHei","DejaVu Sans"):
    if any(f.name==name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"]=[name,"DejaVu Sans"];break
plt.rcParams.update({"axes.unicode_minus":False,"figure.facecolor":"#f6f8fc","axes.facecolor":"white","font.size":14,"savefig.facecolor":"#f6f8fc"})
BLUE="#2166ac";RED="#c64a54";GREEN="#19836b";INK="#243449";GREY="#687789";GOLD="#b8861a"

def load_cases(path):
    d=json.loads(Path(path).read_text(encoding="utf-8"));out={}
    for name,p in d["cases"].items():
        out[name]={"kind":p["kind"],"info":p["info"],
            "matrices":{k:np.array([[float(Fraction(x)) for x in row] for row in v["values"]],float).reshape(v["shape"]) for k,v in p["matrices"].items()},
            "labels":{k:v["values"] for k,v in p["matrices"].items()}}
    return out

def from_packet(p):
    return {"kind":p["kind"],"info":p["info"],
        "matrices":{k:np.array(a.tolist(),float).reshape(a.rows,a.cols) for k,a in p["matrices"].items()},
        "labels":{k:[[str(a[r,c]) for c in range(a.cols)] for r in range(a.rows)] for k,a in p["matrices"].items()}}

def canvas(title,rows=1,cols=3,figsize=None):
    fig,axes=plt.subplots(rows,cols,figsize=figsize or (5*cols,4.5*rows),squeeze=False)
    fig.suptitle(title,fontsize=22,fontweight="bold",color=INK,y=.975)
    fig.subplots_adjust(left=.04,right=.97,bottom=.10,top=.82 if rows==1 else .87,wspace=.20,hspace=.52)
    return fig,axes.ravel()

def matrix(ax,d,key,title=None,color=BLUE):
    a=d["matrices"][key];ax.axis("off");ax.set_title(title or key,fontsize=16,color=INK,pad=14)
    if a.shape[0]==0 or a.shape[1]==0:
        ax.text(.5,.5,f"{a.shape[0]} × {a.shape[1]}\n空矩陣",ha="center",va="center",fontsize=18,color=GREY);return
    labels=d["labels"].get(key,[[f"{v:g}" for v in row] for row in a])
    size=min(18,74/max(a.shape[1],4),110/max(a.shape[0],6))
    t=ax.table(cellText=labels,cellLoc="center",bbox=[.02,.16,.96,.69]);t.auto_set_font_size(False);t.set_fontsize(size)
    for (r,c),cell in t.get_celld().items():
        cell.set_edgecolor("#ccd6e2");cell.set_linewidth(.8)
        cell.set_facecolor("#eaf2fb" if a[r,c]!=0 else "#f5f7fa")
        cell.get_text().set_color(color if a[r,c]!=0 else GREY)
    ax.text(.5,.04,f"{a.shape[0]} × {a.shape[1]}",ha="center",va="center",fontsize=12,color=GREY)

def footer(fig,text):
    fig.text(.5,.025,text,ha="center",va="bottom",fontsize=14,color=INK,wrap=True)

def grid(d,keys,titles,title,note):
    cols=2 if len(keys)==4 else 3;rows=(len(keys)+cols-1)//cols
    fig,axs=canvas(title,rows,cols,figsize=(6.2*cols,4.3*rows))
    for ax,key,t in zip(axs,keys,titles):matrix(ax,d,key,t)
    for ax in axs[len(keys):]:ax.axis("off")
    footer(fig,note);return fig

def image(d):
    i=d["info"]
    return grid(d,["A","V","AV","image_basis"],["映射 A","V 的生成向量","全部映後向量 AV","像的一組基底"],
        "把生成向量送進 A，就能生成整個像",
        f"dim(V) {i['dim_V']} = dim(T(V)) {i['dim_image']} + dim(V ∩ ker A) {i['dim_V_intersect_kernel']}")

def axes2(ax,title,lim=3):
    ax.set_title(title,fontsize=16,pad=12,color=INK)
    ax.axhline(0,color="#b0bac7",lw=1);ax.axvline(0,color="#b0bac7",lw=1)
    ax.set_aspect("equal");ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim);ax.grid(alpha=.18)

def arrow(ax,v,label,color,start=None,offset=(8,8),boxed=False):
    v=np.asarray(v).reshape(-1);start=np.zeros(2) if start is None else np.asarray(start).reshape(-1)
    if len(v)!=2:return
    end=start+v
    if np.linalg.norm(v)>0:ax.annotate("",xy=end,xytext=start,arrowprops={"arrowstyle":"->","lw":2.6,"color":color})
    else:ax.scatter([start[0]],[start[1]],s=40,color=color)
    ax.annotate(label,xy=end,xytext=offset,textcoords="offset points",fontsize=12,color=color,bbox={"facecolor":"#f6f8fc","edgecolor":"none","pad":1.6,"alpha":.94} if boxed else None)

def space2(ax,c,label,color,lim):
    if c.shape[1]==0:
        ax.scatter([0],[0],s=55,color=color,label=label+" = {0}")
    elif c.shape[1]==1:
        v=c[:,0];v=v/np.linalg.norm(v);t=np.array([-lim*2,lim*2])
        ax.plot(v[0]*t,v[1]*t,lw=2.5,color=color,label=label)
    else:
        ax.fill([-lim,lim,lim,-lim],[-lim,-lim,lim,lim],color=color,alpha=.09)
        ax.text(.04,.95,label+" = 整個平面",transform=ax.transAxes,va="top",fontsize=12,color=color)

def image_geometry(d):
    m,i=d["matrices"],d["info"]
    if m["A"].shape!=(2,2):return image(d)
    values=np.concatenate([m["input"].ravel(),m["output"].ravel()])
    lim=max(2,float(np.max(abs(values))))*1.35
    fig,axs=canvas("線性映射可以把平面壓成直線或一個點",cols=2,figsize=(13,6))
    axes2(axs[0],"輸入空間 V",lim);space2(axs[0],m["V_basis"],"V",BLUE,lim)
    arrow(axs[0],m["input"],"選定輸入 x",BLUE,(0,0),(7,10),boxed=True)
    axes2(axs[1],"輸出空間 T(V)",lim);space2(axs[1],m["image_basis"],"T(V)",GREEN,lim)
    arrow(axs[1],m["output"],"輸出 Ax",GREEN,(0,0),(7,10),boxed=True)
    for ax in axs:
        h,l=ax.get_legend_handles_labels()
        if h:ax.legend(h,l,loc="lower left",fontsize=11)
    footer(fig,f"輸入子空間 {i['dim_V']} 維 → 像 {i['dim_image']} 維；消去 {i['dim_V_intersect_kernel']} 個方向")
    return fig

def preimage(d):
    i=d["info"]
    return grid(d,["A","W_basis","constraints","preimage_basis"],["A","指定 W 的基底","輸入要滿足 HAx = 0","逆像的一組基底"],
        "先把輸出條件拉回輸入端",
        f"逆像維度 {i['dim_preimage']} = 核維度 {i['dim_kernel_A']} + W 中可達維度 {i['dim_reachable_W']}")

def preimage_plane(d):
    m,i=d["matrices"],d["info"];k=m["preimage_basis"]
    if k.shape[0]!=3 or k.shape[1] not in (1,2):return preimage(d)
    fig=plt.figure(figsize=(14,6.6));fig.suptitle("會落進 W 的所有輸入，形成逆像",fontsize=22,fontweight="bold",color=INK,y=.97)
    ax=fig.add_subplot(121,projection="3d");ax2=fig.add_subplot(122)
    vectors=k.copy()
    for j in range(vectors.shape[1]):vectors[:,j]/=np.linalg.norm(vectors[:,j])
    t=np.linspace(-2,2,17);lim=3
    if vectors.shape[1]==2:
        s,u=np.meshgrid(t,t);p=vectors[:,0,None,None]*s+vectors[:,1,None,None]*u
        ax.plot_surface(p[0],p[1],p[2],color=BLUE,alpha=.28,edgecolor="none")
        lim=max(lim,float(np.max(abs(p)))*1.12)
    else:
        p=vectors[:,0,None]*t;ax.plot(*p,color=BLUE,lw=3,label="逆像")
    kernel=m["kernel_A"]
    if kernel.shape[1]==1:
        v=kernel[:,0]/np.linalg.norm(kernel[:,0]);p=v[:,None]*np.array([-2.8,2.8])
        ax.plot(*p,color=RED,lw=3,label="ker(A)")
    for j in range(k.shape[1]):
        v=k[:,j]
        ax.quiver(0,0,0,*v,color=BLUE,linewidth=2,arrow_length_ratio=.10)
        ax.text(*(v*1.08),f"v{j+1}",color=BLUE,fontsize=12,bbox={"facecolor":"#f6f8fc","edgecolor":"none","pad":1.6,"alpha":.94})
        lim=max(lim,float(np.max(abs(v)))*1.25)
    ax.set(xlim=(-lim,lim),ylim=(-lim,lim),zlim=(-lim,lim),xlabel="x",ylabel="y",zlabel="z")
    ax.set_title("輸入端：逆像與核",fontsize=16,pad=12);ax.set_box_aspect((1,1,1));ax.view_init(elev=23,azim=-54)
    h,l=ax.get_legend_handles_labels()
    if h:ax.legend(h,l,loc="upper left",fontsize=11)
    matrix(ax2,d,"mapped_basis","把逆像基底送進 A")
    fig.subplots_adjust(left=.035,right=.97,bottom=.16,top=.82,wspace=.15)
    footer(fig,f"逆像有 {i['dim_preimage']} 維；所有核向量的輸出都是零，因此也在逆像內。");return fig

def unreachable(d):
    m,i=d["matrices"],d["info"]
    if m["A"].shape!=(2,2):return preimage(d)
    fig,axs=canvas("W 裡能到達的方向，決定逆像多出多少維",cols=2,figsize=(13,6))
    axes2(axs[0],"輸出端",3)
    space2(axs[0],m["W_basis"],"W",BLUE,3);space2(axs[0],m["image_A"],"im(A)",RED,3)
    axes2(axs[1],"輸入端",3);space2(axs[1],m["preimage_basis"],"逆像",GREEN,3)
    for ax in axs:
        h,l=ax.get_legend_handles_labels()
        if h:ax.legend(h,l,loc="lower left",fontsize=11)
    footer(fig,f"dim(W) = {i['dim_W']}；W ∩ im(A) 的維度 = {i['dim_reachable_W']}；逆像維度 = {i['dim_preimage']}");return fig

def equalizer(d):
    i=d["info"]
    return grid(d,["A","B","difference","basis"],["A","B","A − B","共同輸出的輸入基底"],
        "Av = Bv，移到同一邊就是齊次方程",
        f"rank(A − B) = {i['rank_difference']}；解空間維度 = {i['dimension']}")

def sum_spaces(d):
    i=d["info"]
    return grid(d,["V_basis","W_basis","sum_basis","intersection_basis"],["V 的基底","W 的基底","V + W 的基底","V ∩ W 的基底"],
        "合併方向時，重複的部分只算一次",
        f"{i['dim_V']} + {i['dim_W']} − {i['dim_intersection']} = {i['dim_sum']}")

def sum_geometry(d):
    m,i=d["matrices"],d["info"]
    if m["V_basis"].shape[0]!=2:return sum_spaces(d)
    fig,axs=canvas("把兩組方向接起來，得到子空間的和",cols=2,figsize=(13,6))
    axes2(axs[0],"原來的 V 與 W",3)
    space2(axs[0],m["V_basis"],"V",BLUE,3);space2(axs[0],m["W_basis"],"W",RED,3)
    axes2(axs[1],"V + W",3);space2(axs[1],m["sum_basis"],"V + W",GREEN,3)
    for ax in axs:
        h,l=ax.get_legend_handles_labels()
        if h:ax.legend(h,l,loc="lower left",fontsize=11)
    footer(fig,f"dim(V + W) = {i['dim_sum']}；交集維度 = {i['dim_intersection']}");return fig

def decomposition(d):
    m,i=d["matrices"],d["info"]
    if not i["target_in_sum"]:
        return grid(d,["V_basis","W_basis","target"],["V 的基底","W 的基底","指定目標"],"這個目標在 V + W 外","把兩組基底合併後，方程仍無解。")
    if m["target"].shape[0]==2:
        lim=max(2,float(np.max(abs(np.concatenate([m["target"].ravel(),m["v_part"].ravel(),m["w_part"].ravel()])))))*1.5
        fig,axs=canvas("把目標拆成 v + w",cols=2,figsize=(13,6))
        axes2(axs[0],"首尾相接的向量",lim)
        arrow(axs[0],m["v_part"],"v",BLUE,offset=(8,-18))
        arrow(axs[0],m["w_part"],"w",RED,start=m["v_part"],offset=(8,10))
        arrow(axs[0],m["target"],"v + w",GREEN,offset=(8,-20),boxed=True)
        matrix(axs[1],d,"coefficients","兩組基底的係數")
        footer(fig,"向量分解唯一："+str(i["unique_vector_decomposition"]));return fig
    return grid(d,["target","v_part","w_part","intersection_basis"],["指定目標","一組 v","一組 w","可在兩邊來回移動的交集"],
        "交集裡的向量，可以從一邊移到另一邊",
        "若 h 在交集，(v + h) + (w − h) 仍是同一個目標。")

def union(d):
    m,i=d["matrices"],d["info"]
    if i["union_is_subspace"]:return sum_spaces(d)
    if m["V_basis"].shape[0]!=2:return grid(d,["v_witness","w_witness","sum_witness"],["v ∈ V","w ∈ W","v + w"],"聯集的加法反例","v + w 既不在 V，也不在 W。")
    fig,axs=canvas("聯集只收原來兩邊，漏掉相加後的新方向",cols=2,figsize=(13,6))
    lim=max(2,float(np.max(abs(np.concatenate([m["v_witness"].ravel(),m["w_witness"].ravel(),m["sum_witness"].ravel()])))))*1.5
    axes2(axs[0],"V ∪ W",lim);space2(axs[0],m["V_basis"],"V",BLUE,lim);space2(axs[0],m["W_basis"],"W",RED,lim)
    arrow(axs[0],m["sum_witness"],"v + w 在聯集外",GREEN,offset=(8,10))
    matrix(axs[1],d,"sum_witness","相加後的向量")
    h,l=axs[0].get_legend_handles_labels()
    if h:axs[0].legend(h,l,loc="lower left",fontsize=11)
    footer(fig,"兩個子空間的聯集是子空間，恰好發生在其中一個包含另一個時。");return fig

def affine(d):
    m,i=d["matrices"],d["info"]
    title="方程的右邊，決定解集合是否經過原點"
    if not i["consistent"]:
        return grid(d,["A","b","augmented_rref"],["A","b","增廣矩陣的 RREF"],"矛盾方程的解集合是空集合","空集合不含零向量，因此不是子空間。")
    if m["A"].shape!=(1,2):return grid(d,["A","b","particular","kernel"],["A","b","一個解 x₀","齊次方向"],title,"全部解為 x₀ + ker(A)。")
    fig,axs=canvas(title,cols=2,figsize=(13,6))
    x=m["particular"][:,0];n=m["kernel"]
    lim=max(3,float(np.max(abs(x)))*1.8)
    axes2(axs[0],"解集合 Ax = b",lim)
    if n.shape[1]==1:
        u=n[:,0]/np.linalg.norm(n[:,0]);t=np.array([-lim*2,lim*2]);points=x[:,None]+u[:,None]*t
        axs[0].plot(points[0],points[1],color=BLUE,lw=3,label="全部解")
        axs[0].scatter([0],[0],color=RED,s=60,label="原點")
        axs[0].scatter([x[0]],[x[1]],color=GREEN,s=55,label="一個解 x₀")
    else:space2(axs[0],n,"解集合",BLUE,lim)
    h,l=axs[0].get_legend_handles_labels()
    if h:axs[0].legend(h,l,loc="lower left",fontsize=11)
    matrix(axs[1],d,"doubled_output","把 x₀ 乘 2 後的輸出")
    footer(fig,"解集合含原點："+str(i["contains_zero"])+"；是子空間："+str(i["is_subspace"]));return fig

def closure(d):
    i=d["info"]
    return grid(d,["u1","u2","combined_input","image1","image2","mapped_combination"],
        ["u₁","u₂","αu₁ + βu₂","T(u₁)","T(u₂)","T(αu₁ + βu₂)"],
        "線性把組合的係數一路帶到輸出端",
        f"α = {i['alpha']}，β = {i['beta']}；T(αu₁ + βu₂) = αT(u₁) + βT(u₂)")

def round_trip(d):
    i=d["info"]
    return grid(d,["V","preimage_of_image","W","image_of_preimage"],["原來的 V","T⁻¹(T(V))","原來的 W","T(T⁻¹(W))"],
        "走一個來回，會加入核或留下可達的部分",
        f"輸入端維度 {i['dim_V']} → {i['dim_preimage_of_image']}；輸出端維度 {i['dim_W']} → {i['dim_image_of_preimage']}")

def chain(d):
    i=d["info"]
    return grid(d,["V","B_V","A_B_V"],["原生成向量 V","先經 B","再經 A"],
        "連續做兩個線性映射，像的維度不會增加",
        f"dim(V) = {i['dim_V']} → dim(BV) = {i['dim_first']} → dim(ABV) = {i['dim_final']}")

META=[
("01-linear-combination","closure_example","closure","同一組係數先組輸入或後組輸出，計算得到相同向量。","兩個輸入和輸出的線性組合精確值"),
("02-image-generators","image_plane","image","把V的兩個生成向量分別乘A，映後的兩欄生成整個像。","映射矩陣A、V與AV及像基底"),
("03-image-collapse","image_collapse","image_geometry","原平面的垂直方向被壓成零，像只剩水平直線。","二維投影把平面映成直線"),
("04-zero-map","image_zero","image","零映射把所有輸入送到零；像的基底有零個向量。","零映射的矩陣、生成向量和零維像"),
("05-preimage-plane","preimage_line","preimage_plane","所有滿足y+z=0的輸入都落在指定的x軸上，形成一個平面。","三維逆像平面與其中的核直線"),
("06-preimage-equations","preimage_line","preimage","W要求第二個輸出等於零，把條件拉回輸入便得到y+z=0。","輸出條件HAx為零與逆像基底"),
("07-unreachable-directions","preimage_unreachable","unreachable","A只能輸出水平向量，W卻是垂直軸；它們只共享零，因此逆像恰是核。","不可達的輸出方向與逆像等於核的例子"),
("08-preimage-of-zero","preimage_zero","preimage","指定輸出只准為零時，逆像就是Ax=0的全部解。","零子空間的逆像與A的核"),
("09-equalizer","equalizer_line","equalizer","兩矩陣輸出相同等價於(A−B)v=0，本例解是一條直線。","等值集合轉成差矩陣的齊次方程"),
("10-sum-of-lines","sum_plane","sum_geometry","水平與垂直兩條線各取一個向量，相加後能到達整個平面。","兩條座標軸的和是平面"),
("11-overlapping-spaces","sum_overlapping","sum_spaces","兩個平面共享一條直線，維度計算是2+2−1=3。","兩平面的基底、和空間與交集"),
("12-unique-decomposition","decomposition_unique","decomposition","目標(3,2)拆成(1,0)+(2,2)，兩條線的交集只有零，因此分解唯一。","二維目標的唯一子空間向量分解"),
("13-nonunique-decomposition","decomposition_nonunique","decomposition","共享的y軸方向可以在兩邊挪動，目標(2,3,4)保持不變。","三維子空間和的向量分解與交集方向"),
("14-union-counterexample","union_axes","union","(1,0)與(0,1)各在聯集內，和(1,1)卻落在兩條軸之外。","座標軸聯集不具加法封閉的反例"),
("15-affine-offset","affine_offset","affine","x+y=1的解是一條平移直線；把一個解乘2，右邊就變成2。","非齊次方程解直線與倍數輸出"),
("16-empty-set","empty_solution","affine","0=1沒有解，解集合為空；它也缺少子空間需要的零向量。","矛盾增廣矩陣與空解集合"),
("17-round-trip","round_trip","round_trip","先取像再取逆像會加入核方向；先取逆像再取像則留下W中可達的部分。","像與逆像來回後的精確子空間基底"),
("18-composed-maps","chain","chain","三維輸入先映成平面，再被壓成直線；每一步都可從映後欄向量看出維度。","兩個連續線性映射與像的維度")
]

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",default="output/"+LESSON+"/main/results.json")
    p.add_argument("--out",default="assets/diagrams/"+LESSON);args=p.parse_args()
    cases=load_cases(args.data);out=Path(args.out);out.mkdir(parents=True,exist_ok=True);manifest=[]
    for name,case,renderer,caption,alt in META:
        fig=globals()[renderer](cases[case]);path=out/(name+".png")
        fig.savefig(path,dpi=130);plt.close(fig)
        manifest.append({"name":name,"case":case,"renderer":renderer,"path":path.as_posix(),"caption":caption,"alt":alt})
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"status":"rendered","figures":len(manifest),"manifest":str(out/"manifest.json")},ensure_ascii=False))
if __name__=="__main__":main()
