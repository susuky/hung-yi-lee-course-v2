"""Draw saved exact span examples; no new data build is performed here."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

plt.rcParams.update({
    "font.family":["Microsoft JhengHei","DejaVu Sans"],"axes.unicode_minus":False,
    "font.size":11,"axes.titlesize":13,"figure.facecolor":"#f7fafc",
    "axes.facecolor":"white","savefig.facecolor":"#f7fafc","figure.dpi":110,
})
BLUE="#2468bf";GREEN="#187b62";ORANGE="#b86c10";RED="#b83f55";GRAY="#5a6677"
COLORS=[BLUE,GREEN,ORANGE,RED,"#795bb6","#317c89"]

def from_packet(p):
    arrays={};exact={}
    for key,M in p["matrices"].items():
        arrays[key]=np.array(M.tolist(),dtype=float).reshape(M.rows,M.cols)
        exact[key]={"shape":list(M.shape),"values":[[str(v) for v in row] for row in M.tolist()]}
    return {"kind":p["kind"],"info":p["info"],"arrays":arrays,"exact":exact}

def load_cases(directory):
    d=Path(directory)
    saved=json.loads((d/"results.json").read_text(encoding="utf-8"))
    with np.load(d/"arrays.npz") as ar:
        return {name:{**p,"arrays":{k.split("__",1)[1]:ar[k].copy()
                for k in ar.files if k.startswith(name+"__")}} for name,p in saved["cases"].items()}

def a(p,key):return p["arrays"][key]
def nice(x):
    x=float(x)
    return str(round(x)) if abs(x-round(x))<1e-10 else f"{x:.4g}"

def finish(fig,title,note=""):
    fig.suptitle(title,fontsize=17,fontweight="bold",y=.975)
    fig.subplots_adjust(left=.09,right=.965,top=.82,bottom=.17,wspace=.3,hspace=.5)
    if note:fig.text(.5,.035,note,ha="center",va="bottom",fontsize=11,color=GRAY)
    return fig

def mat(ax,p,key,title="",color=None):
    ax.axis("off");ax.set_title(title,pad=10)
    M=a(p,key);rows,cols=M.shape
    if M.size==0:
        ax.text(.5,.5,f"{rows}×{cols}：沒有這類方向",ha="center",va="center",color=GRAY)
        return
    data=p["exact"][key]["values"]
    tab=ax.table(cellText=data,cellLoc="center",bbox=[.025,.08,.95,.78])
    tab.auto_set_font_size(False)
    tab.set_fontsize(max(8,min(18,105/max(cols,5),115/max(rows,6))))
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor("#d0dae5");cell.set_linewidth(.8)
        cell.set_facecolor("#edf4fc" if color else "white")
        if color:cell.get_text().set_color(color)
    return tab

def table_panel(p,keys,titles,title,note=""):
    n=len(keys);cols=2 if n==4 else min(n,3);rows=int(np.ceil(n/cols))
    fig,axs=plt.subplots(rows,cols,figsize=(4.0*cols,3.2*rows+1),squeeze=False)
    for idx,ax in enumerate(axs.flat):
        if idx<n:mat(ax,p,keys[idx],titles[idx])
        else:ax.axis("off")
    return finish(fig,title,note)

def membership(p,title="找出一組係數，乘回去就能看見目標"):
    i=p["info"]
    if i["in_span"]:
        return table_panel(p,["U","coefficients","z"],["生成向量排成 U","一組係數 a","U a = z"],
                           title,f"rank={i['rank']}；係數的自由度={i['nullity']}")
    return table_panel(p,["U","z","witness","witness_on_U","witness_on_z"],
                       ["生成向量 U","目標 z","反證係數 h","hᵀ U","hᵀ z"],
                       "這個 z 離開了生成向量的 span","每個 U a 的 hᵀ 值都是 0；這個目標的值是 1。")

def dependent(p,title="同一個目標，可以有不同係數"):
    return table_panel(p,["U","coefficients","kernel","z"],
                       ["生成向量 U","一組係數 a₀","U 的零空間方向 N","目標 z"],
                       title,"所有係數 a=a₀+N t；U N=0，所以加上這些方向不改變目標。")

def extension(p,title="新增向量的係數填零，舊表示就留下來"):
    return table_panel(p,["U","V","old_coefficients","new_coefficients","target","new_target"],
                       ["原本 U","新增後 V","原係數 a","補零後 b","U a","V b"],
                       title,f"rank(U)={p['info']['rank_U']}；rank(V)={p['info']['rank_V']}")

def geometry(ax,U,z=None,prefix="u",title="",limit=None):
    U=np.asarray(U,float)
    if U.shape[0]!=2:
        raise ValueError("這張幾何圖使用 R² 向量。")
    points=U if z is None else np.column_stack([U,np.asarray(z).reshape(2)])
    extent=max(1.0,float(np.max(np.abs(points))) if points.size else 1.0)
    lim=float(limit or extent*1.45)
    rank=int(np.linalg.matrix_rank(U)) if U.size else 0
    if rank==2:
        ax.set_facecolor("#eef5fd")
    elif rank==1:
        v=next(U[:,j] for j in range(U.shape[1]) if np.any(U[:,j]))
        v=v/np.max(np.abs(v))*lim
        ax.plot([-v[0],v[0]],[-v[1],v[1]],color=BLUE,alpha=.3,lw=8,zorder=1)
    else:
        ax.scatter([0],[0],color=GRAY,s=55,zorder=1)
    ax.axhline(0,color="#a4adba",lw=.8);ax.axvline(0,color="#a4adba",lw=.8)
    handles=[]
    for j in range(U.shape[1]):
        v=U[:,j];color=COLORS[j%len(COLORS)]
        if np.any(v):
            ax.annotate("",xy=v,xytext=(0,0),arrowprops={"arrowstyle":"->","lw":2.2,"color":color},zorder=3+j)
        else:
            ax.scatter([0],[0],s=42,marker="o",facecolors="none",edgecolors=color,zorder=5)
        handles.append(Line2D([0],[0],color=color,lw=2,label=f"{prefix}{j+1}=({nice(v[0])}, {nice(v[1])})"))
    if z is not None:
        z=np.asarray(z).reshape(2)
        ax.scatter(*z,color="#182535",s=65,marker="X",zorder=10)
        handles.append(Line2D([0],[0],color="#182535",marker="X",ls="",label=f"z=({nice(z[0])}, {nice(z[1])})"))
    ax.set(xlim=(-lim,lim),ylim=(-lim,lim),xlabel="第 1 個分量",ylabel="第 2 個分量",title=title)
    ax.set_aspect("equal",adjustable="box");ax.grid(alpha=.15)
    if handles:ax.legend(handles=handles,loc="upper left",fontsize=9,framealpha=.94)
    ax.xaxis.set_major_locator(MaxNLocator(5));ax.yaxis.set_major_locator(MaxNLocator(5))

def two_generators(p,title="改了生成向量，同一個 z 還在原來的位置"):
    if a(p,"U").shape[0]!=2:
        return transform_table(p,title)
    fig,axs=plt.subplots(1,2,figsize=(11.5,6.0))
    z=a(p,"target").ravel()
    extent=max(float(np.max(np.abs(a(p,"U")))),float(np.max(np.abs(a(p,"V")))),float(np.max(np.abs(z))),1)*1.45
    geometry(axs[0],a(p,"U"),z,"u",f"原向量：rank {p['info']['rank_U']}",extent)
    geometry(axs[1],a(p,"V"),z,"v",f"新向量：rank {p['info']['rank_V']}",extent)
    note="底色表示整個 R²；粗線表示一條 span；黑色叉號是同一個目標 z。"
    return finish(fig,title,note)

def extension_comparison(same,larger):
    if a(same,"V").shape[0]!=2 or a(larger,"V").shape[0]!=2:
        return extension(larger)
    fig,axs=plt.subplots(1,2,figsize=(11.5,6))
    geometry(axs[0],a(same,"V"),None,"v","新增的向量仍在原直線上")
    geometry(axs[1],a(larger,"V"),None,"v","新增方向離開原直線")
    return finish(fig,"新增生成向量：span 可以不變，也可以擴大","左邊維持一維；右邊變成整個 R²。")

def comparison(p,title="比較兩組生成向量張成的方向"):
    if a(p,"U").shape[0]!=2:
        return table_panel(p,["U","V","joined"],["U","V","[U V]"],title)
    fig,axs=plt.subplots(1,2,figsize=(11.5,6))
    geometry(axs[0],a(p,"U"),None,"u",f"span(U)：維度 {p['info']['rank_U']}")
    geometry(axs[1],a(p,"V"),None,"v",f"span(V)：維度 {p['info']['rank_V']}")
    status="相同" if p["info"]["equal"] else "不同"
    return finish(fig,title,f"兩個 span {status}；把向量放在一起的 rank={p['info']['joined_rank']}。")

def transform_table(p,title=None):
    if title is None:
        title="向量乘 T，係數乘 T 的逆" if p["info"]["invertible_T"] else "改寫生成向量後，求 Vb = Ua 的係數"
    keys=["T","old_coefficients"]
    titles=["V = U T 的 T","原係數 a"]
    if "inverse_T" in p["arrays"]:
        keys.append("inverse_T");titles.append("T⁻¹")
    if "new_coefficients" in p["arrays"]:
        keys+=["new_coefficients","coefficient_difference","new_target"]
        titles+=["新係數 b","T b − a","V b"]
    else:
        keys+=["V","target","witness"]
        titles+=["新生成向量 V","無法表示的目標","分辨差異的 h"]
    det=p["info"]["determinant_T"]
    return table_panel(p,keys,titles,title,
                       f"rank(U)={p['info']['rank_U']}；rank(V)={p['info']['rank_V']}；det(T)={det}" if det is not None
                       else f"T 是矩形；rank(U)={p['info']['rank_U']}，rank(V)={p['info']['rank_V']}。")

def scaling(p,title=None):
    if not p["info"]["all_nonzero"]:
        return transform_table(p,title or "乘零後，檢查留下向量能否組成目標")
    title=title or "向量放大幾倍，係數就除以幾倍"
    return table_panel(p,["U","scales","V","old_coefficients","new_coefficients","target"],
                       ["原向量 U","每個向量的倍率","縮放後 V","原係數 a","新係數 b","不變的目標"],
                       title,"本圖各倍率非零，可逐項使用 bᵢ=aᵢ/cᵢ。")

def zero_contrast(keep,lose):
    fig,axs=plt.subplots(2,2,figsize=(10.5,7))
    for row,p in enumerate([keep,lose]):
        mat(axs[row,0],p,"U",f"原向量：rank {p['info']['rank_U']}")
        mat(axs[row,1],p,"V",f"乘零後：rank {p['info']['rank_V']}")
    return finish(fig,"乘零後是否少了方向，取決於留下哪些向量",
                  "上：拿掉冗餘方向，span 保留。下：拿掉唯一能產生的方向，span 縮小。")

def subsets(p,title="逐一保留或刪去，看看哪些方向足夠"):
    masks=a(p,"masks");ranks=a(p,"ranks").ravel()
    rows,cols=masks.shape
    fig,axs=plt.subplots(1,2,figsize=(11.5,max(5.8,rows*.34+1.8)),gridspec_kw={"width_ratios":[1.2,1]})
    ax=axs[0]
    ax.imshow(masks,cmap="Blues",vmin=0,vmax=1,aspect="auto")
    for i in range(rows):
        for j in range(cols):
            ax.text(j,i,"留" if masks[i,j] else "去",ha="center",va="center",
                    color="white" if masks[i,j] else GRAY)
    ax.set_xticks(range(cols),[f"u{j+1}" for j in range(cols)])
    ax.set_yticks(range(rows),[f"{i+1}" for i in range(rows)])
    ax.set_title("每一列是一種選法")
    colors=[GREEN if r==p["info"]["rank"] else ORANGE for r in ranks]
    axs[1].barh(np.arange(rows),ranks,color=colors)
    axs[1].set_ylim(rows-.5,-.5)
    axs[1].set_yticks(range(rows),[f"{i+1}" for i in range(rows)])
    axs[1].set_xlim(0,max(1,p["info"]["rank"])+.6)
    axs[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    axs[1].set_xlabel("留下向量的 rank");axs[1].set_title(f"原 rank={p['info']['rank']}")
    for i,r in enumerate(ranks):axs[1].text(r+.06,i,str(int(r)),va="center")
    axs[1].legend(handles=[Patch(color=GREEN,label="完整 span"),Patch(color=ORANGE,label="方向減少")],loc="upper right",bbox_to_anchor=(1,1.18),ncol=2,frameon=False,fontsize=9)
    return finish(fig,title,"0 表示乘成零；1 表示保留。每一組都用精確列消去計算 rank。")

def singular_contrast(keep,lose):
    fig,axs=plt.subplots(2,3,figsize=(12,7))
    for row,p in enumerate([keep,lose]):
        for ax,key,label in zip(axs[row],["U","T","V"],["U","奇異的 T","V = U T"]):
            mat(ax,p,key,label)
        axs[row,2].set_title(f"V：rank {p['info']['rank_V']}（原 {p['info']['rank_U']}）")
    return finish(fig,"奇異 T 的結果，要看 U 原來有哪些冗餘","上方保留直線；下方從平面縮成直線。")

def rectangular(p,title="三個生成向量，用兩個留下同一個平面"):
    if "new_coefficients" not in p["arrays"]:
        return transform_table(p,"目前的新向量無法組成這個目標")
    return table_panel(p,["U","T","V","old_coefficients","new_coefficients","target"],
                       ["原生成向量 U","選取方向的 T","新生成向量 V","原係數 a","新係數 b","相同的目標"],
                       title,f"生成數目 {a(p,'U').shape[1]} → {a(p,'V').shape[1]}；span 維度 {p['info']['rank_V']}")

def row_operation(p,title=None):
    return table_panel(p,["A","E","B","old_coefficients","new_coefficients","target"],
                       ["原矩陣 A","初等矩陣 E","B = E A","原列係數 α","新列係數 β","αᵀ A = βᵀ B"],
                       title or p["info"]["operation"],"β=E⁻ᵀ α；同一個 row-space 向量，改用新列來組合。")

def reduction(p,title="每一步只換列的表示，row span 一路相同"):
    count=p["info"]["steps"];cols=2 if count==4 else min(3,count);rows=int(np.ceil(count/cols))
    fig,axs=plt.subplots(rows,cols,figsize=(4.2*cols,3.0*rows+1.2),squeeze=False)
    for i,ax in enumerate(axs.flat):
        if i<count:mat(ax,p,f"trace_{i:02d}",f"{i}. {p['info']['operations'][i]}")
        else:ax.axis("off")
    return finish(fig,title,f"最後 rank={p['info']['rank']}；非零 RREF 列數就是 row-space 的維度。")

def coefficient_trace(p,title="消去矩陣的同時，也能追蹤目標的列係數"):
    keys=[f"coefficient_{i:02d}" for i in range(p["info"]["steps"])]
    values=np.column_stack([a(p,k).ravel() for k in keys])
    strings=[[p["exact"][k]["values"][j][0] for k in keys] for j in range(values.shape[0])]
    fig,axs=plt.subplots(1,2,figsize=(12,5),gridspec_kw={"width_ratios":[2,1]})
    axs[0].axis("off");axs[0].set_title("第 0 步到最後一步的係數")
    tab=axs[0].table(cellText=strings,colLabels=[str(i) for i in range(len(keys))],
                    rowLabels=[f"第 {j+1} 列" for j in range(values.shape[0])],
                    cellLoc="center",bbox=[.08,.1,.92,.75])
    tab.auto_set_font_size(False);tab.set_fontsize(max(8,min(14,100/max(len(keys),7))))
    mat(axs[1],p,"target","每一步都組成這個目標")
    return finish(fig,title,"αₖ=Eₖ⁻ᵀ α₀；係數變動，αₖᵀ Aₖ 維持不變。")

def row_basis(p,title="RREF 的非零列，留下完整 row span 的最少方向"):
    return table_panel(p,["row_basis","basis_coefficients","basis_target",
                          "original_row_coefficients","A","reconstructed_A"],
                       ["非零列組成的 B","目標在 B 中的係數","目標向量","原列如何由 B 組合","原矩陣 A","係數矩陣乘 B"],
                       title,f"row-space 維度 {p['info']['rank']}；零列的係數不影響目標。")

def row_column(p,title="列消去保留 row span；欄向量會隨 E 移動"):
    if a(p,"A").shape[0]!=2:
        return table_panel(p,["A","B","rref_A","rref_B"],["A","E A","RREF(A)","RREF(E A)"],title)
    fig,axs=plt.subplots(1,2,figsize=(11.5,6))
    geometry(axs[0],a(p,"A"),None,"a","原來的欄向量")
    geometry(axs[1],a(p,"B"),None,"b","列消去後的欄向量")
    status="相同" if p["info"]["column_spaces_equal"] else "不同"
    return finish(fig,title,f"兩者 RREF 相同，row span 相同；這一例的 column span {status}。")


def coefficient_family(p,title="沿零空間改係數，所有組合都回到同一個目標"):
    if not p["info"]["in_span"]:
        return membership(p)
    return table_panel(p,["U","kernel","parameters","coefficient_samples","sample_targets"],
                       ["生成矩陣 U","零空間方向 N","每欄一組自由參數","實際係數 a₀+N t","逐組乘回 U 的結果"],
                       title,f"自由係數的維度 {p['info']['nullity']}；每一欄是一組實際算出的表示。")

def save_main():
    root=Path("assets/diagrams/linear-combinations-span-exercises-2021")
    root.mkdir(parents=True,exist_ok=True)
    p=load_cases("output/linear-combinations-span-exercises-2021/main")
    tasks=[
      ("01-span-membership",lambda:membership(p["membership_inside"]),"U 的兩個欄向量用係數 3、−2 組成 (3,−2,1)。","生成矩陣、係數與組合出的目標向量。"),
      ("02-outside-witness",lambda:membership(p["membership_outside"]),"同一個 h 把生成向量都映成 0，卻把目標映成 1，因此目標不在 span 內。","生成向量、目標與 hᵀU=0、hᵀz=1 的精確反證。"),
      ("03-coefficient-freedom",lambda:dependent(p["dependent_coefficients"]),"第一與第二個生成向量重複提供同一個方向；沿零空間改係數，目標保持不變。","一組特解、零空間方向與固定的目標。"),
      ("04-zero-extension",lambda:extension(p["extension_plane"]),"原係數 (3,−2) 後面補兩個零，新增向量後仍組成 (4,5)。","原與擴充生成矩陣、補零係數及相同目標。"),
      ("05-add-a-direction",lambda:extension_comparison(p["extension_same_line"],p["extension_larger"]),"新增 (2,4) 仍在原直線上；改加 (0,1)，兩個方向便能張成 R²。","左圖共線向量，右圖張成平面的兩個方向。"),
      ("06-same-dimension",lambda:comparison(p["same_dimension"]),"x 軸與 y 軸的維度都是 1；合在一起的 rank 變成 2，兩個 span 各有不同方向。","兩個同為一維的 span，方向分別沿 x 軸與 y 軸。"),
      ("07-sum-difference",lambda:two_generators(p["sum_difference"],"把 u、v 改成 u+v、u−v，仍能到達同一個 z"),"左邊以 (2,1)、(1,−1) 組合，右邊改用 (3,0)、(1,2)，目標都是 (4,5)。","和差轉換前後的生成向量與同一目標。"),
      ("08-half-sum-coefficients",lambda:transform_table(p["sum_difference"],"新係數就是半和、半差"),"(3,−2) 經 T⁻¹ 變成 (1/2,5/2)；乘回 T 後恢復原係數。","和差矩陣、其逆矩陣與前後係數。"),
      ("09-dependent-still-works",lambda:two_generators(p["sum_equal"],"u=v 時，u−v 變成零，span 仍是原直線"),"u 與 v 相同時，新的生成向量是一個兩倍向量與零向量；仍能組成同一條直線上的目標。","相同向量做和差轉換後，一個方向為零的幾何圖。"),
      ("10-nonzero-scaling",lambda:scaling(p["scaling_nonzero"]),"倍率為 2、−3、1/2，係數逐項除回去；前後都得到 (5,2)。","非零縮放倍率、生成向量與抵銷後的係數。"),
      ("11-zero-and-redundancy",lambda:zero_contrast(p["scaling_redundant_zero"],p["scaling_essential_zero"]),"上方被刪掉的第三個方向可由前兩個相加得到；下方被刪掉的是 y 軸唯一的來源。","乘零後保留或縮小 span 的兩組精確矩陣。"),
      ("12-retained-subsets",lambda:subsets(p["subsets"]),"三個方向 e₁、e₂、e₁+e₂，任留其中兩個就能保留平面；只留一個時剩直線。","八種保留子集合及各自 rank。"),
      ("13-shear-geometry",lambda:two_generators(p["shear"],"把 u₁ 加上 3u₂，另一個方向仍留在原處"),"新第一個向量是 (5,−2)；配合係數 (3,−11)，仍組成 (4,5)。","剪切前後的兩組向量與不變的目標。"),
      ("14-shear-coefficients",lambda:transform_table(p["shear"],"第一個係數不變，第二個減去 3 倍的第一個"),"原係數 (3,−2) 改成 (3,−11)，補回 u₁+3u₂ 額外帶進來的部分。","剪切矩陣、反向剪切及前後係數。"),
      ("15-general-change",lambda:transform_table(p["general_invertible"],"兩個新方向一起改，仍可用 T⁻¹ 換回係數"),"T 的行列式為 −1；可逆轉換把原係數 (3,−2) 改成 (−19,11)。","一般可逆生成轉換與係數計算。"),
      ("16-singular-change",lambda:singular_contrast(p["singular_preserves"],p["singular_loses"]),"相同的奇異 T：用在冗餘生成向量上可保留直線，用在獨立兩向量上會失去一個方向。","奇異生成轉換保留或失去 span 的並列例子。"),
      ("17-fewer-generators",lambda:rectangular(p["rectangular_compression"]),"e₁、e₂、e₁+e₂ 可以縮成 e₁、e₂；目標 (5,2) 改用兩個係數表示。","三個生成向量縮成兩個的矩形轉換與係數。"),
      ("18-row-swap",lambda:row_operation(p["row_swap"],"交換兩列，也交換它們在組合中的係數"),"A 的第一、三列交換後，列係數 (2,−1,3) 改成 (3,−1,2)，目標不變。","交換列的初等矩陣、結果與係數運送。"),
      ("19-row-scaling",lambda:row_operation(p["row_scale"],"第二列乘 −2，對應係數除以 −2"),"原第二列係數是 −1；列乘 −2 後改用 1/2，仍組成同一向量。","列縮放與對應係數反向縮放。"),
      ("20-row-addition",lambda:row_operation(p["row_add"],"第三列減去 3 倍第一列，係數如何補回去"),"新的列係數是 (11,−1,3)；其中第一個係數補回第三列被減掉的部分。","列相加的初等矩陣、前後列係數與相同目標。"),
      ("21-row-reduction",lambda:reduction(p["reduction"]),"兩個主元分別在第 1、3 欄；每一步初等列運算都保留 row span。","原矩陣到 RREF 的每一步實際列運算。"),
      ("22-track-coefficients",lambda:coefficient_trace(p["reduction"]),"每一步都用累積列轉換的逆轉置，把原係數換成當步係數；組合結果一直是 (3,6,2,5)。","每一步列係數的表格與固定目標。"),
      ("23-row-basis",lambda:row_basis(p["reduction"]),"兩個非零 RREF 列給出 row space 的基底；目標與每個原列都可由這兩列重建。","RREF 非零列、目標係數以及原矩陣的重建。"),
      ("24-row-and-column",lambda:row_column(p["row_column"]),"原欄空間是斜線，消去後變成 x 軸；row span 則同為 span{(1,0)}。","列消去前後不同的欄空間方向。"),
    ]
    manifest=[]
    for name,fn,caption,alt in tasks:
        fig=fn();path=root/(name+".png");fig.savefig(path,dpi=150);plt.close(fig)
        manifest.append({"name":name,"path":path.as_posix(),"caption":caption,"alt":alt,
                         "source_data":"output/linear-combinations-span-exercises-2021/main/results.json",
                         "source_code":"experiments/span_operations2021_figures.py"})
    (root/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"directory":str(root)},ensure_ascii=False))

if __name__=="__main__":
    save_main()
