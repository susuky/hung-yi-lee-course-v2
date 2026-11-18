"""Figures from fixed exact results for Associated Subspaces 2016."""
from pathlib import Path
import json,numpy as np
from fractions import Fraction as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager,patches
OUT=Path("experiments/output/associated-subspaces2016")
FIG=Path("assets/diagrams/matrix-associated-subspaces-2016")
BASE="20261116-fortyfirst-associated-subspaces2016"
font=Path("C:/Windows/Fonts/msjh.ttc")
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=[font_manager.FontProperties(fname=str(font)).get_name(),"DejaVu Sans"]
plt.rcParams.update({"font.size":12,"axes.titlesize":15,"axes.labelsize":12,"figure.facecolor":"white",
                     "axes.unicode_minus":False,"savefig.facecolor":"white","axes.spines.top":False,"axes.spines.right":False})
BLUE="#245b8f";ORANGE="#d67530";GREEN="#2c7b63";GRAY="#64748b";RED="#b44343"
def arr(x):return np.array([[float(F(v)) for v in row] for row in x],dtype=float)
def fm(v):
    f=F(str(v)) if not isinstance(v,F) else v
    return str(f.numerator) if f.denominator==1 else str(f)
def matrix_plot(ax,data,title="",rows=None,cols=None,pivots=None,highlight_rows=None,fontsize=15):
    x=np.asarray(data,dtype=object)
    if x.size==0:
        ax.axis("off");ax.set_title(title)
        ax.text(.5,.5,"空基底（維度 0）",ha="center",va="center",transform=ax.transAxes,fontsize=15)
        return ax
    if x.ndim!=2:raise ValueError(x.shape)
    m,n=x.shape;ax.set_xlim(-.6,n-.4);ax.set_ylim(m-.4,-.7);ax.set_aspect("equal")
    ax.set_xticks(range(n),cols or [str(i+1) for i in range(n)]);ax.set_yticks(range(m),rows or [str(i+1) for i in range(m)])
    ax.tick_params(length=0,labelsize=10);ax.xaxis.tick_top()
    for spine in ax.spines.values():spine.set_visible(False)
    if pivots:
        for j in pivots:ax.add_patch(patches.Rectangle((j-.44,-.44),.88,m-.12,facecolor="#edf5fb",edgecolor=BLUE,lw=1.8,zorder=0))
    if highlight_rows:
        for i in highlight_rows:ax.add_patch(patches.Rectangle((-.45,i-.42),n-.1,.84,facecolor="#edf8f1",edgecolor=GREEN,lw=1.6,zorder=0))
    for i in range(m):
        for j in range(n):ax.text(j,i,fm(x[i,j]),ha="center",va="center",fontsize=fontsize,color="#18273b")
    ax.set_title(title,pad=35)
    return ax
def finish(fig,name,caption,arrays,manifest,alt=None):
    FIG.mkdir(parents=True,exist_ok=True);p=FIG/(name+".png")
    fig.savefig(p,dpi=150,bbox_inches="tight");plt.close(fig)
    from PIL import Image
    with Image.open(p) as im:w,h=im.size
    manifest.append({"key":name,"path":p.as_posix(),"width":w,"height":h,"alt":alt or caption,
                     "caption":caption,"data_paths":arrays})
def run():
    d=json.loads((OUT/"results.json").read_text(encoding="utf-8"))
    sd=json.loads((OUT/"source-value-comparison.json").read_text(encoding="utf-8"))
    a,b,at,m=[d[k] for k in ["A","B","A_transpose","M"]];man=[]
    fig,ax=plt.subplots(1,2,figsize=(11,4.4),constrained_layout=True)
    matrix_plot(ax[0],b["A"],"原矩陣 B：取第 1、3、4 欄",pivots=b["pivots"])
    matrix_plot(ax[1],b["R"],"RREF：主元欄成為標準座標",pivots=b["pivots"])
    finish(fig,"01-b-pivot-columns","B 的主元欄是第 1、3、4 欄。RREF 的其餘欄給出原欄的組合係數，例如 b₂=2b₁、b₅=−b₁+b₄。",["results.json:B.A/B.R"],man,"4×6 原矩陣與 RREF；第 1、3、4 欄加框")
    fig,ax=plt.subplots(1,2,figsize=(10,4.3),constrained_layout=True)
    matrix_plot(ax[0],a["A"],"A：四個原始列都非零")
    matrix_plot(ax[1],a["R"],"RREF：三個非零列、三個主元",pivots=a["pivots"])
    finish(fig,"02-a-rref","這個 A 有四個非零原始列，RREF 剩三個非零列，所以 rank A=3。第 3、5 欄是自由變數的位置。",["results.json:A.A/A.R"],man,"4×5 A 與其三主元 RREF")
    fig,ax=plt.subplots(1,3,figsize=(10,4.8),constrained_layout=True,gridspec_kw={"width_ratios":[2,1.3,1.5]})
    matrix_plot(ax[0],a["N"],"零空間基底 N",rows=["x₁","x₂","x₃","x₄","x₅"],cols=["n₁","n₂"],highlight_rows=a["free"])
    matrix_plot(ax[1],d["kernel_basis_change"]["free_coordinates_N"],"取 x₃、x₅ 座標",rows=["x₃","x₅"],cols=["n₁","n₂"])
    matrix_plot(ax[2],a["AN"],"A N = 0",cols=["n₁","n₂"])
    finish(fig,"03-null-free-coordinates","兩個向量都滿足 An=0；它們在自由座標 x₃、x₅ 上形成 2×2 單位矩陣。因此 sn₁+tn₂=0 的第 3、5 座標直接給 s=t=0。",["results.json:A.N/A.AN/kernel_basis_change.free_coordinates_N"],man,"N 的第 3、5 列為單位矩陣，右側 AN 全為零")
    fig,ax=plt.subplots(1,3,figsize=(10,5),constrained_layout=True,gridspec_kw={"width_ratios":[2,1.4,2]})
    matrix_plot(ax[0],a["N"],"原基底 N",cols=["n₁","n₂"])
    matrix_plot(ax[1],d["kernel_basis_change"]["K"],"座標變換 K",cols=["1","2"])
    matrix_plot(ax[2],d["kernel_basis_change"]["NK"],"新基底 N K",cols=["n₁","2n₁+n₂"])
    finish(fig,"04-change-null-basis","K 的行列式是 1，可逆。新基底是 n₁ 與 2n₁+n₂，仍張成原本的二維零空間；若 x=Nc，改用 NK 作基底後的座標為 K⁻¹c。",["results.json:kernel_basis_change"],man,"原零空間基底、可逆 2×2 K 與新基底")
    fig,ax=plt.subplots(1,2,figsize=(10,4.7),constrained_layout=True,gridspec_kw={"width_ratios":[1.2,1.7]})
    matrix_plot(ax[0],a["C"],"每個原始列的係數",rows=["r₁","r₂","r₃","r₄"],cols=["d₁","d₂","d₃"])
    matrix_plot(ax[1],a["D"],"三個 RREF 列向量",rows=["d₁","d₂","d₃"])
    fig.suptitle("r₁=3d₁+d₂+d₃；r₄=−2d₁−d₂+2d₃",fontsize=16)
    finish(fig,"05-original-row-coordinates","左表每列給出原始列在 d₁、d₂、d₃ 下的係數。四列滿足 3r₁−2r₂+r₃+r₄=0，因而只提供三個獨立方向。",["results.json:A.C/A.D/row_relation"],man,"原始四列在三個 RREF 列基底下的係數")
    fig,ax=plt.subplots(1,3,figsize=(13,4.5),constrained_layout=True,gridspec_kw={"width_ratios":[3,5,5]})
    matrix_plot(ax[0],a["C"],"C：4×3",cols=["a₁","a₂","a₄"],fontsize=14)
    matrix_plot(ax[1],a["D"],"D：3×5",rows=["c₁係數","c₂係數","c₃係數"],fontsize=14)
    matrix_plot(ax[2],a["CD"],"C D = A：4×5",fontsize=14)
    finish(fig,"06-rank-factorization","A=CD。D 先把五個輸入座標變成三個基底係數，C 再組合三個獨立欄；中間只需三個座標。",["results.json:A.C/A.D/A.CD"],man,"4×3 C、3×5 D 與乘積 A")
    fig,ax=plt.subplots(1,2,figsize=(9.5,4),constrained_layout=True,sharey=True)
    orig=arr(d["rref_column_candidate"]["left_constraint_on_original"])[0]
    reduced=arr(d["rref_column_candidate"]["left_constraint_on_candidate"])[0]
    for z,(data,title,color) in enumerate([(orig,"原矩陣的三個主元欄",BLUE),(reduced,"RREF 的三個主元欄",ORANGE)]):
        ax[z].bar(range(3),data,color=color,width=.55);ax[z].axhline(0,color="#8493a6",lw=.8)
        ax[z].set_xticks(range(3),["第1欄","第2欄","第4欄"]);ax[z].set_title(title);ax[z].set_ylim(-3,4)
        for j,y in enumerate(data):ax[z].text(j,y+(.15 if y>=0 else -.15),f"{y:g}",ha="center",va="bottom" if y>=0 else "top",fontsize=14)
    ax[0].set_ylabel("ℓᵀc，ℓ=(3,−2,1,1)")
    finish(fig,"07-column-space-check","原 A 的每一欄都滿足 ℓᵀc=0。RREF 的三個主元欄代入後得到 3、−2、1，因此這組向量位於不同的欄空間。",["results.json:rref_column_candidate"],man,"左零向量對原主元欄與 RREF 主元欄的內積比較")
    fig,ax=plt.subplots(figsize=(10.5,3.8),constrained_layout=True);ax.set_xlim(-.5,4.5);ax.set_ylim(1.6,-.6);ax.axis("off")
    for i,c in enumerate(a["all_column_bases"]):
        x=i%5;y=i//5;ok=c["is_basis"];color=GREEN if ok else GRAY
        ax.add_patch(patches.FancyBboxPatch((x-.43,y-.34),.86,.68,boxstyle="round,pad=.035",facecolor="#edf8f1" if ok else "#eff2f6",edgecolor=color,lw=1.5))
        ax.text(x,y-.1,"、".join(str(j+1) for j in c["indices"]),ha="center",fontsize=15)
        ax.text(x,y+.15,"基底" if ok else "相依",ha="center",fontsize=12,color=color)
    ax.set_title("從 A 的五欄選三欄：十組中有九組構成基底",pad=18)
    finish(fig,"08-many-column-bases","唯一失敗的三欄組合是第 1、2、3 欄，因為 a₃=a₁−5a₂。RREF 挑出的第 1、2、4 欄是一組方便的基底；其餘八組也能張成同一欄空間。",["results.json:A.all_column_bases"],man,"A 的十個三欄組合；九組基底、一組相依")
    fig,ax=plt.subplots(figsize=(8.5,4.7),constrained_layout=True)
    names=["A：4×5","Aᵀ：5×4","B：4×6"];rs=[a["rank"],at["rank"],b["rank"]];ns=[a["nullity"],at["nullity"],b["nullity"]]
    ax.barh(names,rs,color=BLUE,label="rank");ax.barh(names,ns,left=rs,color=ORANGE,label="nullity")
    for i,(r,n) in enumerate(zip(rs,ns)):
        ax.text(r/2,i,str(r),color="white",va="center",ha="center",fontsize=16)
        ax.text(r+n/2,i,str(n),color="white",va="center",ha="center",fontsize=16)
        ax.text(r+n+.12,i,f"輸入 {r+n} 維",va="center",fontsize=12)
    ax.set_xlim(0,7.2);ax.set_xticks(range(7));ax.set_xlabel("維度");ax.invert_yaxis();ax.legend(loc="lower left",bbox_to_anchor=(0,1.02),ncol=2,frameon=False)
    finish(fig,"09-transpose-dimensions","A 與 Aᵀ 的秩都是 3，零空間維度分別是 5−3=2 與 4−3=1。每一條總長度都是該矩陣的輸入維度。",["results.json:A/A_transpose/B rank,nullity,shape"],man,"A、A轉置與B的秩與零空間維度堆疊條")
    fig,ax=plt.subplots(1,2,figsize=(10,4.6),constrained_layout=True)
    for z in ax:
        z.axhline(0,color="#b9c1ca");z.axvline(0,color="#b9c1ca");z.set_xlim(-.5,2.7);z.set_ylim(-.5,2.0);z.set_aspect("equal");z.set_xticks([0,1,2]);z.set_yticks([0,1]);z.set_xlabel("第1座標");z.set_ylabel("第2座標")
    for v,c,label,offset in [((2,1),BLUE,"x=(2,1)",(.1,.12)),((0,1),GREEN,"Row 方向 (0,1)",(.15,.1)),((2,0),ORANGE,"Null 方向 (2,0)",(-.7,-.25))]:
        ax[0].annotate("",v,(0,0),arrowprops={"arrowstyle":"->","color":c,"lw":2.5});ax[0].text(v[0]+offset[0],v[1]+offset[1],label,color=c,fontsize=11)
    ax[0].plot([0,2],[1,1],"--",color=ORANGE);ax[0].set_title("輸入：(2,1)=(0,1)+(2,0)")
    ax[1].annotate("",(1,0),(0,0),arrowprops={"arrowstyle":"->","color":BLUE,"lw":2.5})
    ax[1].text(.9,.25,"M(2,1)=(1,0)",color=BLUE);ax[1].set_title("M(a,b)=(b,0)")
    finish(fig,"10-input-directions","M=[[0,1],[0,0]] 將第二座標送到輸出的第一座標。輸入的 Row 方向是 e₂，Null 方向是 e₁；Col M 與 Null M 恰好都是 span(e₁)，各自描述輸出與零輸入集合。",["results.json:M/M_grid"],man,"輸入分成直向列空間與橫向零空間，輸出落在橫軸")
    fig,ax=plt.subplots(figsize=(10,4.8),constrained_layout=True)
    labels=[];rankv=[];nullv=[];leftv=[]
    for e in d["edge_cases"]:
        z=e["description"];labels.append({"zero_2x3":"零矩陣 2×3","full_column_3x2":"滿欄秩 3×2","full_row_2x3":"滿列秩 2×3","invertible_2x2":"可逆 2×2"}[e["name"]]);rankv.append(z["rank"]);nullv.append(z["nullity"]);leftv.append(z["left_nullity"])
    ax.barh(labels,rankv,color=BLUE,label="rank");ax.barh(labels,nullv,left=rankv,color=ORANGE,label="nullity")
    for i,(r,n,l) in enumerate(zip(rankv,nullv,leftv)):
        if r:ax.text(r/2,i,str(r),color="white",ha="center",va="center",fontsize=15)
        if n:ax.text(r+n/2,i,str(n),color="white",ha="center",va="center",fontsize=15)
        ax.text(3.25,i,f"Null Aᵀ 維度：{l}",va="center",fontsize=12)
    ax.set_xlim(0,5.3);ax.set_xticks([0,1,2,3]);ax.set_xlabel("rank + nullity = 欄數");ax.invert_yaxis();ax.legend(loc="lower right")
    finish(fig,"11-rank-extremes","滿欄秩時 Null A 的維度是 0；滿列秩時可達整個輸出空間。零矩陣的全部輸入都在零空間；可逆方陣的兩個零空間皆為零維。",["results.json:edge_cases"],man,"四個邊界矩陣的秩、零空間維度與轉置零空間維度")
    fig,ax=plt.subplots(1,2,figsize=(10.5,4.6),constrained_layout=True)
    for i,(key,title) in enumerate([("minus10","a₄₅=−10：rank 3，nullity 2"),("plus10","a₄₅=+10：rank 4，nullity 1")]):
        matrix_plot(ax[i],sd[key]["R"],title,pivots=sd[key]["pivots"])
    finish(fig,"12-source-sign","原片在 12:32 顯示 +10，教師代入零方向驗算後，12:40 已改回 −10。+10 的矩陣有四個主元，原第二個零方向代入得到第 4 個分量 20；更正後的 −10 矩陣有三個主元、兩個自由變數。",["source-value-comparison.json:minus10/plus10/plus10_times_printed_N"],man,"右下角 −10 與 +10 的兩個精確 RREF")
    (FIG/"manifest.json").write_text(json.dumps({"figures":man,"count":len(man)},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"figures":len(man),"manifest":(FIG/"manifest.json").as_posix()}),flush=True)
    return man
if __name__=="__main__":run()
