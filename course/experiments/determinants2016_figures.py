"""Figures from saved determinant calculations; no random resampling."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon,Rectangle
from matplotlib.ticker import MaxNLocator,LogLocator,FuncFormatter
from PIL import Image
BLUE="#2563eb";ORANGE="#d97706";GREEN="#059669";PURPLE="#9333ea";INK="#172033";RED="#dc2626"
plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],"font.size":13,"axes.titlesize":16,"axes.labelsize":13,"figure.facecolor":"white","axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,"savefig.facecolor":"white","mathtext.fontset":"dejavusans"})
def val(x):return float(F(x)) if isinstance(x,str) else float(x)
def nfmt(v):
    f=F(float(v)).limit_denominator(100000)
    return str(f) if abs(float(f)-float(v))<1e-10 else f"{float(v):.4g}"
def matrix(ax,a,title="",font=20,selected=None):
    a=np.atleast_2d(a).astype(float);lim=max(1,float(np.abs(a).max()))
    ax.imshow(a,cmap="RdBu_r",vmin=-lim,vmax=lim,aspect="equal")
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            ax.text(j,i,nfmt(a[i,j]),ha="center",va="center",fontsize=font,color="white" if abs(a[i,j])>.65*lim else INK)
    if selected:
        for i,j in selected:ax.add_patch(Rectangle((j-.46,i-.46),.92,.92,fill=False,lw=3,ec="#fbbf24"))
    ax.set_title(title,pad=14);ax.set_xticks([]);ax.set_yticks([])
    ax.set_xticks(np.arange(-.5,a.shape[1],1),minor=True);ax.set_yticks(np.arange(-.5,a.shape[0],1),minor=True);ax.grid(which="minor",color="white",lw=1.6);ax.tick_params(which="minor",length=0)
    for s in ax.spines.values():s.set_visible(False)
def plane(ax,title):
    ax.axhline(0,color="#aab4c3",lw=.7);ax.axvline(0,color="#aab4c3",lw=.7);ax.grid(color="#e6eaf0");ax.set_aspect("equal");ax.set(xlabel="x",ylabel="y",title=title);ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.yaxis.set_major_locator(MaxNLocator(integer=True))
def shape(ax,p,title):
    p=np.asarray(p,float);ax.add_patch(Polygon(p[:4],facecolor=BLUE,alpha=.14,edgecolor=BLUE,lw=2))
    arrows=[(1,BLUE,"u"),(3,ORANGE,"v")]
    collinear=abs(p[1,0]*p[3,1]-p[1,1]*p[3,0])<1e-12
    if collinear:arrows.sort(key=lambda x:np.linalg.norm(p[x[0]]),reverse=True)
    for index,col,label in arrows:
        a=p[index];ax.annotate("",xy=a,xytext=(0,0),arrowprops={"arrowstyle":"->","color":col,"lw":2.5})
        if collinear:ax.scatter(*a,c=col,s=24,zorder=5)
        offset=(10,8) if index==1 else(-14,9)
        ax.annotate(label,xy=a,xytext=offset,textcoords="offset points",color=col,fontsize=16,weight="bold")
    lo=p.min(0);hi=p.max(0);span=max(1,(hi-lo).max());ax.set_xlim(lo[0]-.22*span,hi[0]+.22*span);ax.set_ylim(lo[1]-.22*span,hi[1]+.22*span);plane(ax,title)
def table(ax,rows,headers,font=13):
    ax.axis("off");t=ax.table(cellText=rows,colLabels=headers,cellLoc="center",loc="center",bbox=[0,0,1,.88]);t.auto_set_font_size(False);t.set_fontsize(font)
    for (i,j),c in t.get_celld().items():
        c.set_edgecolor("#ccd5e2");c.set_linewidth(.7);c.set_facecolor("#e8eef9" if i==0 else("#f7f9fc" if i%2 else"white"))
    return t
def make(data_dir,figure_dir,only=None):
    root=Path(data_dir);out=Path(figure_dir);out.mkdir(parents=True,exist_ok=True)
    z=np.load(root/"arrays.npz");r=json.loads((root/"results.json").read_text(encoding="utf-8"))
    rec={x["id"]:x for x in r["matrices"]+r["fresh_matrices"]}
    items=json.loads((out/"inventory.json").read_text(encoding="utf-8")) if only and (out/"inventory.json").exists() else []
    def save(fig,name,title):
        if only and name not in only:plt.close(fig);return
        items[:]=[x for x in items if x["name"]!=name]
        fig.savefig(out/(name+".png"),dpi=140,bbox_inches="tight",pad_inches=.24);plt.close(fig)
        with Image.open(out/(name+".png")) as im:w,h=im.size
        items.append({"name":name,"file":(out/(name+".png")).as_posix(),"title":title,"width":w,"height":h})
    fig,axes=plt.subplots(1,3,figsize=(12,4.2),layout="constrained")
    for ax,k,t in zip(axes,["original","swap","first_times_minus2"],["原來：det = 5","交換兩條邊：det = −5","u 乘 −2：det = −10"]):shape(ax,z["polygon_"+k],t)
    save(fig,"01-signed-area","行列式的正負記住方向")
    fig,axes=plt.subplots(1,3,figsize=(12,4.2),layout="constrained")
    for ax,k,t in zip(axes,["original","shear","collapse"],["原來：面積 5","u 改成 u+3v：面積 5","v 改成 2u：面積 0"]):shape(ax,z["polygon_"+k],t)
    save(fig,"02-shear-and-collapse","剪切保留面積，共線時面積歸零")
    fig,axes=plt.subplots(1,2,figsize=(10,4.7),layout="constrained")
    for ax,key,t in zip(axes,["triangle_vertices","triangle_translated"],["三個頂點：有向面積 11/2","所有點加 (7,−3)：仍是 11/2"]):
        p=z[key];ax.add_patch(Polygon(p,fc=GREEN,alpha=.15,ec=GREEN,lw=2));ax.plot(*np.vstack([p,p[0]]).T,color=GREEN)
        for i,v in enumerate(p):ax.scatter(*v,c=GREEN,s=30);ax.annotate(f"P{i+1}",v,xytext=(7,6),textcoords="offset points")
        ax.set_xlim(p[:,0].min()-1,p[:,0].max()+1);ax.set_ylim(p[:,1].min()-1,p[:,1].max()+1);plane(ax,t)
    save(fig,"03-triangle-area","用兩條邊計算三角形面積")
    fig,axes=plt.subplots(1,3,figsize=(12,4.2),layout="constrained")
    for ax,key,t in zip(axes,["row_linear_A","row_linear_Aprime","row_linear_combined"],["第一列 (2,1)：det = 5","第一列 (−1,2)：det = −10","第一列 (1,3)：det = −5"]):
        a=z[key];p=np.array([[0,0],a[0],a[0]+a[1],a[1]]);shape(ax,p,t)
    save(fig,"04-row-linearity","固定第二列，5 加 −10 得到 −5")
    fig,ax=plt.subplots(figsize=(8.5,4.7),layout="constrained");a=z["whole_matrix_scaling"]
    ax.plot(a[:,0],a[:,1],"-o",color=BLUE,label=r"$\det(tA)=5t^2$");ax.plot(a[:,0],5*a[:,0],"--",color=ORANGE,label=r"$t\det(A)=5t$")
    ax.axhline(0,color=INK,lw=.7);ax.set(xlabel="t",ylabel="行列式",title="兩列都乘 t，總共出現兩個 t");ax.legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2,frameon=False)
    save(fig,"05-whole-matrix-scaling","整張矩陣縮放時的次方")
    fig,axes=plt.subplots(2,3,figsize=(12,7.8),layout="constrained")
    labels=["原矩陣\n det = −7","交換第1／2列\n det = 7","第2列乘 −3\n det = −21","第3列減2倍第1列\n det = −21","第3列加1/6倍第2列\n det = −21"]
    for ax,a,t in zip(axes.flat,z["mixed_row_states"],labels):matrix(ax,a,t,font=21)
    ax=axes.flat[5];ax.plot(range(5),z["mixed_row_determinants"],"-o",color=PURPLE);ax.set(title="列運算後的行列式",xlabel="步驟",ylabel="det");ax.set_xticks(range(5));ax.axhline(0,color=INK,lw=.7)
    save(fig,"06-row-operation-track","用三種列運算追蹤行列式")
    fig,axes=plt.subplots(1,3,figsize=(12,4.5),layout="constrained")
    labels=["最後一個零對角在第2列","第2列減 4/3 倍第3列","第2列加 1/3 倍第4列"]
    for ax,a,t in zip(axes,z["last_zero_states"],labels):matrix(ax,a,t,font=18,selected=[(1,j) for j in range(4)])
    save(fig,"07-last-zero-diagonal","保留最後零對角那列，清掉它右邊的數")
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.7),layout="constrained");a=z["parameter_curve"]
    axes[0].plot(a[:,0],a[:,1],color=BLUE,lw=2);axes[0].axhline(0,color=INK,lw=.8);axes[0].scatter([-3],[0],c=RED,s=60,zorder=5);axes[0].annotate("c = −3",(-3,0),xytext=(-2.5,6),arrowprops={"arrowstyle":"->"});axes[0].set(title=r"$\det A(c)=-3c-9$",xlabel="c",ylabel="det")
    axes[1].plot(a[:,0],a[:,3],"o",color=PURPLE,ms=4);axes[1].set(title="在 c=−3 少掉一個獨立方向",xlabel="c",ylabel="rank",ylim=(1.7,3.3),yticks=[2,3])
    save(fig,"08-parameter-c","同一個參數同時改變行列式與秩")
    fig,axes=plt.subplots(1,3,figsize=(10.8,4),layout="constrained")
    for ax,k,t in zip(axes,["product_A","product_B","product_AB"],["A：det = 5","B：det = −5","AB：det = −25"]):matrix(ax,z[k],t)
    save(fig,"09-determinant-product","連續做兩個變換，方向與倍率相乘")
    fig,axes=plt.subplots(2,2,figsize=(10.5,8),layout="constrained");a=z["cofactor_1_to_9_A"]
    matrix(axes[0,0],a,"沿第2列展開",selected=[(1,j) for j in range(3)])
    for ax,j in zip([axes[0,1],axes[1,0],axes[1,1]],range(3)):
        m=np.delete(np.delete(a,1,axis=0),j,axis=1);c=z["cofactor_1_to_9_cofactors"][1,j];matrix(ax,m,f"C₂{j+1} = {nfmt(c)}；貢獻 {nfmt(a[1,j]*c)}")
    save(fig,"10-cofactor-row2","三個子矩陣給出 24 − 60 + 36")
    fig,axes=plt.subplots(1,3,figsize=(11,4.1),layout="constrained")
    for ax,k,t in zip(axes,["cofactor_1_to_9_A","cofactor_1_to_9_cofactors","cofactor_1_to_9_Aadj"],["原課 A","cofactor 矩陣 C","ACᵀ = 0"]):matrix(ax,z[k],t)
    save(fig,"11-cofactor-matrix","正負棋盤只決定前面的乘號")
    fig,axes=plt.subplots(2,2,figsize=(10.7,8),layout="constrained")
    for ax,n in zip(axes.flat,[2,3,4]):matrix(ax,z[f"tridiagonal_T{n}"],f"T{n}：det = {nfmt(z['tridiagonal_D'][n])}",font=20)
    ax=axes.flat[3];ax.stem(range(19),z["tridiagonal_D"][:19],basefmt=" ",linefmt=BLUE,markerfmt="o");ax.set(title="從 D₀=1 開始",xlabel="n",ylabel="Dₙ",xticks=[0,3,6,9,12,15,18],yticks=[-1,0,1]);ax.grid(axis="y",alpha=.2)
    save(fig,"12-tridiagonal-recurrence","尺寸變大，餘因子仍回到同一種矩陣")
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout="constrained");d=z["tridiagonal_D"];points=np.array([[d[n],d[n-1]] for n in range(1,7)])
    offsets=[(12,4),(8,-18),(-37,-14),(-50,5),(-10,10),(10,10)]
    for i,p in enumerate(points):
        q=points[(i+1)%6];axes[0].annotate("",xy=q,xytext=p,arrowprops={"arrowstyle":"->","color":BLUE,"lw":2,"shrinkA":8,"shrinkB":8});axes[0].scatter(*p,c=BLUE,s=50);axes[0].annotate(f"n={i+1}",p,xytext=offsets[i],textcoords="offset points",fontsize=12)
    axes[0].set(xlim=(-1.6,1.6),ylim=(-1.6,1.6),xlabel="Dₙ",ylabel="Dₙ₋₁",title="兩個相鄰值一起走六步");axes[0].set_aspect("equal");axes[0].grid(alpha=.25);axes[0].set_xticks([-1,0,1]);axes[0].set_yticks([-1,0,1])
    axes[1].axis("off");inset=axes[1].inset_axes([.28,.64,.44,.32]);matrix(inset,z["recurrence_transition_powers"][1],"M",font=21);axes[1].text(.5,.53,r"$M^3=-I,\qquad M^6=I$",ha="center",fontsize=23);axes[1].text(.5,.23,"999 ≡ 3（mod 6）\nD₉₉₉ = −1",ha="center",fontsize=23)
    save(fig,"13-six-state-cycle","六步週期來自狀態轉換矩陣")
    fig,axes=plt.subplots(1,3,figsize=(12,4.4),layout="constrained")
    for ax,v,col in zip(axes,r["tridiagonal"]["variants"],[BLUE,ORANGE,GREEN]):
        y=np.array([val(x) for x in v["sequence"]]);ax.plot(range(len(y)),y,"-o",ms=3,color=col);ax.set(title=f"a={v['diagonal']}, b={v['upper']}, c={v['lower']}",xlabel="n",ylabel="Dₙ")
        if v["diagonal"]==3:ax.set_yscale("log")
        ax.grid(alpha=.2)
    save(fig,"14-tridiagonal-variants","改三條對角線後，遞迴仍能直接計算")
    fig,axes=plt.subplots(1,2,figsize=(10,11),layout="constrained");rows=r["row_coordinate_expansion"]["one_to_nine"]["terms"]
    choices=np.array([x["columns_1based"] for x in rows]);axes[0].imshow(choices,cmap="Pastel1",vmin=1,vmax=3,aspect="auto")
    for i,row in enumerate(choices):
        for j,x in enumerate(row):axes[0].text(j,i,str(x),ha="center",va="center",fontsize=12)
    axes[0].set_xticks([0,1,2],["第1列","第2列","第3列"]);axes[0].set_yticks(range(27),[str(i+1) for i in range(27)]);axes[0].set_title("每一列各選哪一欄？")
    values=np.array([val(x["determinant"]) for x in rows]);colors=[GREEN if x["is_permutation"] else "#cbd5e1" for x in rows]
    axes[1].barh(range(27),values,color=colors);axes[1].invert_yaxis();axes[1].set_ylim(26.5,-.5);axes[1].set_yticks(range(27),["排列" if x["is_permutation"] else "" for x in rows]);axes[1].axvline(0,c=INK,lw=.8);axes[1].set(title="6 個排列候選的貢獻",xlabel="帶符號的乘積")
    for i,v in enumerate(values):
        if v:axes[1].annotate(nfmt(v),(v,i),xytext=(4 if v>0 else -4,0),textcoords="offset points",ha="left" if v>0 else"right",va="center",fontsize=11)
    axes[1].set_xlim(-135,125)
    save(fig,"15-twenty-seven-terms","27 個分枝全部保留，再篩出排列")
    fig,axes=plt.subplots(2,3,figsize=(11,7.7),layout="constrained")
    for ax,t in zip(axes.flat,rec["cofactor_1_to_9"]["permutation_terms"]):
        p=np.array(t["permutation"])-1;m=np.eye(3)[p];matrix(ax,m,f"π={tuple(int(x+1) for x in p)}\n逆序數 {t['inversions']}，符號 {t['sign']:+d}",font=18)
    save(fig,"16-permutation-signs","排列的逆序數決定正負")
    fig,axes=plt.subplots(1,2,figsize=(9.7,4.6),layout="constrained")
    for ax,p,s in zip(axes,[[3,2,1,4],[4,3,2,1]],[-1,1]):matrix(ax,z["sparse4_A"],f"選欄 {tuple(p)}：貢獻 {s:+d}",selected=[(i,j-1) for i,j in enumerate(p)],font=20)
    save(fig,"17-sparse-four","兩個非零乘積剛好互相抵消")
    fig,axes=plt.subplots(1,2,figsize=(9.7,4.5),layout="constrained");matrix(axes[0],z["sarrus4_counter_A"],"交換 I₄ 的前兩列",font=22)
    bars=axes[1].bar(["八條環繞線","完整排列公式"],[0,-1],color=[ORANGE,BLUE]);axes[1].bar_label(bars,labels=["0","−1"],padding=5);axes[1].set(title="4×4 共有 24 個排列項",ylabel="算出的值",ylim=(-1.3,.4));axes[1].axhline(0,c=INK,lw=.8)
    save(fig,"18-sarrus-four-counter","三階的環繞記法到了四階就漏項")
    fig,ax=plt.subplots(figsize=(9.5,4.7),layout="constrained");terms=rec["cofactor_1_to_9"]["permutation_terms"]
    for j in range(3):
        tt=[x for x in terms if x["permutation"][0]==j+1];v=[val(x["term"]) for x in tt];ax.bar(np.array([j-.16,j+.16]),v,width=.28,color=[BLUE,ORANGE]);ax.text(j,115,f"合計 {nfmt(sum(v))}",ha="center",fontsize=14)
    ax.set_xticks([0,1,2],[r"含 $a_{11}$ 的兩項",r"含 $a_{12}$ 的兩項",r"含 $a_{13}$ 的兩項"]);ax.set(ylabel="帶符號的乘積",title="把六項按第一列選到的欄分組",ylim=(-125,140));ax.axhline(0,c=INK,lw=.8)
    save(fig,"19-cofactor-grouping","−3、12、−9 相加得到原矩陣的行列式")
    fig,axes=plt.subplots(2,2,figsize=(10,8),layout="constrained")
    for ax,k,t in zip(axes.flat,["adjugate_nonsymmetric_A","adjugate_nonsymmetric_cofactors","adjugate_nonsymmetric_adjugate","adjugate_nonsymmetric_Aadj"],["A：det = −51","C：先算每個 cofactor","adj(A)=Cᵀ：再轉置","A adj(A)=−51 I"]):matrix(ax,z[k],t)
    save(fig,"20-adjugate-identity","轉置後，對角格才對到同一列的展開")
    fig,axes=plt.subplots(2,2,figsize=(10,7.5),layout="constrained")
    for ax,k,t in zip(axes.flat,["cofactor_1_to_9_A","cofactor_1_to_9_adjugate","rank_one3_A","rank_one3_adjugate"],["rank(A)=2，det=0","rank(adj A)=1","rank(A)=1，det=0","adj A=0"]):matrix(ax,z[k],t)
    save(fig,"21-singular-adjugates","相同的零行列式，伴隨矩陣保留的資訊不同")
    fig,axes=plt.subplots(1,3,figsize=(12,4.4),layout="constrained");a=z["entry_cofactor_sensitivity"]
    for ax,j in zip(axes,range(3)):
        q=a[(a[:,0]==0)&(a[:,1]==j)];ax.plot(q[:,2],q[:,3],"-o",color=[BLUE,ORANGE,GREEN][j]);ax.set(title=f"只改 a₁{j+1}：斜率 C₁{j+1}={nfmt(z['adjugate_nonsymmetric_cofactors'][0,j])}",xlabel="加入的 t",ylabel="det(A+tE₁ⱼ)");ax.grid(alpha=.2)
    save(fig,"22-entry-sensitivity","cofactor 是只動一格時的精確斜率")
    fig,axes=plt.subplots(2,2,figsize=(10.5,8),layout="constrained");matrix(axes[0,0],z["cramer3_A"],"A：det = 8；b=(0,−2,4)")
    for ax,j,d in zip([axes[0,1],axes[1,0],axes[1,1]],range(3),[8,-16,24]):matrix(ax,z["cramer_replaced"][j],f"B{j+1}：det = {d}，x{j+1}={d//8}",selected=[(i,j) for i in range(3)])
    save(fig,"23-cramer-columns","依序把第 j 欄換成 b")
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,x,title in zip(axes,r["singular_cramer"],["b=(6,15,24)：相容","b=(1,0,0)：矛盾"]):
        table(ax,[["det A",x["det_A"]],["三個換欄 det",", ".join(x["det_B"])],["rank A",x["rank_A"]],["rank [A|b]",x["rank_augmented"]]],["項目","結果"],font=14);ax.set_title(title)
    save(fig,"24-singular-cramer","分母為零時，改看方程的相容性")
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout="constrained");d=z["dense_costs"]
    axes[0].plot(d[1:,0],d[1:,1],"-o",c=BLUE,label="完整排列項 n!");axes[0].plot(d[1:,0],d[1:,2],"-s",c=ORANGE,label="密集消去的乘減對");axes[0].set_yscale("log");axes[0].set(title="兩種公式的計數規模",xlabel="n",ylabel="項／乘減對數");axes[0].legend(loc="upper center",bbox_to_anchor=(.5,-.18),fontsize=11,frameon=False)
    q=z["algorithm_counts"]
    for j,c,l in [(0,BLUE,"Iₙ"),(1,ORANGE,"Iₙ＋全1矩陣"),(2,GREEN,"三對角全1")]:
        a=q[q[:,1]==j];axes[1].plot(a[:,0],a[:,2],"-o",c=c,label=l)
    axes[1].set_yscale("log");axes[1].set(title="略過零元素後的實際遞迴呼叫",xlabel="n",ylabel="呼叫次數");axes[1].legend(loc="upper center",bbox_to_anchor=(.5,-.18),fontsize=11,frameon=False)
    save(fig,"25-cost-growth","有結構的矩陣可以少做很多展開")
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.9),layout="constrained");a=z["scale_results"]
    for e,c in [(-10,BLUE),(10,ORANGE)]:
        q=a[a[:,1]==e];axes[0].plot(q[:,0],q[:,4],"-o",c=c,label=rf"$A=2^{{{e}}}I_n$")
    axes[0].set(title="sign=+1，logabsdet 保持有限",xlabel="n",ylabel="log|det A|");axes[0].legend(loc="upper center",bbox_to_anchor=(.5,-.17),ncol=2,fontsize=11,frameon=False)
    table(axes[1],[[str(n),"非零有限" if n<128 else "0","非零有限" if n<128 else "∞"] for n in [1,8,32,128,512]],["n","det(2⁻¹⁰ Iₙ)","det(2¹⁰ Iₙ)"],font=14);axes[1].set_title("float64 的 det 結果；κ₂ 皆為 1")
    save(fig,"26-slogdet-scale","符號與對數大小分開保存")
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    for ax,dtype in zip(axes,["float32","float64"]):
        q=[x for x in r["floating_point"]["rounded_input"] if x["dtype"]==dtype];xs=[x["q"] for x in q];ratio=[val(x["stored_input_det"])/val(x["intended_det"]) for x in q]
        ax.plot(xs,[1]*len(q),"--",c="#94a3b8",label="設計的 det");ax.plot(xs,ratio,"-o",c=BLUE,label="儲存後的 det");ax.set(title=dtype,xlabel=r"q，設計 $\varepsilon=2^{-q}$",ylabel="相對於設計值的比率",xticks=xs,yticks=[0,1],ylim=(-.15,1.2));ax.legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2,fontsize=11,frameon=False)
    save(fig,"27-rounded-input","先檢查 1+ε 實際存成什麼數")
    fig,axes=plt.subplots(2,2,figsize=(10,7.5),layout="constrained");matrix(axes[0,0],z["identity3_A"],"用 I₃ 看 C₃₃ 的 minor")
    matrix(axes[0,1],z["printed_wrong_C33"],"重複錯 minor 後，C₃₃ 變成 0",selected=[(2,2)])
    matrix(axes[1,0],z["cycle3_A"],"循環矩陣：det=1",selected=[(0,1)])
    table(axes[1,1],[["−a₂₁a₃₃ + a₂₃a₃₁","+1"],["−a₂₁a₃₃ − a₂₃a₃₁","−1"]],["C₁₂ 的兩個符號寫法","結果"],font=15);axes[1,1].set_title("把完整負號展開再代值")
    save(fig,"28-index-corrections","兩個小矩陣讓原稿誤植立即現形")
    (out/"inventory.json").write_text(json.dumps(items,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"figures":len(items),"out":out.as_posix()},ensure_ascii=False))
    return items
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",default="experiments/output/determinants-2016/main");p.add_argument("--out",default="assets/diagrams/determinants-2016");p.add_argument("--only",nargs="*");a=p.parse_args();make(a.data,a.out,a.only)
