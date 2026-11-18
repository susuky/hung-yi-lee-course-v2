"""Plots from fixed linear-independence data; no training or data resampling."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
font_manager.fontManager.addfont("C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],"font.size":12,
 "axes.titlesize":15,"axes.labelsize":12,"axes.unicode_minus":False,
 "figure.facecolor":"white","savefig.facecolor":"white",
 "axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False})
BLUE="#2563eb"; GREEN="#0f766e"; RED="#be123c"; ORANGE="#d97706"; GRAY="#64748b"
COLORS=[BLUE,ORANGE,GREEN]
def frame3(ax,title):
    ax.set(xlabel="x",ylabel="y",zlabel="z",title=title)
    ax.view_init(elev=24,azim=-58)
    ax.tick_params(labelsize=9)
def grid(ax):
    ax.grid(alpha=.18);ax.set_axisbelow(True)
def table_matrix(ax,a,title):
    ax.axis("off");ax.set_title(title,pad=15)
    table=ax.table(cellText=[[str(int(v)) if float(v).is_integer() else f"{v:g}" for v in row] for row in a],
                   cellLoc="center",loc="center")
    table.auto_set_font_size(False);table.set_fontsize(18);table.scale(.88,2.1)
    for (row,col),c in table.get_celld().items():c.set_edgecolor("#cbd5e1");c.set_facecolor("#f8fafc")

def draw(data=ROOT/"experiments/output/linear-independence-solutions-2016",out=ROOT/"assets/diagrams/linear-independence-solutions-2016",only=None):
    data=Path(data);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    d=np.load(data/"arrays.npz");r=json.loads((data/"results.json").read_text(encoding="utf-8"))
    manifest=[]
    def save(name,fig):
        p=out/(name+".png")
        if not only or name in only:fig.savefig(p,dpi=145,bbox_inches="tight",pad_inches=.22)
        plt.close(fig)
        with Image.open(p) as im:manifest.append({"path":p.relative_to(ROOT).as_posix(),"width":im.width,"height":im.height})
    ts=d["family_t"];x=d["family_x"];y=d["family_output"];D=d["three_columns_A"]

    # 01. Same target, continuously changing coefficients.
    f,axs=plt.subplots(1,2,figsize=(11.2,5.35))
    axs[0].plot(ts,x[:,0],color=BLUE,label="x₁ = x₂ = 1+t",lw=2.5)
    axs[0].plot(ts,x[:,2],color=ORANGE,label="x₃ = 1−t",lw=2.5)
    axs[0].scatter([0,1],[1,2],color=RED,zorder=5)
    axs[0].set(title="改變 t，係數沿直線移動",xlabel="t",ylabel="係數")
    axs[0].legend(loc="upper center",bbox_to_anchor=(.5,-.19),ncol=2)
    for j,color in enumerate(COLORS):axs[1].plot(ts,y[:,j],color=color,label=f"輸出第{j+1}分量 = {int(y[0,j])}",lw=2.3)
    axs[1].set(title="三個輸出分量都保持不變",xlabel="t",ylabel="Ax 的分量",ylim=(0,26))
    axs[1].legend(loc="upper center",bbox_to_anchor=(.5,-.19))
    for ax in axs:grid(ax)
    f.tight_layout();save("01-family-and-output",f)

    # 02. The proportional pair, both vectors in original 3D coordinates.
    f=plt.figure(figsize=(9.6,5.1));a=f.add_subplot(121,projection="3d");pair=d["pair_A"]
    for v,c,lab in zip(pair.T[[1,0]],[ORANGE,BLUE],["a₂ = (−10,30,15)","a₁ = (−4,12,6)"]):
        a.quiver(0,0,0,*v,color=c,arrow_length_ratio=.09,linewidth=2.3)
        a.plot([0,v[0]],[0,v[1]],[0,v[2]],color=c,label=lab,lw=2.3)
        a.scatter(*v,color=c,s=55,depthshade=False)
    frame3(a,"兩個欄向量在同一條直線上");a.set(xlim=(-12,1),ylim=(0,33),zlim=(0,17))
    a.legend(loc="upper left",bbox_to_anchor=(-.08,-.12),fontsize=10)
    b=f.add_subplot(122);b.axis("off")
    b.text(.05,.70,"a₂ = 2.5 a₁",fontsize=22,color=ORANGE)
    b.text(.05,.47,"−5 a₁ + 2 a₂ = 0",fontsize=20,color=BLUE)
    b.text(.05,.22,"係數 (−5,2) 不全為零。\n輸出卻是零向量。",fontsize=15,linespacing=1.7)
    f.tight_layout();save("02-proportional-pair",f)

    # 03. No two columns are proportional, but the third is the sum of two.
    f=plt.figure(figsize=(10,5.4));a=f.add_subplot(111,projection="3d")
    for j,(v,c) in enumerate(zip(D.T,COLORS),1):
        a.quiver(0,0,0,*v,color=c,arrow_length_ratio=.09,linewidth=2.5)
        a.plot([0,v[0]],[0,v[1]],[0,v[2]],color=c,label=f"a{j} = {tuple(int(k) for k in v)}")
    a.plot(*np.array([D[:,0],D[:,2]]).T,color=ORANGE,ls="--",lw=1.8)
    a.plot(*np.array([D[:,1],D[:,2]]).T,color=BLUE,ls="--",lw=1.8)
    frame3(a,"a₃ = a₁ + a₂：三欄放在一起才出現依賴")
    a.set(xlim=(0,8),ylim=(0,12),zlim=(0,7))
    a.legend(loc="upper left",bbox_to_anchor=(1.02,.88),fontsize=11)
    f.tight_layout();save("03-third-column-is-sum",f)

    # 04. Explicit component cancellation.
    f,axs=plt.subplots(1,2,figsize=(10.5,4.6))
    terms=D*np.array([1,1,-1])[None,:];pos=np.arange(3);w=.23
    for j,(c,lab) in enumerate(zip(COLORS,["a₁","a₂","−a₃"])):
        axs[0].bar(pos+(j-1)*w,terms[:,j],width=w,color=c,label=lab)
    axs[0].axhline(0,color=GRAY,lw=.8);axs[0].set(xticks=pos,xticklabels=["第1分量","第2分量","第3分量"],ylabel="加總前的各項",title="每一分量分別抵銷")
    axs[0].legend(ncol=3,loc="upper center",bbox_to_anchor=(.5,-.16));grid(axs[0])
    axs[1].axis("off")
    axs[1].text(.03,.75,"6 + 1 − 7 = 0\n3 + 8 − 11 = 0\n3 + 3 − 6 = 0",fontsize=22,linespacing=1.7)
    axs[1].text(.03,.15,"A(1,1,−1)ᵀ = (0,0,0)ᵀ",fontsize=18,color=GREEN)
    f.tight_layout();save("04-nonzero-coefficients-zero-output",f)

    # 05. Singleton definitions cover both cases directly.
    f,axs=plt.subplots(1,2,figsize=(10.2,4.4));q=np.linspace(-3,3,181)
    axs[0].plot(q,np.abs(q)*np.sqrt(14),color=BLUE,lw=2.5);axs[0].scatter([0],[0],color=RED,s=60,zorder=5)
    axs[0].set(title="只有向量 (1,2,3)",ylabel="‖c a‖₂",xlabel="係數 c")
    axs[0].text(.23,.88,"只有 c=0 時輸出為零",transform=axs[0].transAxes)
    axs[1].plot(q,np.zeros_like(q),color=GREEN,lw=3)
    axs[1].set(title="只有零向量 (0,0,0)",ylabel="‖c a‖₂",xlabel="係數 c",ylim=(-.5,1))
    axs[1].text(.05,.88,"每個 c 都給出零向量",transform=axs[1].transAxes)
    for ax in axs:grid(ax)
    f.tight_layout();save("05-singleton-test",f)

    # 06. All coefficients and their affine combinations.
    f,axs=plt.subplots(1,2,figsize=(10.8,4.6))
    al=d["affine_alphas"];xx=d["affine_combinations"]
    for j,(color,lab,mark) in enumerate(zip(COLORS,["x₁","x₂","x₃"],["o","x","s"])):
        axs[0].plot(al,xx[:,j],marker=mark,color=color,label=lab,ls="--" if j==1 else "-",lw=1.8)
    axs[0].axvspan(0,1,color="#dbeafe",alpha=.6)
    axs[0].set(title="α 可在 0 到 1 之外",xlabel="α",ylabel="(1−α)u + αv 的分量");axs[0].legend(ncol=3)
    affine_y=d["affine_outputs"];axs[1].plot(al,affine_y[:,0],"o-",color=BLUE,label="14")
    axs[1].plot(al,affine_y[:,1],"s-",color=ORANGE,label="22");axs[1].plot(al,affine_y[:,2],"^-",color=GREEN,label="12")
    axs[1].set(title="延長到線段外，仍是同一個 b",xlabel="α",ylabel="輸出分量",ylim=(8,25));axs[1].legend(title="b 的分量",ncol=3,loc="lower center")
    for ax in axs:grid(ax)
    f.tight_layout();save("06-two-solutions-affine-line",f)

    # 07. A translated nullspace.
    f=plt.figure(figsize=(9.2,5.4));a=f.add_subplot(111,projection="3d")
    a.plot(*d["homogeneous_x"].T,color=BLUE,lw=2.5,label="Ax=0：t(1,1,−1)")
    a.plot(*x.T,color=ORANGE,lw=2.5,label="Ax=b：(1,1,1)+t(1,1,−1)")
    a.scatter(0,0,0,color=BLUE,s=50);a.scatter(1,1,1,color=ORANGE,s=50)
    a.plot([0,1],[0,1],[0,1],color=GRAY,ls="--",lw=1.3)
    frame3(a,"把齊次解的直線平移到一個已知解")
    a.legend(loc="upper left",bbox_to_anchor=(1.02,.85),fontsize=11)
    f.tight_layout();save("07-nullspace-and-translation",f)

    # 08. Maximum independent column subsets.
    subs=r["matrices"]["three_columns"]["subsets"]
    subs=sorted(subs,key=lambda z:(len(z["columns_1based"]),z["columns_1based"]))
    labels=["∅" if not z["columns_1based"] else ",".join(map(str,z["columns_1based"])) for z in subs]
    sizes=np.array([len(z["columns_1based"]) for z in subs]);ranks=np.array([z["rank"] for z in subs]);p=np.arange(8)
    f,a=plt.subplots(figsize=(10.4,4.5))
    a.bar(p-.18,sizes,width=.36,color="#cbd5e1",label="選了幾欄")
    a.bar(p+.18,ranks,width=.36,color=[BLUE if z["independent"] else RED for z in subs],label="其中的 rank")
    a.set(xticks=p,xticklabels=labels,yticks=range(4),xlabel="所選欄位編號",ylabel="欄數／rank",title="每一對都獨立；三欄合起來 rank 仍是 2")
    a.legend(ncol=2,loc="upper left");grid(a);f.tight_layout();save("08-column-subsets",f)

    # 09. Every rank example from pages 13–14.
    names=[f"rank_example_{i}" for i in range(1,8)]
    rk=np.array([r["matrices"][k]["rank"] for k in names]);nu=np.array([r["matrices"][k]["nullity"] for k in names]);p=np.arange(7)
    f,a=plt.subplots(figsize=(11,4.7))
    a.bar(p,rk,color=BLUE,label="rank：獨立方向數");a.bar(p,nu,bottom=rk,color=ORANGE,label="nullity：自由係數數")
    for i,k in enumerate(names):
        m,n=r["matrices"][k]["shape"];a.text(i,n+.12,f"{m}×{n}",ha="center",fontsize=11)
        if rk[i]:a.text(i,rk[i]/2,str(rk[i]),ha="center",va="center",color="white",weight="bold")
        if nu[i]:a.text(i,rk[i]+nu[i]/2,str(nu[i]),ha="center",va="center",color="white",weight="bold")
    a.set(xticks=p,xticklabels=[f"例{i}" for i in range(1,8)],yticks=range(4),ylim=(0,4.3),ylabel="欄數",title="七個原例：rank + nullity = 欄數")
    a.legend(ncol=2,loc="upper center");grid(a);f.tight_layout();save("09-seven-rank-examples",f)

    # 10. Rank-one matrix has a coefficient plane.
    f=plt.figure(figsize=(11,5.2));a=f.add_subplot(121,projection="3d")
    plane=d["rank1_coefficients"]
    a.plot_surface(plane[:,:,0],plane[:,:,1],plane[:,:,2],alpha=.35,color=BLUE,edgecolor="none")
    a.scatter(2,-1,1,color=RED,s=50)
    frame3(a,"係數空間：兩個可自由改動的參數")
    b=f.add_subplot(122);outp=d["rank1_outputs"].reshape(-1,3)
    for j,c in enumerate(COLORS):b.plot(np.arange(len(outp)),outp[:,j],color=c,label=f"分量{j+1} = {int(outp[0,j])}",lw=2.5)
    b.set(title="625 組係數，輸出都為 (9,18,27)",xlabel="係數組編號",ylabel="輸出",ylim=(0,31));b.legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=3,fontsize=10);grid(b)
    f.tight_layout();save("10-rank-one-solution-plane",f)

    # 11. A new measurement restricted to the existing solution line.
    f,axs=plt.subplots(1,2,figsize=(11.2,4.7));me=d["measurement_values"]
    axs[0].plot(ts,me[:,0],color=BLUE,lw=3,label="(1,1,2)·x(t) = 4")
    axs[0].axhline(5,color=RED,ls="--",lw=2,label="若量到 5：沒有交點")
    axs[0].set(title="重複測量：整條線都給出 4",xlabel="t",ylabel="新增測量值",ylim=(2,6))
    axs[0].legend(loc="lower center",fontsize=11)
    axs[1].plot(ts,me[:,1],color=GREEN,lw=3,label="(1,0,0)·x(t) = 1+t")
    axs[1].axhline(1,color=GRAY,ls="--",label="測量值 1")
    axs[1].scatter([0],[1],color=RED,s=60,zorder=5)
    axs[1].annotate("t=0，x=(1,1,1)",(0,1),xytext=(.35,-1.3),arrowprops={"arrowstyle":"-","color":RED},color=RED)
    axs[1].set(title="新方向：一次測量選出一個位置",xlabel="t",ylabel="新增測量值")
    axs[1].legend(loc="upper left",fontsize=11)
    for ax in axs:grid(ax)
    f.tight_layout();save("11-adding-measurements",f)

    # 12. Rank of A and [A|b] across the four cases.
    keys=["original","redundant_consistent","new_row_value_1","redundant_conflicting"]
    labs=["原三條","補重複資訊 4","補 x₁=1","補矛盾資訊 5"];p=np.arange(4);w=.32
    f,a=plt.subplots(figsize=(10.7,4.9));ra=[r["systems"][k]["rank"] for k in keys];rb=[r["systems"][k]["augmented_rank"] for k in keys]
    a.bar(p-w/2,ra,width=w,color=BLUE,label="rank(A)");a.bar(p+w/2,rb,width=w,color=ORANGE,label="rank([A|b])")
    for i,lab in enumerate(["無限多解","無限多解","唯一解","無解"]):a.text(i,3.30,lab,ha="center",color=RED if i==3 else GREEN,fontsize=12)
    a.set(xticks=p,xticklabels=labs,yticks=range(4),ylim=(0,4.25),ylabel="rank",title="看新增方程改變了哪一個 rank");a.legend(ncol=2,loc="upper center");grid(a)
    f.tight_layout();save("12-consistency-and-rank",f)

    # 13. Two measurements reduce the rank-one solution plane to a line and a point.
    f=plt.figure(figsize=(12.5,4.8));line=d["rank1_added_row_line"]
    line=line[(line[:,2]>=.4-1e-12)&(line[:,2]<=1+1e-12)]
    titles=["原方程：自由度 2","再量 x₁=2：自由度 1","再量 x₂=−1：自由度 0"]
    for i,title in enumerate(titles):
        a=f.add_subplot(1,3,i+1,projection="3d")
        a.plot_surface(plane[:,:,0],plane[:,:,1],plane[:,:,2],alpha=.06,color=BLUE,edgecolor="none")
        if i==0:a.plot_surface(plane[:,:,0],plane[:,:,1],plane[:,:,2],alpha=.25,color=BLUE,edgecolor="none")
        if i==1:a.plot(*line.T,color=ORANGE,lw=2.5)
        if i==2:a.plot(*line.T,color=GRAY,ls="--",alpha=.35,lw=1.4)
        if i==2:a.scatter(2,-1,1,color=RED,s=70)
        frame3(a,title);a.set(xlim=(-4,22),ylim=(-2,2),zlim=(-1.3,2.2))
    f.tight_layout();save("13-plane-line-point",f)

    # 14. Independent columns and unreachable targets.
    f,axs=plt.subplots(1,2,figsize=(10.2,4.7))
    a=axs[0];a.axhline(0,color=BLUE,lw=3,label="span{(1,0)}")
    a.scatter([2,0],[0,1],color=[GREEN,RED],s=65,zorder=5)
    a.annotate("b=(2,0)：x=2",(2,0),xytext=(.65,-.7),color=GREEN)
    a.annotate("b=(0,1)：無解",(0,1),xytext=(.25,1.4),color=RED)
    a.set(xlim=(-1,3),ylim=(-1,2),xlabel="b₁",ylabel="b₂",title="只有一個非零欄：欄向量獨立")
    a.set_aspect("equal");grid(a)
    b=axs[1];b.axis("off")
    b.text(.03,.76,"A = (1,0)ᵀ",fontsize=23,color=BLUE)
    b.text(.03,.48,"可到達的目標：唯一解\n線外的目標：無解",fontsize=18,linespacing=1.8)
    b.text(.03,.10,"每個 b 的解數都是 0 或 1。",fontsize=15)
    f.tight_layout();save("14-independent-and-reachable",f)

    # 15. More unknowns than equations; every target for this full-row-rank example.
    f,axs=plt.subplots(1,2,figsize=(11.1,4.6))
    table_matrix(axs[0],np.array([[1,0,1],[0,1,1]]),"A：2 條方程，3 個未知數")
    q=np.linspace(-2,4,181)
    axs[1].plot(q,2-q,color=BLUE,label="x₁=2−t")
    axs[1].plot(q,3-q,color=ORANGE,label="x₂=3−t")
    axs[1].plot(q,q,color=GREEN,label="x₃=t")
    axs[1].set(title="b=(2,3)：一個參數可自由選",xlabel="t",ylabel="係數")
    axs[1].legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=3,fontsize=10);grid(axs[1]);f.tight_layout();save("15-wide-matrix-free-variable",f)

    # 16. Selecting the shortest representative on the same solution line.
    f,axs=plt.subplots(1,2,figsize=(10.8,4.6));norm=d["family_norm_squared"]
    axs[0].plot(ts,norm,color=BLUE,lw=2.5);axs[0].scatter([-1/3],[8/3],color=RED,s=60,zorder=5)
    axs[0].annotate("t=−1/3；平方長度=8/3",(-1/3,8/3),xytext=(-2.5,18),arrowprops={"arrowstyle":"->","color":RED},color=RED)
    axs[0].set(title="係數長度挑出一個代表",xlabel="t",ylabel="‖x(t)‖₂²")
    resid=np.linalg.norm(y-np.array([14,22,12]),axis=1)
    axs[1].plot(ts,resid,color=GREEN,lw=2);axs[1].set(title="整條線的方程殘差都接近零",xlabel="t",ylabel="‖Ax(t)−b‖₂")
    axs[1].ticklabel_format(axis="y",style="sci",scilimits=(0,0))
    for ax in axs:grid(ax)
    f.tight_layout();save("16-minimum-norm-representative",f)

    # 17. Order changes coordinates but preserves the vector relation.
    f,axs=plt.subplots(1,3,figsize=(11.4,4.3))
    table_matrix(axs[0],D,"原欄序；係數 (2,2,0)")
    table_matrix(axs[1],D[:,[2,0,1]],"改成 (a₃,a₁,a₂)；係數 (0,2,2)")
    table_matrix(axs[2],np.array([[14],[22],[12]]),"共同輸出 b")
    f.tight_layout();save("17-reorder-columns",f)

    # 18. Exact enumeration in a small, explicit finite universe.
    ranks=d["small_matrix_ranks"];counts=[int((ranks==i).sum()) for i in range(3)]
    f,axs=plt.subplots(1,2,figsize=(10.8,4.6))
    axs[0].bar(range(3),counts,color=[GRAY,ORANGE,BLUE])
    for i,c in enumerate(counts):axs[0].text(i,c+12,str(c),ha="center")
    axs[0].set(xticks=range(3),xlabel="rank",ylabel="矩陣數",ylim=(0,720),title="729 個 2×3 小整數矩陣")
    axs[1].bar([1,2,3],[counts[2],counts[1],counts[0]],color=[BLUE,ORANGE,GRAY])
    for i,c in zip([1,2,3],[counts[2],counts[1],counts[0]]):axs[1].text(i,c+12,str(c),ha="center")
    axs[1].set(xticks=[1,2,3],xlabel="nullity = 3 − rank",ylabel="矩陣數",ylim=(0,720),title="每一個至少留下一個自由方向")
    for ax in axs:grid(ax)
    f.tight_layout();save("18-small-integer-ranks",f)

    # 19. The rank-one example in free-coordinate (s,t) space.
    f,a=plt.subplots(figsize=(9.5,5.2));tt=np.linspace(-1,2,181);ss=(7-10*tt)/3
    a.plot(ss,tt,color=ORANGE,lw=2.5,label="x₁=2 ⇒ 3s+10t=7")
    a.axvline(-1,color=BLUE,lw=2,label="x₂=−1 ⇒ s=−1")
    a.scatter([-1],[1],color=RED,s=70,zorder=5)
    a.annotate("(s,t)=(−1,1)\nx=(2,−1,1)",(-1,1),xytext=(1.0,1.4),arrowprops={"arrowstyle":"->","color":RED},color=RED)
    a.set(xlim=(-5,5),ylim=(-.5,2),xlabel="s = x₂",ylabel="t = x₃",title="在兩個自由參數上逐條加入測量")
    a.legend(loc="lower left");grid(a);f.tight_layout();save("19-measurements-in-free-coordinates",f)

    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"manifest":str(out/"manifest.json")},ensure_ascii=False))
    return manifest
if __name__=="__main__":draw(only=set(sys.argv[1:]))
