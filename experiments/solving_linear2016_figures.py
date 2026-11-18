"""Figures from the saved exact elimination data; no new numerical experiment."""
from pathlib import Path
from fractions import Fraction
import argparse,json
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
def grid(ax):
    ax.grid(alpha=.18);ax.set_axisbelow(True)
def fmt(v):
    if isinstance(v,str):return v.replace("-","−")
    z=float(v)
    return str(int(z)).replace("-","−") if z.is_integer() else f"{z:.5g}".replace("-","−")
def table(ax,a,title,headers=None,rhs=False,font=16,zero_rows=()):
    ax.axis("off");ax.set_title(title,pad=15)
    txt=[[fmt(v) for v in row] for row in a]
    tb=ax.table(cellText=txt,colLabels=headers,cellLoc="center",loc="center")
    tb.auto_set_font_size(False);tb.set_fontsize(font);tb.scale(.95,1.8)
    offset=1 if headers else 0
    for (rr,cc),c in tb.get_celld().items():
        c.set_edgecolor("#cbd5e1");c.set_linewidth(.7)
        c.set_facecolor("#e2e8f0" if headers and rr==0 else "#f8fafc")
        if rhs and cc==len(txt[0])-1:c.set_facecolor("#dbeafe")
        if rr-offset in zero_rows:c.set_facecolor("#fee2e2")
    return tb
def draw(data=None,out=None,only=None):
    data=Path(data or ROOT/"experiments/output/solving-linear-equations-2016")
    out=Path(out or ROOT/"assets/diagrams/solving-linear-equations-2016");out.mkdir(parents=True,exist_ok=True)
    r=json.loads((data/"results.json").read_text(encoding="utf-8"));d=np.load(data/"arrays.npz")
    manifest=[]
    def save(name,f):
        p=out/(name+".png")
        if not only or name in only:f.savefig(p,dpi=145,bbox_inches="tight",pad_inches=.22)
        plt.close(f)
        with Image.open(p) as im:manifest.append({"path":p.relative_to(ROOT).as_posix(),"width":im.width,"height":im.height})
    f,ax=plt.subplots(1,2,figsize=(11.2,4.6))
    table(ax[0],r["source_matrices"]["nine_chapters"],"把三組禾束記成三列",["上禾 u","中禾 v","下禾 w","產量"],True)
    vals=[37/4,17/4,11/4]
    ax[1].bar(["上禾 u","中禾 v","下禾 w"],vals,color=[BLUE,ORANGE,GREEN])
    for i,(v,s) in enumerate(zip(vals,["37/4 = 9.25","17/4 = 4.25","11/4 = 2.75"])):ax[1].text(i,v+.25,s,ha="center",fontsize=12)
    ax[1].set(title="解出每一束的產量",ylabel="每束產量",ylim=(0,11));grid(ax[1])
    f.tight_layout();save("01-nine-chapters",f)

    f,axs=plt.subplots(1,3,figsize=(12.2,4.7));xx=np.linspace(-.5,5,300)
    titles=["原系統","第二列減第一列的 3 倍","再把第一列的 x₂ 消掉"]
    for j,ax in enumerate(axs):
        if j<2:ax.plot(xx,xx/3,color=BLUE,lw=2,label="x₁−3x₂=0")
        else:ax.axvline(3,color=BLUE,lw=2,label="x₁=3")
        if j==0:ax.plot(xx,10-3*xx,color=ORANGE,lw=2,label="3x₁+x₂=10")
        else:ax.axhline(1,color=ORANGE,lw=2,label="x₂=1")
        ax.scatter([3],[1],color=RED,s=55,zorder=5);ax.annotate("(3,1)",(3,1),xytext=(10,10),textcoords="offset points",color=RED)
        ax.set(title=titles[j],xlabel="x₁",ylabel="x₂",xlim=(-.5,5),ylim=(-2,4));grid(ax)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.17),fontsize=11)
    f.tight_layout();save("02-equivalent-intersections",f)

    f,axs=plt.subplots(1,2,figsize=(10.6,4.9));xx=np.linspace(-1,5,200)
    for j,ax in enumerate(axs):
        ax.plot(xx,10-3*xx,color=BLUE,lw=2.4,label="3x₁+x₂=10")
        if j==0:ax.plot(xx,xx/3,color=ORANGE,lw=2.4,label="x₁−3x₂=0")
        ax.scatter([3],[1],color=GREEN,s=55,zorder=5)
        ax.scatter([0],[10],color=RED,s=60,zorder=5,marker="x")
        ax.annotate("(0,10)",(0,10),xytext=(10,-5),textcoords="offset points",color=RED)
        ax.set(title=["兩個條件留下交點","第二列乘零後，只剩藍色直線"][j],xlabel="x₁",ylabel="x₂",xlim=(-1,5),ylim=(-5,13))
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.17));grid(ax)
    f.tight_layout();save("03-zero-scaling",f)

    f,axs=plt.subplots(1,3,figsize=(12,4.6))
    mats=[[[1,1,3],[1,-1,1]],[[1,1,3],[0,-2,-2]],[[1,1,3],[0,-2,1]]]
    for ax,a,title,answer in zip(axs,mats,["原系統","整列一起做 R₂−R₁","只改係數、漏了右邊"],["解：(2,1)","解：(2,1)","解：(3.5,−0.5)"]):
        table(ax,a,title,["x₁","x₂","右邊"],True,font=20)
        ax.text(.5,.15,answer,transform=ax.transAxes,ha="center",fontsize=17,color=RED if a==mats[2] else GREEN)
    f.tight_layout();save("04-keep-the-right-hand-side",f)

    f,axs=plt.subplots(1,3,figsize=(12.1,4.9))
    for ax,key,title,note in zip(axs,["ref_sample","not_ref","infinite"],["REF：階梯往右下走","不是 REF：第三列退回左邊","RREF：主元欄只留一個 1"],
        ["主元可為 2","領頭位置 1→3→2→6","主元在第 1、3、5 欄"]):
        table(ax,r["source_matrices"][key],title,font=14)
        ax.text(.5,.04,note,transform=ax.transAxes,ha="center",fontsize=12,color=GRAY)
    f.tight_layout();save("05-echelon-forms",f)

    f,axs=plt.subplots(2,2,figsize=(11.3,8.1))
    for ax,idx,title in zip(axs.flat,[0,3,4,6],["原矩陣","第 1 欄下方消成零","交換第 2、3 列","向下消去完成：REF"]):
        table(ax,r["manual_main_trace"]["snapshots"][idx]["matrix"],title,["x₁","x₂","x₃","x₄","x₅","右邊"],True,font=15)
    f.tight_layout(h_pad=2.8);save("06-forward-elimination",f)

    f,axs=plt.subplots(2,2,figsize=(11.3,8.1))
    for ax,idx,title in zip(axs.flat,[6,7,9,11],["先停在 REF","第三列除以 4","消掉第 4 欄上方","第二列乘 −1，再消第 3 欄"]):
        table(ax,r["manual_main_trace"]["snapshots"][idx]["matrix"],title,["x₁","x₂","x₃","x₄","x₅","右邊"],True,font=15)
    f.tight_layout(h_pad=2.8);save("07-backward-elimination",f)

    f,axs=plt.subplots(1,3,figsize=(12.2,5))
    for ax,key,title,note in zip(axs,["unique","infinite","inconsistent"],["一組解","無限多組解","無解"],
       ["每個變數欄都有主元","沒有矛盾列，x₂、x₄可自由選","第三列讀成 0=1"]):
        table(ax,r["traces"][key]["final"],title,rhs=True,font=15)
        ax.text(.5,.07,note,transform=ax.transAxes,ha="center",fontsize=11,color=RED if key=="inconsistent" else GREEN)
    f.tight_layout();save("08-three-solution-types",f)

    p=d["parameter_grid"];q=d["alternative_coordinates"]
    f,axs=plt.subplots(1,2,figsize=(11.2,5.2))
    for ax,a,title,labs in zip(axs,[p,q],["用 (s,t)=(x₂,x₅) 記錄","改用 (u,v)=(x₁,x₅) 記錄"],[("s","t"),("u","v")]):
        ax.scatter(a[:,0],a[:,1],c=p[:,0],cmap="viridis",s=24)
        ax.set(title=title,xlabel=labs[0],ylabel=labs[1]);grid(ax)
    axs[0].scatter([1],[-1],facecolors="none",edgecolors=RED,s=140,lw=2)
    axs[0].annotate("(1,−1)",(1,-1),xytext=(12,-25),textcoords="offset points",color=RED,bbox=dict(facecolor="white",edgecolor="none",alpha=.9,pad=2))
    axs[1].scatter([-8],[-1],facecolors="none",edgecolors=RED,s=140,lw=2)
    axs[1].annotate("(−8,−1)",(-8,-1),xytext=(12,-25),textcoords="offset points",color=RED,bbox=dict(facecolor="white",edgecolor="none",alpha=.9,pad=2))
    f.suptitle("u = −5−2s+t，v = t：同一批 169 組解的兩套座標",fontsize=17,y=1.02)
    f.tight_layout();save("09-change-free-coordinates",f)

    f,axs=plt.subplots(1,2,figsize=(11,4.9))
    kk=np.where((p[:,0]==1)&(p[:,1]==-1))[0][0];xx=d["parameter_x"][kk];yy=d["alternative_x"][kk]
    ids=np.arange(5)
    axs[0].bar(ids-.18,xx,width=.36,color=BLUE,label="s=1，t=−1")
    axs[0].bar(ids+.18,yy,width=.36,color=ORANGE,label="u=−8，v=−1")
    axs[0].set(xticks=ids,xticklabels=["x₁","x₂","x₃","x₄","x₅"],title="換了座標，五個分量都相同",ylabel="解向量的分量")
    axs[0].axhline(0,color=GRAY,lw=.8);axs[0].legend(loc="upper center",bbox_to_anchor=(.5,-.16));grid(axs[0])
    table(axs[1],[[fmt(v)] for v in xx],"共同的解 x = (−8,1,−3,3,−1)",font=20)
    f.tight_layout();save("10-one-solution-two-parameters",f)

    f,ax=plt.subplots(figsize=(8.7,5.9));vals=np.full((5,5),np.nan);labels={}
    for c in r["coordinate_pairs"]:
        i,j=np.array(c["coordinates_1based"])-1;vals[i,j]=1 if c["valid_free_coordinate_pair"] else -1
        labels[(i,j)]=("可選\n" if c["valid_free_coordinate_pair"] else "受限制\n")+f"det={c['determinant']}"
    ax.imshow(np.ma.masked_invalid(vals),cmap=matplotlib.colors.ListedColormap(["#fee2e2","#ccfbf1"]),vmin=-1,vmax=1)
    for (i,j),s in labels.items():ax.text(j,i,s,ha="center",va="center",fontsize=12,color=GREEN if vals[i,j]>0 else RED)
    ax.set(xticks=range(5),yticks=range(5),xticklabels=["x₁","x₂","x₃","x₄","x₅"],yticklabels=["x₁","x₂","x₃","x₄","x₅"],
           xlabel="第二個選定變數",ylabel="第一個選定變數",title="十種兩變數組合：五種能當自由座標")
    ax.set_xticks(np.arange(-.5,5,1),minor=True);ax.set_yticks(np.arange(-.5,5,1),minor=True);ax.grid(which="minor",color="white",lw=2);ax.tick_params(which="minor",bottom=False,left=False)
    f.tight_layout();save("11-which-coordinate-pairs",f)

    f,ax=plt.subplots(figsize=(10.1,5.3));tt=d["homogeneous_t"]
    for key,col,lab,style in [("homogeneous_pdf_middle_residual",ORANGE,"PDF 中間式 (−2t,t,1,0)","-"),("homogeneous_pdf_decomposition_residual",RED,"PDF 分解式 (2t,−t,1,0)","--"),("homogeneous_correct_residual",GREEN,"修正式 t(−2,1,1,0)","-")]:
        arr=d[key];err=np.max(np.abs(arr),axis=1) if arr.ndim==2 else np.abs(arr)
        ax.plot(tt,err,color=col,lw=2.3,label=lab,ls=style)
    ax.set(title="把三個式子代回 A，只有修正式對每個 t 都成立",xlabel="t",ylabel="max |Ax|")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.17));grid(ax);f.tight_layout();save("12-correct-the-homogeneous-family",f)

    f,axs=plt.subplots(1,2,figsize=(12.2,6.2))
    for ax,key,title in zip(axs,["block_diagonal_intermediate","block_zero_rows_moved"],["diag(R,R)：零列卡在中間","把全部零列移到底部：RREF"]):
        a=d[key];zeros=[i for i,row in enumerate(a) if not np.any(row)]
        table(ax,a,title,font=14,zero_rows=zeros)
    f.tight_layout();save("13-block-zero-rows",f)

    f,axs=plt.subplots(1,2,figsize=(11.5,5.4))
    for ax,dt in zip(axs,["float32","float64"]):
        for pp,col,lab,marker in [(False,ORANGE,"直接用 ε 當第一個主元","o"),(True,BLUE,"先交換兩列（部分選主元）","s")]:
            cs=[x for x in r["floating"] if x["dtype"]==dt and x["partial_pivot"]==pp]
            ax.plot([x["epsilon"] for x in cs],[x["max_solution_error"] for x in cs],marker=marker,ms=4,color=col,label=lab,lw=2)
        ax.set_xscale("log");ax.set_xticks([10.0**(-k) for k in range(2,15,2)]);ax.set_xticklabels(["10⁻²","10⁻⁴","10⁻⁶","10⁻⁸","10⁻¹⁰","10⁻¹²","10⁻¹⁴"]);ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter());ax.invert_xaxis();ax.set_yscale("symlog",linthresh=1e-17);ax.set_ylim(-1e-18,2)
        ax.set(title=dt,xlabel="ε（往右愈小）",ylabel="max |計算解 − (1,1)|")
        ax.set_yticks([0,1e-16,1e-12,1e-8,1e-4,1]);ax.set_yticklabels(["0","10⁻¹⁶","10⁻¹²","10⁻⁸","10⁻⁴","1"])
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.17),fontsize=10);grid(ax)
    f.suptitle("同一個良態系統：列交換大幅改變浮點計算結果",fontsize=17,y=1.02)
    f.tight_layout();save("14-tiny-pivot-errors",f)

    cs=[x for x in r["floating"] if x["dtype"]=="float32" and x["epsilon"]==1e-8]
    f,axs=plt.subplots(1,2,figsize=(11.3,5))
    for ax,c,title in zip(axs,cs,["直接消去：乘數約 10⁸","先交換：乘數約 10⁻⁸"]):
        a=np.column_stack([c["triangular_a"],c["triangular_b"]])
        table(ax,a,title,["x₁","x₂","右邊"],True,font=16)
        ans=c["x"];ax.text(.5,.11,f"回代得到 ({fmt(ans[0])},{fmt(ans[1])})",transform=ax.transAxes,ha="center",fontsize=17,color=GREEN if c["partial_pivot"] else RED)
    f.tight_layout();save("15-tiny-pivot-arithmetic",f)

    f,axs=plt.subplots(1,2,figsize=(11.2,4.9))
    choices=r["alternative_pivot_traces"]["main"];names=["first","last","largest"];cnt=[len(choices[k]["operations"]) for k in names]
    axs[0].bar(["先遇到的非零列","最後一個非零列","絕對值最大的列"],cnt,color=[BLUE,ORANGE,GREEN])
    for i,v in enumerate(cnt):axs[0].text(i,v+.3,str(v),ha="center")
    axs[0].set(title="同一矩陣，走三條消去路線",ylabel="本次實作的列運算次數",ylim=(0,17));grid(axs[0])
    table(axs[1],r["manual_main_trace"]["final"],"三條路最後得到相同 RREF",rhs=True,font=15)
    f.tight_layout();save("16-three-pivot-routes",f)
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"manifest":str(out/"manifest.json")},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data");p.add_argument("--out");p.add_argument("--only",nargs="*");a=p.parse_args();draw(a.data,a.out,a.only)
