"""Figures from saved eigen2016 results. Does not run the main calculation."""
from pathlib import Path
from fractions import Fraction
import argparse,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator, FuncFormatter
from PIL import Image
fp=next((p for p in [Path(r"C:\Windows\Fonts\msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
FONT=FontProperties(fname=str(fp)) if fp else FontProperties(family="DejaVu Sans")
plt.rcParams.update({"font.family":[FONT.get_name(),"DejaVu Sans"],"font.size":12,"axes.titlesize":15,"axes.labelsize":12,"axes.unicode_minus":False,"figure.facecolor":"white","savefig.facecolor":"white","mathtext.fontset":"dejavusans"})
BLUE="#2867b2";ORANGE="#d77019";GREEN="#18765c";RED="#b83842";PURPLE="#7750a0";GRAY="#66788b"
def fmt(x):
    f=Fraction(float(x)).limit_denominator(10000)
    return str(f) if abs(float(f)-float(x))<1e-9 else f"{float(x):.3g}"
def tup(v):return "("+", ".join(fmt(t) for t in np.asarray(v).ravel())+")"
def clean(a,equal=False):
    a.spines[["top","right"]].set_visible(False);a.axhline(0,color="#aeb9c5",lw=.8);a.axvline(0,color="#aeb9c5",lw=.8);a.grid(alpha=.14)
    if equal:a.set_aspect("equal",adjustable="box")
def arrow(a,v,color,label="",start=(0,0),offset=(7,7),lw=2.3):
    start=np.asarray(start,float);v=np.asarray(v,float)
    if np.linalg.norm(v):a.annotate("",xy=start+v,xytext=start,arrowprops={"arrowstyle":"->","color":color,"lw":lw},zorder=4)
    a.scatter(*(start+v),s=28,color=color,zorder=5)
    if label:a.annotate(label,start+v,xytext=offset,textcoords="offset points",color=color,fontsize=12)
def mat(a,x,title="",cols=None,rows=None,fs=16):
    x=np.asarray(x);m,n=x.shape
    a.imshow(np.zeros((m,n)),cmap=ListedColormap(["#eff4f9"]),aspect="auto",vmin=0,vmax=1)
    for i in range(m):
        for j in range(n):a.text(j,i,fmt(x[i,j]),ha="center",va="center",fontsize=fs,color="#18344c")
    a.set_xticks(range(n),cols if cols is not None else [str(j+1) for j in range(n)])
    a.set_yticks(range(m),rows if rows is not None else [str(i+1) for i in range(m)])
    a.tick_params(length=0,pad=7,top=True,labeltop=True,bottom=False,labelbottom=False)
    a.set_xticks(np.arange(-.5,n,1),minor=True);a.set_yticks(np.arange(-.5,m,1),minor=True);a.grid(which="minor",color="white",lw=2);a.tick_params(which="minor",length=0)
    for p in a.spines.values():p.set_visible(False)
    a.set_title(title,pad=28)
def table(a,rows,columns,title,fs=12):
    a.axis("off");t=a.table(cellText=rows,colLabels=columns,loc="center",cellLoc="center")
    t.auto_set_font_size(False);t.set_fontsize(fs);t.scale(1,1.9)
    for (i,j),c in t.get_celld().items():c.set_edgecolor("white");c.set_facecolor("#dce8f4" if i==0 else "#f0f5fa")
    a.set_title(title,pad=18)
def plane(a,points,title,color=BLUE):
    u,v=np.meshgrid(np.linspace(-2,2,5),np.linspace(-2,2,5))
    sign=1 if np.allclose(points[1],points[2]) else -1
    a.plot_surface(u,v,sign*v,color=color,alpha=.12,edgecolor="white",linewidth=.5)
    mask=np.any(points!=0,axis=0);a.scatter(*points[:,mask],color=color,s=24)
    a.scatter(0,0,0,s=90,facecolors="white",edgecolors=RED,linewidth=2,zorder=10)
    a.set(xlabel="x₁",ylabel="x₂",zlabel="x₃",title=title,xlim=(-2.4,2.4),ylim=(-2.4,2.4),zlim=(-2.4,2.4))
    a.view_init(elev=22,azim=-57)
def draw(source,outdir):
    source=Path(source);out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    z=np.load(source/"arrays.npz");r=json.loads((source/"results.json").read_text(encoding="utf-8"));manifest=[]
    def save(fig,key,alt,caption):
        for axis in fig.axes:
            for coordinate in [axis.xaxis,axis.yaxis]:
                if coordinate.get_scale()=="log":
                    coordinate.set_major_formatter(FuncFormatter(lambda v,pos: f"1e{int(round(np.log10(v)))}" if v>0 and abs(np.log10(v)-round(np.log10(v)))<1e-8 else ""))
                    coordinate.set_minor_formatter(FuncFormatter(lambda v,pos: ""))
        p=out/(key+".png");fig.savefig(p,dpi=140,bbox_inches="tight");w,h=Image.open(p).size
        try:rel=p.resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:rel=p.as_posix()
        manifest.append({"key":key,"path":rel,"width":w,"height":h,"alt":alt,"caption":caption,"data_source":source.as_posix()});plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(11.8,4.2),gridspec_kw={"width_ratios":[3,1,1]},constrained_layout=True)
    mat(ax[0],z["intro_A"],"原課矩陣 A");mat(ax[1],z["intro_v"],"v");mat(ax[2],z["intro_Av"],"Av = 4v")
    save(fig,"01-original-eigenpair","原課三階矩陣、輸入向量與四倍輸出並列。","逐列相乘得到 (4,-4,4)，因此非零向量 (1,-1,1) 對應特徵值4。")
    fig,ax=plt.subplots(1,4,figsize=(13,4),constrained_layout=True)
    for a,j in zip(ax,[5,3,1,2]):
        l=z["scalar_values"][0,j];v=z["scalar_input"].ravel();y=z["scalar_outputs"][:,j]
        arrow(a,y,RED,"λv",offset=(7,-10),lw=3.6);arrow(a,v,BLUE,"v",offset=(-19,8))
        a.set(xlim=(-2.6,3),ylim=(-4.6,5),title="λ = "+fmt(l));clean(a,True)
    save(fig,"02-positive-negative-zero","四個面板顯示正倍率、縮小、反向與零輸出。","特徵值可以為2、1/2、-1或0；輸入向量保持非零。λ=0時輸出落在原點。")
    fig,ax=plt.subplots(1,2,figsize=(11,4.7),constrained_layout=True)
    for a,name in zip(ax,["原格點","Shear：x′=x+2y"]):
        trans=np.eye(2) if name=="原格點" else z["shear_A"]
        for k in range(-2,3):
            q=trans@np.array([[-2,2],[k,k]]);a.plot(*q,color=GRAY,alpha=.4)
            q=trans@np.array([[k,k],[-2,2]]);a.plot(*q,color=GRAY,alpha=.4)
        arrow(a,trans@np.array([2,0]),BLUE,"水平向量",offset=(-65,-22))
        arrow(a,trans@np.array([1,1]),ORANGE,"(1,1)" if name=="原格點" else "(3,1)",offset=(7,7))
        a.set(xlim=(-6.6,6.6),ylim=(-2.8,2.8),title=name);clean(a,True)
    save(fig,"03-shear-fixed-line","Shear前後格點與一條不動的水平向量。","m=2時，所有非零水平向量的倍率為1；離開水平軸後就會改變方向。")
    fig,a=plt.subplots(figsize=(7,6),constrained_layout=True)
    for d,col in [(np.array([2,1]),BLUE),(np.array([-1,2]),ORANGE)]:
        a.plot([-2*d[0],2*d[0]],[-2*d[1],2*d[1]],color=col,alpha=.28)
    arrow(a,[2,1],BLUE,"λ=1：固定",offset=(8,8))
    arrow(a,[-1,2],ORANGE,"v=(-1,2)",offset=(-93,10))
    arrow(a,[1,-2],RED,"Av=-v",offset=(8,-10))
    a.set(xlim=(-4.6,4.6),ylim=(-4.6,4.6),xlabel="x",ylabel="y",title="兩條鏡射特徵直線");clean(a,True)
    save(fig,"04-reflection-eigenlines","鏡面方向固定，垂直方向反向，兩條直線分別標示。","對 y=x/2 鏡射，(2,1) 的特徵值是1，(-1,2) 的特徵值是-1。")
    dirs=np.array([[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1],[0,-1],[1,-1]]).T
    fig,ax=plt.subplots(1,3,figsize=(11.8,4),constrained_layout=True)
    for a,s,title in zip(ax,[1,2,.5],["原輸入","2I：每個非零方向都放大2倍","I/2：每個非零方向都縮半"]):
        for v in dirs.T:arrow(a,s*v,BLUE)
        a.set(xlim=(-2.4,2.4),ylim=(-2.4,2.4),title=title);clean(a,True)
    save(fig,"05-scalar-matrices","相同八個方向在原輸入、放大與縮小三面板中的向量。","純量矩陣 αI 的每個非零向量都對應同一特徵值α；放大與縮小保留整條直線。")
    fig,ax=plt.subplots(1,2,figsize=(9,4.6),constrained_layout=True)
    v=np.array([2.,1.])
    for a,key,title in zip(ax,["rotation90_A","rotation180_A"],["90°：實數平面沒有特徵直線","180°：每個非零方向的 λ=-1"]):
        arrow(a,v,BLUE,"v",offset=(7,8));arrow(a,z[key]@v,RED,"Av",offset=(7,-12));a.set(xlim=(-2.7,2.7),ylim=(-2.7,2.7),title=title);clean(a,True)
    save(fig,"06-rotation-ninety-and-half-turn","90度與180度旋轉的輸入及輸出並列。","90°將非零實向量轉離原直線；180°得到-v，所有非零實向量皆為特徵向量。")
    names=["two","shear","reflection","expansion","zero","rotation90","rotation180"]
    titles=["原課 A","Shear","鏡射","2I","diag(0,2)","90°旋轉","180°旋轉"]
    fig,ax=plt.subplots(2,4,figsize=(13,7),constrained_layout=True)
    for a,name,title in zip(ax.ravel(),names,titles):
        flags=z["grid_"+name+"_is_eigen"][0].astype(bool);g=z["grid_vectors"]
        a.scatter(*g[:,~flags],s=14,color="#c9d1db");a.scatter(*g[:,flags],s=28,color=BLUE);a.scatter(0,0,marker="x",color=RED,s=45)
        a.set(xlim=(-4.7,4.7),ylim=(-4.7,4.7),title=title+f"：{int(flags.sum())}/80");clean(a,True)
    ax.ravel()[-1].axis("off");ax.ravel()[-1].text(.05,.65,"藍點：精確符合 Av=λv\n灰點：不符合\n紅叉：零向量未列入80點",fontsize=13)
    save(fig,"07-exact-grid-membership","七個矩陣在80個非零整數向量上的精確特徵向量判定。","所有判定使用分數運算。原課二階矩陣10點、shear8點、鏡射8點、2I80點、diag(0,2)16點、90°0點、180°80點。")
    fig=plt.figure(figsize=(11,5.5),constrained_layout=True);gs=fig.add_gridspec(1,2)
    a=fig.add_subplot(gs[0,0],projection="3d");plane(a,z["minus_plane_vectors"],"E₋₁：x₂+x₃=0")
    b=fig.add_subplot(gs[0,1]);mat(b,z["minus_plane_basis"],"平面的一組基底",cols=["v","u"])
    save(fig,"08-eigenplane-with-zero","特徵值負一的平面格點與兩個基底向量，原點圈起。","原課 A 的 E₋₁={(a,b,-b)} 是二維平面；紅圈原點屬於特徵空間，非零格點才是特徵向量。")
    fig,a=plt.subplots(figsize=(11,4.7),constrained_layout=True)
    rows=[]
    for j,name in enumerate(["v","u","v+u","v+(-v)","0v"]):
        x=z["closure_vectors"][:,j];y=z["closure_outputs"][:,j]
        rows.append([name,tup(x),tup(y),"是" if np.any(x) else "零向量"])
    table(a,rows,["向量","x","Ax=-x","是否為特徵向量"],"同一特徵值的封閉性，零向量要分清",fs=13)
    save(fig,"09-closure-and-cancellation","v與u相加仍為特徵向量，v和負v相加及零倍則得到零向量。","這五列都滿足 Ax=-x。最後兩列輸入為0，屬於特徵空間，依定義不列為特徵向量。")
    fig,ax=plt.subplots(1,3,figsize=(10.8,4),constrained_layout=True)
    for a,x,title in zip(ax,[z["two_A"],3*np.eye(2),z["two_lambda_p3_initial"]],["A","3I","A-3I"]):mat(a,x,title)
    save(fig,"10-subtract-only-the-diagonal","原矩陣、3倍單位矩陣與相減結果。","減去3I只改動對角線，非對角線仍是-2與-3。")
    for key,index,l in [("p3",11,3),("m2",12,-2)]:
        prefix="two_lambda_"+key;states=z[prefix+"_states"]
        fig,ax=plt.subplots(1,3,figsize=(11.8,4.1),constrained_layout=True)
        mat(ax[0],states[0],"A"+("-3I" if l==3 else "+2I"));mat(ax[1],states[-1],"RREF");mat(ax[2],z[prefix+"_basis"],"零空間基底")
        cap="自由變數 x₂ 給出基底 (-2/3,1)，放大3倍可用 (-2,3)。" if l==3 else "自由變數 x₂ 給出基底 (1,1)，代回得到 (-2,-2)。"
        save(fig,f"{index:02d}-solve-lambda-{key}","移位矩陣、最簡列梯形與特徵空間基底並列。",cap)
    fig,ax=plt.subplots(1,2,figsize=(11.5,4.3),constrained_layout=True)
    mat(ax[0],z["two_lambda_p1_rref"],"候選 λ=1：RREF=I")
    table(ax[1],[["3","1","(-2,3)"],["-2","1","(1,1)"],["1","0","只有0"]],["候選λ","零空間維度","解"],"同一矩陣，三個候選值",fs=14)
    save(fig,"13-a-rejected-candidate","候選值一的移位矩陣滿秩，右表比較三、負二與一。","λ=1時只有零解，維度為0；λ=3與-2都各有一個自由變數。")
    fig,ax=plt.subplots(1,2,figsize=(11.6,4.8),constrained_layout=True)
    a=ax[0]
    for v,col,label in zip(z["different_lambda_vectors"].T,[BLUE,ORANGE,PURPLE],["v₃","v₋₂","v₃+v₋₂"]):arrow(a,v,col,label)
    arrow(a,z["different_lambda_outputs"][:,2],RED,"A(v₃+v₋₂)",offset=(8,8))
    a.set(xlim=(-9,3),ylim=(-1,8),title="不同特徵值的向量相加");clean(a,True)
    rows=[[tup(z["different_lambda_vectors"][:,j]),tup(z["different_lambda_outputs"][:,j]),fmt(z["different_lambda_cross"][0,j])] for j in range(3)]
    table(ax[1],rows,["x","Ax","det[x,Ax]"],"第三列離開原直線",fs=12)
    save(fig,"14-two-lines-and-a-mixed-vector","兩個特徵向量、其和及和的輸出，旁表列出共線性行列式。","v₃+v₋₂=(-1,4)，輸出(-8,7)，二階行列式25不為0；相加後不再落在特徵直線。")
    fig,ax=plt.subplots(1,3,figsize=(11.7,4.2),constrained_layout=True)
    mat(ax[0],z["two_P"],"把特徵向量排成 P",cols=["λ=3","λ=-2"])
    mat(ax[1],z["two_D"],"P⁻¹AP");mat(ax[2],z["two_Gram"],"PᵀP")
    save(fig,"15-eigenvectors-as-coordinates","特徵向量矩陣P、對角矩陣與Gram矩陣並列。","兩條獨立特徵直線給出 diag(3,-2)。兩向量的內積是1，這組基底並非正交。")
    fig,ax=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    states=z["two_power_vectors"][:,:,0];cs=z["two_power_coordinate_vectors"][:,:,0]
    ax[0].plot(states[:5,0],states[:5,1],"-o",color=BLUE)
    for k,(x,y) in enumerate(states[:5]):ax[0].annotate(f"k={k}",(x,y),xytext=(7,7),textcoords="offset points")
    ax[0].set(title="直接乘 A：前五個向量",xlabel="x₁",ylabel="x₂");clean(ax[0])
    ax[1].plot(range(11),np.abs(cs[:,0]),"-o",label="|第一座標|：倍率3",color=BLUE)
    ax[1].plot(range(11),np.abs(cs[:,1]),"-s",label="|第二座標|：倍率2",color=ORANGE)
    ax[1].set(yscale="log",xlabel="乘法次數 k",ylabel="座標絕對值",title="特徵座標中的獨立倍乘");ax[1].grid(alpha=.18);ax[1].legend(loc="upper left",bbox_to_anchor=(0,-.18))
    save(fig,"16-repeated-multiplication","原座標前五個軌跡點與兩個特徵座標絕對值的對數曲線。","(1,2) 的特徵座標是 (1/5,7/5)；每步分別乘3和-2，第二座標的正負交替。")
    fig,ax=plt.subplots(1,3,figsize=(11.7,4.4),constrained_layout=True)
    mat(ax[0],z["plus_A"],"原課 B");mat(ax[1],z["plus_lambda_p3_rref"],"RREF(B-3I)");mat(ax[2],z["plus_lambda_p3_basis"],"E₃ 的基底")
    save(fig,"17-two-free-variables","三階原例B、移位矩陣RREF與兩個基底向量。","只有 x₂-x₃=0 一個限制；x₁與x₃自由，所以 E₃={(a,b,b)} 為二維。")
    fig=plt.figure(figsize=(11.3,5.2),constrained_layout=True)
    a=fig.add_subplot(121,projection="3d");plane(a,z["minus_plane_vectors"],"左上元素 -1：E₋₁={(a,b,-b)}",BLUE)
    a=fig.add_subplot(122,projection="3d");plane(a,z["plus_plane_vectors"],"左上元素 3：E₃={(a,b,b)}",GREEN)
    save(fig,"18-two-different-source-planes","原課兩個不同矩陣的二維特徵空間並列。","第12頁矩陣的-1特徵空間與第17頁矩陣的3特徵空間方向不同；兩個原例分開計算。")
    fig,ax=plt.subplots(1,2,figsize=(10.6,4.6),constrained_layout=True)
    g=z["grid_vectors"]
    for a,name,title in zip(ax,["shear","identity"],["Shear：E₁ 是一條直線","I：E₁ 是整個平面"]):
        mask=(g[1]==0) if name=="shear" else np.ones(g.shape[1],bool)
        a.scatter(*g[:,~mask],s=15,color="#c9d1db");a.scatter(*g[:,mask],s=30,color=BLUE);a.scatter(0,0,s=75,facecolors="white",edgecolors=RED)
        a.set(title=title,xlim=(-4.7,4.7),ylim=(-4.7,4.7));clean(a,True)
    save(fig,"19-same-root-different-dimension","Shear與單位矩陣皆只有特徵值一，特徵空間分別為直線與平面。","兩者特徵多項式都是 (t-1)²；零空間維度分別為1與2，能提供的獨立特徵方向數不同。")
    fig,ax=plt.subplots(1,2,figsize=(11.5,4.2),constrained_layout=True)
    pts=z["shear_power_vectors"][:,:,0]
    ax[0].plot(pts[:,0],pts[:,1],"-o",color=BLUE);ax[0].set(xlabel="x",ylabel="y",ylim=(0,2),title="(0,1) 經反覆 shear")
    ax[1].plot(range(11),pts[:,0],"-o",color=BLUE,label="x=2k");ax[1].plot(range(11),np.sqrt(np.sum(pts*pts,axis=1)),"--",color=ORANGE,label="向量長度")
    ax[1].set(xlabel="k",ylabel="數值",title="特徵值皆為1，仍有線性成長");ax[1].legend()
    for a in ax:clean(a);a.xaxis.set_major_locator(MaxNLocator(integer=True))
    save(fig,"20-shear-can-grow","Shear反覆作用後y維持一，x每步增加二，長度逐漸增加。","S^k=[[1,2k],[0,1]]。輸入(0,1)不是特徵向量，輸出(2k,1)的長度隨k增加。")
    f=z["near_lambda_float"];fig,ax=plt.subplots(1,2,figsize=(13,5.2),gridspec_kw={"width_ratios":[1.4,1]},constrained_layout=True)
    rows=[[int(x[0]),"2",int(x[7]),f"{x[3]:.2e}",f"{x[9]:.2e}"] for x in f]
    table(ax[0],rows,["q","精確秩","預設數值秩","存入的 λ-3","相對殘差"],r"候選 $\lambda=3+2^{-q}$",fs=11)
    ax[1].plot(f[:,0],f[:,6],"-o",color=BLUE,label="float64最小奇異值")
    ax[1].set(xlabel="q",ylabel="最小奇異值",yscale="log",title="移位矩陣接近奇異");ax[1].grid(alpha=.18)
    ax[1].annotate("q=52、54：存入的 λ 已是3",xy=(52,f[-2,6]),xytext=(.12,.28),textcoords="axes fraction",arrowprops={"arrowstyle":"->","color":GRAY},fontsize=11)
    save(fig,"21-exact-and-numerical-candidates","七個近三的候選值比較精確秩、數值秩、保存偏差與相對殘差。","精確的正偏差都使矩陣滿秩；q=50時預設數值秩判1，q=52與54的float64輸入已捨入為3。")
    fig,ax=plt.subplots(1,2,figsize=(11.5,4.8),constrained_layout=True);rs=z["residual_scaling"]
    table(ax[0],[[fmt(x[0]),f"{x[1]:.3g}","2/217"] for x in rs],["向量縮放","絕對殘差∞範數","相對殘差"],"同一個偏離方向，三種長度",fs=13)
    ax[1].loglog(rs[:,0],rs[:,1],"-o",label="絕對殘差",color=BLUE);ax[1].loglog(rs[:,0],rs[:,2],"-s",label="相對殘差",color=ORANGE)
    ax[1].set(xlabel="向量縮放倍率",ylabel="殘差",title="相對殘差消除向量長度影響");ax[1].legend();ax[1].grid(alpha=.18)
    save(fig,"22-scale-aware-residual","三種長度下絕對殘差隨倍率變化，相對殘差維持2/217。","固定 λ=3、方向(-2,31/10)，用 (||A||∞+|λ|)||v||∞ 正規化後，三次相對殘差相同。")
    fig,a=plt.subplots(figsize=(12,4.8),constrained_layout=True);xs=np.arange(12);ns=[x["dimension"] for x in r["fresh_cases"]];ds=[x["eigenbasis_rank"] for x in r["fresh_cases"]]
    a.bar(xs-.19,ns,.38,color="#becada",label="空間維度 n");a.bar(xs+.19,ds,.38,color=BLUE,label="獨立特徵向量總數")
    a.set_xticks(xs,[str(i+1) for i in range(12)]);a.yaxis.set_major_locator(MaxNLocator(integer=True));a.set(xlabel="新例編號",ylabel="維度",title=f"seed {r['seed']} 的12個新例");a.legend(loc="upper center",bbox_to_anchor=(.5,-.15),ncol=2);a.grid(axis="y",alpha=.15)
    save(fig,"23-fresh-eigenspace-dimensions","十二個新矩陣的空間維度與獨立特徵向量總數長條圖。","對角型、重複對角型、單一耦合與完整耦合依序交替；保留可用特徵方向不足的案例。")
    fig,ax=plt.subplots(1,3,figsize=(11.4,4.3),constrained_layout=True)
    mat(ax[0],z["same_space_basis1"],"原基底");mat(ax[1],z["same_space_change"],"可逆的基底變換");mat(ax[2],z["same_space_basis2"],"另一組 E₃ 基底")
    save(fig,"24-one-eigenspace-many-bases","同一特徵空間的兩組不同基底與它們之間的可逆變換。","兩組都生成 {(a,b,b)}，每個基底向量都被B乘為原來的3倍；答案可比較生成空間與殘差。")
    (out/"manifest.json").write_text(json.dumps({"images":manifest,"count":len(manifest),"source":source.as_posix()},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return manifest
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--source",default="experiments/output/eigenvalues-eigenvectors-2016/main");ap.add_argument("--out",default="assets/experiments/eigenvalues-eigenvectors-2016")
    a=ap.parse_args();m=draw(a.source,a.out);print(json.dumps({"figures":len(m),"manifest":str(Path(a.out)/"manifest.json")},ensure_ascii=False))
