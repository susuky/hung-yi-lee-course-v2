"""Figures from saved exact calculations and curve samples."""
from pathlib import Path
from fractions import Fraction
import argparse,json,io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image
font=next((p for p in [Path(r"C:\Windows\Fonts\msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
FONT=FontProperties(fname=str(font)) if font else FontProperties(family="DejaVu Sans")
plt.rcParams.update({"font.family":[FONT.get_name(),"DejaVu Sans"],"font.size":12,"axes.titlesize":14,"mathtext.fontset":"stix","axes.unicode_minus":False,"figure.facecolor":"white","savefig.facecolor":"white"})
BLUE="#2867b2";ORANGE="#cb6a1b";GREEN="#18765c";RED="#b83842";PURPLE="#7750a0";COLORS=[BLUE,ORANGE,GREEN,PURPLE,RED]
META=[
("common-eigenvector","同一支向量，依序通過兩個矩陣","共同特徵向量 v=e₁ 在和與乘積下仍沿同一方向。A、B 的交換子可非零，沿這支向量的計算仍然成立。","矩陣 A、B 與共同特徵向量在和、乘積下的結果。"),
("nilpotent-chain","每乘一次，向量就往前移一格","四階冪零矩陣的鏈由 e₄ 開始，經過四次作用歸零；每一步的秩也逐次減少。","冪零矩陣的逐次向量與矩陣冪的秩。"),
("negative-transpose","轉置保留根，整體反號把根移到另一側","A 與 Aᵀ 有同一組特徵多項式係數；−A 的根全部反號，最高次項仍遵守 det(A−tI) 的符號。","三角矩陣、轉置、負矩陣與特徵多項式的根。"),
("similarity-columns","把式子乘開，特徵向量的欄就找到了","A=P⁻¹DP 時，把 P⁻¹ 的欄代回會得到零殘差；把 P 的欄放進相同位置，通常得到非零殘差。","比較 AP⁻¹−P⁻¹D 與 AP−PD 的殘差。"),
("multiplicity","一個重根，究竟留下幾支方向","矩陣的上方連接項決定重根的特徵空間維度。連接項為零時兩個方向都留下；非零時只剩一個。","重根矩陣、移去特徵值後的矩陣與兩種重數。"),
("real-complex","改變數域，特徵值會出現在哪裡","非零的四分之一圈旋轉在實數域沒有特徵向量；複數域的特徵值成為一對純虛數。","二維旋轉作用及特徵值在複數平面的位置。"),
("cayley-hamilton","高次矩陣冪，可以接回前兩次","二階矩陣滿足 A²−tr(A)A+det(A)I=0。各個冪次可反覆沿用這條遞迴，右圖直接列出多項式殘差。","矩陣、特徵多項式係數、Cayley–Hamilton 殘差。"),
("closure","兩個合法輸入相加或放大後，結果如何","上排把兩個奇異矩陣相加；下排把冪等矩陣放大。直接計算行列式與冪等殘差，便能檢查封閉性。","奇異矩陣的和及倍數冪等矩陣的殘差。"),
("evaluation-union","允許在其中一點為零，兩個函數就可能走不同路","兩點不同時，允許的取值組合是兩條座標軸的聯集；各選一條軸上的向量，相加會離開這個集合。","兩個函數的取值與相加後的乘積條件。"),
("integration","固定終點得到一個數，移動終點得到整條曲線","同一個多項式積到右端點，得到固定積分值；把上限換成 x，得到一個在左端點為零、導數回到原函數的新函數。","多項式、變上限積分曲線及固定積分值。"),
("affine-ode","特解加上齊次解，走過整個解集合","每條解都可寫成特解加上 cos 與 sin 的倍數。兩條解的差會消去右側，兩條解的和會把右側加倍。","非齊次微分方程的特解、另一條解與它們的差。"),
("skew-basis","三個自由位置，決定整張反對稱矩陣","上三角三個係數決定下三角的相反數；三張基底矩陣分別控制一個位置。","反對稱矩陣及三張基底矩陣。"),
("evaluation-kernel","要求 p(r)=0，就把一個自由度交給條件","每個基底多項式含有 x−r，因此都穿過指定的零點；係數矩陣的每一欄都是 evaluation row 的零空間向量。","固定零點的多項式基底與其係數矩陣。"),
("derivative-chain","微分讓次數往下走，最後停在零","微分矩陣中，對應 xᵏ 的那一欄記錄其導數。多項式次數有限，所以反覆微分終究歸零，唯一特徵值是零。","微分算子的矩陣與連續微分的函數曲線。"),
("exponential-eigenfunction","換成指數函數，微分只留下倍率","對 f(x)=c exp(ax)，微分得到 af。只要 c 非零，這就是微分算子在函數空間中的特徵函數。","指數函數及它的導數曲線。"),
("coordinate-metric","把斜基底當成單位方向，單位圓就換了形狀","以新基底座標計算內積時，這組基底的 Gram 矩陣是 I；在原座標畫出長度 1 的向量，會形成一條橢圓。","基底 P、座標內積的 Gram 矩陣及新單位曲線。"),
("transform-metric","變換後量長度，零空間決定會漏掉什麼","新平方長度是 ||Au||²。A 滿欄秩時每個非零向量都保有正長度；秩下降時，零空間方向的長度會變成零。","線性變換、Gram 矩陣與平方長度等高線。"),
("symmetry-matters","二次式相同，交換兩個向量的結果可以不同","反對稱部分在 uᵀAu 中抵消，因此二次式只看到對稱部分；把兩個不同向量放進內積式，就會看見交換前後的差。","對稱與反對稱部分、交叉配對數值及圓周上的二次式。"),
("unseen-interval","移動量測範圍，看看長度怎麼變","函數在 [0,1] 為零、在後半段升起，所以只積前半段的平方得到零；把積分區間延伸到 [0,2]，結果變為正值。","分段函數、被積分的區間與兩種平方積分。"),
("polynomial-inner-product","多項式的平方積分，可以用 Gram 矩陣算","單項式的兩兩內積排成 Gram 矩陣。係數向量代入 cᵀGc，得到與直接積分 p² 相同的值。","多項式 Gram 矩陣、領先主子式與平方函數積分。")]
KINDS=["eigen_pair","nilpotent","sign_transpose","similarity","multiplicity","rotation","cayley","closure","evaluation","integration","ode","skew","polynomial_kernel","derivative","exponential","coordinate_metric","transform_metric","symmetric_skew","partial_integral","polynomial_inner"]
def fmt(x):
    x=float(x)
    if x==0:return "0"
    if abs(x)<1e-5 or abs(x)>1e5:return f"{x:.3g}"
    q=Fraction(x).limit_denominator(10000)
    return str(q) if abs(float(q)-x)<1e-10 and abs(q.numerator)<10000 else f"{x:.4g}"
def table(ax,M,title,size=12):
    M=np.atleast_2d(M);ax.axis("off");ax.set_title(title,pad=13)
    if not M.size:ax.text(.5,.5,f"{M.shape[0]} × {M.shape[1]}：空矩陣",ha="center",va="center");return
    tab=ax.table(cellText=[[fmt(v) for v in row] for row in M],loc="center",cellLoc="center")
    tab.auto_set_font_size(False);tab.set_fontsize(size);tab.scale(1,1.7)
    for cell in tab.get_celld().values():cell.set_edgecolor("#d3dde7")
def clean(ax):
    ax.spines[["top","right"]].set_visible(False);ax.grid(alpha=.17);ax.set_axisbelow(True)
def arrows(ax,M,labels):
    M=np.atleast_2d(M)
    lim=max(1,np.abs(M).max())*1.25
    for j in range(M.shape[1]):
        z=M[:,j];ax.annotate("",xy=z,xytext=(0,0),arrowprops={"arrowstyle":"->","color":COLORS[j%len(COLORS)],"lw":2.5})
        ax.text(*(z+np.array([.03,.04])*lim),labels[j],color=COLORS[j%len(COLORS)],fontsize=11)
    ax.set(xlim=(-lim,lim),ylim=(-lim,lim),aspect="equal");clean(ax)
def draw_one(number,data):
    pre=KINDS[number-1];a=lambda key:np.asarray(data[pre+"_"+key],dtype=float);v=lambda key:float(a(key).ravel()[0])
    if number==1:
        fig,axs=plt.subplots(1,3,figsize=(11.8,4.7),layout="constrained")
        table(axs[0],a("A"),"A");table(axs[1],a("B"),"B")
        table(axs[2],np.hstack([a("v"),a("Av"),a("Bv"),a("sum_v"),a("product_v")]),"v　Av　Bv　(A+B)v　ABv",11)
    elif number==2:
        fig,axs=plt.subplots(1,2,figsize=(11.5,5),layout="constrained")
        table(axs[0],a("chain"),"v、Av、A²v、…",11);r=a("ranks").ravel();axs[1].plot(np.arange(len(r)),r,"o-",color=BLUE)
        axs[1].set(xticks=np.arange(len(r)),xlabel="作用次數 k",ylabel="rank(Aᵏ)",title="剩下的方向數");clean(axs[1])
    elif number==3:
        fig,axs=plt.subplots(1,3,figsize=(12,4.8),layout="constrained")
        table(axs[0],a("A"),"A");table(axs[1],np.hstack([a("char_coeff"),a("transpose_coeff"),a("negative_coeff")]),"A、Aᵀ、−A 的係數",11)
        e=a("eigenvalues").ravel();en=a("negative_eigenvalues").ravel()
        axs[2].scatter(e,np.ones_like(e),s=65,label="A、Aᵀ",color=BLUE);axs[2].scatter(en,np.zeros_like(en),marker="s",s=55,label="−A",color=ORANGE)
        axs[2].set(yticks=[0,1],yticklabels=["−A","A、Aᵀ"],ylim=(-.6,1.6),xlabel="實數特徵值",title="根的位置");clean(axs[2])
    elif number==4:
        fig,axs=plt.subplots(2,2,figsize=(10.5,7),layout="constrained")
        for ax,key,title in zip(axs.ravel(),["A_PinvDP","right_columns","correct_residual","wrong_residual"],["A = P⁻¹DP","P⁻¹ 的欄","A P⁻¹ − P⁻¹ D","A P − P D"]):table(ax,a(key),title)
    elif number==5:
        fig,axs=plt.subplots(1,3,figsize=(11.2,4.6),layout="constrained");table(axs[0],a("A"),"A");table(axs[1],a("shift"),"A − λI")
        y=[v("algebraic"),v("geometric")];axs[2].bar(["代數重數","幾何重數"],y,color=[BLUE,ORANGE]);axs[2].set(ylim=(0,2.6),yticks=[0,1,2],title="重根與方向數")
        for i,z in enumerate(y):axs[2].text(i,z+.08,fmt(z),ha="center")
        clean(axs[2])
    elif number==6:
        fig,axs=plt.subplots(1,2,figsize=(10.4,5),layout="constrained");U=a("circle");W=a("output");axs[0].plot(*U,label="單位圓",color=BLUE);axs[0].plot(*W,label="作用後",color=ORANGE)
        arrows(axs[0],np.column_stack([U[:,0],W[:,0]]),["輸入","輸出"]);axs[0].legend(loc="upper left",fontsize=10);axs[0].set_title("追蹤同一個方向")
        er=a("complex_eigenvalues_real").ravel();ei=a("complex_eigenvalues_imag").ravel();lim=max(1,np.max(np.abs(ei)))*1.4
        axs[1].scatter(er,ei,s=80,color=PURPLE);axs[1].set(xlim=(-lim,lim),ylim=(-lim,lim),aspect="equal",xlabel="實部",ylabel="虛部",title="複數特徵值");clean(axs[1])
    elif number==7:
        fig,axs=plt.subplots(1,3,figsize=(11.5,4.7),layout="constrained")
        table(axs[0],a("A"),"A");table(axs[1],a("char_coeff"),"det(A − tI) 的係數");table(axs[2],a("polynomial_residual"),"A² − tr(A) A + det(A) I")
    elif number==8:
        fig,axs=plt.subplots(2,3,figsize=(11.5,7.5),layout="constrained")
        for ax,key,title in zip(axs.ravel(),["singular_A","singular_B","sum","P","scaled_P","idempotent_residual"],["奇異 A","奇異 B","A + B","P² = P","cP","(cP)² − cP"]):table(ax,a(key),title,11)
        ds=a("determinants").ravel();fig.suptitle("上排行列式："+ "、".join(fmt(z) for z in ds),fontsize=16)
    elif number==9:
        fig,axs=plt.subplots(1,2,figsize=(10.8,5),layout="constrained");g=a("grid")
        for key,label,color in [("f","f",BLUE),("g","g",ORANGE),("sum","f+g",GREEN)]:axs[0].plot(g,a(key),label=label,color=color)
        axs[0].legend();axs[0].set(xlabel="x",title="兩個函數與它們的和");clean(axs[0]);V=a("values")
        lim=max(1,np.abs(V).max())*1.4
        if v("same_point")==0:
            axs[1].axhline(0,color="#aebfcd",lw=5,zorder=0);axs[1].axvline(0,color="#aebfcd",lw=5,zorder=0)
        for i,label in enumerate(["f","g","f+g"]):axs[1].scatter(*V[i],s=65,color=COLORS[i]);axs[1].annotate(label,V[i],xytext=(6,7+12*i if np.allclose(V[i],0) else 7),textcoords="offset points",color=COLORS[i])
        axs[1].set(xlim=(-.4*lim,lim),ylim=(-.4*lim,lim),xlabel="第一點的值",ylabel="第二點的值",title="乘積條件檢查");clean(axs[1])
    elif number==10:
        fig,axs=plt.subplots(1,2,figsize=(10.5,5),layout="constrained");g=a("grid");axs[0].plot(g,a("p"),color=BLUE,label="p(x)");axs[0].axhline(0,color="#aaa",lw=.8)
        axs[0].fill_between(g,a("p"),alpha=.12,color=BLUE);axs[0].set(title="固定積分 = "+fmt(v("fixed_integral")),xlabel="x");clean(axs[0])
        if not np.any(a("p")):axs[0].set_ylim(-.5,.5)
        axs[1].plot(g,a("F"),color=ORANGE,label="T(p)(x)");axs[1].scatter([g[0]],[v("anchor")],color=GREEN,zorder=3);axs[1].set(title="移動上限：左端點值為 "+fmt(v("anchor")),xlabel="x");clean(axs[1])
    elif number==11:
        fig,axs=plt.subplots(1,2,figsize=(11,5),layout="constrained");g=a("grid")
        for k,label,col in [("particular","特解",BLUE),("solution","加入齊次解後",ORANGE)]:axs[0].plot(g,a(k),label=label,color=col)
        axs[0].legend();axs[0].set_title("右側相同的兩條解");axs[1].plot(g,a("homogeneous"),color=GREEN,label="兩條解的差");axs[1].plot(g,np.full_like(g,v("difference_residual")),"--",color=PURPLE,label="代回齊次方程")
        axs[1].legend();axs[1].set_title("差函數的右側為零")
        for ax in axs:ax.set_xlabel("x");clean(ax)
    elif number==12:
        fig,axs=plt.subplots(1,4,figsize=(12.5,4.8),layout="constrained")
        table(axs[0],a("A"),"係數 "+", ".join(fmt(z) for z in a("coefficients").ravel()))
        for i in range(3):table(axs[i+1],a(f"basis_{i}"),f"基底 {i+1}")
    elif number==13:
        fig,axs=plt.subplots(1,2,figsize=(11.5,5.6),layout="constrained");table(axs[0],a("basis"),"基底的係數欄",10)
        curves=a("curves");g=a("grid")
        for k,row in enumerate(curves):axs[1].plot(g,row,label=f"k={k}",color=COLORS[k%5])
        axs[1].axvline(v("root"),color="#888",ls="--");axs[1].axhline(0,color="#aaa",lw=.8)
        if len(curves):axs[1].legend(ncol=2)
        else:axs[1].text(.5,.6,"n=0：只有零多項式\n基底為空集合",transform=axs[1].transAxes,ha="center")
        axs[1].set(title="xᵏ(x − r)",xlabel="x");clean(axs[1])
    elif number==14:
        fig,axs=plt.subplots(1,2,figsize=(11.5,5.6),layout="constrained");table(axs[0],a("D"),"微分矩陣",10);g=a("grid")
        for k,row in enumerate(a("curves")):axs[1].plot(g,row,label=f"{k} 次微分",color=COLORS[k%5],ls="--" if k>=5 else "-")
        axs[1].legend(ncol=2,fontsize=10);axs[1].set(xlabel="x",title="從最高次單項式開始");clean(axs[1])
    elif number==15:
        fig,ax=plt.subplots(figsize=(9,5),layout="constrained");g=a("grid");ax.plot(g,a("f"),label="f",color=BLUE,lw=2.4);ax.plot(g,a("derivative"),"--",label="f′",color=ORANGE,lw=2.2)
        ax.legend();ax.set(xlabel="x",title="倍率 a = "+fmt(v("rate"))+"，振幅 c = "+fmt(v("amplitude")));clean(ax)
    elif number==16:
        fig,axs=plt.subplots(1,3,figsize=(12,5),layout="constrained");table(axs[0],a("P"),"基底欄 P");table(axs[1],a("G"),"Gram = P⁻ᵀP⁻¹")
        U=a("circle");W=a("metric_unit_curve");axs[2].plot(*U,"--",color="#888",label="原內積長度 1");axs[2].plot(*W,color=BLUE,label="新內積長度 1");arrows(axs[2],a("P"),["b₁","b₂"]);lim=max(1,float(np.abs(W).max()))*1.2;axs[2].set(xlim=(-lim,lim),ylim=(-lim,lim));axs[2].legend(fontsize=10);axs[2].set_title("同一組方向，換一種長度")
    elif number==17:
        fig,axs=plt.subplots(1,3,figsize=(12,5),layout="constrained");table(axs[0],a("A"),"A，rank = "+fmt(v("rank")));table(axs[1],a("G"),"AᵀA")
        line=a("grid");Z=a("quadratic");mx=float(Z.max())
        if mx>0:
            levels=[l for l in [1,2,4,8] if l<mx]
            if not levels:levels=[mx/3,2*mx/3]
            cs=axs[2].contour(line,line,Z,levels=levels,colors=[BLUE,GREEN,ORANGE,PURPLE][:len(levels)]);axs[2].clabel(cs,fmt=lambda z:fmt(z))
        else:axs[2].text(.5,.5,"所有方向的值都為零",transform=axs[2].transAxes,ha="center")
        axs[2].set(aspect="equal",xlabel="u₁",ylabel="u₂",title="||Au||² 的等高線");clean(axs[2])
    elif number==18:
        fig,axs=plt.subplots(1,3,figsize=(12,5),layout="constrained");table(axs[0],a("A"),"A = S + K");table(axs[1],a("pairings"),"(Aeᵢ) · eⱼ")
        axs[2].plot(a("angle"),a("circle_quadratic"),color=BLUE);axs[2].axhline(0,color="#999",lw=.8);axs[2].set(xlabel="圓周角度 θ",ylabel="uᵀAu",title="單位圓上的二次式");clean(axs[2])
    elif number==19:
        fig,axs=plt.subplots(1,2,figsize=(11,5),layout="constrained");g=a("grid");m=v("measure_end")
        axs[0].plot(g,a("f"),color=BLUE,lw=2);axs[0].axvspan(0,m,color=ORANGE,alpha=.15,label="量測區間");axs[0].axvline(v("cutoff"),color=GREEN,ls="--");axs[0].legend();axs[0].set(title="函數在哪裡開始變化",xlabel="x");clean(axs[0])
        vals=[v("partial_norm2"),v("full_norm2")];bars=axs[1].bar(["量測區間","完整區間"],vals,color=[ORANGE,BLUE]);hi=max(vals+[1e-3])
        for b,z in zip(bars,vals):axs[1].text(b.get_x()+b.get_width()/2,z+.04*hi,fmt(z),ha="center")
        axs[1].set(ylim=(0,hi*1.25),ylabel="平方積分",title="被計入的長度");clean(axs[1])
    elif number==20:
        fig,axs=plt.subplots(1,3,figsize=(12.8,5.4),layout="constrained");table(axs[0],a("G"),"Gram 矩陣",10);table(axs[1],a("leading_minors"),"領先主子式",11)
        g=a("grid");y=a("square");axs[2].plot(g,y,color=BLUE);axs[2].fill_between(g,y,color=BLUE,alpha=.15)
        axs[2].set(xlabel="x",title="∫p² = cᵀGc = "+fmt(v("integral")));clean(axs[2])
    else:raise ValueError(number)
    if number!=8:fig.suptitle(META[number-1][1],fontsize=17)
    return fig
def save_all(arrays,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);manifest=[]
    for number,(slug,title,caption,alt) in enumerate(META,1):
        fig=draw_one(number,arrays);buf=io.BytesIO();fig.savefig(buf,format="png",dpi=130,bbox_inches="tight");plt.close(fig);buf.seek(0)
        im=Image.open(buf).convert("RGB");p=out/f"{number:02d}-{slug}.webp";im.save(p,format="WEBP",quality=94)
        manifest.append({"number":number,"path":p.as_posix(),"width":im.width,"height":im.height,"title":title,"caption":caption,"alt":alt,"kind":KINDS[number-1]})
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8");return manifest
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--data",default="experiments/output/final-review-2016/main/arrays.npz");ap.add_argument("--out",default="assets/figures/final-review-2016");args=ap.parse_args()
    with np.load(args.data) as z:arrays={k:z[k] for k in z.files}
    m=save_all(arrays,args.out);print(json.dumps({"figures":len(m),"out":args.out},ensure_ascii=False))
