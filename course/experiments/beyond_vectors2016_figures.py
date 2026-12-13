"""Readable figures for Beyond Vectors, using saved exact examples."""
from pathlib import Path
import argparse,json
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager,colors
from PIL import Image
FONT=Path("C:/Windows/Fonts/msjh.ttc")
if FONT.exists():font_manager.fontManager.addfont(str(FONT))
plt.rcParams.update({"font.family":["DejaVu Sans","Microsoft JhengHei"],"font.size":12,"axes.unicode_minus":False,"figure.dpi":130,"savefig.dpi":145,"mathtext.fontset":"dejavusans"})
COL=["#2364a8","#d66c27","#21836c","#99509c","#77704b"]
def matrix(ax,a,title,exact=None,fontsize=14):
    a=np.atleast_2d(np.asarray(a,float));ax.axis("off");ax.set_title(title,pad=18)
    vmax=max(np.max(np.abs(a)) if a.size else 1,1);cm=plt.get_cmap("coolwarm");norm=colors.Normalize(-vmax,vmax)
    labels=[[("$"+sp.latex(sp.sympify(exact[i][j]))+"$") if exact is not None else f"{a[i,j]:.3g}" for j in range(a.shape[1])] for i in range(a.shape[0])]
    if a.shape[0]>=8:
        tab=ax.table(cellText=labels,cellLoc="center",bbox=[.05,.02,.9,.88]);tab.auto_set_font_size(False);tab.set_fontsize(min(fontsize,12))
    else:
        tab=ax.table(cellText=labels,cellLoc="center",loc="center",colWidths=[.9/a.shape[1]]*a.shape[1]);tab.auto_set_font_size(False);tab.set_fontsize(fontsize);tab.scale(1,3.0)
    for (i,j),c in tab.get_celld().items():
        rgba=cm(norm(a[i,j]));c.set_facecolor(rgba);c.set_edgecolor("white");lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2];c.get_text().set_color("white" if lum<.49 else "#14202c")
    return tab
def axes(ax,title,xlabel="x",ylabel="函數值"):
    ax.set(title=title,xlabel=xlabel,ylabel=ylabel);ax.grid(alpha=.22);ax.axhline(0,color="#777",lw=.6)
def legend(ax,ncol=1):
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=ncol,frameon=False,fontsize=11)
def build(out,dest,only=None):
    out=Path(out);dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    packet=json.loads((out/"calculations.json").read_text(encoding="utf-8"))
    data={};manifest={}
    if (dest/"manifest.json").exists():manifest={f["number"]:f for f in json.loads((dest/"manifest.json").read_text("utf-8"))["figures"]}
    def a(k):return np.asarray(packet["arrays"][k]["values"],float)
    def exact(k):
        z=packet["arrays"][k];return np.asarray(z["exact"],object).reshape(z["shape"]).tolist()
    def ex(k):return sp.sympify(packet["expressions"][k]["sympy"],locals={"x":sp.Symbol("x",real=True)})
    def sample(name,expr,t):
        xx=sp.Symbol("x",real=True);v=sp.lambdify(xx,expr,"numpy")(t);v=np.broadcast_to(v,np.shape(t)).astype(float)
        data[name]={"x":np.asarray(t,float).tolist(),"values":v.tolist(),"expression":str(expr)};return v
    def m(ax,key,title,fs=14):return matrix(ax,a(key),title,exact(key),fs)
    def save(num,slug,fig,caption,alt,keys):
        if only and num not in only:plt.close(fig);return
        fig.tight_layout();p=dest/f"{num:02}-{slug}.png";fig.savefig(p,bbox_inches="tight",facecolor="white");plt.close(fig)
        with Image.open(p) as im:w,h=im.size
        manifest[num]={"number":num,"id":f"{num:02}-{slug}","path":p.as_posix(),"width":w,"height":h,"caption":caption,"alt":alt,"array_keys":keys}
    xx=sp.Symbol("x",real=True)
    fig,ax=plt.subplots(1,3,figsize=(11,4))
    for z,k,t in zip(ax,["matrix_A","matrix_B","matrix_2A_minus_B"],["矩陣 A","矩陣 B","同位置相加與縮放：2A − B"]):m(z,k,t)
    save(1,"matrix-vectors",fig,"矩陣作為向量時，加法與純量乘法逐格進行；這個例子的 2A−B 是 [[−3,−2],[−1,0]]。","三張矩陣表顯示A、B及2A−B。",["matrix_A","matrix_B","matrix_2A_minus_B"])
    fig,ax=plt.subplots(figsize=(8,4.8));t=np.linspace(-1,1,501)
    for i,k in enumerate(["pointwise_f","pointwise_g","pointwise_sum"]):ax.plot(t,sample(k,ex(k),t),label=["f(x)=exp(x)","g(x)=x²−1","f(x)+g(x)"][i],color=COL[i])
    axes(ax,"函數相加：同一個 x 的高度相加");legend(ax,3);save(2,"pointwise-addition",fig,"每個 x 都分別相加，因此整條函數可以視為一個向量；零向量是處處等於零的函數。","指數函數、二次函數與逐點相加結果。",[])
    fig,axs=plt.subplots(1,4,figsize=(12,4))
    cb=a("trace_zero_basis")
    for i in range(3):matrix(axs[i],cb[:,i].reshape(2,2),f"基底 {i+1}")
    matrix(axs[3],a("trace_zero_example").reshape(2,2),"係數 (2,−3,5)")
    save(3,"trace-zero-span",fig,"三個獨立矩陣張成所有跡為零的二階矩陣。係數直接對應左上、右上與左下三格。","三個跡零基底與線性組合[[2,−3],[5,−2]]。",["trace_zero_basis","trace_zero_example"])
    fig,ax=plt.subplots(figsize=(9,4.8));t=np.linspace(-1,2,601);ps=[xx*xx-3*xx+2,3*xx*xx-5*xx,2*xx-3]
    for i,p in enumerate(ps):ax.plot(t,sample(f"dependent_poly{i}",p,t),label=f"p{i+1}",color=COL[i])
    ax.plot(t,sample("dependent_combination",3*ps[0]-ps[1]+2*ps[2],t),"k--",lw=2,label="3p₁−p₂+2p₃ = 0")
    axes(ax,"三條不同曲線，卻有一條非零係數關係");legend(ax,4)
    save(4,"dependent-polynomials",fig,"3(x²−3x+2)−(3x²−5x)+2(2x−3) 在每個 x 都為零；三支多項式因此線性相依。","三條多項式曲線及恆為零的線性組合。",["dependent_relation"])
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    m(axs[0],"dependent_polynomials_input","把三支多項式的係數排成欄");m(axs[1],"dependent_polynomials_rref","消去後有一個自由變數");m(axs[2],"exponential_independence_input","三條方程：行列式為 2")
    save(5,"independence-elimination",fig,"左邊的多項式係數矩陣秩為2；右邊由指數函數及其兩次導數在0的值組成，行列式為2，所以三個係數都只能為零。","多項式係數矩陣、RREF及指數函數導數取值矩陣。",["dependent_polynomials_input","dependent_polynomials_rref","exponential_independence_input"])
    fig,axs=plt.subplots(1,2,figsize=(9,4.3))
    m(axs[0],"coordinate_monomial_c","基底 (1,x,x²) 的座標");m(axs[1],"coordinate_beta_c","基底 (1,x,x²/2) 的座標")
    save(6,"same-function-two-coordinates",fig,"同一個 2−3x+5x²，在第二組基底要用10份x²/2，因此座標由(2,−3,5)變成(2,−3,10)。","同一多項式在兩組基底下的係數欄向量。",["coordinate_monomial_c","coordinate_beta_c"])
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for z,k,tit in zip(axs,["derivative_P2","derivative_beta","derivative_P2_cubed"],["一般冪次基底的微分矩陣","階乘縮放基底的微分矩陣","對二次多項式微分三次"]):m(z,k,tit)
    save(7,"derivative-matrices",fig,"每一欄放一支基底微分後的座標。x²/2 微分成x，會把右上的2改成1；微分三次後，P₂全部送到零。","兩種基底的微分矩陣及三次方零矩陣。",["derivative_P2","derivative_beta","derivative_P2_cubed"])
    fig,axs=plt.subplots(1,2,figsize=(10,4.6));t=np.linspace(-1,1,501)
    for z,c,title in zip(axs,[[2,-3,5],[5,-4,3]],["原例：2−3x+5x²","再試一組：5−4x+3x²"]):
        p=sum(v*xx**i for i,v in enumerate(c));z.plot(t,sample("derivative_"+str(c),p,t),label="p(x)",color=COL[0]);z.plot(t,sample("derivative_d"+str(c),sp.diff(p,xx),t),label="p′(x)",color=COL[1]);axes(z,title);legend(z,2)
    save(8,"differentiate-polynomials",fig,"兩次套用同一個微分矩陣，分別得到−3+10x與−4+6x。常數係數被消掉，二次項係數移到一次項並乘2。","兩個多項式與其導函數。",["derivative_P2_original_output","derivative_P2_second_output"])
    fig,axs=plt.subplots(1,3,figsize=(12,4.6));t=np.linspace(-1,1,501)
    m(axs[0],"exptrig_original_matrix","這個函數空間內，微分可逆");m(axs[1],"exptrig_original_inverse","反微分的座標矩陣")
    for i,k in enumerate(["function","antiderivative"]):axs[2].plot(t,sample("exptrig_"+k,ex("exptrig_original_"+k),t),label=["exp(x) sin(x)","反微分結果"][i],color=COL[i])
    axes(axs[2],"結果仍由同兩支基底組成");legend(axs[2])
    save(9,"invertible-derivative",fig,"在span{eˣcosx,eˣsinx}內，微分矩陣的行列式為2。eˣsinx 的反微分座標為(−1/2,1/2)。","微分矩陣、逆矩陣與函數/反微分曲線。",["exptrig_original_matrix","exptrig_original_inverse","exptrig_original_antiderivative_coefficients"])
    fig,axs=plt.subplots(1,3,figsize=(12,4.4))
    m(axs[0],"transpose_K2","轉置交換第2與第3個座標",12);m(axs[1],"transpose_eigen_D","改用對稱與反對稱基底",12);matrix(axs[2],[[3,1],[6,3],[10,6]],"n=2,3,4：對稱／反對稱維度",fontsize=14)
    save(10,"transpose-spectrum",fig,"二階轉置算子是4×4矩陣，特徵值1有三個方向，−1有一個方向；一般n階的維度是n(n+1)/2與n(n−1)/2。","轉置矩陣、對角化結果與三組維度。",["transpose_K2","transpose_eigen_D","transpose_dims2","transpose_dims3","transpose_dims4"])
    fig,axs=plt.subplots(1,3,figsize=(11,4))
    for z,k,tit in zip(axs,["matrix_A","transpose_symmetric_part","transpose_skew_part"],["A","S=(A+Aᵀ)/2","K=(A−Aᵀ)/2"]):m(z,k,tit)
    save(11,"symmetric-skew-split",fig,"A=S+K，兩部分的Frobenius內積為0。原矩陣的長度平方30，等於對稱部分59/2加上反對稱部分1/2。","原矩陣與對稱、反對稱兩部分。",["matrix_A","transpose_symmetric_part","transpose_skew_part","transpose_parts_norm2"])
    fig,ax=plt.subplots(figsize=(6.8,5.8));theta=np.linspace(0,2*np.pi,601);circle=np.stack([np.cos(theta),np.sin(theta)]);ellipse=np.stack([np.cos(theta),np.sin(theta)/2])
    data["weighted_unit_ellipse"]={"values":ellipse.tolist()};ax.plot(*ellipse,label="uᵀGu=1",color="#777")
    G=a("weighted_metric")
    for i,k in enumerate(["weighted_u","weighted_v"]):
        v=a(k).ravel();v=v/np.sqrt(v@G@v);ax.quiver(0,0,*v,angles="xy",scale_units="xy",scale=1,color=COL[i],width=.012,label=["u / ‖u‖G","v / ‖v‖G"][i]);data[k+"_normalized"]={"values":v.tolist()}
    ax.set_aspect("equal");ax.set_xlim(-1.2,1.2);ax.set_ylim(-.8,.8);axes(ax,"改用 G=diag(1,4) 量內積","第一分量","第二分量");legend(ax,3)
    save(12,"metric-changes-geometry",fig,"u=(1,1)、v=(4,−1)的普通點積是3，G內積卻是0。圖中的單位長度集合是橢圓，兩箭頭已按G長度正規化。","G單位橢圓與兩個G正交方向。",["weighted_metric","weighted_u","weighted_v","weighted_inner_vs_dot"])
    fig,axs=plt.subplots(1,2,figsize=(10,4.2));m(axs[0],"continuous_gram_P2","積分內積：區間 [−1,1]");m(axs[1],"sampling_gram21_P2","採樣內積：整數 −10 至 10")
    save(13,"two-function-gram-matrices",fig,"相同基底(1,x,x²)配上不同內積，會得到不同Gram矩陣。積分與採樣都讓1和x正交，但1和x²的內積為正。","P₂在積分與21點採樣內積下的Gram矩陣。",["continuous_gram_P2","sampling_gram21_P2"])
    fig,ax=plt.subplots(figsize=(10,4.2));t=np.linspace(-10,10,2401);ax.plot(t,sample("sampling_blind_sin_curve",sp.sin(sp.pi*xx),t),color=COL[0],label="sin(πx)");ax.scatter(a("sampling_nodes21"),a("sampling_sinpi_all_zero").ravel(),color=COL[1],s=30,zorder=3,label="21個整數採樣點")
    axes(ax,"在所有採樣點都是0，曲線中間仍然有起伏");legend(ax,2)
    save(14,"sampling-blind-direction",fig,"sin(πx)在−10到10的每個整數點都為0，所以採樣平方和為0。對P₂，三個相異零點已足以迫使多項式恆為零。","正弦曲線通過21個整數零點。",["sampling_nodes21","sampling_sinpi_all_zero"])
    fig,axs=plt.subplots(1,2,figsize=(10,4.6));t=np.linspace(-1,1,501)
    for i in range(3):axs[0].plot(t,sample(f"monomial_{i}",xx**i,t),label=["1","x","x²"][i],color=COL[i])
    axes(axs[0],"單項式：簡單，但未互相正交");legend(axs[0],3);m(axs[1],"continuous_gram_P2","1與x²之間有 2/3 的重疊")
    save(15,"monomial-overlap",fig,"在積分內積下，⟨1,x²⟩=2/3。做Gram–Schmidt時，正是要從x²移除這一份常數方向。","三支單項式曲線及其非對角Gram矩陣。",["continuous_gram_P2"])
    fig,axs=plt.subplots(1,2,figsize=(10,4.8));t=np.linspace(-1,1,501);q=xx**2-sp.Rational(1,3)
    for i,p in enumerate([xx*xx,sp.Rational(1,3),q]):axs[0].plot(t,sample(f"gs_stage_{i}",p,t),label=["x²","投影 1/3","殘差 x²−1/3"][i],color=COL[i])
    axes(axs[0],"扣掉在常數方向的投影");legend(axs[0])
    y=sample("gs_signed_area",q,t);axs[1].plot(t,y,color=COL[2]);axs[1].fill_between(t,0,y,where=y>=0,color=COL[0],alpha=.3,label="正面積");axs[1].fill_between(t,0,y,where=y<=0,color=COL[1],alpha=.3,label="負面積")
    axes(axs[1],"與1的內積：正負面積相消");legend(axs[1],2)
    save(16,"gram-schmidt-polynomial-step",fig,"係數是(2/3)/2=1/3，所以第三支變成x²−1/3。右圖的有號面積總和為0，表示它與常數函數正交。","Gram–Schmidt的投影、殘差與相消的正負面積。",["legendre_orthogonal_coefficients","legendre_norm2"])
    fig,axs=plt.subplots(1,2,figsize=(10,4.8));t=np.linspace(-1,1,501)
    for i in range(3):axs[0].plot(t,sample(f"legendre_q{i}_curve",ex(f"legendre_q{i}"),t),label=f"q{i}",color=COL[i])
    axes(axs[0],"把三支正交函數各自除以長度");legend(axs[0],3);matrix(axs[1],a("legendre_normalized_gram")[:3,:3],"函數內積組成單位矩陣")
    save(17,"orthonormal-polynomial-basis",fig,"q₀=1/√2、q₁=√(3/2)x、q₂=√(45/8)(x²−1/3)。圖上的交會角度不參與內積計算，正交由乘積積分為0決定。","三支標準正交多項式曲線與3×3單位Gram矩陣。",["legendre_orthonormal_coefficients","legendre_normalized_gram"])
    fig,ax=plt.subplots(figsize=(9,4.8));t=np.linspace(-1,1,801)
    for i in [3,4,5]:ax.plot(t,sample(f"legendre_q{i}_curve",ex(f"legendre_q{i}"),t),label=f"q{i}",color=COL[i-3])
    axes(ax,"同一個程序繼續做到五次");legend(ax,3)
    save(18,"higher-polynomial-basis",fig,"繼續對1,x,…,x⁵做Gram–Schmidt，會產生六支正交多項式。這裡畫出新增的三、四、五次方向。","三支較高次標準正交多項式。",["legendre_orthonormal_coefficients"])
    fig,ax=plt.subplots(figsize=(9,4.8));t=np.linspace(0,1,501)
    for i in range(3):ax.plot(t,sample(f"shifted_v{i}_curve",ex(f"shifted_v{i}"),t),label=["1","x−1/2","x²−x+1/6"][i],color=COL[i])
    axes(ax,"積分區間改成 [0,1]，投影係數也跟著變");legend(ax,3)
    save(19,"shifted-inner-product",fig,"區間[0,1]下，正交基底變成1、x−1/2、x²−x+1/6。內積的定義必須和基底一起帶著走。","在[0,1]上重新正交化的前三支多項式。",["shifted_orthogonal_coefficients"])
    fig,axs=plt.subplots(1,2,figsize=(11,4.8));t=np.linspace(-1,1,601)
    for ax,n,title in zip(axs,["project_x3","project_x4"],["x³ 投影到 P₂","x⁴ 投影到 P₂"]):
        for i,k in enumerate(["target","projection","residual"]):ax.plot(t,sample(n+"_"+k+"_curve",ex(n+"_"+k),t),label=["目標","投影","殘差"][i],color=COL[i])
        axes(ax,title);legend(ax,3)
    save(20,"best-quadratic-approximations",fig,"兩個最佳平方誤差近似分別為(3/5)x與(6/7)x²−3/35；各自的殘差和P₂的每個方向都正交。","三次/四次多項式、二次以下最佳近似及其殘差。",["project_x3_error_squared","project_x4_error_squared"])
    fig,axs=plt.subplots(1,2,figsize=(11,4.8));t=np.linspace(-1,1,601)
    for ax,n,target,title in zip(axs,["project_abs","project_exp"],[sp.Abs(xx),sp.exp(xx)],["尖角也能用二次多項式近似","指數函數的平方誤差最佳近似"]):
        ax.plot(t,sample(n+"_target_curve",target,t),label="目標",color=COL[0]);ax.plot(t,sample(n+"_curve",ex(n+"_projection"),t),label="投影到P₂",color=COL[1]);axes(ax,title);legend(ax,2)
    save(21,"function-projections",fig,"|x|的最佳二次近似是3/16+(15/16)x²，積分平方誤差為1/96；右圖對eˣ使用相同的投影公式。","絕對值與指數函數在P₂的投影曲線。",["project_abs_coefficients","project_abs_error_squared","project_exp_coefficients","project_exp_error_squared"])
    fig,ax=plt.subplots(figsize=(7.3,6));G=a("fourier_gram_N4");im=ax.imshow(G,cmap="Blues",vmin=0,vmax=2*np.pi);labels=["1","cos x","sin x","cos 2x","sin 2x","cos 3x","sin 3x","cos 4x","sin 4x"];ax.set_xticks(range(9),labels,rotation=50,ha="right");ax.set_yticks(range(9),labels)
    for i in range(9):
        for j in range(9):ax.text(j,i,"2π" if i==j==0 else ("π" if i==j else "0"),ha="center",va="center",color="white" if i==j==0 else "#111",fontsize=10)
    ax.set_title("一個完整週期的三角函數內積")
    save(22,"fourier-gram",fig,"常數函數的長度平方為2π，每支非零頻率的cos/sin為π；交叉內積全部為0。","常數與前四個頻率三角函數的9×9Gram矩陣。",["fourier_gram_N4"])
    fig,axs=plt.subplots(2,1,figsize=(10,7));t=a("signal_grid")
    for i,part in enumerate(a("signal_components")):axs[0].plot(t,part,label=f"第{i+1}個頻率",color=COL[i])
    axes(axs[0],"先看每個頻率的分量","t");legend(axs[0],3)
    axs[1].plot(t,a("signal_values"),color=COL[0],label="1+3cos t−4sin t+2cos 2t−sin 3t");axes(axs[1],"再加回常數1","t");legend(axs[1])
    save(23,"fourier-components",fig,"同一頻率的cos與sin先合成一支波，再與其他頻率相加。常數項1把整條波形往上平移。","三個頻率分量及其加上常數後的總波形。",["signal_grid","signal_components","signal_values"])
    fig,axs=plt.subplots(1,2,figsize=(10,4.6));forms=packet["details"]["signal_phase_forms"];amp=[f["amplitude"] for f in forms];phase=[f["phase"] for f in forms]
    axs[0].bar([1,2,3],amp,color=COL[:3]);axs[0].set(xticks=[1,2,3],xlabel="頻率 n",ylabel="振幅",title="R = √(A²+B²)")
    axs[1].stem([1,2,3],phase);axs[1].set(xticks=[1,2,3],xlabel="頻率 n",ylabel="相位 φ（弧度）",title="A cos(nt)+B sin(nt) = R cos(nt−φ)");axs[1].grid(alpha=.2)
    save(24,"amplitude-and-phase",fig,"第一個頻率的係數(3,−4)合成振幅5、相位atan2(−4,3)≈−0.9273。相位公式使用cos(nt−φ)的約定。","三個頻率的振幅柱圖與相位圖。",["signal_a","signal_b"])
    fig,axs=plt.subplots(2,2,figsize=(11,7.5))
    for ax,N in zip(axs.ravel(),[1,5,21,51]):
        k=f"square_N{N:02}";ax.plot(a(k+"_grid"),a(k+"_target"),"k--",lw=1,label="目標方波");ax.plot(a(k+"_grid"),a(k+"_values"),color=COL[0],label=f"最高頻率 {N}");axes(ax,f"保留到第 {N} 個頻率","t");legend(ax,2)
    save(25,"square-wave-partial-sums",fig,"方波只需要奇數sin項，係數為4/(nπ)。提高最高頻率會縮小跳躍附近的誤差區域。","四張圖比較方波與最高頻率1、5、21、51的部分和。",[f"square_N{n:02}_values" for n in [1,5,21,51]])
    fig,ax=plt.subplots(figsize=(10,5));t=np.linspace(-.8,.8,3201)
    for i,N in enumerate([5,21,51]):
        yy=sum(4/(np.pi*n)*np.sin(n*t) for n in range(1,N+1,2));data[f"gibbs_N{N}"]={"x":t.tolist(),"values":yy.tolist(),"cutoff":N};detail=packet["details"][f"square_N{N:02}"];ax.plot(t,yy,label=f"N={N}，首峰 {detail['first_peak_value']:.4f}",color=COL[i]);ax.scatter(detail["first_peak_time"],detail["first_peak_value"],color=COL[i],s=30)
    ax.axhline(1,color="#777",ls="--");ax.axhline(-1,color="#777",ls="--");axes(ax,"跳躍旁的首峰往內縮，峰高仍接近1.179","t");legend(ax,3)
    save(26,"gibbs-zoom",fig,"方波從−1跳到1，跳幅為2。首峰約超過1達0.179，也就是跳幅的約8.95%；增加頻率使首峰更靠近跳躍點。","三個截斷階數在跳躍附近的部分和與首峰。",[f"square_N{n:02}_error_squared" for n in [5,21,51]])
    fig,ax=plt.subplots(figsize=(9,5));cuts=[1,3,5,11,21,51]
    for i,wave in enumerate(["square","sawtooth","triangle"]):
        err=np.array([float(a(f"{wave}_N{n:02}_error_squared"))/float(a(f"{wave}_N{n:02}_target_norm_squared")) for n in cuts])
        ax.loglog(cuts,err,marker="o",color=COL[i],label=["方波","鋸齒波","三角波"][i]);data[wave+"_relative_errors"]={"cutoffs":cuts,"values":err.tolist()}
    ax.set(xlabel="最高頻率 N",ylabel="‖殘差‖² / ‖目標‖²",title="平方誤差可以直接從留下的係數計算");ax.grid(alpha=.25);legend(ax,3)
    save(27,"fourier-error-decay",fig,"相對平方誤差以解析積分和正交係數算出。三角波係數按1/n²衰減，這組截斷下的誤差下降比方波與鋸齒波更快。","三種週期波形的相對積分平方誤差雙對數圖。",[f"{w}_N{n:02}_error_squared" for w in ["square","sawtooth","triangle"] for n in cuts])
    fig,axs=plt.subplots(1,2,figsize=(11,4.8))
    for ax,w,title in zip(axs,["sawtooth","triangle"],["鋸齒：f(t)=t","三角：f(t)=|t|"]):
        for i,N in enumerate([5,21]):ax.plot(a(f"{w}_N{N:02}_grid"),a(f"{w}_N{N:02}_values"),label=f"N={N}",color=COL[i])
        ax.plot(a(f"{w}_N21_grid"),a(f"{w}_N21_target"),"k--",lw=1,label="目標");axes(ax,title,"t");legend(ax,3)
    save(28,"sawtooth-and-triangle",fig,"這兩條函數定義於[−π,π]並做週期延拓。鋸齒在週期接縫跳躍；三角波保持連續，轉角附近也能更快逼近。","鋸齒與三角波的5階、21階部分和。",[f"{w}_N{n:02}_values" for w in ["sawtooth","triangle"] for n in [5,21]])
    fig,ax=plt.subplots(figsize=(10,4.8));t=np.linspace(0,2*np.pi,1601);ax.plot(t,sample("alias_sin1_curve",sp.sin(xx),t),label="sin t",color=COL[0]);ax.plot(t,sample("alias_minus_sin7_curve",-sp.sin(7*xx),t),label="−sin 7t",color=COL[1],alpha=.85);ax.scatter(a("alias_t8"),a("alias_sin1"),color="#111",s=40,zorder=4,label="完全相同的8個採樣值")
    axes(ax,"採樣後，兩個不同頻率給出相同向量","t");legend(ax,3)
    save(29,"aliasing-eight-samples",fig,"在tⱼ=2πj/8上，−sin(7tⱼ)=sin(tⱼ)。曲線不同，8個座標卻完全相同；採樣空間的維度與頻率範圍必須一起考慮。","兩條不同頻率正弦曲線通過相同的八個採樣點。",["alias_t8","alias_sin1","alias_minus_sin7"])
    fig,axs=plt.subplots(1,2,figsize=(10,4.8))
    for ax,k,title in zip(axs,["dft_real_coefficients","dft_sine_coefficients"],["DC與cos係數","sin係數"]):
        vals=a(k);ax.bar(np.arange(len(vals)),vals,color=COL[0 if k=="dft_real_coefficients" else 1]);ax.set(xticks=range(9),xlabel="頻率 n",ylabel="係數",title=title);ax.axhline(0,color="#777",lw=.7)
    save(30,"dft-coefficient-recovery",fig,"16個等距樣本可把這個最高頻率3的波形係數還原。DC格不乘2，其他內部頻率由複數FFT係數還原cos與sin係數。","FFT還原的DC/cos與sin係數柱圖。",["dft_real_coefficients","dft_sine_coefficients","dft_coefficient_residual"])
    fig,axs=plt.subplots(1,2,figsize=(11,4.8));t=a("signal_grid");y=a("signal_values");low=1+3*np.cos(t)-4*np.sin(t);res=y-low
    data["lowpass_signal"]={"x":t.tolist(),"values":low.tolist()};data["lowpass_residual"]={"x":t.tolist(),"values":res.tolist()}
    axs[0].plot(t,y,label="原訊號",color=COL[0]);axs[0].plot(t,low,label="只留DC與第1頻率",color=COL[1]);axes(axs[0],"刪去較高頻率，就是投影","t");legend(axs[0])
    axs[1].plot(t,res,color=COL[2],label="2cos 2t−sin 3t");axes(axs[1],"被移除的部分","t");legend(axs[1])
    save(31,"frequency-projection",fig,"留下DC與第一個頻率後，殘差為2cos2t−sin3t，與保留空間的1、cost、sint都正交。它的長度平方是5π。","原訊號、只保留第一頻率的投影及被移除的高頻部分。",["signal_values","signal_a","signal_b"])
    (dest/"manifest.json").write_text(json.dumps({"lesson_id":"beyond-vectors-2016","source_data":(out/"calculations.json").as_posix(),"figures":[manifest[k] for k in sorted(manifest)]},ensure_ascii=False,indent=2),encoding="utf-8")
    (dest/"plot-data.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    result={"figures":len(manifest),"plot_arrays":len(data),"manifest":(dest/"manifest.json").as_posix()}
    print(json.dumps(result,ensure_ascii=False),flush=True);return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input",default="experiments/output/beyond-vectors-2016/main");p.add_argument("--dest",default="assets/diagrams/beyond-vectors-2016");p.add_argument("--only",type=int,nargs="*");a=p.parse_args();build(a.input,a.dest,a.only)
