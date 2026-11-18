"""Teaching figures from fixed characteristic-polynomial arrays."""
from pathlib import Path
from fractions import Fraction
import argparse,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
FONT=FontProperties(fname=r"C:\Windows\Fonts\msjh.ttc")
plt.rcParams.update({"font.family":[FONT.get_name(),"DejaVu Sans"],"font.size":12,
 "axes.titlesize":15,"axes.labelsize":12,"axes.unicode_minus":False,
 "mathtext.fontset":"dejavusans","figure.facecolor":"white","savefig.facecolor":"white"})
BLUE="#2867b2";ORANGE="#d77019";GREEN="#18765c";RED="#b83842";GREY="#718096";PURPLE="#7853aa"
def fmt(x):
    v=float(x)
    if abs(v-round(v))<1e-10:return str(int(round(v)))
    f=Fraction(v).limit_denominator(1000)
    return str(f) if abs(float(f)-v)<1e-12 else f"{v:.3g}"
def clean(ax,equal=False):
    ax.spines[["top","right"]].set_visible(False);ax.grid(alpha=.2)
    if equal:
        ax.axhline(0,color="#aeb9c4",lw=.8);ax.axvline(0,color="#aeb9c4",lw=.8);ax.set_aspect("equal")
def matrix(ax,a,title="",highlight=()):
    a=np.asarray(a);m,n=a.shape
    ax.imshow(np.zeros(a.shape,dtype=float),cmap=ListedColormap(["#f0f5fb"]),aspect="auto")
    for i in range(m):
        for j in range(n):ax.text(j,i,fmt(a[i,j]),ha="center",va="center",fontsize=16)
    for i,j in highlight:ax.add_patch(Rectangle((j-.46,i-.46),.92,.92,fill=False,edgecolor=ORANGE,lw=2.2))
    ax.set_xticks(range(n),range(1,n+1));ax.set_yticks(range(m),range(1,m+1))
    ax.tick_params(top=True,labeltop=True,bottom=False,labelbottom=False,length=0)
    ax.set_xticks(np.arange(-.5,n,1),minor=True);ax.set_yticks(np.arange(-.5,m,1),minor=True)
    ax.grid(which="minor",color="white",lw=2);ax.tick_params(which="minor",bottom=False,left=False)
    for s in ax.spines.values():s.set_visible(False)
    ax.set_title(title,pad=24)
def table(ax,rows,cols,title="",fs=12):
    ax.axis("off");tab=ax.table(cellText=rows,colLabels=cols,cellLoc="center",loc="center")
    tab.auto_set_font_size(False);tab.set_fontsize(fs);tab.scale(1,1.85)
    for (i,j),cell in tab.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#dbe8f5" if i==0 else ("#f2f6fa" if i%2 else "#e8eff7"))
        if i==0:cell.set_text_props(weight="bold")
    ax.set_title(title,pad=10)
def vector(ax,v,color,label,offset=(5,7),lw=2.5):
    v=np.asarray(v).ravel()
    ax.annotate("",xy=v,xytext=(0,0),arrowprops=dict(arrowstyle="->",color=color,lw=lw))
    ax.scatter(*v,color=color,s=35,zorder=5)
    ax.annotate(label,v,xytext=offset,textcoords="offset points",color=color)
def space(ax,plane,line,title):
    s,t=np.meshgrid(np.linspace(-1.5,1.5,11),np.linspace(-1.5,1.5,11))
    pts=plane[:,0,None,None]*s+plane[:,1,None,None]*t
    ax.plot_surface(*pts,color=BLUE,alpha=.25,edgecolor="none")
    for j in range(2):
        v=plane[:,j];ax.quiver(0,0,0,*v,color=BLUE,arrow_length_ratio=.12,linewidth=2)
    tt=np.linspace(-2,2,30);ax.plot(*(line[:,None]*tt),color=ORANGE,lw=3)
    ax.set_xlabel("x");ax.set_ylabel("y");ax.set_zlabel("z");ax.set_title(title,pad=16)
    ax.view_init(23,-56);ax.set_box_aspect((1,1,1))
def make_all(source,outdir):
    source=Path(source);out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    r=json.loads((source/"results.json").read_text(encoding="utf-8"));z=np.load(source/"arrays.npz")
    cases={x["id"]:x for x in r["cases"]};manifest=[]
    def save(fig,key,alt,caption):
        p=out/(key+".png")
        for ax in fig.axes:
            for tick in ax.get_yticklabels(which="both"):
                if ax.get_yscale() in ("log","symlog"):tick.set_fontfamily("DejaVu Sans")
        fig.savefig(p,dpi=140,bbox_inches="tight")
        from PIL import Image
        w,h=Image.open(p).size
        manifest.append({"key":key,"path":p.resolve().relative_to(Path.cwd()).as_posix(),
          "width":w,"height":h,"alt":alt,"caption":caption,"source":source.as_posix()})
        plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11.8,4.5),constrained_layout=True)
    axs[0].plot(z["polynomial_grid"],z["D_curve"],color=BLUE,lw=2.3);axs[0].axhline(0,color=GREY,lw=1)
    axs[0].scatter([-3,5],[0,0],color=RED,s=60,zorder=4)
    for x in [-3,5]:axs[0].annotate(str(x),(x,0),xytext=(0,10),textcoords="offset points",ha="center",color=RED)
    axs[0].set(xlabel="t",ylabel=r"$\det(D-tI)$",title="根落在 -3 與 5");clean(axs[0])
    for t,col in [(-3,BLUE),(0,GREY),(5,ORANGE)]:
        p=z["shift_circle_"+str(t).replace("-","minus")];axs[1].plot(*p,color=col,lw=2,label=f"t={t}")
    clean(axs[1],True);axs[1].set(xlabel="第一分量",ylabel="第二分量",title="位移後的矩陣作用於單位圓")
    axs[1].legend(loc="upper center",bbox_to_anchor=(.5,-.15),ncol=3)
    save(fig,"01-roots-and-collapsed-circle","左圖是D的特徵多項式，兩個零點為負3與5；右圖比較三個D減tI的單位圓像。","t=-3 與 t=5 時，單位圓分別壓到兩條直線；t=0 時仍形成橢圓。行列式的零點指出位移矩陣失去可逆性的時刻。")
    fig,axs=plt.subplots(1,2,figsize=(11.3,4.2),constrained_layout=True)
    for ax,name,n in zip(axs,["D","H"],[2,3]):
        grid=z["polynomial_grid"];q=z[name+"_curve"]
        ax.plot(grid,q,color=BLUE,lw=2.5,label=r"$q(t)=\det(A-tI)$")
        ax.plot(grid,(-1)**n*q,color=ORANGE,lw=2,ls="--",label=r"$p(t)=\det(tI-A)$")
        ax.axhline(0,color=GREY,lw=.8);clean(ax);ax.set(xlabel="t",ylabel="多項式值",title=f"{name}：{n} 階")
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.17),fontsize=10)
    save(fig,"02-two-sign-conventions","兩面板比較二階D與三階H的兩種特徵多項式慣例；二階重合，三階互為相反數。","交換 A-tI 與 tI-A 會提出 (-1)^n。二階圖線重合，三階圖線上下翻轉，零點保持相同。")
    fig,axs=plt.subplots(2,3,figsize=(11.6,6.3),constrained_layout=True)
    for i,e in enumerate(cases["D"]["eigenspaces"]):
        for ax,key,title in zip(axs[i],[e["shift"],e["rref"],e["basis"]],
                               [f"D - ({e['lambda']})I","RREF",f"特徵空間的基底；λ={e['lambda']}"]):matrix(ax,z[key],title)
    save(fig,"03-two-shifted-nullspaces","兩列分別列出特徵值負3與5的位移矩陣、RREF與一欄基底。","每個位移矩陣都有一個主元和一個自由變數。兩個核各是一條線，基底可以乘上任何非零常數。")
    fig,axs=plt.subplots(1,2,figsize=(10.6,4.6),constrained_layout=True)
    for i,(lam,col) in enumerate([(-3,BLUE),(5,ORANGE)]):
        v=z["D_original_eigenvectors"][:,i];av=z["D_original_images"][:,i]
        vector(axs[i],av,col,f"Dv = {lam}v",offset=(7,0),lw=3)
        vector(axs[i],v,GREEN,"v",offset=(6,8))
        clean(axs[i],True);axs[i].set_xlim(min(0,v[0],av[0])-2,max(0,v[0],av[0])+3)
        axs[i].set_ylim(min(0,v[1],av[1])-2,max(0,v[1],av[1])+2)
        axs[i].set_title(f"λ={lam}："+("反向放大三倍" if lam<0 else "同向放大五倍"))
    save(fig,"04-eigenvector-directions","左圖向量負3,1經D變成9,負3；右圖1,負3經D變成5,負15，分別與輸入反向及同向。","負特徵值會反轉方向，正特徵值保留方向。這兩條線以外的向量會改變方向。")
    fig,axs=plt.subplots(1,3,figsize=(10.8,3.5),constrained_layout=True)
    for ax,key,title in zip(axs,["D_original_eigenvectors","D_original_eigenbasis_inverse","D_original_diagonal"],
                            ["V：兩個獨立特徵向量","V⁻¹：換成特徵基底座標","V⁻¹DV"]):matrix(ax,z[key],title)
    save(fig,"05-eigenbasis-diagonal","V、V逆及V逆DV三個二階矩陣並排，最後是對角元素負3與5。","把兩個特徵向量當作基底後，D 的作用變成分別將兩個座標乘上 -3 與 5。V 的行列式為 8，因此兩個方向可以組成基底。")
    fig=plt.figure(figsize=(11.2,4.7),constrained_layout=True)
    ax=fig.add_subplot(1,2,1);matrix(ax,z["H_plus_I"],"H+I：只剩一個獨立方程")
    ax=fig.add_subplot(1,2,2,projection="3d")
    s,t=np.meshgrid(np.linspace(-1.2,1.2,11),np.linspace(-1.8,1.8,11))
    ax.plot_surface(s,t,2*s,color=BLUE,alpha=.32);ax.set(xlabel="x",ylabel="y",zlabel="z",title="2x-z=0：二維特徵空間")
    ax.view_init(20,-25);ax.set_box_aspect((1,1,1))
    ax.quiver(0,0,0,0,1.3,0,color=GREEN,arrow_length_ratio=.12,linewidth=2)
    ax.quiver(0,0,0,.5,0,1,color=PURPLE,arrow_length_ratio=.12,linewidth=2)
    save(fig,"06-triple-root-two-directions","左圖H加I只有第二列非零，右圖顯示滿足z等於2x的平面。","q_H(t)=-(t+1)^3，根 -1 出現三次；方程 (H+I)v=0 有兩個自由變數，因此特徵空間維度為 2。")
    fig,axs=plt.subplots(1,2,figsize=(10.9,4.4),constrained_layout=True)
    circle=z["unit_circle"];axs[0].plot(*circle,color=GREY,ls="--")
    for v,col in [(np.array([1.,0.]),BLUE),(np.array([.6,.8]),GREEN)]:
        vector(axs[0],v,col,"v",offset=(5,-14));vector(axs[0],z["J_A"]@v,ORANGE,"Jv",offset=(5,6))
    clean(axs[0],True);axs[0].set(xlim=(-1.4,1.4),ylim=(-1.4,1.4),title="每個非零實向量轉過 90°")
    grid=z["polynomial_grid"];axs[1].plot(grid,z["J_curve"],color=BLUE,lw=2)
    axs[1].axhline(0,color=GREY,lw=.8);axs[1].scatter([0],[1],color=RED);clean(axs[1])
    axs[1].set(xlabel="實數 t",ylabel=r"$t^2+1$",title="實數範圍內沒有零點")
    save(fig,"07-rotation-real-field","左圖單位圓上兩個實向量轉過九十度；右圖t平方加1的最低點為1。","J 在實數平面上沒有固定的非零直線方向。把係數範圍擴充到複數後，多項式分解成 (t-i)(t+i)。")
    fig,axs=plt.subplots(1,3,figsize=(10.7,3.7),constrained_layout=True)
    matrix(axs[0],z["J_vectors_real"],"兩個特徵向量的實部")
    matrix(axs[1],z["J_vectors_imag"],"兩個特徵向量的虛部")
    rows=[["i","(1,-i)","(i,1)","0"],["-i","(1,i)","(-i,1)","0"]]
    table(axs[2],rows,["λ","v","Jv=λv","殘差"],"直接代回複數方程",fs=11)
    save(fig,"08-complex-eigenvectors","前兩格分開顯示J的兩個複特徵向量實部與虛部，右表逐一核對i及負i的特徵方程。","複數座標讓 Jv=λv 有非零解。此處兩個向量互為共軛，各自代入都得到零殘差。")
    fig,axs=plt.subplots(1,3,figsize=(10.7,3.7),constrained_layout=True)
    matrix(axs[0],z["reflection_A"],"原矩陣 F");matrix(axs[1],z["identity_A"],"RREF(F)=I")
    table(axs[2],[["F","-1, 1","t²-1"],["I","1（重數 2）","(t-1)²"]],["矩陣","特徵值","q(t)"],"列等價保留秩，譜已改變",fs=11)
    save(fig,"09-rref-changes-spectrum","左側反射矩陣對角元素1與負1，中央RREF是單位矩陣，右表比較兩者特徵值及多項式。","消去第二列的負號後，矩陣從反射變成恆等映射。求特徵空間時要對 A-λI 做列消去，並保留原本的 A。")
    fig,axs=plt.subplots(2,2,figsize=(10.5,6.7),constrained_layout=True)
    for ax,key,title in zip(axs.flat,["similarity_P","similarity_changed_D","D_original_eigenvectors","similarity_changed_vectors"],
      ["新基底 P","P⁻¹DP：同一映射的新座標","原座標中的兩個特徵向量","新座標 P⁻¹v"]):matrix(ax,z[key],title)
    save(fig,"10-similarity-and-coordinates","四格列出剪切基底P、相似矩陣及兩組對應特徵向量座標。","新矩陣的元素已改成 -7,-16,3,9，特徵值仍是 -3 與 5。向量座標必須一起乘上 P⁻¹。")
    fig,axs=plt.subplots(1,2,figsize=(12,5.1),gridspec_kw={"width_ratios":[1.6,1]},constrained_layout=True)
    terms=z["dense_permutation_coefficients"];im=axs[0].imshow(terms,cmap="RdBu_r",aspect="auto",vmin=-max(abs(terms).ravel()),vmax=max(abs(terms).ravel()))
    for i in range(6):
        for j in range(4):
            rgba=im.cmap(im.norm(terms[i,j]));luminance=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
            axs[0].text(j,i,fmt(terms[i,j]),ha="center",va="center",color="white" if luminance<.5 else "#15283c")
    labels=["".join(map(str,t["permutation"])) for t in cases["dense"]["polynomial_terms"]]
    axs[0].set_xticks(range(4),["1","t","t²","t³"]);axs[0].set_yticks(range(6),labels)
    axs[0].set(xlabel="各次方的係數",ylabel="排列 σ(1)σ(2)σ(3)",title="六個排列乘積逐項展開")
    table(axs[1],[[fmt(x) for x in z["dense_q"]]],["1","t","t²","t³"],"加總：-3+12t+16t²-t³")
    save(fig,"11-permutation-leading-term","左側六列是三階矩陣各排列乘積的四個係數，只有排列123在t三次方欄出現負1；右表列出合計。","最高次項來自每列都選對角線上的 -t。三階的最高次係數為 -1；次高係數 16 是這個矩陣的 trace。")
    rows=[]
    for name in ["D","H","J","A","B","C"]:
        cc=z[name+"_q"];item=cases[name];n=item["size"]
        rows.append([name,n,item["trace"],item["determinant"],fmt(cc[n-1]),fmt(cc[0])])
    fig,ax=plt.subplots(figsize=(11.3,4.8),constrained_layout=True)
    table(ax,rows,["矩陣","階數 n","trace","det","tⁿ⁻¹ 係數","常數項"],"係數與 trace／det 的位置")
    save(fig,"12-trace-and-determinant","表格逐列比較D,H,J,A,B,C的階數、trace、det、次高係數與常數項。","q_A(t) 的常數項是 det(A)，次高係數是 (-1)^(n-1)trace(A)。比較根時，重複根依代數重數計入總和與乘積。")
    rows=[]
    for name in ["H","A","B","C"]:
        for e in cases[name]["eigenspaces"]:rows.append([name,e["lambda"],e["algebraic_multiplicity"],e["geometric_multiplicity"]])
    fig,ax=plt.subplots(figsize=(9.7,5.1),constrained_layout=True)
    table(ax,rows,["矩陣","特徵值 λ","代數重數 m","幾何重數 g"],"多項式的根數與獨立特徵方向")
    save(fig,"13-algebraic-geometric-counts","表格比較H及A,B,C各個特徵值的代數與幾何重數，其中H和C出現嚴格小於。","B 與 C 的特徵多項式相同；λ=3 的代數重數同為 2，特徵空間維度分別為 2 與 1。")
    fig=plt.figure(figsize=(8.2,5.6),constrained_layout=True);ax=fig.add_subplot(111,projection="3d")
    space(ax,np.array([[1,0],[0,-1],[0,1.]]),np.array([0,1,1.]),"A：藍色平面 λ=-1；橘色直線 λ=3")
    save(fig,"14-A-eigenspaces","三維圖中藍色平面滿足y加z等於零，橘色直線沿0,1,1方向穿過原點。","A 在藍色平面上把向量乘以 -1，在橘色直線上乘以 3。平面的兩個基底方向加上直線的一個方向，共有三個獨立特徵向量。")
    fig=plt.figure(figsize=(8.2,5.6),constrained_layout=True);ax=fig.add_subplot(111,projection="3d")
    space(ax,np.array([[1,0],[0,1],[0,1.]]),np.array([0,-1,1.]),"B：藍色平面 λ=3；橘色直線 λ=-1")
    save(fig,"15-B-eigenspaces","三維圖中藍色平面滿足y等於z，橘色直線沿0,負1,1方向。","把 A 左上角從 -1 改成 3 後，第一座標軸加入 λ=3 的特徵空間。兩個特徵空間的維度由 2、1 對調成 1、2。")
    fig,axs=plt.subplots(1,2,figsize=(11.2,4.3),constrained_layout=True)
    matrix(axs[0],z["C_eig1_rref"],"C-3I 的 RREF：x=z=0")
    u=np.array([0.,1.]);cu=np.array([1.,3.])
    vector(axs[1],cu,ORANGE,"Ce₃=(1,3)",offset=(7,0));vector(axs[1],u,GREEN,"e₃=(0,1)",offset=(38,-23))
    axs[1].set(xlim=(-.5,1.8),ylim=(-.4,3.6),xlabel="第二分量 y",ylabel="第三分量 z",title="在 y-z 平面，第三方向受到剪切");clean(axs[1],True)
    save(fig,"16-C-missing-direction","左圖C減3I的RREF有兩個主元，右圖在yz平面將e3送到1,3，兩向量未共線。","λ=3 的特徵向量只能沿第二座標軸。第三座標方向除了放大三倍，還會產生第二座標分量，所以沒有提供另一個 λ=3 特徵方向。")
    fig,axs=plt.subplots(2,2,figsize=(10.8,6.6),constrained_layout=True)
    for ax,key,title in zip(axs.flat,["block_basis_B","block_representation_B","block_basis_C","block_representation_C"],
      ["B：先放入兩個 λ=3 特徵向量","P⁻¹BP：左上 3I₂","C：先放入一個 λ=3 特徵向量","P⁻¹CP：左上只有 3I₁"]):matrix(ax,z[key],title)
    save(fig,"17-basis-extension-block","上下兩列分別列出B及C的延伸基底與相似表示，左上區塊的大小分別是2及1。","先將特徵空間的基底排在前面，再補成全空間基底，左上角便是 λI_g。分塊行列式因此包含 (λ-t)^g，得到 g≤m。")
    cnt=r["enumeration_counts"];labels=["兩個不同實根","一個重複實根","共軛複根"]
    counts=[cnt["two_distinct_real"],cnt["repeated_real"],cnt["complex_conjugate_pair"]]
    fig,axs=plt.subplots(1,2,figsize=(10.7,4.4),constrained_layout=True)
    axs[0].bar(labels,counts,color=[BLUE,ORANGE,PURPLE])
    for i,v in enumerate(counts):axs[0].text(i,v+.8,str(v),ha="center")
    axs[0].set(ylim=(0,55),ylabel="矩陣個數",title="四個元素各取 -1、0、1：共 81 個");clean(axs[0])
    info=z["enumeration_info"];disc=z["enumeration_discriminant"];repeat=info[disc==0]
    gs=[int((repeat[:,4]==k).sum()) for k in [1,2]]
    table(axs[1],[["g=1",gs[0]],["g=2",gs[1]]],["重複根的特徵空間","個數"],"19 個重根例再分兩類")
    save(fig,"18-all-small-matrices","左長條將81個二階整數矩陣分成48個不同實根、19個重複根及14個共軛複根；右表再分重根的幾何重數。","這是指定元素集合的完整枚舉。19 個重複根例中，只有三個純量矩陣的特徵空間維度為 2，其餘 16 個為 1。")
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.7),constrained_layout=True)
    colors=[PURPLE,BLUE,GREY,ORANGE,RED]
    for f,col in zip(r["family"],colors):
        re=z[f["prefix"]+"_roots_real"];im=z[f["prefix"]+"_roots_imag"]
        axs[0].scatter(re,im,s=75,color=col,label="ε="+f["epsilon"],alpha=.85)
    axs[0].axhline(0,color=GREY,lw=.8);axs[0].axvline(3,color=GREY,lw=.8)
    axs[0].set(xlabel="特徵值實部",ylabel="特徵值虛部",title=r"$Q_\epsilon:\ \lambda=3\pm\sqrt{\epsilon}$");clean(axs[0],True)
    axs[0].legend(loc="upper center",bbox_to_anchor=(.5,-.19),ncol=3,fontsize=10)
    rows=[[f["epsilon"],f["distinct_complex_eigenvalues"],f["eigenbasis_dimension_over_C"]] for f in r["family"]]
    table(axs[1],rows,["ε","不同複根個數","獨立特徵方向數"],"合併點 ε=0")
    save(fig,"19-roots-collide","左圖在複平面標出五種epsilon的根，右表顯示epsilon等於零時不同根與獨立特徵方向都由2變1。","正 ε 給兩個實根，負 ε 給共軛複根。在 ε=0，兩個根合併於 3，矩陣只留下沿第一座標軸的特徵方向。")
    near=r["near_repeated_root"];q=np.array([x["q"] for x in near])
    direct=np.array([x["direct_max_root_error"] for x in near]);poly=np.array([x["coefficient_roots_max_error"] for x in near])
    fig,axs=plt.subplots(1,2,figsize=(11.8,4.5),constrained_layout=True)
    axs[0].plot(q,direct,"o-",color=BLUE,label="直接對 Q 求 eig");axs[0].plot(q,poly,"s-",color=ORANGE,label="浮點係數再求 roots")
    axs[0].set_yscale("symlog",linthresh=1e-19);axs[0].set(xlabel=r"$q,\ \epsilon=2^{-2q}$",ylabel="對精確根的最大誤差",title="同一批矩陣的兩條數值路徑")
    axs[0].legend(loc="upper center",bbox_to_anchor=(.5,-.18),fontsize=10);clean(axs[0])
    rows=[]
    for x in near:
        if x["q"] in [24,25,26,51,52]:
            rows.append([x["q"],(r"$9-2^{-48}$" if x["q"]==24 else repr(x["coefficient_constant_float"])),f'{x["direct_max_root_error"]:.2g}',f'{x["coefficient_roots_max_error"]:.2g}'])
    table(axs[1],rows,["q","儲存的 9-ε","eig 誤差","roots 誤差"],"係數的微小差首先被捨去",fs=11)
    save(fig,"20-near-root-floating-errors","左曲線比較直接eig與浮點係數roots的根誤差，右表列q24,25,26,51,52的常數項與誤差。","q=25 時，9-ε 在 float64 中已儲存為 9；矩陣左下角的 ε 仍可保存。本次直接 eig 在列出的 q≤51 樣本得到精確根，係數路徑從 q=25 起已有誤差。")
    fig,axs=plt.subplots(1,2,figsize=(11.3,4.4),constrained_layout=True)
    for ax,name in zip(axs,["B","C"]):
        v=z["scaled_power_"+name+"_e3"]
        for j,col in enumerate([GREY,BLUE,ORANGE]):ax.plot(range(9),v[:,j],"o-",color=col,label=f"第 {j+1} 分量")
        clean(ax);ax.set(xlabel="k",ylabel=r"$M^k e_3/3^k$ 的分量",title=f"M={name}：相同特徵多項式")
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.17),ncol=3,fontsize=10)
    save(fig,"21-same-polynomial-different-powers","兩面板比較B與C作用k次後除以3的k次方，各畫三個座標分量。","B 的第二、第三分量趨近 1/2；C 的第二分量恰為 k/3、第三分量恆為 1。重複作用的差異可以從 C 的剪切項直接算出。")
    rows=[]
    for item in r["fresh_cases"]:
        es=item["eigenspaces"]
        rows.append([item["id"][-2:],item["size"],"; ".join(e["lambda"] for e in es),
          "; ".join(str(e["algebraic_multiplicity"]) for e in es),
          "; ".join(str(e["geometric_multiplicity"]) for e in es),item["combined_rank"]])
    fig,ax=plt.subplots(figsize=(11.2,7.3),constrained_layout=True)
    table(ax,rows,["例","階數","不同特徵值","各代數重數","各幾何重數","合併基底秩"],f"新矩陣：seed {r['protocol']['seed']} 的 12 個座標變換")
    save(fig,"22-fresh-exact-cases","十二個新例的表格列出階數、不同特徵值、兩種重數及合併基底的秩。","新例由已知三角矩陣改變基底而來。換掉 seed 會改變顯示的矩陣與特徵向量座標，這些重數與維度則由原構造保留。")
    rows=[]
    for x in near:
        if x["q"] in [48,50,51,52,53,54,60]:
            rows.append([x["q"],x["direct_eigenvector_rank"],f'{x["direct_residual_fro"]:.3g}',f'{x["direct_max_root_error"]:.3g}'])
    fig,ax=plt.subplots(figsize=(10.8,5),constrained_layout=True)
    table(ax,rows,["q","回傳兩向量的數值秩","特徵方程殘差 Fro","對精確根的誤差"],"接近重根時：殘差小，兩個方向也靠得很近")
    save(fig,"23-near-root-vectors-and-residuals","表格列q48到60的回傳特徵向量數值秩、方程殘差及根誤差，q52起取樣的數值秩為1。","精確 ε>0 時，兩個不同特徵值各有一個方向；隨 ε 變小，兩向量越來越接近。表中數值秩使用 NumPy 預設 SVD 門檻，殘差另按原矩陣計算。")
    fig,axs=plt.subplots(1,3,figsize=(10.5,3.6),constrained_layout=True)
    matrix(axs[0],z["zero_A"],"零矩陣 O")
    matrix(axs[1],z["zero_eig0_basis"],"λ=0 的特徵空間基底")
    table(axs[2],[["代數重數",2],["幾何重數",2],["rank(O)",0]],["量","值"],"零特徵值可以有整個空間")
    save(fig,"24-zero-eigenvalue","左格為二階零矩陣，中格為lambda零的兩個標準基底向量，右表列代數幾何重數2及矩陣秩0。","λ=0 時的特徵空間就是核。對零矩陣，每個向量都在核裡；其中非零向量才稱為特徵向量。")
    (out/"manifest.json").write_text(json.dumps({"figures":manifest},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"out":out.as_posix()},ensure_ascii=False))
    return manifest
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",default="experiments/output/characteristic-polynomial-2016/main")
    p.add_argument("--out",default="assets/experiments/characteristic-polynomial-2016")
    a=p.parse_args();make_all(a.source,a.out)
