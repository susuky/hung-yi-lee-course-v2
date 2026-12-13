"""Figures for the fixed Basis 2016 calculations; no experiment is rerun."""
from pathlib import Path
from fractions import Fraction
import argparse, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties

FONT=FontProperties(fname=r"C:\Windows\Fonts\msjh.ttc")
plt.rcParams.update({"font.family":FONT.get_name(),"font.size":12,"axes.titlesize":15,
                     "axes.labelsize":12,"axes.unicode_minus":False,"figure.facecolor":"white",
                     "savefig.facecolor":"white","mathtext.fontset":"dejavusans"})
BLUE="#2867b2"; ORANGE="#d77019"; GREEN="#18765c"; RED="#b83842"; GREY="#718096"
def fmt(x):
    v=float(x)
    if abs(v-round(v))<1e-10:return str(int(round(v)))
    f=Fraction(v).limit_denominator(1000)
    return str(f) if abs(float(f)-v)<1e-10 else f"{v:.3g}"
def matrix(ax,a,title="",columns=None,rows=None,highlight=(),cellsize=18):
    a=np.asarray(a);m,n=a.shape
    ax.imshow(np.zeros_like(a,dtype=float),cmap=ListedColormap(["#f5f8fc"]),vmin=0,vmax=1,aspect="auto")
    for i in range(m):
        for j in range(n):ax.text(j,i,fmt(a[i,j]),ha="center",va="center",fontsize=cellsize,color="#15283c")
    ax.set_xticks(range(n),columns or [str(i+1) for i in range(n)])
    ax.set_yticks(range(m),rows or [str(i+1) for i in range(m)])
    ax.set_xticks(np.arange(-.5,n,1),minor=True);ax.set_yticks(np.arange(-.5,m,1),minor=True)
    ax.grid(which="minor",color="white",linewidth=2);ax.tick_params(which="minor",bottom=False,left=False)
    ax.tick_params(top=True,labeltop=True,bottom=False,labelbottom=False,length=0,pad=7)
    for j in highlight:ax.add_patch(Rectangle((j-.48,-.48),.96,m-.04,fill=False,edgecolor=ORANGE,lw=2.5))
    for s in ax.spines.values():s.set_visible(False)
    ax.set_title(title,pad=34)
def clean(ax):
    ax.spines[["top","right"]].set_visible(False);ax.grid(alpha=.2)
def vec(ax,v,color,label,offset=(5,6),start=(0,0),ls="-"):
    x,y=np.asarray(start);v=np.asarray(v,dtype=float)
    ax.annotate("",xy=(x+v[0],y+v[1]),xytext=(x,y),arrowprops=dict(arrowstyle="->",color=color,lw=2.3,linestyle=ls))
    ax.scatter([x+v[0]],[y+v[1]],s=30,color=color,zorder=5)
    ax.annotate(label,(x+v[0],y+v[1]),xytext=offset,textcoords="offset points",color=color,fontsize=12)
def make_all(source,outdir):
    source=Path(source);out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    r=json.loads((source/"results.json").read_text(encoding="utf-8"));z=np.load(source/"arrays.npz")
    manifest=[]
    def save(fig,key,alt,caption):
        fig.savefig(out/(key+".png"),dpi=140,bbox_inches="tight")
        from PIL import Image
        w,h=Image.open(out/(key+".png")).size
        manifest.append({"key":key,"path":(out/(key+".png")).resolve().relative_to(Path.cwd()).as_posix(),"width":w,"height":h,
                         "alt":alt,"caption":caption,"source":source.resolve().relative_to(Path.cwd()).as_posix()})
        plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(11,9),constrained_layout=True)
    for k,ax in enumerate(axes.flat):
        b=z[f"r2_{k}"];co=z[f"r2_{k}_target_coordinates"].ravel();target=z["r2_target"].ravel()
        ax.axhline(0,color="#b8c2cc",lw=1);ax.axvline(0,color="#b8c2cc",lw=1)
        for u in range(-3,4):
            p=b@np.array([u,-3]);q=b@np.array([u,3]);ax.plot([p[0],q[0]],[p[1],q[1]],color=BLUE,alpha=.12,lw=1)
            p=b@np.array([-3,u]);q=b@np.array([3,u]);ax.plot([p[0],q[0]],[p[1],q[1]],color=ORANGE,alpha=.12,lw=1)
        vec(ax,b[:,1],ORANGE,r"$b_2$",(-22,-20));vec(ax,b[:,0],BLUE,r"$b_1$",(8,8))
        ax.scatter(*target,color=RED,s=55,zorder=6);ax.annotate("v=(3,1)",target,xytext=(7,7),textcoords="offset points",color=RED)
        ax.set_xlim(-4,5);ax.set_ylim(-3.5,4.5);ax.set_aspect("equal");clean(ax)
        ax.set_title(f"基底 {k+1}：座標 ({fmt(co[0])}, {fmt(co[1])})")
    save(fig,"01-four-bases","四張二維圖使用不同的兩個基底向量與格線；紅點皆為同一個向量(3,1)。",
         "紅點的位置固定，座標隨基底改變。四組座標分別是 (3,1)、(2,1)、(3/5,-4/5)、(5,-2)。")

    fig,axs=plt.subplots(1,2,figsize=(12,4.6),constrained_layout=True)
    for ax,key,title in zip(axs,["source_A","source_A_rref"],["原矩陣 A：取原來的第 1、3、4 欄","RREF：第 1、3、4 欄有主元"]):
        matrix(ax,z[key],title,highlight=[0,2,3])
    save(fig,"02-source-pivots","原矩陣與RREF並排，兩邊第1、3、4欄以橘框標示。","RREF 決定欄號，基底向量取自原矩陣 A。三個主元對應三個獨立方向。")

    fig,axs=plt.subplots(1,3,figsize=(13,4.4),gridspec_kw={"width_ratios":[3,5,5]},constrained_layout=True)
    matrix(axs[0],z["source_A_basis"],"H：三個基底向量")
    matrix(axs[1],z["source_A_coordinates"],"C：原六欄在 H 下的座標")
    matrix(axs[2],z["source_A"],"HC = A",cellsize=15)
    save(fig,"03-reconstruct-all-columns","三個表格依序顯示四乘三的H、三乘六的座標矩陣C，以及乘積A。","C 的每一欄說明如何用 H 的三個向量重建原欄；六個欄向量都落在同一個三維空間。")

    fig,axs=plt.subplots(2,2,figsize=(11,7),gridspec_kw={"height_ratios":[4,1.3]},constrained_layout=True)
    for k,(name,title) in enumerate([("source_A","下方 A 採用 -6：rank 3"),("source_A_plus6","照上方集合採用 +6：rank 4")]):
        matrix(axs[0,k],z[name],title,cellsize=17)
        axs[0,k].add_patch(Rectangle((.52,2.52),.96,.96,fill=False,edgecolor=RED,lw=3))
        matrix(axs[1,k],z["source_normal_A" if k==0 else "source_normal_plus6"],r"$(3,-2,-1,1)A$",rows=["殘差"],cellsize=16)
    save(fig,"04-one-sign-changes-space","兩版矩陣僅第四列第二欄的負六與正六不同；下方顯示左零向量乘積，全零或第二項十二。",
         "把 -6 改成 +6 後，原本的線性限制出現殘差 12，秩也從 3 變成 4。兩版各自挑基底會得到不同答案。")

    fig,axs=plt.subplots(1,2,figsize=(12,6),constrained_layout=True)
    for k,ax in enumerate(axs):
        rec=r["reductions"][k];states=[list(range(6))]+[e["remaining"] for e in rec["trace"]]
        arr=np.array([[int(j in s) for j in range(6)] for s in states])
        ax.imshow(arr,cmap=ListedColormap(["#edf1f5",BLUE]),vmin=0,vmax=1,aspect="auto")
        labels=["起點：六欄"]+[f"試刪 a{e['candidate']+1}："+("刪除" if e["removed"] else "保留") for e in rec["trace"]]
        ax.set_xticks(range(6),[f"a{j+1}" for j in range(6)]);ax.set_yticks(range(7),labels);ax.tick_params(length=0)
        for i,s in enumerate(states):
            for j in s:ax.text(j,i,"●",color="white",ha="center",va="center",fontsize=13)
        ax.set_title(("由第 6 欄往前試刪" if k==0 else "由第 1 欄往後試刪")+"\n最後："+", ".join(f"a{x+1}" for x in rec["basis_indices"]),pad=12)
    save(fig,"05-two-reduction-orders","兩張保留欄位表以藍格表示仍存在的欄，依序刪除後分別留下1/3/4與4/5/6。",
         "每次都只刪去可由其他欄生成的向量。兩種刪除順序保留不同的三欄，生成空間相同。")

    fig,axs=plt.subplots(1,3,figsize=(14,5),constrained_layout=True)
    for k,ax in enumerate(axs):
        rec=r["extensions"][k];initial=[[],[1],[4,5]][k]
        states=[initial]+[e["remaining"] for e in rec["trace"]]
        a=np.array([[int(j in s) for j in range(6)] for s in states])
        ax.imshow(a,cmap=ListedColormap(["#edf1f5",GREEN]),vmin=0,vmax=1,aspect="auto")
        labels=["起點"]+[f"a{e['candidate']+1}："+("加入" if e["accepted"] else "略過") for e in rec["trace"]]
        ax.set_xticks(range(6),[str(j+1) for j in range(6)]);ax.set_yticks(range(len(states)),labels);ax.tick_params(length=0)
        ax.set_title(["從空集開始","保留 a2","保留 a5、a6"][k],pad=12);ax.set_xlabel("原欄號")
        for i,s in enumerate(states):
            for j in s:ax.text(j,i,"●",color="white",ha="center",va="center",fontsize=12)
    save(fig,"06-three-extension-paths","三個欄位表顯示從空集、第二欄、第五及第六欄出發的擴充過程。",
         "每次加入一個使秩增加的欄。已有的獨立向量保留下來，最後三組都補成三個向量的基底。")

    fig,axs=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    for k,(label,dim) in enumerate([("correct",3),("plus6",4)]):
        a=z[label+"_subset_table"].astype(int);x=np.arange(7)
        for off,col,name,color in [(-.24,3,"獨立",BLUE),(0,4,"生成",ORANGE),(.24,5,"基底",GREEN)]:
            counts=[int(a[a[:,1]==n,col].sum()) for n in x];axs[k].bar(x+off,counts,width=.24,label=name,color=color)
        axs[k].yaxis.set_major_locator(plt.matplotlib.ticker.MaxNLocator(integer=True));axs[k].set_xticks(x);axs[k].set_xlabel("挑選向量數");axs[k].set_ylabel("符合條件的子集數")
        axs[k].set_title(f"{'-6' if k==0 else '+6'} 版本：維度 {dim}");axs[k].legend(loc="upper right");clean(axs[k])
    save(fig,"07-subset-counts","兩版矩陣按挑選向量數統計獨立、生成與基底子集；基底只出現在向量數等於各版本秩的位置。",
         "逐一檢查六欄的 64 個子集。原版的基底含三個向量，+6 版本則含四個；獨立與生成在這個向量數交會。")

    fig,ax=plt.subplots(figsize=(8,7),constrained_layout=True)
    a=np.zeros((14,6),int)
    for i,idx in enumerate(r["subsets"]["correct"]["bases_zero_based"]):a[i,idx]=1
    ax.imshow(a,cmap=ListedColormap(["#eef2f6",BLUE]),vmin=0,vmax=1,aspect="auto")
    ax.set_xticks(range(6),[f"a{j+1}" for j in range(6)])
    ax.set_yticks(range(14),["、".join(str(j+1) for j in idx) for idx in r["subsets"]["correct"]["bases_zero_based"]])
    ax.set_ylabel("所取欄號");ax.set_title("從原六欄選出的 14 組基底",pad=12)
    for i,j in zip(*np.where(a)):ax.text(j,i,"●",ha="center",va="center",color="white")
    ax.tick_params(length=0)
    save(fig,"08-fourteen-bases","十四列分別標示一組三欄基底；藍格指出被選中的原欄。",
         "主元欄提供其中一組基底。其他三欄組合只要獨立，也會生成相同的欄空間。")

    fig,axs=plt.subplots(1,3,figsize=(12,4.6),constrained_layout=True)
    for ax,key,title in zip(axs,["proof_H","proof_C","proof_B"],["H：第一組基底","C：三欄座標","B = HC：第二組基底"]):matrix(ax,z[key],title)
    save(fig,"09-two-bases-factorization","H、可逆座標矩陣C及第二組基底B並排，H與B均有四個分量、三個欄向量。",
         "B 的每欄都能以 H 表示。此例 C 可逆，因此也能從 B 回到 H；兩組基底各有三個向量。")

    fig,axs=plt.subplots(1,3,figsize=(10,4.5),constrained_layout=True)
    matrix(axs[0],z["proof_B_coordinates"],"在 B 下的座標",columns=["係數"])
    matrix(axs[1],z["proof_H_coordinates"],"乘 C 後：在 H 下的座標",columns=["係數"])
    matrix(axs[2],z["proof_target"],"同一個四分量向量 v",columns=["分量"])
    save(fig,"10-same-vector-new-coordinates","兩個三維係數欄與同一個四維目標欄並排。",
         "座標向量有三個係數，原向量有四個分量。乘上所選基底矩陣後，兩種座標都回到同一個 v。")

    fig,axs=plt.subplots(1,2,figsize=(10,5),gridspec_kw={"width_ratios":[3,2]},constrained_layout=True)
    matrix(axs[0],z["hyperplane_H"],"三個自由變數各對應一欄",columns=["s","t","u"])
    matrix(axs[1],z["hyperplane_equation_values"],"代回限制式",rows=["x1-3x2+5x3-6x4"],columns=["第1欄","第2欄","第3欄"])
    save(fig,"11-hyperplane-free-coordinates","四乘三基底矩陣與三欄代回限制式皆零的表格。",
         "第二、三、四個分量直接給出 s、t、u，三個係數可獨立選取，所以這個 R4 子空間的維度是 3。")

    fig=plt.figure(figsize=(8,6.5));ax=fig.add_subplot(111,projection="3d")
    ss,tt=np.meshgrid(np.linspace(-2,2,9),np.linspace(-2,2,9));h=z["plane_C"]
    surf=h[:,0,None,None]*ss+h[:,1,None,None]*tt
    ax.plot_surface(*surf,alpha=.15,color=BLUE,edgecolor="#a8bfda",linewidth=.5)
    pts=z["plane_grid_points"];ax.scatter(*pts,s=14,color=GREY,alpha=.65)
    for j,col in enumerate([BLUE,ORANGE]):
        v=h[:,j];ax.quiver(0,0,0,*v,color=col,linewidth=3,arrow_length_ratio=.13)
        ax.text(*(v*1.2),f"b{j+1}",color=col,fontsize=14)
    ax.set(xlabel="x",ylabel="y",zlabel="z",title="x - y + 2z = 0 的平面基底")
    ax.view_init(23,-55);fig.tight_layout()
    save(fig,"12-plane-and-two-vectors","三維圖以半透明平面、25個格點及兩根基底箭頭展示x-y+2z=0。",
         "兩個基底向量都在平面內，且互不成倍數。圖上的每個格點都有唯一的一對整數座標。")

    fig,axs=plt.subplots(1,2,figsize=(11,4.8),constrained_layout=True)
    ts=z["redundant_family_t"];co=z["redundant_family_coefficients"];outv=z["redundant_family_outputs"]
    for i,col in enumerate([BLUE,ORANGE,GREEN]):axs[0].plot(ts,co[i],"o-",color=col,label=f"c{i+1}")
    for i,col in enumerate([BLUE,ORANGE,GREEN]):axs[1].plot(ts,outv[i],"o-",color=col,label=f"分量 {i+1}")
    for ax in axs:ax.set_xlabel("t");ax.legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=3);clean(ax)
    axs[0].set_title("三個係數沿同一條線改變");axs[1].set_title("輸出的三個分量各自保持不變")
    save(fig,"13-redundant-coordinates","左圖三條係數曲線隨t變化，右圖三個輸出分量各自為水平線。",
         "第三欄是前兩欄相加，係數 (2-t,-1-t,t) 全部生成同一個向量。三個係數中有一個冗餘方向。")

    names=["平面兩向量","平面只取一向量","平面三向量含冗餘","獨立但在別的平面","同維但移出原空間","課堂最後一題","零子空間：空集","零子空間：一個零向量"]
    a=np.array([[x[k] for k in ["contained","independent","generates","basis"]] for x in r["basis_checks"]],int)
    fig,ax=plt.subplots(figsize=(10,6),constrained_layout=True)
    ax.imshow(a,cmap=ListedColormap(["#f8e5e5","#d9ece6"]),vmin=0,vmax=1,aspect="auto")
    ax.set_xticks(range(4),["向量皆在 V","線性獨立","生成 V","是 V 的基底"]);ax.xaxis.tick_top()
    ax.set_yticks(range(8),names);ax.tick_params(length=0,pad=9)
    for i in range(8):
        for j in range(4):ax.text(j,i,"是" if a[i,j] else "否",ha="center",va="center",color=GREEN if a[i,j] else RED,fontsize=15)
    ax.set_title("先檢查所在空間，再看獨立與生成",pad=40)
    save(fig,"14-basis-checks","八個候選集逐一列出包含、獨立、生成與基底四項判定。",
         "候選向量的數量、秩與所在空間一起決定答案。空集是零子空間的基底；放入一個零向量後，獨立性便失敗。")

    fig,axs=plt.subplots(1,3,figsize=(12,4.8),constrained_layout=True)
    matrix(axs[0],z["page22_B"],"課堂候選 B")
    matrix(axs[1],z["page22_B_rref"],"RREF(B)：三個主元")
    matrix(axs[2],np.vstack([z["page22_membership_values"],z["page22_target_in_B"].T]),"限制式與目標座標",rows=["(1,1,0,1)B","目標座標"],cellsize=16)
    save(fig,"15-four-dimensional-check","四乘三候選B、其RREF，以及限制式的全零列和目標座標列。",
         "三欄都滿足 v1+v2+v4=0，又彼此獨立。目標 (1,1,4,-2) 在這組基底的座標為 (2,-1,3)。")

    fig,axs=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    for ax,key,title in zip(axs.flat,["page23_A","page23_B","page23_B_in_A","page23_A_in_B"],["原生成矩陣 A","候選基底 B","解 AX=B：B 每欄在 Col(A) 內","解 BY=A：A 每欄也能由 B 生成"]):
        matrix(ax,z[key],title,cellsize=16)
    save(fig,"16-final-example-membership","課堂最後一題的A、B及雙向座標矩陣X、Y分成四個面板。",
         "AX=B 確認候選向量的歸屬；B 的三個主元確認獨立。下方另一個方向 BY=A 也直接展示兩者生成相同空間。")

    fig,axs=plt.subplots(1,3,figsize=(12,4.5),constrained_layout=True)
    matrix(axs[0],z["page23_B"],"原 B：rank 3")
    matrix(axs[1],z["page23_outside_candidate"],"只改一格：rank 仍為 3")
    axs[1].add_patch(Rectangle((1.52,-.48),.96,.96,fill=False,edgecolor=RED,lw=3))
    matrix(axs[2],z["page23_outside_residual"],"(-2,1,-3,2) 乘新候選",rows=["殘差"],cellsize=17)
    save(fig,"17-independent-outside-space","原候選B與改動第一列第三欄後的矩陣並排；兩者秩皆三，但右側限制式殘差為零、零、負二。",
         "新候選仍有三個獨立向量，第三欄卻移出原來的子空間。檢查包含關係時，這個殘差會立即指出問題。")

    fig,axs=plt.subplots(1,2,figsize=(11,4.8),constrained_layout=True)
    ax=axs[0]
    for e,col in [(1,BLUE),(.25,ORANGE),(.0625,GREEN)]:
        ax.plot([0,1],[0,e],color=col,lw=2,label=f"b2=(1,{e:g})");ax.scatter(1,e,color=col)
    ax.plot([0,1],[0,0],color=GREY,lw=3,label="b1=(1,0)")
    ax.set_xlim(-.1,1.4);ax.set_ylim(-.15,1.15);ax.set_aspect("equal");ax.legend(loc="upper left",fontsize=10);clean(ax)
    ax.set_title("第二個向量逐漸貼近第一個")
    q=np.array([v["q"] for v in r["floating_coordinates"]]);cond=np.array([v["condition_2"] for v in r["floating_coordinates"]])
    axs[1].semilogy(q,cond,"o-",color=BLUE,label=r"$\kappa_2(B_\varepsilon)$")
    axs[1].semilogy(q,2.**q,"s--",color=ORANGE,label=r"$|c_2|=2^q$")
    axs[1].set_xlabel(r"$q,\ \varepsilon=2^{-q}$");axs[1].set_title("固定目標 (1,1)：係數與條件數變大")
    axs[1].legend();clean(axs[1])
    save(fig,"18-nearly-parallel-basis","左圖第二基底向量逐漸貼近水平向量；右圖以對數縱軸顯示係數與條件數隨q增加。",
         "ε 非零時兩欄保持獨立。表示 (1,1) 所需的係數是 (1-2^q,2^q)，兩個大數要相消才留下第一分量 1。")

    fig,axs=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    q=np.array([v["q"] for v in r["floating_coordinates"]])
    nr=np.array([v["numpy_rank"] for v in r["floating_coordinates"]])
    res=np.array([v["residual_norm_2"] for v in r["floating_coordinates"]])
    axs[0].plot(q,np.full(len(q),2),"o-",color=BLUE,label="精確 rank")
    axs[0].plot(q,nr,"x--",color=ORANGE,label="NumPy 預設 rank")
    axs[0].set_ylim(.7,2.3);axs[0].set_yticks([1,2]);axs[0].legend(loc="lower left");axs[0].set_title("精確秩與預設數值秩")
    axs[1].plot(q,res,"o-",color=RED);axs[1].set_ylim(-.06,1.12);axs[1].set_yticks([0,1])
    axs[1].set_title("float64 座標重建的殘差範數");axs[1].set_ylabel(r"$\|B_\varepsilon c-v\|_2$")
    for ax in axs:ax.set_xlabel(r"$q,\ \varepsilon=2^{-q}$");clean(ax)
    save(fig,"19-numerical-rank-and-reconstruction","左圖對比精確秩二與NumPy預設判秩；右圖顯示q等於54或60時重建殘差為一。",
         "這次 NumPy 2.5.4 計算中，q=52、53 的預設數值秩為 1，但保存座標仍可重建目標；q=54、60 時大數相消損失了第一分量。")

    fig,axs=plt.subplots(1,3,figsize=(12,4.7),constrained_layout=True)
    rec=r["fresh_cases"][1];label=rec["name"]
    matrix(axs[0],z[label],f"新例 2：{rec['shape'][0]}×{rec['shape'][1]} 矩陣",highlight=rec["pivot_indices"],cellsize=16)
    matrix(axs[1],z[label+"_targets"],"五個目標",cellsize=14)
    matrix(axs[2],z[label+"_target_basis_coordinates"],"各目標在主元欄基底下的座標",cellsize=14)
    save(fig,"20-new-problems","新例二的矩陣、五個目標與各自精確座標並排，矩陣主元欄用橘框標出。",
         f"此組使用 seed {r['seed']} 生成。目標由已知基底建構，再用新選出的主元欄基底求座標，兩種表示都重建同一批向量。")

    fig,axs=plt.subplots(1,2,figsize=(10,4.7),constrained_layout=True)
    matrix(axs[0],z["proof_four_vectors"],"三維空間裡放入第四個向量")
    matrix(axs[1],z["proof_four_relation"],"一組非零的零組合係數",columns=["係數"])
    save(fig,"21-four-vectors-dependence","四乘四矩陣的第四欄等於前兩欄相加，旁邊列出非零零組合係數。",
         "四個向量全在同一個三維空間內。這裡第四欄等於第一、第二欄相加，因此存在非零係數使總和為零。")
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",default="experiments/output/basis-dimension-2016")
    p.add_argument("--out",default="assets/experiments/basis-dimension-2016");a=p.parse_args()
    m=make_all(a.source,a.out);print(json.dumps({"figures":len(m),"manifest":str(Path(a.out)/"manifest.json")},ensure_ascii=False))
