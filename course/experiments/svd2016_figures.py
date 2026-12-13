"""Figures derived from saved SVD arrays."""
from pathlib import Path
from fractions import Fraction
import argparse,json,io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from PIL import Image
font=next((p for p in [Path(r"C:\Windows\Fonts\msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
FONT=FontProperties(fname=str(font)) if font else FontProperties(family="DejaVu Sans")
plt.rcParams.update({"font.family":[FONT.get_name(),"DejaVu Sans"],"font.size":12,"axes.titlesize":14,"axes.labelsize":12,"mathtext.fontset":"stix","axes.unicode_minus":False,"figure.facecolor":"white","savefig.facecolor":"white"})
B="#2867b2";O="#d77019";G="#18765c";R="#b83842";P="#7750a0";GRAY="#66788b";COLORS=[B,O,G,P,R]
META=[
("full-factors","把三個因子完整攤開","新算例 A 的完整 SVD：U 是 3×3，Σ 是 3×2，Vᵀ 是 2×2。第三個左方向乘到零列，對重建沒有貢獻。","完整 U、Σ 與 Vᵀ 的數值矩陣。"),
("circle-to-ellipse","先換座標，再伸縮，再換回去","同一組圓周點依序通過 Vᵀ、Σ、U。正交變換保留長度，中央兩個奇異值決定橢圓的半軸。","圓周經過三個 SVD 因子的四個階段。"),
("gram-spectrum","從 AᵀA 找到 6 和 1","AᵀA=[[2,-2],[-2,5]]，兩個特徵值是 6、1；開平方後，奇異值是 √6、1。","新算例的 A、Gram 矩陣與平方奇異值。"),
("paired-directions","每個輸入方向，都有對應的輸出方向","兩欄分別是 Av₁、Av₂。它們也等於 √6u₁、u₂，因此把輸出除以對應奇異值，就得到單位向量。","Avᵢ 與 σᵢuᵢ 的逐分量比較。"),
("rank-one-parts","兩張 rank 1 矩陣加回 A","第一項的能量為 6，第二項為 1；逐格相加可恢復 A 的六個元素。","兩個奇異向量外積分量與完整 A。"),
("paired-reordering","換順序與正負號，要整組一起換","左圖是原矩陣；中央同時重排三件組並配對改號，仍恢復 A；右圖只交換奇異值，數值便改變。","完整配對變換與只交換奇異值的結果比較。"),
("full-reduced-compact","三種尺寸，先看保留了幾個方向","完整形式保留左右兩個空間的基底；reduced 保留 min(m,n) 組；compact 再移除零奇異值所對應的組。","不同形狀矩陣的 full、reduced、compact 尺寸。"),
("rank-and-spectrum","非零奇異值數出 rank","零矩陣、冪零矩陣、負對角矩陣和重複奇異值，各自仍能使用同一套 SVD。柱高是奇異值，標題列出秩。","四種特殊矩陣的奇異值與秩。"),
("unused-left-direction","第三個左方向，剛好垂直整個欄空間","UᵀA 的第三列為零。u₃=(1,-1,2)/√6，與 A 的兩欄都垂直；前兩列就是完整的二維座標。","UᵀA 的零列、左零空間方向及 Aᵀu₃。"),
("rank-one-approximation","留下一項，看看六個元素怎麼變","A₁ 的第一列完全保留，後兩列被改寫成同一個方向的倍數。殘差平方和是 1。","A、rank 1 近似與差矩陣。"),
("truncation-energy","總能量 7，留 6，丟 1","r=0、1、2 時，誤差平方依序為 7、1、0；保留能量依序為 0、6、7。","保留方向數與能量、誤差平方的分解。"),
("tied-singular-values","同分的方向，可以選出不同答案","A=2I₂ 的兩個奇異值相同。選不同單位方向形成 rank 1 近似，誤差平方都為 4。","兩個不同 rank 1 最佳近似與相同誤差。"),
("small-grayscale","用 4×4 灰階圖，把每個像素算清楚","這張新製的灰階矩陣只有三個非零奇異值：480、160、80。留三項時，16 個像素全部恢復。","4×4 原圖與 rank 1、2、3 重建。"),
("grayscale-parts","每一項補回一種明暗變化","第一項是整張圖的亮度底色；後兩項各加入一種正負交替的結構。三項相加得到原圖。","合成灰階圖的三個 rank 1 分量。"),
("grayscale-energy","看起來很接近時，誤差還有多少","4×4 範例總能量是 262400。留 1、2、3 項的誤差平方為 32000、6400、0，對應保留能量 36/41、40/41、1。","合成灰階圖各個 rank 的誤差平方與保留比例。"),
("image-reconstruction","逐漸放回圖中的細節","新製 48×64 灰階資料含漸層、區塊、曲線與微小擾動。各張使用相同 0–255 灰階，直接比較不同 r 的重建。","合成灰階資料在多個 rank 下的重建。"),
("image-residual","殘差畫的是每個像素被改動多少","左側保留原圖，中央是 r=8 的重建，右側用有正負號的色階畫 A−A₈。零值表示該像素已恢復。","原始灰階圖、截斷重建與有符號殘差。"),
("image-spectrum","用尾端平方和選 r","左圖是實際奇異值，右圖是各個 r 對應的相對 Frobenius 誤差。把可接受的誤差訂出來，就能讀出需要保留幾項。","合成灰階矩陣的奇異值與相對重建誤差曲線。"),
("factor-storage","存因子時，要付出多少數字","256×256 灰階矩陣有 65536 個元素。每組因子用 256+256+1=513 個數字；r=20 時共 10260 個。","原矩陣元素數與不同 rank 的因子儲存量。"),
("coordinates-and-reconstruction","三維資料，換成兩個座標","每欄是一個資料點。先扣除平均，再用 U₂ᵀ 取出兩個座標；左圖的連線顯示各點重建時捨去的部分。","三維資料與其重建、右側二維 SVD 座標。"),
("center-before-reduction","想看變動方向，先把平均移走","同一組資料可比較原位置與扣除平均後的平方奇異值。平均偏移會影響原始資料的主方向；扣掉平均後，方向描述資料點之間的變動。","資料平均與置中前後的平方奇異值。"),
("pseudoinverse","把非零奇異值倒過來，接回最小平方","這個新算例得到 A⁺=(1/6)[[1,5,2],[-2,2,2]]。b=(1,3,4) 的係數是 (4,2)，投影為 (0,4,2)，殘差為 (1,-1,2)。","偽逆、最小平方係數、重建與殘差。"),
("small-singular-value","小方向取倒數，係數可能變很大","diag(1,10⁻⁶,0) 的第二個方向取倒數後放大 10⁶ 倍。保留它可恢復第二個資料分量；截掉它則把那一部分留在殘差。","保留或截掉小奇異值時的係數與擬合結果。"),
("wide-rank-one","寬矩陣，也能只用一個三件組","[[1,2,3],[2,4,6]] 的秩為 1。compact U、Σ、Vᵀ 的尺寸是 2×1、1×1、1×3。","寬 rank 1 矩陣的精簡因子與重建。")
]
def fmt(x):
    x=float(x)
    if x!=0 and (abs(x)<1e-6 or abs(x)>=1e5):return f"{x:.3g}"
    f=Fraction(x).limit_denominator(1000)
    if abs(float(f)-x)<1e-10 and abs(f.numerator)<10000:return str(f)
    return f"{x:.4g}"
def table(ax,M,title,size=12):
    M=np.atleast_2d(M);ax.axis("off");ax.set_title(title,pad=12)
    if not M.size:ax.text(.5,.5,f"shape={M.shape}",ha="center",va="center");return
    t=ax.table(cellText=[[fmt(v) for v in row] for row in M],loc="center",cellLoc="center")
    t.auto_set_font_size(False);t.set_fontsize(size);t.scale(1,1.8)
    for cell in t.get_celld().values():cell.set_edgecolor("#d6dee5")
def clean(ax):
    ax.spines[["top","right"]].set_visible(False);ax.grid(alpha=.16);ax.set_axisbelow(True)
def bars(ax,values,labels,title,color=B):
    values=np.asarray(values).ravel();bb=ax.bar(np.arange(len(values)),values,color=color)
    hi=max(float(np.max(values)),1);lo=min(float(np.min(values)),0);span=max(hi-lo,1)
    ax.set_ylim(lo-.12*span,hi+.24*span);ax.set_xticks(np.arange(len(values)),labels);ax.set_title(title);clean(ax)
    for b,v in zip(bb,values):ax.text(b.get_x()+b.get_width()/2,v+.03*span,fmt(v),ha="center",fontsize=10)
def gray(ax,M,title,labels=False):
    ax.imshow(M,cmap="gray",vmin=0,vmax=255,interpolation="nearest");ax.set_title(title);ax.set_xticks([]);ax.set_yticks([])
    if labels:
        for (i,j),v in np.ndenumerate(M):ax.text(j,i,fmt(v),ha="center",va="center",color="black" if v>128 else "white",fontsize=12)
def draw_one(number,data):
    slug,title,caption,alt=META[number-1]
    a=lambda prefix,key:np.asarray(data[prefix+"_"+key],dtype=float)
    if number==1:
        fig,axs=plt.subplots(1,3,figsize=(11.5,4.7),layout="constrained")
        for ax,key,label in zip(axs,["U","Sigma","Vh"],["U","Σ","Vᵀ"]):table(ax,a("main",key),label)
    elif number==2:
        fig,axs=plt.subplots(1,4,figsize=(13,4.4));fig.subplots_adjust(top=.78,bottom=.17,wspace=.3)
        keys=["circle","rotated","stretched","output"];names=["輸入圓周","經過 Vᵀ","再經過 Σ","最後經過 U"]
        lim=max(1,float(a("geometry","s").max()))*1.18
        for ax,key,label in zip(axs,keys,names):
            X=a("geometry",key);ax.plot(*X,color=B,lw=2);ax.scatter(*X[:,0],color=O,s=35,zorder=4)
            ax.set(xlim=(-lim,lim),ylim=(-lim,lim),aspect="equal");ax.set_title(label);clean(ax)
        fig.text(.5,.035,"橘點一路標記同一個輸入點；四張圖使用相同座標範圍。",ha="center",fontsize=11)
    elif number==3:
        fig,axs=plt.subplots(1,3,figsize=(11.7,4.7),layout="constrained")
        table(axs[0],a("main","A"),"A");table(axs[1],a("main","Gram"),"AᵀA")
        bars(axs[2],a("main","s").ravel()**2,["λ₁","λ₂"],"平方奇異值",[B,O])
    elif number==4:
        fig,axs=plt.subplots(1,2,figsize=(9.4,4.7),layout="constrained")
        A=a("main","A");U=a("main","U");s=a("main","s").ravel();V=a("main","V")
        table(axs[0],A@V,"Av₁、Av₂");table(axs[1],U[:,:len(s)]*s,"σ₁u₁、σ₂u₂")
    elif number in [5,10]:
        fig,axs=plt.subplots(1,3,figsize=(11.5,4.7),layout="constrained")
        keys,names=(["part_1","part_2","A"],["σ₁u₁v₁ᵀ","σ₂u₂v₂ᵀ","兩項相加"]) if number==5 else (["A","Ar","residual"],["A","Aᵣ","A - Aᵣ"])
        for ax,key,label in zip(axs,keys,names):table(ax,a("main",key),label)
    elif number==6:
        fig,axs=plt.subplots(1,3,figsize=(11.5,4.7),layout="constrained")
        for ax,key,label in zip(axs,["A","reconstructed","sigma_only_changed"],["原矩陣","整組重排並改號","只交換 σ"]):table(ax,a("triplets",key),label)
    elif number==7:
        fig,ax=plt.subplots(figsize=(12,4.8),layout="constrained");ax.axis("off")
        text=[]
        for pre,lab in [("main","3×2，rank 2"),("rankone","2×3，rank 1"),("zero","3×2，rank 0")]:
            m,n=a(pre,"A").shape;p=min(m,n);k=int(a(pre,"rank").ravel()[0])
            text.append([f"{m}×{n}，rank {k}",f"{m}×{m} / {m}×{n} / {n}×{n}",f"{m}×{p} / {p}×{p} / {p}×{n}",f"{m}×{k} / {k}×{k} / {k}×{n}"])
        t=ax.table(cellText=text,colLabels=["A","full：U / Σ / Vᵀ","reduced","compact"],loc="center",cellLoc="center",colWidths=[.2,.3,.25,.25]);t.auto_set_font_size(False);t.set_fontsize(12);t.scale(1,2.1)
        for (r,c),cell in t.get_celld().items():cell.set_edgecolor("#d6dee5");cell.set_facecolor("#eaf0f5" if r==0 else "white")
    elif number==8:
        fig,axs=plt.subplots(2,2,figsize=(10,7),layout="constrained")
        for ax,pre,label in zip(axs.ravel(),["zero","nilpotent","negative","repeated"],["零矩陣","[[0,1],[0,0]]","diag(-3,2)","2I₂"]):
            s=a(pre,"s").ravel();bars(ax,s,[f"σ{i+1}" for i in range(len(s))],label+f"：rank {int(a(pre,'rank').ravel()[0])}",[B,O][:len(s)])
    elif number==9:
        fig,axs=plt.subplots(1,3,figsize=(11,4.8),layout="constrained");A=a("main","A");U=a("main","U")
        table(axs[0],U.T@A,"UᵀA");table(axs[1],U[:,-1:].copy(),"u₃");table(axs[2],A.T@U[:,-1:],"Aᵀu₃")
    elif number==11:
        fig,ax=plt.subplots(figsize=(9,5),layout="constrained");e=a("main","errors2").ravel();total=float(a("main","energy").ravel()[0]);kept=total-e;x=np.arange(len(e))
        ax.bar(x,kept,label="保留能量",color=B);ax.bar(x,e,bottom=kept,label="誤差平方",color=O)
        for i,(k,z) in enumerate(zip(kept,e)):
            if k>0:ax.text(i,k/2,fmt(k),ha="center",va="center",color="white")
            if z>0:ax.text(i,k+z/2,fmt(z),ha="center",va="center")
        ax.set_xticks(x,[f"r={i}" for i in x]);ax.set_ylim(0,max(total,1)*1.22);ax.set_ylabel("平方和");ax.legend(loc="upper center",ncol=2,frameon=False);clean(ax)
    elif number==12:
        fig,axs=plt.subplots(1,3,figsize=(11.4,4.8),layout="constrained")
        table(axs[0],a("repeated","Ar"),"沿第一個座標方向");table(axs[1],a("repeat_rot","B"),"沿旋轉後的方向")
        bars(axs[2],[a("repeated","error2").ravel()[0],a("repeat_rot","error2").ravel()[0]],["第一種","第二種"],"誤差平方",[B,G])
    elif number==13:
        fig,axs=plt.subplots(1,4,figsize=(12,3.8),layout="constrained")
        for ax,key,lab in zip(axs,["A","rank_1","rank_2","rank_3"],["原圖","r=1","r=2","r=3"]):gray(ax,a("image",key),lab,True)
    elif number==14:
        fig,axs=plt.subplots(1,3,figsize=(10.5,4),layout="constrained")
        limit=max(1e-14,max(float(np.max(np.abs(a("image","part_"+str(i))))) for i in [1,2,3]))
        for ax,i in zip(axs,[1,2,3]):
            M=a("image","part_"+str(i));ax.imshow(M,cmap="RdBu_r",vmin=-limit,vmax=limit);ax.set_title(f"第 {i} 個分量");ax.set_xticks([]);ax.set_yticks([])
            for (r,c),v in np.ndenumerate(M):ax.text(c,r,fmt(v),ha="center",va="center",color="white" if abs(v)>.7*limit else "black")
    elif number==15:
        fig,axs=plt.subplots(1,2,figsize=(10.5,4.8),layout="constrained");err=a("image","errors2").ravel();total=a("image","energy").ravel()[0];x=np.arange(len(err))
        bars(axs[0],err,[str(i) for i in x],"誤差平方",O);bars(axs[1],1-err/total,[str(i) for i in x],"保留能量比例",B)
        for ax in axs:ax.set_xlabel("保留 r 項")
    elif number==16:
        fig,axs=plt.subplots(2,3,figsize=(11,7),layout="constrained");p=min(a("bigimage","A").shape);ranks=[0,1,min(4,p),min(8,p),min(16,p),p]
        for ax,r in zip(axs.ravel(),ranks):gray(ax,a("bigimage","rank_"+str(r)),f"r={r}")
    elif number==17:
        fig,axs=plt.subplots(1,3,figsize=(12,4.5),layout="constrained")
        gray(axs[0],a("bigimage","A"),"原始資料");gray(axs[1],a("bigimage","Ar"),"截斷重建")
        E=a("bigimage","residual");limit=max(float(np.max(np.abs(E))),1e-14);im=axs[2].imshow(E,cmap="RdBu_r",vmin=-limit,vmax=limit);axs[2].set_title("殘差 A - Aᵣ");axs[2].set_xticks([]);axs[2].set_yticks([]);fig.colorbar(im,ax=axs[2],shrink=.65,label="像素值差")
    elif number==18:
        fig,axs=plt.subplots(1,2,figsize=(11,5),layout="constrained");s=a("bigimage","s").ravel();err=a("bigimage","relative_errors").ravel();positive=s>0
        axs[0].semilogy(np.arange(1,len(s)+1)[positive],s[positive],"o-",color=B,markersize=3);axs[0].set(xlabel="奇異值序號",ylabel="σ",title="奇異值")
        axs[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value,position:format(value,"g")))
        axs[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axs[1].plot(np.arange(len(err)),err,color=O);axs[1].set(xlabel="保留 r 項",ylabel="相對誤差",title="||A-Aᵣ||F / ||A||F",ylim=(0,1.03))
        for ax in axs:clean(ax)
    elif number==19:
        fig,ax=plt.subplots(figsize=(10,5),layout="constrained");r=a("storage","ranks").ravel();counts=a("storage","counts").ravel();original=a("storage","original").ravel()[0]
        positions=np.arange(len(r));ax.bar(positions,counts,color=B,label="因子元素數");ax.axhline(original,color=O,ls="--",label="原矩陣元素數");ax.set(xlabel="保留 r 項",ylabel="儲存的數字個數");ax.set_xticks(positions,[fmt(x) for x in r]);ax.legend(frameon=False);clean(ax)
        for x,y in zip(positions,counts):ax.annotate(fmt(y),(x,y),xytext=(0,7),textcoords="offset points",ha="center",fontsize=10)
        ax.margins(y=.15)
    elif number==20:
        fig=plt.figure(figsize=(12,6));left=fig.add_subplot(121,projection="3d");right=fig.add_subplot(122);D=a("cloud_centered","data_original");F=a("cloud_centered","reconstruction");Z=a("cloud_centered","coordinates")
        if D.shape[0]!=3 or Z.shape[0]!=2:raise ValueError("This view uses a 3-by-n dataset and r=2.")
        left.scatter(*D,c=np.arange(D.shape[1]),cmap="viridis",s=35);left.scatter(*F,marker="x",color=R,s=35)
        for i in range(D.shape[1]):left.plot(*np.c_[D[:,i],F[:,i]],color=GRAY,lw=1)
        left.set(xlabel="x₁",ylabel="x₂",zlabel="x₃",title="原資料點與重建");left.view_init(22,-55);left.set_box_aspect((1,1,1))
        right.scatter(*Z,c=np.arange(D.shape[1]),cmap="viridis",s=40)
        for i in range(Z.shape[1]):right.annotate(str(i+1),Z[:,i],xytext=(4,4),textcoords="offset points",fontsize=9)
        right.set(xlabel="z₁",ylabel="z₂",title="兩個新座標");clean(right);fig.subplots_adjust(top=.82,bottom=.17,wspace=.25)
        fig.legend(handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=G,label="原始資料點"),Line2D([0],[0],marker="x",color=R,ls="",label="重建後位置")],loc="lower center",ncol=2,frameon=False)
    elif number==21:
        fig,axs=plt.subplots(1,2,figsize=(10.5,4.8),layout="constrained")
        table(axs[0],a("cloud_centered","mean"),"各分量的資料平均")
        for pre,lab,col in [("cloud_raw","原始位置",O),("cloud_centered","扣除平均",B)]:
            s=a(pre,"s").ravel();axs[1].semilogy(np.arange(1,len(s)+1),s*s,"o-",label=lab,color=col)
        axs[1].set(xlabel="方向序號",ylabel="σ²",title="各方向的平方能量");axs[1].legend(frameon=False);clean(axs[1])
        axs[1].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value,position:format(value,"g")))
        axs[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    elif number==22:
        fig,axs=plt.subplots(1,2,figsize=(11,4.8),layout="constrained");table(axs[0],a("ls","effective_pseudoinverse"),"A⁺")
        table(axs[1],np.c_[a("ls","b"),a("ls","fitted"),a("ls","fit_residual")],"b / AA⁺b / 殘差")
        axs[0].text(.5,.08,"最小平方係數 x = "+", ".join(fmt(x) for x in a("ls","x").ravel()),transform=axs[0].transAxes,ha="center")
    elif number==23:
        fig,axs=plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
        for ax,pre,label in zip(axs,["ill_full","ill_truncated"],["依數值門檻計算","限制保留項數後"]):
            table(ax,np.c_[a(pre,"x"),a(pre,"fitted"),a(pre,"fit_residual")],label+"\nx / 擬合 / 殘差")
    elif number==24:
        fig,axs=plt.subplots(1,4,figsize=(12.5,4.8),layout="constrained")
        for ax,key,label in zip(axs,["compact_U","compact_Sigma","compact_Vh","reconstructed"],["Uₖ","Σₖ","Vₖᵀ","重建的 A"]):table(ax,a("rankone",key),label,size=11)
    else:raise ValueError(number)
    fig.suptitle(title,fontsize=17,y=.99 if number in [2,20] else None)
    return fig

def render(data_path,figure_dir):
    data=dict(np.load(data_path));figure_dir=Path(figure_dir);figure_dir.mkdir(parents=True,exist_ok=True);manifest=[]
    for number,(slug,title,caption,alt) in enumerate(META,1):
        fig=draw_one(number,data);buffer=io.BytesIO();fig.savefig(buffer,format="png",dpi=125,bbox_inches="tight");plt.close(fig);buffer.seek(0)
        path=figure_dir/f"{number:02}-{slug}.webp"
        with Image.open(buffer) as im:w,h=im.size;im.convert("RGB").save(path,"WEBP",quality=92)
        manifest.append({"index":number,"slug":slug,"title":title,"path":path.as_posix(),"caption":caption,"alt":alt,"width":w,"height":h,"kind":"computed"})
    (figure_dir/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--data",default="experiments/output/singular-value-decomposition-2016/main/arrays.npz");parser.add_argument("--figures",default="assets/figures/singular-value-decomposition-2016")
    args=parser.parse_args();manifest=render(args.data,args.figures);print(json.dumps({"figures":len(manifest),"manifest":str(Path(args.figures)/"manifest.json")}))
