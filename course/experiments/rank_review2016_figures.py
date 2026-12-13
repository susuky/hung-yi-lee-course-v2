"""Figures from fixed rank-review calculations; this file does not rerun experiments."""
from pathlib import Path
from fractions import Fraction
import argparse,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
from matplotlib.font_manager import FontProperties

FONT=FontProperties(fname=r"C:\Windows\Fonts\msjh.ttc")
plt.rcParams.update({"font.family":[FONT.get_name(),"DejaVu Sans"],"font.size":12,"axes.titlesize":15,
                     "axes.labelsize":12,"axes.unicode_minus":False,"mathtext.fontset":"dejavusans",
                     "figure.facecolor":"white","savefig.facecolor":"white"})
BLUE="#2867b2";ORANGE="#d77019";GREEN="#18765c";RED="#b83842";GREY="#718096";PURPLE="#7853aa"
def fmt(x):
    v=float(x)
    if abs(v-round(v))<1e-10:return str(int(round(v)))
    q=Fraction(v).limit_denominator(1000)
    return str(q) if abs(float(q)-v)<1e-12 else f"{v:.3g}"
def mat(ax,a,title="",highlights=()):
    a=np.asarray(a);m,n=a.shape
    ax.imshow(np.zeros_like(a),cmap=ListedColormap(["#f3f7fc"]),vmin=0,vmax=1,aspect="auto")
    for i in range(m):
        for j in range(n):ax.text(j,i,fmt(a[i,j]),ha="center",va="center",fontsize=16,color="#15283c")
    for i,j in highlights:ax.add_patch(Rectangle((j-.46,i-.46),.92,.92,fill=False,edgecolor=ORANGE,lw=2.5))
    ax.set_xticks(range(n),[str(i+1) for i in range(n)]);ax.set_yticks(range(m),[str(i+1) for i in range(m)])
    ax.tick_params(top=True,labeltop=True,bottom=False,labelbottom=False,length=0,pad=6)
    ax.set_xticks(np.arange(-.5,n,1),minor=True);ax.set_yticks(np.arange(-.5,m,1),minor=True)
    ax.grid(which="minor",color="white",lw=2);ax.tick_params(which="minor",bottom=False,left=False)
    for s in ax.spines.values():s.set_visible(False)
    ax.set_title(title,pad=30)
def clean(ax,equal=False):
    ax.spines[["top","right"]].set_visible(False);ax.grid(alpha=.2)
    if equal:
        ax.axhline(0,color="#aeb9c4",lw=.8);ax.axvline(0,color="#aeb9c4",lw=.8);ax.set_aspect("equal")
def vec(ax,v,color,label,offset=(5,7),start=(0,0),lw=2.3):
    v=np.asarray(v,dtype=float).ravel();s=np.asarray(start,dtype=float)
    ax.annotate("",xy=s+v,xytext=s,arrowprops=dict(arrowstyle="->",color=color,lw=lw))
    ax.scatter(*(s+v),s=35,color=color,zorder=5)
    ax.annotate(label,s+v,xytext=offset,textcoords="offset points",color=color,fontsize=12)
def table(ax,rows,cols,title=""):
    ax.axis("off");tab=ax.table(cellText=rows,colLabels=cols,cellLoc="center",loc="center")
    tab.auto_set_font_size(False);tab.set_fontsize(12);tab.scale(1,1.75)
    for (i,j),cell in tab.get_celld().items():
        cell.set_edgecolor("white")
        if i==0:cell.set_facecolor("#dbe8f5");cell.set_text_props(weight="bold")
        else:cell.set_facecolor("#f2f6fa" if i%2 else "#e9f0f6")
    ax.set_title(title,pad=12)

def make_all(source,outdir):
    source=Path(source);out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    r=json.loads((source/"results.json").read_text(encoding="utf-8"));z=np.load(source/"arrays.npz")
    manifest=[]
    def save(fig,key,alt,caption):
        p=out/(key+".png")
        for axis in fig.axes:
            if axis.get_yscale()=="log":
                for tick in axis.get_yticklabels(which="both"):tick.set_fontfamily("DejaVu Sans")
        fig.savefig(p,dpi=140,bbox_inches="tight")
        from PIL import Image
        w,h=Image.open(p).size
        manifest.append({"key":key,"path":p.resolve().relative_to(Path.cwd()).as_posix(),"width":w,"height":h,
                         "alt":alt,"caption":caption,"source":source.resolve().relative_to(Path.cwd()).as_posix()})
        plt.close(fig)

    fig,axs=plt.subplots(1,3,figsize=(12.6,4.1),gridspec_kw={"width_ratios":[1.2,1.2,1]},constrained_layout=True)
    mat(axs[0],z["reduction_A"],"A：三列都非零");mat(axs[1],z["reduction_A_rref"],"RREF：兩個主元")
    axs[2].bar(["原矩陣\n非零列數","秩","RREF\n非零列數"],[3,2,2],color=[GREY,BLUE,GREEN])
    axs[2].set_ylim(0,3.5);axs[2].set_yticks(range(4))
    for i,v in enumerate([3,2,2]):axs[2].text(i,v+.06,str(v),ha="center")
    axs[2].set_title("在階梯形中數主元");clean(axs[2])
    save(fig,"01-nonzero-rows-and-rank","左側原矩陣有三個非零列，中間RREF有兩個主元，右側長條比較三種計數。",
         "第二列等於第一列的兩倍，三個非零列只提供兩個獨立方向。化成 RREF 後，非零列數與秩同為 2。")

    fig,axs=plt.subplots(1,3,figsize=(10.8,3.5),constrained_layout=True)
    for ax,key,title in zip(axs,["full_minimum_but_zero_A","full_minimum_but_zero_B","full_minimum_but_zero_AB"],
                            ["A：1×2，秩 1","B：2×1，秩 1","AB：1×1，秩 0"]):mat(ax,z[key],title)
    save(fig,"02-full-rank-zero-product","三個矩陣依序為一列的(1,0)、一欄的(0,1)與零，標出各自尺寸與秩。",
         "B 把輸入送到第二座標軸；A 讀取第一座標，因此整個乘積輸出零。A、B 都已達到各自尺寸容許的最大秩。")

    ops=[e for e in r["row_operations"] if e["source"]=="reduction_A"]
    fig,axs=plt.subplots(2,3,figsize=(12.5,7.2),constrained_layout=True)
    mat(axs.flat[0],z["reduction_A"],"起點 A")
    op_names=[r"$R_2\leftarrow R_2-2R_1$",r"$R_3\leftarrow R_3-R_1$",r"$R_2\leftrightarrow R_3$",r"$R_1\leftarrow R_1-R_2$"]
    for ax,e,title in zip(list(axs.flat)[1:],ops,op_names):mat(ax,z[e["stem"]+"_state"],title)
    mat(axs.flat[5],z["reduction_A_P"],"累積列運算 P")
    save(fig,"03-reduction-path","六格依序列出A、四次列運算的矩陣與累積矩陣P，主元最後位於第一與第三欄。",
         "四次可逆列運算把 A 化成 R。把這四次運算同樣施於單位矩陣，就得到滿足 PA=R 的 P。")

    fig,axs=plt.subplots(1,4,figsize=(13.6,3.8),constrained_layout=True)
    for ax,key,title in zip(axs,["reduction_B","reduction_AB","reduction_PAB","reduction_RB"],["B","AB","P(AB)","RB"]):mat(ax,z[key],title)
    save(fig,"04-same-reduction-on-product","B、AB、P(AB)與RB四個矩陣並排，後兩者逐格相同且只有第二列非零。",
         "左乘同一個 P，可以把 AB 的秩問題轉成 RB。R 原本有兩個非零列，乘上這個 B 之後只留下其中一個方向。")

    fig=plt.figure(figsize=(12,5.2),constrained_layout=True)
    for j,key,title in [(1,"reduction_B_grid","B 的像空間：平面"),(2,"reduction_AB_grid","AB 的像空間：直線")]:
        ax=fig.add_subplot(1,2,j,projection="3d");pts=z[key]
        ax.scatter(*pts,c=z["latent_grid"][1],cmap="viridis",s=25)
        ax.set_xlabel("x");ax.set_ylabel("y");ax.set_zlabel("z");ax.set_title(title);ax.view_init(22,-56)
        if j==1:
            v=z["reduction_B"][:,0];tt=np.linspace(-2,2,20);line=v[:,None]*tt
            ax.plot(*line,color=RED,lw=2.5,label="被 A 送到零的方向");ax.legend(loc="upper left",bbox_to_anchor=(.02,.97),fontsize=10)
        else:
            v=z["reduction_AB"][:,1];line=v[:,None]*np.linspace(-2,2,20);ax.plot(*line,color=GREEN,lw=2.5)
    save(fig,"05-two-directions-become-one","左圖二十五個B輸出落在平面，紅線是與ker(A)重合的方向；右圖AB輸出集中在直線。",
         "B 的兩個欄向量為 (2,-1,0) 與 (0,0,1)。第一個被 A 消去，第二個變成 (1,2,2)，所以秩從 2 降為 1。")

    fig,axs=plt.subplots(2,2,figsize=(10.8,7.8),constrained_layout=True)
    for ax,key,title in zip(axs.flat,["B_full_row_B","B_full_row_right_inverse","B_full_row_BR","B_full_row_ABR"],
                            ["B：滿 row rank 3","右逆 C","BC = I₃","(AB)C = A"]):mat(ax,z[key],title)
    save(fig,"06-full-row-equality","四個表格顯示3×4的B、4×3的右逆C、BC單位矩陣與(AB)C還原的A。",
         "B 的像空間是整個 R³。右逆 C 讓每個中間向量都有一個原輸入；A 能產生的方向都能由 AB 產生。")

    fig,axs=plt.subplots(2,2,figsize=(10.8,7.8),constrained_layout=True)
    for ax,key,title in zip(axs.flat,["A_full_column_A","A_full_column_left_inverse","A_full_column_LA","A_full_column_LAB"],
                            ["A：滿 column rank 3","左逆 L","LA = I₃","L(AB) = B"]):mat(ax,z[key],title)
    save(fig,"07-full-column-equality","四個表格顯示4×3的A、3×4的左逆L、LA單位矩陣與L(AB)還原的B。",
         "A 在三維輸入上是一對一映射。用左逆可以回到 B 的輸出，因此 B 原有的獨立方向完整保留。")

    cases=r["product_cases"]
    labels=["列消去例","兩個滿秩卻歸零","矩形非零乘積","B 滿 row rank","A 滿 column rank",
            "兩者秩不足但保留","N²=0","兩方向都保留","正好落入核"]
    fig,ax=plt.subplots(figsize=(11.2,6.2),constrained_layout=True)
    kept=np.array([x["rank_AB"] for x in cases]);lost=np.array([x["intersection_dimension"] for x in cases]);yy=np.arange(len(cases))
    ax.barh(yy,kept,color=GREEN,label="留下：rank(AB)")
    ax.barh(yy,lost,left=kept,color=RED,alpha=.8,label="消失：交空間維度")
    for i,(a,b) in enumerate(zip(kept,lost)):ax.text(a+b+.08,i,f"rank(B) = {a+b}",va="center",fontsize=11)
    ax.set_yticks(yy,labels);ax.invert_yaxis();ax.set_xlim(0,4.3);ax.set_xticks(range(5));ax.set_xlabel("方向數")
    ax.legend(loc="lower right");clean(ax)
    save(fig,"08-count-the-lost-directions","九個例子的水平堆疊長條，綠色為rank(AB)，紅色為im(B)與ker(A)交空間的維度，總長為rank(B)。",
         "每一列都滿足 rank(B)=rank(AB)+dim(im(B)∩ker(A))。乘積減少多少方向，可以從中間空間直接數出來。")

    fig,ax=plt.subplots(figsize=(8.5,6.3),constrained_layout=True)
    rows=[]
    for ra in range(3):
        for rb in range(3):rows.append([f"({ra},{rb})"]+[r["rank_triples"].get(f"{ra},{rb},{rp}",0) for rp in range(3)])
    table(ax,rows,["rank(A), rank(B)","rank(AB)=0","rank(AB)=1","rank(AB)=2"],"81×81 組整數矩陣的乘積")
    save(fig,"09-all-small-rank-triples","表格依A與B的秩分九列，三欄分別計數乘積秩為0、1、2的矩陣對。",
         "每個矩陣的四個元素取自 -1、0、1，共檢查 6,561 組有序配對。兩個秩 1 矩陣的乘積可能是秩 0，也可能是秩 1。")

    fig,axs=plt.subplots(3,3,figsize=(10.8,9.3),constrained_layout=True)
    names=["disjoint_directions","same_output_line","complete_cancellation"]
    for i,name in enumerate(names):
        for j,(suffix,title) in enumerate([("_A","A"),("_B","B"),("","A+B")]):
            key="sum_"+name+suffix;mat(axs[i,j],z[key],title+("：秩 "+str([2,1,0][i]) if j==2 else "：秩 1"))
    save(fig,"10-sum-can-have-three-ranks","三列各放兩個秩1矩陣及其和，右欄的和依序為秩2、秩1、秩0。",
         "分別提供不同方向、沿同一條線輸出，以及完整相消，會得到三種不同的秩。和的秩上界在第一列取到等號。")

    fig,axs=plt.subplots(1,3,figsize=(11.4,4.1),gridspec_kw={"width_ratios":[2,1,1]},constrained_layout=True)
    for ax,key,title in zip(axs,["sum_disjoint_directions_joined","sum_disjoint_directions_stack","sum_disjoint_directions_block_product"],
                            ["[ A  B ]","[ I ; I ]","A+B"]):mat(ax,z[key],title)
    save(fig,"11-sum-as-a-block-product","橫向拼接的兩個矩陣、垂直疊放的兩個單位矩陣，以及兩者乘積並排。",
         "對同尺寸 A、B，將相加寫成 [A B][I;I]，就能用乘積的秩上界證明 rank(A+B)≤rank(A)+rank(B)。")

    fig=plt.figure(figsize=(12,5.3),constrained_layout=True);ss=np.linspace(-1.5,1.5,11);xx,yy=np.meshgrid(ss,ss)
    for i in [1,2]:
        ax=fig.add_subplot(1,2,i,projection="3d")
        ax.plot_surface(xx,xx,yy,color=BLUE,alpha=.22,linewidth=0)
        if i==1:
            ax.plot(ss,ss,np.zeros_like(ss),color=RED,lw=3);ax.set_title("一條線包含在平面中：1 ≤ 2")
        else:
            ax.plot_surface(xx,yy,np.zeros_like(xx),color=ORANGE,alpha=.27,linewidth=0);ax.set_title("兩個平面維度相同，位置不同")
        ax.set_xlabel("x");ax.set_ylabel("y");ax.set_zlabel("z");ax.view_init(23,-50)
    save(fig,"12-containment-and-equal-dimension","左圖紅色直線位於藍色x=y平面；右圖藍色平面與橘色z=0平面相交但不相同。",
         "V⊆W 時，維度只能增加或保持。兩個二維平面若只共享一條線，合起來的張成空間可以是三維。")

    fig,axs=plt.subplots(1,2,figsize=(11.2,4.6),constrained_layout=True)
    for ax,key,title in zip(axs,["dependent_inputs","dependent_outputs"],["輸入：第三欄等於前兩欄相加","輸出：同一個關係保留下來"]):
        a=z[key]
        for j in [2,1,0]:vec(ax,a[:,j],[BLUE,ORANGE,GREEN][j],(f"v{j+1}" if key=="dependent_inputs" else f"T(v{j+1})"),[(6,7),(6,-22),(6,7)][j])
        ax.set_xlim(-.3,3.5);ax.set_ylim(-.5,1.6);clean(ax,True);ax.set_title(title)
    save(fig,"13-linear-maps-preserve-relations","左圖三向量為(1,0)、(0,1)、(1,1)，右圖經線性映射後為(1,0)、(2,0)、(3,0)。",
         "輸入滿足 -v₁-v₂+v₃=0；線性映射後仍由同一組係數得到零。若映射把新方向消去，還可能多出其他相依關係。")

    fig,axs=plt.subplots(1,2,figsize=(11.5,4.4),constrained_layout=True)
    table(axs[0],[["{(2,-1)}","cu=0 → c=0","獨立"],["{(0,0)}","任意 c 都給零","相依"]],
          ["單一向量","係數判斷","結論"],"由定義判斷單向量")
    rows=[]
    for e in r["minimal_reduction"]:rows.append([e["candidate"]+1,"刪除" if e["removed"] else "保留",", ".join(str(v+1) for v in e["remaining"])])
    table(axs[1],rows,["檢查欄","處理","留下的欄"],"刪去冗餘生成向量")
    save(fig,"14-singletons-and-minimal-spanning","左表用cu=0區分單一零向量與非零向量，右表記錄從四個生成向量刪成兩個基底向量的過程。",
         "非零單向量獨立，零單向量相依。刪減例先移除第四欄，再移除第三欄；第一、二欄再刪任一個就會改變 span。")

    fig,axs=plt.subplots(2,2,figsize=(10.8,7.7),constrained_layout=True)
    for ax,key,title in zip(axs.flat,["det_B","det_product1","det_product2","det_product3"],
                            ["B：det=5","交換兩列：det=−5","第二列乘 −2：det=10","第三列加第一列的三倍：det=10"]):mat(ax,z[key],title)
    save(fig,"15-elementary-determinant-factors","四張三階矩陣依序顯示原矩陣、交換列、縮放列、加上另一列後的行列式。",
         "每一步的倍率依序是 -1、-2、1。這三類列運算先給出 det(EM)=det(E)det(M)，再用來組合一般可逆矩陣。")

    fig,axs=plt.subplots(1,3,figsize=(11.8,4),constrained_layout=True)
    for ax,key,title in zip(axs,["det_A","det_B","det_AB"],["A=E₃E₂E₁：det=2","B：det=5","AB：det=10"]):mat(ax,z[key],title)
    save(fig,"16-determinant-of-a-product","A、B與AB的三個三階矩陣並排，行列式分別為2、5、10。",
         "將左邊的列運算矩陣按相同順序作用在 B 上，行列式倍率相乘，得到 2×5=10。")

    perm=[3,0,1,2];inv=[perm.index(j) for j in range(4)]
    fig,axs=plt.subplots(1,2,figsize=(11,4.9),constrained_layout=True)
    mat(axs[0],z["transpose_matrix"],"A：欄順序 (4,1,2,3)",list(enumerate(perm)))
    mat(axs[1],z["transpose_matrix_T"],"Aᵀ：欄順序 (2,3,4,1)",list(enumerate(inv)))
    save(fig,"17-transpose-permutation-pair","兩個四階矩陣分別為A及A轉置，橘框標出一組排列與其逆排列選中的四個元素。",
         "左邊選 a₁₄a₂₁a₃₂a₄₃，右邊只是把同四個因子換個次序。兩個排列都是奇排列，因此配對後的帶符號項同為 3。")

    fig,ax=plt.subplots(figsize=(12.5,4.6),constrained_layout=True)
    terms=z["transpose_terms"];other=z["transpose_matched_terms"];idx=np.arange(1,len(terms)+1)
    ax.bar(idx,terms,color=np.where(terms>=0,BLUE,ORANGE),alpha=.75,label="A 的帶符號項")
    ax.scatter(idx,other,color=RED,marker="x",s=45,label="Aᵀ 的配對項",zorder=5)
    ax.set_xticks(idx);ax.set_xlabel("排列編號（字典序）");ax.set_ylabel("帶符號項");ax.set_title("24 項逐一相同；兩邊總和都是 −30")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.23),ncol=2);clean(ax)
    save(fig,"18-all-transpose-terms","二十四個帶符號排列項畫成正負長條，轉置配對項的紅叉逐一落在相同高度。",
         "逆排列配對同時保留元素乘積與奇偶性。全部 24 項相加，det(A)=det(Aᵀ)=-30。")

    fig,axs=plt.subplots(1,2,figsize=(11.2,5.1),constrained_layout=True)
    rr=z["rotation_R"]
    for j in [0,1]:
        vec(axs[0],np.eye(2)[:,j],GREY,f"e{j+1}",[(7,-20),(-25,8)][j])
        vec(axs[0],rr[:,j],[BLUE,ORANGE][j],f"Re{j+1}",[(6,9),(-40,-16)][j])
    axs[0].set_xlim(-1.4,1.4);axs[0].set_ylim(-.4,1.5);axs[0].set_title("矩陣的兩欄就是基底的去向")
    vec(axs[1],z["rotation_target"],GREY,"v=(1,2)",(7,-10));vec(axs[1],z["rotation_R_target"],BLUE,"Rv=(-1,2)",(-80,8))
    axs[1].set_xlim(-2.7,2.7);axs[1].set_ylim(-.5,3);axs[1].set_title("長度平方：5 → 5")
    for ax in axs:clean(ax,True)
    save(fig,"19-rotation-columns","左圖標出標準基底及旋轉後兩欄(3/5,4/5)、(-4/5,3/5)，右圖顯示(1,2)旋轉到(-1,2)。",
         "兩欄分別是第一、第二個基底向量的輸出。這個旋轉的 cosθ=3/5、sinθ=4/5，向量長度保持。")

    fig,axs=plt.subplots(1,2,figsize=(11.7,5),constrained_layout=True)
    v=z["rotation_target"];R=z["rotation_R"];S=z["rotation_S"]
    for ax,first,second,title in [(axs[0],S,R,"先 S，再 R"),(axs[1],R,S,"先 R，再 S")]:
        vec(ax,v,GREY,"v",(6,6));vec(ax,first@v,ORANGE,"中途",(-38,7));vec(ax,second@first@v,BLUE,"終點",(-25,-22))
        ax.set_xlim(-3,2);ax.set_ylim(-1,3);ax.set_title(title);clean(ax,True)
    save(fig,"20-plane-rotations-commute","兩張平面向量圖分別先S再R、先R再S，中途向量不同但藍色終點相同。",
         "兩個平面旋轉相加的是同一平面中的角度。乘積兩欄由 cos=-33/65、sin=56/65 組成；兩種順序都把 (1,2) 送到 (-29/13,-2/13)。")

    fig,axs=plt.subplots(1,2,figsize=(11.6,4.8),constrained_layout=True)
    for ax,rot,title in [(axs[0],z["rotation_R"],"PRP = (3/5)P：留下 1 個方向"),(axs[1],z["rotation_J"],"PJP = 0：方向正好被消去")]:
        a=np.array([1.,0.]);b=rot@a;c=z["projection_P"]@b
        for vv,col,label,off in [(a,GREY,"第一次投影",(4,-22)),(b,ORANGE,"旋轉後",(4,8)),(c,BLUE,"最後投影",(-64,-22))]:vec(ax,vv,col,label,off)
        ax.plot([b[0],c[0]],[b[1],c[1]],color=GREY,ls="--")
        ax.set_xlim(-.5,1.7);ax.set_ylim(-.5,1.5);ax.set_title(title);clean(ax,True)
    save(fig,"21-rotate-between-projections","左圖先投影到(1,0)、再旋轉到(3/5,4/5)、最後投影到(3/5,0)；右圖90度旋轉後最後投影回零。",
         "同樣都是兩次 rank 1 投影，中間旋轉的方向決定最後保留多少。精確 90° 時，前一步的像空間整條落入下一步的核。")

    fig,axs=plt.subplots(1,2,figsize=(11.6,5),constrained_layout=True)
    v=z["rotation_target"];D=z["scale_D"];R=z["rotation_R"]
    for ax,first,second,title in [(axs[0],R,D,"先旋轉，再把 x 放大兩倍"),(axs[1],D,R,"先把 x 放大兩倍，再旋轉")]:
        vec(ax,v,GREY,"v",(6,-22));vec(ax,first@v,ORANGE,"中途",(6,8));vec(ax,second@first@v,BLUE,"終點",(-50,8))
        ax.set_xlim(-3.4,3);ax.set_ylim(-.5,3.8);ax.set_title(title);clean(ax,True)
    save(fig,"22-order-with-scaling","左右兩圖分別交換旋轉與不等向縮放的順序，終點為(-2,2)及(-2/5,14/5)。",
         "平面旋轉彼此可交換；換成只放大 x 軸的 D，DR 與 RD 給出不同的向量。兩個乘積的秩同為 2、行列式同為 2。")

    fig,axs=plt.subplots(1,2,figsize=(12.2,4.9),constrained_layout=True)
    data=z["near_rank_table"];axs[0].semilogy(data[:,0],data[:,4],"o-",color=BLUE,label="第二個奇異值")
    axs[0].axhline(data[0,5],color=RED,ls="--",label="本次 NumPy 預設門檻")
    axs[0].set_xlabel("q，"+r"$\epsilon=2^{-q}$");axs[0].set_ylabel("大小");axs[0].legend(loc="lower left");clean(axs[0])
    rows=[[d["q"],2,d["numpy_rank_AB"]] for d in r["near_kernel"] if d["q"]>=49]
    table(axs[1],rows,["q","精確秩","預設數值秩"],"同一份已儲存矩陣，採用不同判斷")
    save(fig,"23-near-kernel-and-numerical-rank","左圖第二個奇異值2的負q次方穿過固定SVD門檻，右表列出q49到60的精確秩2及預設數值秩。",
         "這份三階矩陣的門檻是 3εmach≈6.66×10⁻¹⁶。q=50 時第二方向高於門檻；q=51 起低於門檻而被數值秩省略。每個有限 q 的精確秩都是 2。")

    fig,ax=plt.subplots(figsize=(11.4,7.2),constrained_layout=True);rows=[]
    for i,d in enumerate(r["fresh_cases"],1):
        rows.append([i,f'{d["shape_A"][0]}×{d["shape_A"][1]}',f'{d["shape_B"][0]}×{d["shape_B"][1]}',
                     d["rank_A"],d["rank_B"],d["rank_AB"],d["intersection_dimension"]])
    table(ax,rows,["題","A 尺寸","B 尺寸","rank A","rank B","rank AB","被消去維度"],f"新例題：seed {r['seed']}")
    save(fig,"24-fresh-product-examples","十二組新矩陣列出尺寸、兩個因子的秩、乘積的秩與被消去的維度。",
         "改變種子會換一組整數座標中的矩陣。逐題先判斷乘積秩的上下界，再求中間像空間與核的交集。")

    (out/"manifest.json").write_text(json.dumps({"figures":manifest},ensure_ascii=False,indent=2),encoding="utf-8")
    return {"figures":len(manifest),"manifest":str(out/"manifest.json")}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",default="experiments/output/rank-review-complement-2016/main")
    p.add_argument("--out",default="assets/experiments/rank-review-complement-2016");a=p.parse_args()
    print(json.dumps(make_all(a.source,a.out),ensure_ascii=False))
