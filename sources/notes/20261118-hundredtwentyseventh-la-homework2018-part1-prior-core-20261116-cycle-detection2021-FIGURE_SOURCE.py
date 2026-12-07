"""Figures built from saved cycle-detection calculations."""
from pathlib import Path
import argparse,json,io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch,Circle
from matplotlib.ticker import FuncFormatter,MaxNLocator
from PIL import Image
font=next((p for p in [Path(r"C:\Windows\Fonts\msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
FONT=FontProperties(fname=str(font)) if font else FontProperties(family="DejaVu Sans")
plt.rcParams.update({"font.family":[FONT.get_name(),"DejaVu Sans"],"font.size":12,"axes.titlesize":14,"axes.unicode_minus":False,"mathtext.fontset":"stix","figure.facecolor":"white","savefig.facecolor":"white"})
BLUE="#2867b2";ORANGE="#c4661d";GREEN="#18765c";RED="#b83842";PURPLE="#7750a0";COLORS=[BLUE,ORANGE,GREEN,PURPLE,RED]
META=[
("original-cycle","沿著箭頭，回到原來的點","紅色的 4→6→7→5→4 是一條有向環。節點 0 能走進這個環，卻沒有路線從環回到 0。","八個節點、十條有向邊，四條環上的邊以紅色顯示。"),
("incidence","一列記一條邊：出發 −1，抵達 +1","每一列的 −1 與 +1 記錄同一條邊的兩個端點。四條環邊的列加起來，每個位置都互相抵消。","邊為列、節點為欄的十乘八關聯矩陣。"),
("row-shortcut","拿掉中途停靠點，留下走到哪裡","相接的兩列相加，中間節點的 +1 與 −1 抵消。P1 把這些新捷徑加到尾端，並保留其他舊列。","P1 起始矩陣和第一輪結束後的矩陣。"),
("row-queue","把每一輪的列完整留下來看","每輪只移除首列，其他列繼續留在佇列。最後出現全零列，表示一段有向行走回到自己的起點。","P1 的逐輪矩陣與全零列。"),
("queue-size","附加捷徑時，佇列可能先變長","橫軸是已處理的首列數。每輪附加幾列，取決於首列的終點還能接到多少條後續邊。","P1 逐輪待處理列數。"),
("signed-dependence","有負係數的相依，可能來自一張無環圖","這張圖的三列滿足 r01+r12−r02=0；負號把第三條邊反向抵消。非負循環流才對應沿箭頭繞回來的走法。","三角形 DAG、相依係數與節點平衡。"),
("two-matrices","同一張圖，換兩種問題來記","B 的列回答一條邊從哪裡到哪裡；A 的第 i 列回答節點 i 下一步可以到哪裡。","同一張圖的關聯矩陣 B 與鄰接矩陣 A。"),
("first-powers","一步接一步，對角線在第三步出現","A 的來源放在列、目的地放在欄。乘到 A³ 時，三角環上的節點各有一條長度三的閉合行走。","官方 P2 例子的前三次矩陣冪。"),
("diagonal-history","把每個節點回到自己的次數排開","八點原例的最短環有四條邊，對角線在 k=4 與 k=8 出現。環外的四個節點始終沒有閉合行走。","八點原例 k=1 到 8 的矩陣冪對角線。"),
("two-walks","不同路線，會加到同一個格子","0→1→3 與 0→2→3 都走兩步，所以 A² 的 (0,3) 是 2。相乘時，中間節點就是被加總的索引。","分岔圖與兩步行走計數矩陣。"),
("final-power","有環的圖，最後一次對角線也可能全零","三角環加一個孤立點共有四個節點。k=3 能回到起點，k=4 不能，因此要檢查整段 k=1,…,n。","三角環加孤立點的每次冪對角線與跡。"),
("length-n","剛好繞完 n 條邊，才第一次回來","一個 n 點大環，在第 n 次方才第一次出現非零對角線。迴圈的右端要包含 n。","單一有向大環的首次閉合步數。"),
("dag-order","把 DAG 重新編號，所有箭頭都朝前","拓樸次序把鄰接矩陣排成嚴格上三角。每走一步都往後面的節點前進，至多 n−1 步就走完。","拓樸次序與重新排序後的鄰接矩陣。"),
("boolean-walks","只問能不能到，數值就縮成真假","整數矩陣記錄走法數；Boolean 矩陣記錄至少存在一種走法。同一格可能由 2 變成 True，存在性仍保留。","同一次冪的整數行走計數與 Boolean 可達性。"),
("positive-closure","允許至少一步，和允許零步，對角線不同","左邊彙集長度 1 到 n 的行走；右邊再加入 I，讓每個節點透過零步抵達自己。判環讀左邊的對角線。","正長度可達閉包與加入單位矩陣後的閉包。"),
("uint8-count","256 種走法，存進 uint8 會變成 0","兩層各有 16 個節點，從起點到終點的三步走法共有 16×16=256。Boolean 乘法保留 True。","同一個矩陣元素的精確計數、uint8 結果與 Boolean 結果。"),
("uint8-cycle","計數溢位，真的會把環藏起來","五層各四個點的循環圖，每個點有 4⁴=256 條長度五的閉合行走。uint8 的第五次方整張變零，Boolean 版本能找到環。","分層循環圖在各次冪的精確對角線與 uint8 對角線。"),
("csr-parts","CSR 用三個陣列找到每一列","indptr 指出這列在 data 與 indices 中的起訖；indices 是欄位置，data 是該位置的值。","鄰接矩陣的 CSR data、indices、indptr 三個陣列。"),
("csr-size","空格很多時，儲存非零項省下多少","圖中列出三個 CSR 陣列的實際位元組數。稠密版本用 n² 乘上每格大小估算，不配置大型稠密矩陣。","CSR 陣列實際大小與兩種稠密矩陣的估算大小。"),
("generator","要求五條邊，原產生器只留下三條","原程式的第一條合格邊只記入去重清單；重複抽到的邊也耗掉一次名額。新產生器從合法邊集合抽取指定數量。","同樣要求的邊數與原、新產生器實際結果。"),
("isolated-vertices","節點總數要另外傳進來","邊列表只出現 0 和 1，圖仍可有五個節點。明確的 n 保留後面的孤立點，也讓空圖有確定形狀。","由最大端點推得的二乘二矩陣與完整五乘五矩陣。"),
("permutation","換編號後，兩種矩陣一起換位置","用置換矩陣 P 重排節點，A 變成 PAPᵀ，B 變成 BPᵀ。數值差矩陣都是零，圖中的環也保留。","重新編號前後的鄰接矩陣與置換公式殘差。"),
("python-indices","複製哪一層，索引哪一軸，都要看清楚","指定同一個 list 會共用內容；淺複製只換外層容器。二維 np.where 的第一個陣列是列索引，第二個才是欄索引。","list 修改結果與 np.where 的列、欄索引。"),
("measured-time","在同一批圖上，實際量三種寫法","每個點是同一張圖重複執行後的中位時間。圖形結構、節點數與實作共同決定時間，這裡使用鏈狀圖。","P1、Boolean P2 與迭代 DFS 在鏈狀圖上的實測時間。")]
CASE_NAMES=["original","original","p1","p1","p1_original","signed","original","p2","original_powers","branch","only_final","long_cycle","topological","branch","closure","overflow","ring_overflow","original","storage","old_generator","isolates","relabel","helpers","timing"]

def fmt(x):
    x=float(x)
    return str(int(x)) if x.is_integer() else f"{x:.4g}"
def clean(ax):
    ax.spines[["top","right"]].set_visible(False);ax.grid(alpha=.16);ax.set_axisbelow(True)
def table(ax,M,title,rows=None,cols=None,size=11):
    M=np.atleast_2d(M);ax.axis("off");ax.set_title(title,pad=12)
    if not M.size:
        ax.text(.5,.5,f"{M.shape[0]} × {M.shape[1]} 空矩陣",ha="center",va="center");return
    t=ax.table(cellText=[[fmt(x) for x in r] for r in M],rowLabels=rows,colLabels=cols,cellLoc="center",loc="center")
    t.auto_set_font_size(False);t.set_fontsize(size);t.scale(1,1.65)
    for (i,j),c in t.get_celld().items():
        c.set_edgecolor("#d7e0e9")
        if cols is not None and i==0:c.set_facecolor("#eaf1f8")
        elif j>=0:
            ir=i-(1 if cols is not None else 0)
            if 0<=ir<M.shape[0] and M[ir,j]<0:c.set_facecolor("#f9e3e3")
            elif 0<=ir<M.shape[0] and M[ir,j]>0:c.set_facecolor("#e2effb")
def heat(ax,M,title,rows=None,cols=None):
    M=np.atleast_2d(M)
    if not M.size:table(ax,M,title);return
    vmax=max(1,float(np.max(np.abs(M))));ax.imshow(M,cmap="Blues" if np.min(M)>=0 else "RdBu",vmin=0 if np.min(M)>=0 else -vmax,vmax=vmax,aspect="auto")
    ax.set_title(title,pad=12);ax.set_xticks(range(M.shape[1]),cols if cols is not None else range(M.shape[1]));ax.set_yticks(range(M.shape[0]),rows if rows is not None else range(M.shape[0]))
    if M.size<=180:
        for (i,j),v in np.ndenumerate(M):ax.text(j,i,fmt(v),ha="center",va="center",fontsize=10,color="white" if abs(v)>.55*vmax else "#172d42")
def graph(ax,n,edges,title,highlight=(),original=False):
    n=int(n);edges=np.asarray(edges,dtype=int).reshape(-1,2);marked={tuple(e) for e in highlight}
    if original and n==8:pos={0:(-1.2,0),1:(-.6,.85),2:(-.45,-.05),3:(-.6,-.9),4:(.3,.55),5:(.3,-.55),6:(1.1,.85),7:(1.1,-.85)}
    else:pos={i:(np.cos(np.pi/2+2*np.pi*i/max(1,n)),np.sin(np.pi/2+2*np.pi*i/max(1,n))) for i in range(n)}
    edge_set={tuple(e) for e in edges}
    for u,v in edges:
        color=RED if (u,v) in marked else "#61768b"
        if u==v:
            x,y=pos[u];p=FancyArrowPatch((x-.04,y+.13),(x+.12,y+.05),connectionstyle="arc3,rad=-2",arrowstyle="-|>",mutation_scale=17,lw=1.8,color=color)
        else:
            rad=.14 if (v,u) in edge_set else 0
            p=FancyArrowPatch(pos[u],pos[v],connectionstyle=f"arc3,rad={rad}",arrowstyle="-|>",mutation_scale=16,lw=2.4 if color==RED else 1.5,color=color,shrinkA=15,shrinkB=15)
        ax.add_patch(p)
    for i,(x,y) in pos.items():
        ax.add_patch(Circle((x,y),.13,facecolor=BLUE,edgecolor="white",lw=1.5,zorder=3));ax.text(x,y,str(i),ha="center",va="center",color="white",fontsize=12,zorder=4)
    if n==0:ax.text(0,0,"沒有節點",ha="center")
    ax.set(xlim=(-1.5,1.5),ylim=(-1.5,1.5),aspect="equal",title=title);ax.axis("off")
def a(d,k):return np.asarray(d[k],dtype=float)
def v(d,k):return float(a(d,k).ravel()[0])
def draw(number,d):
    if number==1:
        fig,ax=plt.subplots(figsize=(8.2,6.1),layout="constrained");graph(ax,v(d,"n"),d["edges"],"沿箭頭回到起點",[(4,6),(6,7),(7,5),(5,4)],original=True)
    elif number==2:
        fig,ax=plt.subplots(figsize=(9.5,6.7),layout="constrained");E=np.asarray(d["edges"],dtype=int);heat(ax,a(d,"B"),"B：每條邊各占一列",rows=[f"{u}→{w}" for u,w in E]);ax.set_xlabel("節點")
    elif number==3:
        fig,axs=plt.subplots(1,2,figsize=(10.5,5.2),layout="constrained")
        table(axs[0],a(d,"B"),"處理首列以前",cols=list(range(int(v(d,"n")))))
        key="state_001" if "state_001" in d else "B"
        table(axs[1],a(d,key),"移除首列，尾端附加捷徑",cols=list(range(int(v(d,"n")))))
    elif number==4:
        keys=sorted(k for k in d if k.startswith("state_"))
        selected=keys[:4]
        count=max(1,len(selected));rows=2 if count>2 else 1;cols=2 if count>1 else 1
        fig,axs=plt.subplots(rows,cols,figsize=(10.5 if cols==2 else 7,7.5 if rows==2 else 4.7),layout="constrained");axs=np.atleast_1d(axs).ravel()
        for unused in axs[count:]:unused.axis("off")
        if not keys:table(axs[0],a(d,"B"),"起始佇列為空")
        for i,k in enumerate(selected):table(axs[i],a(d,k),f"狀態 {int(k[-3:])}",size=10)
        if len(keys)>4:fig.suptitle(f"前四個狀態；完整資料共 {len(keys)} 個",fontsize=14)
    elif number==5:
        fig,ax=plt.subplots(figsize=(9,5),layout="constrained");y=a(d,"queue_lengths").ravel()
        ax.plot(np.arange(len(y)),y,"o-",color=BLUE);ax.set(xlabel="已處理的首列數",ylabel="待處理列數",title="P1 的佇列大小");ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.yaxis.set_major_locator(MaxNLocator(integer=True));clean(ax)
        if not len(y):ax.text(.5,.5,"起始佇列為空",ha="center",transform=ax.transAxes)
    elif number==6:
        fig,axs=plt.subplots(1,3,figsize=(12,5),layout="constrained");graph(axs[0],3,d["edges"],"沿箭頭看這張圖")
        table(axs[1],a(d,"B"),"B");table(axs[2],np.column_stack([a(d,"coefficients"),a(d,"balance")]),"係數 c 與 Bᵀc",cols=["c","Bᵀc"])
        fig.suptitle(f"有環：{bool(v(d,'cycle'))}；所有係數非負：{bool(v(d,'nonnegative'))}",fontsize=15)
    elif number==7:
        fig,axs=plt.subplots(1,2,figsize=(12,6.5),layout="constrained");heat(axs[0],a(d,"B"),"B：邊 × 節點");heat(axs[1],a(d,"A"),"A：來源 × 目的地");axs[1].set(xlabel="目的地",ylabel="來源")
    elif number==8:
        ps=a(d,"powers");count=min(3,len(ps));fig,axs=plt.subplots(1,max(1,count),figsize=(max(8,4*count),4.7),layout="constrained");axs=np.atleast_1d(axs)
        if not count:table(axs[0],a(d,"A"),"目前未計算正次冪")
        for i in range(count):table(axs[i],ps[i],f"A 的 {i+1} 次方")
    elif number in [9,11,12]:
        fig,axs=plt.subplots(1,2,figsize=(11.5,5.6),layout="constrained");D=a(d,"diagonals");K=a(d,"k")
        heat(axs[0],D,"每一步的對角線",rows=[f"k={int(x)}" for x in K]);axs[0].set_xlabel("節點")
        axs[1].plot(K,a(d,"traces"),"o-",color=ORANGE);axs[1].set(xlabel="步數 k",ylabel="trace(Aᵏ)",title="所有閉合行走的總數");axs[1].xaxis.set_major_locator(MaxNLocator(integer=True));clean(axs[1])
        if not len(K):axs[1].text(.5,.5,"目前沒有正次冪",ha="center",transform=axs[1].transAxes)
    elif number==10:
        fig,axs=plt.subplots(1,2,figsize=(10.7,5.4),layout="constrained");graph(axs[0],v(d,"n"),d["edges"],"分岔之後再合流")
        ps=a(d,"powers");index=min(1,len(ps)-1)
        table(axs[1],ps[index] if index>=0 else a(d,"A"),f"A 的 {index+1} 次方" if index>=0 else "A")
    elif number==13:
        fig,axs=plt.subplots(1,2,figsize=(11,5.5),layout="constrained");graph(axs[0],v(d,"n"),d["edges"],"原節點編號")
        order=[int(x) for x in a(d,"permutation")];heat(axs[1],a(d,"permuted_A"),"列、欄都按同一次序排列",rows=order,cols=order)
        fig.suptitle("可取出的拓樸次序："+str(a(d,"order").astype(int).tolist()),fontsize=14)
    elif number==14:
        ps=a(d,"powers");bs=a(d,"boolean_powers");i=min(1,len(ps)-1);fig,axs=plt.subplots(1,2,figsize=(10.5,5),layout="constrained")
        table(axs[0],ps[i] if i>=0 else a(d,"A"),f"整數計數，k={i+1}" if i>=0 else "A")
        table(axs[1],bs[i] if i>=0 else a(d,"A")>0,f"Boolean，k={i+1}" if i>=0 else "Boolean A")
    elif number==15:
        fig,axs=plt.subplots(1,2,figsize=(10.5,5.2),layout="constrained");heat(axs[0],a(d,"positive_closure"),"至少走一步");heat(axs[1],a(d,"reflexive_closure"),"也允許走零步")
    elif number==16:
        fig,ax=plt.subplots(figsize=(9,5.4),layout="constrained");y=a(d,"source_to_sink").ravel();ax.bar(["精確整數","uint8","Boolean"],y,color=[BLUE,RED,GREEN])
        top=max(1,max(y));ax.set(ylim=(0,top*1.2),ylabel="同一格的儲存結果",title=f"三步走法：{int(v(d,'width'))} × {int(v(d,'width'))}")
        for i,x in enumerate(y):ax.text(i,x+.035*top,fmt(x),ha="center",fontsize=14)
        clean(ax)
    elif number==17:
        fig,axs=plt.subplots(1,2,figsize=(11.5,5.5),layout="constrained");E=a(d,"diagonals_exact");U=a(d,"diagonals_uint8")
        # 同一層內與不同層的節點在這張規則圖上有相同閉合計數，取第一點讓文字可讀。
        k=np.arange(1,len(E)+1)
        axs[0].plot(k,E[:,0],"o-",color=BLUE,label="精確整數");axs[0].plot(k,U[:,0],"s--",color=RED,label="uint8");axs[0].legend();axs[0].set(xlabel="次方 k",ylabel="第 0 點的閉合走法",title="同一個對角元素");clean(axs[0])
        axs[1].plot(k,a(d,"uint8_nnz"),"o-",color=PURPLE);axs[1].set(xlabel="次方 k",ylabel="非零項數",title="uint8 的整張矩陣");clean(axs[1])
        for ax in axs:ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    elif number==18:
        fig,axs=plt.subplots(3,1,figsize=(11.5,5.4),layout="constrained")
        for ax,key,title in zip(axs,["csr_data","csr_indices","csr_indptr"],["data：非零數值","indices：欄位置","indptr：每列起訖位置"]):table(ax,a(d,key).reshape(1,-1),title,size=10)
    elif number==19:
        fig,axs=plt.subplots(1,2,figsize=(11.5,5.5),layout="constrained")
        b=a(d,"buffer_bytes").ravel();axs[0].bar(["data","indices","indptr"],b,color=COLORS[:3]);axs[0].set(ylabel="位元組",title="CSR 三個陣列，實際儲存")
        for i,x in enumerate(b):axs[0].text(i,x+max(1,max(b))*.035,fmt(x),ha="center",fontsize=11)
        axs[0].set_ylim(0,max(1,max(b))*1.2);clean(axs[0])
        y=np.r_[a(d,"total_csr_bytes").ravel(),a(d,"estimated_dense_bytes").ravel()]
        labels=["CSR 實際","dense bool 估算","dense int64 估算"];axs[1].barh(labels,y,color=[BLUE,ORANGE,PURPLE]);axs[1].set_xscale("log");axs[1].set(xlabel="位元組（對數刻度）",title=f"n={int(v(d,'n'))}，非零項 {int(v(d,'nnz'))}")
        axs[1].xaxis.set_major_formatter(FuncFormatter(lambda x,pos:format(x,"g")))
        for i,x in enumerate(y):axs[1].text(x*1.12,i,fmt(x),va="center",fontsize=10)
        axs[1].set_xlim(max(1,min(y)*.5),max(y)*8);clean(axs[1])
    elif number==20:
        fig,axs=plt.subplots(1,3,figsize=(13,5.4),layout="constrained");n=v(d,"n");graph(axs[0],n,d["old_edges"],"原產生器留下的邊");graph(axs[1],n,d["new_edges"],"新產生器的邊")
        y=[v(d,"requested"),*a(d,"counts").ravel()];axs[2].bar(["要求","原版","新版"],y,color=[PURPLE,ORANGE,GREEN]);axs[2].set(ylabel="邊數",ylim=(0,max(1,max(y))*1.25),title="實際保留數量")
        for i,x in enumerate(y):axs[2].text(i,x+.08,fmt(x),ha="center")
        clean(axs[2])
    elif number==21:
        fig,axs=plt.subplots(1,2,figsize=(10.5,5.3),layout="constrained");table(axs[0],a(d,"old_A"),"從最大端點推算");table(axs[1],a(d,"A"),"明確保留 n 個節點")
    elif number==22:
        fig,axs=plt.subplots(2,2,figsize=(10.8,7),layout="constrained")
        for ax,key,title in zip(axs.ravel(),["A","A_new","A_difference","B_difference"],["原本 A","重新編號的 A","A_new − P A Pᵀ","B_new − B Pᵀ"]):table(ax,a(d,key),title)
    elif number==23:
        fig,axs=plt.subplots(2,2,figsize=(10.5,7),layout="constrained");axs=axs.ravel();table(axs[0],np.vstack([a(d,"alias_a"),a(d,"alias_b")]),"a 與 b 指到同一個 list",rows=["a","b"])
        table(axs[1],np.vstack([a(d,"nested_first"),a(d,"shallow_first")]),"淺複製後仍共用內層 list",rows=["原內層","副本內層"])
        table(axs[2],a(d,"matrix"),"找出 X == −1 的位置");table(axs[3],np.vstack([a(d,"where_rows"),a(d,"where_columns")]),"np.where 回傳的兩個陣列",rows=["列索引","欄索引"])
    elif number==24:
        fig,ax=plt.subplots(figsize=(10.5,5.7),layout="constrained");x=a(d,"sizes");y=a(d,"seconds")*1000
        for j,label in enumerate(["P1 列捷徑","Boolean P2","迭代 DFS"]):ax.plot(x,y[:,j],"o-",label=label,color=COLORS[j])
        ax.set_yscale("log");ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:format(x,"g")));ax.set(xlabel="節點數",ylabel="執行時間（毫秒，對數刻度）",title="同一批 "+("閉合大環" if v(d,"closed") else "鏈狀 DAG"));ax.legend();clean(ax)
    else:raise ValueError(number)
    return fig
def get_case(data,prefix):
    return {k[len(prefix)+1:]:v for k,v in data.items() if k.startswith(prefix+"_") and not (prefix=="p1" and (k.startswith("p1_original_") or k.startswith("p1_dag_"))) and not (prefix=="original" and k.startswith("original_powers_"))}
def save_figure(fig,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);buf=io.BytesIO();fig.savefig(buf,format="png",dpi=140,bbox_inches="tight");buf.seek(0)
    im=Image.open(buf).convert("RGB");im.save(path,format="WEBP",quality=92);size=list(im.size);plt.close(fig);return size
def build(data_dir,output):
    data=dict(np.load(Path(data_dir)/"arrays.npz"));output=Path(output);records=[]
    for number,meta in enumerate(META,1):
        slug,title,caption,alt=meta;path=output/f"{number:02}-{slug}.webp";size=save_figure(draw(number,get_case(data,CASE_NAMES[number-1])),path)
        records.append({"number":number,"slug":slug,"title":title,"caption":caption,"alt":alt,"path":path.as_posix(),"width":size[0],"height":size[1],"source_case":CASE_NAMES[number-1]})
    (output/"manifest.json").write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding="utf-8")
    return records
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",default="experiments/output/cycle-detection-homework-2021/main");p.add_argument("--output",default="assets/diagrams/cycle-detection-homework-2021")
    args=p.parse_args();r=build(args.data,args.output);print(json.dumps({"figures":len(r),"paths":[x["path"] for x in r]},ensure_ascii=False))
