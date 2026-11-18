"""PageRank figures drawn from saved numerical arrays."""
from pathlib import Path
from fractions import Fraction
import argparse,io,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch,Circle
from PIL import Image
font=next((p for p in [Path(r"C:\Windows\Fonts\msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
FONT=FontProperties(fname=str(font)) if font else FontProperties(family="DejaVu Sans")
plt.rcParams.update({"font.family":[FONT.get_name(),"DejaVu Sans"],"font.size":12,"axes.titlesize":14,"axes.labelsize":12,"mathtext.fontset":"stix","axes.unicode_minus":False,"figure.facecolor":"white","savefig.facecolor":"white"})
B="#2867b2";O="#d77019";G="#18765c";P="#7750a0";R="#b83842";GRAY="#68788a";COLORS=[B,O,G,P,R,"#a47a16","#288b99"]
META=[
("weighted-links","每一頁，把自己的分數分出去","箭頭標的是來源頁分給這條連結的比例。第 1 頁有三個出口，各拿 1/3；第 3 頁只連到第 1 頁，交出全部。","四個網頁與八條帶分配比例的有向連結。"),
("transition-columns","從第 j 頁出發，看第 j 欄","目的頁放在列，來源頁放在欄。直著加，每欄都是 1；橫著加，讀出流入同一頁的來源。","A 的四乘四矩陣，列標目的頁，欄標來源頁。"),
("one-step-flow","從各 1/4 開始，算一次分配","表格每一欄把來源頁的 1/4 分完。每列相加得到下一步：(3/8,1/12,1/3,5/24)。","四頁各初始機率、逐來源流量與下一步機率。"),
("votes-and-score","連入數最多的頁面，分數未必最高","第 3 頁有三個來源；第 1 頁有兩個來源，卻收到第 3 頁的全部分數，最後排名是 1、3、4、2。","各頁連入數和穩定機率 12/31、4/31、9/31、6/31 的比較。"),
("original-iteration","分配幾次，逐漸接近 12:4:9:6","每條線是一頁的機率。此四頁範例從均勻起點反覆乘 A，會趨近同一組固定分數。","原始四頁圖每一步的機率及精確固定值虛線。"),
("eigenvalues","其他方向離單位圓有多遠","特徵值 1 保留固定分數；其餘特徵值控制偏差的變化。加入跳轉後，四頁範例的其餘特徵值往內縮。","原連結矩陣與加入跳轉後矩陣的複數特徵值圖。"),
("left-and-right","全 1 向量在左側，固定分數在右側","每欄總和為 1 寫成 1ᵀA=1ᵀ。右側解 Ax=x 的向量則是 (12,4,9,6)/31。","左特徵向量的欄和、A1 的列和，以及右固定向量。"),
("periodic-cycle","只有兩頁，機率會一直換邊","從第 1 頁出發，每一步都走到另一頁；固定分布 (1/2,1/2) 存在且唯一，這個起點仍以兩步為週期。","兩頁互連圖與從 (1,0) 開始的交替機率。"),
("stationary-family","兩個封閉群組，留下自由的混合比例","藍橘一組、綠紫一組，各自留住機率。α 決定前一組拿多少總量；第五頁的穩定機率是 0。","五頁圖及不同 α 對應的固定分布。"),
("different-starts","兩個合法起點，可以各自保持原樣","兩條起始分布都已滿足 Ax=x。反覆乘 A 後仍保留原來的群組比例，沒有一個共同的答案。","兩個固定起點的群組總量及各自頁面分數。"),
("dangling-mass","沒有出口時，總機率會漏掉","刪掉第 3 頁的出口後，均勻起點第一步只剩 3/4。右圖的三頁單向鏈則在三步後全部流失。","有 dangling 頁面的原始迭代總量，以及冪零單向鏈的總量。"),
("repair-the-column","替沒有出口的頁面，指定下一站","原來全零的第 3 欄改成均勻分配，再加上 15% 跳轉。四頁的機率總和恢復為 1。","dangling 欄修正前後的數值，與修正後穩定機率。"),
("mixing-matrix","85% 沿連結，15% 重新選一頁","右邊每格都由左邊連結機率的 0.85 倍，加上 0.15/4 得到。每欄仍然分完一份機率。","原連結矩陣、均勻跳轉矩陣及混合後的 M。"),
("damping-sweep","m 變大，分數逐漸靠近跳轉偏好","這裡跳轉分布固定為均勻。m=0 回到原圖；m=1 時，每頁都是 1/4。","四頁分數隨跳轉機率 m 變動的曲線。"),
("damped-cycle","交換方向還在，振幅每步乘 0.85","兩頁範例加入 15% 跳轉後，偏差仍一正一負交替，大小卻逐步縮小。","阻尼後兩頁機率及 L1 誤差和收斂上界。"),
("five-page-scores","分開的群組，也能比較分數","五頁範例加入均勻跳轉後，固定機率是 (0.2,0.2,0.285,0.285,0.03)。第 5 頁靠跳轉獲得 0.03。","五頁範例的唯一穩定機率與逐步迭代。"),
("probability-checks","每一步都留在機率分布裡","圖上同時檢查總和與最小分量。均勻跳轉使每次更新後的每個分量至少是 m/n。","每一步的總機率與最小分量，並標出 m/n。"),
("contracting-distance","兩個起點的距離，每步最多留 85%","同一個 M 分別更新兩個起點。L1 距離落在 2×0.85ᵏ 的上界下，最後走向相同分數。","兩組分布的實際 L1 距離與幾何縮小上界。"),
("stopping-rule","用相鄰兩步，決定何時停","殘差除以 m，是目前答案到固定分數的 L1 誤差上界。藍線是可直接算到的界，橘線是用精確解核對的誤差。","實際誤差、殘差上界及停止容許值。"),
("personalization","常常跳到第 1 頁，分數怎麼改","把跳轉偏好改成 (0.7,0.1,0.1,0.1)，它的影響會沿連結傳出去。穩定分數由整張圖共同決定。","均勻與偏好第一頁的跳轉分布及各自穩定分數。"),
("zero-preference","跳轉偏好可以有零","A=I₃、v=(1,0,0) 時，所有初始機率逐步集中到第 1 頁。這個例子的唯一穩定分布含有零。","含零跳轉偏好的三頁機率歷程與固定分布。"),
("sparse-computation","只沿著現有邊，把份額加起來","左邊比較逐邊累加與完整矩陣乘法的數值。右邊按同一種簡單儲存方式估算所需數字數量，不配置大型矩陣。","稀疏和稠密迭代差異，以及兩種表示的儲存量估算。"),
("reference-webs","新增頁面，整張圖一起重新分配","參考文章的第 5 頁與第 3 頁互連；第 6 頁連向前五頁，但沒有連結進來。圖中並排原連結與 15% 跳轉的結果。","五頁和六頁延伸圖的原始分數與加入跳轉後分數。"),
("non-diagonalizable","找不到完整特徵基底，也照樣收斂","參考文章的三頁例子在 m<1 時不可對角化。利用 L1 收縮，仍能直接得到收斂和誤差界。","不可對角化三頁矩陣的特徵值與 power method 誤差。")
]
def fmt(x):
    x=float(x)
    if abs(x)<1e-13:return "0"
    if abs(x)<1e-5 or abs(x)>=1e5:return f"{x:.3g}"
    f=Fraction(x).limit_denominator(100)
    if abs(float(f)-x)<1e-11:return str(f)
    return f"{x:.4g}"

def clean(ax):
    ax.spines[["top","right"]].set_visible(False);ax.grid(alpha=.16);ax.set_axisbelow(True)

def logaxis(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value,position:format(value,"g")))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

def logline(ax,x,y,label,color,ls="-"):
    x=np.asarray(x);y=np.asarray(y)
    marker="o" if len(x)==1 or np.count_nonzero(y)<=1 else None
    ax.plot(x,y,ls,color=color,label=label,lw=2,marker=marker,markersize=4.5)
    has_zero=any(np.any(np.asarray(line.get_ydata())==0) for line in ax.lines)
    if has_zero:
        ax.set_yscale("linear")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value,position:format(value,"g")))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.relim();ax.autoscale_view()
    else:
        logaxis(ax)

def table(ax,M,title,rows=None,cols=None,size=12):
    M=np.atleast_2d(M);ax.axis("off");ax.set_title(title,pad=15)
    tab=ax.table(cellText=[[fmt(v) for v in row] for row in M],rowLabels=rows,colLabels=cols,loc="center",cellLoc="center")
    tab.auto_set_font_size(False);tab.set_fontsize(size);tab.scale(1,2)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor("#d7e0e8");cell.set_facecolor("#edf3f8" if (cols is not None and r==0) or c==-1 else "white")
    return tab

def bars(ax,values,title,color=B,labels=None):
    v=np.asarray(values).ravel();x=np.arange(len(v));labels=[str(i+1) for i in x] if labels is None else labels
    ax.bar(x,v,color=color);ax.set_xticks(x,labels);ax.set_title(title);ax.set_xlabel("頁面")
    for j,z in enumerate(v):ax.annotate(fmt(z),(j,z),xytext=(0,6),textcoords="offset points",ha="center",fontsize=11)
    ax.set_ylim(0,max(.05,float(np.max(v)))*1.28);clean(ax)

def node_positions(n):
    if n==2:return np.array([[-1,0],[1,0]],float)
    if n==4:return np.array([[-1,1],[-1,-1],[1,1],[1,-1]],float)
    if n==5:return np.array([[-1.5,.8],[-1.5,-.8],[.2,.8],[.2,-.8],[1.7,0]],float)
    angles=np.pi/2-2*np.pi*np.arange(n)/n
    return np.c_[np.cos(angles),np.sin(angles)]

def graph(ax,A,title,weights=True,scores=None):
    A=np.asarray(A);n=len(A);pos=node_positions(n);ax.set_title(title,pad=15)
    for i,j in zip(*np.nonzero(A)):
        if i==j:
            x,y=pos[j];arc=FancyArrowPatch((x-.13,y+.12),(x+.13,y+.12),connectionstyle="arc3,rad=-2.2",arrowstyle="-|>",mutation_scale=14,color=GRAY,lw=1.6)
            ax.add_patch(arc)
            if weights:ax.text(x,y+.52,fmt(A[i,j]),ha="center",fontsize=10)
            continue
        a,b=pos[j],pos[i];reciprocal=A[j,i]>0
        rad=.13 if reciprocal else 0
        arrow=FancyArrowPatch(a,b,connectionstyle=f"arc3,rad={rad}",arrowstyle="-|>",mutation_scale=15,shrinkA=18,shrinkB=18,color=GRAY,lw=1.8)
        ax.add_patch(arrow)
        if weights:
            d=b-a;norm=np.linalg.norm(d);normal=np.array([d[1],-d[0]])/norm
            point=.58*a+.42*b+normal*(.22 if reciprocal else .1)
            ax.text(*point,fmt(A[i,j]),ha="center",va="center",fontsize=11,bbox={"facecolor":"white","edgecolor":"none","pad":1.5})
    for j,(x,y) in enumerate(pos):
        ax.scatter(x,y,s=690,color=COLORS[j%len(COLORS)],zorder=4)
        ax.text(x,y,str(j+1),color="white",ha="center",va="center",fontsize=16,zorder=5)
        if scores is not None:ax.text(x,y-.38,fmt(scores[j]),ha="center",va="center",fontsize=11,bbox={"facecolor":"white","edgecolor":"none","pad":1.2})
    ax.set_xlim(pos[:,0].min()-.6,pos[:,0].max()+.6);ax.set_ylim(pos[:,1].min()-.65,pos[:,1].max()+.7);ax.set_aspect("equal");ax.axis("off")

def trajectories(ax,H,k,title,q=None):
    H=np.asarray(H)
    for j in range(H.shape[1]):
        color=COLORS[j%len(COLORS)]
        ax.plot(k,H[:,j],color=color,label=f"頁 {j+1}",lw=2,marker="o" if len(k)==1 else None)
        if q is not None:ax.axhline(np.asarray(q).ravel()[j],color=color,ls=":",alpha=.6,lw=1)
    ymax=max(float(H.max()),float(np.max(q)) if q is not None else 0)
    ax.set(title=title,xlabel="迭代 k",ylabel="機率",ylim=(-.02,max(1.02 if ymax>.95 else ymax*1.13,.1)))
    ax.legend(frameon=False,ncol=min(5,H.shape[1]),loc="upper center",bbox_to_anchor=(.5,-.15));clean(ax)

def draw_one(number,data,title=None):
    def a(prefix,key):return np.asarray(data[prefix+"_"+key])
    title=META[number-1][1] if title is None else title
    if number==1:
        fig,ax=plt.subplots(figsize=(8,6.5),layout="constrained");graph(ax,a("base","raw"),"箭頭上的比例，看來源頁",True)
    elif number==2:
        fig,ax=plt.subplots(figsize=(8,5.2),layout="constrained");A=a("base","raw");n=len(A)
        table(ax,A,"A：目的頁 i × 來源頁 j",[f"到 {i+1}" for i in range(n)],[f"從 {i+1}" for i in range(n)])
        ax.text(.5,.08,"各欄總和 = "+", ".join(fmt(x) for x in A.sum(axis=0)),ha="center",transform=ax.transAxes)
    elif number==3:
        fig,axs=plt.subplots(1,3,figsize=(12,5),layout="constrained")
        table(axs[0],a("flow","x0")[:,None],"起點 x₀")
        table(axs[1],a("flow","contributions"),"每個來源送出的份額",size=11)
        table(axs[2],a("flow","next")[:,None],"每列相加：Ax₀")
    elif number==4:
        fig,axs=plt.subplots(1,2,figsize=(10.5,4.8),layout="constrained")
        bars(axs[0],a("base","incoming_count"),"連入頁面數",GRAY);bars(axs[1],a("base","q"),"穩定機率",COLORS[:len(a("base","q"))])
    elif number==5:
        fig,ax=plt.subplots(figsize=(10,5.5),layout="constrained");trajectories(ax,a("base","history"),a("base","steps"),"從設定的起點開始",a("base","q"))
    elif number==6:
        fig,axs=plt.subplots(1,2,figsize=(10.5,5.5),layout="constrained")
        t=np.linspace(0,2*np.pi,301)
        for ax,pre,lab in zip(axs,["base","damped"],["原連結 A","加入跳轉 M"]):
            ax.plot(np.cos(t),np.sin(t),color="#b8c4ce",ls="--");ev=a(pre,"eigenvalues");ax.scatter(ev[:,0],ev[:,1],s=80,color=B,zorder=3)
            ax.axhline(0,color="#d7dce1",lw=1);ax.axvline(0,color="#d7dce1",lw=1);ax.set(xlabel="實部",ylabel="虛部",title=lab,xlim=(-1.15,1.15),ylim=(-1.15,1.15));ax.set_aspect("equal");clean(ax)
    elif number==7:
        fig,axs=plt.subplots(1,3,figsize=(11.8,5),layout="constrained");A=a("base","raw")
        table(axs[0],A.sum(axis=0)[None,:],"1ᵀA：每欄總和");table(axs[1],(A@np.ones(len(A)))[:,None],"A1：每列總和");table(axs[2],a("base","q")[:,None],"Ax=x 的 x")
    elif number==8:
        fig,axs=plt.subplots(1,2,figsize=(10.5,5.5),layout="constrained");graph(axs[0],a("cycle","raw"),"兩頁互相連結");trajectories(axs[1],a("cycle","history"),a("cycle","steps"),"從設定的起點出發",a("cycle","q"))
    elif number==9:
        fig,axs=plt.subplots(1,2,figsize=(12,5.7),layout="constrained");graph(axs[0],a("family","raw"),"這一組固定分數",True,a("family","q"))
        alpha=a("family","mixing_grid");mixtures=a("family","mixtures")
        for j in range(5):axs[1].plot(alpha,mixtures[:,j],color=COLORS[j],ls=["-","--","-","--",":"][j],lw=2,label=f"頁 {j+1}")
        axs[1].set(xlabel="第一群的總量 α",ylabel="固定機率",ylim=(-.02,.56));axs[1].legend(frameon=False,ncol=3);clean(axs[1])
    elif number==10:
        fig,axs=plt.subplots(1,2,figsize=(11,5),layout="constrained");k=a("groups","steps")
        for pre,label,color in [("history_p","起點 p",B),("history_q","起點 q",O)]:
            H=a("groups",pre);axs[0].plot(k,H[:,:2].sum(axis=1),label=label,color=color,lw=2)
        axs[0].set(xlabel="迭代 k",ylabel="第 1、2 頁合計",ylim=(0,1));axs[0].legend(frameon=False);clean(axs[0])
        x=np.arange(len(a("groups","p")));w=.36;axs[1].bar(x-w/2,a("groups","history_p")[-1],w,label="p 的最後一步",color=B);axs[1].bar(x+w/2,a("groups","history_q")[-1],w,label="q 的最後一步",color=O);axs[1].set_xticks(x,[str(i+1) for i in x]);axs[1].set(xlabel="頁面",ylabel="機率");axs[1].legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.15),ncol=2);clean(axs[1])
    elif number==11:
        fig,axs=plt.subplots(1,2,figsize=(11,5),layout="constrained")
        for ax,pre,lab in zip(axs,["dangling","nilpotent"],["四頁圖：刪掉 3 → 1","單向鏈：1 → 2 → 3"]):
            ax.plot(a(pre,"steps"),a(pre,"mass"),"o-",color=R,markersize=4);ax.set(title=lab,xlabel="迭代 k",ylabel="剩餘總機率",ylim=(-.03,1.08));clean(ax)
    elif number==12:
        fig,axs=plt.subplots(1,2,figsize=(11,5),layout="constrained");d=a("repaired","dangling");j=int(np.flatnonzero(d)[0]) if np.any(d) else 0
        table(axs[0],np.c_[a("repaired","raw")[:,j],a("repaired","S")[:,j]],f"第 {j+1} 欄：原來 / 補回出口",cols=["原來","修正"])
        bars(axs[1],a("repaired","q"),"修正後再加入跳轉",COLORS[:len(a("repaired","q"))])
    elif number==13:
        fig,axs=plt.subplots(1,3,figsize=(12.5,5.4),layout="constrained");n=len(a("damped","v"));v=a("damped","v")
        for ax,M,lab in zip(axs,[a("damped","S"),np.outer(v,np.ones(n)),a("damped","M")],["沿連結的 A","跳轉的 v1ᵀ","混合後的 M"]):table(ax,M,lab,size=11)
        fig.text(.5,.04,"m = "+fmt(a("damped","m")[0])+"；每格 = (1-m) × 左邊 + m × 中間",ha="center",fontsize=12)
    elif number==14:
        fig,axs=plt.subplots(1,2,figsize=(11.5,5),layout="constrained");m=a("sweep","m_values");q=a("sweep","scores")
        for j in range(q.shape[1]):axs[0].plot(m,q[:,j],"o-",color=COLORS[j],label=f"頁 {j+1}",markersize=5)
        axs[0].set(xlabel="跳轉機率 m",ylabel="穩定機率");axs[0].legend(frameon=False,ncol=2);clean(axs[0])
        axs[1].plot(m,a("sweep","second_magnitudes"),"o-",color=B,label="第二大特徵值絕對值");axs[1].plot(m,a("sweep","rho_bounds"),"--",color=O,label="1-m");axs[1].set(xlabel="跳轉機率 m",ylabel="收斂倍率");axs[1].legend(frameon=False);clean(axs[1])
    elif number==15:
        fig,axs=plt.subplots(1,2,figsize=(11.5,5.7),layout="constrained");k=a("cycle_damped","steps")
        trajectories(axs[0],a("cycle_damped","history"),k,"機率仍然交替",a("cycle_damped","q"))
        logline(axs[1],k,a("cycle_damped","errors"),"實際 L1 誤差",B);logline(axs[1],k,a("cycle_damped","error_bound"),"(1-m)ᵏ × 初始誤差",O,"--");axs[1].set(xlabel="迭代 k",ylabel="L1 誤差",title="交替幅度逐漸變小");axs[1].legend(frameon=False);clean(axs[1])
    elif number==16:
        fig,axs=plt.subplots(1,2,figsize=(11.5,5.7),layout="constrained");bars(axs[0],a("b5damped","q"),"穩定分數",COLORS[:5]);trajectories(axs[1],a("b5damped","history")[:26],a("b5damped","steps")[:26],"從設定的起點出發",a("b5damped","q"))
    elif number==17:
        fig,axs=plt.subplots(1,2,figsize=(11,5),layout="constrained");k=a("damped","steps");m=a("damped","m")[0];v=a("damped","v")
        axs[0].plot(k,a("damped","mass"),color=B,lw=2);axs[0].set(xlabel="迭代 k",ylabel="總機率",ylim=(.9,1.1),title="所有分量加起來");clean(axs[0])
        axs[1].plot(k,a("damped","minimum"),color=G,lw=2,label="最小分量");axs[1].axhline(m*v.min(),color=O,ls="--",label="m × min(v)");axs[1].set(xlabel="迭代 k",ylabel="機率",title="每次更新後的下限");axs[1].legend(frameon=False);clean(axs[1])
    elif number==18:
        fig,ax=plt.subplots(figsize=(9.5,5.3),layout="constrained");k=a("twostarts","steps")
        logline(ax,k,a("twostarts","distance"),"兩個起點的 L1 距離",B);logline(ax,k,a("twostarts","bound"),"(1-m)ᵏ × 初始距離",O,"--");ax.set(xlabel="迭代 k",ylabel="L1 距離");ax.legend(frameon=False);clean(ax)
    elif number==19:
        fig,ax=plt.subplots(figsize=(10,5.4),layout="constrained");k=a("stop","steps")
        logline(ax,k,a("stop","posterior_bound"),"殘差 / m",B);logline(ax,k,a("stop","errors"),"實際 L1 誤差",O)
        ax.axhline(a("stop","tolerance")[0],color=G,ls="--",label="容許值");ax.set(xlabel="迭代 k",ylabel="L1 誤差與上界");ax.legend(frameon=False);clean(ax)
        ax.text(.98,.92,f"停止於 k={int(a('stop','stop_step')[0])}",transform=ax.transAxes,ha="right",bbox={"facecolor":"white","edgecolor":"none"})
    elif number==20:
        fig,axs=plt.subplots(1,2,figsize=(11.5,5),layout="constrained");n=len(a("personalized","v"));x=np.arange(n);w=.36
        for ax,key,title_ in zip(axs,["v","q"],["跳轉偏好","穩定分數"]):
            ax.bar(x-w/2,a("damped",key),w,color=GRAY,label="均勻跳轉");ax.bar(x+w/2,a("personalized",key),w,color=B,label="自選跳轉");ax.set_xticks(x,[str(i+1) for i in x]);ax.set(title=title_,xlabel="頁面",ylabel="機率");ax.legend(frameon=False);clean(ax)
    elif number==21:
        fig,axs=plt.subplots(1,2,figsize=(11,5.6),layout="constrained");trajectories(axs[0],a("zerov","history"),a("zerov","steps"),"A=I₃",a("zerov","q"));bars(axs[1],a("zerov","q"),"固定機率",COLORS[:3])
    elif number==22:
        fig,axs=plt.subplots(1,2,figsize=(12,5.2),layout="constrained");k=a("sparse","steps");diff=a("sparse","difference")
        axs[0].plot(k,diff,color=B,lw=2);axs[0].set(xlabel="迭代 k",ylabel="最大逐項差",title=f"{int(a('sparse','n')[0])} 頁、{int(a('sparse','edge_count')[0])} 條邊");clean(axs[0]);axs[0].ticklabel_format(axis="y",style="sci",scilimits=(0,0),useMathText=False)
        n=a("storage","n");x=np.arange(len(n));w=.36;axs[1].bar(x-w/2,a("storage","dense_values"),w,color=O,label="完整矩陣");axs[1].bar(x+w/2,a("storage","edge_and_vector_values"),w,color=B,label="邊清單＋三個向量");logaxis(axs[1]);axs[1].set_xticks(x,[f"{z:g}" for z in n]);axs[1].set(xlabel="頁面數 n",ylabel="數字個數",title="依表示方式估算");axs[1].legend(frameon=False);clean(axs[1])
    elif number==23:
        fig,axs=plt.subplots(1,2,figsize=(12,5.2),layout="constrained")
        for ax,pre,title_ in zip(axs,["ref5","ref6"],["新增第 5 頁，與 3 互連","新增第 6 頁，連向 1–5"]):
            q=a(pre,"q");raw=a(pre+"raw","q");x=np.arange(len(q));w=.36
            ax.bar(x-w/2,raw,w,color=GRAY,label="m=0");ax.bar(x+w/2,q,w,color=B,label="加入跳轉")
            ax.set_xticks(x,[str(i+1) for i in x]);ax.set(title=title_,xlabel="頁面",ylabel="穩定機率");ax.legend(frameon=False);clean(ax)

    elif number==24:
        fig,axs=plt.subplots(1,2,figsize=(11.5,5.4),layout="constrained");m=a("non_diag","m")[0]
        table(axs[0],a("non_diag","M"),"當前的 M")
        axs[0].text(.5,.08,"特徵值：1、"+fmt(-(1-m)/2)+"（二重根）",ha="center",transform=axs[0].transAxes)
        k=a("non_diag","steps");logline(axs[1],k,a("non_diag","errors"),"實際 L1 誤差",B)
        if m>0:logline(axs[1],k,a("non_diag","error_bound"),"(1-m)ᵏ × 初始誤差",O,"--")
        axs[1].set(xlabel="迭代 k",ylabel="L1 誤差");axs[1].legend(frameon=False);clean(axs[1])
    else:raise ValueError(number)
    fig.suptitle(title,fontsize=17)
    return fig

def render(data_path,figure_dir):
    data=dict(np.load(data_path));figure_dir=Path(figure_dir);figure_dir.mkdir(parents=True,exist_ok=True);manifest=[]
    for number,(slug,title,caption,alt) in enumerate(META,1):
        fig=draw_one(number,data);buffer=io.BytesIO();fig.savefig(buffer,format="png",dpi=125,bbox_inches="tight");plt.close(fig);buffer.seek(0)
        path=figure_dir/f"{number:02}-{slug}.webp"
        with Image.open(buffer) as im:
            w,h=im.size;im.convert("RGB").save(path,"WEBP",quality=92)
        manifest.append({"index":number,"slug":slug,"title":title,"path":path.as_posix(),"caption":caption,"alt":alt,"width":w,"height":h,"kind":"computed"})
    (figure_dir/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--data",default="experiments/output/pagerank-2016/main/arrays.npz");parser.add_argument("--figures",default="assets/figures/pagerank-2016")
    args=parser.parse_args();manifest=render(args.data,args.figures)
    print(json.dumps({"figures":len(manifest),"manifest":str(Path(args.figures)/"manifest.json")}))
