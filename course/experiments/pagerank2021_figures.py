"""PageRank figures read only the numerical packets produced by pagerank2021."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import FuncFormatter,NullFormatter
from PIL import Image

font_file=next((p for p in [Path("C:/Windows/Fonts/msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
if font_file:
    font=FontProperties(fname=str(font_file))
    plt.rcParams["font.family"]=[font.get_name(),"DejaVu Sans"]
plt.rcParams.update({"font.size":12,"axes.titlesize":14,"axes.labelsize":12,
                     "axes.unicode_minus":False,"mathtext.fontset":"stix",
                     "figure.facecolor":"#f8fafc","axes.facecolor":"white","savefig.facecolor":"#f8fafc"})
BLUE="#2369bd";ORANGE="#d97816";GREEN="#237c5e";RED="#bb414d";PURPLE="#7756a6";GRAY="#596579"
COLORS=[BLUE,ORANGE,GREEN,RED,PURPLE,"#32818d","#986836","#437145"]

def a(p,k):return np.array(p["arrays"][k],dtype=float)
def v(p,k):return a(p,k).reshape(-1)
def nice(x):
    if abs(float(x))<1e-14:return "0"
    if abs(float(x)-round(float(x)))<1e-10:return str(round(float(x)))
    return f"{float(x):.4g}"
def finish(fig,title):
    fig.suptitle(title,fontsize=18,fontweight="bold",y=.985)
    fig.tight_layout(rect=(.01,.01,.99,.91),pad=1.5)
    return fig
def table(ax,p,key,title,header=None):
    values=p.get("exact",{}).get(key,[[nice(x) for x in row] for row in a(p,key)])
    if max((len(str(x)) for row in values for x in row),default=0)>16:
        values=[[nice(x) for x in row] for row in a(p,key)]
    ax.axis("off");ax.set_title(title,pad=12)
    if not values or not values[0]:
        ax.text(.5,.45,"沒有項目",ha="center",va="center",color=GRAY);return
    rows=len(values);cols=len(values[0])
    tb=ax.table(cellText=values,colLabels=header,cellLoc="center",bbox=[.025,.04,.95,.79])
    tb.auto_set_font_size(False);tb.set_fontsize(max(8,min(14,94/max(rows+bool(header),cols,7))))
    for (r,c),cell in tb.get_celld().items():
        cell.set_edgecolor("#dce3ed");cell.set_facecolor("#eef4fc" if (r+c)%2==0 else "white")
        cell.set_text_props(color="#182438")
def grid(ax):
    ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True)
def axis_scores(ax,series,names=None,title="",offset=0):
    n=len(series[0][1]);pos=np.arange(n);w=.76/len(series)
    for j,(label,values,color) in enumerate(series):
        bars=ax.bar(pos+(j-(len(series)-1)/2)*w,values,w,color=color,label=label)
        if n<=12 and len(series)<=2:
            for i,(bar,value) in enumerate(zip(bars,values)):
                anchor=max(float(item[1][i]) for item in series)
                ax.annotate(f"{value:.3f}",(bar.get_x()+bar.get_width()/2,anchor),xytext=(0,4+12*j),textcoords="offset points",ha="center",fontsize=9)
    ax.set_xticks(pos,names if names is not None else [str(i+offset) for i in pos])
    ax.set_xlabel("網頁 ID");ax.set_ylabel("分數");ax.set_title(title)
    ymax=max(float(np.max(s[1])) for s in series);ax.set_ylim(0,max(1e-5,ymax*(1.50 if len(series)>1 else 1.32)))
    if len(series)>1:ax.legend(fontsize=9,loc="upper center",ncols=min(2,len(series)))
    grid(ax)
def smart_scale(ax,series):
    vals=np.concatenate([np.asarray(x,dtype=float).reshape(-1) for x in series])
    if len(vals) and np.all(vals>0) and vals.max()/vals.min()>80:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:.1g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
def history_lines(ax,H,title,offset=0):
    H=np.asarray(H);k=np.arange(len(H));groups=[]
    for j in range(H.shape[1]):
        found=next((g for g in groups if np.array_equal(H[:,g[0]],H[:,j])),None)
        if found is None:groups.append([j])
        else:found.append(j)
    for group in groups:
        j=group[0];label="ID "+",".join(str(i+offset) for i in group)
        ax.plot(k,H[:,j],lw=2,color=COLORS[j%len(COLORS)],marker="o" if len(H)<=8 else None,label=label)
    ymax=float(np.max(H));ymin=float(np.min(H))
    ax.set_ylim(min(0,ymin-.03),ymax+max(.35*ymax,.06))
    ax.set_xlabel("更新次數 k");ax.set_ylabel("分數");ax.set_title(title);grid(ax)
    ax.legend(fontsize=10,ncols=min(len(groups),3),loc="upper center")

def network(ax,B,title,offset=0,scores=None):
    B=np.asarray(B);n=len(B)
    if n==4:pos=np.array([[-.85,.8],[-.85,-.8],[.85,.8],[.85,-.8]])
    else:
        theta=np.pi/2+2*np.pi*np.arange(n)/n;pos=np.column_stack([np.cos(theta),np.sin(theta)])
    for i,j in zip(*np.nonzero(B)):
        if i==j:
            x,y=pos[i]
            patch=FancyArrowPatch((x-.12,y+.1),(x+.12,y+.1),connectionstyle="arc3,rad=-1.8",arrowstyle="-|>",mutation_scale=13,color=GRAY,lw=1.7,zorder=1)
        else:
            patch=FancyArrowPatch(pos[j],pos[i],connectionstyle="arc3,rad="+(".14" if B[j,i] else "0"),
                                  arrowstyle="-|>",mutation_scale=15,shrinkA=22,shrinkB=22,color=GRAY,lw=1.7,zorder=1)
        ax.add_patch(patch)
    sizes=np.full(n,850.) if scores is None else 650+1800*np.asarray(scores)/max(1,n/3)
    for i,(x,y) in enumerate(pos):
        ax.scatter(x,y,s=sizes[i],color=COLORS[i%len(COLORS)],edgecolors="white",linewidths=1.5,zorder=3)
        ax.text(x,y,str(i+offset),ha="center",va="center",color="white",fontweight="bold",fontsize=14,zorder=4)
    ax.set_xlim(-1.6,1.6);ax.set_ylim(-1.55,1.6);ax.set_aspect("equal");ax.axis("off");ax.set_title(title,pad=12)

def incoming(p):
    fig,axs=plt.subplots(1,2,figsize=(11,4.8))
    network(axs[0],a(p,"B"),"箭頭 j → i：由來源走到目的")
    table(axs[1],p,"B","B 的列是目的 i，欄是來源 j")
    return finish(fig,"incoming lists：先把每一條箭頭放對位置")
def columns(p):
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.6))
    table(axs[0],p,"A","每一欄除以該頁的出連結數")
    C=a(p,"first_step_contributions");x=np.arange(len(C));bottom=np.zeros(len(C))
    for j in range(C.shape[1]):
        axs[1].bar(x,C[:,j],bottom=bottom,color=COLORS[j%8],label=f"來源 {j}")
        bottom+=C[:,j]
    tele=v(p,"teleport_contribution");axs[1].bar(x,tele,bottom=bottom,color="#d5dce6",label="隨機跳轉")
    axs[1].set_xticks(x,[str(i) for i in x]);axs[1].set_xlabel("接收分數的網頁 ID");axs[1].set_ylabel("第一次更新後的分數")
    axs[1].set_title("各來源的貢獻，加上隨機跳轉")
    axs[1].legend(ncols=2,fontsize=9);grid(axs[1])
    return finish(fig,"分數沿著欄送出，再在每一列相加")
def first_step(p):
    fig,axs=plt.subplots(1,3,figsize=(12.5,4.6))
    table(axs[0],p,"first_step_contributions","沿連結分出去的貢獻")
    table(axs[1],p,"teleport_contribution","每頁收到的隨機跳轉")
    table(axs[2],p,"first_step","兩者相加的第一次更新")
    return finish(fig,"把一次更新攤開：每一項都找得到來源")
def original(p):
    fig,axs=plt.subplots(1,2,figsize=(11,4.8))
    network(axs[0],a(p,"B"),"原課四個網頁：編號 1 到 4",offset=1)
    axis_scores(axs[1],[("固定點",v(p,"fixed"),BLUE)],title="總和設為 1：分數是 (12,4,9,6)/31",offset=1)
    return finish(fig,"同樣在收連結，得到的票卻有不同重量")
def stationary(p):
    fig,axs=plt.subplots(1,2,figsize=(11,4.8))
    table(axs[0],p,"rref","(A−I)x=0，再加上分數總和=1")
    table(axs[1],p,"fixed","求出的固定分數")
    return finish(fig,"特徵向量的倍數，用總和 1 固定下來")
def damping_matrix(p):
    fig,axs=plt.subplots(1,3,figsize=(12.5,4.7))
    table(axs[0],p,"A","只沿連結的 A")
    table(axs[1],p,"G","G = dA + (1−d)p1ᵀ")
    axis_scores(axs[2],[("起點",v(p,"initial"),ORANGE),("固定點",v(p,"fixed"),BLUE)],title=f"d = {p['info']['d']}")
    return finish(fig,"每個網頁都留下一點被隨機選到的機會")
def orientation(p):
    fig,axs=plt.subplots(1,3,figsize=(13,4.7))
    table(axs[0],p,"A_correct","正確：row i 列出連進 i 的來源")
    table(axs[1],p,"A_reversed","把方向看反後的另一張網路")
    axis_scores(axs[2],[("正確",v(p,"correct_fixed"),BLUE),("看反",v(p,"reversed_fixed"),ORANGE)],title="固定分數跟著改變")
    return finish(fig,"方向弄反，矩陣照樣能算出一個答案")
def dangling(p):
    fig,axs=plt.subplots(1,2,figsize=(11,4.7))
    x=np.arange(len(v(p,"leaky_mass")))
    for key,label,color in [("leaky_mass","空欄維持為零",RED),("repaired_mass","空欄補成跳轉分布",BLUE)]:
        axs[0].plot(x,v(p,key),marker="o" if len(x)<=15 else None,lw=2,color=color,label=label)
    axs[0].set_xlabel("更新次數");axs[0].set_ylabel("全部分數的總和");axs[0].set_ylim(0,1.08);axs[0].legend(fontsize=10);grid(axs[0])
    axs[0].set_title("漏掉懸空頁時，分數逐步流失")
    axis_scores(axs[1],[("未補",a(p,"leaky_history")[-1],RED),("補好",a(p,"repaired_history")[-1],BLUE)],title="相同步數後的分數")
    return finish(fig,"沒有出連結的那一欄，要把分數繼續送出去")
def closed(p):
    fig,axs=plt.subplots(1,3,figsize=(12.5,4.8))
    table(axs[0],p,"family",f"無跳轉的固定分數，θ={p['info']['theta']}")
    history_lines(axs[1],a(p,"from_uniform_damped"),"從均勻起點出發")
    history_lines(axs[2],a(p,"from_family_damped"),"從原本的封閉群分數出發")
    return finish(fig,"加入跳轉後，兩種起點會走向同一個固定點")
def cycle(p):
    fig,axs=plt.subplots(1,2,figsize=(11,4.6))
    history_lines(axs[0],a(p,"history"),f"兩頁輪流互連，d={p['info']['d']}")
    x=np.arange(len(a(p,"history")));deviation=a(p,"history")[:,0]-.5
    axs[1].plot(x,deviation,color=BLUE,marker="o",lw=1.5);axs[1].axhline(0,color=GRAY,lw=1)
    axs[1].set_xlabel("更新次數");axs[1].set_ylabel("第 0 頁分數 − 1/2");axs[1].set_title("觀察交替方向與振幅");grid(axs[1])
    return finish(fig,"有唯一固定點時，還要看迭代的軌跡")
def cycle_compare(packets):
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.7))
    for ax,p in zip(axs,packets):
        history_lines(ax,a(p,"history"),f"d={p['info']['d']}")
    return finish(fig,"兩頁互跳：純連結來回擺動，加入跳轉後振幅縮小")
def contraction(p):
    fig,axs=plt.subplots(1,2,figsize=(12,4.8));k=v(p,"step")
    left=[v(p,"distance"),v(p,"pair_bound")]
    axs[0].plot(k,left[0],lw=2,color=BLUE,label="兩個起點的實際距離",marker="o" if len(k)==1 else None,markersize=9,markerfacecolor="none")
    axs[0].plot(k,left[1],"--",lw=2,color=ORANGE,label="dᵏ × 初始距離",marker="x" if len(k)==1 else None,markersize=6)
    right=[v(p,"actual_error"),v(p,"residual_bound"),v(p,"universal_bound")]
    for y,style,color,label in zip(right,["-","--",":"],[BLUE,GREEN,ORANGE],["實際誤差","殘差 ÷ (1−d)","2dᵏ"]):
        axs[1].plot(k,y,style,lw=2,color=color,label=label,marker="o" if len(k)<5 else None)
    for ax,ys,title in [(axs[0],left,"不同起點會靠攏"),(axs[1],right,"不需要先知道答案的誤差界")]:
        smart_scale(ax,ys);ax.set_xlabel("更新次數");ax.set_ylabel("L1 距離");ax.set_title(title);ax.legend(fontsize=10);grid(ax)
    return finish(fig,"每次最多留下 d 倍的差距")
def damping_sweep(p):
    scores=a(p,"scores");ds=p["info"]["d_values"];fig,ax=plt.subplots(figsize=(10.5,4.8))
    axis_scores(ax,[(f"d={ds[j]}",scores[j],COLORS[j%8]) for j in range(len(ds))],title="相同連結，不同 d")
    return finish(fig,"d 越大，沿連結走越久才隨機跳轉")
def personalized(p):
    fig,axs=plt.subplots(1,2,figsize=(11,4.7))
    axis_scores(axs[0],[("跳轉分布 p",v(p,"p"),ORANGE)],title="在這裡指定想偏好的網頁")
    axis_scores(axs[1],[("固定分數",v(p,"fixed"),BLUE)],title="偏好也會沿後續連結傳下去")
    return finish(fig,"個人化 PageRank：改跳轉分布，再觀察整張網路")
def duplicates(p):
    fig,axs=plt.subplots(1,3,figsize=(12.5,4.7))
    table(axs[0],p,"raw_counts","同一來源在串列出現的次數")
    table(axs[1],p,"B","官方 starter 用 0/1 記錄連結")
    axis_scores(axs[2],[("二元連結",v(p,"binary_fixed"),BLUE),("按次數加權",v(p,"count_weighted_fixed"),ORANGE)],title="兩種模型的分數")
    return finish(fig,"同一條連結重複寫兩次，官方模型仍只記一次")
def link_change(p):
    fig,axs=plt.subplots(1,3,figsize=(12,4.7))
    table(axs[0],p,"changed_column_before",f"來源 {p['info']['source']}：原本分法")
    table(axs[1],p,"changed_column_after","切換一條連結後的分法")
    axis_scores(axs[2],[("改前",v(p,"fixed_before"),BLUE),("改後",v(p,"fixed_after"),ORANGE)],title="整張網路重新平衡")
    return finish(fig,"改一條連結，該來源送出的每一份都會重分")
def target_search(p):
    C=a(p,"candidates");masks=a(p,"edit_masks").astype(int)
    order=np.lexsort((np.arange(len(C)),C[:,0],C[:,2]))[:min(12,len(C))]
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    labels=["∅" if not row.any() else ",".join(map(str,np.flatnonzero(row))) for row in masks[order]]
    x=np.arange(len(order))
    axs[0].bar(x,C[order,1],color=[GREEN if i==p["info"]["best_index"] else BLUE for i in order])
    target=float(__import__("fractions").Fraction(p["info"]["target_score"]))
    axs[0].axhline(target,color=ORANGE,ls="--",label=f"目標 {target:g}")
    axs[0].set_xticks(x,labels,rotation=45,ha="right");axs[0].set_xlabel("切換連進目標頁的來源 ID");axs[0].set_ylabel("目標頁的分數");axs[0].legend(fontsize=10)
    axs[0].set_title(f"最接近的 {len(order)} 組；完整保存 {len(C)} 組")
    axs[1].scatter(C[:,0],C[:,2],color=BLUE,s=45,alpha=.7)
    best=p["info"]["best_index"];axs[1].scatter(C[best,0],C[best,2],color=GREEN,s=90,label="最近的一組")
    axs[1].set_xlabel("改動條數");axs[1].set_ylabel("與目標分數的絕對差");axs[1].set_title("改更多條，也可能離目標更遠")
    axs[1].set_xticks(np.unique(C[:,0]));axs[1].legend(fontsize=10);grid(axs[0]);grid(axs[1])
    return finish(fig,"在本機重現 bonus 的改連結想法")
def sparse(p):
    fig,axs=plt.subplots(1,2,figsize=(11,4.6))
    H=a(p,"sparse_history");history_lines(axs[0],H,"按連結累加得到的分數")
    diff=np.max(np.abs(a(p,"difference")),axis=1);axs[1].plot(np.arange(len(diff)),diff,color=GREEN,marker="o" if len(diff)<8 else None)
    if np.all(diff==0):axs[1].set_ylim(-1e-15,1e-15)
    axs[1].set_xlabel("更新次數");axs[1].set_ylabel("與矩陣乘法的最大分量差")
    axs[1].set_title(f"{p['info']['unique_edges']} 條連結；完整矩陣 {p['info']['dense_entries']} 格");grid(axs[1])
    return finish(fig,"相同的更新，可以沿著現有連結逐項累加")
def monte_carlo(p):
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.8))
    axis_scores(axs[0],[("固定分數",v(p,"fixed"),BLUE),("實際造訪比例",v(p,"frequencies"),ORANGE)],title=f"保留 {p['info']['visits']:,} 次造訪")
    axs[1].plot(v(p,"checkpoints"),v(p,"error_l1"),color=GREEN,marker="o" if len(v(p,"checkpoints"))<10 else None)
    axs[1].set_xscale("log");axs[1].xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}"));axs[1].xaxis.set_minor_formatter(NullFormatter())
    axs[1].set_xlabel("累積造訪次數");axs[1].set_ylabel("造訪比例與固定點的 L1 差");axs[1].set_title("抽樣誤差會起伏");grid(axs[1])
    return finish(fig,"把隨機漫遊者真的放進網路裡走一遍")
def permutation(p):
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.7))
    table(axs[0],p,"P","新 ID 每列挑出原本哪一頁")
    original=v(p,"original_score");order=p["info"]["order"]
    axis_scores(axs[1],[("原分數依新順序排列",original[order],BLUE),("重新計算",v(p,"permuted_score"),ORANGE)],
                names=[f"新{i}\n原{j}" for i,j in enumerate(order)],title="換標號後，分數跟著網頁走")
    return finish(fig,"PAPᵀ 只是同一張網路換了一套名字")
def sensitivity(p):
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.8));t=v(p,"mix_grid");curve=a(p,"curve")
    for j in range(curve.shape[1]):axs[0].plot(t,curve[:,j],color=COLORS[j%8],lw=2,label=f"ID {j}")
    axs[0].set_xlabel("指定來源改走目標頁的混合比例");axs[0].set_ylabel("固定分數");axs[0].set_title("改一欄，也會影響其他網頁");axs[0].legend(fontsize=10);grid(axs[0])
    d1=v(p,"derivative");d2=v(p,"central_difference");x=np.arange(len(d1))
    axs[1].bar(x-.17,d1,.34,color=BLUE,label="解析導數");axs[1].bar(x+.17,d2,.34,color=ORANGE,label="中央差分")
    axs[1].axhline(0,color=GRAY,lw=1);axs[1].set_xticks(x);axs[1].set_xlabel("網頁 ID");axs[1].set_ylabel("分數對混合比例的變化率")
    axs[1].set_title(f"在 mix={p['info']['mix']} 比較");axs[1].legend(fontsize=10);grid(axs[1])
    return finish(fig,"用線性方程式追蹤 PageRank 的敏感度")
def defective(p):
    fig,axs=plt.subplots(2,2,figsize=(11,8))
    table(axs[0,0],p,"D","D：每一欄總和為 1")
    table(axs[0,1],p,"N_squared","N² = 0")
    table(axs[1,0],p,"D_squared","D² = J：兩步已到均勻分布")
    history_lines(axs[1,1],a(p,"history"),f"λ=0 的特徵空間維度 {p['info']['zero_geometric_multiplicity']}")
    return finish(fig,"看迭代本身：這個矩陣兩步就到固定點")
def waiting(p):
    fig,axs=plt.subplots(1,2,figsize=(11,4.6));k=v(p,"k")
    axs[0].bar(k,v(p,"probability"),color=BLUE);axs[0].set_xlabel("連續沿連結的步數 K");axs[0].set_ylabel("P(K=k)")
    axs[0].set_title("下一次跳轉前，剛好走 k 步")
    axs[1].plot(k,v(p,"tail"),color=ORANGE,lw=2,marker="o" if len(k)<10 else None)
    axs[1].set_xlabel("k");axs[1].set_ylabel("P(K≥k)");axs[1].set_title(f"平均先走 {nice(v(p,'expected_follow_moves')[0])} 步連結")
    for ax in axs:grid(ax)
    return finish(fig,f"d={p['info']['d']}：每一步重新決定沿連結或跳轉")
def bonus(p):
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),gridspec_kw={"width_ratios":[2.1,1]});full=a(p,"all_ranks");sel=a(p,"selected");ax=axs[0]
    ax.plot(full[:,0],full[:,1],color=BLUE);ax.scatter(sel[:,0],sel[:,1],color=ORANGE,s=50)
    ax.set_xlabel("該回合名次 i");ax.set_ylabel("原頁公式算出的百分點");ax.set_ylim(.35,2.15);grid(ax)
    axs[1].axis("off");axs[1].set_title("選定名次與百分點")
    rows=[[str(int(r)),f"{y:.6f}"] for r,y in sel]
    t=axs[1].table(cellText=rows,colLabels=["名次 i","百分點"],cellLoc="center",colLoc="center",loc="center",bbox=[.03,.2,.94,.6])
    t.auto_set_font_size(False);t.set_fontsize(12)
    for (r,c),cell in t.get_celld().items():
        cell.set_edgecolor("#d7dde6")
        if r==0:cell.set_facecolor(BLUE);cell.get_text().set_color("white")
        else:cell.set_facecolor("#fff6e7" if r%2 else "white")
    return finish(fig,"歷史 bonus 公式：先代入端點確認規則")
def official(p):
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    order=v(p,"ranking").astype(int)[:12];scores=v(p,"scores")
    yy=np.arange(len(order));axs[0].barh(yy,scores[order],color=BLUE,height=.72)
    axs[0].set_yticks(yy,[str(i) for i in order]);axs[0].invert_yaxis()
    maximum=float(scores[order].max());axs[0].set_xlim(0,max(maximum*1.25,1e-8))
    for row,score in enumerate(scores[order]):
        axs[0].annotate(f"{score:.6f}",(score,row),xytext=(5,0),textcoords="offset points",va="center",fontsize=9)
    axs[0].set_xlabel("PageRank");axs[0].set_ylabel("依排名排列的網頁 ID")
    axs[0].set_title(p["info"]["name"]+"：前 12 名");axs[0].grid(axis="x",alpha=.18);axs[0].set_axisbelow(True)
    axs[1].scatter(v(p,"indegree"),scores,s=22,color=GREEN,alpha=.65)
    for j in order[:3]:axs[1].annotate(str(j),(v(p,"indegree")[j],scores[j]),xytext=(5,5),textcoords="offset points",fontsize=10)
    axs[1].set_xlabel("收到幾個連結");axs[1].set_ylabel("PageRank");axs[1].set_title(f"{p['info']['n']} 個網頁，{p['info']['unique_edges']} 條連結");grid(axs[1])
    return finish(fig,"完整官方測資：比較入連結數與最後分數")
def sparsity(p):
    fig,axs=plt.subplots(1,2,figsize=(11.5,5))
    E=a(p,"edges_target_source")
    axs[0].scatter(E[:,1],E[:,0],s=3,color=BLUE);n=p["info"]["n"]
    axs[0].set_xlim(-1,n);axs[0].set_ylim(n,-1);axs[0].set_aspect("equal");axs[0].set_xlabel("來源 j（欄）");axs[0].set_ylabel("目的 i（列）")
    axs[0].set_title(p["info"]["name"]+"：只有現有連結的位置有值")
    err=v(p,"error_l1");k=np.arange(len(err));bound=2*float(__import__("fractions").Fraction(p["info"]["d"]))**k
    axs[1].plot(k,err,lw=2,color=BLUE,label="實際 L1 誤差");axs[1].plot(k,bound,"--",color=ORANGE,label="通用界 2dᵏ")
    smart_scale(axs[1],[err,bound]);axs[1].set_xlabel("更新次數");axs[1].set_ylabel("L1 距離");axs[1].set_title(f"{p['info']['steps']} 次更新與直接解固定點比較");axs[1].legend(fontsize=10);grid(axs[1])
    return finish(fig,"稀疏連結與迭代：300 個網頁完整算一次")
def certificate(p):
    C=a(p,"certificates");fig,axs=plt.subplots(1,2,figsize=(11.5,4.8))
    axs[0].plot(C[:,0],C[:,4],color=BLUE,lw=2,label="實際 L1 誤差",marker="o" if len(C)==1 else None,markersize=9,markerfacecolor="none")
    axs[0].plot(C[:,0],C[:,3],"--",color=GREEN,lw=2,label="殘差給出的 L1 界",marker="x" if len(C)==1 else None,markersize=6)
    smart_scale(axs[0],[C[:,4],C[:,3]]);axs[0].set_xlabel("更新次數");axs[0].set_ylabel("L1 距離");axs[0].set_title("可算出的界，蓋住未知誤差");axs[0].legend(fontsize=10)
    if len(v(p,"fixed"))==1:
        axs[1].axis("off")
        axs[1].set_title("這張網路只有一頁")
        axs[1].text(.5,.57,"ID 0 是唯一頁面，直接為第一名。",ha="center",va="center",transform=axs[1].transAxes,fontsize=15,color=BLUE)
        axs[1].text(.5,.40,f"固定分數：{v(p,'fixed')[0]:g}",ha="center",va="center",transform=axs[1].transAxes,fontsize=13)
    else:
        axs[1].plot(C[:,0],C[:,1],color=BLUE,lw=2,marker="o",label="目前前兩名分數差")
        axs[1].plot(C[:,0],C[:,3],"--",color=GREEN,lw=2,label="L1 誤差界",marker="x" if len(C)==1 else None)
        good=C[:,5]>0;axs[1].scatter(C[good,0],C[good,1],s=70,color=ORANGE,zorder=4,label="已足以判定第一名")
        axs[1].set_xlabel("更新次數");axs[1].set_ylabel("分數差／誤差界");axs[1].set_title("前兩名差距大於誤差界時，第一名確定");axs[1].legend(fontsize=9)
        grid(axs[1])
    grid(axs[0])
    return finish(fig,"分數還有誤差，也能量化排名是否已穩定")
def indegree(p):
    fig,axs=plt.subplots(1,2,figsize=(11,4.7));x=np.arange(len(v(p,"indegree")))
    axs[0].bar(x,v(p,"indegree"),color=ORANGE);axs[0].set_xticks(x);axs[0].set_xlabel("網頁 ID");axs[0].set_ylabel("入連結數");axs[0].set_title("先只數收到幾條連結");grid(axs[0])
    axis_scores(axs[1],[("PageRank",v(p,"fixed"),BLUE)],title="再把來源分數與出連結數一起算進去")
    return finish(fig,"連結數相同，也可能得到不同分數")

RENDERERS={"incoming":incoming,"columns":columns,"first_step":first_step,"original":original,"stationary":stationary,
 "damping_matrix":damping_matrix,"orientation":orientation,"dangling":dangling,"closed":closed,"cycle":cycle,
 "cycle_compare":cycle_compare,"contraction":contraction,"damping_sweep":damping_sweep,"personalized":personalized,
 "duplicates":duplicates,"link_change":link_change,"target_search":target_search,"sparse":sparse,"monte_carlo":monte_carlo,
 "permutation":permutation,"sensitivity":sensitivity,"defective":defective,"waiting":waiting,"bonus":bonus,"official":official,
 "sparsity":sparsity,"certificate":certificate,"indegree":indegree}

META=[
 ("01-incoming","homework_example","incoming","作業範例的箭頭與二元連結矩陣一起看：第 i 列列出連進 i 的來源；箭頭從第 j 頁走到第 i 頁。","四個 ID 0 到 3 的有向網頁與 B 矩陣；包含官方範例保留的自連結。"),
 ("02-column-contributions","homework_example","columns","每一欄先分好來源網頁的分數，再把各欄的貢獻累加到目的網頁。灰色部分是本次隨機跳轉。","欄隨機矩陣 A 與第一次更新的來源貢獻堆疊柱圖。"),
 ("03-first-update","homework_example","first_step","從每頁 1/4 開始、d=0.85，第一次更新得到 (1/4,57/160,23/160,1/4)。","第一次更新的精確來源貢獻、隨機跳轉向量與總和。"),
 ("04-four-page-scores","four_undamped","original","原課四頁範例的分數比例是 12:4:9:6；總和設為 1 後，依序是第 1、3、4、2 頁。圖中沿用原課的 1 到 4 編號。","原課四頁有向網路與固定分數 (12,4,9,6)/31。"),
 ("05-stationary-rref","four_undamped","stationary","把 Ax=x 改寫成 (A−I)x=0，再添上總和 1，消去後就能直接讀出四個分數。","加上總和條件的 RREF 與四頁固定分數。"),
 ("06-google-matrix","homework_example","damping_matrix","連結矩陣的零格也分到 0.15/4；右邊比較均勻起點和重新平衡後的固定分數。","A、Google 矩陣 G，以及四頁起始分數與固定分數。"),
 ("07-direction","orientation","orientation","把 incoming 當成 outgoing，等於把每一條箭頭反轉。右圖顯示兩張不同網路各自算出的分數。","正確與反向的轉移矩陣，及其不同的固定分數。"),
 ("08-dangling","dangling","dangling","0→1→2 的第 2 頁沒有出連結。讓它的分數平均送回三頁，總和就維持在 1。","未補與已補懸空欄的總分軌跡，以及相同步數後的分數。"),
 ("09-closed-classes","closed_classes","closed","原本兩個互不相通的群可以各保留任意一份總分。加入隨機跳轉後，兩種起點逐步走向同一個固定點。","五頁範例的固定點家族，以及兩種起點加入跳轉後的迭代。"),
 ("10-cycle",["cycle_undamped","cycle_damped"],"cycle_compare","兩頁互連從 (1,0) 出發：d=1 時來回交換，d=0.85 時每次擺動的振幅縮小。","同一個二頁週期網路在 d=1 與 d=0.85 下的兩條分數軌跡。"),
 ("11-contraction","contraction","contraction","左圖追蹤兩種起點的差距；右圖把實際誤差、殘差給出的界和通用的 2dᵏ 並排。","實際 L1 差距與收縮界，以及固定點誤差和兩種誤差上界。"),
 ("12-damping-sweep","damping_sweep","damping_sweep","同一張四頁網路，分別用 d=0、0.5、0.85、0.99。d=0 時完全由均勻跳轉分布決定。","四種阻尼參數算出的四頁固定分數。"),
 ("13-personalized","personalized","personalized","跳轉時偏好第 0 頁，分數接著會沿它的連結送到其他頁。右圖是整張網路重新平衡後的結果。","跳轉分布 (0.7,0.1,0.1,0.1) 與得到的個人化 PageRank。"),
 ("14-duplicates","duplicates","duplicates","官方 starter 對 B[i,j] 寫入 1，所以同一條連結重複出現仍算一條；若把次數當權重，就改了模型。","原始連結次數、去重後二元矩陣，以及兩種模型的固定分數。"),
 ("15-link-change","link_change","link_change","新增 2→0 後，第 2 頁原本給各目的地的比例重新分配；其他頁的分數也跟著重新平衡。","改動前後第 2 欄與四頁固定分數。"),
 ("16-target-search","target_search","target_search","本機列出最多切換兩條 incoming links 的 11 種做法，比較第 0 頁的分數距離目標 0.3 多遠。","各連結切換組合的目標頁分數與絕對誤差，標出距離最小的一組。"),
 ("17-sparse-update","dense_sparse","sparse","按現有連結累加，和完整矩陣乘法得到相同的更新；右側差值只剩浮點運算順序造成的微小差異。","連結累加的分數軌跡，以及和矩陣乘法的逐步最大分量差。"),
 ("18-random-surfer","monte_carlo","monte_carlo","丟掉起始的 200 步後，累積 30,000 次造訪。抽樣比例接近固定分數，誤差沿途會有起伏。","固定分數與模擬造訪比例，以及造訪次數增加時的 L1 誤差。"),
 ("19-permutation","permutation","permutation","把原頁 2、0、3、1 依序叫作新頁 0、1、2、3，分數會跟著同一個網頁換位置。","置換矩陣 P，與依新順序排列的原分數及重新計算結果。"),
 ("20-sensitivity","sensitivity","sensitivity","逐漸讓來源第 2 頁偏向第 0 頁，觀察四頁分數怎麼動。右圖用中央差分核對解析導數。","混合比例與固定分數的曲線，及在 1/3 處的解析導數、中央差分比較。"),
 ("21-defective","defective","defective","這個正的欄隨機矩陣在 λ=0 只有一個獨立特徵向量；算出 D²=J 後，任何機率起點兩步都到均勻分布。","D、N²=0、D²=J，以及兩步到固定點的分數軌跡。"),
 ("22-official-one","official_1","official","summary1 的完整 300 頁網路做 50 次更新，排名逐項吻合官方答案。右圖顯示入連結數相同時，分數仍有很大差異。","官方測資 summary1 前 12 名與全部 300 頁的入連結數、PageRank 散點圖。"),
 ("23-official-two","official_2","sparsity","summary2 只有 1,771 條連結。右圖直接比較每次更新和解線性方程式得到的固定點。","summary2 的稀疏連結位置，以及實際迭代誤差與 2dᵏ 上界。"),
 ("24-ranking-certificate","ranking_certificate","certificate","當目前前兩名的差距大於 L1 誤差界，第一名已能確定。橘點標出這個條件成立的步數。","迭代誤差、殘差誤差界、前兩名分數差與已通過的第一名判定。"),
 ("25-indegree","indegree_example","indegree","先數連結，再算來源的權重和分票方式；相同的入連結數，得到的 PageRank 可以不同。","五頁網路的入連結數與固定分數分開比較。"),
 ("26-waiting","waiting","waiting","d=0.85 時，下一次隨機跳轉前，平均先沿連結走 0.85/0.15≈5.67 步。","連續沿連結步數的幾何分布與尾端機率。")
]

def render_all(document,out="assets/diagrams/pagerank-homework-2021"):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);records=[]
    for stem,key,renderer,caption,alt in META:
        packet=[document["cases"][k] for k in key] if isinstance(key,list) else document["cases"][key]
        fig=RENDERERS[renderer](packet);path=out/(stem+".png");fig.savefig(path,dpi=140,bbox_inches="tight");plt.close(fig)
        with Image.open(path) as im:w,h=im.size
        records.append({"path":path.as_posix(),"width":w,"height":h,"kind":"computed_figure","data_case":key,
                        "renderer":renderer,"caption":"本講實算："+caption,"alt":alt})
    (out/"manifest.json").write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return records
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--data",default="experiments/output/pagerank-homework-2021/main/calculations.json")
    ap.add_argument("--out",default="assets/diagrams/pagerank-homework-2021");args=ap.parse_args()
    document=json.loads(Path(args.data).read_text(encoding="utf-8"));records=render_all(document,args.out)
    print(json.dumps({"figures":len(records),"out":args.out},ensure_ascii=False))
