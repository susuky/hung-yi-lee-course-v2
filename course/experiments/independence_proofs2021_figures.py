"""Figures for the independence tutorial; all plotted values come from saved packets."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Polygon
from PIL import Image

font_file=next((p for p in [Path("C:/Windows/Fonts/msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
if font_file:
    plt.rcParams["font.family"]=[FontProperties(fname=str(font_file)).get_name(),"DejaVu Sans"]
plt.rcParams.update({"font.size":12,"axes.titlesize":14,"axes.labelsize":12,
    "axes.unicode_minus":False,"mathtext.fontset":"stix","figure.facecolor":"#f8fafc",
    "axes.facecolor":"white","savefig.facecolor":"#f8fafc"})
BLUE="#2369bd";ORANGE="#d97816";GREEN="#237c5e";RED="#bb414d";PURPLE="#7756a6";GRAY="#596579"
COLORS=[BLUE,ORANGE,GREEN,RED,PURPLE,"#32818d","#986836"]

def a(p,key):
    return np.asarray(p["arrays"][key],dtype=float).reshape(p["shapes"][key])
def e(p,key):
    return p["exact"][key]
def scalar(p,key):
    return p["exact"][key][0][0]
def finish(fig,title):
    fig.suptitle(title,fontsize=18,fontweight="bold",y=.985)
    fig.tight_layout(rect=(.01,.01,.99,.91),pad=1.6)
    return fig
def grid(ax):
    ax.grid(alpha=.18);ax.set_axisbelow(True)
def table_values(ax,values,title,header=None,empty="沒有自由方向"):
    ax.axis("off");ax.set_title(title,pad=12)
    if not values or not values[0]:
        ax.text(.5,.46,empty,ha="center",va="center",fontsize=15,color=GREEN)
        return
    nr=len(values)+bool(header);nc=len(values[0])
    tb=ax.table(cellText=values,colLabels=header,cellLoc="center",bbox=[.025,.09,.95,.70])
    tb.auto_set_font_size(False);tb.set_fontsize(max(8,min(14,95/max(nr,nc,7))))
    for (r,c),cell in tb.get_celld().items():
        cell.set_edgecolor("#dce3ed")
        if header and r==0:
            cell.set_facecolor(BLUE);cell.set_text_props(color="white")
        else:
            cell.set_facecolor("#eef4fc" if (r+c)%2==0 else "white")
            cell.set_text_props(color="#182438")
def table(ax,p,key,title,header=None,empty="沒有自由方向"):
    table_values(ax,e(p,key),title,header,empty)
def vector_text(values):
    return "("+", ".join(str(row[0]) for row in values)+")"
def label_groups(M,labels):
    groups=[]
    for j in range(M.shape[1]):
        group=next((g for g in groups if np.array_equal(M[:,g[0]],M[:,j])),None)
        if group is None:groups.append([j])
        else:group.append(j)
    return [(g[0]," = ".join(labels[j] for j in g)) for g in groups]
def vectors(fig,position,M,title,labels=None,empty="只剩零向量"):
    M=np.asarray(M,dtype=float)
    n,k=M.shape
    labels=labels or [f"u{j+1}" for j in range(k)]
    if n>3:
        ax=fig.add_subplot(position)
        table_values(ax,[[f"{x:g}" for x in row] for row in M],title,header=labels,empty=empty)
        return ax
    ax=fig.add_subplot(position,projection="3d" if n==3 else None)
    ax.set_title(title,pad=13)
    if k==0:
        ax.axis("off");ax.text2D(.5,.5,empty,ha="center",transform=ax.transAxes) if n==3 else ax.text(.5,.5,empty,ha="center",transform=ax.transAxes)
        return ax
    points=np.column_stack([np.zeros(n),M])
    lo=points.min(axis=1);hi=points.max(axis=1);span=np.maximum(hi-lo,1.0)
    groups=label_groups(M,labels)
    if n==3:
        for j,label in groups:
            vec=M[:,j];color=COLORS[j%len(COLORS)]
            if np.any(vec):
                ax.quiver(0,0,0,*vec,color=color,linewidth=2.4,arrow_length_ratio=.12,label=label)
            else:
                ax.scatter([0],[0],[0],color=color,s=45,label=label+" = 0")
        ax.legend(loc="upper left",fontsize=10,framealpha=.96,handlelength=1.4)
        for axis,low,high in zip([ax.xaxis,ax.yaxis,ax.zaxis],lo,hi):
            ticks=sorted(set([float(low),float(high)]))
            axis.set_ticks(ticks)
            axis.set_ticklabels([f"{v:g}" for v in ticks])
        ax.set_xlim(lo[0]-.3*span[0],hi[0]+.4*span[0])
        ax.set_ylim(lo[1]-.3*span[1],hi[1]+.4*span[1])
        ax.set_zlim(lo[2]-.3*span[2],hi[2]+.4*span[2])
        ax.set_xlabel("第 1 座標");ax.set_ylabel("第 2 座標");ax.set_zlabel("第 3 座標")
        ax.set_box_aspect(span);ax.view_init(elev=24,azim=-58)
        ax.scatter([0],[0],[0],color=GRAY,s=15)
        return ax
    XY=M if n==2 else np.vstack([M,np.zeros(k)])
    ax.axhline(0,color=GRAY,lw=.8)
    if n==2:ax.axvline(0,color=GRAY,lw=.8)
    # Longer collinear vectors are drawn first, so shorter arrowheads remain visible.
    for j,label in sorted(groups,key=lambda pair:-np.linalg.norm(XY[:,pair[0]])):
        vec=XY[:,j];color=COLORS[j%len(COLORS)]
        if np.any(vec):
            ax.annotate("",xy=vec,xytext=(0,0),arrowprops={"arrowstyle":"-|>","color":color,"lw":2.7,"mutation_scale":15})
            dx=7 if vec[0]>=0 else -7
            ax.annotate(label,xy=vec,xytext=(dx,9),textcoords="offset points",
                        ha="left" if dx>0 else "right",color=color,fontsize=11,
                        bbox=dict(boxstyle="round,pad=.15",facecolor="white",edgecolor="none",alpha=.95),zorder=6)
        else:
            ax.scatter([0],[0],color=color,s=45,zorder=5)
            ax.annotate(label+" = 0",xy=(0,0),xytext=(8,-20),textcoords="offset points",color=color)
    xy=np.column_stack([np.zeros(2),XY]);l=xy.min(axis=1);h=xy.max(axis=1);s=np.maximum(h-l,1)
    ax.set_xlim(l[0]-.4*s[0],h[0]+.5*s[0])
    if n==1:
        ax.set_ylim(-.45,.65);ax.set_yticks([]);ax.set_xlabel("數值")
    else:
        ax.set_ylim(l[1]-.4*s[1],h[1]+.5*s[1]);ax.set_aspect("equal",adjustable="box")
        ax.set_xlabel("第 1 座標");ax.set_ylabel("第 2 座標")
    grid(ax);return ax

def independent(p):
    fig=plt.figure(figsize=(12,4.8));gs=fig.add_gridspec(1,3)
    vectors(fig,gs[0],a(p,"U"),"每一欄保留一個位置")
    table(fig.add_subplot(gs[1]),p,"rref_U","把零組合化簡")
    ax=fig.add_subplot(gs[2]);table(ax,p,"null_basis","讓所有欄相加成零的自由方向")
    ax.text(.5,-.04,f"rank = {p['info']['rank']}；欄數 = {p['info']['columns']}",ha="center",transform=ax.transAxes)
    return finish(fig,"係數全零，或找到一組不全為零的係數")

def scaling(p):
    fig=plt.figure(figsize=(12.5,4.9));gs=fig.add_gridspec(1,3)
    left=vectors(fig,gs[0],a(p,"U"),"原向量")
    right=vectors(fig,gs[1],a(p,"W"),"每一欄各乘一個數",[f"w{j+1}" for j in range(a(p,"W").shape[1])])
    if a(p,"U").shape[0]==3:
        left.view_init(elev=20,azim=-15);right.view_init(elev=20,azim=-15)
    ax=fig.add_subplot(gs[2]);table(ax,p,"D","縮放倍數排在對角線")
    ax.text(.5,-.04,f"新 rank = {p['info']['W_family']['rank']}；新零空間維度 = {p['info']['W_family']['nullity']}",ha="center",transform=ax.transAxes,fontsize=11)
    return finish(fig,"縮放因子是否為零，會直接反映在欄位上")

def choose_solution_view(ax,M):
    from mpl_toolkits.mplot3d import proj3d
    norms=np.linalg.norm(M,axis=0)
    active=[j for j,v in enumerate(norms) if v>0]
    pairs=[(i,j) for pos,i in enumerate(active) for j in active[pos+1:]
           if np.linalg.norm(np.cross(M[:,i],M[:,j]))>1e-8*norms[i]*norms[j]]
    if not pairs:return
    best=None
    for elevation in [20,35]:
        for azimuth in [-85,-58,-30,-15,15,40,70,110]:
            ax.view_init(elev=elevation,azim=azimuth)
            projection=ax.get_proj()
            ox,oy,_=proj3d.proj_transform(0,0,0,projection)
            px,py,_=proj3d.proj_transform(M[0],M[1],M[2],projection)
            V=np.column_stack([px-ox,py-oy]);lengths=np.linalg.norm(V,axis=1)
            if any(lengths[j]<1e-10 for j in active):continue
            angles=[np.arccos(np.clip(np.dot(V[i],V[j])/(lengths[i]*lengths[j]),-1,1)) for i,j in pairs]
            visible=min(1.0,4*min(lengths[j] for j in active)/max(lengths[j] for j in active))
            score=min(angles)*visible
            if best is None or score>best[0]:best=(score,elevation,azimuth)
    if best is not None:ax.view_init(elev=best[1],azim=best[2])
    for dim,setter in enumerate([ax.set_xticks,ax.set_yticks,ax.set_zticks]):
        ticks=sorted(set([min(0.0,float(M[dim].min())),max(0.0,float(M[dim].max()))]))
        setter(ticks,[f"{v:g}" for v in ticks])

def solution(p):
    fig=plt.figure(figsize=(13,5));gs=fig.add_gridspec(1,3)
    U=a(p,"U");target=a(p,"solution_target")
    left=vectors(fig,gs[0],np.column_stack([U,target]),"原向量與目標 x",[f"u{i+1}" for i in range(U.shape[1])]+["x"])
    if U.shape[0]==3:choose_solution_view(left,np.column_stack([U,target]))
    table(fig.add_subplot(gs[1]),p,"solution_rref","增廣矩陣的 RREF")
    ax=fig.add_subplot(gs[2]);info=p["info"]["solution"]
    if info["consistent"]:
        key="solution_particular" if info["unique"] else "solution_coefficient_samples"
        table(ax,p,key,"唯一的一套係數" if info["unique"] else "不同係數都能得到 x")
        ax.text(.5,-.04,f"自由參數數量：{info['parameter_count']}",ha="center",transform=ax.transAxes)
    else:
        table(ax,p,"solution_left_witness","找出對原欄全為零的檢查向量 y")
        ax.text(.5,-.05,"yᵀU = 0；yᵀx = "+scalar(p,"solution_left_dot_target"),ha="center",transform=ax.transAxes,color=RED,fontsize=12)
    return finish(fig,"先看 x 是否在 span 裡，再看係數有幾套")

def solution_family(p):
    info=p["info"]["solution"]
    if not info["consistent"]:return solution(p)
    fig=plt.figure(figsize=(11.6,4.8));gs=fig.add_gridspec(1,2,width_ratios=[1.35,1])
    Z=e(p,"solution_parameters");C=e(p,"solution_coefficient_samples")
    rows=[]
    for j in range(len(Z)):
        rows.append(list(Z[j])+[C[i][j] for i in range(len(C))])
    headers=[f"t{i+1}" for i in range(info["parameter_count"])]+[f"a{i+1}" for i in range(len(C))]
    table_values(fig.add_subplot(gs[0]),rows,"幾組真正代回去的係數",headers)
    ax=vectors(fig,gs[1],a(p,"solution_target"),"每一組都得到同一個 x\n代入殘差皆為零",["x"])
    return finish(fig,"一套係數加上任意零組合，得到整族表示")

def mapped_pair(p):
    fig=plt.figure(figsize=(11.7,5));gs=fig.add_gridspec(1,2)
    U=a(p,"U");W=a(p,"W")
    vectors(fig,gs[0],U,f"原來 {U.shape[1]} 欄；rank = {p['info']['rank']}")
    vectors(fig,gs[1],W,f"經過 A；rank = {p['info']['W_family']['rank']}",[f"Au{i+1}" for i in range(W.shape[1])])
    return finish(fig,"觀察同一組向量經過矩陣前後的方向")

def carry(p):
    fig=plt.figure(figsize=(13,4.9));gs=fig.add_gridspec(1,3)
    U=a(p,"U");W=a(p,"W")
    vectors(fig,gs[0],U,"原向量")
    vectors(fig,gs[1],W,"經過同一個 A",[f"Au{i+1}" for i in range(W.shape[1])])
    ax=fig.add_subplot(gs[2]);table(ax,p,"relation_coefficients","前後使用同一組係數")
    ax.text(.5,-.03,"原組合："+vector_text(e(p,"input_relation_residual"))+"\n經過 A："+vector_text(e(p,"output_relation_residual")),
            ha="center",va="top",transform=ax.transAxes,fontsize=11,linespacing=1.5)
    return finish(fig,"把同一組係數代入前後兩組向量")

def extra_dependence(p):
    fig=plt.figure(figsize=(12.5,4.9));gs=fig.add_gridspec(1,3)
    table(fig.add_subplot(gs[0]),p,"null_basis","原來的零組合方向")
    W=a(p,"W");vectors(fig,gs[1],W,"經過 A 的向量",[f"Au{i+1}" for i in range(W.shape[1])])
    table(fig.add_subplot(gs[2]),p,"W_null_basis","現在有更多零組合方向")
    return finish(fig,f"零空間維度：{p['info']['nullity']} → {p['info']['W_family']['nullity']}")

def restriction(p):
    fig=plt.figure(figsize=(12.6,4.8));gs=fig.add_gridspec(1,3)
    vectors(fig,gs[0],a(p,"U"),"原向量張成的方向")
    vectors(fig,gs[1],a(p,"lost_subspace_basis"),"其中被 A 消掉的方向",["z"+str(i+1) for i in range(a(p,"lost_subspace_basis").shape[1])],empty="只有零向量")
    vectors(fig,gs[2],a(p,"W"),"留下來的像向量",[f"Au{i+1}" for i in range(a(p,"W").shape[1])])
    r=p["info"]["restriction"]
    return finish(fig,f"原 span 有 {r['input_span_dimension']} 維，消掉 {r['lost_dimension']} 維，留下 {r['output_span_dimension']} 維")

def restriction_compare(packets):
    fig=plt.figure(figsize=(11.7,9));gs=fig.add_gridspec(2,2)
    for row,p in enumerate(packets):
        vectors(fig,gs[row,0],a(p,"U"),f"原 span：{p['info']['rank']} 維")
        vectors(fig,gs[row,1],a(p,"W"),f"同一個 A：留下 {p['info']['W_family']['rank']} 維",[f"Au{i+1}" for i in range(a(p,"W").shape[1])])
    return finish(fig,"同一個矩陣，對不同 span 可能保留不同數量的方向")

def set_collision(p):
    fig=plt.figure(figsize=(13,4.7));gs=fig.add_gridspec(1,3)
    vectors(fig,gs[0],a(p,"U"),"原本不同的欄向量")
    vectors(fig,gs[1],a(p,"W"),"保留原本的每個位置",[f"Au{i+1}" for i in range(a(p,"W").shape[1])])
    info=p["info"]["W_family"]
    table(fig.add_subplot(gs[2]),p,"W_unique",f"去重後只留下 {info['unique_column_count']} 個向量")
    return finish(fig,"保留欄位或合併重複向量，會決定有幾個係數")

def exchange(p):
    fig=plt.figure(figsize=(13,4.9));gs=fig.add_gridspec(1,3)
    U=a(p,"U");W=a(p,"W");j=p["info"]["replaced_column"]
    vectors(fig,gs[0],U,"原來的向量")
    labels=[f"u{i+1}" if i!=j else "v" for i in range(U.shape[1])]
    vectors(fig,gs[1],W,f"把第 {j+1} 欄換成 v",labels)
    ax=fig.add_subplot(gs[2]);table(ax,p,"T","新欄在舊欄中的係數")
    ax.text(.5,-.04,"det T = "+scalar(p,"det_T")+"；新 rank = "+str(p["info"]["W_family"]["rank"]),ha="center",transform=ax.transAxes)
    return finish(fig,"換進一個線性組合，追蹤原方向是否還在")

def sum_difference(p):
    fig=plt.figure(figsize=(12.7,4.8));gs=fig.add_gridspec(1,3)
    vectors(fig,gs[0],a(p,"U"),"保留兩個位置",["u","v"])
    vectors(fig,gs[1],a(p,"W"),"改用和與差",["u+v","u-v"])
    ax=fig.add_subplot(gs[2]);table(ax,p,"T_squared","係數矩陣連乘兩次")
    ax.text(.5,-.04,"和差變換做兩次，再除以 2，回到原向量。",ha="center",transform=ax.transAxes,fontsize=10)
    return finish(fig,"和與差能互相還原，兩欄的獨立性一起保留")

def mixed(p):
    fig=plt.figure(figsize=(12.7,4.8));gs=fig.add_gridspec(1,3)
    table(fig.add_subplot(gs[0]),p,"T","每一欄給出一種配方")
    vectors(fig,gs[1],a(p,"W"),"把配方套回原向量",[f"w{i+1}" for i in range(a(p,"W").shape[1])])
    table(fig.add_subplot(gs[2]),p,"W_null_basis","新向量的零組合方向")
    return finish(fig,f"原 rank = {p['info']['rank']}；係數矩陣 rank = {p['info']['T_rank']}；新 rank = {p['info']['W_family']['rank']}")

def sweep(p):
    C=a(p,"sweep");exact=e(p,"sweep");fig,axs=plt.subplots(1,2,figsize=(11.8,4.7))
    order=np.argsort(C[:,0]);axs[0].plot(C[order,0],C[order,1],color=BLUE,marker="o")
    axs[0].axhline(0,color=GRAY,lw=.8);axs[0].set_xlabel("參數 t");axs[0].set_ylabel("det T");axs[0].set_title("行列式直接等於 t");grid(axs[0])
    xs=np.arange(len(C));bars=axs[1].bar(xs,C[:,3],color=[ORANGE if row[0]==0 else GREEN for row in C])
    axs[1].set_xticks(xs,[row[0] for row in exact]);axs[1].set_xlabel("實際代入的 t")
    axs[1].set_ylabel("新向量組的 rank");axs[1].set_yticks(range(int(C[:,3].max())+1))
    axs[1].set_ylim(0,max(1,int(C[:,3].max()))+.65);axs[1].set_title("逐個參數精確算 rank")
    for bar,row in zip(bars,C):axs[1].text(bar.get_x()+bar.get_width()/2,bar.get_height()+.08,f"{int(row[3])}",ha="center")
    grid(axs[1]);return finish(fig,"精確代入零，才會使這個係數矩陣失去一個方向")

def nonlinear(p):
    fig=plt.figure(figsize=(11.6,4.8));gs=fig.add_gridspec(1,2)
    vectors(fig,gs[0],a(p,"U"),"一維的輸入",["t"+str(i+1) for i in range(a(p,"U").shape[1])])
    vectors(fig,gs[1],a(p,"W"),"加入平方後的兩個座標",["f"+str(i+1) for i in range(a(p,"W").shape[1])])
    return finish(fig,"加入平方項後，係數關係要重新檢查")

RENDERERS={"independent":independent,"scaling":scaling,"solution":solution,"solution_family":solution_family,
 "mapped_pair":mapped_pair,"carry":carry,"extra_dependence":extra_dependence,"restriction":restriction,
 "restriction_compare":restriction_compare,"set_collision":set_collision,"exchange":exchange,
 "sum_difference":sum_difference,"mixed":mixed,"sweep":sweep,"nonlinear":nonlinear}
META=[
 ("01-independent","independent","independent","兩欄化簡後每欄都有樞紐，零空間沒有自由方向；零組合只有全零係數。","向量(1,0)、(1,2)，RREF為單位矩陣，沒有非零零組合。"),
 ("02-dependent","dependent","independent","第三欄等於前兩欄相加，(-1,-1,1) 就是一組不全為零的零組合係數。","三個二維向量、其RREF與零空間基底(-1,-1,1)。"),
 ("03-scaling","scaled","scaling","第一欄乘 -2、第二欄乘 3，方向可反轉、長度可改，兩欄仍獨立。","原向量、非零縮放後的向量與對角係數矩陣。"),
 ("04-zero-scale","zero_scale","scaling","第一個縮放倍數改成 0，第一欄落到原點，新的 rank 從 2 變成 1。","一欄乘零的原點標記、剩餘向量與含零對角係數。"),
 ("05-unique","unique_representation","solution","x=(2,-1,1) 在兩欄張成的平面上，RREF 直接給出唯一係數 (2,-1)。","兩個三維向量與目標x，增廣RREF及唯一係數。"),
 ("06-outside","outside_span","solution","把目標第三座標改成 2，就違反 z=x+y；檢查向量 (-1,-1,1) 對原欄為零，對目標卻得到 1。","目標離開span的情形、矛盾RREF與左零空間檢查向量。"),
 ("07-many","many_representations","solution_family","係數 (2-t,1-t,t) 隨 t 改變，每一組代回去都得到同一個 (2,1)。","五組不同參數與係數，映到相同二維目標向量。"),
 ("08-carried","carried_relation","carry","原本 -u1-u2+u3=0，乘上同一個 A 後，同樣的 (-1,-1,1) 仍把三個像加成零。","同一組非零係數在矩陣前後的組合結果都為零。"),
 ("09-more-relations","extra_dependence","extra_dependence","矩陣再消掉一個方向後，原來的相依關係還在，另外又多出一個自由的零組合方向。","原核的一個基底向量與像向量核的兩個基底向量。"),
 ("10-original-projection","source_projection","mapped_pair","原片的 (1,1,1)、(1,1,-1) 投影後重合成 (1,1)；兩個保留位置的欄向量因此相依。","原片三維向量與投影後重合的兩欄。"),
 ("11-distinct-counterexample","corrected_projection","mapped_pair","把第二個向量改成 (2,2,-1)，兩個像 (1,1)、(2,2) 非零且互異，仍由同一個方向張成。","完整符合distinct條件的投影反例，原rank2而像rank1。"),
 ("12-restriction",["preserved_plane","lost_plane"],"restriction_compare","同樣取前兩座標，上排的平面保留兩個方向，下排含第三座標軸的平面只留下其中一個。","同一投影對兩個不同二維span的比較。"),
 ("13-deduplication","set_collision","set_collision","三個像都等於 1。保留三個位置時有三個係數；合併重複向量後，集合只剩一個非零向量。","原本互異的三欄、重合的三個像，以及去重後的一欄。"),
 ("14-exchange","exchange","exchange","把 u1 換成 v=2u1-u2，係數矩陣的行列式為 2，原本兩個方向仍都找得回來。","原向量、新向量組與換欄係數矩陣。"),
 ("15-exchange-zero","exchange_zero","exchange","改成 v=-u2 後，保留的兩欄位於同一直線；第一個原方向沒有出現在新組裡。","關鍵係數為零的換欄例子，兩欄相依且rank降為1。"),
 ("16-sum-difference","sum_difference","sum_difference","和差矩陣連乘兩次等於 2I；把和與差再相加相減、各除以 2，就能還原 u、v。","原兩欄、和差兩欄與係數矩陣平方2I。"),
 ("17-three-recipes","rectangular_mix","mixed","從兩個獨立方向寫出三種配方，第三種是前兩種相加，所以新三欄有一條零組合。","二乘三係數矩陣、新三欄與零空間基底。"),
 ("18-parameter","parameter_sweep","sweep","每個 t 都用精確有理數計算；t=0 時 rank 為 1，其餘這幾個非零值的 rank 都是 2。","參數與行列式、各參數值實際計算的rank長條圖。")
]
def render_all(document,out="assets/diagrams/linear-independence-proofs-2021"):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);records=[]
    for stem,key,renderer,caption,alt in META:
        packet=[document["cases"][k] for k in key] if isinstance(key,list) else document["cases"][key]
        fig=RENDERERS[renderer](packet);path=out/(stem+".png")
        fig.savefig(path,dpi=140,bbox_inches="tight");plt.close(fig)
        with Image.open(path) as im:w,h=im.size
        records.append({"path":path.as_posix(),"width":w,"height":h,"kind":"computed_figure","data_case":key,"renderer":renderer,"caption":"本講實算："+caption,"alt":alt})
    (out/"manifest.json").write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return records
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",default="experiments/output/linear-independence-proofs-2021/main/calculations.json")
    parser.add_argument("--out",default="assets/diagrams/linear-independence-proofs-2021")
    args=parser.parse_args()
    records=render_all(json.loads(Path(args.data).read_text(encoding="utf-8")),args.out)
    print(json.dumps({"status":"passed","figures":len(records),"manifest":str(Path(args.out)/"manifest.json")},ensure_ascii=False))
