"""Figures drawn from saved exact packets for the basis/direct-sum lesson."""
from pathlib import Path
import argparse,json,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from PIL import Image
FONT=next((p for p in [Path("C:/Windows/Fonts/msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
if FONT:plt.rcParams["font.family"]=[FontProperties(fname=str(FONT)).get_name(),"DejaVu Sans"]
plt.rcParams.update({"font.size":12,"axes.titlesize":14,"axes.labelsize":12,"axes.unicode_minus":False,
 "mathtext.fontset":"stix","figure.facecolor":"#f8fafc","axes.facecolor":"white","savefig.facecolor":"#f8fafc"})
BLUE="#2369bd";ORANGE="#d97816";GREEN="#237c5e";RED="#bb414d";PURPLE="#7756a6"
COLORS=[BLUE,ORANGE,GREEN,RED,PURPLE,"#4e8190"]

def a(p,k):return np.array(p["arrays"][k],float).reshape(p["shapes"][k])
def e(p,k):return p["exact"][k]
def finish(fig,title):
    fig.suptitle(title,fontsize=18,fontweight="bold",y=.985)
    fig.tight_layout(rect=(.01,.02,.99,.91),pad=1.8)
    return fig
def values(ax,rows,title,headers=None,highlight=()):
    ax.axis("off");ax.set_title(title,pad=12)
    if not rows or not rows[0]:
        ax.text(.5,.45,"沒有向量",ha="center",va="center",fontsize=15);return
    nr=len(rows)+bool(headers);nc=len(rows[0])
    tb=ax.table(cellText=rows,colLabels=headers,cellLoc="center",bbox=[.02,.05,.96,.73])
    tb.auto_set_font_size(False);tb.set_fontsize(max(8,min(15,112/max(nr,nc,7))))
    for (i,j),cell in tb.get_celld().items():
        cell.set_edgecolor("#d8e1ec")
        if headers and i==0:cell.set_facecolor(BLUE);cell.set_text_props(color="white")
        else:
            cell.set_facecolor("#d8e9f9" if j in highlight else ("#edf3fb" if (i+j)%2==0 else "white"))
            cell.set_text_props(color="#14283f")
def table(ax,p,key,title,highlight=()):
    if key not in p["exact"]:
        ax.axis("off");ax.set_title(title,pad=12);ax.text(.5,.45,"此輸入沒有這項結果",ha="center",va="center");return
    r,c=p["shapes"][key]
    if min(r,c)==0:
        ax.axis("off");ax.set_title(title,pad=12)
        ax.text(.5,.45,f"{r} × {c}\n"+("沒有欄向量" if c==0 else "沒有列向量"),ha="center",va="center",fontsize=15);return
    nums=a(p,key);rows=[[v if len(v)<=17 else f"{nums[i,j]:.5g}" for j,v in enumerate(row)] for i,row in enumerate(e(p,key))]
    values(ax,rows,title,highlight=highlight)
def grid(p,items,title,cols=3):
    rows=math.ceil(len(items)/cols);fig,axs=plt.subplots(rows,cols,figsize=(4.5*cols,3.6*rows),squeeze=False)
    for ax,(key,label) in zip(axs.flat,items):table(ax,p,key,label)
    for ax in list(axs.flat)[len(items):]:ax.axis("off")
    return finish(fig,title)
def vectors(ax,U,names,title,target=None):
    ax.set_title(title,pad=12);ax.axhline(0,color="#a7b2c2",lw=1);ax.axvline(0,color="#a7b2c2",lw=1)
    points=[np.zeros(2)];handles=[]
    seen=set()
    for j in range(U.shape[1]):
        if j in seen:continue
        ids=[k for k in range(j,U.shape[1]) if np.array_equal(U[:,k],U[:,j])]
        seen.update(ids);label=" = ".join(names[k] for k in ids)
        v=U[:,j];color=COLORS[j%len(COLORS)];points.append(v)
        if np.linalg.norm(v)==0:ax.scatter([0],[0],color=color,s=50,zorder=4)
        else:ax.annotate("",xy=v,xytext=(0,0),arrowprops=dict(arrowstyle="-|>",color=color,lw=2.4,mutation_scale=15))
        handles.append(Line2D([0],[0],color=color,lw=2.5,label=label+(" = 0" if np.linalg.norm(v)==0 else "")))
    if target is not None:
        x=np.asarray(target).ravel();points.append(x)
        ax.annotate("",xy=x,xytext=(0,0),arrowprops=dict(arrowstyle="-|>",color="#18283a",lw=2,ls="--",mutation_scale=15))
        if np.linalg.norm(x)==0:ax.scatter([0],[0],color="#18283a",marker="x",s=60,zorder=5)
        handles.append(Line2D([0],[0],color="#18283a",lw=2,ls="--",label="目標 x"))
    pts=np.array(points);lo=pts.min(axis=0);hi=pts.max(axis=0);span=max(1.,float((hi-lo).max()))
    ax.set_xlim(lo[0]-.23*span,hi[0]+.23*span);ax.set_ylim(lo[1]-.23*span,hi[1]+.23*span)
    ax.set_aspect("equal",adjustable="box");ax.grid(alpha=.2);ax.set_xlabel("第1座標");ax.set_ylabel("第2座標")
    if handles:ax.legend(handles=handles,loc="upper left",bbox_to_anchor=(1.02,1),borderaxespad=0,framealpha=.95,fontsize=10)

def basis(p):
    info=p["info"];state="唯一座標" if info["unique_coordinates"] else ("有多組座標" if info["target_in_span"] else "目標不在生成空間")
    if a(p,"U").shape[0]!=2:
        items=[("U","輸入向量排成欄"),("RREF_U","列消去"),("span_basis","原欄中的基底"),("coefficient_kernel","係數可改動的方向")]
        items+=[("coordinates_particular","一組座標")] if info["target_in_span"] else [("coordinates_augmented","不相容的增廣系統")]
        return grid(p,items,state)
    fig,axs=plt.subplots(1,3,figsize=(14,4.8))
    U=a(p,"U");vectors(axs[0],U,[f"u{j+1}" for j in range(U.shape[1])],"向量與目標",a(p,"target"))
    table(axs[1],p,"RREF_U","RREF(U)")
    key="coordinates_particular" if info["target_in_span"] else "coordinates_augmented"
    table(axs[2],p,key,"一組座標" if info["target_in_span"] else "增廣消去結果")
    return finish(fig,f"rank={info['span_dimension']}，{state}")

def change(p):
    info=p["info"];state="仍是基底" if info["invertible_change"] else "方向少了"
    if a(p,"U").shape[0]!=2:return grid(p,[("U","原基底 U"),("C","新欄在舊基底的係數"),("V","新向量 V=UC"),("old_coordinates","舊座標"),("new_coordinates","新座標"),("C_inverse","找回舊基底的係數")],state)
    fig,axs=plt.subplots(2,2,figsize=(11,8.5));U=a(p,"U");V=a(p,"V");x=a(p,"target")
    vectors(axs[0,0],U,[f"u{j+1}" for j in range(U.shape[1])],"原基底",x)
    vectors(axs[0,1],V,[f"v{j+1}" for j in range(V.shape[1])],"替換後",x)
    table(axs[1,0],p,"C",f"係數矩陣 C；det={e(p,'det_C')[0][0]}")
    if info["target_representable"]:
        rows=[[e(p,"old_coordinates")[j][0],e(p,"new_coordinates")[j][0]] for j in range(U.shape[1])]
        values(axs[1,1],rows,"同一個 x 的兩套座標",["舊座標","新座標"])
    else:table(axs[1,1],p,"new_coordinates_augmented","目標的增廣系統")
    return finish(fig,f"U C = V：{state}")
def tails(p):
    return grid(p,[("U","原基底 U"),("tail_sum_coefficients","下三角係數 C"),("V","尾端總和 V=UC"),
       ("difference_coefficients","相鄰相減的係數 C⁻¹"),("old_coordinates","舊座標 a"),("new_coordinates","新座標 b")],
       "尾端總和可逐支拆回；a = C b")
def extension(p):
    fig,axs=plt.subplots(1,3,figsize=(14.5,5))
    table(axs[0],p,"joined","原始 [L S]；藍欄是主元",p["info"]["pivots"])
    table(axs[1],p,"extended_basis","從原矩陣取回的基底")
    z=a(p,"prefix_ranks");axs[2].step(z[:,0],z[:,1],where="post",color=BLUE,lw=2);axs[2].scatter(z[:,0],z[:,1],color=BLUE,s=38)
    axs[2].set_xticks(z[:,0]);axs[2].set_yticks(range(p["info"]["dimension"]+1));axs[2].grid(alpha=.2)
    axs[2].set_xlabel("依序納入前幾欄");axs[2].set_ylabel("已取得的獨立方向數");axs[2].set_title("新增欄有沒有增加秩")
    return finish(fig,f"保留前 {p['info']['initial_count']} 支，補成 {p['info']['dimension']} 維的基底")
def elimination(p,name="RREF_joined"):
    if name not in p["info"].get("row_reductions",{}):raise ValueError("請選這個實驗保存的 RREF 名稱。")
    red=p["info"]["row_reductions"][name];keys=[red["initial_array"]]+red["state_arrays"];labels=["初始矩陣"]+[v["label"] for v in red["operations"]]
    ids=list(range(len(keys))) if len(keys)<=9 else sorted(set([0,1,2,len(keys)//2,len(keys)-2,len(keys)-1]))
    return grid(p,[(keys[i],labels[i]) for i in ids],"逐步消去，主元位置最後回到原矩陣找欄",min(3,len(ids)))
def image_basis(p):
    info=p["info"]
    title=f"V 有 {info['dimension_V']} 個方向，像保留 {info['dimension_image']} 個"
    return grid(p,[("A","線性映射 A"),("U","V 的基底"),("images","基底向量的像"),
      ("image_coefficient_kernel","像向量的零組合係數"),("lost_directions","V 中被送到零的方向"),("lost_outputs","這些方向的輸出")],title)
def split(p):
    info=p["info"]
    if not info["target_in_sum"]:
        return grid(p,[("V","V 的基底"),("W","W 的基底"),("target","目標 x"),("split_augmented","增廣消去結果")],"目標超出 V+W",2)
    if info["ambient_dimension"]!=2:
        return grid(p,[("V","V 的基底"),("W","W 的基底"),("target","目標 x"),("V_component","V 的部分"),("W_component","W 的部分"),("component_sum","兩部分相加")],
            "每個分量都能直接相加核對")
    fig,axs=plt.subplots(1,2,figsize=(11,5.5));v=a(p,"V_component").ravel();w=a(p,"W_component").ravel();x=a(p,"target").ravel()
    vectors(axs[0],np.column_stack([v,w]),["V 的部分","W 的部分"],"頭尾相接得到 x",x)
    axs[0].annotate("",xy=x,xytext=v,arrowprops=dict(arrowstyle="-|>",color=ORANGE,lw=2,ls=":",mutation_scale=15))
    rows=[[e(p,"V_component")[j][0],e(p,"W_component")[j][0],e(p,"target")[j][0]] for j in range(2)]
    values(axs[1],rows,"逐分量相加",["V 部分","W 部分","x"])
    return finish(fig,"唯一分解" if info["unique_decomposition"] else "這是其中一組分解")
def projections(p):
    if not p["info"]["direct_sum_of_ambient"]:
        return grid(p,[("V","V 的基底"),("W","W 的基底"),("intersection_basis","交集的基底"),("sum_basis","V+W 的基底")],"先看生成條件與交集",2)
    return grid(p,[("joined","合併基底"),("joined_inverse","讀出兩組座標"),("projection_V","取出 V 的部分"),
       ("projection_W","取出 W 的部分"),("projection_sum","兩個投影相加"),("projection_symmetry_difference","P_V − P_V^T")],
       "直和投影 P²=P；斜的分解通常不是對稱矩陣")
def family(p):
    if not p["info"]["target_in_sum"]:return split(p)
    common=a(p,"intersection_basis").shape[1]>0
    fig,axs=plt.subplots(1,3,figsize=(14.5,5));table(axs[0],p,"intersection_basis","可以在兩邊互相搬移的向量" if common else "交集基底：沒有非零共同方向")
    ts=a(p,"family_parameters").ravel();V=a(p,"family_V");W=a(p,"family_W")
    for j in range(V.shape[0]):
        color=COLORS[j%len(COLORS)]
        axs[1].plot(ts,V[j],marker="o",color=color,label=f"第{j+1}座標")
        axs[2].plot(ts,W[j],marker="o",color=color,label=f"第{j+1}座標")
    titles=["V 部分加 t h","W 部分減 t h"] if common else ["V 部分（h=0）","W 部分（h=0）"]
    for ax,title in zip(axs[1:],titles):
        ax.set_title(title);ax.set_xlabel("t");ax.grid(alpha=.2);ax.legend(fontsize=10)
    return finish(fig,"共同方向可一邊加、一邊減；兩部分的總和固定" if common else "交集只有零；這個目標的分解唯一")
def dimensions(p):
    fig,axs=plt.subplots(1,2,figsize=(10.5,5))
    table(axs[0],p,"joined","兩組基底並排")
    vals=a(p,"dimension_profile").ravel();labs=["dim V","dim W","dim(V+W)","dim(V∩W)"]
    bars=axs[1].bar(labs,vals,color=[BLUE,ORANGE,GREEN,PURPLE])
    axs[1].bar_label(bars,padding=4);axs[1].set_ylim(0,max(1,vals.max())+1);axs[1].set_yticks(range(int(vals.max())+1));axs[1].grid(axis="y",alpha=.2)
    axs[1].set_title("前兩項的和＝後兩項的和")
    return finish(fig,"重疊的方向在兩組基底裡各算了一次")
def product(p):
    return grid(p,[("A","A"),("B","B"),("AB","AB"),("column_A","A 的欄空間基底"),
      ("column_AB","AB 的欄空間基底"),("column_AB_in_A_coordinates","後者在前者的座標")],
       f"rank(A)={p['info']['rank_A']}，rank(B)={p['info']['rank_B']}，rank(AB)={p['info']['rank_AB']}")
def loss(p):
    fig,axs=plt.subplots(1,3,figsize=(13.5,4.9));info=p["info"]
    vals=[info["rank_B"],info["lost_dimension"],info["rank_AB"]]
    bars=axs[0].bar(["原方向","落入核","留下"],vals,color=[BLUE,RED,GREEN]);axs[0].bar_label(bars,padding=4)
    axs[0].set_ylim(0,max(vals+[1])+1);axs[0].set_yticks(range(max(vals+[1])+1));axs[0].grid(axis="y",alpha=.2);axs[0].set_title("rank(B) − 損失 = rank(AB)")
    table(axs[1],p,"lost_basis","Im(B) 與 ker(A) 的交集基底")
    table(axs[2],p,"lost_outputs","A 乘上這些共同方向")
    return finish(fig,"先找出中間消失的方向")
def kernels(p):
    return grid(p,[("B","B"),("AB","AB"),("kernel_B","Null(B) 的基底"),
      ("kernel_AB","Null(AB) 的基底"),("kernel_B_in_AB_coordinates","舊核在新核裡的座標"),("kernel_inclusion_residual","代入後的差")],
       f"原核 {p['info']['nullity_B']} 維，乘積的核 {p['info']['nullity_AB']} 維")
def nullities(p):
    fig,axs=plt.subplots(2,2,figsize=(11,8));table(axs[0,0],p,"A",f"A：{p['info']['shape_A'][0]}×{p['info']['shape_A'][1]}")
    table(axs[0,1],p,"B",f"B：{p['info']['shape_B'][0]}×{p['info']['shape_B'][1]}")
    table(axs[1,0],p,"AB","AB")
    vals=a(p,"nullity_profile").ravel();bars=axs[1,1].bar(["A","B","AB"],vals,color=[BLUE,ORANGE,GREEN])
    axs[1,1].bar_label(bars,padding=4);axs[1,1].set_ylim(0,max(1,vals.max())+1);axs[1,1].set_yticks(range(int(vals.max())+1));axs[1,1].set_title("各自的零度＝欄數−秩");axs[1,1].grid(axis="y",alpha=.2)
    same=p["info"]["common_columns_A_AB"]
    return finish(fig,"A 與 AB 欄數相同：可以直接由秩比較零度" if same else "A 與 AB 欄數不同：把各自的欄數代入")
def transpose(p):
    fig,axs=plt.subplots(1,2,figsize=(11,5));table(axs[0],p,"AB","乘積 AB")
    vals=a(p,"transpose_rank_profile").ravel();labs=["AB","(AB)^T","B^T A^T","B^T"]
    bars=axs[1].bar(labs,vals,color=[BLUE,BLUE,BLUE,ORANGE]);axs[1].bar_label(bars,padding=4)
    axs[1].set_ylim(0,max(1,vals.max())+1);axs[1].set_yticks(range(int(vals.max())+1));axs[1].set_title("各矩陣的秩");axs[1].grid(axis="y",alpha=.2)
    return finish(fig,"前三項相等，並且都不超過 rank(B)")
def row_components(p):
    fig,axs=plt.subplots(1,2,figsize=(12,5));x=a(p,"target").ravel();r=a(p,"row_component").ravel();n=a(p,"null_component").ravel();idx=np.arange(len(x))
    for off,vals,color,label in [(-.26,r,BLUE,"列空間部分"),(0,n,ORANGE,"核部分"),(.26,x,GREEN,"原向量")]:
        axs[0].bar(idx+off,vals,width=.25,color=color,label=label)
    axs[0].axhline(0,color="#7d899b",lw=.8);axs[0].set_xticks(idx,[f"x{j+1}" for j in idx]);axs[0].grid(axis="y",alpha=.2);axs[0].legend(fontsize=10);axs[0].set_title("逐個座標相加")
    rows=[[e(p,"row_component")[j][0],e(p,"null_component")[j][0],e(p,"target")[j][0]] for j in idx]
    values(axs[1],rows,"精確分量",["列空間","核","總和"])
    return finish(fig,f"兩部分內積為 {e(p,'component_dot_product')[0][0]}；A 的輸出只由列空間部分決定")
def row_projection(p):
    return grid(p,[("row_basis","列空間基底"),("null_basis","核基底"),("cross_inner_products","兩組逐對內積"),
       ("projection_row","投影到列空間"),("projection_null","投影到核"),("projection_sum","兩個投影相加")],
       f"{p['info']['rank']} + {p['info']['nullity']} = {p['info']['columns']}：互相垂直的兩部分")
def least_norm(p):
    if not p["info"]["consistent"]:
        return grid(p,[("A","A"),("b","b"),("solution_augmented","增廣消去"),("solution_left_rhs","左核向量乘 b")],"這個右邊沒有解",2)
    fig,axs=plt.subplots(1,3,figsize=(14,5));table(axs[0],p,"minimum_solution","列空間裡的最短解")
    table(axs[1],p,"kernel_basis","每個可加上的核方向")
    z=a(p,"squared_norm_table");axs[2].plot(z[:,0],z[:,1],marker="o",color=BLUE,lw=2,label="平方長度")
    axs[2].axhline(z[0,2],color=GREEN,ls="--",label="最短解的平方長度");axs[2].set_xlabel("第一個核方向的倍數 t")
    axs[2].set_ylabel("平方長度");axs[2].grid(alpha=.2);axs[2].legend(fontsize=10);axs[2].set_title("每個點仍解同一個 Ax=b")
    return finish(fig,"沿著核移動，輸出固定；長度在垂直核的位置最小")
def norm_square(p):
    fig,axs=plt.subplots(1,2,figsize=(10,4.8));table(axs[0],p,"vector","實向量 u")
    vals=a(p,"component_squares").ravel();bars=axs[1].bar([f"u{j+1}²" for j in range(len(vals))],vals,color=BLUE)
    axs[1].bar_label(bars,padding=4);axs[1].set_ylim(0,max(1,vals.max())*1.25);axs[1].grid(axis="y",alpha=.2)
    axs[1].set_title("每一項平方都大於等於零")
    return finish(fig,f"u^T u = {e(p,'squared_norm')[0][0]}")
RENDERERS={"basis":basis,"change":change,"tails":tails,"extension":extension,"elimination":elimination,
 "image":image_basis,"split":split,"projections":projections,"family":family,"dimensions":dimensions,
 "product":product,"loss":loss,"kernels":kernels,"nullities":nullities,"transpose":transpose,
 "row_components":row_components,"row_projection":row_projection,"least_norm":least_norm,"norm":norm_square}
META=[
("01-basis","basis_unique","basis","兩支獨立向量給出唯一座標：x=2u1+u2。","兩個基底向量與目標 x=(3,4)，RREF 為單位矩陣，座標為 (2,1)。"),
("02-redundant","basis_redundant","basis","多放的第三欄等於前兩欄相加，同一個目標因此有一整族係數。","三欄在平面內只有兩個主元，顯示目標的一組特定座標。"),
("03-change","change_basis","change","同一支 x=(1,0)，舊座標 (2,−1) 換成新座標 (3,−4)。","原基底、新基底、係數矩陣 C 與兩套座標。"),
("04-replace","replacement","change","用 u1+u2 取代 u1，新座標改成 (2,−3)，目標保持不變。","替換係數矩陣行列式為一，前後兩組向量及座標表。"),
("05-replace-fails","replacement_fails","change","替換向量只有 u2 的成分，兩欄重合；這個目標落在留下的直線外。","替換係數 c1=0，兩個新向量相同，目標的增廣系統不相容。"),
("06-tail-sums","tail_sums","tails","下三角全一矩陣做尾端總和；它的逆把相鄰總和相減。","三維原基底、尾和矩陣、尾和向量、差分逆矩陣及座標 (2,−1,3) 到 (2,−3,4)。"),
("07-extension","extend_plane","extension","第1、2欄先把平面張滿；後面幾欄都能由它們組出來。","原始 [L S] 的主元欄、保留 L 的平面基底，以及逐欄前綴秩。"),
("08-extension-steps","extend_plane","elimination","跟著每一列改動找主元，再回原矩陣挑出那幾欄。","基底延伸例子的全部列消去狀態與每步運算名稱。"),
("09-injective","image_global","image","這個映射在整個輸入空間都是一對一，兩支基底的像保持獨立。","三乘二 A、二維基底、三維像、零欄係數核與零欄損失方向。"),
("10-restriction","image_restriction","image","A 在三維裡有核，這個斜平面卻避開它，所以平面內的方向都保留下來。","二乘三座標投影與一個斜平面基底，限制映射的係數核為零。"),
("11-image-loss","image_loss","image","第二支基底落進 A 的核，像空間只剩一維。","兩支原基底經投影後一支歸零，損失方向與零輸出清楚列出。"),
("12-oblique","direct_oblique","split","x=(3,4) 分成 (2,2)+(1,2)；兩個子空間斜著相交，分解仍唯一。","兩個非垂直分量的箭頭、頭尾相接的路徑與精確分量表。"),
("13-oblique-projections","direct_oblique","projections","取出 V 部分與 W 部分的兩個矩陣相加為 I；斜投影的矩陣不是對稱的。","合併基底、反矩陣、兩個互補投影、單位和與非零對稱差。"),
("14-overlap","overlap","family","交集裡的 (0,−1,0) 可以一邊加、一邊減，總和始終是 (1,2,3)。","交集基底與五個 t 值下 V/W 分量的三個座標變化。"),
("15-dimensions","overlap","dimensions","兩個平面各有二維，重疊的一維扣掉後，合起來是三維。","合併基底與 2、2、3、1 的維度比較圖。"),
("16-product-column","product_loss","product","AB 的欄都能用 A 的欄基底組成；這個例子只保留一個方向。","A、B、AB、兩個欄空間的基底與包含關係的精確座標。"),
("17-rank-loss","product_loss","loss","B 有兩個方向，其中一個落進 A 的核，乘積只留下秩一。","原秩、損失與保留方向數，Im(B)∩ker(A) 的基底及其零輸出。"),
("18-kernel-inclusion","product_loss","kernels","B 的一維核完整留在 AB 的二維核裡，新核多出的方向來自第二步的消失。","B、AB、兩組核基底與將舊核寫成新核基底的係數。"),
("19-product-preserved","product_preserved","product","換一個中間像空間，兩個方向都留下來，Col(AB) 恰好等於 Col(A)。","秩二的 A、B、AB 與兩組相同的二維欄空間。"),
("20-square-nullity","nullity_square","nullities","A 與 AB 同有兩欄，秩從一降到零，零度便從一升到二。","二階 A/B、零乘積與三個矩陣的零度。"),
("21-rectangular-nullity","nullity_rectangular","nullities","A 有兩欄、AB 只有一欄；兩者同為秩一，零度分別是一與零。","一乘二 A、二乘一 B、一乘一 AB，以及 1、0、0 的零度比較。"),
("22-transpose-bound","product_loss","transpose","AB、它的轉置與 B^T A^T 都是秩一；B 的秩是二。","乘積矩陣及轉置證明鏈上四個秩的柱狀比較。"),
("23-row-null","row_null_one","row_components","(1,0,0) 拆成列空間部分 (1,2,3)/14，和核部分 (13,−2,−3)/14。","原向量及兩個正交分量的逐座標圖與精確分數表。"),
("24-row-projections","row_null_one","row_projection","一維列空間加上二維核，得到三維空間；兩組基底的所有交叉內積都是零。","列空間與核基底、零交叉內積、互補正交投影及單位和。"),
("25-least-norm","least_norm","least_norm","最短解是 (0,1,1)；加上 t(1,−1,1) 後，平方長度變成 2+3t²。","最短解、核基底與五組參數下的平方長度曲線。"),
("26-square-length","norm_square","norm","每個分量先平方再相加，1+4+1/4=21/4。","實向量 (1,−2,1/2) 與各分量平方的柱狀圖。")
]
def build(data_path,out,asset_dir):
    data=json.loads(Path(data_path).read_text(encoding="utf-8"));out=Path(out);asset_dir=Path(asset_dir)
    out.mkdir(parents=True,exist_ok=True);asset_dir.mkdir(parents=True,exist_ok=True);manifest=[]
    for name,case,renderer,caption,alt in META:
        fig=RENDERERS[renderer](data["cases"][case]);png=out/(name+".png");webp=asset_dir/(name+".webp")
        fig.savefig(png,dpi=145,bbox_inches="tight");plt.close(fig)
        with Image.open(png) as im:
            w,h=im.size;im.convert("RGB").save(webp,format="WEBP",quality=94,method=6)
        manifest.append(dict(name=name,case=case,renderer=renderer,path=webp.as_posix(),native_path=png.as_posix(),
          kind="computed_figure",width=w,height=h,caption=caption,alt=alt,data_path=str(data_path).replace("\\","/")))
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"manifest":(out/"manifest.json").as_posix()},ensure_ascii=False))
    return manifest
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--data",default="experiments/output/basis-direct-sum-exercises-2021/main/calculations.json")
    ap.add_argument("--out",default="experiments/output/basis-direct-sum-exercises-2021/main/figures")
    ap.add_argument("--assets",default="assets/diagrams/basis-direct-sum-exercises-2021")
    x=ap.parse_args();build(x.data,x.out,x.assets)
