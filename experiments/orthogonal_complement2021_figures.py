"""Render exact saved orthogonal-complement experiments; never rebuild data."""
from pathlib import Path
import json,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from PIL import Image
FONT=next((p for p in [Path("C:/Windows/Fonts/msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
if FONT:plt.rcParams["font.family"]=[FontProperties(fname=str(FONT)).get_name(),"DejaVu Sans"]
plt.rcParams.update({"font.size":12,"axes.titlesize":14,"axes.labelsize":12,"axes.unicode_minus":False,"mathtext.fontset":"stix","figure.facecolor":"#f8fafc","axes.facecolor":"white","savefig.facecolor":"#f8fafc"})
BLUE="#2369bd";ORANGE="#d97816";GREEN="#237c5e";RED="#bb414d";PURPLE="#7756a6"
COLORS=[BLUE,ORANGE,GREEN,RED,PURPLE,"#4e8190"]

def a(p,k):return np.array(p["arrays"][k],float).reshape(p["shapes"][k])
def e(p,k):return p["exact"][k]
def finish(fig,title):
    fig.suptitle(title,fontsize=18,fontweight="bold",y=.985)
    fig.tight_layout(rect=(.01,.02,.99,.91),pad=1.8)
    return fig
def values(ax,rows,title,headers=None,empty_label="沒有向量"):
    ax.axis("off");ax.set_title(title,pad=12)
    if not rows or not rows[0]:
        ax.text(.5,.45,empty_label,ha="center",va="center",fontsize=15);return
    nr=len(rows)+bool(headers);nc=len(rows[0])
    tb=ax.table(cellText=rows,colLabels=headers,cellLoc="center",bbox=[.02,.05,.96,.73])
    tb.auto_set_font_size(False);tb.set_fontsize(max(8,min(15,112/max(nr,nc,7))))
    for (i,j),cell in tb.get_celld().items():
        cell.set_edgecolor("#d8e1ec")
        if headers and i==0:cell.set_facecolor(BLUE);cell.set_text_props(color="white")
        else:cell.set_facecolor("#edf3fb" if (i+j)%2==0 else "white");cell.set_text_props(color="#14283f")
def table(ax,p,key,title):
    rows,cols=p["shapes"][key]
    if min(rows,cols)==0:
        ax.axis("off");ax.set_title(title,pad=12)
        ax.text(.5,.45,f"{rows} × {cols}\n"+("沒有欄向量" if cols==0 else "沒有列向量"),ha="center",va="center",fontsize=15);return
    numbers=a(p,key)
    content=[[x if len(x)<24 else f"{numbers[i,j]:.5g}" for j,x in enumerate(row)] for i,row in enumerate(e(p,key))]
    values(ax,content,title)
def grid(p,items,title,cols=3):
    rows=math.ceil(len(items)/cols);fig,axs=plt.subplots(rows,cols,figsize=(4.8*cols,3.7*rows),squeeze=False)
    for ax,(key,label) in zip(axs.flat,items):table(ax,p,key,label)
    for ax in list(axs.flat)[len(items):]:ax.axis("off")
    return finish(fig,title)
def arrow_plot(ax,V,labels,title,limit=None):
    V=np.asarray(V,float);ax.set_title(title,pad=12)
    ax.axhline(0,color="#a7b2c2",lw=1);ax.axvline(0,color="#a7b2c2",lw=1);ax.grid(alpha=.2)
    handles=[];seen=set()
    for j in range(V.shape[1]):
        if j in seen:continue
        ids=[k for k in range(j,V.shape[1]) if np.allclose(V[:,k],V[:,j],atol=1e-12)]
        seen.update(ids);lab=" = ".join(labels[k] for k in ids);v=V[:,j];color=COLORS[j%len(COLORS)]
        if np.linalg.norm(v)<1e-12:ax.scatter(0,0,s=55,color=color,zorder=4);lab+=" = 0"
        else:ax.annotate("",xy=v,xytext=(0,0),arrowprops=dict(arrowstyle="-|>",color=color,lw=2.5,mutation_scale=16))
        handles.append(Line2D([0],[0],color=color,lw=2.5,label=lab))
    lim=limit or 1.25*max(1.,float(np.max(np.abs(V))) if V.size else 0.)
    ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim);ax.set_aspect("equal")
    ax.set_xlabel("第1座標");ax.set_ylabel("第2座標")
    if handles:ax.legend(handles=handles,loc="upper left",bbox_to_anchor=(1.01,1),fontsize=10)
    else:ax.text(.5,.66,"只有零向量",transform=ax.transAxes,ha="center",bbox=dict(facecolor="white",edgecolor="none",pad=3),zorder=5)
def component_table(ax,p,keys,title,labels=None):
    n=p["shapes"][keys[0]][0];rows=[]
    for i in range(n):rows.append([str(i+1)]+[e(p,k)[i][0] for k in keys])
    values(ax,rows,title,["分量"]+(labels or keys))
def triangle(ax,p):
    w=a(p,"w").ravel();z=a(p,"z").ravel();lw=np.linalg.norm(w);lz=np.linalg.norm(z)
    V=np.array([[lw,0,lw],[0,lz,lz]])
    arrow_plot(ax,V,["w","z","u=w+z"],"轉到分量方向，長度維持")
    ax.plot([lw,lw],[0,lz],"--",color=ORANGE,lw=1.5)
    if lw>0 and lz>0:
        d=.08*max(1.,min(lw,lz));ax.plot([lw-d,lw-d,lw],[0,d,d],color="#7f8a99",lw=1)
    ax.set_xlabel("沿 w 方向的長度");ax.set_ylabel("沿 z 方向的長度")
def complement_plot(p):
    if p["shapes"]["S"][0]==2:
        fig,axs=plt.subplots(1,2,figsize=(13.5,4.8))
        C=a(p,"C");B=a(p,"B");V=np.column_stack([C,B])
        labels=["W 基底"+str(i+1) for i in range(C.shape[1])]+["W⊥ 基底"+str(i+1) for i in range(B.shape[1])]
        arrow_plot(axs[0],V,labels,"兩組方向的內積為零")
        table(axs[1],p,"cross_gram","CᵀB：每組方向的交叉內積")
        return finish(fig,"找出和整個 W 垂直的方向")
    return grid(p,[("S","輸入的生成向量"),("C","W 的基底"),("B","W⊥ 的基底"),("P","投影到 W"),("Q","投影到 W⊥"),("generator_dot_products","各生成向量與 x 的內積")],"生成空間與它的正交補")
def span_plot(p):
    return grid(p,[("S","生成向量（逐欄）"),("coefficients","線性組合係數"),("combination","組合後的向量 w"),
                   ("candidate","待檢查的向量 v"),("generator_dot_products","Sᵀv"),("dot_contributions","每項係數乘內積")],"w·v 是各生成向量內積的線性組合")
def decomposition_plot(p):
    fig,axs=plt.subplots(1,3,figsize=(15.5,4.9));triangle(axs[0],p)
    component_table(axs[1],p,["x","w","z"],"回到原座標",["u","w=Pu","z=Qu"])
    table(axs[2],p,"norm_squares","長度平方：u、w、z")
    return finish(fig,"一個向量，拆成兩個互相垂直的分量")
def uniqueness_plot(p):
    return grid(p,[("x","原向量"),("shift","加入第一部分的 h"),("shifted_sum","兩部分相加仍是原向量"),
                   ("shifted_w","w+h"),("shifted_z","z−h"),("shifted_z_space_part","z−h 沿 W 的分量")],
                "相加不變；兩部分各自屬於哪個空間也要一起檢查")
def oblique_plot(p):
    fig,axs=plt.subplots(1,3,figsize=(16,4.9))
    v=np.column_stack([a(p,"x"),a(p,"oblique_w"),a(p,"oblique_z")])
    u=np.column_stack([a(p,"x"),a(p,"w"),a(p,"z")]);lim=1.25*max(1.,np.abs(v).max(),np.abs(u).max())
    arrow_plot(axs[0],v,["u","W 方向分量","指定方向分量"],"沿指定方向拆分",lim)
    arrow_plot(axs[1],u,["u","正交分量w","正交分量z"],"沿 W 與 W⊥ 拆分",lim)
    table(axs[2],p,"distance_squares","到 W 上落點的距離平方\n左：指定方向分解；右：正交投影")
    return finish(fig,"同樣能唯一拆分，兩部分的夾角可以不同")
def four_spaces_plot(p):
    n=p["info"]["columns"];m=p["info"]["rows"];r=p["info"]["rank"]
    return grid(p,[("A","A：%d × %d"%(m,n)),("row_basis","Row A 的基底（在 ℝ%d）"%n),("null_basis","Null A 的基底（在 ℝ%d）"%n),
                   ("dimensions","維度：row、null、col、left null"),("col_basis","Col A 的基底（在 ℝ%d）"%m),("left_null_basis","Null Aᵀ 的基底（在 ℝ%d）"%m)],
                "rank=%d：輸入與輸出空間各自拆成兩個正交部分"%r)
def double_plot(p):
    return grid(p,[("C","W 的基底"),("B","第一次：W⊥ 的基底"),("double_basis","第二次：(W⊥)⊥ 的基底"),
                   ("dimension_path","三個空間的維度"),("P","投影到 W"),("double_P","投影到 (W⊥)⊥")],"基底寫法可以改變，兩次正交補回到同一個空間")
def tail_plot(p):
    return grid(p,[("V","完整正交基底（逐欄）"),("gram","VᵀV：非對角線全零"),("coordinates","原向量的基底係數"),
                   ("C","W 的基底\n前 K 欄"),("B","W⊥ 的基底\n後 N−K 欄"),("cross_gram","兩部分的交叉內積")],
                "正交基底切成前後兩組，對應一對正交補")
def gs_plot(p):
    return grid(p,[("C","原本的獨立基底"),("orthogonal_basis","逐步扣掉舊方向後"),("orthogonal_gram","正交基底的 Gram 矩陣"),
                   ("alpha","原基底的投影係數"),("orthogonal_coordinates","正交基底的投影係數"),("w","兩種算法得到同一個投影")],
                "改用正交基底，投影係數就能分開計算")
def gram_plot(p):
    return grid(p,[("C","基底欄矩陣 C"),("gram","CᵀC"),("rhs","Cᵀu"),
                   ("alpha","解出 α"),("w","w=Cα"),("z","z=u−w")],"先解 (CᵀC)α=Cᵀu，再組出投影")
def repeat_plot(p):
    fig,axs=plt.subplots(1,2,figsize=(13.2,4.8));ks=a(p,"steps").ravel();traj=a(p,"trajectory")
    for i,row in enumerate(traj):axs[0].plot(ks,row,marker="o",color=COLORS[i%len(COLORS)],label="座標"+str(i+1))
    axs[0].set_title("每次投影後的各座標");axs[0].set_xlabel("投影次數");axs[0].set_ylabel("分量");axs[0].grid(alpha=.2);axs[0].legend(fontsize=10)
    if not np.any(traj):axs[0].set_ylim(-1,1)
    if len(ks)==1:axs[0].set_xticks([int(ks[0])]);axs[0].set_xlim(float(ks[0])-.5,float(ks[0])+.5)
    table(axs[1],p,"trajectory","每一欄是一個步驟")
    return finish(fig,"P²=P：從第1次開始，位置保持不變")
def self_adjoint_plot(p):
    fig,axs=plt.subplots(1,3,figsize=(15,4.9))
    component_table(axs[0],p,["x","y"],"兩個原向量",["x","y"])
    values(axs[1],e(p,"inner_table"),"兩組正交分解的內積\n列：Px、Qx；欄：Py、Qy",["Py","Qy"])
    values(axs[2],[["〈Px,y〉",e(p,"left_inner")[0][0]],["〈x,Py〉",e(p,"right_inner")[0][0]]],"兩邊只留下 〈Px,Py〉",["算法","結果"])
    return finish(fig,"把投影從內積左邊移到右邊，值保持相同")
def products_plot(p):
    return grid(p,[("PPx","P(Pu)：保留 w"),("QQx","Q(Qu)：保留 z"),("sum_action","(P+Q)u：回到 u"),
                   ("PQx","P(Qu)：零向量"),("QPx","Q(Pu)：零向量"),("cross_gram","CᵀB：交叉內積全零")],
                "同一邊投影會留下；換到正交的一邊會成為零")
def block_plot(p):
    return grid(p,[("M","M=[C B]"),("M_gram","MᵀM：交叉塊為零"),("block_gram_inverse","兩個 Gram 塊各自取逆"),
                   ("P","C 部分的投影"),("Q","B 部分的投影"),("block_expression","M(MᵀM)⁻¹Mᵀ")],
                "把兩個投影接在一起，分塊公式直接得到 I")
def nearest_plot(p):
    fig,axs=plt.subplots(1,3,figsize=(15,4.9));d=a(p,"distance_squares").ravel();extra=a(p,"extra_distance_squares").ravel()
    minimum=float(a(p,"minimum_distance_square")[0,0]);ids=np.arange(len(d))
    axs[0].bar(ids,np.full(len(d),minimum),color=BLUE,label="到投影的距離平方")
    axs[0].bar(ids,extra,bottom=minimum,color=ORANGE,label="沿 W 多走的距離平方")
    axs[0].set_xticks(ids,[str(i+1) for i in ids]);axs[0].set_xlabel("候選點");axs[0].set_ylabel("距離平方");axs[0].set_title("離開投影點，多一段非負距離");axs[0].legend(fontsize=9);axs[0].grid(axis="y",alpha=.2)
    if not np.any(d):axs[0].set_ylim(0,1)
    table(axs[1],p,"candidates","候選點（逐欄）");table(axs[2],p,"distance_squares","到 u 的距離平方")
    return finish(fig,"直角三角形把最短距離算出來")
def nearest_line_plot(p):
    if p["shapes"]["C"][0]!=2 or p["shapes"]["C"][1]!=1:return nearest_plot(p)
    fig,axs=plt.subplots(1,2,figsize=(13.4,4.9));x=a(p,"x").ravel();w=a(p,"w").ravel();pts=a(p,"candidates")
    allp=np.column_stack([x,w,pts]);lim=1.25*max(1.,np.abs(allp).max());c=a(p,"C").ravel();c=c/np.linalg.norm(c)
    axs[0].plot([-lim*c[0],lim*c[0]],[-lim*c[1],lim*c[1]],color=BLUE,lw=2,label="W")
    axs[0].scatter(pts[0],pts[1],color=BLUE,s=35,label="候選點")
    axs[0].scatter(*x,color=GREEN,s=65,label="u");axs[0].scatter(*w,color=ORANGE,s=65,label="最近的 w")
    axs[0].plot([x[0],w[0]],[x[1],w[1]],"--",color=ORANGE,lw=2)
    axs[0].set_xlim(-lim,lim);axs[0].set_ylim(-lim,lim);axs[0].set_aspect("equal");axs[0].grid(alpha=.2);axs[0].legend(fontsize=10)
    axs[0].set_title("從 u 垂直到 W");axs[0].set_xlabel("第1座標");axs[0].set_ylabel("第2座標")
    offsets=a(p,"offsets").ravel();ds=a(p,"distance_squares").ravel()
    axs[1].plot(offsets,ds,"o-",color=PURPLE);axs[1].set_title("偏移係數與距離平方");axs[1].set_xlabel("從投影點沿基底偏移的係數");axs[1].set_ylabel("距離平方");axs[1].grid(alpha=.2)
    return finish(fig,"偏移係數為0時，正好位於最近的投影點")
def basis_change_plot(p):
    return grid(p,[("C","原基底"),("change","可逆換基底矩陣"),("V","新基底 C R"),
                   ("old_coordinates","原基底的投影係數"),("new_coordinates","新基底的投影係數"),("w","投影點保持相同")],
                "係數跟著基底改變，空間與投影點保持相同")
def matrix_test_plot(p):
    info=p["info"];rows=[["E²=E","成立" if info["idempotent"] else "不成立"],
                          ["Eᵀ=E","成立" if info["symmetric"] else "不成立"],
                          ["正交投影","是" if info["orthogonal_projection"] else "否"]]
    fig,axs=plt.subplots(2,3,figsize=(14.4,7.4))
    for ax,(key,title) in zip(axs.flat,[("E","指定矩陣 E"),("idempotence_difference","E²−E"),("symmetry_difference","Eᵀ−E"),("Ex","E 作用於輸入"),("residual","原輸入減去 E 的輸出")]):table(ax,p,key,title)
    values(axs.flat[-1],rows,"兩個條件一起讀",["條件","結果"])
    return finish(fig,"檢查平方與轉置，判斷是否為正交投影")
def reflection_plot(p):
    fig,axs=plt.subplots(1,2,figsize=(13.6,4.9))
    if p["shapes"]["x"][0]==2:
        arrow_plot(axs[0],np.column_stack([a(p,"x"),a(p,"Hx"),a(p,"w")]),["u","Hu","w"],"沿 W 的分量留下，垂直分量反向")
    else:component_table(axs[0],p,["x","Hx","w","z"],"反射前後的座標",["u","Hu","w","z"])
    ks=a(p,"steps").ravel();ns=a(p,"norm_squares_history").ravel()
    axs[1].plot(ks,ns,"o-",color=GREEN);axs[1].set_title("每次反射後的長度平方");axs[1].set_xlabel("反射次數");axs[1].set_ylabel("長度平方");axs[1].grid(alpha=.2)
    if np.ptp(ns)==0:axs[1].set_ylim(ns[0]-max(1,abs(ns[0])*.15),ns[0]+max(1,abs(ns[0])*.15))
    return finish(fig,"H=2P−I：反射兩次回原位，長度保持")
def boundary_plot(p):
    return grid(p,[("C","W 的基底"),("B","W⊥ 的基底"),("x","輸入向量"),
                   ("P","P"),("Q","Q"),("sum","w+z")],"零個基底方向，也能照原公式拆分")

RENDERERS={"complement":complement_plot,"span":span_plot,"decomposition":decomposition_plot,
"uniqueness":uniqueness_plot,"oblique":oblique_plot,"four_spaces":four_spaces_plot,"double":double_plot,
"orthogonal_tail":tail_plot,"gram_schmidt":gs_plot,"gram_formula":gram_plot,"repeat":repeat_plot,
"self_adjoint":self_adjoint_plot,"products":products_plot,"block":block_plot,"nearest":nearest_plot,
"nearest_line":nearest_line_plot,"basis_change":basis_change_plot,"matrix_test":matrix_test_plot,
"reflection":reflection_plot,"boundary":boundary_plot}

META=[
("01-line-complement","definition_line","complement","W 沿 (1,2) 延伸，W⊥ 可用 (−2,1) 描述；兩個方向的內積為零。","平面上兩個垂直的基底箭頭，右側交叉內積矩陣為0。"),
("02-span","span_redundant","span","生成集合可以含重複方向與零向量，線性組合的內積依然逐項展開。","四欄生成矩陣、係數、組合向量、候選正交向量與各項零內積。"),
("03-decomposition","plane_decomposition","decomposition","u=(2,−1,3) 拆成 w=(0,1,1) 與 z=(2,−2,2)；長度平方滿足14=2+12。","左側將兩個正交分量轉到水平與垂直方向，維持長度；中間列原座標，右側列14、2、12。"),
("04-unique","unique_shift","uniqueness","把 h=(1,1,0) 加給 w、再從 z 扣掉，相加仍是 u，但第二部分開始帶有 W 的分量。","原向量、偏移h、未變的總和、兩個新分量及第二部分投影回W的非零結果。"),
("05-oblique","oblique","oblique","u=(2,3) 沿斜方向拆成 (−1,0)+(3,3)；正交拆分則是 (2,0)+(0,3)。","左右平面比較斜分解與正交分解，右側列到W落點的距離平方18與9。"),
("06-four-spaces","four_spaces","four_spaces","這個4×3矩陣秩為2；Row A、Null A 在三維，Col A、Null Aᵀ 在四維。","矩形矩陣與四個空間的基底，維度依序2、1、2、2。"),
("07-double","double_plane","double","第二次正交補選到不同寫法的基底，投影矩陣仍和原空間完全相同。","W、W⊥與雙重正交補的基底，維度2、1、2，以及兩個相同的投影矩陣。"),
("08-tail","tail_basis","orthogonal_tail","三個正交方向的長度可以不同；取前兩個方向後，剩下的方向正好生成 W⊥。","完整正交基底、對角Gram、座標係數、前後兩組基底及零交叉內積。"),
("09-gram-schmidt","gram_schmidt","gram_schmidt","第二欄扣掉第一個方向的投影，變成 (−1/2,1/2,1)，兩欄便互相垂直。","原基底與逐步得到的正交基底、對角Gram，以及兩套係數得到同一投影。"),
("10-gram-solve","gram_solve","gram_formula","Gram 方程右邊是 (1,2)，解得 α=(0,1)，因此投影就是 C 的第二欄。","C、[[2,1],[1,2]]、右側(1,2)、係數(0,1)、投影(0,1,1)與殘差(2,−2,2)。"),
("11-repeat","repeat","repeat","第0步是原輸入；第一次投影之後，每個座標都維持第一次投影後的值。","三條座標折線在第1步後保持水平，右表保存第0至5步。"),
("12-self-adjoint","self_adjoint","self_adjoint","x=(2,−1,3)、y=(−1,4,2) 的兩種內積算法都得到6；交叉分量的內積為0。","兩個原向量、正交分解的2×2內積表，以及〈Px,y〉和〈x,Py〉都等於6。"),
("13-products","products","products","PPu=w、QQu=z，而 PQu 與 QPu 都是零；兩個投影的和又把 u 接回來。","六面板列出兩次同側投影、兩種跨側投影、相加作用與零交叉Gram。"),
("14-block","block","block","M=[C B] 的 Gram 矩陣有兩個互不干擾的對角塊，整個公式直接算成 I₃。","三階合併基底、分塊Gram及反矩陣、P、Q與單位矩陣結果。"),
("15-nearest-plane","nearest_plane","nearest","每個候選點到 u 的距離平方，都等於12加上從投影點沿 W 多走的距離平方。","堆疊長條把共同的12與額外距離分開，旁邊列候選點和精確距離平方。"),
("16-nearest-line","nearest_line","nearest_line","u=(3,0) 在 span(1,2) 上最近的點是 (3/5,6/5)；偏移係數為0時距離最小。","平面中直線W、原向量端點與垂線落點，右側比較五個偏移係數的距離平方。"),
("17-basis-change","change_basis","basis_change","換成 C[[1,2],[0,3]]，投影係數變成 (−2/3,1/3)，組出來仍是 (0,1,1)。","兩組基底、可逆換欄矩陣、兩種係數與相同投影點。"),
("18-oblique-test","idempotent_oblique","matrix_test","E=[[1,2],[0,0]] 滿足 E²=E，方向沿指定斜線投到水平軸；轉置檢查顯示它不對稱。","E、零平方差、非零轉置差、輸出與殘差，表格將正交投影判定為否。"),
("19-orthogonal-test","orthogonal_test","matrix_test","P=(1/5)[[1,2],[2,4]] 同時通過平方與轉置條件，投影到 span(1,2)。","投影矩陣、兩個零差矩陣、輸出與殘差，以及兩條條件都成立。"),
("20-symmetric-test","symmetric_not_idempotent","matrix_test","diag(2,0) 轉置後不變，但再乘一次會繼續放大第一個分量。","對稱矩陣、非零平方差、零轉置差與條件判定。"),
("21-reflection","reflection","reflection","保留 w、把 z 反向，得到關於 W 的反射；反射前後長度平方都是9。","平面中的輸入、反射輸出與投影分量，右側多次反射的長度平方維持9。"),
("22-zero-space","empty_generators","boundary","W={0} 的基底沒有向量，P=0、Q=I；整個輸入都落在正交補。","3×0空基底、三維完整正交補基底、零投影和單位投影。"),
("23-full-space","full_space","boundary","W=ℝ³ 時 P=I、Q=0；正交補只有零向量，基底沒有向量。","三維完整基底、3×0正交補基底、單位投影與零投影。"),
("24-zero-matrix","rank_zero","four_spaces","零矩陣的列空間和欄空間都只有零向量，兩個核分別是完整的輸入與輸出空間。","2×3零矩陣、空列/欄空間基底與三維、二維完整核基底。"),
("25-full-column-rank","rank_full","four_spaces","滿欄秩消掉輸入端的核；輸出空間仍可保留一條垂直於所有欄的方向。","3×2秩二矩陣，輸入核為0維，輸出左核為1維。"),
("26-empty-block","block_boundary","block","C 沒有欄時，M 就由 B 組成；分塊公式仍然給出 I，P=0、Q=I。","0×0的第一個Gram塊與完整第二塊，兩個投影相加仍為單位矩陣。")
]

def render_all(data_path,out_dir,web_dir=None):
    data=json.loads(Path(data_path).read_text(encoding="utf-8"));out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    web=Path(web_dir) if web_dir else None
    if web:web.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for name,case,renderer,caption,alt in META:
        fig=RENDERERS[renderer](data["cases"][case]);native=out/(name+".png")
        fig.savefig(native,dpi=125,bbox_inches="tight");plt.close(fig)
        with Image.open(native) as im:
            w,h=im.size;path=native.as_posix()
            if web:
                dest=web/(name+".webp");im.convert("RGB").save(dest,quality=90,method=6);path=dest.as_posix()
        manifest.append({"name":name,"case":case,"renderer":renderer,"path":path,"native_path":native.as_posix(),
                         "kind":"computed_figure","width":w,"height":h,"caption":caption,"alt":alt,"data_path":str(data_path)})
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"manifest":str(out/"manifest.json")},ensure_ascii=False));return manifest
if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--data",default="experiments/output/orthogonal-complement-exercises-2021/main/calculations.json")
    ap.add_argument("--out",default="experiments/output/orthogonal-complement-exercises-2021/main/figures")
    ap.add_argument("--web",default="assets/diagrams/orthogonal-complement-exercises-2021")
    z=ap.parse_args();render_all(z.data,z.out,z.web)
