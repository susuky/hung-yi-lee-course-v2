"""Figures drawn from saved exact packets for the midterm-review lesson."""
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


def system_plot(p):
    info=p["info"];kind={"none":"無解","unique":"唯一解","infinite":"一整族解"}[info["solution_kind"]]
    items=[("A_matrix","原矩陣 A"),("solution_augmented","消去後的增廣矩陣"),
       ("A_null_basis","自由變數對應的核方向")]
    items+=[("solution_particular","一組特解")] if info["solution_kind"]!="none" else [("solution_left_witness","找出矛盾的列組合")]
    return grid(p,items,f"rank={info['A']['rank']}，nullity={info['A']['nullity']}：{kind}",2)

def reverse_plot(p):
    return grid(p,[("A","選一個符合題意的原 A"),("b","對應的原 b"),
      ("common_operations_intermediate","換欄後，先套原本列運算"),
      ("new_augmented_RREF","繼續消去得到新 RREF"),("new_solution_particular","新系統的一組特解"),
      ("new_null_basis","新系統的兩個自由方向")],"同一組列運算跟著所有欄與右邊向量走",3)

def parameter_plot(p):
    fig,axs=plt.subplots(1,2,figsize=(12,5.1))
    samples=a(p,"samples");roots=a(p,"roots").ravel()
    lo=roots.min()-1;hi=roots.max()+1
    visible=samples[(samples[:,0]>=lo)&(samples[:,0]<=hi)]
    xs=np.linspace(lo,hi,400);ys=np.polyval(a(p,"polynomial_coefficients").ravel(),xs)
    axs[0].plot(xs,ys,color=BLUE,lw=2,label="行列式多項式");axs[0].scatter(visible[:,0],visible[:,1],color=ORANGE,s=35,label="範圍內代入值",zorder=3)
    axs[0].scatter(roots,np.zeros(len(roots)),color=RED,s=70,zorder=4,label="行列式為零")
    axs[0].set_title("零點附近的曲線");axs[0].axhline(0,color="#627287",lw=1);axs[0].set_xlabel("參數 c");axs[0].set_ylabel("det");axs[0].grid(alpha=.2);axs[0].legend(fontsize=10)
    rows=[[row[0],row[1],row[2]] for row in e(p,"samples")]
    values(axs[1],rows,"參數、行列式、秩",["c","det","rank"])
    return finish(fig,"零點："+"、".join(p["info"]["roots"]))

def determinant_plot(p):
    fig,axs=plt.subplots(1,3,figsize=(13,4.8))
    table(axs[0],p,"A","原矩陣");table(axs[1],p,"R","RREF")
    z=a(p,"determinant_history")
    axs[2].plot(z[:,0],z[:,1],marker="o",lw=2,color=BLUE,label="目前行列式")
    axs[2].plot(z[:,0],z[:,2],marker="s",lw=2,color=ORANGE,label="累積倍率 det P")
    axs[2].set_xlabel("已做幾步列運算");axs[2].set_xticks(z[:,0]);axs[2].grid(alpha=.2);axs[2].legend(fontsize=10);axs[2].set_title("每一步都保留倍率")
    return finish(fig,f"det A={e(p,'det_A')[0][0]}，det R={e(p,'det_R')[0][0]}，det P={e(p,'det_P')[0][0]}")

def prescribed_plot(p):
    return grid(p,[("U","已知輸入 U"),("W","對應輸出 W"),("U_inverse","先讀出基底係數"),
      ("A","標準矩陣 A=W U⁻¹"),("reconstructed_W","乘回 A U"),("map_left_null_basis","與像空間垂直的方向")],
      f"秩 {p['info']['map']['rank']}；單射{'成立' if p['info']['map']['injective'] else '不成立'}，滿射{'成立' if p['info']['map']['onto'] else '不成立'}",3)

def composition_plot(p):
    items=[("B","先做 B"),("A","再做 A"),("AB","合起來 A B"),("x","輸入 x"),("middle","中間 Bx"),("output","最後 A(Bx)")]
    return grid(p,items,f"輸入 {p['info']['input_dimension']} 維 → 中間 {p['info']['middle_dimension']} 維 → 輸出 {p['info']['output_dimension']} 維",3)

def inverse_plot(p):
    if p["info"]["invertible"]:
        return grid(p,[("A","原矩陣"),("inverse","反矩陣"),("left_product","A⁻¹A"),("right_product","AA⁻¹")],"左右相乘都回到單位矩陣",2)
    return grid(p,[("A","原矩陣"),("R","消去結果"),("null_basis","非零核方向"),("null_residual","乘回得到零")],"秩不足；核裡留下方向",2)

def steps_plot(p):
    name="A_rref" if "A_rref" in p["info"].get("row_reductions",{}) else next(iter(p["info"]["row_reductions"]))
    red=p["info"]["row_reductions"][name];keys=[red["initial_array"]]+red["state_arrays"]
    labels=["原矩陣"]+[op["label"] for op in red["operations"]]
    ids=list(range(len(keys))) if len(keys)<=8 else sorted(set([0,1,2,len(keys)//2,len(keys)-2,len(keys)-1]))
    return grid(p,[(keys[i],labels[i]) for i in ids],"跟著每一步列運算；完整步驟保存在 Notebook",(2 if len(ids)==4 else min(3,len(ids))))

def sum_plot(p):
    if a(p,"sum").shape[0]!=2:
        return grid(p,[("U","V 的生成向量"),("W","W 的生成向量"),("u","V 中取 u"),("w","W 中取 w"),("sum","u+w"),("scaled_sum","c(u+w)")],"向量相加與倍數都留在 V+W",3)
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    u=a(p,"u").ravel();w=a(p,"w").ravel();x=a(p,"sum").ravel()
    vectors(axs[0],np.column_stack([u,w,x]),["u","w","u+w"],"兩個向量頭尾相接")
    axs[0].annotate("",xy=x,xytext=u,arrowprops=dict(arrowstyle="-|>",color=ORANGE,lw=2,ls=":"))
    lim=max(1.,float(np.max(np.abs(np.column_stack([u,w,x])))))*1.25
    axs[0].set_xlim(-lim,lim);axs[0].set_ylim(-lim,lim)
    rows=[[e(p,"u")[i][0],e(p,"w")[i][0],e(p,"sum")[i][0]] for i in range(2)]
    values(axs[1],rows,"逐分量相加",["u","w","和"])
    return finish(fig,f"合起來的空間有 {p['info']['dimension_sum']} 維")

def independence_plot(p):
    if a(p,"U").shape[0]!=2:
        return grid(p,[("Q","可逆 Q"),("U","原向量組"),("V","新向量組 QU"),("kernel_U","原欄關係"),("kernel_V","新欄關係"),("recovered_combination","乘 Q⁻¹ 找回原組合")],"可逆變換保留欄關係",3)
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    vectors(axs[0],a(p,"U"),[f"u{j+1}" for j in range(a(p,"U").shape[1])],"變換前")
    vectors(axs[1],a(p,"V"),[f"Qu{j+1}" for j in range(a(p,"V").shape[1])],"變換後")
    return finish(fig,f"兩邊的秩都是 {p['info']['rank_U']}")

def relations_plot(p):
    return grid(p,[("A","原矩陣 A"),("P","左乘矩陣 P"),("R","R=PA"),
      ("old_relations","原列關係的係數"),("transported_relations","乘 P⁻ᵀ 後的新係數"),
      ("transported_zero","新係數乘上 R 的列")],"列的獨立性相同，關係係數跟著改變",3)

def rank_plot(p):
    fig,axs=plt.subplots(1,3,figsize=(13.5,4.8))
    table(axs[0],p,"A_matrix","原矩陣");table(axs[1],p,"A_rref","RREF")
    v=p["info"]["A"];vals=[v["columns"],v["rank"],v["nullity"]]
    bars=axs[2].bar(["未知數","主元","自由變數"],vals,color=[BLUE,GREEN,ORANGE])
    axs[2].bar_label(bars,padding=4);axs[2].set_ylim(0,max(vals+[1])+1);axs[2].set_yticks(range(max(vals+[1])+1));axs[2].grid(axis="y",alpha=.2)
    return finish(fig,f"輸入 {v['columns']} 維、輸出 {v['rows']} 維：秩 {v['rank']}＋零度 {v['nullity']}")

def product_plot(p):
    return grid(p,[("A","左因子 A"),("B","右因子 B"),("AB","乘積 AB"),
      ("A_column_basis","A 的欄基底"),("product_columns_in_A_basis","AB 各欄在此基底的係數"),
      ("reconstructed_AB","用原欄基底組回 AB")],
      f"rank A={p['info']['rank_A']}，rank B={p['info']['rank_B']}，rank AB={p['info']['rank_AB']}",3)

def right_inverse_plot(p):
    if "B_right_inverse" not in p["exact"]:return product_plot(p)
    return grid(p,[("B","右因子 B"),("B_right_inverse","右反矩陣 C"),("right_inverse_product","B C=I"),
      ("AB","乘積 A B"),("recovered_A","再乘 C，找回 A"),("recovered_A_residual","與 A 的差")],"B 滿列秩，已能走遍中間空間",3)

def bottleneck_plot(p):
    fig,axs=plt.subplots(1,2,figsize=(11,5))
    table(axs[0],p,"AB","經過中間空間後的乘積")
    vals=[p["info"]["bottleneck"],p["info"]["rank_A"],p["info"]["rank_B"],p["info"]["rank_AB"]]
    bars=axs[1].bar(["中間維度","rank A","rank B","rank AB"],vals,color=[PURPLE,BLUE,ORANGE,GREEN])
    axs[1].bar_label(bars,padding=4);axs[1].set_ylim(0,max(vals+[1])+1);axs[1].set_yticks(range(max(vals+[1])+1));axs[1].grid(axis="y",alpha=.2)
    return finish(fig,"輸出方向數受兩個因子的秩與中間維度限制")

def spaces_plot(p):
    return grid(p,[("A_matrix","原矩陣"),("A_rref","RREF"),("A_column_basis","欄空間：原主元欄"),
      ("A_row_basis","列空間：基底直排成欄"),("A_null_basis","零空間：齊次自由方向"),
      ("A_row_null_inner_products","列基底與核基底逐對內積")],"三個空間，各自用對原矩陣與 RREF",3)

def elementary_plot(p):
    if a(p,"A").shape!=(2,2):
        return grid(p,[("A","原矩陣"),("left","左乘後"),("right","右乘後"),
          ("original_column_basis","原欄基底"),("left_column_basis","左乘後欄基底"),("right_column_basis","右乘後欄基底")],"左右乘，欄空間的變化不同",3)
    fig,axs=plt.subplots(1,3,figsize=(14,5))
    for ax,key,label in zip(axs,["original","left","right"],["原欄空間","左乘後欄空間","右乘後欄空間"]):
        U=a(p,key+"_column_basis")
        vectors(ax,U,[f"基底 {j+1}" for j in range(U.shape[1])],label)
        if U.shape[1]==0:ax.text(.5,.62,"只有零向量",transform=ax.transAxes,ha="center",va="center",bbox=dict(facecolor="white",edgecolor="none",pad=3),zorder=5)
    lim=max([1.]+[float(np.max(np.abs(a(p,key+"_column_basis")))) for key in ["original","left","right"] if a(p,key+"_column_basis").size])*1.3
    for ax in axs:ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim)
    return finish(fig,"左乘作用在輸出方向；右乘可逆矩陣保留欄空間")

def null_change_plot(p):
    return grid(p,[("A","原矩陣 A"),("E2","右乘變換 E₂"),("right","A E₂"),
      ("original_null_basis","原零空間基底"),("transported_right_null_basis","乘 E₂⁻¹ 後的基底"),
      ("right_null_zero","代入新矩陣得到零")],"右乘可逆矩陣時，核依 E₂⁻¹ 改座標",3)

def coordinate_plot(p):
    if a(p,"B").shape!=(2,2):
        return grid(p,[("B","基底 B"),("B_inverse","讀座標的 B⁻¹"),("x","原向量 x"),("x_coordinates","x 的座標"),
          ("combination_coordinates","組合後再讀座標"),("coordinate_combination","座標先做相同組合")],"兩條路得到相同座標",3)
    fig,axs=plt.subplots(1,2,figsize=(11.5,5))
    vectors(axs[0],a(p,"B"),["b1","b2"],"同一個空間裡的基底與 x",a(p,"x"))
    rows=[[e(p,"x")[i][0],e(p,"x_coordinates")[i][0],e(p,"reconstructed_x")[i][0]] for i in range(2)]
    values(axs[1],rows,"先讀係數，再組回向量",["x","B⁻¹x","B(B⁻¹x)"])
    return finish(fig,"座標映射是矩陣 B⁻¹ 的線性映射")

def affine_plot(p):
    return grid(p,[("A","矩陣 A"),("shift","平移 d"),("f_zero","F(0)"),
      ("f_sum","F(x+y)"),("additivity_difference","F(x+y)−F(x)−F(y)"),
      ("homogeneity_difference","F(αx)−αF(x)")],"線性" if p["info"]["linear_for_all_inputs"] else "平移留下固定的加法偏差",3)

def inverse_properties_plot(p):
    return grid(p,[("A","A"),("B","B"),("sum","A+B"),
      ("product","AB"),("product_inverse","B⁻¹A⁻¹"),("scaled_inverse","det(B) A⁻¹")],
      "和的可逆性要另外看；乘積與非零倍數都可逆",3)

RENDERERS={"system":system_plot,"reverse":reverse_plot,"parameter":parameter_plot,"determinant":determinant_plot,
"prescribed":prescribed_plot,"composition":composition_plot,"inverse":inverse_plot,"steps":steps_plot,"sum":sum_plot,
"independence":independence_plot,"relations":relations_plot,"rank":rank_plot,"product":product_plot,
"right_inverse":right_inverse_plot,"bottleneck":bottleneck_plot,"spaces":spaces_plot,
"elementary":elementary_plot,"null_change":null_change_plot,"coordinates":coordinate_plot,"affine":affine_plot,"inverse_properties":inverse_properties_plot}
META=[
("01-system-2013","system_2013","system","兩個主元留下兩個自由變數；解齊次方程時，兩個方向可以各自調整。","2013 矩陣、增廣 RREF、兩支核基底與零特解。"),
("02-system-2014","system_2014","system","特解加上 t(1,0,−1,1)，就得到這個系統的全部解。","2014／2018 四乘四矩陣、消去結果、特解與一維核。"),
("03-reverse","reverse_2015","reverse","先挑一個符合原通解的 A，再實際驗算換欄與 b+a3；新 RREF 與題意相同。","具體原 A、b、共同列運算後的中間矩陣、新 RREF、特解與核。"),
("04-parameter-2018","parameter_2018","parameter","行列式在 c=−4、2 歸零，兩個位置的秩都降為 2。","二次行列式曲線、精確代入點、零點與秩表。"),
("05-parameter-2012","parameter_2012","parameter","A−cI 的行列式有三個零點：1、2、4。","三次多項式曲線與 c、行列式、秩的精確數值表。"),
("06-det-history","det_scaled","determinant","2I 的兩列各除以 2，行列式從 4 經過 2 變成 1。","原矩陣、單位 RREF、逐步行列式及累積倍率。"),
("07-prescribed","prescribed_2014","prescribed","先把輸入換成基底係數，再用 W 組成輸出，得到 A=WU⁻¹。","兩個指定輸入、輸出、U 的逆、標準矩陣與像平面法向量。"),
("08-composition","composition_2015","composition","輸入先由 B 從三維送到二維，再由 A 送回三維。","B、A、AB 與 x=(1,2,−1) 的兩階段輸出。"),
("09-dimension-counterexample","composition_counterexample","composition","先把一維嵌入二維，再投影回一維，組合仍是恆等映射。","B=(1,0)ᵀ、A=(1,0)，輸入 3 經過中間 (3,0) 再回到 3。"),
("10-inverse","inverse_2018","inverse","2018 原矩陣的行列式為 1，這張整數反矩陣左右乘回去都得到 I。","原 3×3 矩陣、反矩陣、左右兩個單位乘積。"),
("11-rowops","rowops_2016","steps","列運算把第一欄、第二欄依序清成主元；相同操作作用在 I 上就得到 P。","2016 兩乘四矩陣的列消去步驟與每一步標籤。"),
("12-sum","sum_axes","sum","水平向量 (2,0) 與垂直向量 (0,1) 的和是 (2,1)。","兩支原向量、和向量、頭尾相接的箭頭與逐分量表。"),
("13-independence","independent_2015","independence","剪切保留兩個獨立方向；第一支向量保持原方向，第二支向量傾斜。","變換前後兩支平面向量，兩邊秩皆為 2。"),
("14-row-relations","row_relations","relations","原列關係係數 (−1,−1,1) 變成 (−1,0,1)，線性相依仍在。","原矩陣、P、PA、兩套列關係係數與新關係的零結果。"),
("15-full-column","full_column","rank","兩欄各有主元：有解時沒有自由參數。","三乘二矩陣與 RREF，未知數 2、主元 2、自由變數 0。"),
("16-full-row","full_row","rank","兩列各有主元，任意二維右邊都能解；第三個變數可以自由選。","兩乘三矩陣與 RREF，未知數 3、主元 2、自由變數 1。"),
("17-product-drop","product_drop","product","B 的輸出全部落進 A 的核，乘積成為零矩陣。","兩個秩一因子與零乘積、A 欄基底及乘積的全零係數。"),
("18-product-equal","product_equal","product","右乘可逆 B，只是重組原來的欄，欄空間仍是同一條直線。","A、可逆 B、AB，以及乘積各欄在 A 欄基底中的係數。"),
("19-product-rectangular","product_rectangular","right_inverse","這個 B 雖然是 2×3，仍有右反矩陣，所以 AB 的欄能重新組回 A。","矩形 B、其右反矩陣、單位乘積、AB 與找回的 A。"),
("20-bottleneck","bottleneck","bottleneck","四維輸入先通過二維中間空間，再到三維輸出，最後最多留下兩個方向。","三乘四乘積與中間維度、兩因子秩、乘積秩的比較。"),
("21-spaces","spaces_linked","spaces","原主元欄給欄基底，RREF 非零列給列基底，三個自由變數給核基底。","官方補充 4×6 矩陣的 RREF、三種基底與列核內積零表。"),
("22-elementary-columns","elementary_2019","elementary","左乘交換輸出座標，原本的水平欄空間轉成垂直；右乘換欄保留水平欄空間。","原、左乘、右乘後的欄空間基底箭頭，分別水平、垂直、水平。"),
("23-elementary-null","elementary_2019","null_change","右乘交換兩個輸入座標，零空間從垂直方向換成水平方向。","A、交換矩陣 E₂、AE₂、原核、經 E₂⁻¹ 移動的核與零代入結果。"),
("24-coordinates","coordinates_2016","coordinates","x=(3,1) 在這組斜基底中的座標是 (2,1)，乘回 B 就回到原向量。","兩支斜基底、目標向量與原向量／座標／重建值比較。"),
("25-linearity","affine","affine","平移 d=(1,−1) 讓 F(0) 非零，也在加法公式裡留下固定差。","矩陣、平移、零點輸出與加法、倍數的代入差。"),
("26-inverse-properties","inverse_properties","inverse_properties","選 B=−A，兩者都可逆而 A+B=0；乘積仍有反矩陣。","A、負 A、零和、乘積、反序相乘的逆與純量倍反矩陣。")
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
            w,h=im.size
            path=native.as_posix()
            if web:
                dest=web/(name+".webp");im.convert("RGB").save(dest,quality=90,method=6);path=dest.as_posix()
        manifest.append(dict(name=name,case=case,renderer=renderer,path=path,native_path=native.as_posix(),
          kind="computed_figure",width=w,height=h,caption=caption,alt=alt,data_path=str(data_path)))
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"manifest":str(out/"manifest.json")},ensure_ascii=False))
    return manifest
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--data",default="experiments/output/linear-algebra-midterm-review-2021/main/calculations.json")
    ap.add_argument("--out",default="experiments/output/linear-algebra-midterm-review-2021/main/figures")
    ap.add_argument("--web",default="assets/diagrams/linear-algebra-midterm-review-2021")
    z=ap.parse_args();render_all(z.data,z.out,z.web)
