"""Render the saved linear-system examples; no calculation is rebuilt here."""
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

def labelled_bars(ax,M,labels,title):
    M=np.atleast_2d(np.asarray(M,float));x=np.arange(M.shape[1]);width=.78/max(1,M.shape[0])
    for i,row in enumerate(M):ax.bar(x+(i-(M.shape[0]-1)/2)*width,row,width,label=labels[i],color=COLORS[i%len(COLORS)])
    ax.axhline(0,color="#708094",lw=1);ax.set_xticks(x,[str(j+1) for j in x]);ax.set_xlabel("分量")
    ax.set_title(title,pad=12);ax.grid(axis="y",alpha=.2);ax.legend(fontsize=10)
    if not np.any(M):ax.set_ylim(-1,1)

def blackbox_plot(p):
    fig,axs=plt.subplots(2,3,figsize=(15,8))
    for ax,key,title in zip(axs.flat[:5],["U","W","A","weights","input"],
        ["已知輸入，逐欄排列","對應輸出，逐欄排列","恢復 A = W U⁻¹","這次的組合係數","組合後的輸入"]):table(ax,p,key,title)
    labelled_bars(axs.flat[5],np.vstack([a(p,"output_from_weights").ravel(),a(p,"output_from_A").ravel()]),
                  ["用已知輸出組合","直接乘恢復的 A"],"兩條路得到同一個輸出")
    return finish(fig,"把基底的輸出記下來，就能計算任意輸入")

def affine_plot(p):
    fig,axs=plt.subplots(1,3,figsize=(15,4.9));table(axs[0],p,"offset","零輸入時留下的固定偏移")
    labelled_bars(axs[1],np.vstack([a(p,"sum_output").ravel(),a(p,"sum_of_outputs").ravel()]),
                  ["F(u+v)","F(u)+F(v)"],"相加時，偏移被加了幾次")
    labelled_bars(axs[2],np.vstack([a(p,"scaled_output").ravel(),a(p,"scaled_original_output").ravel()]),
                  ["F(ku)","kF(u)"],"縮放時的兩種結果")
    return finish(fig,"F(x)=Ax+b："+("b=0，兩條規則都成立" if p["info"]["linear"] else "固定偏移會改變線性規則"))

def square_plot(p):
    fig,axs=plt.subplots(1,2,figsize=(12.7,4.8))
    axs[0].plot(a(p,"grid").ravel(),a(p,"square_curve").ravel(),color=BLUE,lw=2.6)
    axs[0].axhline(0,color="#8995a5",lw=1);axs[0].axvline(0,color="#8995a5",lw=1);axs[0].grid(alpha=.2)
    axs[0].set_title("輸入 x，輸出 x²");axs[0].set_xlabel("x");axs[0].set_ylabel("x²")
    rows=[["縮放",e(p,"scale_actual")[0][0],e(p,"scale_required")[0][0],e(p,"scale_difference")[0][0]],
          ["相加",e(p,"add_actual")[0][0],e(p,"add_required")[0][0],e(p,"add_difference")[0][0]]]
    values(axs[1],rows,"把同一組數字放進兩邊",["規則","實際輸出","線性要求","差"])
    return finish(fig,"用具體代入判斷平方映射")

def transpose_plot(p):
    return grid(p,[("A","輸入 A"),("B","輸入 B"),("sum","先相加：A+B"),
                   ("A_transpose","Aᵀ"),("B_transpose","Bᵀ"),("sum_transpose","再轉置：(A+B)ᵀ")],
                "轉置改變排列，對應位置的相加保持")

def calculus_plot(p):
    fig,axs=plt.subplots(1,3,figsize=(16,4.9));xs=a(p,"x_grid").ravel()
    for i,label in enumerate(["f","g","αf+βg"]):
        axs[0].plot(xs,a(p,"function_values")[i],color=COLORS[i],lw=2,label=label)
        axs[1].plot(xs,a(p,"derivative_values")[i],color=COLORS[i],lw=2,label=(label if i<2 else "("+label+")")+"'")
    for ax,title in zip(axs[:2],["原來的三個多項式","逐項求導數"]):
        ax.axhline(0,color="#7b8797",lw=1);ax.grid(alpha=.2);ax.legend(fontsize=10)
        ax.set_xlabel("x");ax.set_title(title,pad=12)
        if all(np.allclose(line.get_ydata(),0) for line in ax.lines[:-1]):ax.set_ylim(-1,1)
    vals=a(p,"integrals").ravel();axs[2].bar(range(3),vals,color=COLORS[:3]);axs[2].set_xticks(range(3),["f","g","αf+βg"])
    axs[2].axhline(0,color="#7b8797",lw=1);axs[2].grid(axis="y",alpha=.2)
    bounds=e(p,"bounds")[0];axs[2].set_title("定積分：下限 "+bounds[0]+"，上限 "+bounds[1],pad=12)
    for i,v in enumerate(vals):axs[2].annotate(e(p,"integrals")[0][i],(i,v),xytext=(0,7 if v>=0 else -15),textcoords="offset points",ha="center",fontsize=11)
    span=max(1.,np.max(np.abs(vals)));axs[2].set_ylim(min(0,vals.min())-.25*span,max(0,vals.max())+.3*span)
    return finish(fig,"微分與定積分，都保留同一組組合係數")

def combination_plot(p):
    M=a(p,"column_contributions");fig,axs=plt.subplots(1,2,figsize=(13.2,4.8))
    x=np.arange(M.shape[0]);pos=np.zeros(M.shape[0]);neg=np.zeros(M.shape[0])
    for j in range(M.shape[1]):
        y=M[:,j];bottom=np.where(y>=0,pos,neg)
        axs[0].bar(x,y,bottom=bottom,color=COLORS[j%len(COLORS)],label="第"+str(j+1)+"欄的貢獻")
        pos+=np.maximum(y,0);neg+=np.minimum(y,0)
    axs[0].scatter(x,a(p,"output").ravel(),s=65,marker="D",color="#14283f",label="相加結果",zorder=5)
    axs[0].set_xticks(x,[str(i+1) for i in x]);axs[0].axhline(0,color="#7b8797",lw=1);axs[0].grid(axis="y",alpha=.2)
    axs[0].set_xlabel("輸出分量");axs[0].set_title("每個係數乘上它對應的欄");axs[0].legend(fontsize=9)
    table(axs[1],p,"column_contributions","各欄縮放後的完整數值")
    return finish(fig,"Ax 的每個輸出分量，都是同一列的各項加總")

def system_plot(p):
    info=p["info"];types={"none":"無解","unique":"唯一解","infinite":"無窮多解"}
    items=[("A","係數矩陣 A"),("b","右側 b"),("augmented_rref","完整增廣矩陣的 RREF")]
    if info["consistent"]:items += [("particular","一組特解 xₚ"),("null_basis","每個自由變數對應一欄"),("sample","這次參數得到的解")]
    else:items += [("certificate","把原方程組合起來的係數 y"),("certificate_on_A","yᵀA = 0"),("certificate_on_b","yᵀb：右側留下非零數")]
    return grid(p,items,types[info["solution_type"]]+"：rank="+str(info["rank"])+"，未知數="+str(info["columns"]))

def family_plot(p):
    T=a(p,"parameters");X=a(p,"solutions");fig,axs=plt.subplots(1,2,figsize=(14,5))
    for i,row in enumerate(X):axs[0].plot(np.arange(X.shape[1])+1,row,"o-",color=COLORS[i%len(COLORS)],label="x"+str(i+1),lw=1.7)
    axs[0].set_xticks(np.arange(X.shape[1])+1);axs[0].set_xlabel("參數組編號");axs[0].set_ylabel("各座標值")
    axs[0].set_title("改參數時，哪些座標跟著移動");axs[0].grid(alpha=.2);axs[0].legend(ncol=3,fontsize=10,loc="upper center",bbox_to_anchor=(.5,-.19),frameon=False)
    table(axs[1],p,"residuals","逐一代回原方程：Ax−b")
    return finish(fig,"每一欄是一組完整解；所有原方程都同時成立")

def op_label(op):
    if op["kind"]=="swap":return "R"+str(op["rows"][0]+1)+" ↔ R"+str(op["rows"][1]+1)
    if op["kind"]=="scale":return "R"+str(op["row"]+1)+" ← "+str(op["factor"])+" R"+str(op["row"]+1)
    return "R"+str(op["target"]+1)+" ← R"+str(op["target"]+1)+" + ("+str(op["factor"])+") R"+str(op["source"]+1)

def elementary_plot(p):
    items=[("initial","原增廣矩陣")]
    items += [(key,op_label(op)) for key,op in zip(p["info"]["state_arrays"][1:],p["info"]["operations"])]
    cols=2 if len(items)<=4 else 3
    return grid(p,items,"每一次操作都跨過右側常數欄",cols=cols)

def form_plot(p):
    info=p["info"];fig,axs=plt.subplots(1,3,figsize=(15,4.9));table(axs[0],p,"M","輸入矩陣")
    rows=[["零列都在下面",info["zero_rows_bottom"]],["領頭位置逐列向右",info["leading_increasing"]],
          ["領頭欄是標準向量",info["leading_standard"]],["REF",info["is_ref"]],["RREF",info["is_rref"]]]
    values(axs[1],[[a,"是" if b else "否"] for a,b in rows],"依條件逐項判讀",["條件","成立"])
    table(axs[2],p,"R","完成列化簡後的 RREF")
    return finish(fig,"看零的位置與領頭欄，辨認 REF／RREF")

def forms_compare(packets):
    fig,axs=plt.subplots(1,3,figsize=(16,5))
    for ax,key,title in zip(axs,["ref","not_ref","rref"],["REF：主元還可不是 1","領頭位置往左退：不是 REF","RREF：主元欄已清乾淨"]):table(ax,packets[key],"M",title)
    return finish(fig,"三張實際矩陣，逐一對照階梯形條件")

def correspondence_plot(p):
    fig,axs=plt.subplots(1,2,figsize=(14,5.2));table(axs[0],p,"A","原矩陣 A");table(axs[1],p,"R","整理後的 RREF")
    for ax in axs:
        for tb in ax.tables:
            for j in p["info"]["pivots"]:
                for i in range(p["info"]["rows"]):
                    tb[i,j].set_facecolor("#d9e9ff");tb[i,j].set_text_props(color="#174b8a")
    return finish(fig,"主元欄號："+", ".join(str(j+1) for j in p["info"]["pivots"])+"；回到 A 取同號的原欄")

def factorization_plot(p):
    return grid(p,[("C","從 A 取出的主元欄 C"),("coordinates","各欄對 C 的組合係數"),("reconstructed","C × 係數矩陣，重建 A"),
                   ("null_basis","把欄關係寫成零和係數"),("kernel_on_A","原矩陣乘這些係數"),("kernel_on_R","RREF 乘相同係數")],
                "每個非主元欄，都能用主元欄的係數寫回來")

def preserve_plot(p):
    return grid(p,[("coefficients","固定同一組欄係數 z"),("before_combination","原矩陣：Az"),("after_combination","列運算後：EAz"),
                   ("E","可逆列運算矩陣 E"),("recover_combination","再乘 E⁻¹ 回到 Az"),("rref_difference","兩個 RREF 相減")],
                "可逆列運算保留同一組係數的零和關係")

def separator_plot(p):
    n=p["info"]["all_columns_count"];q=p["info"]["rhs_variables"]
    return grid(p,[("M","整張數字表"),("all_columns_N",str(n)+" 欄都作係數：Null(M) 的基底"),("all_columns_R","整張表的 RREF"),
                   ("rhs_A","最後一欄作右側：係數部分"),("rhs_particular",str(q)+" 個未知數的一組特解（有解時）"),("rhs_null_basis",str(q)+" 個未知數的自由方向")],
                "固定同一份數字，先標清哪一欄是右側")

def reachable_plot(p):
    fig,axs=plt.subplots(1,2,figsize=(13.5,4.9));ds=a(p,"deltas").ravel();C=a(p,"compatibility")
    if C.shape[0]:
        for i,row in enumerate(C):axs[0].plot(ds,row,"o-",color=COLORS[i%len(COLORS)],label="左核條件"+str(i+1))
    else:axs[0].plot(ds,np.zeros(len(ds)),"o-",color=GREEN,label="所有右側都可達")
    axs[0].axhline(0,color="#7b8797",lw=1);axs[0].set_xlabel("右側的偏移 δ");axs[0].set_ylabel("yᵀb(δ)")
    axs[0].set_title("相容的右側使每個左核條件為 0");axs[0].grid(alpha=.2);axs[0].legend(fontsize=10)
    if len(ds)==1:axs[0].set_xticks(ds);axs[0].set_xlim(ds[0]-.5,ds[0]+.5)
    rows=[[str(i+1),e(p,"deltas")[0][i],{"none":"無解","unique":"唯一解","infinite":"無窮多解"}[typ]] for i,typ in enumerate(p["info"]["solution_types"])]
    values(axs[1],rows,"同一個 A，逐一換右側",["編號","δ","解的類型"])
    return finish(fig,"把右側移出欄空間，矛盾就會出現")

def transition_plot(p):
    from matplotlib.colors import ListedColormap
    T=a(p,"types");fig,ax=plt.subplots(figsize=(9.5,6.4))
    ax.imshow(T,cmap=ListedColormap(["#fae2e4","#dceafb","#dcefe4"]),vmin=-.5,vmax=2.5,aspect="auto")
    names=["無解","唯一","無窮多"]
    for i in range(T.shape[0]):
        for j in range(T.shape[1]):ax.text(j,i,names[int(T[i,j])],ha="center",va="center",fontsize=12)
    ax.set_xticks(range(T.shape[1]),e(p,"c_values")[0]);ax.set_yticks(range(T.shape[0]),e(p,"k_values")[0])
    ax.set_xlabel("右側 c");ax.set_ylabel("第二式的係數 k");ax.set_title("第一式 x₁+2x₂=3；第二式 2x₁+kx₂=c",pad=15)
    return finish(fig,"k=4 時，第二式是否重複取決於 c")

def generated_plot(p):
    info=p["info"];types={"none":"無解","unique":"唯一解","infinite":"無窮多解"}
    return grid(p,[("A","打亂後的係數矩陣"),("b","打亂後的右側"),("augmented_rref","重新消去的結果"),
                   ("known_R","出題時指定的係數 RREF"),("particular","一組特解（有解時）"),("null_basis","Null(A) 的基底")],
                "種子 "+str(info["seed"])+"："+types[info["solution_type"]]+"，Null(A) 維度 "+str(info["nullity"]))

def zero_compare(packets):
    fig,axs=plt.subplots(1,2,figsize=(12,4.6))
    table(axs[0],packets["zero"],"augmented_rref","左側與右側全零：任意輸入都成立")
    table(axs[1],packets["zero_inconsistent"],"augmented_rref","左側全零、右側非零：無解")
    return finish(fig,"零矩陣的解況由右側決定")

RENDERERS={"blackbox":blackbox_plot,"affine":affine_plot,"square":square_plot,"transpose":transpose_plot,
"calculus":calculus_plot,"combination":combination_plot,"system":system_plot,"family":family_plot,
"elementary":elementary_plot,"form":form_plot,"correspondence":correspondence_plot,"factorization":factorization_plot,
"preserve":preserve_plot,"separator":separator_plot,"reachable":reachable_plot,"transition":transition_plot,"generated":generated_plot}

META=[
("01-blackbox","blackbox","blackbox","兩個獨立輸入的輸出，決定整個三乘二線性系統；相加後得到 (10,12,14)。","已知輸入與輸出矩陣、恢復的 A、係數及兩種算法的三個相同輸出。"),
("02-affine","affine","affine","固定偏移 b=(1,−2) 在相加時多出一份，兩側的結果便不同。","三面板依序顯示偏移向量、相加的兩種輸出及縮放的兩種輸出。"),
("03-square","square","square","取 x=y=1、k=2，平方的實際輸出為 4，兩條線性規則各要求 2。","左側平方曲線，右表將縮放與相加的實際值、要求值及差值並排。"),
("04-transpose","transpose","transpose","兩個三乘二矩陣先相加再轉置，與分別轉置再相加得到同一張兩乘三數字表。","上排兩個輸入矩陣及它們的和，下排兩個轉置及和的轉置。"),
("05-calculus","calculus","calculus","h=2x²−3x 的導數是 4x−3；從 0 到 2 的積分是 −2/3，同一組係數在兩種運算裡都保留。","三面板比較 f=x²、g=3x、h=2f−g 的曲線、導數與定積分。"),
("06-combination","combination","combination","各欄乘上 1、2、3 後相加，兩個輸出分量是 14、32。","每個輸出分量用堆疊長條呈現三欄貢獻，菱形標出相加結果；右表列出各項。"),
("07-dependent","dependent","system","第三欄等於前兩欄之和；全部解是 (2−t,2−t,t)。","原矩陣、右側、RREF、特解、零空間基底與 t=1 時的解。"),
("08-small-system","unique","system","兩條原方程消去後得到 x₁=3、x₂=1。","兩列兩欄係數與右側經 RREF 讀出唯一解，零空間基底沒有欄。"),
("09-tall-unique","tall_unique","system","三條方程中有一條重複條件，兩個未知數仍各有主元，答案是 (2,3)。","三列兩欄係數、右側 (2,3,5) 及末列為零的增廣 RREF。"),
("10-inconsistent","inconsistent","system","只將第三個右側從 5 改為 6，便得到 0=1；左核係數指出矛盾如何由原方程組成。","增廣 RREF 的矛盾列，搭配 y、yᵀA=0 與非零 yᵀb。"),
("11-five-variables","five_variables","system","取 x₂=1、x₄=2，五個分量依序是 (6,1,−3,2,2)。","五未知數的 RREF、特解、兩欄零空間基底與指定參數解。"),
("12-five-family","five_family","family","九組不同的自由參數都讓原方程成立；座標改變，代回殘差維持零。","左側畫九組解的五個座標，右表列出四條原方程的零殘差。"),
("13-row-steps","elementary","elementary","三個可逆列運算依序消掉 x₁、縮放第二列、再清掉 x₂；右側常數每次一起更新。","原增廣矩陣與三次列運算後的數字表，終點是單位矩陣接 (3,1)。"),
("14-forms",None,"forms_compare","領頭位置依序向右就形成 REF；RREF 進一步讓主元欄成為不同的標準向量。","三面板比較合法 REF、領頭欄號為 1、3、2、6 的非 REF，以及 RREF。"),
("15-pivot-columns","correspondence","correspondence","由 RREF 找出第 1、3、4 欄，再回到原矩陣取這三欄。","原四列六欄矩陣與 RREF 並排，同號主元欄以藍底標示。"),
("16-column-coordinates","correspondence","factorization","把三個主元欄排成 C，再乘上 RREF 的前三列，就重建全部六欄。","主元欄、每欄係數、重建矩陣與三組零和係數，後兩表殘差全零。"),
("17-preserve-relations","preserve","preserve","(5,0,3,−2,0,1) 把原矩陣的欄抵銷；做完可逆列運算，相同係數仍抵銷。","原矩陣與變換矩陣作用於同一組係數的零向量，另列 E 與兩個 RREF 的差。"),
("18-separator","separator","separator","六欄全作係數時有三個自由方向；最後一欄改當右側，變成五未知數、兩個自由方向。","同一張數字表在兩種欄位用途下的零空間基底與五未知數特解。"),
("19-reachable","reachable","reachable","這組偏移只在 δ=0 時保留相容性；其餘右側讓左核條件成為非零數。","左圖顯示右側偏移與左核內積，右表列出五個偏移的解況。"),
("20-transition","transition","transition","k≠4 時有唯一解；k=4、c=6 時兩式重複，其餘 k=4 的格子無解。","五乘五參數格以三種底色與文字標出唯一、無窮多及無解。"),
("21-generated-free","generated_free","generated","先指定三個主元與三個自由方向，再用可逆列運算打亂；解的維度保持三。","種子產生的四列六欄系統、指定 RREF、實際化簡結果及完整解的組件。"),
("22-generated-none","generated_none","generated","出題時保留一條矛盾，再打亂方程；重新消去仍會找回無解的證據。","隨機列混合後的矩陣及其矛盾增廣 RREF，特解欄留空。"),
("23-zero",None,"zero_compare","零係數矩陣配零右側時，所有輸入都成立；配非零右側時，方程產生矛盾。","兩張增廣矩陣並排，左側全零，右側含最後一欄主元。")
]

def render_all(data,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);packets=data["packets"];manifest=[]
    for slug,key,renderer,caption,alt in META:
        fig=globals()[renderer](packets) if key is None else RENDERERS[renderer](packets[key])
        png=out/(slug+".png");webp=out/(slug+".webp");fig.savefig(png,dpi=125,bbox_inches="tight");plt.close(fig)
        with Image.open(png) as im:im.convert("RGB").save(webp,"WEBP",quality=91,method=6);width,height=im.size
        manifest.append({"key":slug,"kind":"computed","path":webp.as_posix(),"native_path":png.as_posix(),
                         "packet":key,"renderer":renderer,"caption":caption,"alt":alt,"width":width,"height":height})
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--data",default="experiments/output/linear-system-review2022/main/calculations.json")
    parser.add_argument("--out",default="assets/diagrams/linear-system-review2022");args=parser.parse_args()
    data=json.loads(Path(args.data).read_text(encoding="utf-8"));result=render_all(data,args.out);print(json.dumps({"figures":len(result)}),flush=True)
