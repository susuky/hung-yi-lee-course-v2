"""Plots read the saved exact packets; no experiment build is called."""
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
plt.rcParams.update({"font.size":12,"axes.titlesize":14,"axes.labelsize":12,"axes.unicode_minus":False,"mathtext.fontset":"stix","figure.facecolor":"#f8fafc","axes.facecolor":"white","savefig.facecolor":"#f8fafc"})
BLUE="#2369bd";ORANGE="#d97816";GREEN="#237c5e";RED="#bb414d";PURPLE="#7756a6"
COLORS=[BLUE,ORANGE,GREEN,RED,PURPLE,"#4e8190"]
def a(p,k):return np.array(p["arrays"][k],float).reshape(p["shapes"][k])
def e(p,k):return p["exact"][k]
def complex_array(p,k):return np.any(np.abs(np.asarray(p["imaginary_arrays"].get(k,[]),float))>1e-12)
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
        ax.axis("off");ax.set_title(title,pad=12);ax.text(.5,.45,f"{rows} × {cols}\n"+("沒有欄向量" if cols==0 else "沒有列向量"),ha="center",va="center",fontsize=15);return
    numbers=a(p,key)
    content=[[x if len(x)<26 else f"{numbers[i,j]:.5g}" for j,x in enumerate(row)] for i,row in enumerate(e(p,key))]
    values(ax,content,title)
def grid(p,items,title,cols=3):
    rows=math.ceil(len(items)/cols);fig,axs=plt.subplots(rows,cols,figsize=(4.6*cols,3.7*rows),squeeze=False)
    for ax,(key,label) in zip(axs.flat,items):table(ax,p,key,label)
    for ax in list(axs.flat)[len(items):]:ax.axis("off")
    return finish(fig,title)
def arrow_plot(ax,V,labels,title,limit=None):
    V=np.asarray(V,float)
    ax.set_title(title,pad=12);ax.axhline(0,color="#a7b2c2",lw=1);ax.axvline(0,color="#a7b2c2",lw=1);ax.grid(alpha=.2)
    handles=[];seen=set()
    for j in range(V.shape[1]):
        if j in seen:continue
        ids=[k for k in range(j,V.shape[1]) if np.allclose(V[:,k],V[:,j],atol=1e-12)]
        seen.update(ids);lab=" = ".join(labels[k] for k in ids);v=V[:,j];color=COLORS[j%len(COLORS)]
        if np.linalg.norm(v)<1e-12:ax.scatter(0,0,s=55,color=color,zorder=4);lab+=" = 0"
        else:ax.annotate("",xy=v,xytext=(0,0),arrowprops=dict(arrowstyle="-|>",color=color,lw=2.5,mutation_scale=16))
        handles.append(Line2D([0],[0],color=color,lw=2.5,label=lab))
    lim=limit or 1.25*max(1.,float(np.max(np.abs(V))) if V.size else 0.)
    ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim);ax.set_aspect("equal");ax.set_xlabel("第1座標");ax.set_ylabel("第2座標")
    if handles:ax.legend(handles=handles,loc="upper left",bbox_to_anchor=(1.02,1),fontsize=10)
    else:ax.text(.5,.66,"沒有非零方向",transform=ax.transAxes,ha="center",bbox=dict(facecolor="white",edgecolor="none",pad=3),zorder=5)
def eigenspectrum(p,prefix):
    return p["info"][prefix+"_spectrum"]["eigenvalues"]
def spectrum_rows(p,prefix):
    return [[str(r["value"]).replace("I","i"),r["algebraic_multiplicity"],r["geometric_multiplicity"]] for r in eigenspectrum(p,prefix)]
def scalar_plot(p):
    if p["shapes"]["A"][0]==2:
        fig,axs=plt.subplots(1,3,figsize=(14,4.8));v=a(p,"x");w=a(p,"Ax");lim=1.25*max(1.,np.abs(v).max(),np.abs(w).max())
        arrow_plot(axs[0],v,["x"],"原向量",lim);arrow_plot(axs[1],w,["Ax"],"作用後的向量",lim)
        table(axs[2],p,"A_eig0_kernel","特徵空間的一組基底")
        return finish(fig,"所有非零方向都對應 λ="+p["info"]["scalar"])
    return grid(p,[("A","純量矩陣"),("A_eig0_kernel","特徵空間基底"),("x","原向量"),("Ax","輸出")],"純量算子的整個空間",2)
def eigenpairs_plot(p):
    checks=[["v"+str(i+1),"是" if b else "否"] for i,b in enumerate(p["info"]["valid_eigenvectors"])]
    fig,axs=plt.subplots(2,3,figsize=(13.8,7.4))
    for ax,(key,label) in zip(axs.flat,[("A","矩陣 A"),("V","逐欄輸入向量"),("values","各欄指定的 λ"),("AV","直接計算 AV"),("residual","AV−VΛ")]):table(ax,p,key,label)
    values(axs.flat[-1],checks,"是否為對應的特徵向量",["向量","非零且等式成立"])
    return finish(fig,"零向量滿足等式；特徵向量還要通過非零條件")
def invertibility_plot(p):
    if p["info"]["invertible"]:
        return grid(p,[("A","矩陣 A"),("inverse","反矩陣"),("zero_space_kernel","零特徵空間的基底"),("A_eig0_kernel","A 的第一個特徵方向")],"A 可逆：零特徵空間只有零向量",2)
    return grid(p,[("A","矩陣 A"),("zero_space_rref","RREF"),("zero_space_kernel","零特徵空間的基底"),("zero_space_kernel_residual","代回 A 的結果")],"有非零向量被送到零，A 就是奇異矩陣",2)
def row_sum_plot(p):
    title="每一列的總和相同：全1向量是特徵向量" if p["info"]["common_row_sum"] else "各列總和不同：檢查全1向量的代入差"
    return grid(p,[("A","逐列相加"),("ones","全1向量"),("row_sums","A 乘全1向量"),("row_candidate","用第一列總和作候選 λ"),("row_residual","A1−λ1"),("column_sums","各欄總和")],title)
def power_plot(p):
    k=p["info"]["power"]
    items=[("A","原矩陣 A"),("power_matrix","A 的 "+str(k)+" 次方"),("x","輸入向量"),("Ax","A x"),("power_x","A 的次方作用於 x"),("predicted_power_x","指定 λ 的同次方乘 x")]
    fig=grid(p,items,"先檢查 A 的特徵方向，再比較次方作用")
    return fig
def nilpotent_plot(p):
    fig,axs=plt.subplots(1,3,figsize=(14.8,4.9))
    table(axs[0],p,"A","上移矩陣 A")
    traj=a(p,"trajectory");ks=a(p,"step_indices").ravel()
    for i,row in enumerate(traj):axs[1].plot(ks,row,marker="o",color=COLORS[i%len(COLORS)],label="座標"+str(i+1))
    axs[1].set_title("每乘一次，座標向前移");axs[1].set_xlabel("次數 k");axs[1].set_ylabel("Aᵏx 的分量");axs[1].grid(alpha=.25)
    axs[1].legend(fontsize=10)
    if not np.any(traj):axs[1].set_ylim(-1,1)
    table(axs[2],p,"trajectory","每一欄是一個時間點")
    return finish(fig,"冪零指數："+str(p["info"]["nilpotence_index"]))
def independence_plot(p):
    fig,axs=plt.subplots(2,3,figsize=(13.8,7.4))
    items=[("A","由指定特徵方向組成的 A"),("P","特徵向量逐欄排好"),("coefficients","線性組合的係數"),("combination","目前線性組合"),("denominators","各個 λ 差的乘積"),("isolated_columns","逐次消去其餘方向")]
    for ax,(key,label) in zip(axs.flat,items):table(ax,p,key,label)
    title="不同的 λ 讓每個係數都能單獨讀出" if p["info"]["distinct_eigenvalues"] else "重複的 λ 會讓對應的隔離因子變成零"
    return finish(fig,title)
def polynomial_plot(p):
    fig,axs=plt.subplots(1,2,figsize=(12.8,4.8));x=a(p,"t_samples").ravel();y=a(p,"f_samples").ravel()
    axs[0].plot(x,y,color=BLUE,lw=2);axs[0].axhline(0,color="#7e8c9f",lw=1);axs[0].axvline(0,color="#b6c0cd",lw=1)
    spectrum=eigenspectrum(p,"A");real=[]
    for r in spectrum:
        if r["real"]:
            key=r["prefix"]+"_value";v=a(p,key)[0,0]
            if x[0]<=v<=x[-1]:axs[0].scatter([v],[0],color=ORANGE,zorder=5);real.append((v,r["value"]))
    for j,(v,label) in enumerate(real):axs[0].annotate("λ="+label,(v,0),xytext=(4,12+18*(j%2)),textcoords="offset points",fontsize=10,bbox=dict(facecolor="white",edgecolor="none",alpha=.9))
    axs[0].set_title("f(t)=det(A−tI)");axs[0].set_xlabel("t");axs[0].set_ylabel("f(t)");axs[0].grid(alpha=.25)
    values(axs[1],spectrum_rows(p,"A"),"根與兩種重數",["λ","代數重數","幾何重數"])
    return finish(fig,"多項式的零點，對應矩陣的特徵值")
def negative_plot(p):
    n=p["info"]["dimension"];fig,axs=plt.subplots(1,3,figsize=(14.8,4.8))
    table(axs[0],p,"A_coefficients","A：由最高次到常數");table(axs[1],p,"negative_A_coefficients","−A：由最高次到常數")
    rows=[["t^"+str(k),s] for k,s in zip(range(n,-1,-1),e(p,"sign_factors")[0])]
    values(axs[2],rows,"每一項係數乘上的符號",["次方","符號"])
    return finish(fig,"f₋A(t)=(−1)ⁿ fA(−t)，n="+str(n))
def multiplicity_plot(p):
    examples=p["info"]["examples"];vals=p["info"]["values"]
    fig,axs=plt.subplots(1,2,figsize=(12.8,4.8))
    rows=[list(x["multiplicities"]) for x in examples]
    values(axs[0],rows,"所有可行的代數重數",["λ="+v for v in vals],empty_label="沒有可行分配")
    if examples:
        dims=[list(x["geometric_dimensions"]) for x in examples]
        values(axs[1],dims,"具體構造的特徵空間維度",["λ="+v for v in vals])
    else:
        axs[1].axis("off");axs[1].text(.5,.5,"維度條件與矩陣階數不相容",ha="center",va="center")
    return finish(fig,"總共 "+str(p["info"]["dimension"])+" 維，找到 "+str(len(examples))+" 種重數分配")
def multiplicity_matrices_plot(p):
    ex=p["info"]["examples"]
    if not ex:return multiplicity_plot(p)
    cols=min(3,len(ex));rows=math.ceil(len(ex)/cols);fig,axs=plt.subplots(rows,cols,figsize=(4.7*cols,4.1*rows),squeeze=False)
    for ax,r in zip(axs.flat,ex):table(ax,p,r["prefix"],"代數重數 "+str(tuple(r["multiplicities"])))
    for ax in list(axs.flat)[len(ex):]:ax.axis("off")
    return finish(fig,"每一種重數都能用實際矩陣做到")
def scale_plot(p):
    fig,axs=plt.subplots(1,3,figsize=(14.8,4.8))
    table(axs[0],p,"A","原矩陣");table(axs[1],p,"scaled_A","乘上 c="+p["info"]["scale"])
    rows=[[m["old_value"],m["new_value"],m["old_dimension"],m["new_dimension"]] for m in p["info"]["mappings"]]
    values(axs[2],rows,"特徵值與空間維度對照",["原λ","新λ","原維度","新維度"])
    return finish(fig,"c≠0 時沿用各特徵空間；c=0 時合成整個空間")
def transpose_plot(p):
    V=a(p,"A_eigenvectors");U=a(p,"transpose_A_eigenvectors")
    if V.shape[0]==2 and not complex_array(p,"A_eigenvectors") and not complex_array(p,"transpose_A_eigenvectors"):
        fig,axs=plt.subplots(1,3,figsize=(15.5,5.1));lv=e(p,"A_vector_eigenvalues")[0];lu=e(p,"transpose_A_vector_eigenvalues")[0]
        lim=1.25*max(1.,np.abs(V).max() if V.size else 0,np.abs(U).max() if U.size else 0)
        arrow_plot(axs[0],V,["λ="+x for x in lv],"A 的右特徵向量",lim)
        arrow_plot(axs[1],U,["λ="+x for x in lu],"Aᵀ 的特徵向量",lim)
        table(axs[2],p,"left_right_products","左向量ᵀ × 右向量")
        title="不同 λ 的左右配對，內積等於零" if len(set(lv))>1 else "同一 λ 的左右配對：直接計算內積"
        return finish(fig,title)
    return grid(p,[("A","A"),("transpose_A","Aᵀ"),("A_eigenvectors","右特徵向量"),("transpose_A_eigenvectors","轉置的特徵向量"),("left_right_products","左右配對"),("orthogonality_identity","(μ−λ) uᵀv")],"轉置保留特徵值與空間維度")
def similarity_plot(p):
    V=a(p,"A_eigenvectors");columns=[a(p,m["transported_array"]) for m in p["info"]["mappings"]];W=np.column_stack(columns) if columns else np.zeros((V.shape[0],0))
    if V.shape[0]==2 and not complex_array(p,"A_eigenvectors"):
        fig,axs=plt.subplots(1,3,figsize=(15.5,5.1));labels=["λ="+x for x in e(p,"A_vector_eigenvalues")[0]]
        lim=1.25*max(1.,np.abs(V).max() if V.size else 0,np.abs(W).max() if W.size else 0)
        arrow_plot(axs[0],V,labels,"A 的特徵向量",lim);arrow_plot(axs[1],W,labels,"乘 P⁻¹ 後的向量",lim);table(axs[2],p,"P","把新座標送回原座標的 P")
        return finish(fig,"P⁻¹ 把 A 的特徵空間送到 B=P⁻¹AP")
    return grid(p,[("A","原矩陣 A"),("P","可逆座標矩陣 P"),("B","P⁻¹AP"),("A_eig0_kernel","原第一個特徵空間基底"),("transported_0","搬過去的一整組基底"),("transport_residual_0","代回 B−λI")],"重根的整個基底一起搬，維度保持")
def basis_change_plot(p):
    title="這組新向量仍是一組基底" if p["info"]["is_basis"] else "新向量的秩："+str(p["info"]["new_rank"])
    return grid(p,[("space_kernel","原特徵空間基底 N"),("change","係數矩陣 C"),("new_vectors","新向量 NC"),("new_residual","代回 A−λI")],title,2)
def repeated_plot(p):
    fig,axs=plt.subplots(1,3,figsize=(14.8,4.8));table(axs[0],p,"scalar_A","純量矩陣");table(axs[1],p,"chain_B","加上上移鏈")
    dims=[p["info"]["scalar_dimension"],p["info"]["chain_dimension"]];bars=axs[2].bar(["純量矩陣","上移鏈矩陣"],dims,color=[BLUE,ORANGE])
    axs[2].bar_label(bars,padding=3);axs[2].set_ylim(0,max(dims)+.8);axs[2].set_ylabel("特徵空間維度");axs[2].set_title("同一根的可用獨立方向")
    return finish(fig,"相同的特徵多項式，可以留下不同數目的特徵方向")
def shift_plot(p):
    fig,axs=plt.subplots(1,3,figsize=(14.8,4.8));table(axs[0],p,"A","原矩陣 A");table(axs[1],p,"shifted_A","A+cI")
    rows=[[x["value"],y["value"]] for x,y in zip(eigenspectrum(p,"A"),eigenspectrum(p,"shifted_A"))]
    values(axs[2],rows,"每個特徵值加上 c="+e(p,"shift")[0][0],["原λ","新λ"])
    return finish(fig,"加上 cI，沿原方向平移特徵值")
def polynomial_action_plot(p):
    return grid(p,[("A","矩陣 A"),("coefficients_ascending","p(t)：由常數項往高次"),("polynomial_A","把 A 代入多項式"),("x","特徵向量 v"),("actual","p(A)v"),("predicted","p(λ)v")],"沿一條特徵方向，矩陣多項式變成純量多項式")
def generalized_plot(p):
    fig,axs=plt.subplots(1,3,figsize=(14.8,4.8));table(axs[0],p,"A","帶著同一個重根的 A");table(axs[1],p,"nilpotent_part","減掉 λI 之後")
    xs=a(p,"powers").ravel();ys=a(p,"kernel_dimensions").ravel()
    axs[2].plot(xs,ys,marker="o",lw=2.5,color=BLUE)
    axs[2].set_xticks(xs);axs[2].set_yticks(range(int(ys.max())+1));axs[2].set_ylim(-.2,max(1,ys.max())+.4)
    axs[2].set_xlabel("次方 k");axs[2].set_ylabel("Null((A−λI)ᵏ) 的維度");axs[2].grid(alpha=.25);axs[2].set_title("核的維度隨次方變化")
    return finish(fig,"觀察各次方的核維度")
RENDERERS={"scalar":scalar_plot,"eigenpairs":eigenpairs_plot,"invertibility":invertibility_plot,"row_sum":row_sum_plot,"power":power_plot,"nilpotent":nilpotent_plot,"independence":independence_plot,"polynomial":polynomial_plot,"negative":negative_plot,"multiplicity":multiplicity_plot,"multiplicity_matrices":multiplicity_matrices_plot,"scale":scale_plot,"transpose":transpose_plot,"similarity":similarity_plot,"basis_change":basis_change_plot,"repeated":repeated_plot,"shift":shift_plot,"polynomial_action":polynomial_action_plot,"generalized":generalized_plot}
META=[
("01-identity","identity","scalar","單位矩陣把 x=(2,−1) 原樣送回，整個平面是 λ=1 的特徵空間。","原向量與作用後向量相同，右側以兩個座標向量為整個平面的基底。"),
("02-zero","zero","scalar","零矩陣把任何向量送到原點，λ=0 的特徵空間仍是整個平面。","原向量箭頭、輸出的零點標記與兩欄單位基底。"),
("03-check-vectors","valid_and_zero_vectors","eigenpairs","前兩欄是特徵向量；第三欄雖然代入差為零，向量本身為零。","三欄輸入、指定特徵值、矩陣乘積、零殘差與逐欄非零檢查。"),
("04-zero-eigenspace","singular_zero_space","invertibility","A=[[1,2],[2,4]] 把 (−2,1) 送到零，這條線就是它的零特徵空間。","奇異矩陣、秩一RREF、核基底(−2,1)與零代回結果。"),
("05-inverse","inverse_q81","invertibility","A 的特徵值是 1、2，反矩陣沿同一組方向作用，倍數變成 1、1/2。","A、其反矩陣、0維零特徵空間與第一條特徵方向。"),
("06-row-sums","row_sum","row_sum","三列總和都是 2，所以全1向量的輸出是 (2,2,2)。","3×3矩陣、全1向量、列和、候選值2、零殘差與欄和。"),
("07-power","square_q81","power","沿 λ=2 的方向連乘兩次，(2,−1) 被放大為 (8,−4)。","原矩陣、平方矩陣、特徵向量及一次與兩次作用的結果。"),
("08-power-collision","power_collision","power","diag(1,−1) 平方後成為 I，原先兩種倍數合成同一個特徵值。","反射矩陣、單位平方、向量(1,1)、一次輸出(1,−1)與兩次輸出(1,1)。"),
("09-nilpotent","nilpotent_three","nilpotent","(1,2,3) 沿著上移鏈變成 (2,3,0)、(3,0,0)，第三次到達零。","三階上移矩陣、各座標隨乘法次數的折線與完整向量軌跡。"),
("10-two-values","distinct_two","independence","用 A−5I 消掉 λ=5 的方向，λ=2 的係數就能單獨留下。","兩個獨立特徵向量、線性組合、特徵值差與隔離出的向量欄。"),
("11-three-values","distinct_three","independence","三個互異特徵值也能逐一隔離；差的乘積全部非零。","三階矩陣、三個特徵方向、係數、線性組合與三欄隔離結果。"),
("12-polynomial","polynomial_q81","polynomial","t²−3t+2 的兩個零點是 1、2；每個根都各提供一條特徵方向。","特徵多項式曲線、兩個實根與代數/幾何重數比較表。"),
("13-negative-signs","negative_odd","negative","三階矩陣取負後，係數依 f₋A(t)=−fA(−t) 改變，最高次仍是 −t³。","A與−A的多項式係數，及各次方所乘的正負符號。"),
("14-four-multiplicities","multiplicity_q77","multiplicity","−9 的特徵空間只有一維，仍可對應三次、二次或一次根。","第77題三種代數重數分配，以及每個具體構造的幾何重數。"),
("15-four-realizations","multiplicity_q77","multiplicity_matrices","上移鏈讓重複的 −9 共用一條特徵方向，三種分配都有實際矩陣。","三個4×4矩陣，分別以−9的三階鏈、二階鏈與單一對角項實現。"),
("16-five-multiplicities","multiplicity_q78","multiplicity","最低維度 1+2+2 已等於 5，代數重數唯一固定為 (1,2,2)。","三個特徵值4、6、7的唯一重數分配與對應幾何維度。"),
("17-negative-scaling","scale_minus_three","scale","乘上 −3，特徵值 1、2 變成 −3、−6，兩個特徵空間的維度保持1。","A、−3A與逐特徵值的數值及維度對照。"),
("18-zero-scaling","scale_zero","scale","乘數 c=0 時，原本兩條特徵線合進整個二維零特徵空間。","A、零矩陣與兩個原特徵值都映到0、空間維度變為2的對照。"),
("19-transpose-directions","transpose_q83","transpose","右向量 (−2,1)、(−1,1) 與左向量 (1,1)、(1/2,1) 的交叉配對內積為零。","A與Aᵀ的兩組不同方向，及左向量轉置乘右向量的對角表。"),
("20-defective-transpose","transpose_defective","transpose","這個重根例中，右特徵向量水平、左特徵向量垂直；同 λ 的內積也可能為零。","2×2上移鏈矩陣的左右特徵方向與零內積表。"),
("21-similarity-directions","similarity_q84","similarity","乘上 P⁻¹ 後，(−2,1)、(−1,1) 變成 (−3,1)、(−2,1)，仍對應 6、7。","A與相似矩陣B的特徵方向對照，右側列出P=[[1,1],[0,1]]。"),
("22-similarity-repeated","similarity_repeated","similarity","λ=2 的兩個基底一起經 P⁻¹ 搬移，代回 B−2I 仍全部為零。","三階相似矩陣、座標矩陣、二維特徵空間原基底與搬移後基底。"),
("23-change-basis","basis_repeated","basis_change","同一個二維特徵空間可用 e₁、e₂，也可用 e₁+e₂、e₁−e₂。","原特徵基底、可逆2×2換欄矩陣、新基底與零殘差。"),
("24-same-polynomial","same_polynomial","repeated","2I 與三階上移鏈矩陣都有 (2−t)³，特徵空間卻分別有3維與1維。","兩個具有相同特徵多項式的矩陣與特徵空間維度長條圖。"),
("25-kernel-growth","kernel_growth","generalized","對三階鏈反覆乘 A+9I，核空間的維度依序從0長到1、2、3。","原鏈矩陣、減去−9I後的上移部分，以及核維度隨次方增加的折線。"),
("26-polynomial-action","polynomial_action","polynomial_action","p(t)=1−3t+2t²，在 λ=2 的方向上等同乘 p(2)=3。","p(A)、特徵向量(2,−1)與兩種算法都得到(6,−3)。"),
("27-complex-roots","complex_rotation","polynomial","90度旋轉的特徵多項式是 t²+1；表內列出複數根 i 與 −i。","正值拋物線沒有實軸交點，右表顯示兩個複數特徵值及各自重數1。"),
("28-shift","shift_q81","shift","A−I 把特徵值 1、2 平移成 0、1，因此變成奇異矩陣。","A、A−I與兩個特徵值的平移對照。")
]
def render_all(data_path,out_dir,web_dir=None):
    data=json.loads(Path(data_path).read_text(encoding="utf-8"));out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    web=Path(web_dir) if web_dir else None
    if web:web.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for name,case,renderer,caption,alt in META:
        fig=RENDERERS[renderer](data["cases"][case]);native=out/(name+".png");fig.savefig(native,dpi=125,bbox_inches="tight");plt.close(fig)
        with Image.open(native) as im:
            w,h=im.size;path=native.as_posix()
            if web:
                dest=web/(name+".webp");im.convert("RGB").save(dest,quality=90,method=6);path=dest.as_posix()
        manifest.append({"name":name,"case":case,"renderer":renderer,"path":path,"native_path":native.as_posix(),"kind":"computed_figure","width":w,"height":h,"caption":caption,"alt":alt,"data_path":str(data_path)})
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"manifest":str(out/"manifest.json")},ensure_ascii=False));return manifest
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--data",default="experiments/output/eigenvalue-polynomial-exercises-2021/main/calculations.json");ap.add_argument("--out",default="experiments/output/eigenvalue-polynomial-exercises-2021/main/figures");ap.add_argument("--web",default="assets/diagrams/eigenvalue-polynomial-exercises-2021")
    z=ap.parse_args();render_all(z.data,z.out,z.web)
