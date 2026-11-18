"""Figures for the saved orthogonal-projection calculations."""
from pathlib import Path
from fractions import Fraction
import argparse,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from PIL import Image
plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],
                     "font.size":12,"axes.titlesize":15,"axes.labelsize":12,
                     "mathtext.fontset":"dejavusans","axes.unicode_minus":True,
                     "figure.facecolor":"white","savefig.facecolor":"white"})
BLUE="#24638d";ORANGE="#ce772e";GREEN="#2c896f";RED="#b44745";GRAY="#737d87"
META={
1:("complement-and-set","從每一個向量讀正交補","左圖是通過原點的直線及其正交直線；右圖的集合只含一個非零向量，正交補仍是一條直線。",
"正交補由內積為零決定。右圖的集合S只有一個非零點，S與正交補沒有交點；把S換成它張成的直線後，交點才是零向量。"),
2:("r4-complement","四維例子的兩個自由變數","原課兩個向量轉成兩條方程，RREF和兩個正交補基底並排。",
"兩個自由變數給出(0,1,1,0)與(-3,-1,0,1)。右側的零矩陣逐一檢查兩個原向量與兩個正交補向量的內積。"),
3:("r4-decomposition","四個分量，一個正交分解","四組長條顯示原向量、投影與正交殘差，右側列平方長度及內積。",
"每一個分量都滿足v=w+z；兩個部分的內積為零，所以平方長度也能相加。"),
4:("line-decomposition","把(4,1)投到方向(2,1)","平面上顯示原向量、投影與從投影終點接回原向量的殘差。",
"投影點為(18/5,9/5)，殘差為(2/5,-4/5)。殘差與整條直線垂直，長度為2/√5。"),
5:("closest-point","沿直線移動，哪裡最近？","左圖對照三個候選點到原向量的線段，右圖畫出距離平方隨係數的變化。",
"候選點寫成c(2,1)，距離平方在c=9/5時最小。離開這個係數後，增加量正是直線上兩點距離的平方。"),
6:("line-projector","同一個矩陣，把整個圓投成線段","左圖將單位圓上的向量投到固定直線，右圖列投影矩陣和標準基底的輸出。",
"矩陣的兩欄分別是e₁、e₂的投影。任何向量都依原係數組合這兩欄，因此投影是一個線性映射。"),
7:("plane-projection","平面上的最近點","三維圖畫出平面x-y+2z=0、v=(1,3,4)、投影(0,4,2)與垂直殘差。",
"從v減去(1,-1,2)就落到平面。這個殘差平行於平面的法向量，距離為√6。"),
8:("plane-gram","先解兩個係數，再回到三維","三個表格依序列出基底矩陣、Gram矩陣與逆矩陣，以及最後的投影矩陣。",
"C有三列兩欄，CᵀC是二階方陣，P是三階方陣。各矩陣的尺寸對應係數空間與原空間。"),
9:("basis-invariance","換基底，係數改變，投影點相同","左圖對照兩組基底的係數，右圖對照兩條路徑得到的三維投影分量。",
"把C換成CS後，係數由(4,2)變成(0,2)，乘回各自的基底後仍得到(0,4,2)。"),
10:("orthogonal-versus-oblique","投到同一條線，距離可以不同","同一個點分別沿垂直方向與斜方向投到x軸。",
"兩個矩陣都滿足P²=P。正交投影的殘差垂直於x軸，長度1；此例斜投影的殘差長度為√5。"),
11:("redundant-coefficients","許多係數，對應同一個投影","左圖是三個係數隨自由參數變化，右圖是三個重建分量。",
"第三欄等於前兩欄的和，因此係數能沿Null(C)移動。右圖的三個輸出分量各自保持不變。"),
12:("two-geometries","垂直誤差與正交殘差，畫在哪裡？","左圖在xy散點圖畫垂直誤差，右圖在三維觀測空間畫反應向量及其投影。",
"左邊每條誤差線固定同一個x；右邊把三個y排成向量，整個殘差向量與C的兩個欄向量都垂直。"),
13:("coefficient-landscapes","係數唯一時是一個低點，冗餘時是一條谷底","兩幅等高線比較三個不同x與三個相同x的平方誤差。",
"不同x的案例只有一組最小平方係數。全部x=2時，a₀+2a₁=3整條線都達到相同最小值。"),
14:("constant-input","所有x相同，斜率還能改","左圖三條候選直線都通過(2,3)，右側列出係數關係與最短係數向量。",
"三個觀測值是1、3、5，最接近的共同預測為平均值3。任何滿足a₀+2a₁=3的係數都有相同擬合值。"),
15:("rod-fit","用五根連桿估計完成重量","左圖畫五筆原課資料與精確最小平方直線，右圖列五個殘差。",
"這條直線由表中的有限小數直接求解。殘差總和與加權和Σxᵢeᵢ都精確為零。"),
16:("rod-rounding","係數先取三位小數，預測就會略移","兩條接近的直線與x=2.65的預測值，旁邊對照平方誤差。",
"精確係數給2.0286842105；使用課件顯示的0.056與0.745則得到2.03025。兩條計算路徑各有明確數值。"),
17:("quadratic-fit","三欄設計矩陣，得到一條拋物線","左圖畫原課五點與二次擬合，右圖顯示五筆殘差。",
"設計矩陣每列是(1,x,x²)。精確係數為(127364,37535,-20310)/1261。"),
18:("degree-and-fit","增加多項式欄，觀測誤差如何改變？","左圖比較零次、一次、二次與四次曲線，右圖列零到五次的平方誤差。",
"巢狀的欄空間逐步擴大，最小平方誤差不增加。四次已能通過這五個互異x的觀測點。"),
19:("interpolation-family","五點全對，下一個點仍有許多答案","左圖畫三條通過相同五點的曲線，右圖比較x=4的輸出。",
"三條曲線相差c∏(x-xᵢ)。在觀測位置這一項為零；到x=4時，其值為12c。"),
20:("two-predictors","兩個解釋變數，六個觀測值","三維平面與六筆觀測值，以及設計矩陣和係數。",
"每一列是(1,xA,xB)。本例係數為(2,3,-1)，六維殘差與三個設計欄都正交。"),
21:("trilobite-plane","把原圖中的三葉蟲資料實際擬合","左圖畫20筆三葉蟲測量與最小平方平面，右圖對照預測身長與實際身長。",
"以MacLeod2005表列資料重算，係數約為4.029702、2.342536、1.140202；R²約0.813672。"),
22:("trilobite-residuals","20個誤差組成一個正交殘差","左圖列20筆殘差，右圖列Cᵀe的三個分量與平方誤差。",
"每個屬各佔一列，Cᵀe三項都精確為零。平方誤差約1228.075861，來自這20筆殘差直接相加。"),
23:("near-parallel-gram","小量何時在Gram矩陣裡消失？","左圖比較兩個奇異值與數值秩門檻，右表列q=26、27、49、50的Gram與rank。",
"C的兩欄仍有精確不同方向；q=27時float64中的1+2⁻⁵⁴已存成1。預設SVD門檻則在本次q=50把第二個方向截掉。"),
24:("near-parallel-solvers","三種解法各在哪一步失去精確投影？","不同q下，normal equations、QR與lstsq的重建誤差。",
"normal equations在q=27起因已捨入的Gram矩陣而回報奇異。預設lstsq在q=50保留一個數值方向；QR在q=54遇到係數表示中的相消。"),
25:("coefficient-rounding","係數中的常數1，在哪裡丟掉？","表格比較q=53與54的精確及浮點係數，右圖比較重建分量。",
"q=53仍能保存1-2⁵³；q=54轉成float64後成為-2⁵⁴。兩個巨大係數相加，第一分量由1變成0。"),
26:("fresh-projections","十二個新例子的維度與殘差","左圖比較每個新案例的環境維度、子空間維度與正交補維度，右圖列殘差長度。",
"每個案例都重新計算原矩陣主元欄、正交補與投影。零子空間、整個空間及冗餘欄都包含在內。"),
27:("zero-and-whole","兩個端點：全部留下，或全部投成零","兩個矩陣表和輸出向量對照零子空間與整個三維空間。",
"零子空間的投影矩陣是0，整個空間的投影矩陣是I；兩者都符合唯一正交分解。")
}
def build(data_dir="experiments/output/orthogonal-projection-2016/main",
          out_dir="assets/experiments/orthogonal-projection-2016",only=None):
    data_dir=Path(data_dir);out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    d=json.loads((data_dir/"results.json").read_text(encoding="utf-8"))
    z=np.load(data_dir/"arrays.npz");cases={c["id"]:c for c in d["cases"]}
    def A(case,k):return z[cases[case]["arrays"][k]]
    def exact(case,k):
        e=d["exact_arrays"][cases[case]["arrays"][k]]
        return np.array(e["values"],object).reshape(e["shape"])
    def fmt(v):return f"{v:.6g}" if isinstance(v,(float,np.floating)) else str(v)
    def tab(ax,a,title,columns=None,fontsize=13):
        ax.axis("off");ax.set_title(title,pad=14)
        a=np.asarray(a,object)
        if a.ndim==1:a=a.reshape(-1,1)
        t=ax.table(cellText=[[fmt(v) for v in row] for row in a],colLabels=columns,
                   loc="center",cellLoc="center",bbox=[.02,.16,.96,.65])
        t.auto_set_font_size(False);t.set_fontsize(fontsize)
        for (i,j),cell in t.get_celld().items():
            cell.set_edgecolor("#cbd4db");cell.set_facecolor("#eef4f8" if i%2==0 else "white")
        return t
    def grid(ax,lim=(-3,5,-3,5)):
        ax.axhline(0,color="#ccd3d8",lw=1);ax.axvline(0,color="#ccd3d8",lw=1)
        ax.grid(alpha=.18);ax.set_aspect("equal",adjustable="box")
        ax.set_xlim(lim[:2]);ax.set_ylim(lim[2:]);ax.set_xlabel("第一分量");ax.set_ylabel("第二分量")
    def arrow(ax,p,label,color,origin=(0,0),offset=(.1,.1)):
        p=np.asarray(p,float).ravel();origin=np.asarray(origin,float)
        ax.annotate("",xy=origin+p,xytext=origin,arrowprops=dict(arrowstyle="-|>",color=color,lw=2))
        if label:ax.text(*(origin+p+offset),label,color=color,fontsize=12)
    def legend(ax,ncol=3):ax.legend(loc="upper center",bbox_to_anchor=(.5,-.17),ncol=ncol,frameon=False)
    def axes3(ax):ax.set_xlabel("x");ax.set_ylabel("y");ax.set_zlabel("z");ax.view_init(23,-53)
    def surface(ax,C,span=(-1,3,-1,3),alpha=.2):
        u,v=np.meshgrid(np.linspace(span[0],span[1],13),np.linspace(span[2],span[3],13))
        pts=C@np.vstack((u.ravel(),v.ravel()))
        ax.plot_surface(*(pts[k].reshape(u.shape) for k in range(3)),alpha=alpha,color=BLUE)
    manifest=[]
    existing=out_dir/"manifest.json"
    old=json.loads(existing.read_text(encoding="utf-8")).get("figures",[]) if existing.exists() else []
    for n in (only if only is not None else range(1,28)):
        slug,title,alt,caption=META[n]
        if n==1:
            fig,ax=plt.subplots(1,2,figsize=(12,5))
            for a in ax:
                grid(a,(-3,3,-3,3));a.plot([-3,3],[-1.5,1.5],color=BLUE,lw=2)
                a.plot([-1.5,1.5],[3,-3],color=ORANGE,lw=2)
            ax[0].set_title(r"$W$ 與 $W^\perp$");ax[0].scatter([0],[0],s=50,color=RED,zorder=5)
            ax[0].text(.15,.15,"交點：0",color=RED)
            ax[1].lines[2].remove();ax[1].scatter([2],[1],s=80,color=BLUE,zorder=5)
            ax[1].text(1.15,1.4,r"$S=\{(2,1)\}$",color=BLUE);ax[1].set_title("集合只含一個非零點")
            ax[1].text(-2.7,-2.5,r"$S\cap S^\perp=\varnothing$",fontsize=16)
        elif n==2:
            fig,ax=plt.subplots(1,3,figsize=(14,4.8))
            tab(ax[0],exact("r4","c").T,"原向量作為兩列")
            tab(ax[1],exact("r4","complement_rref"),"消去後的方程")
            tab(ax[2],exact("r4","complement_basis"),"正交補的兩個基底向量")
            ax[2].text(.5,.03,r"$C^\mathsf{T}Z=0$",ha="center",transform=ax[2].transAxes,fontsize=16)
        elif n==3:
            fig,ax=plt.subplots(1,2,figsize=(12.5,5));x=np.arange(4)
            for off,k,label,color in [(-.23,"v","v",BLUE),(0,"projected","w",GREEN),(.23,"residual","z",ORANGE)]:
                ax[0].bar(x+off,A("r4",k).ravel(),.23,label=label,color=color)
            ax[0].set_xticks(x,["1","2","3","4"]);ax[0].set_xlabel("分量");ax[0].set_ylabel("數值");legend(ax[0])
            c=cases["r4"]
            tab(ax[1],[["v",c["original_squared_norm"]],["w",c["projected_squared_norm"]],["z",c["squared_distance"]],["wᵀz","0"]],"平方長度與內積")
        elif n in (4,5):
            fig,ax=plt.subplots(1,2,figsize=(12.5,5));grid(ax[0],(-1,6,-2,4))
            ax[0].plot([-2,7],[-1,3.5],color=GRAY,lw=1.5)
            v=A("line","v").ravel();w=A("line","projected").ravel()
            arrow(ax[0],v,"v=(4,1)",BLUE,offset=(.1,-.4))
            arrow(ax[0],w,"w=(3.6,1.8)",GREEN,offset=(-1.5,.4))
            arrow(ax[0],v-w,"z",ORANGE,origin=w,offset=(.35,0))
            if n==4:
                tab(ax[1],[["c","9/5"],["w","(18/5, 9/5)"],["z","(2/5, -4/5)"],["uᵀz","0"]],"每一項都能代回")
            else:
                for c in [.5,2.8]:
                    p=np.array([2*c,c]);ax[0].plot([p[0],v[0]],[p[1],v[1]],"--",color=GRAY,lw=1)
                ax[1].plot(z["line_parameter_grid"],z["line_distance_squared"].ravel(),color=BLUE)
                ax[1].scatter([1.8],[.8],color=RED,zorder=5);ax[1].set_xlabel("係數 c");ax[1].set_ylabel("距離平方")
                ax[1].annotate("最小值 4/5",(1.8,.8),xytext=(2.1,10),arrowprops=dict(arrowstyle="->"))
        elif n==6:
            fig,ax=plt.subplots(1,2,figsize=(12.5,5));grid(ax[0],(-1.4,1.4,-1.4,1.4))
            ax[0].plot(*z["unit_circle"],color=GRAY,label="單位圓")
            ax[0].plot(*z["line_projected_circle"],color=GREEN,lw=3,label="投影後")
            for k in range(0,181,18):
                a=z["unit_circle"][:,k];b=z["line_projected_circle"][:,k]
                ax[0].plot([a[0],b[0]],[a[1],b[1]],color=ORANGE,alpha=.45)
            legend(ax[0],2);tab(ax[1],exact("line","projector"),"P的兩欄 = e₁、e₂的投影")
        elif n==7:
            fig=plt.figure(figsize=(10.8,6));a=fig.add_subplot(111,projection="3d");surface(a,A("plane","c"),(-1,5,-1,3));axes3(a)
            v=A("plane","v").ravel();w=A("plane","projected").ravel()
            for p,l,colr in [(v,"v=(1,3,4)",BLUE),(w,"w=(0,4,2)",GREEN)]:
                a.scatter(*p,s=60,color=colr);a.plot([0,p[0]],[0,p[1]],[0,p[2]],color=colr,lw=2);a.text(*(p+[.12,.18,.18]),l,color=colr)
            a.plot([v[0],w[0]],[v[1],w[1]],[v[2],w[2]],color=ORANGE,lw=3);a.set_title(r"$v-w=(1,-1,2)$")
        elif n==8:
            fig,ax=plt.subplots(1,3,figsize=(14,4.8));tab(ax[0],exact("plane","c"),"C：3×2")
            tab(ax[1],np.vstack((exact("plane","gram"),exact("plane","gram_inverse"))),"上：CᵀC；下：(CᵀC)⁻¹")
            tab(ax[2],exact("plane","projector"),"P：3×3")
        elif n==9:
            fig,ax=plt.subplots(1,2,figsize=(12.5,5));x=np.arange(2)
            ax[0].bar(x-.18,A("plane","coefficients").ravel(),.36,label="C的係數",color=BLUE)
            ax[0].bar(x+.18,A("plane_changed","coefficients").ravel(),.36,label="CS的係數",color=ORANGE)
            ax[0].set_xticks(x,["第1項","第2項"]);legend(ax[0],2)
            x=np.arange(3)
            ax[1].bar(x-.18,A("plane","projected").ravel(),.36,label="Ca",color=BLUE)
            ax[1].bar(x+.18,A("plane_changed","projected").ravel(),.36,label="CSb",color=ORANGE)
            ax[1].set_xticks(x,["x","y","z"]);legend(ax[1],2)

        elif n==10:
            fig,ax=plt.subplots(1,2,figsize=(12,5))
            for a in ax:grid(a,(-2,2,-.5,2));a.plot([-2,2],[0,0],color=GRAY,lw=3);arrow(a,[1,1],"v",BLUE,offset=(.1,.1))
            for a,w,label,color in [(ax[0],np.array([1,0]),"正交投影",GREEN),(ax[1],np.array([-1,0]),"斜投影",ORANGE)]:
                a.scatter(*w,s=70,color=color,zorder=5);a.plot([1,w[0]],[1,w[1]],color=color,lw=2);a.set_title(label)
            ax[0].text(-1.8,1.5,r"$P=P^\mathsf{T},\ P^2=P$",fontsize=16)
            ax[1].text(-1.8,1.5,r"$P^2=P,\ P\ne P^\mathsf{T}$",fontsize=16)
        elif n==11:
            fig,ax=plt.subplots(1,2,figsize=(12.5,5));t=z["redundant_parameter_grid"]
            for j,c in enumerate([BLUE,ORANGE,GREEN]):
                ax[0].plot(t,z["redundant_coefficient_family"][j],color=c,label=f"係數 {j+1}")
                ax[1].plot(t,z["redundant_fitted_family"][j],color=c,label=f"分量 {j+1}",marker="o",markevery=10,ms=3)
            ax[0].set_title("係數隨自由參數移動");ax[1].set_title("每個輸出分量都保持不變")
            for a in ax:a.set_xlabel("自由參數 t");legend(a)
        elif n==12:
            fig=plt.figure(figsize=(13.5,5.4));a=fig.add_subplot(121);b=fig.add_subplot(122,projection="3d")
            c=A("three_points","c");y=A("three_points","v").ravel();fit=A("three_points","projected").ravel()
            a.scatter(c[:,1],y,color=RED,s=60);a.plot(c[:,1],fit,color=BLUE)
            for x,yi,fi in zip(c[:,1],y,fit):a.plot([x,x],[yi,fi],color=ORANGE,lw=2)
            a.set_xlabel("x");a.set_ylabel("y");a.set_title("xy圖：固定x量垂直誤差");a.grid(alpha=.2)
            surface(b,c,(0,2,-.2,1));axes3(b)
            for p,l,color in [(y,"y = (1, 2, 2)",BLUE),(fit,"ŷ = (7/6, 5/3, 13/6)",GREEN)]:
                b.plot([0,p[0]],[0,p[1]],[0,p[2]],color=color,lw=2,label=l);b.scatter(*p,color=color,s=50)
            b.plot([y[0],fit[0]],[y[1],fit[1]],[y[2],fit[2]],color=ORANGE,lw=3,label="e = y − ŷ")
            b.set_xlabel(r"$y_1$");b.set_ylabel(r"$y_2$");b.set_zlabel(r"$y_3$")
            b.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=1,frameon=False)
            b.set_title("觀測空間：三個y排成向量")
        elif n==13:
            fig,ax=plt.subplots(1,2,figsize=(12.5,5));aa=z["three_point_coefficient_grid"];g0=aa[0].reshape(81,81);g1=aa[1].reshape(81,81)
            for a,key,panel_title in [(ax[0],"three_point_sse_grid","三個不同x"),(ax[1],"constant_x_sse_grid","所有x=2")]:
                a.contour(g0,g1,z[key],levels=18,cmap="viridis");a.set_xlabel("截距 a₀");a.set_ylabel("斜率 a₁");a.set_title(panel_title)
            ax[0].scatter([7/6],[.5],color=RED,s=65)
            x=np.linspace(-1,3,100);ax[1].plot(x,(3-x)/2,color=RED,lw=2)
        elif n==14:
            fig,ax=plt.subplots(1,2,figsize=(12.5,5));x=np.linspace(0,4,100)
            for b0,b1,color in [(3,0,BLUE),(1,1,ORANGE),(-1,2,GREEN)]:
                ax[0].plot(x,b0+b1*x,label=f"a₀={b0}, a₁={b1}",color=color)
            ax[0].scatter([2]*3,[1,3,5],s=70,color=RED,zorder=4)
            ax[0].scatter([2],[3],s=130,facecolors="none",edgecolors="black",zorder=5)
            ax[0].set_xlabel("x");ax[0].set_ylabel("y");legend(ax[0],1)
            tab(ax[1],[["共同預測","3"],["係數關係","a₀+2a₁=3"],["最短係數","(3/5, 6/5)"],["SSE","8"]],"三個誤差：−2、0、2")
        elif n==15:
            fig,ax=plt.subplots(1,2,figsize=(12.5,5));c=A("rod","c");v=A("rod","v").ravel();a=A("rod","coefficients").ravel()
            x=np.linspace(2.58,2.78,100);ax[0].plot(x,a[0]+a[1]*x,color=BLUE);ax[0].scatter(c[:,1],v,s=65,color=RED)
            ax[0].set_xlabel("粗加工重量（磅）");ax[0].set_ylabel("完成重量（磅）")
            e=A("rod","residual").ravel();ax[1].bar(np.arange(1,6),e,color=[ORANGE if t<0 else GREEN for t in e])
            ax[1].axhline(0,color=GRAY);ax[1].set_xticks(range(1,6));ax[1].set_xlabel("資料列");ax[1].set_ylabel("殘差（磅）")
            ax[1].set_title(r"$\sum e_i=0,\quad\sum x_i e_i=0$")
        elif n==16:
            fig,ax=plt.subplots(1,2,figsize=(12.5,5));x=np.linspace(2.63,2.67,120);a=A("rod","coefficients").ravel();b=z["rod_displayed_coefficients"].ravel()
            for v,label,color in [(a,"精確係數",BLUE),(b,"顯示係數",ORANGE)]:
                ax[0].plot(x,v[0]+v[1]*x,label=label,color=color);ax[0].scatter([2.65],[v[0]+v[1]*2.65],color=color)
            ax[0].set_xlabel("粗加工重量（磅）");ax[0].set_ylabel("預測完成重量（磅）");legend(ax[0],2)
            comp=d["rod_comparison"];tab(ax[1],[["精確預測",f"{float(Fraction(comp['exact_prediction'])):.10f}"],["顯示係數預測",f"{float(Fraction(comp['displayed_prediction'])):.10f}"],["精確SSE",f"{float(Fraction(comp['exact_sse'])):.10f}"],["顯示係數SSE",f"{float(Fraction(comp['displayed_sse'])):.10f}"]],"x = 2.65",fontsize=12)
        elif n==17:
            fig,ax=plt.subplots(1,2,figsize=(12.5,5));c=A("quadratic_d2","c");v=A("quadratic_d2","v").ravel()
            ax[0].plot(z["polynomial_sample_x"],z["polynomial_sample_values"][2],color=BLUE);ax[0].scatter(c[:,1],v,color=RED,s=65)
            ax[0].set_xlim(-.2,3.8);ax[0].set_xlabel("x");ax[0].set_ylabel("y")
            e=A("quadratic_d2","residual").ravel();ax[1].bar(range(1,6),e,color=[ORANGE if x<0 else GREEN for x in e])
            ax[1].set_xticks(range(1,6));ax[1].set_xlabel("資料列");ax[1].set_ylabel("殘差");ax[1].axhline(0,color=GRAY)
        elif n==18:
            fig,ax=plt.subplots(1,2,figsize=(12.8,5.3));c=A("quadratic_d2","c");v=A("quadratic_d2","v").ravel()
            for deg,color in [(0,GRAY),(1,ORANGE),(2,BLUE),(4,GREEN)]:
                ax[0].plot(z["polynomial_sample_x"],z["polynomial_sample_values"][deg],color=color,label=f"{deg}次")
            ax[0].scatter(c[:,1],v,s=50,color=RED);ax[0].set_xlim(-.1,3.6);ax[0].set_ylim(-15,135)
            ax[0].set_xlabel("x");ax[0].set_ylabel("y");legend(ax[0],4)
            ax[1].plot(range(6),z["polynomial_sse"].ravel(),"o-",color=BLUE)
            ax[1].set_yscale("symlog",linthresh=1);ax[1].set_xticks(range(6));ax[1].set_xlabel("多項式次數");ax[1].set_ylabel("最小SSE（symlog）")

        elif n==19:
            fig,ax=plt.subplots(1,2,figsize=(12.8,5.3))
            for j,(c,color) in enumerate([(-1,BLUE),(0,GREEN),(1,ORANGE)]):
                ax[0].plot(z["polynomial_sample_x"],z["interpolation_sample_values"][j],label=f"c={c}",color=color)
            ax[0].scatter(A("quadratic_d4","c")[:,1],A("quadratic_d4","v").ravel(),color=RED,s=55,zorder=4)
            ax[0].set_xlim(-.1,4.15);ax[0].set_ylim(-120,145);ax[0].set_xlabel("x");ax[0].set_ylabel("y");legend(ax[0])
            vals=z["interpolation_family_at4"].ravel();ax[1].bar(["c=-1","c=0","c=1"],vals,color=[BLUE,GREEN,ORANGE])
            for j,v in enumerate(vals):ax[1].text(j,v+6,f"{v:.4g}",ha="center",va="bottom",color="white",fontweight="bold")
            ax[1].set_ylim(float(vals.min())-12,8)
            ax[1].set_ylabel("x=4的預測");ax[1].set_title("相鄰兩個預測差12")
        elif n in (20,21):
            name="multi_small" if n==20 else "trilobite";c=A(name,"c");v=A(name,"v").ravel();fit=A(name,"projected").ravel();a=A(name,"coefficients").ravel()
            fig=plt.figure(figsize=(14,5.7));b=fig.add_subplot(121,projection="3d");right=fig.add_subplot(122)
            xx,yy=np.meshgrid(np.linspace(float(c[:,1].min()),float(c[:,1].max()),15),
                              np.linspace(float(c[:,2].min()),float(c[:,2].max()),15))
            b.plot_surface(xx,yy,a[0]+a[1]*xx+a[2]*yy,color=BLUE,alpha=.25)
            b.scatter(c[:,1],c[:,2],v,color=RED,s=32)
            for row,vi,fi in zip(c,v,fit):b.plot([row[1]]*2,[row[2]]*2,[vi,fi],color=ORANGE,alpha=.8,lw=1.3)
            b.view_init(22,-62);b.set_xlabel("xA" if n==20 else "額部長度（mm）")
            b.set_ylabel("xB" if n==20 else "額部寬度（mm）");b.set_zlabel("y" if n==20 else "身長（mm）")
            if n==20:
                tab(right,np.column_stack((c,v)),"每一列是一個觀測",["1","xA","xB","y"])
                right.text(.5,.02,"a = (2, 3, −1)，SSE = 3",ha="center",transform=right.transAxes,fontsize=14)
            else:
                right.scatter(v,fit,color=BLUE);lo=min(v.min(),fit.min());hi=max(v.max(),fit.max())
                right.plot([lo,hi],[lo,hi],"--",color=GRAY)
                right.set_xlabel("實際身長（mm）");right.set_ylabel("預測身長（mm）");right.set_aspect("equal",adjustable="box")
        elif n==22:
            fig,ax=plt.subplots(1,2,figsize=(13,5.3));e=A("trilobite","residual").ravel()
            ax[0].bar(np.arange(1,21),e,color=[ORANGE if v<0 else GREEN for v in e]);ax[0].axhline(0,color=GRAY)
            ax[0].set_xticks(np.arange(1,21,2));ax[0].set_xlabel("原表資料列");ax[0].set_ylabel("身長殘差（mm）")
            s=d["trilobite_statistics"]
            tab(ax[1],[["Σeᵢ","0"],["ΣxAᵢeᵢ","0"],["ΣxBᵢeᵢ","0"],["SSE",f"{float(Fraction(s['sse'])):.6f}"],["R²",f"{float(Fraction(s['r_squared'])):.9f}"]],"直接檢查20維殘差",fontsize=13)
        elif n==23:
            fig,ax=plt.subplots(1,2,figsize=(13.5,5.4));ns=d["near_parallel"];q=[n["q"] for n in ns]
            for j,label,color in [(0,"較大奇異值",BLUE),(1,"較小奇異值",ORANGE)]:
                ax[0].semilogy(q,[z[n["arrays"]["singular_values"]][j] for n in ns],"o-",color=color,label=label,ms=4)
            ax[0].semilogy(q,[n["default_tolerance"] for n in ns],"--",color=RED,label="預設rank門檻")
            ax[0].set_xlabel(r"$q,\quad\varepsilon=2^{-q}$");ax[0].set_ylabel("數值");legend(ax[0],1)
            rows=[]
            for n0 in ns:
                if n0["q"] in [26,27,49,50]:
                    rows.append([n0["q"],r"$1+2^{-52}$" if n0["q"]==26 else "1",n0["default_numeric_rank"],"可解" if n0["normal_status"]=="solved" else "奇異"])
            tab(ax[1],rows,"精確rank在各列皆為2",["q","Gram右下","數值rank","normal eq."],fontsize=11)
        elif n==24:
            fig,ax=plt.subplots(1,1,figsize=(11.5,5.3));ns=d["near_parallel"];q=[n["q"] for n in ns]
            for key,label,color,marker in [("normal","normal equations",GRAY,"s"),("qr","QR",GREEN,"o"),("lstsq","lstsq預設門檻",ORANGE,"x")]:
                errors=[n["fitted_max_errors"].get(key,np.nan) for n in ns]
                ax.plot(q,errors,marker+"-",color=color,label=label,ms=5)
            ax.set_yscale("symlog",linthresh=1e-9);ax.set_xlabel(r"$q,\quad\varepsilon=2^{-q}$")
            ax.set_ylabel("重建相對精確(1,1,0)的最大絕對誤差")
            for q0,l in [(27,"Gram"),(50,"rank"),(54,"係數")]:
                ax.axvline(q0,color=GRAY,ls=":",alpha=.5);ax.text(q0+.5,2,l,rotation=90,va="bottom")
            ax.set_ylim(-1e-10,20);legend(ax)
        elif n==25:
            fig,ax=plt.subplots(1,2,figsize=(13,5.3))
            tab(ax[0],[["53",r"$1-2^{53}$",r"$1-2^{53}$","0"],
                       ["54",r"$1-2^{54}$",r"$-2^{54}$","−1"]],
                "第一個係數的表示",["q","精確","float64","誤差"],fontsize=13)
            for off,q,color in [(-.18,53,BLUE),(.18,54,ORANGE)]:
                ns=next(v for v in d["near_parallel"] if v["q"]==q)
                ax[1].bar(np.arange(3)+off,z[ns["arrays"]["converted_exact_fitted"]].ravel(),.36,label=f"q={q}",color=color)
            ax[1].set_xticks(range(3),["第一分量","第二分量","第三分量"]);ax[1].set_ylim(0,1.3);legend(ax[1],2)
        elif n==26:
            fig,ax=plt.subplots(1,2,figsize=(13,5.2));fs=[cases[k] for k in d["fresh_case_ids"]];x=np.arange(1,len(fs)+1)
            for off,k,l,color in [(-.23,"ambient_dimension","環境",GRAY),(0,"rank","子空間",BLUE),(.23,"complement_dimension","正交補",ORANGE)]:
                ax[0].bar(x+off,[f[k] for f in fs],.23,label=l,color=color)
            ax[0].set_xticks(x);ax[0].set_xlabel("新例");ax[0].set_ylabel("維度");ax[0].yaxis.set_major_locator(MaxNLocator(integer=True));legend(ax[0])
            ax[1].bar(x,[np.sqrt(float(Fraction(f["squared_distance"]))) for f in fs],color=GREEN)
            ax[1].set_xticks(x);ax[1].set_xlabel("新例");ax[1].set_ylabel("殘差長度")
        elif n==27:
            fig,ax=plt.subplots(1,2,figsize=(12,5))
            for a,name,panel_title in [(ax[0],"zero_space","W={0}"),(ax[1],"whole_space",r"$W=\mathbb{R}^3$")]:
                tab(a,exact(name,"projector"),panel_title)
                vec=A(name,"projected").ravel()
                a.text(.5,.02,"(1, −2, 3) → "+str(tuple(int(v) for v in vec)),ha="center",transform=a.transAxes,fontsize=15)
        fig.suptitle(title,fontsize=18,y=.99)
        for a in fig.axes:
            for label in list(a.get_xticklabels())+list(a.get_yticklabels()):
                if not any("\u4e00"<=c<="\u9fff" for c in label.get_text()):label.set_fontfamily("DejaVu Sans")
            if hasattr(a,"get_zticklabels"):
                for label in a.get_zticklabels():label.set_fontfamily("DejaVu Sans")
        fig.tight_layout(rect=(0,.04,1,.93))
        path=out_dir/f"{n:02d}-{slug}.png";fig.savefig(path,dpi=150,bbox_inches="tight");plt.close(fig)
        with Image.open(path) as im:width,height=im.size
        manifest.append(dict(number=n,key=slug,path=path.as_posix(),width=width,height=height,
                             title=title,alt=alt,caption=caption,data_source=data_dir.as_posix()))
    bynum={f["number"]:f for f in old};bynum.update({f["number"]:f for f in manifest})
    result=dict(lesson_id="orthogonal-projection-2016",figures=[bynum[i] for i in sorted(bynum)])
    (out_dir/"manifest.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(dict(figures=len(manifest),directory=str(out_dir)),ensure_ascii=False))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",default="experiments/output/orthogonal-projection-2016/main")
    p.add_argument("--out",default="assets/experiments/orthogonal-projection-2016")
    p.add_argument("--only",type=int,nargs="*")
    a=p.parse_args();build(a.data,a.out,a.only)
