"""Plot only saved orthogonality arrays; figure functions also serve the Notebook."""
from pathlib import Path
from fractions import Fraction
import argparse,json,re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image
font=next((p for p in [Path(r"C:\Windows\Fonts\msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
FONT=FontProperties(fname=str(font)) if font else FontProperties(family="DejaVu Sans")
plt.rcParams.update({"font.family":[FONT.get_name(),"DejaVu Sans"],"font.size":12,"axes.titlesize":15,"axes.labelsize":12,"axes.unicode_minus":False,"figure.facecolor":"white","savefig.facecolor":"white","mathtext.fontset":"dejavusans"})
B="#2867b2";O="#d77019";G="#18765c";R="#b83842";P="#7750a0";GRAY="#66788b"
META=[
("source-vectors","原課兩個向量","u=(2,-3,0)、v=(1,2,3) 共用原點。它們的分量可逐項計算；三維視角則幫你追蹤兩個端點。","三維座標中的 u 與 v 箭頭。"),
("squared-components","每個分量怎麼累積成長度","u 的平方分量是 4、9、0，加總 13；v 是 1、4、9，加總 14。長度分別是 √13、√14。","兩組分量平方柱狀圖，顯示各自的總和。"),
("distance-displacement","距離沿著兩個端點之間量","從 u 走到 v 的位移是 v-u=(-1,5,3)。位移長度為 √35，與選擇哪個方向走無關。","三維端點 u、v 與連接它們的位移箭頭。"),
("dot-product-terms","內積的正負來自各分量相乘","三個分量乘積是 2、-6、0；加起來等於 -4。第二個方向的反向貢獻超過第一個方向的正向貢獻。","內積三個乘積及總和的正負柱狀圖。"),
("four-dimensional","四維也逐項算","兩個四維向量的乘積為 2、0、-2、0，總和為零；長度平方分別是 6、17，相加後為 23。","四維向量分量與相乘結果並列。"),
("negative-scaling","反向後，長度仍是正的","c 從 -3 走到 3，長度是 |c|√13；反號改變方向，長度圖則左右對稱。","純量 c 與縮放後向量長度的 V 形關係。"),
("weighted-expansion","交叉項也要算進來","||2u+3v||² 的三部分是 52、-48、126，總和 130；直接算 (7,0,9) 的長度平方也得到 130。","加權長度平方的三個貢獻與總和。"),
("rectangular-transpose","兩條內積路徑得到同一數字","A 為 2×3、x 為三維、y 為二維。左路先算 Ax，右路先算 Aᵀy；兩路的分量乘積加總都是 -22。","矩形 A、Ax、Aᵀy 與兩邊內積的計算表。"),
("orthogonal-three-dimensional","垂直向量的分量可以都非零","(1,2,2) 與 (2,1,-2) 的三個乘積是 2、2、-4，正好抵消。兩個向量都有三個非零分量。","三維的兩個正交向量和內積乘積表。"),
("pythagorean-triangle","直角讓交叉項消失","(3,0) 與 (0,4) 的內積為零，和向量的長度是 5。三個平方 9、16、25 對應熟悉的畢氏定理。","3、4、5 直角三角形與向量加法。"),
("cross-term-angle","方向改變時，變的是交叉項","兩向量長度固定為 2、3，交叉項 12 cosθ 從 12 降到 -12。90° 時為零，恰好留下長度平方相加。","角度與兩倍內積的曲線，在 90 度穿過零。"),
("nonorthogonal-energy","原課向量的交叉項是 -8","原課 u、v 的長度平方相加是 27，||u+v||² 卻是 19；差額 -8 正是 2u·v。","27、-8 與 19 三個數值的比較圖。"),
("parallelogram-diagonals","對角線由一加一減得到","鄰邊 (3,0)、(1,2) 給出對角線 (4,2)、(2,-2)。兩對角線的內積為 4，等於兩邊長度平方的差 9-5。","不等邊平行四邊形及兩條對角線。"),
("rhombus-diagonals","等邊讓兩條對角線正交","鄰邊 (2,1)、(1,2) 的長度都是 √5；對角線 (3,3)、(1,-1) 的內積為零。","菱形的等長鄰邊與垂直對角線。"),
("rectangle-diagonals","矩形的對角線看邊長平方差","2×1 矩形的對角線為 (2,1)、(2,-1)，內積為 3。把兩條邊改成等長，對角線才會正交。","長方形中的兩條對角線及內積結果。"),
("parallelogram-law","一加一減會抵消交叉項","||u+v||²=19、||u-v||²=35，總和 54；另一邊 2||u||²+2||v||² 也為 54。","平行四邊形定理左右兩側的堆疊柱狀圖。"),
("unit-directions","把長度除掉，留下方向關係","原課兩向量除以各自長度後，內積為 -4/√182。圖以 z 為第一軸，將兩個單位方向畫在同一平面。","單位圓上兩個方向與它們的和、差。"),
("normalized-proof","兩個非負平方夾住內積","單位向量滿足 ||z-w||²=2-2z·w 與 ||z+w||²=2+2z·w。兩個平方都非負，內積便落在 [-1,1]。","單位向量和與差的長度平方隨內積變化。"),
("gram-cauchy-schwarz","同一個差額寫進 Gram 矩陣","原課 Gram 矩陣是 [[13,-4],[-4,14]]，行列式為 166；這正是 13×14-(-4)²。","Gram 矩陣與 Cauchy–Schwarz 平方差額。"),
("equality-directions","兩種不等式的等號條件","同向與反向倍數都讓 Cauchy–Schwarz 取等號。三角不等式在同向或含零向量時取等號，反向非零向量留下正差額。","同向、反向與零向量三種情況的兩種差額。"),
("triangle-path","直接走到終點的長度","沿 (2,1) 再走 (1,2)，總路程為 2√5；直接到 (3,3) 的長度是 3√2。","向量首尾相接的折線與連接起終點的直線。"),
("reverse-triangle","距離有一個由長度差給出的下界","固定長度 2、3，兩端點距離介於 1 與 5。兩向量同向時到達下界 1，反向時到達上界 5。","方向角與端點距離曲線，以及上下界水平線。"),
("rotation-preserves-products","一起旋轉會保留長度與內積","Q 使用 cosθ=3/5、sinθ=4/5。QᵀQ=I，所以兩向量一起旋轉後，Gram 矩陣逐格相同。","旋轉前後的兩組向量及相同 Gram 矩陣。"),
("fresh-vector-cases","新向量也用同一組公式","十二組新向量分布在二至五維。內積可以正、負或零；Cauchy–Schwarz 的平方差額全部非負。","十二組新向量的內積與 Cauchy–Schwarz 差額柱狀圖。")
]
def fmt(x):
    f=Fraction(float(x)).limit_denominator(10000)
    return str(f) if abs(float(f)-float(x))<1e-9 and abs(f.numerator)<100000 else f"{float(x):.5g}"
def tup(x):return "("+", ".join(fmt(t) for t in np.asarray(x).ravel())+")"
def clean(ax,equal=False):
    ax.spines[["top","right"]].set_visible(False);ax.axhline(0,color="#bac5ce",lw=.8);ax.axvline(0,color="#bac5ce",lw=.8);ax.grid(alpha=.15)
    if equal:ax.set_aspect("equal",adjustable="box")
def arrow(ax,v,color,label="",start=(0,0),offset=(7,8)):
    v=np.asarray(v,float);start=np.asarray(start,float)
    if np.linalg.norm(v)>0:ax.annotate("",xy=start+v,xytext=start,arrowprops={"arrowstyle":"->","color":color,"lw":2.5},zorder=4)
    if label:ax.annotate(label,start+v,xytext=offset,textcoords="offset points",color=color,fontsize=12)
def matrix_ax(ax,x,title,cols=None):
    x=np.asarray(x);m,n=x.shape;ax.axis("off")
    t=ax.table(cellText=[[fmt(v) for v in row] for row in x],colLabels=cols,loc="center",cellLoc="center")
    t.auto_set_font_size(False);t.set_fontsize(15);t.scale(1,2)
    for (i,j),c in t.get_celld().items():c.set_facecolor("#edf3f8");c.set_edgecolor("white")
    ax.set_title(title,pad=18)
def bars(ax,values,labels,title,colors=None):
    values=np.asarray(values).ravel();bars_=ax.bar(np.arange(len(values)),values,color=colors or [B]*len(values))
    ax.set_xticks(range(len(values)),labels);ax.set_title(title);clean(ax)
    span=max(max(abs(values),default=1),1)
    lo=min(float(min(values,default=0)),0)-.2*span;hi=max(float(max(values,default=0)),0)+.25*span
    ax.set_ylim(lo,hi)
    for b,v in zip(bars_,values):ax.text(b.get_x()+b.get_width()/2,v+(.03*span if v>=0 else -.03*span),fmt(v),ha="center",va="bottom" if v>=0 else "top",fontsize=12)
def draw_one(number,a):
    def v(k):return np.asarray(a[k],float).ravel()
    def val(k):return float(v(k)[0])
    title=META[number-1][1]
    if number in [1,3]:
        fig=plt.figure(figsize=(8.6,6));ax=fig.add_subplot(111,projection="3d")
        u=v("source_u");w=v("source_v")
        for x,col,name in [(u,B,"u"),(w,O,"v")]:
            ax.quiver(0,0,0,*x,color=col,linewidth=2.5,arrow_length_ratio=.1,label=(name+"="+tup(x)) if number==3 else None)
            if number!=3:ax.text(*(x+np.array([.12,.12,.12])),name+"="+tup(x),color=col)
        if number==3:
            d=w-u;ax.quiver(*u,*d,color=G,linewidth=3,arrow_length_ratio=.09,label="v-u="+tup(d));ax.legend(loc="upper center",bbox_to_anchor=(.5,-.05),ncol=1,fontsize=11)
        pts=np.vstack([u,w,[0,0,0]]);mi=pts.min(0)-1;ma=pts.max(0)+1
        ax.set(xlim=(mi[0],ma[0]),ylim=(mi[1],ma[1]),zlim=(mi[2],ma[2]),xlabel="x₁",ylabel="x₂",zlabel="x₃",title=title);ax.view_init(elev=24,azim=-55)
    elif number==2:
        fig,axs=plt.subplots(1,2,figsize=(10.5,4.6))
        for ax,key,name in zip(axs,["source_u_square_terms","source_v_square_terms"],["u","v"]):
            x=v(key);bars(ax,x,[str(i+1) for i in range(len(x))],name+" 的分量平方；總和 "+fmt(x.sum()),[B if name=="u" else O]*len(x));ax.set_xlabel("分量")
    elif number==4:
        fig,ax=plt.subplots(figsize=(9,4.7));x=v("source_dot_terms");bars(ax,np.r_[x,x.sum()],[str(i+1) for i in range(len(x))]+["加總"],title,[B]*len(x)+[O]);ax.set_ylabel("分量乘積")
    elif number==5:
        fig,axs=plt.subplots(1,2,figsize=(11,4.7));u=v("four_dimensional_u");w=v("four_dimensional_v");xx=np.arange(len(u))
        axs[0].bar(xx-.18,u,.36,label="u",color=B);axs[0].bar(xx+.18,w,.36,label="v",color=O);axs[0].set(xticks=xx,xticklabels=[str(i+1) for i in xx],xlabel="分量",title="四維向量");axs[0].legend();clean(axs[0])
        bars(axs[1],v("four_dimensional_dot_terms"),[str(i+1) for i in xx],"內積 = "+fmt(val("four_dimensional_dot")),[G]*len(u))
    elif number==6:
        fig,ax=plt.subplots(figsize=(9,4.6));ax.plot(v("scaling_scales"),v("scaling_norms"),"o-",color=B);ax.set(xlabel="純量 c",ylabel="||cu||",title=title);clean(ax)
    elif number==7:
        fig,axs=plt.subplots(1,2,figsize=(11,4.6))
        bars(axs[0],np.r_[v("source_weighted_terms"),val("source_weighted_squared")],["a²||u||²","2ab(u·v)","b²||v||²","總和"],title,[B,R,G,O])
        matrix_ax(axs[1],np.column_stack([v("source_u"),v("source_v"),v("source_weighted")]),"加權後的分量",["u","v","au+bv"])
    elif number==8:
        fig,axs=plt.subplots(2,2,figsize=(11,7))
        matrix_ax(axs[0,0],a["transpose_A"],"A："+str(np.asarray(a["transpose_A"]).shape))
        matrix_ax(axs[0,1],np.column_stack([v("transpose_Ax"),v("transpose_y"),v("transpose_left_terms")]),"先算 Ax",["Ax","y","相乘"])
        matrix_ax(axs[1,0],np.column_stack([v("transpose_x"),v("transpose_ATy"),v("transpose_right_terms")]),"先算 Aᵀy",["x","Aᵀy","相乘"])
        matrix_ax(axs[1,1],[[val("transpose_left_dot"),val("transpose_right_dot")]],"兩邊加總",["(Ax)·y","x·(Aᵀy)"])
    elif number==9:
        fig=plt.figure(figsize=(11,5));ax=fig.add_subplot(121,projection="3d");u=v("orthogonal_nonzero_u");w=v("orthogonal_nonzero_v")
        for x,col,name in [(u,B,"u"),(w,O,"v")]:ax.quiver(0,0,0,*x,color=col,linewidth=2.6);ax.text(*(x*1.13),name+"="+tup(x),color=col)
        ax.set(xlim=(-.5,3),ylim=(-.5,3),zlim=(-3,3),xlabel="x₁",ylabel="x₂",zlabel="x₃",title="u·v=0");ax.view_init(22,35)
        ax2=fig.add_subplot(122);bars(ax2,v("orthogonal_nonzero_dot_terms"),["1","2","3"],"2+2-4=0",[B,O,G])
    elif number==10:
        fig,ax=plt.subplots(figsize=(8.5,5));u=v("orthogonal_u");w=v("orthogonal_v");arrow(ax,u,B,"u="+tup(u));arrow(ax,w,O,"v="+tup(w),start=u,offset=(10,-10));arrow(ax,u+w,G,"u+v",offset=(-55,10))
        pts=np.vstack([[0,0],u,u+w]);ax.set(xlim=(pts[:,0].min()-1,pts[:,0].max()+1.5),ylim=(pts[:,1].min()-1,pts[:,1].max()+1),title=title,xlabel="x₁",ylabel="x₂");clean(ax,True)
    elif number==11:
        fig,ax=plt.subplots(figsize=(9,4.7));ax.plot(v("angle_theta_degrees"),v("angle_cross_term"),color=B,lw=2);ax.axvline(90,color=O,ls="--");ax.set(xlabel="θ（度）",ylabel="2u·v",title=title,xticks=[0,45,90,135,180]);clean(ax)
    elif number==12:
        fig,ax=plt.subplots(figsize=(9,4.7));bars(ax,[val("source_uu")+val("source_vv"),val("source_pythagorean_difference"),val("source_sum_squared")],["||u||²+||v||²","2u·v","||u+v||²"],title,[B,R,O])
    elif number in [13,14,15]:
        pref={13:"parallelogram",14:"rhombus",15:"rectangle"}[number]
        fig,ax=plt.subplots(figsize=(8.5,5.2));pts=np.asarray(a[pref+"_vertices"]);u=v(pref+"_u");w=v(pref+"_v")
        ax.plot(pts[:,0],pts[:,1],color=GRAY,lw=2);arrow(ax,u,B,"u="+tup(u),offset=(-30,-25));arrow(ax,w,O,"v="+tup(w),offset=(-65,10));arrow(ax,u+w,G,"u+v",offset=(-10,15));arrow(ax,u-w,P,"u-v",start=w,offset=(10,10))
        ax.set(xlim=(pts[:,0].min()-.8,pts[:,0].max()+1),ylim=(pts[:,1].min()-.8,pts[:,1].max()+1),xlabel="x₁",ylabel="x₂",title=title+"\n對角線內積 = "+fmt(val(pref+"_diagonal_dot")));clean(ax,True)
    elif number==16:
        fig,ax=plt.subplots(figsize=(9,4.7));a1=val("source_sum_squared");a2=val("source_distance_squared");b1=2*val("source_uu");b2=2*val("source_vv")
        ax.bar([0,1],[a1,b1],color=B);ax.bar([0,1],[a2,b2],bottom=[a1,b1],color=O)
        for x,lo,hi in [(0,a1,a2),(1,b1,b2)]:ax.text(x,lo/2,fmt(lo),ha="center",va="center",color="white");ax.text(x,lo+hi/2,fmt(hi),ha="center",va="center",color="white");ax.text(x,lo+hi+1,fmt(lo+hi),ha="center")
        ax.set(xticks=[0,1],xticklabels=["||u+v||² + ||u-v||²","2||u||² + 2||v||²"],ylim=(0,max(a1+a2,b1+b2)*1.18),title=title);clean(ax)
    elif number==17:
        fig,ax=plt.subplots(figsize=(9,5.5));c=val("source_normalized_dot");c=np.clip(c,-1,1);z=np.array([1.,0]);w=np.array([c,np.sqrt(max(0,1-c*c))]);t=np.linspace(0,2*np.pi,300);ax.plot(np.cos(t),np.sin(t),color=GRAY,ls="--",alpha=.5)
        for x,col,label,off in [(z,B,"z",(10,-15)),(w,O,"w",(-20,12)),(z+w,G,"z+w",(8,8)),(z-w,P,"z-w",(8,8))]:arrow(ax,x,col,label,offset=off)
        pts=np.vstack([z,w,z+w,z-w]);ax.set(xlim=(-1.4,max(pts[:,0].max(),1)+.6),ylim=(min(pts[:,1].min(),-1)-.4,max(pts[:,1].max(),1)+.6),title=title+"\nz·w = "+fmt(c),xlabel="沿 z 的分量",ylabel="垂直於 z 的分量");clean(ax,True)
    elif number==18:
        fig,ax=plt.subplots(figsize=(9,4.7));c=v("angle_cosine");ax.plot(c,v("angle_unit_minus_squared"),color=B,label="||z-w||²");ax.plot(c,v("angle_unit_plus_squared"),color=O,label="||z+w||²");ax.set(xlabel="z·w",ylabel="長度平方",title=title,xlim=(-1,1),ylim=(-.2,4.4));ax.legend();clean(ax)
    elif number==19:
        fig,axs=plt.subplots(1,2,figsize=(10.5,4.5));matrix_ax(axs[0],a["source_gram"],"Gram 矩陣",["u","v"])
        bars(axs[1],[val("source_uu")*val("source_vv"),val("source_dot")**2,val("source_gram_determinant")],["||u||²||v||²","(u·v)²","差額"],title,[B,O,G])
    elif number==20:
        fig,axs=plt.subplots(1,2,figsize=(11,4.8));prefs=["same_direction","opposite_direction","zero"];labels=["同向","反向","含零向量"]
        bars(axs[0],[val(p+"_cs_squared_gap") for p in prefs],labels,"Cauchy–Schwarz 平方差額",[B,O,G])
        bars(axs[1],[val(p+"_triangle_gap") for p in prefs],labels,"三角不等式差額",[B,O,G])
    elif number==21:
        fig,ax=plt.subplots(figsize=(8.5,5.3));u=v("rhombus_u");w=v("rhombus_v")
        arrow(ax,u,B,"u",offset=(8,-25));arrow(ax,w,O,"v",start=u,offset=(10,-5));arrow(ax,u+w,G,"u+v",offset=(-45,18))
        pts=np.vstack([[0,0],u,u+w]);ax.set(xlim=(pts[:,0].min()-.7,pts[:,0].max()+1),ylim=(pts[:,1].min()-.7,pts[:,1].max()+1),title=title,xlabel="x₁",ylabel="x₂");clean(ax,True)
    elif number==22:
        fig,ax=plt.subplots(figsize=(9,4.7));lens=v("angle_lengths");ax.plot(v("angle_theta_degrees"),v("angle_distance"),color=B,label="||u-v||");ax.axhline(abs(lens[0]-lens[1]),color=G,ls="--",label="長度差");ax.axhline(sum(lens),color=O,ls="--",label="長度和");ax.set(xlabel="θ（度）",ylabel="兩端點距離",title=title,xticks=[0,45,90,135,180]);ax.legend(loc="center left");clean(ax)
    elif number==23:
        fig,axs=plt.subplots(1,2,figsize=(11,5))
        for key,col,label,off in [("u",B,"u",(8,-20)),("v",O,"v",(-25,10)),("Qu",G,"Qu",(8,10)),("Qv",P,"Qv",(-30,10))]:arrow(axs[0],v("rotation_"+key),col,label,offset=off)
        pts=np.vstack([v("rotation_"+k) for k in ["u","v","Qu","Qv"]]);axs[0].set(xlim=(min(pts[:,0].min(),0)-1,max(pts[:,0].max(),0)+1),ylim=(min(pts[:,1].min(),0)-1,max(pts[:,1].max(),0)+1),title="一起旋轉",xlabel="x₁",ylabel="x₂");clean(axs[0],True)
        matrix_ax(axs[1],a["rotation_after_gram"],"旋轉前後相同的 Gram 矩陣")
    elif number==24:
        prefs=sorted(k[:-4] for k in a if re.fullmatch(r"fresh_\d+_dot",k))
        fig,axs=plt.subplots(2,1,figsize=(11,6.2));labels=[p.split("_")[1] for p in prefs]
        bars(axs[0],[val(p+"_dot") for p in prefs],labels,"新向量的內積",[B]*len(prefs));bars(axs[1],[val(p+"_cs_squared_gap") for p in prefs],labels,"平方差額全部非負",[G]*len(prefs));axs[1].set_xlabel("案例編號")
    else:raise ValueError(number)
    fig.tight_layout(pad=1.6)
    return fig
def draw(source,out):
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with np.load(source/"arrays.npz") as npz:a={k:npz[k] for k in npz.files}
    manifest=[]
    for n,(slug,title,caption,alt) in enumerate(META,1):
        fig=draw_one(n,a);p=out/f"{n:02d}-{slug}.png";fig.savefig(p,dpi=130,bbox_inches="tight");plt.close(fig);w,h=Image.open(p).size
        manifest.append({"number":n,"key":slug,"title":title,"path":p.as_posix(),"width":w,"height":h,"caption":caption,"alt":alt,"data_source":source.as_posix(),"training_updates":0})
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"directory":out.as_posix()},ensure_ascii=False),flush=True)
    return manifest
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",default="experiments/output/orthogonality-2016/main");p.add_argument("--out",default="assets/experiments/orthogonality-2016");args=p.parse_args();draw(args.source,args.out)
