"""Plot fixed Coordinate System2016 results; no calculation or training rerun."""
from pathlib import Path
from fractions import Fraction
import argparse,json
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.colors import ListedColormap
from PIL import Image
font_paths=[Path(r"C:\Windows\Fonts\msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")]
font_path=next((p for p in font_paths if p.exists()),None)
FONT=FontProperties(fname=str(font_path)) if font_path else FontProperties(family="DejaVu Sans")
plt.rcParams.update({"font.family":[FONT.get_name(),"DejaVu Sans"],"font.size":12,"axes.titlesize":15,"axes.labelsize":12,"axes.unicode_minus":False,"figure.facecolor":"white","savefig.facecolor":"white","mathtext.fontset":"dejavusans"})
BLUE="#2867b2";ORANGE="#d77019";GREEN="#18765c";RED="#b83842";PURPLE="#7750a0";GRAY="#66788b"
def fmt(x):
    f=Fraction(float(x)).limit_denominator(1000)
    return str(f) if abs(float(f)-float(x))<1e-10 else f"{float(x):.3g}"
def tup(v):return "("+", ".join(fmt(x) for x in np.asarray(v).ravel())+")"
def clean(a,equal=False):
    a.spines[["top","right"]].set_visible(False);a.axhline(0,color="#aeb9c5",lw=.8);a.axvline(0,color="#aeb9c5",lw=.8);a.grid(alpha=.16)
    if equal:a.set_aspect("equal",adjustable="box")
def arrow(a,v,col,label="",start=(0,0),offset=(6,7)):
    start=np.asarray(start,float);v=np.asarray(v,float)
    a.annotate("",xy=start+v,xytext=start,arrowprops={"arrowstyle":"->","color":col,"lw":2.5},zorder=4)
    a.scatter(*(start+v),s=23,color=col,zorder=5)
    if label:a.annotate(label,start+v,xytext=offset,textcoords="offset points",color=col,fontsize=12)
def grid(a,B,n=5):
    for k in range(-n,n+1):
        for j in (0,1):
            x=np.array([k,-n] if j==0 else [-n,k]);y=np.array([k,n] if j==0 else [n,k]);p=B@x;q=B@y
            a.plot([p[0],q[0]],[p[1],q[1]],color=BLUE if j==0 else ORANGE,alpha=.15,lw=.8)
def mat(a,x,title="",cols=None,rows=None,labels=None,fs=17):
    x=np.asarray(x);m,n=x.shape
    a.imshow(np.zeros((m,n)),cmap=ListedColormap(["#f0f5fa"]),vmin=0,vmax=1,aspect="auto")
    for i in range(m):
        for j in range(n):a.text(j,i,labels[i][j] if labels else fmt(x[i,j]),ha="center",va="center",fontsize=fs,color="#19344b")
    a.set_xticks(range(n),cols if cols is not None else [str(j+1) for j in range(n)])
    a.set_yticks(range(m),rows if rows is not None else [str(i+1) for i in range(m)])
    a.tick_params(length=0,pad=7,top=True,labeltop=True,bottom=False,labelbottom=False)
    a.set_xticks(np.arange(-.5,n,1),minor=True);a.set_yticks(np.arange(-.5,m,1),minor=True);a.grid(which="minor",color="white",lw=2);a.tick_params(which="minor",length=0)
    for q in a.spines.values():q.set_visible(False)
    a.set_title(title,pad=31)
def branch(a,p,**kw):a.plot(*p[:,:180],**kw);a.plot(*p[:,180:],**kw)
def draw(source,outdir):
    source=Path(source);out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    z=np.load(source/"arrays.npz");r=json.loads((source/"results.json").read_text(encoding="utf-8"));manifest=[]
    def save(fig,key,alt,caption):
        path=out/(key+".png");fig.savefig(path,dpi=140,bbox_inches="tight");w,h=Image.open(path).size
        manifest.append({"key":key,"path":path.resolve().relative_to(Path.cwd().resolve()).as_posix(),"width":w,"height":h,"alt":alt,"caption":caption,"data_source":source.resolve().relative_to(Path.cwd().resolve()).as_posix()});plt.close(fig)
    B=z["lecture_B2"];S=z["lecture_skew_S"];H=z["appendix_H"];v=z["lecture_v84"].ravel()
    fig,ax=plt.subplots(1,2,figsize=(11,5),constrained_layout=True)
    for a,bb,c,title in zip(ax,[np.eye(2),B],[v,z["lecture_v84_B_coordinates"].ravel()],["標準基底","課堂基底 B"]):
        prefix="e" if title=="標準基底" else "b"
        grid(a,bb,9);arrow(a,bb[:,0],BLUE,"$"+prefix+"_1$",offset=(6,-16));arrow(a,bb[:,1],ORANGE,"$"+prefix+"_2$",offset=(-25,8));arrow(a,v,RED,"v=(8,4)",offset=(-66,12))
        a.set(xlim=(-3,10),ylim=(-3,7),xlabel="x",ylabel="y",title=title+"：座標 "+tup(c));clean(a,True)
    save(fig,"01-one-vector-two-coordinates","兩張格線圖的紅色向量皆為(8,4)，基底和座標標示不同。","同一個 v 在標準基底下是 (8,4)，在 B 下是 (6,-2)。兩幅圖用相同的 x、y 範圍，紅色終點保持不變。")
    fig,ax=plt.subplots(1,2,figsize=(10,4.8),constrained_layout=True)
    for a,bb,p,title in zip(ax,[np.eye(2),S],[z["lecture_standard_point"],z["lecture_skew_point"]],["標準基底：v=(2,3)","斜基底：v=(4,5/2)"]):
        prefix="e" if np.array_equal(bb,np.eye(2)) else "s"
        grid(a,bb,6);arrow(a,bb[:,0],BLUE,"$"+prefix+"_1$",offset=(6,-18));arrow(a,bb[:,1],ORANGE,"$"+prefix+"_2$",offset=(-24,8));arrow(a,p.ravel(),RED,"座標 (2,3)",offset=(-60,12))
        a.set(xlim=(-1,5),ylim=(-1,4.5),xlabel="x",ylabel="y",title=title);clean(a,True)
    save(fig,"02-one-tuple-two-vectors","相同座標(2,3)在兩種格線上產生兩個不同的紅色終點。","左邊組合標準基底，右邊組合 S 的兩欄。係數相同，物理向量分別為 (2,3) 和 (4,5/2)。")
    fig,a=plt.subplots(figsize=(8,5.2),constrained_layout=True);c=z["lecture_v84_B_coordinates"].ravel();p=c[0]*B[:,0];q=c[1]*B[:,1]
    arrow(a,p,BLUE,r"$6b_1$",offset=(-40,10));arrow(a,q,ORANGE,r"$-2b_2$",start=p,offset=(8,0));arrow(a,v,RED,"v=(8,4)",offset=(-80,-22));a.plot([0,q[0],v[0]],[0,q[1],v[1]],"--",color=GRAY,alpha=.5)
    a.set(xlim=(-1,10),ylim=(-3,8),xlabel="x",ylabel="y",title="把兩個帶係數的向量首尾相接");clean(a,True)
    save(fig,"03-reconstruct-by-components","藍色6b1從原點出發，橘色負2b2從其終點接到紅色v。","負係數把第二個基底向量反向。先走 6b₁ 再走 -2b₂，終點正是 (8,4)。")
    fig,ax=plt.subplots(1,3,figsize=(11,4),constrained_layout=True)
    mat(ax[0],B,"原欄順序 B",cols=["b₁","b₂"]);mat(ax[1],z["ordered_basis"],"交換兩欄",cols=["b₂","b₁"])
    mat(ax[2],np.column_stack([z["lecture_v84_B_coordinates"].ravel(),z["ordered_coordinates"].ravel()]),"座標同步交換",cols=["原順序","新順序"],rows=["第1格","第2格"])
    save(fig,"04-order-is-part-of-basis","原基底、交換欄位後的基底，以及同步交換的兩組座標並列。","同一組方向的排列順序會決定座標分量順序。(6,-2) 隨欄交換改成 (-2,6)，兩者都重建原向量。")
    fig,ax=plt.subplots(1,3,figsize=(11,4.2),gridspec_kw={"width_ratios":[3,3,1.3]},constrained_layout=True)
    mat(ax[0],z["lecture_B3"],"課堂三維基底",cols=["b₁","b₂","b₃"]);mat(ax[1],z["lecture_B3"]*z["lecture_c3"].ravel()[None,:],"各欄乘上 3、6、-2",cols=["3b₁","6b₂","-2b₃"]);mat(ax[2],z["lecture_B3_forward"],"逐列相加",cols=["v"])
    save(fig,"05-three-dimensional-reconstruction","基底矩陣、乘上係數後的三個欄，以及相加後的向量(7,-7,5)。","每個輸出分量都是同一列的三項和。先看清欄向量與係數的對應，再用矩陣乘法簡寫。")
    fig,ax=plt.subplots(1,2,figsize=(11,4.8),constrained_layout=True);ts=z["dependent_t_values"].ravel()
    for j,col in enumerate([BLUE,ORANGE,GREEN]):
        ax[0].plot(ts,z["dependent_coefficients"][j],"o-",color=col,label=f"係數 {j+1}");ax[1].plot(ts,z["dependent_outputs"][j],"o-",color=col,label=f"分量 {j+1}")
    for a in ax:a.set_xlabel("t");a.legend(loc="upper center",bbox_to_anchor=(.5,-.17),ncol=3);clean(a)
    ax[0].set_title("七組不同係數");ax[1].set_title("七次都得到 (13,20,27)")
    save(fig,"06-dependent-coefficient-family","左圖三個係數隨t改變，右圖三個輸出分量皆為水平線。","係數 (3+t,6-2t,-2+t) 的變化方向落在 Null(C)，所以乘上 C 後完全消失。")
    fig=plt.figure(figsize=(12,5.8));a=fig.add_subplot(121,projection="3d");close=fig.add_subplot(122,projection="3d")
    K=z["plane_K"];ss,tt=np.meshgrid(np.linspace(-1,7,8),np.linspace(-1,3,6));pp=K[:,0,None,None]*ss+K[:,1,None,None]*tt
    a.plot_surface(*pp,color=BLUE,alpha=.14,edgecolor="#acc1d9",linewidth=.4)
    for j,col in enumerate([BLUE,ORANGE]):
        vec=K[:,j];a.quiver(0,0,0,*vec,color=col,linewidth=2.5,arrow_length_ratio=.13);a.text(*(vec+np.array([0,0,-1 if j==0 else 1])),f"k{j+1}",color=col)
    u=z["dependent_target"].ravel();outside=z["plane_outside"].ravel()
    a.scatter(*u,color=GREEN,s=55);a.scatter(*outside,color=RED,s=40);a.plot(*np.column_stack([u,outside]),color=RED,lw=2)
    a.text(*(u+np.array([-3,2,0])),"u",color=GREEN);a.text(*(outside+np.array([2,-2,1])),"u+n",color=RED)
    a.set(xlabel="x",ylabel="y",zlabel="z",title="兩個獨立方向生成平面");a.view_init(20,-135)
    xx,yy=np.meshgrid(np.linspace(11,17,31),np.linspace(16,23,36));zz=2*yy-xx;zz=np.where((zz>=24)&(zz<=31),zz,np.nan)
    close.plot_surface(xx,yy,zz,color=BLUE,alpha=.14,edgecolor="#acc1d9",linewidth=.4)
    close.scatter(*u,color=GREEN,s=65);close.scatter(*outside,color=RED,s=65)
    close.quiver(*u,*(outside-u),color=RED,linewidth=2.8,arrow_length_ratio=.17)
    close.text(*(u+np.array([-1.6,1.2,-.4])),"u=(13,20,27)",color=GREEN,fontsize=11)
    close.text(*(outside+np.array([.5,-.7,.7])),"u+n=(14,18,28)",color=RED,fontsize=11)
    close.set(xlim=(11,17),ylim=(16,23),zlim=(24,31),xlabel="x",ylabel="y",zlabel="z",title="放大 u 附近：紅箭頭垂直離開平面");close.view_init(20,-135);close.set_box_aspect((1,1,1))
    fig.tight_layout()
    save(fig,"07-plane-and-membership","左圖兩個獨立方向生成半透明平面；右圖放大綠色u及垂直離開平面的紅色u+n。","平面方程是 x-2y+z=0。右圖放大u附近，同一條紅色位移為n=(1,-2,1)。u的限制式值為0，u+n的值為6。")
    fig,ax=plt.subplots(1,3,figsize=(10.6,4.2),gridspec_kw={"width_ratios":[2,2,1.2]},constrained_layout=True)
    mat(ax[0],z["plane_K"],"K：座標 (5,2)",cols=["k₁","k₂"]);mat(ax[1],z["plane_L"],"L：座標 (3,2)",cols=["ℓ₁","ℓ₂"]);mat(ax[2],z["dependent_target"],"相同的 u",cols=["u"])
    save(fig,"08-two-bases-of-the-plane","兩個三乘二基底矩陣與同一個三分量向量並排。","K 的前兩欄獨立，u=5k₁+2k₂。改用 L=(k₁,k₁+k₂)，同一向量的兩個座標變成 (3,2)。")
    n=len(r["inverse_trace"]["steps"]);mid=max(0,n//2-1)
    states=[z["inverse_trace_initial"][:,[0,1,2,6]],z[f"inverse_trace_state_{mid:02d}"][:,[0,1,2,6]],z["inverse_trace_final"][:,[0,1,2,6]]]
    fig,ax=plt.subplots(1,3,figsize=(12,4.4),constrained_layout=True)
    for a,state,title in zip(ax,states,["起點 [B | v]",f"第 {mid+1} 次列操作後","終點 [I | 座標]"]):mat(a,state,title,cols=["c₁","c₂","c₃","右側"],fs=16);a.axvline(2.5,color=ORANGE,lw=2)
    save(fig,"09-coordinate-solve-trace","增廣矩陣的起點、中途與終點三個狀態，右側最後為負六、四、三。","對整個增廣矩陣同步做列運算。這張圖抽出三個停點；保存資料與 Notebook 列出全部操作。")
    fig,ax=plt.subplots(1,3,figsize=(10.5,4.3),gridspec_kw={"width_ratios":[3,1,1]},constrained_layout=True)
    mat(ax[0],z["lecture_B3_inverse"],"B⁻¹");mat(ax[1],z["lecture_B3_target"],"乘 v",cols=["v"]);mat(ax[2],z["lecture_B3_target_coordinates"],"得到座標",cols=["[v]B"])
    save(fig,"10-inverse-finds-coordinates","反矩陣與目標向量、求得的座標欄並排。","B⁻¹(1,-4,4)ᵀ=(-6,4,3)ᵀ。把最後一欄乘回原 B，就回到中間的目標向量。")
    fig,ax=plt.subplots(1,3,figsize=(10,4),constrained_layout=True)
    mat(ax[0],z["direction_same_input"],"相同數字輸入",cols=["輸入"]);mat(ax[1],z["direction_B_times_input"],"左乘 B",cols=["結果"]);mat(ax[2],z["direction_inverse_times_input"],"左乘 B⁻¹",cols=["結果"])
    save(fig,"11-two-directions","輸入(8,4)分別左乘B及其反矩陣，輸出為(4,12)與(6,-2)。","乘法方向由問題決定：把 (8,4) 當係數時，B 組成 (4,12)；把它當原向量時，B⁻¹求出座標 (6,-2)。")
    fig,ax=plt.subplots(1,2,figsize=(10.8,4.8),constrained_layout=True)
    grid(ax[0],S,5);arrow(ax[0],B[:,0],BLUE,r"$b_1$");arrow(ax[0],B[:,1],ORANGE,r"$b_2$",offset=(-26,7));ax[0].set(xlim=(-3,3),ylim=(-1.5,3),xlabel="x",ylabel="y",title="用 S 的格線讀 B 的兩欄");clean(ax[0],True)
    mat(ax[1],z["transition_P_S_from_B"],"P(S←B) = S⁻¹B",cols=["[b₁]S","[b₂]S"],rows=["第1座標","第2座標"])
    save(fig,"12-transition-columns","左圖在斜格上畫出B兩個方向，右圖每欄是對應方向的S座標。","轉換矩陣的第 i 欄，就是舊基底第 i 個向量在新基底下的座標。此例兩欄為 (1/2,3/2) 和 (-1/2,5/2)。")
    fig,ax=plt.subplots(1,3,figsize=(11,4.1),constrained_layout=True)
    for a,key,title in zip(ax,["transition_P_H_from_S","transition_P_S_from_B","transition_P_H_from_B"],["P(H←S)","P(S←B)","乘積 P(H←B)"]):mat(a,z[key],title)
    save(fig,"13-three-basis-composition","三個二乘二矩陣依序顯示S到H、B到S，以及它們的乘積B到H。","實際先做 B→S，再做 S→H，所以矩陣順序是 P(H←S)P(S←B)。中間的 S 與 S⁻¹正好相消。")
    fig,ax=plt.subplots(1,2,figsize=(10.5,4.6),constrained_layout=True)
    mat(ax[0],np.column_stack([z["transition_cS"].ravel(),z["transition_wrong_coordinates"].ravel()]),"輸出係數",cols=["S⁻¹B","BS⁻¹"],rows=["第1座標","第2座標"])
    mat(ax[1],np.column_stack([z["transition_correct_world"].ravel(),z["transition_wrong_world"].ravel()]),"都乘回 S 檢查",cols=["正確順序","交換順序"],rows=["x","y"])
    save(fig,"14-check-the-product-order","兩種乘法順序產生不同係數；右表把兩者乘回S後，只有正確順序重建(8,4)。","S⁻¹B 把 (6,-2) 轉成 (4,4)，再乘 S 得 (8,4)。BS⁻¹的結果 (10,-4) 乘回 S 則是 (20,3)。")
    fig,ax=plt.subplots(1,2,figsize=(11.8,4.5),gridspec_kw={"width_ratios":[1.1,2.2]},constrained_layout=True)
    mat(ax[0],z["metric_Gram"],"G = SᵀS",fs=18);mat(ax[1],z["metric_table"],"同一個物理內積",cols=["直接用座標","物理向量","用 Gram"],rows=["c 長度²","d 長度²","c 與 d 內積"],fs=17)
    save(fig,"15-the-gram-metric","左表為斜基底的Gram矩陣，右表比較直接座標、物理向量與Gram三種計算。","對 c=(2,3)、d=(-1,2)，直接 cᵀd=4；物理內積 (Sc)ᵀ(Sd)=-27/4，正好等於 cᵀGd。")
    fig,ax=plt.subplots(1,3,figsize=(10.5,4.1),constrained_layout=True)
    for a,x,title in zip(ax,[z["metric_B2_Gram"],z["rotation_orthogonality"],z["metric_Gram"]],["課堂 B：G=2I","旋轉 R₄₅：G=I","斜基底 S：有非零交叉項"]):mat(a,x,title)
    save(fig,"16-orthogonal-and-orthonormal","三個Gram矩陣分別為2I、I及非對角矩陣。","B 的兩欄互相垂直、長度都是 √2；R₄₅再把長度正規化成1。用座標直接算物理長度，需要 G=I。")
    fig,ax=plt.subplots(1,2,figsize=(10.5,5),constrained_layout=True)
    for a,key,title in zip(ax,["ellipse_local_samples","ellipse_world_samples"],["原橢圓：x²/9+y²/4=1","旋轉45°：13x²-10xy+13y²=72"]):
        a.plot(*z[key],color=BLUE,lw=2.4);a.set(xlim=(-3.7,3.7),ylim=(-3.7,3.7),xlabel="x",ylabel="y",title=title);clean(a,True)
    save(fig,"17-rotate-the-ellipse","同樣半軸長3與2的橢圓，左圖平行標準軸，右圖長軸朝45度。","左圖的每個點先乘 R₄₅得到右圖。曲線上的361個保存點都滿足各自方程，右圖也保留相同半軸長。")
    fig,ax=plt.subplots(1,2,figsize=(10.6,5),constrained_layout=True)
    for a,key,bb,title in zip(ax,["ellipse_world_samples","ellipse_local_samples"],[z["rotation_45"],np.eye(2)],["固定曲線：以 x、y 表示","同一批點：以 x′、y′ 表示"]):
        a.plot(*z[key],color=BLUE,lw=2.2)
        for j,col in enumerate([ORANGE,GREEN]):
            arrow(a,bb[:,j],col);a.text(.04,.94-j*.075,f"方向 {j+1}",transform=a.transAxes,color=col,fontsize=11)
        pt=z[key][:,0];a.scatter(*pt,color=RED,s=45);a.annotate("同一個半軸端點",pt,xytext=(.58,.93),textcoords="axes fraction",ha="center",color=RED,arrowprops={"arrowstyle":"-","color":RED,"lw":.8});a.set(xlim=(-3.7,3.7),ylim=(-3.7,3.7),title=title);clean(a,True)
    save(fig,"18-read-the-same-ellipse-in-new-axes","左圖在固定斜橢圓上畫新軸，右圖用新座標顯示同一批點。","物理曲線固定時，座標由 R₄₅ᵀ乘上原座標向量取得。紅點從 (3/√2,3/√2) 改記為 (3,0)。")
    fig,ax=plt.subplots(1,2,figsize=(11.5,4.6),gridspec_kw={"width_ratios":[1.3,1]},constrained_layout=True);tt=z["ellipse_theta"]
    ax[0].plot(tt,z["ellipse_world_values"],label="正確代入",color=BLUE,lw=2.5);ax[0].plot(tt,z["ellipse_wrong_values"],label="方向交換",color=ORANGE,lw=2);ax[0].set_xticks([0,np.pi/2,np.pi,3*np.pi/2,2*np.pi],["0","π/2","π","3π/2","2π"]);ax[0].set(xlabel="原橢圓參數 θ",ylabel="方程左側",title="把保存點代回方程");ax[0].legend(loc="upper center",bbox_to_anchor=(.5,-.22),ncol=2);clean(ax[0])
    mat(ax[1],np.vstack([z["ellipse_cardinal_correct_values"],z["ellipse_cardinal_wrong_values"]]),"四個半軸端點",cols=["+長軸","+短軸","-長軸","-短軸"],rows=["正確","方向交換"],fs=15)
    save(fig,"19-test-the-ellipse-equation","正確方程在所有取樣點的值為1，交換方向的方程值隨點改變；右表列四個端點。","在長軸端點，交換方向的式子得到9/4；短軸端點得到4/9。逐點代回能直接指出轉換方向錯在哪裡。")
    fig,a=plt.subplots(figsize=(9.5,4.7),constrained_layout=True);vals=72*z["ellipse_angle_coefficients"]
    for j,label,col in zip(range(3),["X²係數","XY係數","Y²係數"],[BLUE,PURPLE,ORANGE]):a.plot(z["angle_sweep_degrees"],vals[:,j],label=label,color=col,lw=2)
    a.axvline(45,color=GRAY,ls="--");a.set_xticks([0,15,30,45,60,75,90]);a.set(xlabel="新基底轉角（度）",ylabel="方程乘上72後的係數",title="轉到45°時，交叉項消失");a.legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=3);clean(a)
    save(fig,"20-ellipse-angle-sweep","三條係數曲線隨新基底角度變化，45度時紫色交叉項穿過零。","0°的三係數是(13,-10,13)，45°變成(8,0,18)。因此新座標式是8X²+18Y²=72。")
    fig,ax=plt.subplots(1,2,figsize=(11,5.2),constrained_layout=True)
    for a,key,title in zip(ax,["hyperbola_world_samples","hyperbola_local_samples"],["原座標：含兩個平方項","旋轉30°的新座標：XY=3"]):branch(a,z[key],color=BLUE,lw=2);a.set(xlim=(-11,11),ylim=(-11,11),title=title);clean(a,True)
    for j,col in enumerate([ORANGE,GREEN]):
        p=z["rotation_30"][:,j]*13;ax[0].plot([-p[0],p[0]],[-p[1],p[1]],"--",color=col,alpha=.7)
    ax[0].set(xlabel="x",ylabel="y");ax[1].set(xlabel="X",ylabel="Y")
    save(fig,"21-hyperbola-and-asymptote-axes","左圖雙曲線的兩條漸近線成為新軸，右圖兩分支沿座標軸漸近。","課堂選30°讓兩個平方項消去，保留4XY=12。保存的正負兩分支共360點，代回原式均接近12。")
    coeff=r["exact_arrays"]["hyperbola_substitution_coefficients"];labs=[["$"+sp.latex(sp.sympify(x))+"$" for x in row] for row in coeff]+[["0","4","0"]]
    fig,a=plt.subplots(figsize=(9.5,5),constrained_layout=True);mat(a,np.vstack([z["hyperbola_substitution_coefficients"],[0,4,0]]),"展開三項後，把同類項相加",cols=["X²","XY","Y²"],rows=["-√3 x²","2xy","√3 y²","合計"],labels=labs,fs=19)
    save(fig,"22-hyperbola-cancellation","三個原式項目展開後的係數表，最後一列為0、4、0。","X²與Y²兩欄各自相消，XY欄為3/2+1+3/2=4，所以原方程簡化為4XY=12。")
    fig,ax=plt.subplots(1,2,figsize=(11,5),constrained_layout=True)
    for a,key,title in zip(ax,["hyperbola_local_samples","hyperbola_principal_samples"],["沿漸近線：XY=3","再轉45°：U²-V²=6"]):branch(a,z[key],color=BLUE,lw=2);a.set(xlim=(-11,11),ylim=(-11,11),title=title);clean(a,True)
    ax[0].set(xlabel="X",ylabel="Y");ax[1].set(xlabel="U",ylabel="V")
    save(fig,"23-two-simple-hyperbola-forms","雙曲線在漸近線座標下寫成乘積，在再旋轉45度的座標下寫成平方差。","U=(X+Y)/√2、V=(-X+Y)/√2，因此U²-V²=2XY=6。兩種簡化各自突出不同幾何方向。")
    fig,ax=plt.subplots(1,3,figsize=(12,4.6),constrained_layout=True)
    for i,a in enumerate(ax):
        n=r["fresh_cases"][i]["dimension"];xx=np.arange(n)
        for shift,suffix,col in [(-.24,"cB",BLUE),(0,"cD",ORANGE),(.24,"cF",GREEN)]:a.bar(xx+shift,z[f"fresh_{i:02d}_{suffix}"].ravel(),width=.24,label=suffix,color=col)
        a.set_xticks(xx,[str(j+1) for j in range(n)]);a.set_xlabel("座標分量");a.set_title(f"新例 {i+1}：維度 {n}");clean(a);a.legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=3)
    save(fig,"24-fresh-coordinate-systems","三個新案例各比較同一向量在B、D、F下的座標分量。",f"種子{r['seed']}的12組新例都完整保存三個基底、座標與轉換矩陣；此圖顯示前3例。每組重建與轉換合成都在精確運算下相等。")
    fig,ax=plt.subplots(1,2,figsize=(10.3,4.8),constrained_layout=True)
    grid(ax[0],H,4);arrow(ax[0],H[:,0],BLUE,r"$h_1$",offset=(4,-20));arrow(ax[0],H[:,1],ORANGE,r"$h_2$",start=H[:,0],offset=(10,0));arrow(ax[0],z["appendix_point"].ravel(),RED,"v=(2,1)",offset=(-75,16));ax[0].set(xlim=(-.5,3),ylim=(-.7,2.5),title="附錄：兩個係數都是1",xlabel="x",ylabel="y");clean(ax[0],True)
    mat(ax[1],np.column_stack([z["appendix_H_inverse"]@z["appendix_point"],z["appendix_coordinates"]]),"H⁻¹v 與已知座標",cols=["H⁻¹v","座標"],rows=["第1格","第2格"])
    save(fig,"25-appendix-shear-example","左圖把兩個斜基底方向首尾接成(2,1)，右表兩種計算都得到(1,1)。","官方附錄的H=[[1,1],[0,1]]是簡單剪切基底。v=h₁+h₂，所以座標(1,1)可由圖形與反矩陣同時讀出。")
    (out/"manifest.json").write_text(json.dumps({"source":source.as_posix(),"seed":r["seed"],"figures":manifest},ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"manifest":(out/"manifest.json").as_posix()},ensure_ascii=False),flush=True)
    return manifest
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",default="experiments/output/coordinate-system-2016/main");p.add_argument("--out",default="assets/experiments/coordinate-system-2016");a=p.parse_args();draw(a.source,a.out)
