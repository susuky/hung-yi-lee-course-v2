"""Draw fixed exact results for the 2016 lecture; no training or main rerun."""
from pathlib import Path
from fractions import Fraction
import argparse,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.colors import ListedColormap
from PIL import Image
font_paths=[Path(r"C:\Windows\Fonts\msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")]
font_path=next((p for p in font_paths if p.exists()),None)
FONT=FontProperties(fname=str(font_path)) if font_path else FontProperties(family="DejaVu Sans")
plt.rcParams.update({"font.family":[FONT.get_name(),"DejaVu Sans"],"font.size":12,"axes.titlesize":15,
"axes.labelsize":12,"axes.unicode_minus":False,"figure.facecolor":"white","savefig.facecolor":"white","mathtext.fontset":"dejavusans"})
BLUE="#2867b2";ORANGE="#d77019";GREEN="#18765c";RED="#b83842";PURPLE="#7750a0";GRAY="#66788b"
def fmt(x):
    f=Fraction(float(x)).limit_denominator(10000)
    return str(f) if abs(float(f)-float(x))<1e-9 else f"{float(x):.3g}"
def tup(v):return "("+", ".join(fmt(t) for t in np.asarray(v).ravel())+")"
def clean(a,equal=False):
    a.spines[["top","right"]].set_visible(False)
    a.axhline(0,color="#aeb9c5",lw=.8);a.axvline(0,color="#aeb9c5",lw=.8);a.grid(alpha=.14)
    if equal:a.set_aspect("equal",adjustable="box")
def arrow(a,v,color,label="",start=(0,0),offset=(6,8),lw=2.5):
    start=np.asarray(start,float);v=np.asarray(v,float)
    a.annotate("",xy=start+v,xytext=start,arrowprops={"arrowstyle":"->","color":color,"lw":lw},zorder=4)
    a.scatter(*(start+v),s=25,color=color,zorder=5)
    if label:a.annotate(label,start+v,xytext=offset,textcoords="offset points",color=color,fontsize=12)
def mat(a,x,title="",cols=None,rows=None,fs=16):
    x=np.asarray(x);m,n=x.shape
    a.imshow(np.zeros((m,n)),cmap=ListedColormap(["#eff4f9"]),aspect="auto",vmin=0,vmax=1)
    for i in range(m):
        for j in range(n):a.text(j,i,fmt(x[i,j]),ha="center",va="center",fontsize=fs,color="#18344c")
    a.set_xticks(range(n),cols if cols is not None else [str(j+1) for j in range(n)])
    a.set_yticks(range(m),rows if rows is not None else [str(i+1) for i in range(m)])
    a.tick_params(length=0,pad=7,top=True,labeltop=True,bottom=False,labelbottom=False)
    a.set_xticks(np.arange(-.5,n,1),minor=True);a.set_yticks(np.arange(-.5,m,1),minor=True)
    a.grid(which="minor",color="white",lw=2);a.tick_params(which="minor",length=0)
    for p in a.spines.values():p.set_visible(False)
    a.set_title(title,pad=31)
def mirrorline(a,u,extent=5):
    u=np.asarray(u,float);u=u/np.linalg.norm(u);a.plot([-extent*u[0],extent*u[0]],[-extent*u[1],extent*u[1]],color=GRAY,lw=1.6)
def table(a,rows,columns,title,fs=12):
    a.axis("off");t=a.table(cellText=rows,colLabels=columns,loc="center",cellLoc="center")
    t.auto_set_font_size(False);t.set_fontsize(fs);t.scale(1,1.8)
    for (i,j),c in t.get_celld().items():
        c.set_edgecolor("white");c.set_facecolor("#dce8f4" if i==0 else "#f0f5fa")
    a.set_title(title,pad=18)
def draw(source,outdir):
    source=Path(source);out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    z=np.load(source/"arrays.npz");r=json.loads((source/"results.json").read_text(encoding="utf-8"))
    manifest=[]
    def save(fig,key,alt,caption):
        path=out/(key+".png");fig.savefig(path,dpi=140,bbox_inches="tight")
        w,h=Image.open(path).size
        try:rel=path.resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:rel=path.as_posix()
        manifest.append({"key":key,"path":rel,"width":w,"height":h,"alt":alt,"caption":caption,"data_source":source.as_posix()})
        plt.close(fig)
    B=z["reflection_B"];A=z["reflection_A"];J=z["reflection_J"];v=z["reflection_v"].ravel();y=z["reflection_y"].ravel()
    foot=z["reflection_foot"].ravel();D=z["reflection_D"];G=z["reflection_G_D"]
    fig,a=plt.subplots(figsize=(8,6),constrained_layout=True)
    mirrorline(a,B[:,0],5);arrow(a,v,BLUE,"v=(1,3)",offset=(-90,8));arrow(a,y,RED,"Av=(3,-1)",offset=(8,-10))
    arrow(a,foot,GREEN,"沿鏡面 (2,1)",offset=(45,-18));arrow(a,v-foot,ORANGE,"垂直分量 (-1,2)",start=foot,offset=(16,-22))
    a.plot([v[0],y[0]],[v[1],y[1]],"--",color=ORANGE,alpha=.65);a.scatter(*foot,color="black",s=30,zorder=6)
    a.set(xlim=(-2,5),ylim=(-2,4),xlabel="x",ylabel="y",title="保留沿鏡面的分量，反轉垂直分量");clean(a,True)
    save(fig,"01-reflection-components","藍色輸入與紅色輸出以鏡面為對稱軸，綠色垂足是兩者中點。","v=(1,3) 分成 (2,1)+(-1,2)。鏡射保留前項、反轉後項，所以輸出為 (3,-1)，垂足為 (2,1)。")

    fig,ax=plt.subplots(1,4,figsize=(12,3.9),constrained_layout=True)
    vals=[z["reflection_v"],z["reflection_v_B"],z["reflection_y_B"],z["reflection_y"]]
    for aa,q,title in zip(ax,vals,["標準輸入 v","乘 B⁻¹","乘 J","乘 B"]):mat(aa,q,title,cols=["向量"],rows=["第1格","第2格"])
    save(fig,"02-three-stage-route","四個向量依序為一三、一一、一負一、三負一。","由左至右是實際運算順序：先把 v 改寫為 B 座標，再反轉第二個係數，最後組回標準向量。")

    fig,ax=plt.subplots(1,2,figsize=(10,4.8),constrained_layout=True)
    for j,aa in enumerate(ax):
        mirrorline(aa,B[:,0],1.6);arrow(aa,np.eye(2)[:,j],BLUE,"e"+str(j+1),offset=(8,6))
        arrow(aa,A[:,j],RED,"Ae"+str(j+1)+"="+tup(A[:,j]),offset=((8,12) if j==0 else (8,-20)))
        aa.set(xlim=(-.65,1.65),ylim=(-1,1.5),xlabel="x",ylabel="y",title=f"標準矩陣第 {j+1} 欄");clean(aa,True)
    save(fig,"03-standard-columns","標準基底的兩個向量分別鏡射成矩陣的第一欄與第二欄。","A 的兩欄是 (3/5,4/5) 與 (4/5,-3/5)，直接記錄標準基底的像。")

    fig,ax=plt.subplots(1,2,figsize=(10,5),constrained_layout=True)
    grid=z["reflection_grid"];ref=z["reflection_grid_reflected"];colors=grid[:,0]+2*grid[:,1]
    for aa,q,title in zip(ax,[grid,ref],["81 個整數格點","同一批格點鏡射後"]):
        aa.scatter(q[:,0],q[:,1],c=colors,cmap="viridis",s=25);mirrorline(aa,B[:,0],6)
        aa.set(xlim=(-6,6),ylim=(-6,6),xlabel="x",ylabel="y",title=title);clean(aa,True)
    save(fig,"04-grid-reflection","同一組顏色標記原格點與鏡射後位置，黑灰斜線為鏡面。","每個格點都分別計算 Av 與 BJB⁻¹v，81 組精確結果相同。顏色固定跟著輸入走，方便找對應位置。")

    fig,ax=plt.subplots(2,4,figsize=(13,6.8),constrained_layout=True)
    for aa,u,a in zip(ax.flat,z["direction_vectors"],z["direction_reflections"]):
        mirrorline(aa,u,4.5);arrow(aa,v,BLUE);arrow(aa,a@v,RED)
        aa.set(xlim=(-4,4),ylim=(-4,4),title="鏡面方向 "+tup(u));clean(aa,True)
    fig.suptitle("同一輸入 (1,3)，換八個鏡面方向",fontsize=18)
    save(fig,"05-eight-mirror-directions","八張小圖使用相同藍色輸入與不同鏡面，各自得到紅色輸出。","方向 u 與 -u 指定同一條鏡面，例如 (2,1) 與 (-2,-1) 的鏡射矩陣完全相同。")

    fig,ax=plt.subplots(1,2,figsize=(11,5),constrained_layout=True)
    for aa,bb,cv,title in zip(ax,[B,z["reflection_C"]],[z["reflection_v_B"],z["reflection_v_C"]],["原基底 B","縮放後基底 C"]):
        mirrorline(aa,B[:,0],5);arrow(aa,bb[:,0],GREEN,("b₁" if title=="原基底 B" else "c₁"),offset=(2,-20))
        arrow(aa,bb[:,1],ORANGE,("b₂" if title=="原基底 B" else "c₂"),offset=(-15,10));arrow(aa,v,BLUE,"v",offset=(7,5));arrow(aa,y,RED,"Av",offset=(7,-16))
        aa.set(xlim=(-2,5),ylim=(-2,4),xlabel="x",ylabel="y",title=title+"：輸入座標 "+tup(cv));clean(aa,True)
    save(fig,"06-rescale-basis","兩幅圖的輸入與輸出相同，沿鏡面與垂直方向的基底長度不同。","B 座標為 (1,1)，C 座標為 (1/2,2)。兩個座標系中的鏡射都把第二個係數反號，組回後皆為 (3,-1)。")

    fig,ax=plt.subplots(1,2,figsize=(11,5),constrained_layout=True)
    matrices=[A,z["reflection_wrong_matrix"]]
    for aa,a,title in zip(ax,matrices,["正確：B J B⁻¹","順序換錯：B⁻¹ J B"]):
        mirrorline(aa,B[:,0],4);arrow(aa,B[:,0],BLUE,"鏡面上的 b₁",offset=(-90,12))
        target=a@B[:,0]
        aa.scatter(*target,color=RED,s=80,marker="x",zorder=7)
        aa.annotate("矩陣作用後 "+tup(target),target,xytext=(8,-25),textcoords="offset points",color=RED)
        aa.set(xlim=(-2,4),ylim=(-3.5,3),xlabel="x",ylabel="y",title=title);clean(aa,True)
    save(fig,"07-order-changes-axis","正確矩陣保持鏡面上的向量，錯序矩陣把同一向量移到鏡面外。","檢查 A b₁=b₁ 能確認鏡面方向。錯序矩陣雖然也保長度，作用在 (2,1) 卻得到 (2/5,-11/5)。")

    fig,ax=plt.subplots(1,3,figsize=(12,4.4),constrained_layout=True)
    mat(ax[0],z["reflection_M_D"],"斜基底中的鏡射",cols=["第1欄","第2欄"])
    mat(ax[1],G,"Gram 矩陣 DᵀD",cols=["第1欄","第2欄"])
    table(ax[2],[["輸入","1","10"],["輸出","5","10"]],["","座標平方和","實體長度平方"],"同一個長度")
    save(fig,"08-oblique-metric","斜基底表示、Gram矩陣，以及輸入輸出長度比較表並列。","係數由 (0,1) 變成 (2,-1)，平方和從 1 變 5。使用 cᵀGc 後兩邊都是 10，符合鏡射保長度。")

    fig,ax=plt.subplots(1,2,figsize=(11,4.9),constrained_layout=True)
    for aa,p,q,title in zip(ax,[z["circle_input"],z["circle_D_coordinates"]],[z["circle_reflection"],z["circle_reflection"]@z["reflection_D_inverse"].T],["標準座標","斜基底 D 的係數"]):
        aa.plot(*p.T,color=BLUE,label="單位圓的座標");aa.plot(*q.T,color=ORANGE,ls="--",label="鏡射後的座標")
        for idx in [20,65,120]:
            aa.annotate("",xy=q[idx],xytext=p[idx],arrowprops={"arrowstyle":"->","color":GRAY,"alpha":.7})
        aa.set(title=title,xlabel="第1分量",ylabel="第2分量");clean(aa,True)
        aa.legend(loc="upper center",bbox_to_anchor=(.5,-.15),ncol=1)
    save(fig,"09-circle-in-oblique-coordinates","左邊是重合的標準單位圓，右邊是同一批向量在斜基底中的橢圓。","圓周包含 361 個採樣點（首尾重複）。斜座標中的單位長度集合由 cᵀGc=1 描述；鏡射把這個集合映回自身。")

    fig,ax=plt.subplots(1,3,figsize=(12,4.5),constrained_layout=True)
    for aa,key,title in zip(ax,["example2_A","example2_B","example2_M"],["標準矩陣 A","指定基底 B","新表示 M=B⁻¹AB"]):mat(aa,z[key],title)
    save(fig,"10-example2-matrices","第二個原課例子的A、B與新表示M三個三階矩陣。","A 有 7 個非零元素，M 有 9 個。選定的基底改變係數，也可能讓矩陣更密。")

    fig,ax=plt.subplots(1,2,figsize=(10.5,4.7),constrained_layout=True)
    mat(ax[0],z["example2_AB"],"先算三個基底的像 AB",cols=["T(b₁)","T(b₂)","T(b₃)"])
    mat(ax[1],z["example2_M"],"每個像改寫成 B 座標",cols=["[T(b₁)]","[T(b₂)]","[T(b₃)]"])
    save(fig,"11-example2-column-coordinates","左表是基底向量像的標準座標，右表是同一批像的B座標。","逐欄解 Bmⱼ=T(bⱼ)，得到的 mⱼ 就是新矩陣的第 j 欄。第一欄可直接核 B(3,-1,1)ᵀ=(4,2,1)ᵀ。")

    fig,ax=plt.subplots(1,4,figsize=(12,4),constrained_layout=True)
    for aa,key,title in zip(ax,["example2_input_coordinates","example2_input","example2_output","example2_output_coordinates"],["B 座標輸入 c","標準輸入 Bc","標準輸出 A(Bc)","B 座標輸出 Mc"]):mat(aa,z[key],title,cols=["向量"])
    save(fig,"12-example2-one-vector","四個三維向量依次列出座標輸入、實體輸入、實體輸出與座標輸出。","c=(1,-1,2) 組回 v=(4,1,0)，輸出為 (12,5,-5)。Mc=(28,-10,-3) 再乘 B，會得到相同輸出。")

    fig,ax=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    table(ax[0],[["A","7","9"],["M","7","9"]],["表示","trace","det"],"相同的兩個量",fs=14)
    ax[1].bar(["A","M"],[7,9],color=[BLUE,ORANGE]);ax[1].set(ylim=(0,10),ylabel="非零元素個數",title="係數稀疏度改變")
    for j,n in enumerate([7,9]):ax[1].text(j,n+.15,str(n),ha="center",fontsize=15)
    clean(ax[1])
    save(fig,"13-invariants-and-density","左表trace皆為7且det皆為9，右圖非零個數從7增為9。","相似變換保留 trace、det 與特徵多項式；逐格係數及非零個數則可改變。")

    fig,ax=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    ks=np.arange(7);outputs=z["example2_output_powers"][:,:,0]
    for j,color in enumerate([BLUE,ORANGE,GREEN]):ax[0].plot(ks,outputs[:,j],"o-",color=color,label=f"第{j+1}分量")
    ax[0].set(title="連續作用後的標準向量",xlabel="作用次數 k",ylabel="分量")
    ax[1].plot(ks,np.max(np.abs(z["example2_A_powers"]),axis=(1,2)),"o-",label="Aᵏ",color=BLUE)
    ax[1].plot(ks,np.max(np.abs(z["example2_M_powers"]),axis=(1,2)),"s-",label="Mᵏ",color=ORANGE)
    ax[1].set(title="兩種表示的最大係數",xlabel="次方 k",ylabel="最大絕對值")
    for aa in ax:clean(aa);aa.set_xticks(ks);aa.legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=3)
    save(fig,"14-repeat-the-same-map","左圖顯示向量連續作用六次的分量，右圖比較兩種矩陣表示的係數大小。","每個 k 都精確滿足 Aᵏ=B Mᵏ B⁻¹。相同映射的兩種表示可以具有很不同的係數大小。")

    fig,ax=plt.subplots(1,3,figsize=(12,4.5),constrained_layout=True)
    for aa,key,title,cols in zip(ax,["example3_B","example3_C","example3_A"],["三個輸入 B","三個輸出 C","恢復 A=C B⁻¹"],[["b₁","b₂","b₃"],["c₁","c₂","c₃"],None]):mat(aa,z[key],title,cols=cols)
    save(fig,"15-recover-map-from-pairs","輸入矩陣B、輸出矩陣C與求出的A並列。","三組資料共同寫成 AB=C。B 可逆，因此右乘 B⁻¹ 便得到唯一的 A。")

    states=z["example3_recover_transpose__states"];indices=sorted(set([0,2,len(states)//2,len(states)-1]))
    fig,ax=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
    for aa,idx in zip(ax.flat,indices):
        mat(aa,states[idx],f"列操作 {idx}",cols=["Bᵀ 1","Bᵀ 2","Bᵀ 3","Cᵀ 1","Cᵀ 2","Cᵀ 3"],fs=13)
        aa.axvline(2.5,color=GRAY,lw=2)
    save(fig,"16-recover-by-elimination","四個增廣矩陣顯示從B轉置與C轉置到左側單位矩陣的過程。","從 BᵀAᵀ=Cᵀ 做多個右側的消去，左側成 I 時，右側就是 Aᵀ。全部中間列操作在 Notebook 可逐步查看。")

    fig,ax=plt.subplots(1,3,figsize=(11,4.5),constrained_layout=True)
    mat(ax[0],z["example3_M"],"先求 B 座標表示 B⁻¹C")
    mat(ax[1],z["example3_output"],"標準輸出 Cc",cols=["向量"])
    mat(ax[2],z["example3_output_coordinates"],"B 座標輸出 Mc",cols=["向量"])
    save(fig,"17-example3-two-output-descriptions","左表為新矩陣，中表為標準輸出，右表為同一輸出的B座標。","對 c=(1,-1,2)，Cc=(2,3,2)，Mc=(3/2,1/2,3/2)；右邊再乘 B 就重建中間的輸出。")

    fig=plt.figure(figsize=(11,5.4));aa=fig.add_subplot(121,projection="3d");bb=fig.add_subplot(122)
    points=z["partial_third_outputs"][:,:,0]
    aa.scatter(*points.T,c=z["partial_w"][:,2],cmap="viridis",s=45);original=z["example3_C"][:,2]
    aa.scatter(*original,s=120,marker="x",color=RED,label="原第三輸出")
    aa.set(xlabel="輸出1",ylabel="輸出2",zlabel="輸出3",title="第三組輸出有 27 種結果");aa.view_init(elev=20,azim=35);aa.legend(loc="upper left")
    residual=np.max(np.abs(z["partial_first_two_outputs"]-z["example3_C"][:,:2]),axis=(1,2))
    bb.plot(np.arange(1,28),residual,"o",color=BLUE);bb.set(ylim=(-.1,.4),xlabel="採樣映射編號",ylabel="前兩組最大殘差",title="前兩組都完全符合");bb.set_xticks([1,5,10,15,20,27]);clean(bb)
    fig.tight_layout()
    save(fig,"18-two-pairs-leave-a-family","左側27個點是不同矩陣的第三輸出，右側前兩組觀測殘差全部為零。","完整家族是 A+w(-1,1,1)。這裡只採 w∈{-1,0,1}³ 的27點；第三輸出為原 c₃+2w。")

    fig,ax=plt.subplots(1,3,figsize=(12,4.5),constrained_layout=True)
    mat(ax[0],z["dependent_inputs"],"第三輸入等於前兩個相加",cols=["b₁","b₂","b₁+b₂"])
    mat(ax[1],z["dependent_outputs"],"相容的輸出",cols=["c₁","c₂","c₁+c₂"])
    mat(ax[2],z["dependent_bad_residual"],"改動後的線性關係殘差",cols=["-c₁-c₂+c₃"])
    save(fig,"19-dependent-data-consistency","相依輸入與相容輸出並排，錯誤第三輸出留下(0,0,1)殘差。","線性映射會保留輸入間的線性關係。把第三輸出額外加 e₃ 後，已知資料彼此衝突。")

    fig,ax=plt.subplots(1,3,figsize=(10.5,4.3),constrained_layout=True)
    mat(ax[0],z["extra_input"],"新增輸入 b₁-2b₂+b₃",cols=["b₄"])
    mat(ax[1],z["extra_expected_output"],"線性關係決定的輸出",cols=["c₁-2c₂+c₃"])
    mat(ax[2],z["extra_wrong_output"],"改錯第一個分量",cols=["另一個聲稱的輸出"])
    save(fig,"20-an-extra-observation","三張向量表顯示新增輸入、應有輸出與刻意改錯的輸出。","第四組輸出由前三組已經決定。正確值為 (-3,4,0)，額外改動會與原三組線性關係衝突。")

    fig,ax=plt.subplots(1,3,figsize=(12,4.7),constrained_layout=True)
    mat(ax[0],z["rectangular_A"],"標準 A：3×2")
    mat(ax[1],z["rectangular_M"],"兩端不同基底：C⁻¹AB")
    table(ax[2],[["輸入 B 座標",tup(z["rectangular_input_coordinates"])],["標準輸入",tup(z["rectangular_input"])],
                 ["標準輸出",tup(z["rectangular_output"])],["輸出 C 座標",tup(z["rectangular_output_coordinates"])]],["步驟","向量"],"R² 到 R³",fs=12)
    save(fig,"21-two-spaces-two-bases","兩個三乘二矩陣與四步向量表說明輸入和輸出用不同基底。","輸入用 B、輸出用 C 時，新矩陣是 C⁻¹AB。最後乘 C 回到標準輸出，尺寸也能逐步檢查。")

    fig,ax=plt.subplots(1,2,figsize=(11,5),constrained_layout=True)
    a=ax[0];mirrorline(a,B[:,0],4)
    for key,color,label,offset in [("input",BLUE,"輸入",(6,7)),("first_output",ORANGE,"先鏡射",(7,-10)),("second_output",RED,"再 shear",(-90,-25))]:
        arrow(a,z["composition_"+key].ravel(),color,label,offset=offset)
    a.set(xlim=(-1,4.5),ylim=(-2,4),xlabel="x",ylabel="y",title="按次序施作兩個映射");clean(a,True)
    mat(ax[1],z["composition_B_product"],"B 座標中的完整乘積")
    save(fig,"22-compose-two-maps","左圖從輸入經鏡射再經shear，右表列出同一組B座標中的乘積。","先用 J 做鏡射，再用 B⁻¹EB 做 shear；合起來的矩陣是 (B⁻¹EB)J，右邊的映射先作用。")

    fresh=r["fresh_cases"];fig,a=plt.subplots(figsize=(11,5),constrained_layout=True);ii=np.arange(12)
    a.bar(ii-.19,[q["standard_nonzeros"] for q in fresh],.38,color=BLUE,label="A")
    a.bar(ii+.19,[q["B_nonzeros"] for q in fresh],.38,color=ORANGE,label="B⁻¹AB")
    a.set_xticks(ii,[f"{j+1}\n{q['dimension']}維" for j,q in enumerate(fresh)])
    a.set(ylabel="非零元素個數",title=f"seed {r['summary']['seed']} 的 12 個新例");a.legend(loc="upper center",bbox_to_anchor=(.5,-.14),ncol=2);clean(a)
    save(fig,"23-fresh-bases-and-density","十二組新矩陣的非零個數長條，標明每組維度。","這批新例逐一保存兩組可逆基底、兩個矩陣表示與完整列消去。換基底後的非零個數可直接與標準矩陣比較。")

    fig,ax=plt.subplots(1,3,figsize=(12,4.7),constrained_layout=True)
    mat(ax[0],z["fresh_00_M_B"],"第一組新例：B 座標")
    mat(ax[1],z["fresh_00_P_B_to_D"],"從 B 座標到 D 座標：P")
    mat(ax[2],z["fresh_00_M_D"],"D 座標：P M_B P⁻¹")
    save(fig,"24-change-representation-twice","同一個新映射在兩組基底中的矩陣，中間列出兩種座標的轉換P。","P=D⁻¹B 把 B 座標改成 D 座標。輸入與輸出一起轉換後，新表示是 P M_B P⁻¹。")
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"out":out.as_posix()},ensure_ascii=False));return manifest
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",default="experiments/output/linear-function-coordinate-2016/main")
    p.add_argument("--out",default="assets/experiments/linear-function-coordinate-2016")
    a=p.parse_args();draw(a.source,a.out)
