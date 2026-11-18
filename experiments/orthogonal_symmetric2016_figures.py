"""Figures drawn only from the saved B54 arrays."""
from pathlib import Path
import argparse,json
import numpy as np
import sympy as s
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager,colors
from PIL import Image

FONT=Path("C:/Windows/Fonts/msjh.ttc")
if FONT.exists():font_manager.fontManager.addfont(str(FONT))
plt.rcParams.update({"font.family":["DejaVu Sans","Microsoft JhengHei"],"font.size":12,
                     "axes.unicode_minus":False,"figure.dpi":130,"savefig.dpi":150,
                     "mathtext.fontset":"dejavusans"})
COL=["#2463a8","#dc7132","#258266","#9c4d86"]
def read(out):
    out=Path(out);return json.loads((out/"results.json").read_text(encoding="utf-8")),np.load(out/"arrays.npz")
def clean(ax):
    ax.axhline(0,color="#999",lw=.7);ax.axvline(0,color="#999",lw=.7);ax.grid(alpha=.2);ax.set_aspect("equal",adjustable="box")
def vectors(ax,items,title):
    vals=[]
    for i,(v,label) in enumerate(items):
        v=np.asarray(v,float).reshape(-1);vals+=list(v)
        ax.quiver(0,0,v[0],v[1],angles="xy",scale_units="xy",scale=1,color=COL[i%4],width=.009,label=label,zorder=3+i)
        ax.scatter(v[0],v[1],color=COL[i%4],s=25,zorder=8)
    r=max([abs(x) for x in vals]+[1])*1.28;ax.set(xlim=(-r,r),ylim=(-r,r),title=title,xlabel="第一分量",ylabel="第二分量");clean(ax)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.2),ncol=1,frameon=False)
def vec3(ax,items,title,plane=False):
    if plane:
        t=np.linspace(-1.3,1.3,9);x,y=np.meshgrid(t,t);ax.plot_surface(x,y,-x-y,alpha=.12,color=COL[0])
    for i,(v,label) in enumerate(items):
        v=np.asarray(v,float).ravel();ax.quiver(0,0,0,*v,color=COL[i%4],arrow_length_ratio=.13,label=label)
        ax.scatter(*v,color=COL[i%4],s=24)
    ax.set(xlabel="x",ylabel="y",zlabel="z",title=title);ax.view_init(22,-50)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.09),fontsize=10,frameon=False)
def matrix(ax,a,title,exact=None,fontsize=13):
    a=np.asarray(a,float);ax.set_axis_off();ax.set_title(title,pad=14)
    vmax=max(float(np.max(np.abs(a))) if a.size else 0,1)
    norm=colors.Normalize(-vmax,vmax);cmap=plt.get_cmap("coolwarm")
    txt=[]
    for i in range(a.shape[0]):
        row=[]
        for j in range(a.shape[1]):
            if exact is not None:
                z=s.sympify(exact[i][j]);lab="$"+s.latex(z)+"$"
            else:lab=f"{a[i,j]:.3g}"
            row.append(lab)
        txt.append(row)
    table=ax.table(cellText=txt,cellLoc="center",loc="center",colWidths=[.85/max(a.shape[1],1)]*a.shape[1])
    table.auto_set_font_size(True);table.set_fontsize(fontsize);table.scale(1,2.4)
    for (i,j),cell in table.get_celld().items():
        rgba=cmap(norm(a[i,j]));cell.set_facecolor(rgba);cell.set_edgecolor("white")
        lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
        cell.get_text().set_color("white" if lum<.52 else "#17202a")
    return table

def build(out,dest,only=None):
    d,z=read(out);dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    old=json.loads((dest/"manifest.json").read_text(encoding="utf-8")) if (dest/"manifest.json").exists() else {"figures":[]}
    manifests={x["id"]:x for x in old["figures"]}
    def a(k):return z[k]
    def m(ax,k,title,fs=13):return matrix(ax,a(k),title,d["exact_arrays"].get(k),fs)
    def save(num,slug,fig,caption,alt):
        name=f"{num:02}-{slug}";path=dest/(name+".png")
        if only and num not in only:plt.close(fig);return
        fig.savefig(path,bbox_inches="tight",facecolor="white");plt.close(fig)
        with Image.open(path) as im:w,h=im.size
        manifests[name]={"id":name,"number":num,"path":path.as_posix(),"width":w,"height":h,"caption":caption,"alt":alt}
    fig,axs=plt.subplots(1,3,figsize=(13,4.4))
    for ax,key,title in zip(axs,["reflection","quarter_turn","projection"],["反射：長度 5","轉 90°：長度 5","投影：長度 3"]):
        vectors(ax,[(a(key+"_v34"),"輸入 (3,4)"),(a(key+"_output34"),"輸出")],title)
    fig.tight_layout()
    save(1,"three-actions",fig,"同一個向量 (3,4) 經反射或旋轉後，長度維持 5；投影到水平軸後只留下 (3,0)。","三個平面分別畫輸入與反射、旋轉、投影的輸出向量。")
    fig,axs=plt.subplots(1,2,figsize=(10,4.8))
    q=a("unit_columns_A")
    vectors(axs[0],[(q[:,0],"第一欄，長度 1"),(q[:,1],"第二欄，長度 1"),(q.sum(axis=1),"兩欄的和")],"兩欄都長 1，夾角卻非直角")
    m(axs[1],"unit_columns_ATA","QᵀQ 的交叉項是 3/5")
    fig.tight_layout()
    save(2,"unit-columns-not-orthogonal",fig,"這兩欄各自長度都是 1，內積卻是 3/5；它們的和之長度平方為 16/5，與輸入 e₁+e₂ 的 2 不同。","左圖兩單位向量及其和；右圖 Gram 矩陣非對角項為 3/5。")
    names=["identity2","reflection","projection","quarter_turn","unit_columns","det_one"]
    changes=np.vstack([a(x+"_norm2_change").ravel() for x in names])
    fig,ax=plt.subplots(figsize=(9,4.5));im=ax.imshow(changes,cmap="coolwarm",vmin=-12,vmax=12)
    ax.set_xticks(range(4),["e₁","e₂","e₁+e₂","(1,2)"]);ax.set_yticks(range(6),["單位矩陣","反射","投影","旋轉90°","兩個非正交單位欄","det=1 的伸縮"])
    for i in range(6):
        for j in range(4):ax.text(j,i,f"{changes[i,j]:g}",ha="center",va="center",color="#111" if abs(changes[i,j])<8 else "white")
    ax.set_title("輸出長度平方 − 輸入長度平方");fig.colorbar(im,ax=ax,fraction=.045);fig.tight_layout()
    save(3,"finite-norm-probes",fig,"基底向量檢查每欄的長度，兩兩和向量再檢查交叉內積。表中的零表示該輸入保長。","六個矩陣、四種輸入的長度平方差熱圖。")
    fig,axs=plt.subplots(1,3,figsize=(12,3.9))
    for ax,k,t in zip(axs,["Q9_A","Q9_ATA","Q9_AAT"],["原課矩陣 Q",r"$Q^\mathsf{T}Q$",r"$QQ^\mathsf{T}$"]):m(ax,k,t)
    fig.tight_layout();save(4,"rows-and-columns",fig,"這個三階矩陣的欄與列都是單位正交基底；兩個乘積都得到 I₃。","三張矩陣表依序為原 Q、轉置乘自身、自身乘轉置。")
    fig=plt.figure(figsize=(11,5));ax=fig.add_subplot(121,projection="3d")
    vec3(ax,[(a("Q11_target_input"),"指定輸入"),(a("Q11_target_output"),"目標 e₂")],"把指定方向送到 e₂")
    ax.view_init(24,125)
    ax=fig.add_subplot(122);m(ax,"Q11_A","一個符合條件的 Q");fig.tight_layout()
    save(5,"construct-operator",fig,"指定輸入為 (1/√2,0,1/√2)。把它放進 Qᵀ 的第二欄，再補成單位正交基底，即可得到圖中的 Q。","左圖指定三維向量與 e₂，右圖所構造的正交矩陣。")
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    m(axs[0],"Q11_A","第一個完成：det Q = −1");m(axs[1],"Q11_alternative_A","翻轉第一列：det Q = 1")
    fig.tight_layout();save(6,"two-completions",fig,"兩個矩陣都把指定向量送到 e₂。其他方向的安排仍有自由，因此行列式可以是 −1 或 1。","兩個完成矩陣僅第一列符號不同。")
    fig,axs=plt.subplots(1,3,figsize=(12,4));square=np.array([[0,1,1,0,0],[0,0,1,1,0]])
    for ax,key,title in zip(axs,["quarter_turn","reflection","det_one"],["旋轉：det = 1","反射：det = −1","伸縮：det = 1"]):
        y=a(key+"_A")@square;ax.fill(*square,alpha=.15,color=COL[0]);ax.plot(*square,color=COL[0],ls="--")
        ax.fill(*y,alpha=.2,color=COL[1]);ax.plot(*y,color=COL[1]);ax.set_title(title);ax.set_xlim(-1.4,2.4);ax.set_ylim(-1.4,2.4);clean(ax)
    fig.tight_layout();save(7,"area-and-length",fig,"第三個矩陣把水平長度乘 2、垂直長度乘 1/2，面積保持 1，邊長已改變。旋轉與反射同時保留面積大小和所有長度。","三個單位正方形的映像，最後一個變成寬2高1/2的長方形。")
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for ax,k,t in zip(axs,["rectangular_A","rectangular_ATA","rectangular_projector"],["3×2 的 Q",r"$Q^\mathsf{T}Q=I_2$","QQᵀ 投影到欄空間"]):m(ax,k,t)
    fig.tight_layout();save(8,"rectangular-isometry",fig,"矩形 Q 的兩欄單位正交，所以從二維輸入到三維欄空間會保長；反向乘積 QQᵀ 是三維中的投影矩陣。","3×2矩陣、2×2單位矩陣與3×3投影矩陣。")
    fig,axs=plt.subplots(1,2,figsize=(10,4.8));circle=a("circle")
    axs[0].plot(*circle,color="#888");axs[0].plot(*a("circle_source2"),color=COL[1]);clean(axs[0]);axs[0].set(title="單位圓沿兩個特徵方向伸縮",xlim=(-6.5,6.5),ylim=(-6.5,6.5))
    vectors(axs[1],[(a("source2_P")[:,0],"λ=6 的單位方向"),(a("source2_P")[:,1],"λ=1 的單位方向")],"兩個方向互相垂直")
    fig.tight_layout();save(9,"symmetric-ellipse",fig,"A=[[2,−2],[−2,5]] 沿第一個特徵方向伸長六倍，沿另一個方向保持長度，將單位圓變成橢圓。","左圖單位圓與橢圓，右圖兩個單位特徵方向。")
    fig,axs=plt.subplots(1,2,figsize=(10,3.8))
    m(axs[0],"source2_eig0_rref","A−6I 的 RREF");m(axs[1],"source2_eig1_rref","A−I 的 RREF")
    fig.tight_layout();save(10,"two-eigenspaces",fig,"兩個方程各有一個自由變數，得到方向 (−1,2) 與 (2,1)。正規化後便是 P 的兩欄。","兩張二階 RREF 表，首列分別為 (1,1/2) 與 (1,−2)。")
    fig,axs=plt.subplots(1,4,figsize=(13,3.6))
    for ax,k,t in zip(axs,["source2_v","source2_coordinates","source2_scaled_coordinates","source2_output"],["原向量 v",r"$P^\mathsf{T}v$",r"$DP^\mathsf{T}v$",r"$PDP^\mathsf{T}v=Av$"]):m(ax,k,t)
    fig.tight_layout();save(11,"coordinate-trip",fig,"(3,4) 先變成特徵基底座標 (√5,2√5)，再將第一項乘 6，最後回到原座標 (−2,14)。","四個欄向量表連續呈現轉座標、縮放與轉回。")
    fig,axs=plt.subplots(1,2,figsize=(10,4.2))
    m(axs[0],"source3_eig0_rref","λ=2：兩個自由方向");m(axs[1],"source3_eig1_rref","λ=8：一個自由方向")
    fig.tight_layout();save(12,"repeated-eigenspace",fig,"三階原例在 λ=2 的特徵空間有兩個自由方向，在 λ=8 則只有一個。維度相加為 3。","兩張三階 RREF，秩分別1與2。")

    fig=plt.figure(figsize=(11,5));ax=fig.add_subplot(121,projection="3d")
    vec3(ax,[(a("source3_raw_input")[:,0],"a=(−1,1,0)"),(a("source3_raw_input")[:,1],"b=(−1,0,1)")],"同一特徵空間中的兩方向",True)
    ax=fig.add_subplot(122,projection="3d")
    vec3(ax,[(a("source3_P")[:,0],"q₁：單位方向"),(a("source3_P")[:,1],"q₂：單位方向")],"正交化後仍在原平面",True)
    fig.tight_layout();save(13,"gram-schmidt-in-eigenspace",fig,"原先 a·b=1。從 b 減掉在 a 上的投影，再正規化，就能在同一個 λ=2 的平面內取得兩個互相垂直的方向。","兩個三維平面視圖，左為非正交特徵向量、右為單位正交方向。")
    fig,axs=plt.subplots(1,3,figsize=(13,4))
    for ax,k,t in zip(axs,["source3_P","source3_PTP","source3_PTAP"],["以特徵向量為欄的 P",r"$P^\mathsf{T}P=I$",r"$P^\mathsf{T}AP=\mathrm{diag}(2,2,8)$"]):m(ax,k,t,12)
    fig.tight_layout();save(14,"orthogonal-diagonalization",fig,"P 同時通過兩個檢查：欄向量單位正交，且把 A 化成對角矩陣。重複的 2 對應前兩欄。","三張矩陣表為 P、單位矩陣及對角2、2、8。")
    fig,axs=plt.subplots(1,2,figsize=(10,4.8));r=a("repeated_rotation2")
    vectors(axs[0],[(np.array([1,0]),"原 q₁"),(np.array([0,1]),"原 q₂"),(r[:,0],"新 q₁′"),(r[:,1],"新 q₂′")],"在 λ=2 平面內轉動基底")
    m(axs[1],"repeated_PTAP","換完仍是同一個 D")
    fig.tight_layout();save(15,"rotate-repeated-basis",fig,"左圖用原 q₁、q₂ 的座標畫同一特徵平面。以 3/5、4/5 旋轉這兩個方向後，對角矩陣仍為 diag(2,2,8)。","左圖兩組二維單位正交基底，右圖不變的對角矩陣。")
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for ax,k,t in zip(axs,["source3_E0","source3_E1","repeated_combined_projector"],["整個 λ=2 平面的投影","λ=8 直線的投影","轉動平面內基底後的投影"]):m(ax,k,t)
    fig.tight_layout();save(16,"grouped-projectors",fig,"同一特徵值的兩個一維投影合起來，得到整個特徵平面的投影。這個和不隨平面內選用的單位正交基底改變。","三張投影矩陣表，左與右完全相同，中間為各項1/3。")
    fig,axs=plt.subplots(1,3,figsize=(13,4.2))
    for ax,k,t in zip(axs,["induction_A","induction_B","induction_BTAB"],["新例的實對稱矩陣 A","先保留一個特徵方向的 B","BᵀAB：右下仍有 −2"]):m(ax,k,t)
    fig.tight_layout();save(17,"induction-first-change",fig,"第一次換基底先隔開特徵值 −3 的方向；右下角的 2×2 對稱子矩陣仍有非零交叉項，正是歸納假設要處理的部分。","三張矩陣表依序為 A、B 與含非對角子塊的 B轉置AB。")
    fig,axs=plt.subplots(2,3,figsize=(13,7.5))
    for ax,k,t in zip(axs.ravel(),["induction_trailing_S","induction_C","induction_lift","induction_P","induction_PTP","induction_PTAP"],
                       ["剩下的 S","使 CᵀSC 對角化的 C","把 C 放入較大的座標變換","P = B diag(1,C)","PᵀP 仍為單位矩陣","最後得到 diag(−3,6,1)"]):m(ax,k,t,11)
    fig.tight_layout();save(18,"induction-second-change",fig,"第二次只改動剩下兩個座標。把 C 嵌入 diag(1,C)，再與 B 相乘，就得到完整的單位正交特徵基底 P。","六個矩陣依序顯示子塊、第二次換基底、嵌入矩陣、合成P與兩個最後檢查。")
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for ax,k,t in zip(axs,["source5_E0","source5_E1","source5_A"],["E₊：投到 λ=5 的方向","E₋：投到 λ=−5 的方向","A = 5E₊ − 5E₋"]):m(ax,k,t)
    fig.tight_layout();save(19,"signed-spectral-sum",fig,"先把向量分成兩個正交分量，再分別乘 5 與 −5。負號會反轉第二個分量；A² 則把兩個方向都乘 25。","兩個秩一投影矩陣與原對稱矩陣。")
    fig,axs=plt.subplots(1,2,figsize=(11,5))
    vectors(axs[0],[(a("line_reflection1_input"),"原向量"),(a("line_reflection1_parallel"),"沿直線的分量"),(a("line_reflection1_perpendicular_part"),"垂直分量")],"分成平行與垂直分量")
    vectors(axs[1],[(a("line_reflection1_input"),"原向量"),(a("line_reflection1_output"),"反射後")],"保留平行分量，反轉垂直分量")
    for ax in axs:
        t=np.linspace(-6,6,2);u=a("line_reflection1_unit").ravel();ax.plot(*(u[:,None]*t),color="#666",ls="--",lw=1)
    fig.tight_layout();save(20,"reflection-line",fig,"反射軸與水平夾角 30°。H=2uuᵀ−I 保留沿軸分量、反轉垂直分量，因此所有長度保持。","兩個平面圖分別顯示分解與反射結果，虛線為反射軸。")
    fig,axs=plt.subplots(1,2,figsize=(10,4.8))
    v=a("line_reflection1_input");v1=a("line_reflection1_output");v2=a("two_reflections")@v
    vectors(axs[0],[(v,"原向量"),(v1,"先對30°軸反射"),(v2,"再對45°軸反射")],"兩次反射合成 30° 旋轉")
    table=m(axs[1],"two_reflections","H₄₅ H₃₀");table.scale(1,1.35)
    fig.tight_layout();save(21,"two-reflections",fig,"先對 30° 軸反射，再對 45° 軸反射，合成旋轉角度 2(45°−30°)=30°。矩陣的乘法順序是 H₄₅H₃₀。","左圖三個向量，右圖標準30度旋轉矩陣。")
    fig,axs=plt.subplots(1,2,figsize=(12,4.8));steps=a("rotation_steps")
    labels=["完整 float64",".71 兩位小數",".707 三位小數",".71 再正規化"];keys=["float64","decimal2","decimal3","normalized_decimal2"]
    for j,(key,label) in enumerate(zip(keys,labels)):
        axs[0].plot(steps,a("rotation_"+key+"_norms"),label=label,color=COL[j],ls="--" if j==3 else "-")
    axs[0].set(xlabel="旋轉次數",ylabel="向量長度",title="初始長度 5，連轉 300 次");axs[0].grid(alpha=.25)
    axs[0].legend(loc="upper center",bbox_to_anchor=(.5,-.19),ncol=2,frameon=False)
    err=[x["gram_error_fro"] for x in d["rotation_experiment"]]
    axs[1].bar(range(4),err,color=COL);axs[1].set_yscale("log");axs[1].set_xticks(range(4),["float64",".71",".707","正規化"])
    axs[1].set(ylabel=r"$\|Q^\mathsf{T}Q-I\|_F$",title="每次使用的矩陣是否保長");axs[1].grid(axis="y",alpha=.25)
    fig.tight_layout();save(22,"rounding-and-length",fig,"把 √2/2 改成 .71 後，每次的長度平方倍率是 1.0082；300 次後長度由 5 變成約 17.02。完整精度與正規化版本仍約為 5。","左圖四條長度曲線，右圖四個矩陣的正交殘差。")
    fig,axs=plt.subplots(1,2,figsize=(11,5))
    for ax,key,title in zip(axs,["float64","decimal2"],["完整精度：維持同一圓周",".71：反覆旋轉也反覆放大"]):
        path=a("rotation_"+key+"_path");ax.plot(path[:,0],path[:,1],color=COL[0],lw=.8,alpha=.6)
        ax.scatter(path[:,0],path[:,1],c=steps,cmap="viridis",s=10)
        ax.scatter(*path[0],marker="s",s=50,color=COL[1],label="起點")
        ax.scatter(*path[-1],marker="x",s=65,color="#111",label="第300步");clean(ax)
        ax.set(title=title,xlabel="第一分量",ylabel="第二分量");ax.legend(loc="upper center",bbox_to_anchor=(.5,-.17),ncol=2,frameon=False)
    fig.tight_layout();save(23,"rounded-rotation-path",fig,"兩邊都從 (3,4) 出發。左邊反覆回到八個方向；右邊的角度仍接近 45°，半徑卻持續增加。","兩個平面軌跡，完整精度保持半徑5，兩位小數版本向外擴張。")
    fig,axs=plt.subplots(1,3,figsize=(12,4));eq=a("source3_eigh_vectors");ev=a("source3_eigh_values")
    ep=eq[:,np.isclose(ev,2)]@eq[:,np.isclose(ev,2)].T
    matrix(axs[0],a("source3_E0"),"精確 λ=2 的平面投影",d["exact_arrays"]["source3_E0"])
    matrix(axs[1],ep,"eigh 的兩欄合成投影")
    diff=ep-a("source3_E0");matrix(axs[2],diff,"兩個投影的差")
    fig.tight_layout();save(24,"eigh-repeated-subspace",fig,"重複特徵值可以對應許多組單位正交基底。將 eigh 的兩個 λ≈2 欄向量外積相加，得到同一個特徵平面的投影。","精確投影、eigh投影及約浮點精度的差矩陣。")
    rows=[]
    for case in d["fresh_cases"]:
        name=case["name"];vals=np.diag(a(name+"_D"));rows.append([name,str(len(vals)),", ".join(f"{x:g}" for x in vals),f"{case['eigh_residual_fro']:.1e}"])
    fig,ax=plt.subplots(figsize=(11,6));ax.axis("off")
    table=ax.table(cellText=rows,colLabels=["題目","維度","特徵值（依所選欄序）","數值特徵殘差 Frobenius"],loc="center",cellLoc="center")
    table.auto_set_font_size(False);table.set_fontsize(11);table.scale(1,1.8);ax.set_title("12 個新矩陣：保留精確構造與浮點檢查",pad=15)
    fig.tight_layout();save(25,"fresh-cases",fig,"新矩陣先以兩個精確反射構造正交 Q，再形成 A=QDQᵀ。題組包含不同維度、重根與零特徵值，每題都保留完整消去。","十二題的維度、特徵值及實際eigh殘差表。")
    names=["identity2","reflection","projection","quarter_turn","unit_columns","det_one","source2","source5"]
    labels=["單位矩陣","反射","投影","90°旋轉","非正交單位欄","det=1伸縮","原對稱例 λ=6,1","原對稱例 λ=5,−5"]
    rows=[]
    for name,label in zip(names,labels):
        x=a(name+"_A");rows.append([label,"是" if np.allclose(x,x.T) else "否","是" if np.allclose(x.T@x,np.eye(x.shape[1])) else "否",f"{np.linalg.det(x):g}"])
    fig,ax=plt.subplots(figsize=(10,4.8));ax.axis("off")
    table=ax.table(cellText=rows,colLabels=["矩陣","對稱","正交","行列式"],loc="center",cellLoc="center")
    table.auto_set_font_size(False);table.set_fontsize(12);table.scale(1,2)
    ax.set_title("直接檢查 Aᵀ=A 與 AᵀA=I");fig.tight_layout()
    save(26,"two-properties",fig,"對稱看轉置是否等於自身；正交看轉置乘自身是否為單位矩陣。反射同時具有兩種性質，投影、旋轉及伸縮則給出不同組合。","八個矩陣的對稱、正交與行列式對照表。")
    manifest={"source_output":str(out),"figures":sorted(manifests.values(),key=lambda x:x["number"])}
    (dest/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"figures":len(manifest["figures"]),"out":dest.as_posix(),"redrawn":sorted(only) if only else "all"},ensure_ascii=False),flush=True)
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="experiments/output/orthogonal-symmetric-matrices-2016/main")
    p.add_argument("--dest",default="assets/diagrams/orthogonal-symmetric-matrices-2016");p.add_argument("--only",type=int,nargs="*")
    args=p.parse_args();build(args.out,args.dest,set(args.only) if args.only else None)
