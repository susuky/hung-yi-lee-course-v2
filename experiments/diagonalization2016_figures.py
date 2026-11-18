"""Draw diagonalization figures from saved results; no main calculation is rerun."""
from pathlib import Path
from fractions import Fraction
import argparse,json,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator, FuncFormatter, NullFormatter
from PIL import Image
fp=next((p for p in [Path(r"C:\Windows\Fonts\msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
FONT=FontProperties(fname=str(fp)) if fp else FontProperties(family="DejaVu Sans")
plt.rcParams.update({"font.family":[FONT.get_name(),"DejaVu Sans"],"font.size":12,"axes.titlesize":15,
"axes.labelsize":12,"axes.unicode_minus":False,"figure.facecolor":"white","savefig.facecolor":"white","mathtext.fontset":"dejavusans"})
BLUE="#2867b2";ORANGE="#d77019";GREEN="#18765c";RED="#b83842";PURPLE="#7750a0";GRAY="#66788b"
def fmt(x):
    f=Fraction(float(x)).limit_denominator(10000)
    return str(f) if abs(float(f)-float(x))<1e-9 and abs(f.numerator)<100000 else f"{float(x):.5g}"
def tup(v):return "("+", ".join(fmt(t) for t in np.asarray(v).ravel())+")"
def clean(a,equal=False):
    a.spines[["top","right"]].set_visible(False);a.axhline(0,color="#b6c1cc",lw=.8);a.axvline(0,color="#b6c1cc",lw=.8);a.grid(alpha=.16)
    if equal:a.set_aspect("equal",adjustable="box")
def arrow(a,v,color,label="",start=(0,0),offset=(7,7)):
    start=np.asarray(start,float);v=np.asarray(v,float)
    if np.linalg.norm(v):a.annotate("",xy=start+v,xytext=start,arrowprops={"arrowstyle":"->","color":color,"lw":2.4},zorder=4)
    a.scatter(*(start+v),s=28,color=color,zorder=5)
    if label:a.annotate(label,start+v,xytext=offset,textcoords="offset points",color=color,fontsize=12)
def matrix(a,x,title="",cols=None,rows=None,fs=16):
    x=np.asarray(x);m,n=x.shape
    a.imshow(np.zeros((m,n)),cmap=ListedColormap(["#eff4f9"]),aspect="auto",vmin=0,vmax=1)
    for i in range(m):
        for j in range(n):a.text(j,i,fmt(x[i,j]),ha="center",va="center",fontsize=fs,color="#18344c")
    a.set_xticks(range(n),cols if cols is not None else [str(j+1) for j in range(n)])
    a.set_yticks(range(m),rows if rows is not None else [str(i+1) for i in range(m)])
    a.tick_params(length=0,pad=7,top=True,labeltop=True,bottom=False,labelbottom=False)
    a.set_xticks(np.arange(-.5,n,1),minor=True);a.set_yticks(np.arange(-.5,m,1),minor=True);a.grid(which="minor",color="white",lw=2);a.tick_params(which="minor",length=0)
    for p in a.spines.values():p.set_visible(False)
    a.set_title(title,pad=28)
def table(a,rows,columns,title,fs=12,scale=1.8):
    a.axis("off");t=a.table(cellText=rows,colLabels=columns,loc="center",cellLoc="center")
    t.auto_set_font_size(False);t.set_fontsize(fs);t.scale(1,scale)
    for (i,j),c in t.get_celld().items():c.set_edgecolor("white");c.set_facecolor("#dce8f4" if i==0 else "#f0f5fa")
    a.set_title(title,pad=18)
def draw(source,outdir):
    source=Path(source);out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    data=json.loads((source/"results.json").read_text(encoding="utf-8"));a=np.load(source/"arrays.npz");manifest=[]
    def save(fig,number,slug,title,caption,alt):
        for axis in fig.axes:
            if axis.get_yscale() in ("log","symlog"):
                axis.yaxis.set_major_formatter(FuncFormatter(lambda v,pos: "$0$" if v==0 else "$"+("-" if v<0 else "")+"10^{"+str(int(round(math.log10(abs(v)))))+"}$"))
                axis.yaxis.set_minor_formatter(NullFormatter())
        fig.tight_layout(pad=1.5)
        path=out/f"{number:02d}-{slug}.png";fig.savefig(path,dpi=130,bbox_inches="tight");plt.close(fig)
        w,h=Image.open(path).size
        manifest.append({"number":number,"key":slug,"path":path.as_posix(),"title":title,"caption":caption,"alt":alt,"width":w,"height":h,
                         "data_source":source.as_posix(),"training_updates":0})
    fig,axs=plt.subplots(1,4,figsize=(12,3.8))
    keys=["M_input","M_coordinates","M_scaled_coordinates","M_output"];titles=["原座標 x","c=P⁻¹x","Dc","P(Dc)=Mx"]
    for ax,key,title in zip(axs,keys,titles):matrix(ax,a[key],title,cols=["分量"],fs=20)
    save(fig,1,"coordinates-three-steps","同一個輸入走過三步","x=(2,3,1) 先換成 c=(2,2,1)，乘 D 得 (6,-2,-1)，最後換回 (-2,5,7)。每一步都使用同一個原課 M 與 P。","四欄分量表依序列出 x、c、Dc 與 Mx。")
    fig,axs=plt.subplots(1,2,figsize=(10,4.2));v=np.array([2,3]);nv=np.array([3,0])
    clean(axs[0],True);arrow(axs[0],v,BLUE,"v=(2,3)");arrow(axs[0],nv,ORANGE,"Nv=(3,0)",offset=(-18,12));axs[0].scatter(0,0,s=100,facecolor="white",edgecolor=RED,lw=2,zorder=6);axs[0].annotate("N²v=0",(0,0),xytext=(-25,-24),textcoords="offset points",color=RED);axs[0].set(xlim=(-.7,4),ylim=(-.7,4),xlabel="x₁",ylabel="x₂",title="第二次作用到達零向量")
    matrix(axs[1],np.column_stack([a["source_N_A"].ravel(),a["nilpotent_squared"].ravel()]),"N 與 N² 的四個位置",cols=["N","N²"],rows=["(1,1)","(1,2)","(2,1)","(2,2)"])
    save(fig,2,"nilpotent-two-steps","非零矩陣的平方可以是零","N 把 (2,3) 送到 (3,0)，再送到零。若它可對角化，D²=0 會迫使每個對角元素為零，與 N 非零相衝突。","左圖畫 v、Nv 與零向量；右表對照 N 和 N²。")
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    matrix(axs[0],a["M_P"],"P 的三個特徵向量",cols=["p₁","p₂","p₃"])
    matrix(axs[1],a["M_AP"],"MP：先乘每一欄",cols=["Mp₁","Mp₂","Mp₃"])
    matrix(axs[2],a["M_PD"],"PD：各欄乘 3、-1、-1",cols=["3p₁","-p₂","-p₃"])
    save(fig,3,"compare-columns","逐欄比較 MP 與 PD","MP 的第 i 欄是 Mpᵢ，PD 的第 i 欄是 dᵢpᵢ。兩個結果逐格相同，直接顯示原 P 的每欄為對應特徵向量。","三張矩陣表依序是 P、MP、PD，後兩張數值相同。")
    names=["source_N","identity_2","jordan_1","source_M","speyer_S","rotation_90"];labels=["N","I₂","I₂+N","原課 M","Speyer S","90°旋轉（實數）"]
    rows=[]
    for name,label in zip(names,labels):
        d=data["diagnostics"][name]
        roots="；".join(f'{r["lambda"]}: {r["geometric_multiplicity"]}/{r["algebraic_multiplicity"]}' for r in d["roots"]) or "無實根"
        rows.append([label,roots,f'{d["eigenvector_rank"]}/{d["n"]}',"可" if d["diagonalizable_over_Q"] else "不可"])
    fig,ax=plt.subplots(figsize=(12,4.8));table(ax,rows,["矩陣","λ：幾何重數／代數重數","獨立特徵向量數／n","實數對角化"],"把每個特徵空間的維度加起來",fs=12)
    save(fig,4,"dimension-budget","重根要檢查特徵空間","I₂ 與 I₂+N 都只有根 1、重數 2；前者有兩個獨立特徵向量，後者只有一個。90°旋轉在實數中沒有特徵向量。","六個矩陣的根重數、特徵空間維度及對角化結果表。")
    fig=plt.figure(figsize=(8.5,5.6));ax=fig.add_subplot(111,projection="3d")
    u,v=np.meshgrid(np.linspace(-1.7,1.7,8),np.linspace(-1.7,1.7,8));ax.plot_surface(u,v,-v,color=BLUE,alpha=.12)
    for j,col in enumerate([ORANGE,BLUE,GREEN]):
        vv=a["M_P"][:,j];ax.quiver(0,0,0,*vv,color=col,linewidth=3,arrow_length_ratio=.14);ax.text(*(vv*1.17),f"p{j+1}",color=col,fontsize=14)
    line=np.linspace(-1.7,1.7,30);ax.plot(np.zeros_like(line),line,line,color=ORANGE,lw=1.5,alpha=.7)
    ax.set(xlabel="x₁",ylabel="x₂",zlabel="x₃",xlim=(-2,2),ylim=(-2,2),zlim=(-2,2),title="λ=-1 的平面，加上 λ=3 的直線")
    ax.view_init(elev=25,azim=45)
    save(fig,5,"line-and-plane","三維空間由一條線與一個平面組成","藍色平面 x₂=-x₃ 是 λ=-1 的特徵空間，橘色直線是 λ=3 的特徵空間。從平面取兩個基底向量，再取直線上的一個非零向量，合起來得到三維基底。","三維圖顯示一個藍色平面、橘色直線與三個基底箭頭。")
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for ax,key,title in zip(axs,["M_P","M_D","M_P_inverse"],["P","D","P⁻¹"]):matrix(ax,a[key],title)
    save(fig,6,"source-factorization","原課三階矩陣的完整分解","P 的欄順序是 λ=3 的向量、再兩個 λ=-1 的向量；D 依同一順序排列。右表的 P⁻¹ 把原座標轉成這組基底的座標。","三張矩陣表完整列出 P、D 與 P 的反矩陣。")
    fig,axs=plt.subplots(1,2,figsize=(10,4.4));matrix(axs[0],a["M_inverse_recovery_input"],"從 [P | I] 開始",fs=14);matrix(axs[1],a["M_inverse_recovery_rref"],"結束於 [I | P⁻¹]",fs=14)
    save(fig,7,"recover-inverse","P 的反矩陣由列操作取得","對整個 [P|I] 同步做列操作，左塊變成 I 時，右塊就是 P⁻¹。每個中間矩陣與累積 E 都已保存，可在 Notebook 指定步數查看。","兩張增廣矩陣表並列求逆的起點與終點。")
    rows=[]
    for v in data["basis_permutations"]:
        pref=v["prefix"];rows.append([str(tuple(i+1 for i in v["column_order"])),tup(np.diag(a[pref+"_D"])),f'{np.max(abs(a[pref+"_reconstructed"]-a["source_M_A"])):.0f}'])
    fig,ax=plt.subplots(figsize=(9.5,4.6));table(ax,rows,["P 的原欄編號","D 的對角元素","重建 M 的最大差"],"六種排序都重建同一個矩陣")
    save(fig,8,"six-column-orders","P 換順序，D 一起換","六種 P 欄排序都可使用；每欄對應的特徵值必須跟著搬動。重複的 -1 使部分 D 對角序列相同，但 P 的欄仍不同。","六列數據對照欄順序、D 的對角元素與零重建誤差。")
    fig,axs=plt.subplots(1,2,figsize=(11,4.5));clean(axs[0],True)
    for vec,col,label in [([1,0],GRAY,"原基底 1"),([0,1],GRAY,"原基底 2"),([1,-1],BLUE,"新基底 1"),([2,1],GREEN,"新基底 2")]:arrow(axs[0],vec,col,label)
    axs[0].set(xlim=(-.5,3),ylim=(-1.7,1.8),xlabel="原 λ=-1 基底的第一係數",ylabel="第二係數",title="同一特徵空間內換基底")
    matrix(axs[1],a["mixed_eigenvalue_basis_representation"],"跨不同 λ 混合後的表示矩陣")
    save(fig,9,"which-basis-changes","混合的位置決定結果","左圖在 λ=-1 的二維空間內改用 (1,-1) 與 (2,1) 兩組係數，作用仍是整個平面乘 -1。右表混合 λ=3 與 λ=-1 的方向，出現非對角項。","左圖比較平面中的兩組基底；右表顯示跨特徵值混合後的非對角表示矩陣。")
    fig,axs=plt.subplots(1,3,figsize=(12,4));matrix(axs[0],a["mismatched_D"],"只換 D 的次序");matrix(axs[1],a["mismatched_reconstruction"],"P D錯 P⁻¹");matrix(axs[2],a["mismatched_residual"],"MP-PD錯")
    save(fig,10,"mismatched-eigenvalues","只換 D 會改變線性作用","把 D 改為 (-1,3,-1) 卻保留原 P，第一與第二個方向的倍率就被交換。右表的非零殘差直接指出哪些欄已經不符合 MP=PD。","錯誤 D、重建矩陣及非零欄殘差並列。")
    fig,axs=plt.subplots(1,2,figsize=(11,4.5));matrix(axs[0],np.column_stack([a["projector_3"]@a["M_input"],a["projector_minus1"]@a["M_input"],a["M_input"]]),"把 x 分成兩個特徵空間分量",cols=["Π₃x","Π₋₁x","總和 x"])
    matrix(axs[1],a["projector_product"],"兩個投影相乘為零")
    save(fig,11,"spectral-projectors","先拆成兩部分，再各自乘倍率","x=(2,3,1) 分成 (0,2,2) 與 (2,1,-1)。前者每步乘 3，後者每步乘 -1；Π₃Π₋₁=0 表示再投影到另一個空間會得到零。","左表列兩個投影分量與總和，右表是全零投影乘積。")
    fig,axs=plt.subplots(1,2,figsize=(11,4.2));coords=a["M_power_coordinates"].squeeze(-1);k=np.arange(11)
    axs[0].semilogy(k,coords[:,0],"o-",color=ORANGE);axs[0].set(title="第一座標：每步乘 3",xlabel="k",ylabel="c₁(k)");axs[0].grid(alpha=.2)
    axs[1].plot(k,coords[:,1],"o-",color=BLUE,label="c₂");axs[1].plot(k,coords[:,2],"s--",color=GREEN,label="c₃");axs[1].set(title="另外兩個座標：每步反號",xlabel="k",ylabel="座標");axs[1].legend();clean(axs[1]);axs[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    save(fig,12,"powers-in-eigen-coordinates","矩陣冪次變成三個純量序列","同一個初值 c=(2,2,1) 在第 k 步變成 (2·3^k,2(-1)^k,(-1)^k)。左圖用對數軸顯示增長，右圖保留反號的交替。","左右兩圖分別顯示指數增長與兩條正負交替的座標曲線。")
    fig,axs=plt.subplots(1,2,figsize=(10,4.3));matrix(axs[0],a["source_T_A"],"列是目的地；欄是出發地",cols=["由 Study","由 FB"],rows=["到 Study","到 FB"])
    traj=a["T_trajectories"][-1,:3,:,0];xk=np.arange(3);axs[1].bar(xk,traj[:,0],color=BLUE,label="Study");axs[1].bar(xk,traj[:,1],bottom=traj[:,0],color=ORANGE,label="FB")
    for j,v in enumerate(traj):axs[1].text(j,v[0]/2,f"{v[0]:.3f}",ha="center",va="center",color="white");axs[1].text(j,v[0]+v[1]/2,f"{v[1]:.3f}" if v[1] else "",ha="center",va="center",color="white")
    axs[1].set(xticks=xk,xlabel="步數",ylabel="機率",ylim=(0,1.16),title="從全 Study 出發");axs[1].legend(loc="upper center",bbox_to_anchor=(.5,-.17),ncol=2)
    save(fig,13,"markov-columns","從轉移規則算出前兩步","每欄加總為 1。由 (1,0) 出發，第一步為 (.85,.15)，第二步為 (.727,.273)；每個分量都加總了兩種來源的貢獻。","左表為 Study／FB 轉移矩陣，右圖呈現第零、一、二步的機率堆疊。")
    fig,axs=plt.subplots(1,3,figsize=(12,4));matrix(axs[0],a["T_Q"],"Q 的兩個方向",cols=["λ=.82","λ=1"],rows=["Study","FB"]);matrix(axs[1],a["T_Q_inverse"],"Q⁻¹");matrix(axs[2],a["T_D"],"D")
    save(fig,14,"markov-eigenbasis","保留下來與逐步消退的兩個方向","(-1,1) 的分量每步乘 .82；(1,5) 的分量每步乘 1。把第二個方向正規化後，就是總和為 1 的穩定分布 (1/6,5/6)。","三張表列 Study／FB 的 Q、Q 反矩陣與對角矩陣。")
    fig,ax=plt.subplots(figsize=(10.5,4.8));cmap=plt.get_cmap("viridis")
    for j,seq in enumerate(a["T_trajectories"]):ax.plot(np.arange(41),seq[:41,0,0],color=cmap(j/10),lw=1.8)
    ax.axhline(1/6,color=RED,ls="--",label="1/6");ax.set(xlabel="步數",ylabel="Study 機率",title="11 個起點逐步靠近同一個分布",ylim=(-.03,1.04));ax.legend(loc="upper right");ax.grid(alpha=.2)
    cb=fig.colorbar(plt.cm.ScalarMappable(cmap=cmap,norm=plt.Normalize(0,1)),ax=ax,pad=.03);cb.set_label("初始 Study 機率")
    save(fig,15,"many-starting-distributions","起點改變，衰減項跟著改","十一條線由初始 Study 機率 0,.1,…,1 出發。第 k 步為 1/6+(s-1/6)(.82)^k，圖中顯示前 40 步。","不同顏色的十一條機率曲線靠近紅色 1/6 水平線。")
    fig,axs=plt.subplots(1,2,figsize=(11,4.4));tv=a["T_total_variation"][-1]
    axs[0].semilogy(np.arange(81),tv,color=BLUE);axs[0].axhline(.01,color=RED,ls="--");axs[0].scatter([23],[tv[23]],color=ORANGE,zorder=5)
    axs[0].set(xlabel="步數",ylabel="總變差距離 TV",title="從全 Study 到穩定分布");axs[0].grid(alpha=.2)
    rows=[[22,f"{tv[22]:.9f}","高於 1%"],[23,f"{tv[23]:.9f}","低於 1%"]]
    table(axs[1],rows,["步數","TV","與門檻比較"],"首次嚴格小於 0.01：第 23 步")
    save(fig,16,"mixing-threshold","把接近程度變成一個可驗算門檻","由全 Study 出發，TV=(5/6)(.82)^k。第 22 步仍高於 1%，第 23 步首次低於 1%；這個門檻由精確分數比較決定。","左圖為 TV 對數曲線，右表比較第 22 與 23 步。")
    fig,axs=plt.subplots(2,4,figsize=(14,6));labels={"course":"原課","slow":"較慢","oscillating":"交替靠近","one_step":"一步到達","absorbing_study":"Study 吸收","identity":"維持起點","swap":"每步交換"}
    for ax,rec in zip(axs.ravel(),data["markov_cases"]):
        pref=rec["prefix"];traj=a[pref+"_trajectory"][:,:,0];ax.plot(np.arange(41),traj[:,0],color=BLUE,lw=1.8)
        if pref+"_stationary" in a:ax.axhline(a[pref+"_stationary"][0,0],color=ORANGE,ls="--",lw=1)
        ax.set(title=labels[rec["name"]]+"\nr="+rec["second_eigenvalue"],ylim=(-.05,1.05),xlabel="步數",ylabel="Study 機率");ax.grid(alpha=.15)
    axs.ravel()[-1].axis("off");axs.ravel()[-1].text(.1,.7,"全部從 (1,0) 出發\n\nr=1-α-β\n\n|r|<1：衰減\nr=-1：持續交替\nr=1：保留起點",va="top",fontsize=14)
    save(fig,17,"seven-markov-regimes","第二個特徵值決定暫態行為","相同的兩狀態模型可產生緩慢、交替、一步到達、吸收或週期行為。每條線都由 (1,0) 出發；虛線標示有唯一解時的穩定分布。","七個小圖對照不同第二特徵值的機率軌跡，旁邊列出 r 的判讀。")
    fig,axs=plt.subplots(1,3,figsize=(12,4));matrix(axs[0],a["speyer_S_A"],"Speyer 的 S");matrix(axs[1],a["speyer_stationary_projector"],"S²=Π");matrix(axs[2],a["speyer_nilpotent_part"],"N=S-Π")
    save(fig,18,"speyer-two-step-mixing","兩步到達的正值雙隨機矩陣","PPT 備註所引 Speyer 例子每列、每欄都加總為 1。直接相乘得到 S²=Π；N=S-Π 非零，但 N²=0，且 ΠN=NΠ=0。","三張矩陣表並列 S、全 1/3 的投影矩陣與非零 N。")
    fig,axs=plt.subplots(1,2,figsize=(11,4.8));matrix(axs[0],np.column_stack([a["speyer_w"],a["speyer_Sw"],a["speyer_S2w"]]),"非零向量經兩步消失",cols=["w","Sw","S²w"])
    clean(axs[1],True);tri=np.array([[0,0],[1,0],[.5,np.sqrt(3)/2],[0,0]]);axs[1].plot(*tri.T,color=GRAY)
    seq=a["speyer_grid_trajectories"][...,0]
    xy=np.stack([seq[:,:,1]+.5*seq[:,:,2],np.sqrt(3)/2*seq[:,:,2]],axis=-1)
    for path in xy:axs[1].plot(path[:3,0],path[:3,1],color=GRAY,alpha=.35,lw=1)
    for k,col,label,size in [(0,GRAY,"起點",25),(1,ORANGE,"一步",38),(2,GREEN,"兩步",80)]:axs[1].scatter(xy[:,k,0],xy[:,k,1],color=col,s=size,label=label,zorder=4+k)
    axs[1].set(xlim=(-.1,1.1),ylim=(-.1,1),title="15 個機率格點的兩步變化",xlabel="機率單純形的平面位置",ylabel="");axs[1].legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=3);axs[1].set_xticks([]);axs[1].set_yticks([])
    save(fig,19,"kernel-chain-and-probabilities","同一矩陣同時有消失鏈與兩步混合","左表的 Sw 非零、S²w=0，顯示 ker(S) 與 ker(S²) 不同。右圖把十五個機率起點放在三角形中；兩步後全部落在中央的均勻分布。","左表列 w、Sw、S²w；右圖顯示十五條機率路徑在第二步匯合。")
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.2));matrix(axs[0],a["jordan_1_A"],"J=I+N")
    powers=a["jordan_1_powers"];axs[1].plot(np.arange(11),powers[:,0,1],"o-",color=PURPLE);axs[1].set(xlabel="k",ylabel="Jᵏ 的右上元素",title="重複根 1 仍可產生線性增長");axs[1].xaxis.set_major_locator(MaxNLocator(integer=True));axs[1].grid(alpha=.2)
    save(fig,20,"jordan-linear-growth","缺少特徵向量時，冪次會留下額外項","因 N²=0，(I+N)^k=I+kN。雖然 J 的兩個特徵值都是 1，右上元素仍隨 k 線性增加；完整作用還取決於特徵向量是否足夠。","左表為二階 Jordan 矩陣，右圖的右上元素隨 k 線性增加。")
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.4));clean(axs[0],True)
    for v,col,label in [([1,0],BLUE,"0 步"),([0,1],ORANGE,"1 步"),([-1,0],GREEN,"2 步"),([0,-1],PURPLE,"3 步")]:arrow(axs[0],v,col,label)
    axs[0].set(xlim=(-1.6,1.7),ylim=(-1.5,1.6),title="每次旋轉 90°",xlabel="x₁",ylabel="x₂")
    table(axs[1],[["i","(1,-i)"],["-i","(1,i)"]],["複數特徵值","對應特徵向量"],"改在複數座標中分解",fs=16,scale=2.4)
    save(fig,21,"real-and-complex-fields","數域改變，可用的方向也改變","90°旋轉在實平面沒有非零不變直線；在複數中，(1,-i) 與 (1,i) 是兩個獨立特徵向量，分別對應 i 與 -i。","左圖畫四步旋轉的方向，右表列兩組複數特徵對。")
    recs=data["near_dependent_basis"];qs=[r["q"] for r in recs];conds=[r["condition_P_2"] for r in recs]
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.6));axs[0].semilogy(qs,conds,"o-",color=PURPLE);axs[0].set(xlabel=r"$q,\ \varepsilon=2^{-q}$",ylabel="cond₂(P)",title="兩個特徵方向逐漸接近");axs[0].grid(alpha=.2)
    ed=[r["power_checks"][1]["direct_max_error_vs_stored_exact"] for r in recs];es=[r["power_checks"][1]["spectral_max_error_vs_stored_exact"] for r in recs]
    axs[1].plot(qs,ed,"o-",color=BLUE,label="直接相乘");axs[1].plot(qs,es,"s-",color=ORANGE,label="P D¹⁰⁰ P⁻¹");axs[1].set_yscale("symlog",linthresh=1e-13);axs[1].set(xlabel="q",ylabel="與存入矩陣精確冪次的最大差",title="第 100 次方的兩條計算路徑");axs[1].legend(loc="upper left");axs[1].grid(alpha=.2)
    save(fig,22,"ill-conditioned-eigenbasis","精確恆等式與有限精度的運算路徑","P=[[1,1],[0,ε]] 的兩欄愈來愈接近，反矩陣會放大相消。右圖以實際存入的 A 為基準，比較 k=100 的直接冪次與對角分解路徑，保留零誤差點。","左圖顯示 P 條件數增長，右圖比較兩條浮點計算路徑的實際誤差。")
    rows=[]
    for rec in recs:
        q=rec["q"];pref=f"near_q{q}";stored_delta=float(Fraction(rec["lambda_stored"])-1)
        rows.append([q,f"{stored_delta:.5g}",f'{a[pref+"_power100_stored_exact"][0,1]:.8g}',f'{a[pref+"_power100_direct_float"][0,1]:.8g}',f'{a[pref+"_power100_spectral_float"][0,1]:.8g}'])
    fig,ax=plt.subplots(figsize=(12,4.8));table(ax,rows,["q","存入的 λ-1","精確 (A存入)¹⁰⁰₁₂","直接 float64","對角路徑 float64"],"逐格追蹤第 100 次冪的右上元素",fs=11)
    save(fig,23,"stored-input-and-cancellation","先看輸入，再比較算法","q=54 時，1+2^-54 存成 float64 的 1，實際輸入已是 I+N。表格以這個存入矩陣的精確第 100 次冪為基準；三個結果的差異可直接逐格對照。","六列數據比較存入的特徵值差與第 100 次冪的右上元素。")
    rows=[]
    for rec in data["fresh_cases"]:
        d=data["diagnostics"][rec["prefix"]];rows.append([rec["index"],rec["n"],rec["kind"],str(d["eigenvector_rank"]), "可" if d["diagonalizable_over_Q"] else "不可"])
    fig,ax=plt.subplots(figsize=(10,6.5));table(ax,rows,["例號","n","構造","獨立特徵向量數","對角化"],f'新種子案例：seed {data["summary"]["seed"]}',fs=11,scale=1.65)
    save(fig,24,"fresh-case-classification","十二個保存的新矩陣逐一判斷","每個案例由保存的可逆 H 與 J 構成 A=H J H⁻¹，接著重新解各特徵空間。defective 三例保留一條非零鏈，獨立特徵向量少於 n；其他例子可組成完整基底。","十二個新矩陣的尺寸、構造與特徵向量數表。")
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"outdir":out.as_posix(),"source":source.as_posix()},ensure_ascii=False))
    return manifest
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--source",default="experiments/output/diagonalization-2016/main");ap.add_argument("--out",default="assets/experiments/diagonalization-2016")
    ns=ap.parse_args();draw(ns.source,ns.out)
