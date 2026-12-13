"""Figures from the saved exact packets for the parameter matrix."""
from pathlib import Path
import json,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image
FONT=next((p for p in [Path("C:/Windows/Fonts/msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
if FONT:plt.rcParams["font.family"]=[FontProperties(fname=str(FONT)).get_name(),"DejaVu Sans"]
plt.rcParams.update({"font.size":12,"axes.titlesize":14,"axes.labelsize":11,"axes.unicode_minus":False,"mathtext.fontset":"stix","figure.facecolor":"#f8fafc","axes.facecolor":"white","savefig.facecolor":"#f8fafc"})
BLUE="#2268b5";GREEN="#17846c";ORANGE="#d6771f";RED="#b44651"
COLORS=[BLUE,GREEN,ORANGE]
def a(p,k):return np.array(p["arrays"][k],float).reshape(p["shapes"][k])
def e(p,k):return p["exact"][k]
def finish(fig,title,bottom=None):
    fig.suptitle(title,fontsize=18,fontweight="bold",y=.985)
    fig.tight_layout(rect=(.015,.075 if bottom else .025,.985,.90),pad=1.5)
    if bottom:fig.text(.5,.025,bottom,ha="center",va="bottom",fontsize=12,color="#314960")
    return fig
def values(ax,rows,title,headers=None):
    ax.axis("off");ax.set_title(title,pad=10)
    if not rows or not rows[0]:
        ax.text(.5,.45,"只有零向量",ha="center",va="center",fontsize=16);return
    tb=ax.table(cellText=rows,colLabels=headers,cellLoc="center",bbox=[.02,.06,.96,.77])
    tb.auto_set_font_size(False);tb.set_fontsize(max(9,min(16,110/max(len(rows)+bool(headers),len(rows[0]),7))))
    for (i,j),cell in tb.get_celld().items():
        cell.set_edgecolor("#d2dce6")
        if headers and i==0:cell.set_facecolor(BLUE);cell.set_text_props(color="white")
        else:cell.set_facecolor("#edf3fa" if i%2==0 else "white");cell.set_text_props(color="#16324a")
def table(ax,p,key,title):values(ax,e(p,key),title)
def spectrum_plot(q):
    fig,axs=plt.subplots(1,2,figsize=(14,5.2));cs=a(q,"c").ravel();R=a(q,"roots");order=np.argsort(cs)
    for j,label in enumerate(["移動的根 c","固定的根 2","固定的根 3"]):
        axs[0].plot(cs[order],R[order,j],"-o",color=COLORS[j],label=label,lw=2.5,ms=6)
    for c in [2,3]:
        axs[0].axvline(c,color="#9eabb9",ls=":",lw=1.3)
        axs[0].scatter([c],[c],s=170,facecolors="none",edgecolors=RED,lw=2.0,zorder=5)
    axs[0].set(xlabel="參數 c",ylabel="特徵值 λ",title="c 走到 2 與 3 時，各出現一次重根")
    axs[0].grid(alpha=.20);axs[0].legend(fontsize=10,loc="upper left")
    dims=a(q,"directions").ravel();xs=np.arange(len(cs))
    bars=axs[1].bar(xs,dims,color=[RED if n<3 else BLUE for n in dims],width=.62)
    axs[1].axhline(3,color="#7d8998",ls="--",lw=1.3)
    axs[1].set_xticks(xs,q["info"]["c_values"]);axs[1].set_ylim(0,3.65)
    axs[1].set(xlabel="參數 c",ylabel="獨立特徵方向的總數",title="逐個核空間加總，只有 c=3 少一個方向")
    axs[1].set_yticks([0,1,2,3]);axs[1].grid(axis="y",alpha=.20)
    for b,n in zip(bars,dims):axs[1].text(b.get_x()+b.get_width()/2,n+.08,str(int(n)),ha="center",fontsize=14)
    return finish(fig,"同樣遇到重根，方向數可以不同")
def kernel_plot(q):
    fig,axs=plt.subplots(1,3,figsize=(13.8,4.3))
    c,l=q["info"]["c"],q["info"]["lambda"]
    table(axs[0],q,"shifted",f"A({c}) − {l}I")
    table(axs[1],q,"rref","列簡化後")
    table(axs[2],q,"kernel_basis","核空間的一組基底（逐欄）")
    return finish(fig,f"c={c}，λ={l}：解 (A−λI)v=0",
                  f"rank = {e(q,'rank')[0][0]}；自由變數與核空間維度 = {e(q,'nullity')[0][0]}")
def kernels_pair_plot(qs):
    fig,axs=plt.subplots(2,3,figsize=(13.8,7.5))
    for row,q in zip(axs,qs):
        c,l=q["info"]["c"],q["info"]["lambda"]
        table(row[0],q,"shifted",f"λ={l}：A({c}) − {l}I")
        table(row[1],q,"rref",f"RREF；rank={e(q,'rank')[0][0]}")
        table(row[2],q,"kernel_basis",f"核空間基底；維度={e(q,'nullity')[0][0]}")
    return finish(fig,f"把 c={qs[0]['info']['c']} 的兩個特徵空間完整解出來")
def vertices(M):
    return np.array([M@np.array([i,j,k]) for i in [0,1] for j in [0,1] for k in [0,1]])
def geometry(ax,M,title,limits=None,with_volume=True):
    V=vertices(M);faces=[[V[k] for k in ids] for ids in [[0,1,3,2],[4,5,7,6],[0,1,5,4],[2,3,7,6],[0,2,6,4],[1,3,7,5]]]
    ax.add_collection3d(Poly3DCollection(faces,facecolors=BLUE,edgecolors="#7190ad",alpha=.075,lw=.7))
    names=["u","v","w"]
    handles=[]
    for j in range(3):
        vec=M[:,j];ax.quiver(0,0,0,*vec,color=COLORS[j],linewidth=2.8,arrow_length_ratio=.10)
        label=names[j]+" = ("+", ".join(f"{x:g}" for x in vec)+")"
        handles.append(Line2D([0],[0],color=COLORS[j],lw=3,label=label))
    if limits is None:
        lo=np.minimum(V.min(0),0)-.45;hi=np.maximum(V.max(0),0)+.45
        span=max(hi-lo);mid=(hi+lo)/2
        limits=[(x-span/2,x+span/2) for x in mid]
    ax.set_xlim(*limits[0]);ax.set_ylim(*limits[1]);ax.set_zlim(*limits[2]);ax.set_box_aspect((1,1,1))
    ax.xaxis.set_major_locator(MaxNLocator(5));ax.yaxis.set_major_locator(MaxNLocator(5));ax.zaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel("x₁",labelpad=4);ax.set_ylabel("x₂",labelpad=4);ax.set_zlabel("x₃",labelpad=4)
    ax.view_init(elev=23,azim=-50);ax.set_proj_type("ortho");ax.set_title(title,pad=15)
    ax.legend(handles=handles,loc="upper left",bbox_to_anchor=(-.07,-.04),fontsize=10,frameon=False)
def basis_plot(q):
    fig=plt.figure(figsize=(12.8,7.1));gs=fig.add_gridspec(2,2,width_ratios=[1.25,1])
    geometry(fig.add_subplot(gs[:,0],projection="3d"),a(q,"P"),"三個欄向量與它們張出的立體")
    table(fig.add_subplot(gs[0,1]),q,"P","P = [u  v  w]")
    table(fig.add_subplot(gs[1,1]),q,"D","D：跟著欄位排列的倍率")
    return finish(fig,f"c={q['info']['c']}：det P = {e(q,'detP')[0][0]}",
                  "三個獨立方向" if q["info"]["diagonalizable"] else "w=2u；三欄只留下兩個獨立方向")
def volume_plot(qs):
    n=len(qs);fig=plt.figure(figsize=(5.1*n,7.5))
    allv=np.concatenate([vertices(a(q,"P")) for q in qs])
    lo=np.minimum(allv.min(0),0)-.5;hi=np.maximum(allv.max(0),0)+.5;span=max(hi-lo);mid=(hi+lo)/2
    limits=[(x-span/2,x+span/2) for x in mid]
    for i,q in enumerate(qs):
        det=e(q,"detP")[0][0];vol=str(abs(float(det))) if "/" not in det else str(abs(float(a(q,"detP")[0,0])))
        geometry(fig.add_subplot(1,n,i+1,projection="3d"),a(q,"P"),
                 f"c={q['info']['c']}；體積={float(abs(a(q,'detP')[0,0])):g}",limits)
    finish(fig,"三支欄向量張出的體積：|3−c|",
           "所有小圖使用相同的座標範圍；體積 = |det P| = |3−c|")
    fig.subplots_adjust(bottom=.22,top=.82,wspace=.10)
    return fig
def coordinates_plot(q):
    c=q["info"]["c"]
    if "z" in q["exact"]:
        fig,axs=plt.subplots(1,4,figsize=(14,4.4))
        for ax,key,label in zip(axs,["x","z","Dz","Ax"],["原座標 x","P⁻¹x：特徵座標","D(P⁻¹x)：分別縮放","PDP⁻¹x = Ax"]):table(ax,q,key,label)
        return finish(fig,f"c={c}：同一個輸入走過換座標、縮放、換回",
                      "四欄各自列出三個分量；最後一欄已與直接計算 Ax 比對")
    fig,axs=plt.subplots(1,3,figsize=(12,4.5))
    table(axs[0],q,"P","P 的第 3 欄 = 第 1 欄 × 2")
    table(axs[1],q,"x","輸入 x")
    table(axs[2],q,"Ax","直接計算 A(3)x")
    return finish(fig,"c=3：這組 P 少一個方向，改看核空間與直接輸出",
                  "det P=0；本格保留輸入與 Ax，短鏈格會補一組可逆基底")
def near_plot(q):
    fig,axs=plt.subplots(1,2,figsize=(14.4,5.7));Z=a(q,"coefficients");xs=np.arange(len(Z));width=.23
    for j,lab in enumerate(["u 的係數","v 的係數","w 的係數"]):
        axs[0].bar(xs+(j-1)*width,Z[:,j],width,color=COLORS[j],label=lab)
    same=all(row==e(q,"coefficients")[0] for row in e(q,"coefficients"))
    title="這組輸入的座標係數保持相同" if same else "各基底向量的係數"
    axs[0].set_xticks(xs,q["info"]["c_values"]);axs[0].set(xlabel="參數 c",ylabel="特徵座標係數",title=title)
    axs[0].axhline(0,color="#6f7e8e",lw=1);axs[0].grid(axis="y",alpha=.20);axs[0].legend(fontsize=10)
    rows=[[c]+vals for c,vals in zip(q["info"]["c_values"],e(q,"coefficients"))]
    values(axs[1],rows,"精確係數（每列都重建同一個 x）",["c","u","v","w"])
    x="("+", ".join(v[0] for v in e(q,"x"))+")"
    return finish(fig,f"x={x}：比較不同 c 的特徵座標",
                  "每一列都已計算 Pz=x；此圖使用精確分數產生數值")
def mix_plot(q):
    fig,axs=plt.subplots(1,3,figsize=(14,4.7))
    table(axs[0],q,"H","重新配前兩個方向的 H")
    table(axs[1],q,"Q","新基底 Q = P diag(H,1)")
    table(axs[2],q,"B","新表示 Q⁻¹AQ")
    if q["info"]["diagonal_after_mix"]:
        text="前兩個方向同乘 2，混合後仍然各自縮放。" if q["info"]["c"]=="2" else "新表示仍為對角矩陣；各方向的倍率依序為 "+", ".join(e(q,"B")[i][i] for i in range(3))+"。"
    else:
        text="前兩個方向的倍率不同，混合後出現非對角項。"
    return finish(fig,f"c={q['info']['c']}：把前兩支基底重新線性組合",text)
def powers_plot(q):
    fig,axs=plt.subplots(2,3,figsize=(13.8,7.3))
    for ax,key,label in zip(axs.flat,["Q","B","B_power","x","direct","from_basis"],
        ["所用基底 Q","基底中的表示 B",f"B 的 {q['info']['k']} 次方","輸入 x","直接算 Aᵏx","換座標算 QBᵏQ⁻¹x"]):table(ax,q,key,label)
    return finish(fig,f"c={q['info']['c']}，k={q['info']['k']}：兩條路得到相同的矩陣冪",
                  "c=3 使用短鏈基底；其他 c 使用本題的特徵基底。")
def chain_plot(q):
    fig,axs=plt.subplots(2,3,figsize=(13.8,7.3))
    for ax,key,label in zip(axs.flat,["g","Ng","N2g","B","B_power","direct"],
       ["補進的 g=(1/2,0,−1)","(A(3)−3I)g = u","(A(3)−3I)²g = 0",
        "基底 [v,u,g] 中的表示",f"表示矩陣的 {q['info']['k']} 次方",f"A(3) 的 {q['info']['k']} 次方作用在 g"]):table(ax,q,key,label)
    return finish(fig,"缺少的方向 g 會把一部分輸出送進 u",
                  "A(3)ᵏg = 3ᵏg + k·3ᵏ⁻¹u（k≥1）；多出的項來自這條短鏈。")
def render_control(kind,data):
    if kind=="spectrum":return spectrum_plot(data)
    if kind=="kernel":return kernel_plot(data)
    if kind=="basis":return basis_plot(data)
    if kind=="coordinates":return coordinates_plot(data)
    if kind=="collapse":return volume_plot(data)
    if kind=="near_coordinates":return near_plot(data)
    if kind=="basis_mix":return mix_plot(data)
    if kind=="powers":return powers_plot(data)
    raise KeyError(kind)
def save_figure(fig,folder,name):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    png=folder/(name+".png");webp=folder/(name+".webp")
    fig.savefig(png,dpi=130);plt.close(fig)
    with Image.open(png) as im:im.save(webp,format="WEBP",quality=92);size=im.size
    return {"name":name,"png":png.as_posix(),"webp":webp.as_posix(),"width":size[0],"height":size[1],"kind":"computed","source":"saved exact arrays"}
def main():
    import diagonalization_review2022 as core
    folder=Path("assets/diagrams/diagonalization-review2022")
    doc=json.loads(Path("experiments/output/diagonalization-review2022/main/calculations.json").read_text(encoding="utf-8"))
    ps=doc["packets"]
    def one(kind,**info):
        return next(p for p in ps if p["kind"]==kind and all(p["info"].get(k)==v for k,v in info.items()))
    figures=[
      ("01-roots-and-directions",spectrum_plot(one("spectrum"))),
      ("02-c2-kernels",kernels_pair_plot([one("kernel",c="2",**{"lambda":"2"}),one("kernel",c="2",**{"lambda":"3"})])),
      ("03-c2-eigenbasis",basis_plot(one("basis",c="2"))),
      ("04-c2-coordinate-route",coordinates_plot(one("coordinates",c="2"))),
      ("05-c3-kernels",kernels_pair_plot([one("kernel",c="3",**{"lambda":"2"}),one("kernel",c="3",**{"lambda":"3"})])),
      ("06-three-volumes",volume_plot([one("basis",c=c) for c in ["2","14/5","3"]])),
      ("07-near-three-coordinates",near_plot(one("near_coordinates"))),
      ("08-c3-short-chain",chain_plot(one("powers",c="3"))),
      ("09-c2-mixed-basis",mix_plot(one("basis_mix",c="2")))]
    manifest=[save_figure(fig,folder,name) for name,fig in figures]
    (folder/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"manifest":(folder/"manifest.json").as_posix()},ensure_ascii=False))
if __name__=="__main__":main()
