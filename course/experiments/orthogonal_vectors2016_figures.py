"""Figures read saved arrays; the same functions are embedded in the Notebook."""
from pathlib import Path
from fractions import Fraction
import argparse,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from PIL import Image
font=next((p for p in [Path(r"C:\Windows\Fonts\msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
FONT=FontProperties(fname=str(font)) if font else FontProperties(family="DejaVu Sans")
plt.rcParams.update({"font.family":[FONT.get_name(),"DejaVu Sans"],"font.size":12,"axes.titlesize":14,"axes.labelsize":12,"axes.unicode_minus":False,"figure.facecolor":"white","savefig.facecolor":"white","mathtext.fontset":"dejavusans"})
B="#2867b2";O="#d77019";G="#18765c";R="#b83842";P="#7750a0";GRAY="#66788b";COLORS=[B,O,G,P,R]
META=[
("source-three-directions","三個正交方向，共用同一個原點","原課三個向量是 (1,2,3)、(1,1,-1)、(5,-4,1)。箭頭以相同比例呈現，分量和圖例列在外側。","三維的三個原課向量，外側圖例顯示完整分量。"),
("pairwise-products","三組內積，各自抵消成零","三組分量乘積分別是 (1,2,-3)、(5,-8,3)、(5,-4,-1)，每組加總都等於零。","三個並列柱狀圖顯示每一對向量的三項乘積。"),
("gram-diagonal","所有兩兩內積，排成一張表","G 的非對角位置全部是零，對角位置則是向量自己的長度平方 14、3、42。","Gram 矩陣的三個非零對角數值和六個零。"),
("zero-vector","加入零向量，正交條件仍然成立","加上第四個零向量後，Gram 的最後一列和一欄都是零。係數 (0,0,0,1) 給出非平凡的零線性組合。","四欄向量矩陣的 Gram 表與一個零空間係數。"),
("coefficient-isolation","內積把各方向的係數分開","x=v₁-2v₂+3v₃=(14,-12,8)。三個內積 14、-6、126 分別除以 14、3、42，就找回 1、-2、3。","原課向量的長度平方、與 x 的內積、恢復的係數並排。"),
("orthogonal-energy","長度平方，逐個方向累加","原課三方向互相正交，因此 ||v₁-2v₂+3v₃||²=14+12+378=404。直接用 x 的分量平方也得到 196+144+64=404。","係數方向與座標方向兩種長度平方分解。"),
("normalization-lengths","每個向量除以自己的長度","三個原始長度為 √14、√3、√42；各自除完後，三個長度都成為 1。","正規化前後的向量長度柱狀圖。"),
("normalized-directions","三支箭頭都縮放到長度 1","q₁=v₁/√14、q₂=v₂/√3、q₃=v₃/√42，仍然兩兩正交。圖例的十進位數值由精確根式換算。","三維的三個單位正交向量，附外側分量圖例。"),
("two-counterexamples","獨立、單位長度，分別在看什麼","左側 (1,0)、(1,1) 獨立但內積為 1；右側把第二支箭頭縮成單位長度，內積仍為 1/√2。","兩張二維向量圖，分別列出內積、秩與長度。"),
("four-dimensional-family","四維也能直接檢查正交","四個只含 ±1 的四維向量，長度都為 2，彼此內積都為零。各自除以 2 後得到 QᵀQ=I₄。","四維向量欄矩陣、正規化矩陣與單位 Gram 矩陣。"),
("rectangular-columns","欄向量正交單位化後，QᵀQ=I","取原課前兩個單位向量，Q 是 3×2。QᵀQ 是 2×2 單位矩陣；QQᵀ 是另一個 3×3 矩陣。","矩形 Q 與兩種乘法的尺寸和完整數值。"),
("parameter-family","正交一直成立，獨立要看零向量","(a,b,0)、(-b,a,0)、(0,0,c) 始終兩兩正交。長度平方是 a²+b²、a²+b²、c²；兩種數值都非零時，秩為 3。","多組 a、b、c 的長度平方與秩對照。")
]
def fmt(x):
    x=float(x);f=Fraction(x).limit_denominator(10000)
    return str(f) if abs(float(f)-x)<1e-9 and abs(f.numerator)<100000 else f"{x:.4g}"
def tup(x):return "("+", ".join(fmt(v) for v in np.asarray(x).ravel())+")"
def val(data,key):return float(np.asarray(data[key]).ravel()[0])
def table(ax,M,title,rowlabels=None,collabels=None,size=13,bbox=None):
    M=np.atleast_2d(M);ax.axis("off");ax.set_title(title,pad=18)
    t=ax.table(cellText=[[fmt(x) for x in row] for row in M],rowLabels=rowlabels,colLabels=collabels,loc="center",cellLoc="center",bbox=bbox)
    t.auto_set_font_size(False);t.set_fontsize(size);t.scale(1,1.8)
    for key,cell in t.get_celld().items():
        cell.set_edgecolor("#d6dee5")
        if key[0]==0 and collabels:cell.set_facecolor("#eaf0f5")
    return t
def clean(ax):
    ax.spines[["top","right"]].set_visible(False);ax.grid(alpha=.16);ax.set_axisbelow(True)
def bars(ax,values,labels,title,color=B):
    v=np.asarray(values).ravel();bars_=ax.bar(range(len(v)),v,color=color)
    ax.set_xticks(range(len(v)),labels);ax.set_title(title);clean(ax)
    lo=min(0,float(v.min()));hi=max(0,float(v.max()));span=max(hi-lo,1)
    ax.set_ylim(lo-.19*span,hi+.22*span);ax.axhline(0,color=GRAY,lw=.8)
    for r,x in zip(bars_,v):ax.text(r.get_x()+r.get_width()/2,x+(.035*span if x>=0 else -.045*span),fmt(x),ha="center",va="bottom" if x>=0 else "top",fontsize=12)
def vectors3(fig,V,symbol):
    ax=fig.add_subplot(111,projection="3d");V=np.asarray(V,float);limit=max(1,float(np.max(np.abs(V)))*1.16)
    handles=[]
    for i in range(V.shape[1]):
        v=V[:,i];color=COLORS[i%len(COLORS)]
        ax.quiver(0,0,0,*v,color=color,arrow_length_ratio=.1,linewidth=2.5)
        handles.append(Line2D([0],[0],color=color,lw=3,label=f"{symbol}{i+1} = {tup(v)}"))
    ax.set(xlim=(-limit,limit),ylim=(-limit,limit),zlim=(-limit,limit),xlabel="x",ylabel="y",zlabel="z")
    ax.set_box_aspect((1,1,1));ax.view_init(elev=13,azim=17)
    for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:axis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    ax.tick_params(labelsize=10,pad=1)
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.01),ncol=1,frameon=False,fontsize=11)
    fig.subplots_adjust(bottom=.23,top=.88)
    return ax
def draw_one(number,data):
    slug,title,caption,alt=META[number-1]
    if number in [1,8]:
        fig=plt.figure(figsize=(7.4,6.8));vectors3(fig,data["source_V" if number==1 else "source_Q"],"v" if number==1 else "q")
        fig.suptitle(title,y=.98,fontsize=17)
        return fig
    if number==2:
        fig,axs=plt.subplots(1,3,figsize=(11.4,4.1),layout="constrained")
        terms=data["source_dot_terms"];pairs=np.asarray(data["source_pair_indices"],int)
        for ax,row,(i,j) in zip(axs,terms,pairs):bars(ax,row,["分量 1","分量 2","分量 3"],f"v{i+1} · v{j+1} = {fmt(sum(row))}",[B,O,G])
    elif number==3:
        fig,ax=plt.subplots(figsize=(6.4,4.2),layout="constrained")
        table(ax,data["source_gram"],"G = VᵀV",["v₁","v₂","v₃"],["v₁","v₂","v₃"],16)
    elif number==4:
        fig,axs=plt.subplots(1,2,figsize=(9.7,4.8),layout="constrained")
        gram=data["zero_extended_gram"];table(axs[0],gram,"加入零向量後的 Gram",size=13)
        null=data.get("zero_extended_nullspace_basis",np.zeros((gram.shape[0],1)))
        table(axs[1],null,"Vc = 0 的係數欄",size=13)
        axs[0].set_xlabel(f"rank(V) = {fmt(val(data,'zero_extended_rank'))}")
    elif number==5:
        fig,ax=plt.subplots(figsize=(9,4.6),layout="constrained")
        d=np.c_[data["source_squared_norms"],data["source_inner_products"],data["source_recovered_coefficients"]]
        table(ax,d,"x = "+tup(data["source_combination"]),[f"方向 {i+1}" for i in range(d.shape[0])],["長度平方","vᵢ · x","(vᵢ · x) / ||vᵢ||²"],13)
    elif number==6:
        fig,axs=plt.subplots(1,2,figsize=(10.2,4.7),layout="constrained")
        energy=data["source_energy_terms"].ravel();x=data["source_combination"].ravel()
        bars(axs[0],energy,[f"方向 {i+1}" for i in range(len(energy))],f"各方向：總和 {fmt(sum(energy))}",[COLORS[i%len(COLORS)] for i in range(len(energy))])
        bars(axs[1],x*x,[f"分量 {i+1}" for i in range(len(x))],f"各座標：總和 {fmt(sum(x*x))}",GRAY)
    elif number==7:
        fig,ax=plt.subplots(figsize=(8.2,4.8),layout="constrained")
        norms=data["source_norms"].ravel();qnorms=np.sqrt(data["source_normalized_squared_norms"].ravel());xs=np.arange(len(norms))
        a=ax.bar(xs-.19,norms,.38,label="正規化前",color=B);b=ax.bar(xs+.19,qnorms,.38,label="正規化後",color=G)
        for group in [a,b]:
            for bar in group:ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.07,fmt(bar.get_height()),ha="center",fontsize=11)
        ax.set_xticks(xs,[f"向量 {i+1}" for i in xs]);ax.set_ylim(0,max(norms.max(),1)*1.25);ax.set_ylabel("長度");ax.legend();clean(ax)
    elif number==9:
        fig,axs=plt.subplots(1,2,figsize=(10,5.4))
        fig.subplots_adjust(left=.07,right=.98,bottom=.28,top=.80,wspace=.27)
        for ax,prefix,subtitle in zip(axs,["independent_nonorthogonal","unit_nonorthogonal"],["原始的兩個方向","各自縮成單位長度"]):
            V=data[prefix+"_V"];lim=max(1,float(np.max(np.abs(V)))*1.35)
            for j in range(2):
                v=V[:,j];ax.quiver(0,0,*v,angles="xy",scale_units="xy",scale=1,color=COLORS[j],width=.012,label=f"v{j+1}={tup(v)}")
            ax.set(xlim=(min(0,float(V[0].min()))-.22*lim,max(0,float(V[0].max()))+.22*lim),ylim=(min(0,float(V[1].min()))-.22*lim,max(0,float(V[1].max()))+.22*lim),aspect="equal")
            ax.set_title(subtitle+f"\n內積 {fmt(val(data,prefix+'_pair_dots'))}；秩 {fmt(val(data,prefix+'_rank'))}")
            position=ax.get_position(original=True)
            handles,labels=ax.get_legend_handles_labels()
            fig.legend(handles,labels,loc="lower center",bbox_to_anchor=((position.x0+position.x1)/2,.02),frameon=False,fontsize=11)
            ax.set_xlabel("長度 "+tup(data[prefix+"_norms"]));clean(ax)
    elif number==10:
        fig,axs=plt.subplots(1,3,figsize=(12,5.2),layout="constrained")
        for ax,key,label in zip(axs,["V","Q","QTQ"],["四維的欄向量 V","各欄除以自己的長度 Q","QᵀQ"]):table(ax,data["hadamard_"+key],label,size=12)
    elif number==11:
        fig,axs=plt.subplots(1,3,figsize=(11.6,5.1),layout="constrained")
        for ax,key,label in zip(axs,["Q","QTQ","QQT"],["Q","QᵀQ","QQᵀ"]):
            M=data["partial_source_"+key];table(ax,M,f"{label}  ({M.shape[0]}×{M.shape[1]})",size=12)
    elif number==12:
        params=data["scan_parameters"];norms=data["scan_squared_norms"];ranks=data["scan_ranks"].ravel();height=max(4.8,.40*len(params)+1.8)
        fig,axs=plt.subplots(1,2,figsize=(10,height),gridspec_kw={"width_ratios":[2.7,1]},layout="constrained")
        table(axs[0],np.c_[params,norms],"參數與三個長度平方",rowlabels=[str(i+1) for i in range(len(params))],collabels=["a","b","c","||v₁||²","||v₂||²","||v₃||²"],size=10 if len(params)>8 else 12,bbox=[0,0,1,1])
        y=np.arange(len(params));axs[1].barh(y,ranks,color=[G if r==3 else O for r in ranks]);axs[1].set_ylim(len(params)-.5,-1.5)
        axs[1].set_yticks(y,[str(i+1) for i in y]);axs[1].set_xticks([0,1,2,3]);axs[1].set_xlim(0,3.6);axs[1].set_title("同列的秩")
        for yi,r in zip(y,ranks):axs[1].text(r+.08,yi,str(int(r)),va="center")
        clean(axs[1])
    else:raise ValueError("沒有這個圖號。")
    fig.suptitle(title,fontsize=17)
    return fig
def render(data,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);manifest=[]
    for number,(slug,title,caption,alt) in enumerate(META,1):
        fig=draw_one(number,data);path=out/(f"{number:02d}-"+slug+".webp")
        temp=out/(f"{number:02d}-"+slug+".png");fig.savefig(temp,dpi=125,bbox_inches="tight");plt.close(fig)
        with Image.open(temp) as im:im.convert("RGB").save(path,format="WEBP",quality=92);width,height=im.size
        temp.unlink();manifest.append({"index":number,"slug":slug,"title":title,"path":path.as_posix(),"caption":caption,"alt":alt,"width":width,"height":height,"kind":"computed"})
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--arrays",default="experiments/output/orthogonal-vectors-2016/main/arrays.npz");p.add_argument("--out",default="assets/figures/orthogonal-vectors-2016");a=p.parse_args()
    with np.load(a.arrays) as z:data={k:z[k] for k in z.files}
    result=render(data,a.out);print(json.dumps({"figures":len(result),"manifest":a.out+"/manifest.json"},ensure_ascii=False),flush=True)
