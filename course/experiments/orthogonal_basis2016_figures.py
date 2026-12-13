"""Plots for the saved orthogonal-basis calculations and editable Notebook experiments."""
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
plt.rcParams.update({"font.family":[FONT.get_name(),"DejaVu Sans"],"font.size":12,"axes.titlesize":14,
 "axes.labelsize":12,"mathtext.fontset":"stix","axes.unicode_minus":False,"figure.facecolor":"white","savefig.facecolor":"white"})
B="#2867b2";O="#d77019";G="#18765c";R="#b83842";P="#7750a0";GRAY="#66788b";COLORS=[B,O,G,P,R]
META=[
("coordinate-division","三個內積，分別除以三個長度平方","原課的 u=(3,2,1) 與三個方向做內積得到 10、4、8；除以 14、3、42，座標就是 5/7、4/3、4/21。","三方向的長度平方、內積和座標對照。"),
("coordinate-reconstruction","三個方向的分量加回原向量","每一欄是 cᵢvᵢ；同一列相加，依序恢復 u 的三個分量 3、2、1。","三個投影分量與其逐列總和。"),
("orthogonal-energy","換成正交單位座標，長度平方直接相加","三個正交分量的長度平方為 50/7、16/3、32/21，加總是 14。這也等於 3²+2²+1²。","原課向量的正交方向能量與總長度平方。"),
("partial-projection","保留兩個方向，第三個方向成為殘差","只保留前兩個方向，得到 w=(43,58,17)/21；剩下 z=(20,-16,4)/21，正好沿第三個正交方向。","三維平面、原向量、投影與垂直殘差。"),
("gram-reciprocal","對角上的數，取倒數後才是 D","CᵀC 的對角是長度平方；D=(CᵀC)⁻¹ 的對角是其倒數。原課前兩個方向給出 14、3 與 1/14、1/3。","兩方向 Gram 矩陣與逆矩陣。"),
("projection-three-products","Cᵀ、D、C 各做一件事","Cᵀu 算內積，D 把內積換成係數，C 再把係數組回空間中的向量。這裡使用原課的前兩個方向。","內積、係數與投影向量的三個欄矩陣。"),
("two-dimensional-gs","扣掉沿舊方向的部分","u₁=(1,1)、u₂=(1,0)。u₂ 沿 v₁ 的投影是 (1/2,1/2)，扣完剩下 v₂=(1/2,-1/2)。","二維 Gram–Schmidt 的原向量、投影和正交結果。"),
("four-dimensional-input","原課的三個四維向量","三欄都位於 x₂=x₄ 的空間。Gram 的非對角值 4、5、4 顯示，原始方向有互相重疊的分量。","四維輸入矩陣 U 與其 Gram 矩陣。"),
("second-residual","第二支向量：扣掉一份 v₁","u₂·v₁=4，||v₁||²=4，所以扣掉的係數是 1。四個分量逐項相減，得到 (1,0,-1,0)。","u₂、扣除的投影與 v₂ 的四個分量。"),
("third-residual","第三支向量：扣掉兩個正交方向","u₃ 在 v₁、v₂ 上的係數是 5/4、-1/2。u₃ 減去 5v₁/4，再加上 v₂/2，得到 (1,-1,1,-1)/4。","第三步輸入、總投影和殘差的逐分量計算。"),
("orthogonal-gram","三個非零方向，六個交叉內積都歸零","VᵀV=diag(4,2,1/4)。對角給出每支新向量的長度平方，其餘位置確認兩兩正交。","完成 Gram–Schmidt 後的向量與對角 Gram。"),
("prefix-spaces","做到第幾步，就保留前幾個方向的空間","原課三步的前綴秩依序是 1、2、3；每一步的投影 Pⱼ 都把原本前 j 個輸入原樣送回。","各步新增方向的長度平方與前綴空間的維度。"),
("normalized-basis","各自除以 2、√2、1/2","四維範例正規化後，Q 的三欄長度都為 1，且 QᵀQ=I₃。Q 有四列，三個方向張成其中的三維子空間。","四乘三正交單位矩陣 Q 與 QᵀQ。"),
("triangular-change","原始輸入，由新方向逐欄組回","U=VT，T 的對角是 1；第二欄用 v₁+v₂，第三欄用 5v₁/4-v₂/2+v₃。","上三角座標矩陣 T 與重建的 U。"),
("qr-factorization","正規化後，同一份運算成為 QR","Q 保存三個正交單位方向，R 保存原始三欄在這些方向上的座標。對角 2、√2、1/2 是每一步剩餘向量的長度。","R 的上三角數值與 QR 重建矩陣。"),
("four-dimensional-projector","x₂ 和 x₄ 換成共同平均","W={x:x₂=x₄} 的投影保留第 1、3 個分量，並把第 2、4 個分量換成平均。(I-P) 只留下兩者的差。","P 與 I-P 的完整四乘四矩陣。"),
("project-new-vector","把 (2,3,-1,5) 拆成兩部分","投影是 (2,4,-1,4)，殘差是 (0,-1,0,1)。第 2、4 個分量都調整 1，就回到 x₂=x₄ 的空間。","原向量、投影和殘差的四個分量。"),
("projection-energy","39 拆成 37 與 2","三個保留方向貢獻 81/4、9/2、49/4，加起來是 37；垂直殘差的長度平方是 2，合計原向量的 39。","正交方向與殘差的長度平方柱狀圖。"),
("dependent-input","第三個輸入已經由前兩個組成","把第三欄改成 u₁+2u₂=(5,3,1,3)，第三次扣完投影便得到零。空間維度停在 2。","相依輸入的殘差長度平方與前綴秩。"),
("zero-and-redundancy","零向量與重複方向都略過","輸入 (0,0)、(1,1)、(2,2)、(1,-1) 時，第一與第三步的殘差為零，第二與第四步各增加一個方向。","含零向量與冗餘向量的逐步殘差和維度。"),
("order-and-rescaling","基底會改，整個空間的投影保持相同","反轉輸入順序，或把三欄分別乘 2、-3、4，會改變 Q 的方向或正負號；三組 Q 都給出同一個 QQᵀ。","原順序、反轉順序與縮放輸入的正交單位基底。"),
("normalizing-is-not-gs","只除以長度，原本的夾角還在","把原始 U 的各欄單位化後，Gram 對角成為 1，非對角仍有非零值。Gram–Schmidt 先扣掉重疊分量，才得到右側單位矩陣。","原始欄各自單位化的 Gram 與 GS 後的 Gram。"),
("floating-errors","近乎重疊的方向，觀察兩種數值誤差","同一組輸入分別做 CGS、MGS 與 NumPy QR。左圖檢查 QᵀQ 與 I 的距離，右圖檢查 QR 是否重建輸入；各點由實際 float64 運算取得。","三種方法隨 ε 縮小的正交誤差與重建誤差。"),
("floating-gram","ε=10⁻⁸ 時，把 Gram 直接攤開","三個方法面對相同的近相依輸入。矩陣中的非對角值顯示不同方向留下多少數值耦合，對角則反映各欄長度。","CGS、MGS、QR 的三個 Gram 矩陣。")
]
def fmt(x):
    x=float(x)
    if x != 0 and abs(x) < 1e-6:return f"{x:.2e}"
    f=Fraction(x).limit_denominator(10000)
    return str(f) if abs(float(f)-x)<1e-10 and abs(f.numerator)<100000 else f"{x:.4g}"
def tup(x):return "("+", ".join(fmt(v) for v in np.asarray(x).ravel())+")"
def table(ax,M,title,cols=None,rows=None,size=13):
    M=np.atleast_2d(M);ax.axis("off");ax.set_title(title,pad=16)
    t=ax.table(cellText=[[fmt(x) for x in row] for row in M],rowLabels=rows,colLabels=cols,loc="center",cellLoc="center")
    t.auto_set_font_size(False);t.set_fontsize(size);t.scale(1,1.85)
    for (r,c),cell in t.get_celld().items():
        cell.set_edgecolor("#d6dee5")
        if cols and r==0:cell.set_facecolor("#eaf0f5")
    return t
def clean(ax):
    ax.spines[["top","right"]].set_visible(False);ax.grid(alpha=.16);ax.set_axisbelow(True)
def bars(ax,values,labels,title,colors=None):
    values=np.asarray(values).ravel();bb=ax.bar(range(len(values)),values,color=colors or B)
    lo=min(0,float(values.min()));hi=max(0,float(values.max()));span=max(hi-lo,1)
    ax.set_ylim(lo-.2*span,hi+.25*span);ax.set_xticks(range(len(values)),labels);ax.set_title(title);clean(ax)
    for b,v in zip(bb,values):ax.text(b.get_x()+b.get_width()/2,v+(.035*span if v>=0 else -.045*span),fmt(v),ha="center",va="bottom" if v>=0 else "top",fontsize=11)
def grouped(ax,series,names,title):
    n=len(np.asarray(series[0]).ravel());x=np.arange(n);width=.78/len(series)
    for j,(v,name) in enumerate(zip(series,names)):
        v=np.asarray(v).ravel();bb=ax.bar(x+(j-(len(series)-1)/2)*width,v,width,label=name,color=COLORS[j])
        for b,z in zip(bb,v):ax.text(b.get_x()+b.get_width()/2,z,fmt(z),ha="center",va="bottom" if z>=0 else "top",fontsize=9)
    lo=min(0,min(float(np.min(a)) for a in series));hi=max(0,max(float(np.max(a)) for a in series));span=max(hi-lo,1)
    ax.set_ylim(lo-.22*span,hi+.28*span);ax.set_xticks(x,[f"分量 {i+1}" for i in x]);ax.set_title(title);ax.legend(loc="upper left",ncol=len(series),fontsize=10);clean(ax)
def prefix_chart(data,prefix,title):
    n=len(data[prefix+"_candidate_squared_norms"]);fig,axs=plt.subplots(1,2,figsize=(10,4.6),layout="constrained")
    labels=[str(i+1) for i in range(n)]
    bars(axs[0],data[prefix+"_candidate_squared_norms"],labels,"新殘差的長度平方",[COLORS[i%len(COLORS)] for i in range(n)])
    bars(axs[1],data[prefix+"_prefix_ranks"],labels,"已保留的方向數",G)
    for ax in axs:ax.set_xlabel("處理第幾個輸入")
    fig.suptitle(title,fontsize=17);return fig
def draw_one(number,data):
    slug,title,caption,alt=META[number-1]
    a=lambda prefix,key:np.asarray(data[prefix+"_"+key],float)
    if number==1:
        fig,ax=plt.subplots(figsize=(9,4.3),layout="constrained");v=a("coordinate_source","gram")
        table(ax,np.c_[np.diag(v),a("coordinate_source","dots"),a("coordinate_source","c")],"u = "+tup(a("coordinate_source","x")),["||vᵢ||²","u · vᵢ","係數 cᵢ"],[f"方向 {i+1}" for i in range(v.shape[0])])
    elif number==2:
        fig,ax=plt.subplots(figsize=(9,4.8),layout="constrained");M=a("coordinate_source","components")
        table(ax,np.c_[M,M.sum(axis=1)],"同一列相加",cols=[f"c{i+1}v{i+1}" for i in range(M.shape[1])]+["合計 u"],rows=[f"分量 {i+1}" for i in range(M.shape[0])])
    elif number==3:
        fig,ax=plt.subplots(figsize=(8.4,4.6),layout="constrained");v=a("coordinate_source","energy_terms").ravel()
        bars(ax,np.r_[v,v.sum()],[f"方向 {i+1}" for i in range(len(v))]+["合計"],"各方向的長度平方",COLORS[:len(v)]+[GRAY])
    elif number==4:
        fig=plt.figure(figsize=(8,7.1));ax=fig.add_subplot(111,projection="3d");C=a("coordinate_partial","V");Q=a("coordinate_partial","Q")
        x=a("coordinate_partial","x").ravel();w=a("coordinate_partial","w").ravel();z=a("coordinate_partial","z").ravel()
        lim=max(1,float(np.max(np.abs(np.c_[x,w,z])))*1.3);s,t=np.meshgrid(np.linspace(-lim,lim,8),np.linspace(-lim,lim,8))
        plane=Q[:,0,None,None]*s+Q[:,1,None,None]*t
        ax.plot_surface(*plane,color="#9dbce0",alpha=.16,linewidth=0)
        for v,start,col in [(x,np.zeros(3),B),(w,np.zeros(3),G),(z,w,O)]:ax.quiver(*start,*v,color=col,linewidth=2.5,arrow_length_ratio=.1)
        ax.set(xlim=(-lim,lim),ylim=(-lim,lim),zlim=(-lim,lim),xlabel="x₁",ylabel="x₂",zlabel="x₃");ax.set_box_aspect((1,1,1));ax.view_init(22,125)
        for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:axis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        fig.legend(handles=[Line2D([0],[0],color=c,lw=3,label=lab+" = "+tup(v)) for c,lab,v in [(B,"u",x),(G,"w",w),(O,"z",z)]],loc="lower center",ncol=1,frameon=False,fontsize=11)
        fig.subplots_adjust(bottom=.23,top=.9);fig.suptitle(title,fontsize=17);return fig
    elif number==5:
        fig,axs=plt.subplots(1,2,figsize=(8.7,4.5),layout="constrained")
        table(axs[0],a("coordinate_partial","gram"),"CᵀC");table(axs[1],a("coordinate_partial","D"),"D = (CᵀC)⁻¹")
    elif number==6:
        fig,axs=plt.subplots(1,3,figsize=(10,4.5),layout="constrained")
        for ax,key,label in zip(axs,["dots","c","w"],["Cᵀu：內積","DCᵀu：係數","CDCᵀu：投影"]):table(ax,a("coordinate_partial",key),label,size=14)
    elif number==7:
        fig,axs=plt.subplots(1,3,figsize=(11.5,5.5));fig.subplots_adjust(top=.80,bottom=.28,wspace=.28);U=a("plane2","U");V=a("plane2","V");w=a("plane2","step2_removed").ravel()
        panels=[[(U[:,0],"u₁",B),(U[:,1],"u₂",O)],[(U[:,1],"u₂",O),(w,"投影 w",P),(V[:,1],"殘差 v₂",G)],[(V[:,0],"v₁",B),(V[:,1],"v₂",G)]]
        lim=max(1,float(np.max(np.abs(U)))*1.35)
        for ax,panel,lab in zip(axs,panels,["原始方向","第二步的分解","得到正交方向"]):
            for v,name,c in panel:ax.quiver(0,0,*v,angles="xy",scale_units="xy",scale=1,color=c,width=.013,label=name+"="+tup(v))
            ax.set(xlim=(-lim,lim),ylim=(-lim,lim),aspect="equal");ax.set_title(lab);clean(ax);ax.legend(loc="lower center",bbox_to_anchor=(.5,-.39),frameon=False,fontsize=10)
    elif number in [8,11,13,14,15,16,22]:
        specs={8:[("source4","U","原始 U"),("source4","input_gram","UᵀU")],
          11:[("source4","V","正交方向 V"),("source4","gram","VᵀV")],
          13:[("source4","Q","Q（正規化後）"),("source4","QTQ","QᵀQ")],
          14:[("source4","T","T"),("source4","VT","VT = U")],
          15:[("source4","R","R"),("source4","QR","QR = U")]}
        fig,axs=plt.subplots(1,2,figsize=(10.3,5.2),layout="constrained")
        if number==16:
            Pm=a("source4","P");table(axs[0],Pm,"P");table(axs[1],np.eye(Pm.shape[0])-Pm,"I - P")
        elif number==22:
            U=a("source4","U");N=U/np.linalg.norm(U,axis=0,keepdims=True)
            table(axs[0],N.T@N,"原始各欄只除以長度",size=12);table(axs[1],a("source4","QTQ"),"Gram–Schmidt 再正規化")
        else:
            for ax,(pre,key,lab) in zip(axs,specs[number]):table(ax,a(pre,key),lab,size=12)
    elif number==9:
        fig,ax=plt.subplots(figsize=(9.5,4.7),layout="constrained")
        grouped(ax,[a("source4","step2_input"),a("source4","step2_removed"),a("source4","step2_residual")],["u₂","扣掉的投影","v₂"],"u₂ = 投影 + v₂")
    elif number==10:
        fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
        table(ax,np.c_[a("source4","step3_input"),a("source4","step3_removed"),a("source4","step3_residual")],"逐個分量相減",cols=["u₃","扣掉的總投影","v₃"],rows=[f"分量 {i+1}" for i in range(a("source4","U").shape[0])])
    elif number in [12,19,20]:return prefix_chart(data,{12:"source4",19:"dependent4",20:"zero_first"}[number],title)
    elif number==17:
        fig,ax=plt.subplots(figsize=(9.5,4.8),layout="constrained")
        grouped(ax,[a("source4","x"),a("source4","w"),a("source4","z")],["x","投影 w","殘差 z"],"x = w + z")
    elif number==18:
        fig,ax=plt.subplots(figsize=(9,4.7),layout="constrained");v=a("source4","energy_terms").ravel();r=float(a("source4","residual_squared_norm").ravel()[0])
        bars(ax,np.r_[v,r,v.sum()+r],[f"方向 {i+1}" for i in range(len(v))]+["垂直殘差","總和"],"長度平方的分解",[COLORS[i%len(COLORS)] for i in range(len(v))]+[GRAY,R])
    elif number==21:
        fig,axs=plt.subplots(1,3,figsize=(12,5.3),layout="constrained");base=a("source4","P")
        for ax,pre,lab in zip(axs,["source4","reordered4","rescaled4"],["原順序","反轉順序","各欄縮放"]):
            table(ax,a(pre,"Q"),lab,size=11);err=np.linalg.norm(a(pre,"P")-base);ax.text(.5,.02,f"與原投影之差：{err:.1g}",transform=ax.transAxes,ha="center")
    elif number==23:
        fig,axs=plt.subplots(1,2,figsize=(11,5.1),layout="constrained");S=a("stability","summary")
        for method,lab,c,marker in [(0,"CGS",B,"o"),(1,"MGS",O,"s"),(2,"NumPy QR",G,"^")]:
            rows=S[S[:,1]==method]
            for ax,col in zip(axs,[3,4]):
                y=rows[:,col];positive=y>0
                ax.semilogy(rows[positive,0],y[positive],marker=marker,label=lab,color=c)
                if np.any(~positive):ax.scatter(rows[~positive,0],np.full(sum(~positive),1e-18),marker=marker,color=c);ax.text(rows[~positive,0][0],1.3e-18,"0",color=c,fontsize=10)
        for ax,lab in zip(axs,["正交誤差 ||QᵀQ-I||F","相對重建誤差 ||QR-A||F / ||A||F"]):
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value,pos:f"{value:.0e}"));ax.set_title(lab);ax.set_xlabel("p（ε = 10⁻ᵖ）");ax.set_xticks(sorted(set(S[:,0])));clean(ax);ax.legend()
    elif number==24:
        fig,axs=plt.subplots(1,3,figsize=(11.7,4.7),layout="constrained")
        for ax,method,lab in zip(axs,["cgs","mgs","qr"],["CGS","MGS","NumPy QR"]):table(ax,a("stability",f"p8_{method}_gram"),lab,size=12)
    else:raise ValueError("沒有這個圖號。")
    fig.suptitle(title,fontsize=17);return fig
def render(data,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);manifest=[]
    for i,(slug,title,caption,alt) in enumerate(META,1):
        fig=draw_one(i,data);path=out/(f"{i:02}-"+slug+".webp");temp=path.with_suffix(".png")
        fig.savefig(temp,dpi=125,bbox_inches="tight");plt.close(fig)
        with Image.open(temp) as im:im.convert("RGB").save(path,format="WEBP",quality=92);w,h=im.size
        temp.unlink();manifest.append({"index":i,"slug":slug,"title":title,"path":path.as_posix(),"caption":caption,"alt":alt,"width":w,"height":h,"kind":"computed"})
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--arrays",default="experiments/output/orthogonal-basis-2016/main/arrays.npz");p.add_argument("--out",default="assets/figures/orthogonal-basis-2016");a=p.parse_args()
    with np.load(a.arrays) as z:data={k:z[k] for k in z.files}
    result=render(data,a.out);print(json.dumps({"figures":len(result),"manifest":a.out+"/manifest.json"},ensure_ascii=False),flush=True)
