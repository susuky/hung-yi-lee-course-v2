"""Figures drawn from the saved calculations for the introductory lesson."""
from pathlib import Path
import argparse
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FuncFormatter

font_file=next((p for p in [Path("C:/Windows/Fonts/msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
if font_file:
    font=FontProperties(fname=str(font_file))
    plt.rcParams["font.family"]=[font.get_name(),"DejaVu Sans"]
plt.rcParams.update({"font.size":12,"axes.titlesize":14,"axes.labelsize":12,
                     "axes.unicode_minus":False,"mathtext.fontset":"stix",
                     "figure.facecolor":"#f8fafc","axes.facecolor":"white","savefig.facecolor":"#f8fafc"})
BLUE="#2369bd"; ORANGE="#d97816"; GREEN="#237c5e"; RED="#bb414d"; PURPLE="#7756a6"; GRAY="#596579"
COLORS=[BLUE,ORANGE,GREEN,RED,PURPLE]
KIND={"unique":"唯一解","infinite":"無窮多解","inconsistent":"無解"}

def a(p,key):
    return np.array(p["arrays"][key],dtype=float)
def v(p,key):
    return a(p,key).reshape(-1)
def nice(x):
    if abs(float(x))<1e-12:return "0"
    if abs(float(x)-round(float(x)))<1e-10:return str(round(float(x)))
    return f"{float(x):.4g}"
def exact_text(p,key):
    if key in p.get("exact",{}):
        return p["exact"][key]
    return [[nice(x) for x in row] for row in a(p,key)]
def finish(fig,title):
    fig.suptitle(title,fontsize=18,fontweight="bold",y=.985)
    fig.tight_layout(rect=(.01,.01,.99,.92),pad=1.4)
    return fig
def table(ax,p,key,title=None):
    values=exact_text(p,key)
    ax.axis("off")
    ax.set_title(title or key,pad=12)
    if not values or not values[0]:
        ax.text(.5,.5,"沒有自由方向",ha="center",va="center",color=GRAY)
        return
    rows=len(values);cols=len(values[0])
    tb=ax.table(cellText=values,loc="center",cellLoc="center",bbox=[.03,.02,.94,.83])
    tb.auto_set_font_size(False)
    tb.set_fontsize(max(7,min(15,100/max(rows,cols,6))))
    for (r,c),cell in tb.get_celld().items():
        cell.set_edgecolor("#dce3ed")
        cell.set_facecolor("#eef4fc" if (r+c)%2==0 else "white")
        cell.set_text_props(color="#182438")
def simple_table(ax,values,title):
    p={"arrays":{"x":np.asarray(values,dtype=float).tolist()},"exact":{}}
    table(ax,p,"x",title)
def grid(ax):
    ax.axhline(0,color="#b7c2cf",lw=.8);ax.axvline(0,color="#b7c2cf",lw=.8)
    ax.grid(alpha=.18);ax.set_axisbelow(True)
def arrow(ax,xy,color,label,origin=(0,0),offset=(5,6)):
    xy=np.asarray(xy,dtype=float);o=np.asarray(origin,dtype=float)
    if np.linalg.norm(xy)<1e-12:
        ax.scatter(*o,color=color,s=40)
        ax.annotate(label+" = 0",o,xytext=offset,textcoords="offset points",color=color)
    else:
        ax.annotate("",xy=o+xy,xytext=o,arrowprops={"arrowstyle":"->","lw":2.5,"color":color})
        ax.annotate(label,o+xy,xytext=offset,textcoords="offset points",color=color,fontsize=11)
def limits(ax,vectors):
    values=np.array(vectors,dtype=float)
    lo=np.minimum(values.min(axis=0),0);hi=np.maximum(values.max(axis=0),0)
    span=np.maximum(hi-lo,1)
    ax.set_xlim(lo[0]-.3*span[0],hi[0]+.35*span[0])
    ax.set_ylim(lo[1]-.3*span[1],hi[1]+.35*span[1])
    ax.set_aspect("equal",adjustable="box")

def equations(p):
    fig,axs=plt.subplots(1,3,figsize=(10.5,4))
    table(axs[0],p,"A","係數矩陣 A")
    table(axs[1],p,"particular" if "particular" in p["arrays"] else "rref","解 x" if "particular" in p["arrays"] else "增廣矩陣的 RREF")
    table(axs[2],p,"b","指定輸出 b")
    return finish(fig,"把三條式子放在同一個乘法裡")

def elimination(p):
    fig,axs=plt.subplots(2,3,figsize=(12,7))
    for k,ax in enumerate(axs.flat):
        table(ax,p,f"step_{k}",p["info"]["operations"][k])
    return finish(fig,"逐步消去：每次都連右邊一起算")

def columns(p):
    C=a(p,"contributions");y=v(p,"output")
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),gridspec_kw={"width_ratios":[1.25,1]})
    pos=np.arange(len(y));width=.75/(C.shape[1]+1)
    for j in range(C.shape[1]):
        axs[0].bar(pos+(j-C.shape[1]/2)*width,C[:,j],width,color=COLORS[j%5],label=f"第 {j+1} 欄 × {nice(v(p,'x')[j])}")
    axs[0].bar(pos+C.shape[1]/2*width,y,width,color="#263549",label="相加的結果")
    axs[0].set_xticks(pos,[f"輸出 {i+1}" for i in pos]);axs[0].axhline(0,color=GRAY,lw=.8)
    axs[0].legend(fontsize=10);axs[0].set_title("每個輸出都把各欄貢獻加起來")
    table(axs[1],p,"contributions","每一欄的加權貢獻")
    return finish(fig,f"{C.shape[1]} 個輸入，合成 {C.shape[0]} 個輸出")

def plot_lines(ax,A,b,span=(-1,4)):
    ts=np.linspace(*span,150)
    for i,row in enumerate(A):
        x,y=row
        label=f"方程式 {i+1}"
        if abs(y)>1e-12:
            ax.plot(ts,(b[i]-x*ts)/y,color=COLORS[i%5],label=label,lw=2)
        elif abs(x)>1e-12:
            ax.axvline(b[i]/x,color=COLORS[i%5],label=label,lw=2)
        else:
            ax.text(.04,.94-.10*i,f"第 {i+1} 式：0 = {nice(b[i])}",transform=ax.transAxes)
    ax.set_xlim(*span);ax.set_ylim(*span);ax.set_xlabel("x₁");ax.set_ylabel("x₂");grid(ax)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=10)

def solution_comparison(packets):
    fig,axs=plt.subplots(1,3,figsize=(12,4.4))
    for ax,p in zip(axs,packets):
        plot_lines(ax,a(p,"A"),v(p,"b"))
        ax.set_title(KIND[p["info"]["kind"]])
        if p["info"]["kind"]=="unique":
            x=v(p,"particular");ax.scatter(*x,color=RED,s=60,zorder=4)
        ax.text(.03,.03,f"rank A = {p['info']['rank']}\nrank [A|b] = {p['info']['augmented_rank']}",transform=ax.transAxes,fontsize=10,bbox={"facecolor":"white","alpha":.9,"edgecolor":"none"})
    return finish(fig,"相交、重疊、平行：三種解的樣子")

def system(p):
    fig,axs=plt.subplots(1,2,figsize=(10,4.3))
    if a(p,"A").shape[1]==2:
        plot_lines(axs[0],a(p,"A"),v(p,"b"),(-4,4))
        if "particular" in p["arrays"]:
            x=v(p,"particular");axs[0].scatter(*x,color=RED,s=50,zorder=4)
    else: table(axs[0],p,"augmented","增廣矩陣")
    table(axs[1],p,"rref","消去後的矩陣")
    return finish(fig,f"{KIND[p['info']['kind']]}：rank A = {p['info']['rank']}，rank [A|b] = {p['info']['augmented_rank']}")

def least_squares(p):
    fig,axs=plt.subplots(1,2,figsize=(11,4.7),gridspec_kw={"width_ratios":[1.5,1]})
    b,y,e=v(p,"b"),v(p,"fitted"),v(p,"residual");pos=np.arange(len(b))
    for offset,values,label,color in [(-.24,b,"指定 b",BLUE),(0,y,"能做到的 Ax",ORANGE),(.24,e,"剩下的 b − Ax",GREEN)]:
        axs[0].bar(pos+offset,values,.23,label=label,color=color)
    axs[0].set_xticks(pos,[str(i+1) for i in pos]);axs[0].set_xlabel("輸出項目")
    axs[0].axhline(0,color=GRAY,lw=.8);axs[0].legend(fontsize=10)
    axs[0].set_title(f"誤差平方和 = {nice(v(p,'squared_error')[0])}")
    table(axs[1],p,"normal_residual","每個欄向量與殘差的內積")
    return finish(fig,"指定輸出做不到時，找最近的一個")

def checks(p):
    fig,axs=plt.subplots(1,2,figsize=(12,4.7))
    names=["gain × x","x²","gain × x + bias"]
    for ax,key,title in zip(axs,["scaling","addition"],["倍數：T(ku)、kT(u)、兩者相減","相加：T(u+v)、T(u)+T(v)、兩者相減"]):
        vals=exact_text(p,key)
        tb=ax.table(cellText=vals,rowLabels=names,colLabels=["先合輸入","先算輸出","差值"],cellLoc="center",loc="center",bbox=[.24,.12,.73,.70])
        tb.auto_set_font_size(False);tb.set_fontsize(11)
        for (r,c),cell in tb.get_celld().items():
            cell.set_edgecolor("#dce3ed")
            if r==0:cell.set_facecolor("#e8eef8")
            elif c==2:cell.set_facecolor("#e5f2eb" if abs(a(p,key)[r-1,2])<1e-12 else "#f8e5e6")
        ax.axis("off");ax.set_title(title,fontsize=13)
    return finish(fig,"把兩條計算路徑並排，差值就看得見")

def superposition(p):
    A=a(p,"A");u=v(p,"u");vv=v(p,"v");z=v(p,"input")
    fig,axs=plt.subplots(1,2,figsize=(10.5,5))
    if A.shape==(2,2):
        ts=np.linspace(-4,4,100)
        for t in range(-3,4):
            X=np.array([ts,np.full_like(ts,t)]);Y=np.array([np.full_like(ts,t),ts])
            axs[0].plot(*X,color="#dce3ed",lw=.8);axs[0].plot(*Y,color="#dce3ed",lw=.8)
            axs[1].plot(*(A@X),color="#dce3ed",lw=.8);axs[1].plot(*(A@Y),color="#dce3ed",lw=.8)
        for vec,color,label in [(u,BLUE,"u"),(vv,ORANGE,"v"),(z,GREEN,"合成輸入")]:arrow(axs[0],vec,color,label)
        for key,color,label in [("Au",BLUE,"Au"),("Av",ORANGE,"Av"),("left",GREEN,"合成輸出")]:arrow(axs[1],v(p,key),color,label)
        limits(axs[0],[u,vv,z]);limits(axs[1],[v(p,k) for k in ["Au","Av","left"]])
        grid(axs[0]);grid(axs[1]);axs[0].set_title("輸入座標");axs[1].set_title("經過 A 的輸出座標")
    else:
        table(axs[0],p,"left","先合輸入再乘 A");table(axs[1],p,"right","先乘 A 再合輸出")
    return finish(fig,"保留線性組合：兩條路到同一個輸出")

def basis_recovery(p):
    fig,axs=plt.subplots(1,3,figsize=(11.5,4.2))
    for ax,key,title in zip(axs,["B","Y","A"],["拿來測試的基底 B","測到的輸出 Y","恢復 A = YB⁻¹"]):table(ax,p,key,title)
    return finish(fig,"基底換一組，也能找回同一台線性系統")

def nonlinear(p):
    fig,axs=plt.subplots(1,3,figsize=(10.8,4.2))
    table(axs[0],p,"basis_outputs","兩個單位輸入都量到這些")
    table(axs[1],p,"linear_prediction","由基底線性組合預測")
    table(axs[2],p,"actual","F(x,y) = (x,y,xy) 的實際輸出")
    return finish(fig,"交互項在單位輸入上消失，合起來卻出現")

def near_singular(p):
    A=a(p,"A");b=v(p,"b");bp=v(p,"perturbed_b");x=v(p,"truth");xp=v(p,"perturbed_solution")
    allv=np.r_[x,xp,0];span=(float(allv.min()-1),float(allv.max()+1))
    fig,axs=plt.subplots(1,2,figsize=(11,4.8))
    plot_lines(axs[0],A,b,span);axs[0].scatter(*x,color=RED,s=65,zorder=5);axs[0].set_title("原本的右邊")
    plot_lines(axs[1],A,bp,span);axs[1].scatter(*xp,color=RED,s=65,zorder=5);axs[1].set_title("只改一點右邊")
    return finish(fig,f"近乎平行：輸出變動 {nice(v(p,'noise')[-1])}，每個解分量變動 {nice(abs(v(p,'solution_change')[-1]))}")

def divider(p):
    x,y=v(p,"inputs"),v(p,"outputs");gain=v(p,"gain")[0]
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.5))
    lo=min(x.min(),0)-1;hi=max(x.max(),0)+1;ts=np.linspace(lo,hi,100)
    axs[0].plot(ts,gain*ts,color=BLUE,label=f"增益 = {nice(gain)}")
    axs[0].scatter(x,y,color=ORANGE,s=65,zorder=4)
    axs[0].set_xlabel("輸入電壓");axs[0].set_ylabel("負載電壓");grid(axs[0]);axs[0].legend()
    values=np.c_[x,y,v(p,"currents")]
    simple_table(axs[1],values,"輸入電壓／輸出電壓／電流")
    return finish(fig,"固定電阻：把輸入放大幾倍，輸出就放大幾倍")

def network(p):
    fig,axs=plt.subplots(1,2,figsize=(11,5),gridspec_kw={"width_ratios":[1.4,1]})
    ax=axs[0];ax.set_xlim(-.6,6.6);ax.set_ylim(-1.8,4.5);ax.axis("off")
    ax.plot([1,5],[3,3],color=GRAY,lw=2);ax.plot([1,1],[0,3],color=GRAY,lw=2);ax.plot([5,5],[0,3],color=GRAY,lw=2);ax.plot([0,6],[0,0],color=GRAY,lw=2)
    R=v(p,"resistors");vol=v(p,"voltages");cur=v(p,"branch_currents");inj=v(p,"injections")
    ax.text(3,3.3,f"R₁₂ = {nice(R[2])} Ω",ha="center",bbox={"facecolor":"white","edgecolor":"none"})
    ax.text(.8,1.5,f"R₁ = {nice(R[0])} Ω",ha="right",bbox={"facecolor":"white","edgecolor":"none"})
    ax.text(5.2,1.5,f"R₂ = {nice(R[1])} Ω",ha="left",bbox={"facecolor":"white","edgecolor":"none"})
    for j,x in enumerate([1,5]):
        ax.scatter(x,3,s=90,color=BLUE,zorder=3)
        ax.text(x,4.02,f"v{j+1} = {nice(vol[j])} V",ha="center",color=BLUE)
        ax.text(x,-.5,f"向地電流 {nice(cur[j])} A",ha="center",fontsize=11)
        ax.text(x,3.55,f"注入 {nice(inj[j])} A",ha="center",fontsize=10,color=GREEN)
    ax.text(3,2.48,f"1 → 2：{nice(cur[2])} A",ha="center",color=ORANGE,fontsize=11)
    ax.text(3,-1.2,"正負號依圖上的方向；地的電位設為 0。",ha="center",fontsize=10,color=GRAY)
    table(axs[1],p,"G","電導矩陣：Gv = i")
    return finish(fig,"每個節點流出的電流，加起來等於注入量")

def channel(p):
    fig,ax=plt.subplots(figsize=(10.5,4.5));keys=["message","received","noisy_received","recovered"]
    n=len(v(p,"message"));pos=np.arange(n);width=.19
    for j,key in enumerate(keys):ax.bar(pos+(j-1.5)*width,v(p,key),width,label=["送出","接收","接收＋雜訊","解碼"][j],color=COLORS[j])
    ax.set_xticks(pos,[f"分量 {i+1}" for i in pos]);ax.axhline(0,color=GRAY,lw=.8);ax.legend(ncol=4,fontsize=11)
    return finish(fig,"通道混合訊號，逆矩陣把它解回來")

def convolution(p):
    fig,axs=plt.subplots(1,3,figsize=(12,4.5),gridspec_kw={"width_ratios":[1,1.3,1]})
    for ax,key,title,color in [(axs[0],"x","輸入 x",BLUE),(axs[2],"output","完整輸出",GREEN)]:
        vals=v(p,key);pos=np.arange(len(vals))
        ax.stem(pos,vals,linefmt=color,markerfmt="o",basefmt="#b7c2cf")
        ax.set_xticks(pos);ax.set_xlabel("索引從 0 開始");ax.set_title(title);ax.grid(alpha=.2)
    table(axs[1],p,"H","把脈衝回應一欄欄移動")
    return finish(fig,f"零延伸的卷積：{p['info']['input_length']} + {p['info']['impulse_length']} − 1 = {p['info']['output_length']} 項")

def time_varying(p):
    fig,axs=plt.subplots(1,2,figsize=(11,4.6))
    t=v(p,"time")
    for ax,key,title,color in [(axs[0],"apply_after_delay","先延遲，再乘當下的索引 n",BLUE),(axs[1],"delay_after_apply","先乘索引 n，再延遲",ORANGE)]:
        vals=v(p,key);ax.stem(t,vals,linefmt=color,markerfmt="o",basefmt="#b7c2cf")
        ax.set_xticks(t);ax.set_title(title,fontsize=13);ax.set_xlabel("n");ax.grid(alpha=.2)
    vals=np.r_[v(p,"apply_after_delay"),v(p,"delay_after_apply"),0]
    span=max(float(np.ptp(vals)),1)
    for ax in axs:ax.set_ylim(vals.min()-.2*span,vals.max()+.25*span)
    return finish(fig,"線性模型 y[n] = n x[n]：比較延遲前後的計算順序")

def prediction(p):
    fig,axs=plt.subplots(1,2,figsize=(11,4.6),gridspec_kw={"width_ratios":[1.5,1]})
    x,y=v(p,"x"),v(p,"y");theta=v(p,"theta");nx=v(p,"new_x");pred=v(p,"prediction")
    lo=min(x.min(),nx.min());hi=max(x.max(),nx.max());span=max(hi-lo,1);ts=np.linspace(lo-.1*span,hi+.1*span,100)
    axs[0].plot(ts,theta[0]*ts+theta[1],color=BLUE,label=f"y = {nice(theta[0])}x + {nice(theta[1])}")
    axs[0].scatter(x,y,s=65,color=ORANGE,label="教學資料",zorder=3)
    axs[0].vlines(x,v(p,"fitted"),y,color=RED,linestyles="--",lw=2,label="殘差")
    axs[0].scatter(nx,pred,s=70,facecolors="none",edgecolors=GREEN,label="輸入新 x",zorder=4)
    axs[0].legend(fontsize=10);axs[0].set_xlabel("x");axs[0].set_ylabel("y");grid(axs[0])
    table(axs[1],p,"residual","各筆資料的殘差")
    return finish(fig,"把『猜一條直線』改寫成一次求解")

def filter_vectors(p):
    fig,axs=plt.subplots(1,2,figsize=(10.5,5))
    x,parallel,perp,out=[v(p,k) for k in ["x","parallel","perpendicular","output"]]
    arrow(axs[0],parallel,BLUE,"沿 u 的部分",offset=(5,22))
    arrow(axs[0],perp,ORANGE,"垂直分量",origin=parallel,offset=(5,-24))
    arrow(axs[0],x,GRAY,"輸入 x",offset=(5,8))
    arrow(axs[1],out,GREEN,"輸出 Ax")
    arrow(axs[1],x,GRAY,"原輸入",offset=(5,-24))
    limits(axs[0],[x,parallel,perp])
    limits(axs[1],[x,out])
    for ax in axs:grid(ax)
    axs[0].set_title("先拆成兩個方向");axs[1].set_title(f"兩方向增益 {nice(v(p,'gains')[0])}、{nice(v(p,'gains')[1])}")
    return finish(fig,"想保留什麼、改變什麼，直接放進矩陣")

def filter_twice(p):
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.4))
    pos=np.arange(2);width=.24
    for j,key in enumerate(["x","output","twice"]):
        axs[0].bar(pos+(j-1)*width,v(p,key),width,label=["輸入 x","一次 Ax","兩次 A²x"][j],color=COLORS[j])
    axs[0].set_xticks(pos,["第 1 分量","第 2 分量"]);axs[0].axhline(0,color=GRAY,lw=.8);axs[0].legend(fontsize=10)
    table(axs[1],p,"A","這次使用的矩陣 A")
    return finish(fig,"重複做一次，會不會再改變？")

def toy_svd(p):
    fig,axs=plt.subplots(1,3,figsize=(10.8,4))
    A=a(p,"A");rec=a(p,"reconstructed");res=a(p,"residual")
    lo=min(A.min(),rec.min());hi=max(A.max(),rec.max());lim=max(float(np.max(np.abs(res))),1e-12)
    for ax,vals,title,cmap,vmin,vmax in zip(axs,[A,rec,res],["原矩陣",f"保留 {p['info']['rank']} 項",f"殘差，平方和 {nice(v(p,'squared_error')[0])}"],
        ["Greys_r","Greys_r","RdBu_r"],[lo,lo,-lim],[hi,hi,lim]):
        ax.imshow(vals,cmap=cmap,vmin=vmin,vmax=vmax);ax.set_title(title,fontsize=13)
        ax.set_xticks(range(vals.shape[1]));ax.set_yticks(range(vals.shape[0]))
        if max(vals.shape)<=6:
            for (i,j),val in np.ndenumerate(vals):
                ax.text(j,i,nice(val),ha="center",va="center",fontsize=16,
                        color=(("white" if abs(val)>.5*lim else "black") if cmap=="RdBu_r" else ("black" if (val-lo)/max(hi-lo,1e-12)>.45 else "white")))
    return finish(fig,"從小矩陣看影像近似")

def image_reconstructions(p):
    ranks=p["info"]["ranks"];count=len(ranks)+1;cols=min(count,3);rows=math.ceil(count/cols)
    fig,axs=plt.subplots(rows,cols,figsize=(4*cols,4.1*rows),squeeze=False)
    items=[("A","原始數值圖")]+[(f"rank_{r}",f"保留 {r} 項") for r in ranks]
    errors=a(p,"errors");counts=a(p,"counts")
    for ax,(key,title) in zip(axs.flat,items):
        ax.imshow(a(p,key),cmap="gray",vmin=0,vmax=1,interpolation="nearest");ax.set_title(title);ax.set_xticks([]);ax.set_yticks([])
        if key!="A":
            r=int(key.split("_")[1])
            ax.set_xlabel(f"誤差² {nice(errors[r,1])}；數字數 {int(counts[r,2])}",fontsize=11)
    for ax in list(axs.flat)[count:]:ax.axis("off")
    fig=finish(fig,"同一張合成灰階圖，逐次加回更多方向")
    fig.subplots_adjust(hspace=.46)
    return fig

def spectrum(p):
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    s=v(p,"singular_values");errors=a(p,"errors");den=errors[0,1]
    axs[0].plot(np.arange(1,len(s)+1),s,"o-",color=BLUE,ms=4);axs[0].set_xlabel("第幾個奇異值");axs[0].set_ylabel("奇異值")
    relative=np.sqrt(np.maximum(errors[:,1],0)/den) if den>0 else np.zeros(len(errors))
    axs[1].plot(errors[:,0],relative,"o-",color=GREEN,ms=4);axs[1].set_xlabel("保留項數 r");axs[1].set_ylabel("相對 Frobenius 誤差")
    for ax in axs:ax.grid(alpha=.2);ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}"))
    return finish(fig,"保留更多項，尾端的誤差跟著減少")

def storage(p):
    counts=a(p,"counts");r=counts[:,0];original=counts[0,1]
    fig,ax=plt.subplots(figsize=(10.5,4.5));pos=np.arange(len(r))
    ax.bar(pos-.18,counts[:,2],.35,label="只數 U、V",color=BLUE)
    ax.bar(pos+.18,counts[:,3],.35,label="再數奇異值",color=ORANGE)
    ax.axhline(original,color=GREEN,lw=2,label=f"原矩陣：{int(original)} 個")
    ax.set_xticks(pos,[f"r = {int(x)}" for x in r]);ax.set_ylabel("要存的數字數")
    ax.set_ylim(0,max(original,counts[:,3].max(),1)*1.22);ax.legend(fontsize=10,ncol=3)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}"))
    return finish(fig,f"{p['info']['m']} × {p['info']['n']}：用同一種精度比較儲存量")

def tiny_storage(p):
    counts=a(p,"counts");orig=int(counts[0,1]);stored=int(counts[0,3]);r=int(counts[0,0])
    fig,ax=plt.subplots(figsize=(8,4.5))
    bars=ax.bar(["直接存矩陣",f"存 rank {r} 因子"],[orig,stored],color=[BLUE,ORANGE],width=.55)
    for bar,val in zip(bars,[orig,stored]):ax.text(bar.get_x()+bar.get_width()/2,val+.08*max(orig,stored,1),str(val),ha="center",fontsize=18)
    ax.set_ylim(0,1.45*max(orig,stored,1));ax.set_ylabel("數字數")
    return finish(fig,"小圖也要把因子的儲存成本算進去")

RENDERERS={"equations":equations,"elimination":elimination,"columns":columns,"system":system,"least_squares":least_squares,
           "checks":checks,"superposition":superposition,"basis_recovery":basis_recovery,"nonlinear":nonlinear,
           "near_singular":near_singular,"divider":divider,"network":network,"channel":channel,
           "convolution":convolution,"time_varying":time_varying,"prediction":prediction,"filter":filter_vectors,
           "filter_twice":filter_twice,"toy_svd":toy_svd,"image":image_reconstructions,"spectrum":spectrum,
           "storage":storage,"tiny_storage":tiny_storage}

PLAN=[
("01-equations","equations","equations"),
("02-elimination","elimination","elimination"),
("03-weighted-columns","columns","basis_original"),
("04-rectangular-basis","columns","rectangular"),
("05-solution-types","solution_comparison",["unique","infinite","inconsistent"]),
("06-least-squares","least_squares","least_squares"),
("07-linearity-checks","checks","model_checks"),
("08-sum-difference","superposition","sum_difference"),
("09-basis-recovery","basis_recovery","basis_recovery"),
("10-nonlinear-basis-probe","nonlinear","nonlinear_probe"),
("11-nearly-parallel","near_singular","near_singular"),
("12-voltage-divider","divider","divider"),
("13-resistor-network","network","resistor_network"),
("14-channel","channel","channel"),
("15-convolution","convolution","convolution"),
("16-time-varying","time_varying","time_varying"),
("17-prediction","prediction","prediction"),
("18-direction-filter","filter","filter"),
("19-filter-twice","filter_twice","filter"),
("20-four-pixel-image","toy_svd","toy_svd"),
("21-image-ranks","image","image"),
("22-image-spectrum-error","spectrum","image"),
("23-storage-counts","storage","storage"),
("24-small-image-storage","tiny_storage","tiny_storage"),
]
def render_document(document,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    c=document["cases"];records=[]
    for stem,renderer,key in PLAN:
        fig=solution_comparison([c[k] for k in key]) if renderer=="solution_comparison" else RENDERERS[renderer](c[key])
        path=out/(stem+".png");fig.savefig(path,dpi=150,bbox_inches="tight");plt.close(fig)
        from PIL import Image
        with Image.open(path) as im:width,height=im.size
        records.append({"id":stem,"path":path.as_posix(),"renderer":renderer,"case":key,"width":width,"height":height})
    (out/"figures.json").write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding="utf-8")
    return records

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",default="experiments/output/linear-algebra-introduction-2016/main/calculations.json")
    parser.add_argument("--out",default="assets/diagrams/linear-algebra-introduction-2016")
    args=parser.parse_args()
    doc=json.loads(Path(args.data).read_text(encoding="utf-8"))
    records=render_document(doc,args.out)
    print(json.dumps({"status":"completed","figures":len(records),"output":args.out},ensure_ascii=False))
