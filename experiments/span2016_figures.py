"""Figures computed exclusively from the saved span2016 arrays."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
font_manager.fontManager.addfont("C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],"font.size":12,
 "axes.titlesize":15,"axes.labelsize":12,"axes.unicode_minus":False,
 "figure.facecolor":"white","axes.spines.top":False,"axes.spines.right":False,
 "legend.frameon":False,"savefig.facecolor":"white"})
BLUE="#2563eb";GREEN="#0f766e";RED="#be123c";ORANGE="#d97706";GRAY="#94a3b8"
def axes2(ax,lim=7,xlabel="第一分量",ylabel="第二分量"):
    ax.axhline(0,color="#64748b",lw=.7);ax.axvline(0,color="#64748b",lw=.7)
    ax.set(xlim=(-lim,lim),ylim=(-lim,lim),xlabel=xlabel,ylabel=ylabel);ax.set_aspect("equal");ax.grid(alpha=.15)
def arrow(ax,v,color,label=None,start=(0,0),ls="-"):
    start=np.asarray(start);v=np.asarray(v);end=start+v
    ax.annotate("",xy=end,xytext=start,arrowprops={"arrowstyle":"->","color":color,"lw":2.3,"linestyle":ls})
    if label:ax.text(end[0]+.12,end[1]+.12,label,color=color,fontsize=11)
def draw(seed_out="experiments/output/span-linear-combinations-2016",figure_out="assets/diagrams/span-linear-combinations-2016"):
    d=np.load(ROOT/seed_out/"arrays.npz") if isinstance(seed_out,Path) else np.load(ROOT/Path(seed_out)/"arrays.npz")
    r=json.loads((ROOT/Path(seed_out)/"results.json").read_text(encoding="utf-8"))
    out=ROOT/figure_out;out.mkdir(parents=True,exist_ok=True);manifest=[]
    def save(name,fig):
        fig.canvas.draw()
        p=out/(name+".png");fig.savefig(p,dpi=150,bbox_inches="tight",pad_inches=.20);plt.close(fig)
        im=Image.open(p);manifest.append({"path":p.relative_to(ROOT).as_posix(),"width":im.width,"height":im.height})
    # 01: an affine line of solutions in R3, and a single output in R2.
    f=plt.figure(figsize=(11,5.2));a=f.add_subplot(121,projection="3d")
    xx=d["solution_points"];a.plot(*xx.T,color=BLUE,lw=2)
    for p,label in [(d["solution_particular"],"(2,5,1)"),(np.array([-4,3,7]),"(-4,3,7)")]:
        a.scatter(*p,color=RED,s=40);a.text(*p,label,fontsize=10)
    a.set(xlabel="x₁",ylabel="x₂",zlabel="x₃",title="係數空間：一整條解的直線")
    a.view_init(elev=22,azim=-55)
    b=f.add_subplot(122);axes2(b,12,"b₁","b₂");b.scatter([-10],[3],s=100,color=GREEN)
    b.text(-9.5,3.4,"共同輸出 (-10,3)",color=GREEN)
    b.set_title("輸出空間：81 組係數都到同一點")
    f.tight_layout();save("01-solution-line",f)
    # 02: the slide 4 row interpretation.
    f,axs=plt.subplots(1,3,figsize=(12,4.1));xx=np.linspace(-2,6,200)
    for ax,(title,y1,y2) in zip(axs,[("唯一解",(10-3*xx),xx/3),
        ("無限多解",(10-3*xx),(10-3*xx)),("無解",(10-3*xx),-3*xx)]):
        ax.plot(xx,y1,color=BLUE,label="第 1 條")
        ax.plot(xx,y2,color=ORANGE,ls="--",label="第 2 條")
        ax.set(xlim=(-1,6),ylim=(-7,12),xlabel="x₁",ylabel="x₂",title=title);ax.grid(alpha=.2)
        if title=="唯一解":ax.scatter([3],[1],color=RED,s=45,zorder=4);ax.annotate("(3,1)",(3,1),xytext=(3.3,2))
    axs[0].legend(loc="upper right");f.tight_layout();save("02-three-row-cases",f)
    # 03: actual classroom linear combination (-3,4,1).
    f,axs=plt.subplots(1,2,figsize=(10,4.8))
    us=np.array([[1,1],[1,3],[1,-1]]);cs=np.array([-3,4,1]);colors=[BLUE,ORANGE,GREEN]
    for u,c,color,i in zip(us,cs,colors,range(1,4)):arrow(axs[0],u,color,f"u{i}=({int(u[0])},{int(u[1])})")
    axes2(axs[0],4);axs[0].set_title("原始的三個向量")
    start=np.zeros(2)
    for u,c,color,i in zip(us,cs,colors,range(1,4)):
        v=c*u;arrow(axs[1],v,color,None,start)
        midpoint=start+v*.5
        offset=[(-3.6,-.2),(-2.0,.1),(.2,.5)][i-1]
        axs[1].text(midpoint[0]+offset[0],midpoint[1]+offset[1],f"{c}u{i}",color=color,fontsize=11)
        start+=v
    arrow(axs[1],start,RED)
    axs[1].annotate("結果 (2,8)",xy=start,xytext=(4.2,8.5),color=RED,fontsize=11,arrowprops={"arrowstyle":"-","color":RED})
    axes2(axs[1],11);axs[1].set_title("逐項加權，再頭尾相接")
    f.tight_layout();save("03-linear-combination",f)
    # 04: RGB order is explicit, with values outside the color cells.
    f,axs=plt.subplots(1,2,figsize=(10,4.8))
    axs[0].imshow(d["rgb_2x2"]);axs[0].set(xticks=[0,1],yticks=[0,1],xlabel="column",ylabel="row",title="2×2 圖片，每格三個數")
    rows=[["(0,0)","101, 3, 96"],["(0,1)","3, 100, 9"],["(1,0)","230, 120, 20"],["(1,1)","40, 80, 160"]]
    axs[1].axis("off");tab=axs[1].table(cellText=rows,colLabels=["位置","R, G, B"],loc="center",cellLoc="center",colWidths=[.3,.6]);tab.auto_set_font_size(False);tab.set_fontsize(13);tab.scale(1,2)
    axs[1].set_title("先逐列讀像素，再依 R→G→B 展平")
    f.tight_layout();save("04-rgb-order",f)
    # 05: float, clipping and uint8 addition give different stored numbers.
    f,ax=plt.subplots(figsize=(8.5,4.6));labels=["R","G","B"];x=np.arange(3)
    pix=r["one_pixel"]
    for j,(key,label,color) in enumerate([("float_sum","float 加總",BLUE),("clipped","clip 後",GREEN),("uint8_sum","uint8 直接相加",ORANGE)]):
        y=pix[key];bb=ax.bar(x+(j-1)*.25,y,width=.23,color=color,label=label);ax.bar_label(bb,fontsize=11,padding=3)
    ax.set(xticks=x,xticklabels=labels,ylabel="通道值",ylim=(0,355),title="紅色通道：310、255、54 是三個不同結果")
    ax.legend(loc="upper right");f.tight_layout();save("05-pixel-dtypes",f)
    # 06 source arrays; these are our mathematical patterns, not cropped lecture pixels.
    f,axs=plt.subplots(1,3,figsize=(10.5,3.9))
    for j,(ax,title) in enumerate(zip(axs,["u₁：漸層","u₂：160 個亮點","u₃：斜線"])):
        ax.imshow(d["image_sources"][...,j]);ax.set_title(title);ax.set(xticks=[],yticks=[])
    f.suptitle("本篇自編 64×64 RGB 陣列");f.tight_layout();save("06-image-sources",f)
    # 07 five actual coefficient settings.
    f,axs=plt.subplots(2,3,figsize=(10.7,7.4));axs=axs.ravel()
    for k,ax in enumerate(axs[:5]):
        c=d["image_coefficients"][k];rec=r["image_combinations"][k]
        ax.imshow(d["image_display"][k]/255)
        ax.set_title(f"({c[0]:g}, {c[1]:g}, {c[2]:g})\n改變 {rec['changed_pixels']}/4096 個像素",fontsize=12);ax.set(xticks=[],yticks=[])
    axs[5].axis("off");axs[5].text(0,.75,"每個係數乘一整張圖\n先用 float 計算\n顯示時 clip 到 [0,255]",fontsize=15,linespacing=1.8)
    f.tight_layout();save("07-image-combinations",f)
    # 08 distinguish pixels from channels and show the sign of clipping.
    f,ax=plt.subplots(figsize=(9,4.7));x=np.arange(5);p=r["image_combinations"]
    neg=np.array([q["negative_channels"] for q in p]);high=np.array([q["above255_channels"] for q in p])
    ax.bar(x,neg,color=BLUE,label="小於 0 的通道");ax.bar(x,high,bottom=neg,color=ORANGE,label="大於 255 的通道")
    for i,n in enumerate(neg+high):ax.text(i,n+130,str(n),ha="center",fontsize=11)
    ax.set(xticks=x,xticklabels=["1,.5,0","1,1,0","1,.5,1",".5,.5,0","-1,1,0"],
           xlabel="三個係數",ylabel="通道個數（每張共 12,288）",ylim=(0,13300),title="哪些數值在顯示時被截到邊界？")
    ax.legend(loc="upper left");f.tight_layout();save("08-clipped-channel-counts",f)
    # 09 original example 1: row lines and output span, with explicit residual.
    f,axs=plt.subplots(1,2,figsize=(10.8,4.8));tt=np.linspace(-5,5,250)
    axs[0].plot(tt,(3-3*tt)/6,color=BLUE,label="3x₁+6x₂=3")
    axs[0].plot(tt,(4-2*tt)/4,color=ORANGE,label="2x₁+4x₂=4")
    axs[0].set(xlabel="x₁",ylabel="x₂",xlim=(-4,4),ylim=(-2,4),title="橫列：兩條平行線");axs[0].legend();axs[0].grid(alpha=.2)
    ax=axs[1];axes2(ax,7,"b₁","b₂");ax.plot(3*tt,2*tt,color=GRAY,ls="--")
    arrow(ax,[3,2],BLUE,None);ax.text(2.3,1.0,"a₁",color=BLUE,fontsize=11);arrow(ax,[6,4],ORANGE,"a₂")
    arrow(ax,[3,4],GREEN,"b=(3,4)")
    fit=d["case1_fitted"];b=d["case1_b"]
    ax.plot([fit[0],b[0]],[fit[1],b[1]],color=RED,lw=2)
    ax.scatter(*fit,color=RED,s=30);ax.set_title("直欄：b 離開可達直線")
    f.tight_layout();save("09-inconsistent-geometry",f)
    # 10 original example 2, negative coefficients make the fourth quadrant accessible.
    f,axs=plt.subplots(1,2,figsize=(10,4.7))
    for ax in axs:axes2(ax,7,"b₁","b₂")
    arrow(axs[0],[2,3],BLUE,"a₁");arrow(axs[0],[3,1],ORANGE,"a₂");arrow(axs[0],[4,-1],GREEN,"b")
    axs[0].set_title("兩欄都在第一象限")
    arrow(axs[1],[-2,-3],BLUE,None);axs[1].text(-2.4,-1.5,"-a₁",color=BLUE,fontsize=11);arrow(axs[1],[6,2],ORANGE,None,[-2,-3]);axs[1].text(1,-2.6,"2a₂",color=ORANGE,fontsize=11);arrow(axs[1],[4,-1],GREEN,None);axs[1].annotate("b=(4,-1)",xy=(4,-1),xytext=(3.2,.3),color=GREEN,fontsize=11,arrowprops={"arrowstyle":"-","color":GREEN})
    axs[1].set_title("係數 (-1,2) 組出第四象限的 b")
    f.tight_layout();save("10-negative-coefficients",f)
    # 11 all solutions form a coefficient line, while the output stays fixed.
    f,axs=plt.subplots(1,2,figsize=(10.2,4.7));t=np.linspace(-2,2,101)
    axs[0].plot(-2-3*t,t,color=BLUE);axs[0].scatter([-2,-5,1],[0,1,-1],color=RED)
    axs[0].set(xlabel="x₁",ylabel="x₂",title="係數空間：x₁=-2-3t，x₂=t");axs[0].grid(alpha=.2)
    axes2(axs[1],7,"b₁","b₂");axs[1].plot(2*t,t,color=GRAY,ls="--")
    arrow(axs[1],[2,1],BLUE,None);axs[1].text(1.5,1.8,"a₁",color=BLUE);arrow(axs[1],[6,3],ORANGE,"a₂");arrow(axs[1],[-4,-2],GREEN,None);axs[1].text(-5.5,-3.2,"共同輸出 b",color=GREEN)
    axs[1].set_title("輸出空間：都到 (-4,-2)")
    f.tight_layout();save("11-many-coefficients",f)
    # 12 integer target scans (exact classification).
    f,axs=plt.subplots(1,3,figsize=(12.5,4.5));target=d["targets"];cmap=ListedColormap(["#cbd5e1",BLUE,GREEN])
    for i,ax in enumerate(axs,1):
        st=d[f"case{i}_status"];ax.scatter(*target.T,c=st,cmap=cmap,vmin=0,vmax=2,s=45,edgecolors="white",lw=.4)
        ax.set(xticks=[-5,0,5],yticks=[-5,0,5],xlabel="b₁",ylabel="b₂",title=f"例 {i}：{int((st>0).sum())}/121 個目標有解");ax.set_aspect("equal")
    from matplotlib.lines import Line2D
    f.legend(handles=[Line2D([],[],marker="o",ls="",color=c,label=l) for c,l in zip(cmap.colors,["無解","唯一解","無限多解"])],
             loc="lower center",ncol=3,bbox_to_anchor=(.5,-.01))
    f.tight_layout(rect=(0,.08,1,1));save("12-target-grid",f)
    # 13 finite integer samples for S0..S4.
    f,axs=plt.subplots(2,3,figsize=(11.4,7.8));axs=axs.ravel()
    for k,ax in enumerate(axs[:5]):
        pts=d[f"S{k}_unique_samples"];ax.scatter(*pts.T,color=BLUE,s=16)
        axes2(ax,15);rec=r["span_sets"][k]
        ax.set_title(f"S{k}：{rec['members']} 個生成向量\n有限係數格點得到 {len(pts)} 個不同輸出",fontsize=12)
    axs[5].axis("off");axs[5].text(.05,.7,"這張圖只取整數係數\n-2、-1、0、1、2\n\n完整 span 讓每個係數\n取遍所有實數。",fontsize=15,linespacing=1.6)
    f.tight_layout();save("13-span-set-samples",f)
    # 14 different coefficient vectors give the same target.
    f,axs=plt.subplots(1,2,figsize=(10,4.7))
    for ax,key,title in [(axs[0],"S3_same_target_coefficients","S₃ 的兩組係數"),(axs[1],"S4_same_target_coefficients","S₄ 的兩組係數")]:
        cs=d[key];x=np.arange(cs.shape[1])
        for j,col in enumerate([BLUE,ORANGE]):
            bars=ax.bar(x+(j-.5)*.32,cs[j],width=.3,color=col,label=f"組合 {j+1}");ax.bar_label(bars,padding=3)
        ax.set(xticks=x,xticklabels=[f"c{k+1}" for k in x],ylabel="係數",title=title+" → (5,1)",ylim=(-.5,9.5));ax.legend()
    f.tight_layout();save("14-redundant-coefficients",f)
    # 15 the instructor's coplanar counterexample, two camera angles.
    f=plt.figure(figsize=(11.5,5.2));u=d["coplanar_A"];g=np.linspace(-2,7,9);xx,yy=np.meshgrid(g,g)
    for j,azim in enumerate([-55,30],1):
        ax=f.add_subplot(1,2,j,projection="3d");ax.plot_surface(xx,yy,np.zeros_like(xx),color="#93c5fd",alpha=.18,linewidth=0)
        for k,col in enumerate([BLUE,ORANGE,GREEN]):
            ax.quiver(0,0,0,*u[:,k],color=col,arrow_length_ratio=.12,lw=2);ax.text(*(u[:,k]+np.array([.05,.05,.08])),["u","v","w"][k],color=col)
        ax.quiver(0,0,0,0,0,1,color=RED,lw=2);ax.text(.1,.1,1.1,"b=(0,0,1)",color=RED)
        ax.set(xlabel="x",ylabel="y",zlabel="z",zlim=(-.5,2.5),title="三個向量都留在 z=0")
        ax.view_init(elev=22,azim=azim)
    f.tight_layout();save("15-coplanar-counterexample",f)
    # 16 a small third-coordinate changes existence, and the exact coefficient scale.
    f,axs=plt.subplots(1,2,figsize=(10.5,4.7));e=d["tilt_eps"];cs=d["tilt_x"]
    for j,(name,col) in enumerate([("|c₁|",BLUE),("|c₂|",ORANGE),("|c₃|",GREEN)]):
        axs[0].loglog(e,np.abs(cs[:,j]),"o-",color=col,label=name)
    axs[0].set(xlabel="第三欄的第三分量 ε",ylabel="係數絕對值",title="組出 (0,0,1) 所需係數");axs[0].legend()
    axs[1].loglog(e,np.linalg.norm(cs,axis=1),"o-",color=RED)
    axs[1].set(xlabel="ε",ylabel="係數向量長度",title="長度 = √(47/2) / |ε|")
    for ax in axs:
        ax.set_xticks(e,labels=[f"{v:g}" for v in e]);ax.invert_xaxis();ax.grid(alpha=.2,which="major")
    f.tight_layout();save("16-tilted-span",f)
    # 17 bounded coefficients sample different segments from the same full line.
    f,axs=plt.subplots(1,2,figsize=(10,4.5))
    for ax,key,title,lim in [(axs[0],"budget_unit","u=(1,-1)，係數 [-1,1]",1.2),(axs[1],"budget_scaled","100u，係數 [-1,1]",120)]:
        p=d[key];ax.plot(*p.T,color=BLUE,lw=3);axes2(ax,lim);ax.scatter(*p[[0,-1]].T,color=ORANGE,s=50);ax.set_title(title,fontsize=13)
    f.tight_layout();save("17-coefficient-budgets",f)
    # 18 line and plane in R3, the actual slide 27 examples.
    f=plt.figure(figsize=(11,4.9))
    for j in [1,2]:
        ax=f.add_subplot(1,2,j,projection="3d");ax.set(xlim=(-2,2),ylim=(-2,2),zlim=(-2,2),xlabel="x",ylabel="y",zlabel="z")
        if j==1:ax.plot([0,0],[0,0],[-2,2],color=RED,lw=3);ax.set_title("Span{e₃}：z 軸")
        else:
            xx,yy=np.meshgrid(np.linspace(-2,2,9),np.linspace(-2,2,9));ax.plot_surface(xx,yy,0*xx,color="#fb7185",alpha=.5);ax.set_title("Span{e₁,e₂}：xy 平面")
        ax.view_init(elev=22,azim=-55)
    f.tight_layout();save("18-axis-and-plane",f)
    # 19 exact three-pixel certificate for a clipped vector outside a span.
    f,axs=plt.subplots(1,2,figsize=(10.4,4.8));xx=np.arange(3)
    for j,(key,name,col) in enumerate([("clip_raw","原始加權",BLUE),("clip_display","顯示值",ORANGE),("clip_fitted","最近的 span 向量",GREEN)]):
        yy=d[key];bars=axs[0].bar(xx+(j-1)*.25,yy,width=.23,color=col,label=name);axs[0].bar_label(bars,fmt="%.1f",fontsize=9,padding=3)
    axs[0].set(xticks=xx,xticklabels=["像素1","像素2","像素3"],ylabel="灰階值",ylim=(0,455),title="2u₁+u₂ 從 (400,300,200) 截到顯示範圍");axs[0].legend(fontsize=10)
    axs[1].axis("off");axs[1].text(.02,.83,"原本每個組合都滿足\nz₁ − 2z₂ + z₃ = 0\n\nclip 後：\n255 − 2×255 + 200 = -55\n\n目標已離開原來的平面",fontsize=16,linespacing=1.5)
    f.tight_layout();save("19-clipping-leaves-span",f)
    # 20 least-squares reconstruction of the three-image clipped example.
    f,axs=plt.subplots(1,3,figsize=(11.6,4.5));k=2
    axs[0].imshow(d["image_display"][k]/255);axs[0].set_title("已 clip 的目標")
    axs[1].imshow(np.clip(d["image_clipped_fit"][k],0,255)/255);axs[1].set_title("用同三欄重新擬合\n此格顯示時也做 clip",fontsize=12)
    er=np.max(np.abs(d["image_clipped_residual"][k]),axis=2)
    im=axs[2].imshow(er,cmap="magma",vmin=0,vmax=float(er.max()));axs[2].set_title("每像素最大通道殘差\n計算採未 clip 的擬合值",fontsize=12)
    f.colorbar(im,ax=axs[2],shrink=.85,label="通道值差的絕對值")
    for ax in axs:ax.set(xticks=[],yticks=[])
    f.tight_layout();save("20-clipped-reconstruction",f)
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"output":str(out.relative_to(ROOT))},ensure_ascii=False),flush=True)
    return manifest
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",default="experiments/output/span-linear-combinations-2016");p.add_argument("--out",default="assets/diagrams/span-linear-combinations-2016")
    args=p.parse_args();draw(args.data,args.out)
