"""Figures drawn only from the saved exact/numeric calculation packets."""
from pathlib import Path
import json, math
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from PIL import Image
FONT=next((p for p in [Path("C:/Windows/Fonts/msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
if FONT:plt.rcParams["font.family"]=[FontProperties(fname=str(FONT)).get_name(),"DejaVu Sans"]
plt.rcParams.update({"font.size":12,"axes.titlesize":14,"axes.labelsize":12,"axes.unicode_minus":False,
"mathtext.fontset":"stix","figure.facecolor":"#f8fafc","axes.facecolor":"white","savefig.facecolor":"#f8fafc"})
COLORS=["#2369bd","#d97816","#237c5e","#bb414d","#7756a6","#4e8190"]
def a(p,k):return np.array(p["arrays"][k],float).reshape(p["shapes"][k])
def e(p,k):return p["exact"][k]
def formula(value):return "$"+sp.latex(sp.sympify(value))+"$"
def finish(fig,title):
    fig.suptitle(title,fontsize=18,fontweight="bold",y=.985)
    fig.tight_layout(rect=(.01,.015,.99,.91),pad=1.9)
    return fig
def values(ax,rows,title,headers=None):
    ax.axis("off");ax.set_title(title,pad=12)
    if not rows or not rows[0]:
        ax.text(.5,.5,"只有零向量；基底欄數為 0",ha="center",va="center",fontsize=13,wrap=True);return
    tb=ax.table(cellText=rows,colLabels=headers,cellLoc="center",bbox=[.015,.05,.97,.76])
    tb.auto_set_font_size(False);tb.set_fontsize(max(9,min(14,105/max(len(rows)+bool(headers),len(rows[0]),7))))
    for (i,j),cell in tb.get_celld().items():
        cell.set_edgecolor("#d5dfeb")
        if headers and i==0:cell.set_facecolor(COLORS[0]);cell.set_text_props(color="white")
        else:cell.set_facecolor("#edf3fb" if (i+j)%2==0 else "white")
def table(ax,p,key,title):
    M=a(p,key);rows,cols=M.shape
    if rows*cols==0:
        ax.axis("off");ax.set_title(title,pad=12)
        ax.text(.5,.45,f"{rows} × {cols}\n"+"沒有基底欄" if cols==0 else "此運算未定義",ha="center",va="center",fontsize=14);return
    text=[[v if len(v)<20 else f"{M[i,j]:.5g}" for j,v in enumerate(row)] for i,row in enumerate(e(p,key))]
    values(ax,text,title)
def arrows(ax,V,labels,title):
    V=np.atleast_2d(V);ax.set_title(title,pad=12)
    if V.shape[0]!=2:
        x=np.arange(V.shape[0])
        for i in range(V.shape[1]):ax.plot(x,V[:,i],"o-",color=COLORS[i%len(COLORS)],label=labels[i])
        ax.set_xticks(x,[str(j+1) for j in x]);ax.set_xlabel("分量");ax.grid(alpha=.2);ax.legend();return
    ax.axhline(0,color="#9aabba",lw=1);ax.axvline(0,color="#9aabba",lw=1);ax.grid(alpha=.2)
    handles=[];used=set()
    for i in range(V.shape[1]):
        if i in used:continue
        same=[j for j in range(i,V.shape[1]) if np.allclose(V[:,i],V[:,j],atol=1e-12)]
        used.update(same);v=V[:,i];label=" = ".join(labels[j] for j in same);color=COLORS[i%len(COLORS)]
        if np.linalg.norm(v)>1e-12:ax.annotate("",xy=v,xytext=(0,0),arrowprops=dict(arrowstyle="-|>",color=color,lw=2.7,mutation_scale=17))
        else:ax.scatter(0,0,c=color,s=60,zorder=5);label+=" = 0"
        handles.append(Line2D([0],[0],color=color,lw=2.5,label=label))
    lim=1.3*max(1,float(np.max(np.abs(V))) if V.size else 0)
    ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim);ax.set_aspect("equal")
    ax.set_xlabel("第 1 分量");ax.set_ylabel("第 2 分量");ax.legend(handles=handles,loc="best",fontsize=10)
def gram_transport_plot(p):
    fig,axs=plt.subplots(2,3,figsize=(14,8))
    for ax,k,title in zip(axs[0],["A","G","H"],["搬移矩陣 A","輸入端 G = AᵀA","輸出端 H = AAᵀ"]):table(ax,p,k,title)
    for ax,k,label in zip(axs[1],["v","u","back"],["原方向 v","搬過去 u = Av","搬回 Aᵀu / λ"]):arrows(ax,a(p,k),[label],label)
    return finish(fig,"非零特徵值 λ = "+p["info"]["value"]+"：兩端的方向可以來回對應")
def gram_zero_plot(p):
    fig,axs=plt.subplots(2,3,figsize=(14,7.8))
    for ax,k,title in zip(axs.flat,["A","G","H","G_kernel","H_kernel","A_on_G_kernel"],
        ["A","AᵀA","AAᵀ","AᵀA 的零特徵空間基底","AAᵀ 的零特徵空間基底","A 作用在左下方基底"]):table(ax,p,k,title)
    return finish(fig,"零特徵值："+("兩端都有，核維度各為 "+str(p["info"]["nullity"]) if p["info"]["zero_appears"] else "兩端都沒有"))
def spectral_plot(p):
    fig,axs=plt.subplots(2,2,figsize=(13,8))
    table(axs[0,0],p,"A","原矩陣 A");table(axs[0,1],p,"R","逐欄排列完整的特徵向量")
    rows=[];invertible=p["info"]["inverse_defined"]
    for i,v in enumerate(e(p,"original_values")):
        row=[str(i+1),v[0]]
        if invertible:row.append(e(p,"inverse_values")[i][0])
        rows.append(row+[e(p,"squared_values")[i][0],e(p,"mapped_values")[i][0]])
    headers=["欄","λ"]+(["1/λ"] if invertible else [])+["λ²","p(λ)"]
    subtitle="每一欄沿用原方向" if invertible else "A 不可逆；列出平方與多項式倍率"
    values(axs[1,0],rows,subtitle,headers)
    table(axs[1,1],p,"F","p(A)，p(t) = "+formula(p["info"]["polynomial"]))
    return finish(fig,"大矩陣的多次作用，改由每個特徵方向上的倍率計算")
def spectral_spaces_plot(p):
    spaces=p["info"]["spaces"];fig,axs=plt.subplots(2,len(spaces),figsize=(4.7*len(spaces),7.6),squeeze=False)
    for i,s in enumerate(spaces):
        table(axs[0,i],p,s["rref"],"RREF(A − ("+s["value"]+") I)")
        table(axs[1,i],p,s["basis"],"核基底："+str(s["dimension"])+" 個方向")
    return finish(fig,"列消去補齊每個特徵值的實際方向")
def projector_plot(p):
    fig,axs=plt.subplots(2,2,figsize=(12.8,8))
    table(axs[0,0],p,"P","P = B D B⁻¹")
    table(axs[0,1],p,"B","基底欄；D 對角線 ("+", ".join(r[0] for r in e(p,"keep"))+")")
    V=np.column_stack([a(p,k).ravel() for k in ["x","kept","removed"]])
    arrows(axs[1,0],V,["x","Px","(I−P)x"],"兩部分相加回到 x")
    rows=[[str(i+1)]+[e(p,k)[i][0] for k in ["x","kept","removed"]] for i in range(p["info"]["dimension"])]
    values(axs[1,1],rows,"Px 再作用保持，(I−P)x 再作用歸零",["分量","x","Px","(I−P)x"])
    return finish(fig,"P² = P：保留 "+str(p["info"]["rank"])+" 維，歸零 "+str(p["info"]["zero_dimension"])+" 維")
def projector_edges_plot(cases):
    keys=["zero_projector","oblique_projector","identity_projector"];fig,axs=plt.subplots(1,3,figsize=(14,4.8))
    for ax,key in zip(axs,keys):
        p=cases[key];vals=[]
        if p["info"]["has_zero"]:vals.append("0")
        if p["info"]["has_one"]:vals.append("1")
        table(ax,p,"P","特徵值集合 {"+", ".join(vals)+"}")
    return finish(fig,"冪等矩陣可能只有 0、只有 1，或同時出現兩者")
def companion_plot(p):
    fig,axs=plt.subplots(1,2,figsize=(13.5,5.2))
    table(axs[0],p,"C","C 的最後一欄把循環乘上 "+p["info"]["coefficient"])
    M=a(p,"states");im=axs[1].imshow(M,cmap="coolwarm",aspect="auto",vmin=-max(1,float(np.max(np.abs(M)))),vmax=max(1,float(np.max(np.abs(M)))))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):axs[1].text(j,i,e(p,"states")[i][j],ha="center",va="center",fontsize=11,color="#14283f",bbox=dict(facecolor="white",alpha=.8,edgecolor="none",pad=1))
    axs[1].set_xticks(range(M.shape[1]),range(M.shape[1]));axs[1].set_yticks(range(M.shape[0]),[str(i+1) for i in range(M.shape[0])])
    axs[1].set_xlabel("作用次數 k");axs[1].set_ylabel("向量分量");axs[1].set_title("每一欄是 Cᵏx",pad=12)
    return finish(fig,"$C^{"+str(p["info"]["dimension"])+"} = "+p["info"]["coefficient"]+r"I$：繞一圈後，每個分量乘上相同倍率")
def roots_plot(p):
    fig,axs=plt.subplots(1,2,figsize=(12.6,5.5))
    for ax,key,title in zip(axs,["roots_xy","squared_roots_xy"],["C 的特徵值","C² 的特徵值"]):
        points=a(p,key);groups=[];used=set()
        for i in range(points.shape[1]):
            if i in used:continue
            same=[j for j in range(i,points.shape[1]) if np.linalg.norm(points[:,j]-points[:,i])<1e-8];used.update(same)
            ax.scatter(*points[:,i],s=70,color=COLORS[i%len(COLORS)],zorder=4)
            label=" / ".join(r"$\lambda_{"+str(j+1)+"}"+("^2" if key=="squared_roots_xy" else "")+"$" for j in same)
            ax.annotate(label,points[:,i],xytext=(7,7),textcoords="offset points",fontsize=11)
        lim=1.4*max(1,float(np.max(np.abs(points))));ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim);ax.set_aspect("equal")
        ax.axhline(0,color="#9aabba",lw=1);ax.axvline(0,color="#9aabba",lw=1);ax.grid(alpha=.2)
        ax.set_xlabel("實部");ax.set_ylabel("虛部");ax.set_title(title,pad=12)
    return finish(fig,"每個根平方後的位置；同位置的標籤合併顯示")
def square_polynomial_plot(p):
    fig,axs=plt.subplots(1,2,figsize=(12.8,5.5));n=p["info"]["dimension"]
    rows=[[str(k),e(p,"input_coefficients")[k][0],e(p,"output_coefficients")[k][0]] for k in range(n+1)]
    values(axs[0],rows,"由常數項往上看每個係數",["t 次方",r"$f_A(t)$",r"$f_{A^2}(t)$"])
    table(axs[1],p,"example_matrix","一個實現這組多項式的矩陣")
    return finish(fig,r"$f_{A^2}(s^2) = f_A(s) f_A(-s)$；乘開後只留下 s 的偶數次方")
def dual_plot(p):
    fig,axs=plt.subplots(2,2,figsize=(12.6,7.6))
    for ax,k,title in zip(axs.flat,["A","R","U","pairing"],["A","右特徵向量 R，依序 λ = "+", ".join(p["info"]["values"]),"左特徵向量 U = R⁻ᵀ","UᵀR = I，每欄各讀回自己的係數"]):table(ax,p,k,title)
    return finish(fig,"左右特徵方向配成互相讀取的兩組基底")
def collision_plot(p):
    fig=plt.figure(figsize=(13.5,8));ax1=fig.add_subplot(221);ax2=fig.add_subplot(222);ax3=fig.add_subplot(223)
    n=p["info"]["dimension"];ax4=fig.add_subplot(224,projection="3d") if n==3 else fig.add_subplot(224)
    rows=[[e(p,"original_values")[i][0],e(p,"mapped_values")[i][0],e(p,"weights")[i][0]] for i in range(n)]
    values(ax1,rows,"p(t) = "+formula(p["info"]["polynomial"]),["原倍率 λ","新倍率 p(λ)","本次係數"])
    table(ax2,p,"F","本次作用矩陣"+(" p(A)ᵀ" if p["info"]["transpose"] else " p(A)"))
    values(ax3,[[str(i+1)]+[e(p,k)[i][0] for k in ["x","Fx","original_action"]] for i in range(n)],
      "同一個輸入的兩種作用",["分量","x","p(A)ᵀx" if p["info"]["transpose"] else "p(A)x","Aᵀx" if p["info"]["transpose"] else "Ax"])
    if n==3:
        allv=[a(p,"x").ravel()];handles=[]
        for i,s in enumerate(p["info"]["spaces"]):
            N=a(p,s["basis"]);color=COLORS[i%len(COLORS)];allv.extend(N.T)
            if N.shape[1]==2:
                u,v=np.meshgrid(np.linspace(-1,1,9),np.linspace(-1,1,9));XYZ=[N[k,0]*u+N[k,1]*v for k in range(3)]
                ax4.plot_surface(*XYZ,color=color,alpha=.19,linewidth=0);allv.extend(np.array(XYZ).reshape(3,-1).T)
            for j in range(N.shape[1]):ax4.quiver(0,0,0,*N[:,j],color=color,linewidth=2,arrow_length_ratio=.13)
            handles.append(Line2D([0],[0],color=color,lw=3,label="倍率 "+s["value"]+"，"+str(s["dimension"])+" 維"))
        x=a(p,"x").ravel();ax4.quiver(0,0,0,*x,color="#222222",linewidth=2.5,arrow_length_ratio=.13)
        handles.append(Line2D([0],[0],color="#222222",lw=3,label="本次 x"))
        lim=1.2*max(1,float(np.max(np.abs(np.array(allv)))));ax4.set(xlim=(-lim,lim),ylim=(-lim,lim),zlim=(-lim,lim),xlabel="x₁",ylabel="x₂",zlabel="x₃")
        ax4.view_init(elev=24,azim=36);ax4.legend(handles=handles,fontsize=9,loc="upper left");ax4.set_title("新特徵空間的維度與方向",pad=12)
    else:table(ax4,p,"basis","用來組合向量的特徵基底")
    return finish(fig,"映到同一個倍率的方向，可以在新特徵空間裡相加")
def mode_plot(p):
    fig,axs=plt.subplots(2,2,figsize=(12.8,8))
    table(axs[0,0],p,"readout","讀出座標的矩陣")
    rows=[[str(i+1),e(p,"coordinates")[i][0],e(p,"D")[i][i],e(p,"updated_coordinates")[i][0]] for i in range(p["info"]["dimension"])]
    values(axs[0,1],rows,f"作用 {p['info']['power']} 次後的係數",["欄","原係數","倍率","新係數"])
    table(axs[1,0],p,"output_components","每一欄是各方向的輸出貢獻")
    rows=[[str(i+1)]+[e(p,k)[i][0] for k in ["output","reconstructed"]] for i in range(p["info"]["dimension"])]
    values(axs[1,1],rows,"逐欄加回，和直接相乘一致",["分量","直接計算","由特徵座標組回"])
    return finish(fig,"在"+("右" if p["info"]["side"]=="right" else "左")+"特徵基底中更新係數")
RENDERERS={"gram_transport":gram_transport_plot,"gram_zero":gram_zero_plot,"spectral":spectral_plot,"projector":projector_plot,
"companion":companion_plot,"square_polynomial":square_polynomial_plot,"dual":dual_plot,"collision":collision_plot,"modes":mode_plot}
MAIN=[
("gram-transport","gram_eight","default","λ=8 的方向 v=(1,0) 經 A 變成 (2,2)，再經 Aᵀ/8 回到 v；兩端的倍率相同。","A、AᵀA、AAᵀ與特徵向量搬移的三個階段。"),
("gram-zero","gram_zero","default","AᵀA 的零方向是 (2,−1)，AAᵀ 的零方向是 (0,1)；原矩陣 A 把前者送成零。","奇異二階矩陣與兩個 Gram 矩陣的核基底。"),
("four-values","four_matrix","default","四個基底方向上的倍率依序是 −5、−2、1、1；反矩陣、平方與 t³+2t 都逐欄改變倍率。","四階原矩陣、完整特徵基底及三種倍率轉換表。"),
("four-spaces","four_matrix","spaces","λ=1 的列消去留下兩個自由方向，加上 −5 與 −2 各一條，剛好湊齊四維。","三個 A−λI 的 RREF 與對應核基底。"),
("idempotent-split","oblique_projector","default","P 把 (1,3) 拆成保留的 (7,0) 與歸零的 (−6,3)；兩部分相加仍是原向量。","斜投影矩陣、基底與向量的像／核拆解。"),
("idempotent-edges",None,"edges","零矩陣只出現 0，單位矩陣只出現 1；中間的斜投影同時有兩種特徵值。","三個滿足 P²=P 的矩陣及各自的特徵值集合。"),
("fifth-cycle","fifth_cycle","default","單位向量沿五個座標輪流移動；回到第一個位置時變成原來的兩倍，所以 C⁵=2I。","五階循環矩陣與 e₁ 連續作用六次的完整分量。"),
("fifth-roots","fifth_cycle","roots","五個根包含一個實根與兩對共軛複根；平方後仍有五個不同位置，對應 4−t⁵。","複平面上的五個特徵值及平方後的位置。"),
("fifth-coefficients","fifth_polynomial","default","常數項由 2 變成 4，其餘中間係數仍是 0；矩陣平方後得到的特徵多項式是 4−t⁵。","原矩陣與平方矩陣的逐次係數表及具體實現矩陣。"),
("three-dual","three_dual","default","R 的反矩陣逐列給出左特徵向量；UᵀR=I 把每個右方向的係數各自讀出。","三階原矩陣、左右特徵基底與配對矩陣。"),
("three-collision","three_collision","default","2 和 −4 都被 t²+2t 送到 8，因此兩條左特徵線合成 x₁+x₂+2x₃=0 的平面。","三階多項式轉置矩陣的倍率表、向量作用與新特徵平面。"),
("three-modes","three_modes","default","(2,−1,3) 的右特徵座標是 (−2,1,3)；作用 A² 後改成 (−8,9,48)，組回 (49,1,58)。","由左基底讀座標、更新倍率，再組回 A²x 的計算表。")
]
def render_main(data_path,out):
    source=Path(data_path);cases=json.loads(source.read_text(encoding="utf-8"))["packets"];out=Path(out);out.mkdir(parents=True,exist_ok=True);manifest=[]
    for i,(key,packet,variant,caption,alt) in enumerate(MAIN,1):
        if variant=="edges":fig=projector_edges_plot(cases)
        elif variant=="spaces":fig=spectral_spaces_plot(cases[packet])
        elif variant=="roots":fig=roots_plot(cases[packet])
        else:fig=RENDERERS[cases[packet]["kind"]](cases[packet])
        path=out/f"{i:02d}-{key}.png";fig.savefig(path,dpi=130);plt.close(fig)
        with Image.open(path) as im:w,h=im.size
        manifest.append({"key":"r2022-calc-"+key,"kind":"computed_figure","path":path.as_posix(),"width":w,"height":h,
        "caption":caption,"alt":alt,"calculation_path":source.as_posix(),"calculation_key":packet,"variant":variant})
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"manifest":(out/"manifest.json").as_posix()},ensure_ascii=False),flush=True)
    return manifest
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--data",default="experiments/output/coordinate-eigen-review2022/main/calculations.json")
    parser.add_argument("--out",default="assets/diagrams/coordinate-eigen-review2022");args=parser.parse_args();render_main(args.data,args.out)
