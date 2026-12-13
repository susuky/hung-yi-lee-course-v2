"""Figures for the 2022 exam calculations; all labels follow the input data."""
from pathlib import Path
import math
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

def setup_style():
    font_path = Path(r"C:\Windows\Fonts\msjh.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        family = font_manager.FontProperties(fname=str(font_path)).get_name()
        plt.rcParams["font.family"] = [family,"DejaVu Sans"]
    plt.rcParams.update({"axes.unicode_minus":False,"font.size":12,
        "axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white"})

BLUE, ORANGE, GREEN, PURPLE = "#2463a7","#df8433","#168a73","#8153a8"

def matrix_panel(ax, M, title, note=""):
    ax.set_axis_off()
    ax.set_title(title,fontsize=14,pad=12)
    if M.rows == 0 or M.cols == 0:
        ax.text(.5,.53,"0 個基底方向",ha="center",va="center",fontsize=16,color=BLUE)
    else:
        values = [[str(sp.simplify(M[i,j])) for j in range(M.cols)] for i in range(M.rows)]
        table = ax.table(cellText=values,loc="center",cellLoc="center",
            bbox=[.06,.14,.88,.68],colWidths=[.88/M.cols]*M.cols)
        table.auto_set_font_size(False)
        longest = max(len(v) for row in values for v in row)
        size = min(16,max(8.5,18-0.65*max(0,M.cols-3)-0.6*max(0,longest-5)))
        if M.cols >= 5 and longest >= 6:
            size = min(size, 12.5)
        table.set_fontsize(size)
        for (i,j),cell in table.get_celld().items():
            cell.set_edgecolor("#d7e0eb")
            cell.set_facecolor("#f2f6fb" if i%2==0 else "#ffffff")
            cell.set_linewidth(.8)
    if note:
        ax.text(.5,.025,note,ha="center",va="bottom",transform=ax.transAxes,fontsize=10.5)

def finish(fig, folder, name, title, footer="", show=False):
    fig.suptitle(title,fontsize=18,y=.985)
    if footer: fig.text(.5,.025,footer,ha="center",va="bottom",fontsize=11)
    fig.subplots_adjust(top=.86,bottom=.12,wspace=.28,hspace=.38)
    path = Path(folder)/name
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=130,facecolor="white")
    if show:
        from IPython.display import display, Image
        display(Image(filename=str(path)))
    plt.close(fig)
    return str(path)

def render_projection(p,folder,show=False):
    a,i=p["arrays"],p["info"]
    fig,axs=plt.subplots(2,2,figsize=(11,8))
    matrix_panel(axs[0,0],a["C"],"W 的基底排成 C")
    matrix_panel(axs[0,1],a["P"],"P：保留 W，消去 W⊥")
    matrix_panel(axs[1,0],a["adapted_matrix"],"沿 W、W⊥ 排基底後的表示")
    ax=axs[1,1]
    values=[i["k"],i["n"]-i["k"]]
    ax.bar(["特徵值 1","特徵值 0"],values,color=[BLUE,ORANGE],width=.55)
    ax.set_ylim(0,max(values+[1])+1)
    ax.set_ylabel("特徵空間維度")
    ax.set_yticks(range(0,max(values+[1])+2))
    for j,v in enumerate(values):ax.text(j,v+.08,str(v),ha="center",fontsize=16)
    ax.set_title("重數也能從方向數出來",fontsize=14)
    return finish(fig,folder,"01-projection-spectrum.png",
        f"n = {i['n']}，dim W = {i['k']}：投影留下哪些方向？",
        "每個基底方向只做一件事：保持原樣，或變成零。",show)

def render_repeated(p,folder,show=False):
    a,i=p["arrays"],p["info"]
    fig,axs=plt.subplots(1,2,figsize=(11,5))
    matrix_panel(axs[0],a["scalar_matrix"],"純量矩陣",
                 f"特徵空間維度 = {i['scalar_dimension']}")
    matrix_panel(axs[1],a["linked_matrix"],f"加入連接項 c = {i['coupling']}",
                 f"特徵空間維度 = {i['linked_dimension']}")
    footer=f"兩邊的特徵多項式都是 ${sp.latex(i['scalar_characteristic'])}$；右側可對角化：{'是' if i['linked_diagonalizable'] else '否'}"
    return finish(fig,folder,"02-repeated-eigenvalue.png",
        "同一個重根，還要數有幾個獨立方向",footer,show)

def render_trace(p,folder,show=False):
    a,i=p["arrays"],p["info"]
    entries=[(k,M) for k,M in a.items() if k.startswith("basis_") and k!="basis_columns"]
    entries += [("example",a["example"])]
    nc=min(3,len(entries));nr=math.ceil(len(entries)/nc)
    fig,axs=plt.subplots(nr,nc,figsize=(4*nc,max(5,3.2*nr)),squeeze=False)
    for ax,(k,M) in zip(axs.flat,entries):
        matrix_panel(ax,M,"線性組合的結果" if k=="example" else "基底 "+k.split("_")[-1])
    for ax in list(axs.flat)[len(entries):]:ax.set_axis_off()
    return finish(fig,folder,"03-trace-zero-basis.png",
        f"{i['n']}×{i['n']} 對稱且 trace = 0：{i['trace_zero_dimension']} 個自由方向",
        f"基底欄秩 = {i['basis_rank']}；結果的 trace = {i['trace']}",show)

def render_operator_dimension(p,folder,show=False):
    a,i=p["arrays"],p["info"];d=i["vector_space_dimension"]
    nr=math.ceil(d/2)
    fig=plt.figure(figsize=(12,max(5,2.7*nr)))
    gs=fig.add_gridspec(nr,3,width_ratios=[1,1,1.5])
    for j in range(d):
        ax=fig.add_subplot(gs[j//2,j%2])
        row,col=divmod(j,i["cols"])
        matrix_panel(ax,a["output_"+str(j+1)],f"T(E{row+1}{col+1})")
    if d%2:fig.add_subplot(gs[-1,1]).set_axis_off()
    matrix_panel(fig.add_subplot(gs[:,2]),a["representation"],"把每個輸出攤平成一欄")
    return finish(fig,folder,"04-operator-dimension.png",
        f"輸入有 {d} 支基底，每支輸出各有 {d} 個座標",
        f"M{i['rows']}×{i['cols']} 的維度是 {d}；全部線性算子有 {d} × {d} = {i['operator_space_dimension']} 個自由係數。",show)

def render_nearest(p,folder,show=False):
    a,i=p["arrays"],p["info"]
    fig,axs=plt.subplots(2,2,figsize=(11,8))
    for ax,key,title in [(axs[0,0],"C","原矩陣 C"),(axs[0,1],"S","最近的對稱矩陣 S"),
                         (axs[1,0],"K","垂直殘差 K = C − S")]:
        matrix_panel(ax,a[key],title)
    t=np.linspace(-2,2,201);d2=float(i["distance_squared"]);h2=float(i["symmetric_direction_norm_squared"])
    ax=axs[1,1];ax.plot(t,d2+h2*t*t,color=BLUE,lw=2.5)
    ax.scatter([0],[d2],color=ORANGE,s=60,zorder=3)
    ax.set_xlabel("沿 H=E12+E21 的位移 t" if i["n"]>1 else "沿 H=I 的位移 t")
    ax.set_ylabel("與 C 的 Frobenius 距離平方")
    ax.set_title("t = 0 時到達最低點",fontsize=14)
    ax.grid(alpha=.2)
    ax.annotate(f"最小值 = {i['distance_squared']}",(0,d2),xytext=(.25,d2+h2),
                arrowprops={"arrowstyle":"->","color":ORANGE},color=ORANGE)
    return finish(fig,folder,"05-nearest-symmetric.png",
        "每一對互換位置先取平均，留下最近的對稱矩陣",
        f"〈S,K〉F = {i['inner_product']}；||C−(S+tH)||² = {i['distance_squared']} + {i['symmetric_direction_norm_squared']}t²",show)

def render_reversal(p,folder,show=False):
    a,i=p["arrays"],p["info"]
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    ax=axs[0,0];d=i["degree"]+1;x=np.arange(d)
    ax.bar(x-.18,[float(v) for v in a["input"]],.36,color=BLUE,label="原係數")
    ax.bar(x+.18,[float(v) for v in a["output"]],.36,color=ORANGE,label="反轉後")
    ax.axhline(0,color="#777",lw=.8);ax.set_xticks(x,[f"x^{j}" for j in range(d)])
    ax.set_title("兩端係數互換",fontsize=14);ax.legend(frameon=False)
    matrix_panel(axs[0,1],a["J"],"標準正交規一基底下：J")
    matrix_panel(axs[1,0],a["triangular_representation"],"累加多項式基底下：M")
    matrix_panel(axs[1,1],a["euclidean_gram"],"這組座標的 MᵀM")
    return finish(fig,folder,"06-coefficient-reversal.png",
        f"P{i['degree']} 的係數反轉：換座標時，內積也跟著走",
        f"原係數與反轉後的平方和都是 {i['input_norm_squared']}；累加基底以 G=SᵀS 量長，MᵀGM−G=0。",show)

def render_symmetric_operator(p,folder,show=False):
    a,i=p["arrays"],p["info"]
    fig,axs=plt.subplots(2,2,figsize=(11,8))
    for ax,key,title in [(axs[0,0],"B","指定的 B"),(axs[0,1],"representation","T(X)=XB+BX 的表示 M"),
                         (axs[1,0],"range_basis","值域的座標基底"),(axs[1,1],"kernel_basis","核的座標基底")]:
        matrix_panel(ax,a[key],title)
    return finish(fig,folder,"07-symmetric-operator.png",
        "把 [[a,b],[b,d]] 當成一個有三個座標的向量",
        f"座標順序為 (a,b,d)；rank T = {i['rank']}，nullity T = {i['nullity']}。",show)

def render_polynomial_change(p,folder,show=False):
    a,i=p["arrays"],p["info"]
    fig,axs=plt.subplots(2,2,figsize=(11,8))
    for ax,key,title in [(axs[0,0],"standard_matrix","標準基底下的 A"),(axs[0,1],"basis","新基底的係數排成 S"),
                         (axs[1,0],"basis_inverse","S⁻¹：換成新座標"),(axs[1,1],"representation","新基底下的 S⁻¹AS")]:
        matrix_panel(ax,a[key],title)
    return finish(fig,folder,"08-polynomial-basis-change.png",
        "一個多項式算子，在兩組基底之間來回",
        f"det S = {i['basis_determinant']}；兩套表示的 trace 都是 {i['standard_trace']}，det 都是 {i['standard_determinant']}。",show)

def render_skew(p,folder,show=False):
    a,i=p["arrays"],p["info"]
    fig,axs=plt.subplots(2,2,figsize=(11,8))
    for ax,key,title in [(axs[0,0],"C","指定的 C"),(axs[0,1],"representation","T(X)=CXCᵀ 的表示 M"),
                         (axs[1,0],"range_basis","值域的座標基底"),(axs[1,1],"kernel_basis","核的座標基底")]:
        matrix_panel(ax,a[key],title)
    return finish(fig,folder,"09-skew-operator.png",
        "三個上三角位置，記錄整張斜對稱矩陣",
        f"座標順序為 (a₁₂,a₁₃,a₂₃)；rank C = {i['rank_C']}，rank T = {i['rank_operator']}，nullity T = {i['nullity']}。",show)

def render_evaluation(p,folder,show=False):
    a,i=p["arrays"],p["info"]
    fig,axs=plt.subplots(2,2,figsize=(11,8))
    matrix_panel(axs[0,0],a["standard_matrix"],"先評值，再乘指定權重：A")
    matrix_panel(axs[0,1],a["representation"],"累加多項式基底下：S⁻¹AS")
    matrix_panel(axs[1,0],a["input_standard"].row_join(a["input_basis"]),"同一個輸入 p",
                 "左欄：標準係數　右欄：B 座標")
    matrix_panel(axs[1,1],a["output_standard"].row_join(a["output_basis"]),"同一個輸出 T(p)",
                 "左欄：標準係數　右欄：B 座標")
    return finish(fig,folder,"10-evaluation-operator.png",
        "函數值成為新係數，再把結果換成 B 座標",
        f"算子 rank = {i['rank']}；兩條計算路線的差為零。",show)

RENDERERS = {
    "projection":render_projection,"repeated":render_repeated,"trace_zero":render_trace,
    "operator_dimension":render_operator_dimension,"nearest":render_nearest,
    "reversal":render_reversal,"symmetric_operator":render_symmetric_operator,
    "polynomial_change":render_polynomial_change,"skew_operator":render_skew,
    "evaluation":render_evaluation,
}

def render_all(packets,folder,show=False):
    setup_style()
    return [RENDERERS[p["name"]](p,folder,show) for p in packets]
