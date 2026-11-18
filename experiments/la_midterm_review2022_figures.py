"""Diagrams rendered from the saved exact calculations."""
from pathlib import Path
import json,math,argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from PIL import Image
font=next((p for p in [Path("C:/Windows/Fonts/msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
if font:plt.rcParams["font.family"]=[FontProperties(fname=str(font)).get_name(),"DejaVu Sans"]
plt.rcParams.update({"font.size":13,"axes.titlesize":14,"axes.labelsize":12,"axes.unicode_minus":False,
 "figure.facecolor":"#f8fafc","savefig.facecolor":"#f8fafc","axes.facecolor":"white"})
BLUE="#2369bd";ORANGE="#d97816";GREEN="#237c5e";RED="#bb414d";PURPLE="#7756a6"

def arr(p,key):return np.array(p["arrays"][key],dtype=float).reshape(p["shapes"][key])
def table(ax,p,key,title):
    ax.axis("off");ax.set_title(title,pad=15)
    if key not in p["exact"]:
        message="表示法不只一組" if p["info"].get("target_in_span") else "目標不在這組向量的 span"
        ax.text(.5,.5,message,ha="center",va="center",fontsize=15);return
    rows=p["exact"][key];r,c=p["shapes"][key]
    if min(r,c)==0:
        ax.text(.5,.5,f"{r} × {c}\n空矩陣",ha="center",va="center",fontsize=15);return
    tb=ax.table(cellText=rows,cellLoc="center",bbox=[.02,.10,.96,.72])
    tb.auto_set_font_size(False);tb.set_fontsize(min(17,max(10,100/max(r,c,6))))
    for (i,j),cell in tb.get_celld().items():
        cell.set_edgecolor("#cfdae7");cell.set_facecolor("#edf3fb" if i%2==0 else "white")
        cell.set_text_props(color="#18364a")
def finish(fig,title):
    fig.suptitle(title,fontsize=19,fontweight="bold",y=.99)
    fig.tight_layout(rect=(.01,.01,.99,.93),pad=1.8);return fig
def grid(p,items=None,title=""):
    items=items or p["plot_items"];cols=min(3,len(items));rows=math.ceil(len(items)/cols)
    fig,axs=plt.subplots(rows,cols,figsize=(4.7*cols,3.5*rows),squeeze=False)
    for ax,(key,label) in zip(axs.flat,items):table(ax,p,key,label)
    for ax in list(axs.flat)[len(items):]:ax.axis("off")
    finish(fig,title or p["name"])
    if p["name"]=="span":fig.subplots_adjust(wspace=.26)
    return fig
def axis2(ax,lim=4):
    ax.axhline(0,color="#a2b2c2",lw=1);ax.axvline(0,color="#a2b2c2",lw=1)
    ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim);ax.set_aspect("equal");ax.grid(alpha=.2)
    ax.set_xlabel("第一座標");ax.set_ylabel("第二座標")

def translation(p,title):
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    direction=arr(p,"direction").ravel();shift=arr(p,"shift").ravel()
    scale=max(1.,float(np.linalg.norm(direction)));t=np.linspace(-4/scale,4/scale,100)
    line=np.outer(direction,t);other=line+shift[:,None];lim=max(4,float(np.max(np.abs(other)))*1.1)
    axis2(axs[0],lim);axs[0].axline((0,0),direction,color=BLUE,lw=2,label="W")
    axs[0].axline(shift,shift+direction,color=ORANGE,lw=2,ls="--",label="v+W")
    axs[0].annotate("",xy=shift,xytext=(0,0),arrowprops={"arrowstyle":"-|>","color":GREEN,"lw":2})
    axs[0].scatter([0],[0],c="#172f43",s=35,zorder=4);axs[0].legend(loc="upper left")
    axs[0].set_title("平移後"+("仍是同一條線" if p["info"]["is_subspace"] else "離開原點"))
    rows=arr(p,"shifted_points")
    table(axs[1],p,"shifted_points","依序代入各個參數的平移結果")
    return finish(fig,title)

def halfspace(p,title):
    fig,axs=plt.subplots(1,2,figsize=(12,5.3))
    n=arr(p,"normal").ravel();x=arr(p,"point").ravel();lim=max(2.5,float(np.abs(x).max())+1)
    xs=np.linspace(-lim,lim,220);ys=xs.copy();X,Y=np.meshgrid(xs,ys);Z=n[0]*X+n[1]*Y
    axs[0].contourf(X,Y,Z,levels=[0,float(np.max(np.abs(Z)))+1],colors=["#d8eafb"],alpha=.85)
    axs[0].contour(X,Y,Z,levels=[0],colors=[BLUE],linewidths=1.8)
    axis2(axs[0],lim)
    axs[0].scatter([x[0],-x[0]],[x[1],-x[1]],c=[GREEN,RED],s=70,zorder=5)
    axs[0].legend(handles=[Line2D([0],[0],marker="o",linestyle="",color=GREEN,label="x"),
        Line2D([0],[0],marker="o",linestyle="",color=RED,label="−x")],loc="upper left")
    axs[0].set_title("有顏色的半平面滿足不等式")
    values=[p["exact"]["value"][0][0],p["exact"]["negative_value"][0][0]]
    axs[1].axis("off");tb=axs[1].table(cellText=[["x",values[0]],["−x",values[1]]],
        colLabels=["代入向量","左邊的值"],cellLoc="center",bbox=[.1,.28,.8,.4])
    tb.auto_set_font_size(False);tb.set_fontsize(17);axs[1].set_title("負倍率會把正值翻成負值")
    return finish(fig,title)

def plane_plot(p,title):
    fig=plt.figure(figsize=(12,5.3));ax=fig.add_subplot(121,projection="3d");right=fig.add_subplot(122)
    C=arr(p,"candidate");x=arr(p,"target").ravel();B=arr(p,"parameter_basis")
    coefficients=np.linalg.lstsq(B,np.column_stack((C,x)),rcond=None)[0]
    lower=np.minimum(-1,coefficients.min(axis=1)-.5);upper=np.maximum(1,coefficients.max(axis=1)+.5)
    s,t=np.meshgrid(np.linspace(lower[0],upper[0],8),np.linspace(lower[1],upper[1],8))
    points=B[:,0,None,None]*s+B[:,1,None,None]*t
    ax.plot_surface(*points,alpha=.17,color=BLUE,edgecolor="#b7c9dc",linewidth=.3)
    handles=[]
    for v,label,color in [(C[:,0],"c1",BLUE),(C[:,1],"c2",ORANGE),(x,"x",GREEN)]:
        ax.quiver(0,0,0,*v,color=color,linewidth=2,arrow_length_ratio=.1)
        handles.append(Line2D([0],[0],color=color,lw=2,label=label))
    ax.set_xlabel("x1");ax.set_ylabel("x2");ax.set_zlabel("x3");ax.set_title("基底與目標向量都在平面內")
    ax.legend(handles=handles,loc="upper left");ax.view_init(22,-54)
    table(right,p,"coordinates","x 在兩支基底中的座標")
    return finish(fig,title)

def right_kernel(p,title):
    fig,axs=plt.subplots(1,3,figsize=(14,5))
    ax=axs[0];axis2(ax,3);t=np.linspace(-3,3,101)
    for key,label,color in [("null_A","Null A",BLUE),("null_AQ","Null(AQ)",ORANGE)]:
        B=arr(p,key)
        if B.shape[1]==1:
            d=B[:,0];line=d[:,None]*t/max(1,np.linalg.norm(d));ax.plot(*line,lw=2.4,color=color,label=label)
        elif B.shape[1]==2:
            ax.fill_between([-3,3],-3,3,color=color,alpha=.12,label=label+"（整個平面）")
        else:ax.scatter([0],[0],s=70,color=color,label=label+"（只有零向量）",zorder=4)
    ax.legend(loc="upper left",fontsize=10);ax.set_title("兩個核的位置")
    def image_title(matrix,key):
        rows=p["exact"][key];count=p["shapes"][key][1]
        if count==1:return matrix+" 乘 ("+",".join(row[0] for row in rows)+")"
        return matrix+" 乘核基底各欄" if count else matrix+" 對空基底的作用"
    table(axs[1],p,"AQ_on_null_A",image_title("AQ","null_A"))
    table(axs[2],p,"A_on_null_AQ",image_title("A","null_AQ"))
    return finish(fig,title)

def permutation_plot(p,title):
    fig,axs=plt.subplots(1,2,figsize=(12,5.5));table(axs[0],p,"A","計算用的 3×3 矩陣")
    ax=axs[1];ax.axis("off")
    rows=[]
    for q,iq,a,b in zip(p["exact"]["permutations"],p["exact"]["inverse_permutations"],p["exact"]["terms_A"],p["exact"]["terms_AT"]):
        rows.append(["".join(q),"".join(iq),a[0],b[0]])
    tb=ax.table(cellText=rows,colLabels=["排列","逆排列","A 的項","Aᵀ 的項"],cellLoc="center",bbox=[.02,.08,.96,.76])
    tb.auto_set_font_size(False);tb.set_fontsize(14)
    for (i,j),cell in tb.get_celld().items():
        cell.set_edgecolor("#cfdae7");cell.set_facecolor("#dce9f6" if i==0 else "white")
    ax.set_title("排列改成逆排列，符號與乘積一併對上")
    return finish(fig,title)

def render(p,title=""):
    name=p.get("renderer")
    if name=="translate":return translation(p,title)
    if name=="halfspace":return halfspace(p,title)
    if name=="right_kernel":return right_kernel(p,title)
    if p["name"]=="plane" and p["info"]["is_basis"] and p["info"]["target_in_span"]:return plane_plot(p,title)
    if p["name"]=="signed_permutations" and p["info"]["n"]==3:return permutation_plot(p,title)
    return grid(p,title=title)

SPECS=[
 ("01-prescribed-video","prescribed-video","採影片的第二個輸入 (2,1)","第二欄要用第二個輸出減去兩倍第一欄；兩個已知輸入乘回去，都得到指定輸出。"),
 ("02-prescribed-print","prescribed-print","將第二個輸入改成 (1,1)","延伸比較改用 (1,1) 時，第二欄是兩個輸出的差。兩組矩陣的法向量都可取 (3,−2,1)。"),
 ("03-intersection","intersection","交集讓兩組方程同時成立","把兩組齊次限制上下合併，核只剩沿 (2,−1,1) 的一個自由方向。"),
 ("04-translate-off","translate-off","平行移到 y=1，零向量就離開了","W 是水平軸；加上 (0,1) 後，所有向量的第二座標都變成 1。"),
 ("05-translate-on","translate-on","沿著 W 平移，仍得到 W","平移向量 (2,0) 本來就在 W 中，因此整條水平軸保持原位。"),
 ("06-halfspace","sets","x+y≥0 遇到負倍率的變化","(1,1) 的座標和為 2，乘以 −1 後變成 −2，落到另一側。"),
 ("07-span","span","三個生成向量，只有兩個獨立方向","第三欄等於第二欄的兩倍減第一欄；目標向量可改用前兩欄組成。"),
 ("08-plane","plane","平面裡的兩支基底與一個目標","(2,4,1) 等於三倍 (1,1,0) 加上 (−1,1,1)，兩個座標是 (3,1)。"),
 ("09-replace","replace","把第一支基底換成三支的和","同一向量的原座標 (2,−1,3)，改成新座標 (2,−3,1)。"),
 ("10-replace-singular","replace-singular","替換向量少了原第一方向","若新第一欄只等於 u2+u3，整組只剩兩個獨立方向；原座標第一項非零的向量會落在它的 span 之外。"),
 ("11-nested-null","nested","先取 Null A 的基底，再看 Bᵀ 的核","A 的秩為 3，B 有兩個獨立欄；Bᵀ 有五個輸入，所以它的核是三維。"),
 ("12-left-lost","left-lost","後一段把原輸出也送到零","P 將 A 的像方向 (1,1) 消掉，PA 成為零矩陣，核從一條線變成整個平面。"),
 ("13-left-kept","left-kept","P 奇異，也可以保留這個 A 的核","P 保留 A 的非零輸出方向；A 與 PA 的秩同為 1，因此兩個核相同。"),
 ("14-right-kernel","right","右乘後，兩個核可以互不包含","原核沿 (0,1)，新核沿 (1,−1)；把兩支方向交叉代入，可分別得到非零輸出。"),
 ("15-determinant-2020","det-2020","兩次換列後，把行列式讀出來","對角線最後是 1、1、−1、4、−1。兩次換列的符號抵消，原行列式等於 4。"),
 ("16-determinant-ones","det-ones","各列減掉第一列，得到上三角","其餘四列減第一列後，五個對角元素全部是 1，行列式就是 1。"),
 ("17-transpose-terms","permutations","轉置前後的六項逐一對應","每項換成逆排列後，乘積與正負號相同；兩邊加總都得到 22。"),
 ("18-multilinearity","multilinearity","兩列各自展開，會出現四項","det(A+B) 的交叉項也參與加總；本例四項為 −2、1、8、6，總和是 13。")
]
def save_figures(cases,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);manifest=[]
    for key,case,title,caption in SPECS:
        fig=render(cases[case],title);path=out/(key+".png");fig.savefig(path,dpi=115,bbox_inches="tight");plt.close(fig)
        with Image.open(path) as im:w,h=im.size
        manifest.append({"key":key,"case":case,"path":path.as_posix(),"native_path":path.as_posix(),
            "width":w,"height":h,"caption":caption,"alt":title+"的實算圖","computed":True})
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return manifest
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--input",default="experiments/output/la-midterm-review2022/main/calculations.json")
    ap.add_argument("--out",default="assets/diagrams/la-midterm-review2022");a=ap.parse_args()
    p=json.loads(Path(a.input).read_text(encoding="utf-8"));m=save_figures(p,a.out);print(json.dumps({"figures":len(m)},ensure_ascii=False))
