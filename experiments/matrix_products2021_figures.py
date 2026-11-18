"""Plots read saved packets; exact fractions remain in tables and the Notebook."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image
FONT=next((p for p in [Path("C:/Windows/Fonts/msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
if FONT:plt.rcParams["font.family"]=[FontProperties(fname=str(FONT)).get_name(),"DejaVu Sans"]
plt.rcParams.update({"font.size":12,"axes.titlesize":14,"axes.labelsize":12,"axes.unicode_minus":False,"mathtext.fontset":"stix","figure.facecolor":"#f8fafc","axes.facecolor":"white","savefig.facecolor":"#f8fafc"})
BLUE="#2369bd";ORANGE="#d97816";GREEN="#237c5e";RED="#bb414d";PURPLE="#7756a6"
COLORS=[BLUE,ORANGE,GREEN,RED,PURPLE]

def a(p,n):return np.array(p["arrays"][n],dtype=float).reshape(p["shapes"][n])
def e(p,n):return p["exact"][n]
def finish(fig,title):
    fig.suptitle(title,fontsize=18,fontweight="bold",y=.985)
    fig.tight_layout(rect=(.01,.02,.99,.91),pad=1.8)
    return fig

def values(ax,rows,title,headers=None,diagonal=False):
    ax.axis("off");ax.set_title(title,pad=12)
    if not rows or not rows[0]:
        ax.text(.5,.45,"空矩陣",ha="center",va="center",fontsize=15);return
    nr=len(rows)+bool(headers);nc=len(rows[0])
    tb=ax.table(cellText=rows,colLabels=headers,cellLoc="center",bbox=[.02,.08,.96,.73])
    tb.auto_set_font_size(False);tb.set_fontsize(max(8,min(15,110/max(nr,nc,7))))
    for (i,j),cell in tb.get_celld().items():
        cell.set_edgecolor("#d8e1ec")
        if headers and i==0:cell.set_facecolor(BLUE);cell.set_text_props(color="white")
        else:
            ri=i-int(bool(headers))
            cell.set_facecolor("#dceee6" if diagonal and ri==j else ("#edf3fb" if (ri+j)%2==0 else "white"))
            cell.set_text_props(color="#14283f")

def table(ax,p,key,title,headers=None,diagonal=False):
    exact=e(p,key);nums=a(p,key)
    rows=[[v if len(v)<=15 else f"{nums[i,j]:.4g}" for j,v in enumerate(row)] for i,row in enumerate(exact)]
    values(ax,rows,title,headers,diagonal)

def product(p):
    fig,axs=plt.subplots(2,2,figsize=(11.5,8))
    table(axs[0,0],p,"A","A：每列提供一組係數")
    table(axs[0,1],p,"B","B：每欄提供一個輸入")
    table(axs[1,0],p,"AB","AB：每一欄都是 A 作用的結果")
    terms=e(p,"entry_terms");m,k,n=p["info"]["dimensions"]
    rows=[[f"c{i+1},{j+1}"]+terms[i*n+j]+[e(p,"AB")[i][j]] for i in range(m) for j in range(n)]
    values(axs[1,1],rows,"先逐項相乘，再相加",["位置"]+[f"k={i+1}" for i in range(k)]+["總和"])
    return finish(fig,p["label"])

def vectors(ax,columns,labels,title):
    ax.set_title(title,pad=46);ax.axhline(0,color="#788496",lw=.8);ax.axvline(0,color="#788496",lw=.8)
    columns=np.asarray(columns,float);mx=max(1,float(np.max(np.abs(columns))))*1.38
    # Names stay in the legend, so equal and collinear vectors retain readable names.
    for j in sorted(range(columns.shape[1]),key=lambda j:-np.linalg.norm(columns[:,j])):
        x,y=columns[:,j];color=COLORS[j%len(COLORS)]
        ax.plot([],[],color=color,lw=2.6,label=labels[j]+(" = 0" if x==y==0 else ""))
        if x==y==0:ax.scatter([0],[0],color=color,s=40,zorder=5)
        else:ax.annotate("",xy=(x,y),xytext=(0,0),arrowprops=dict(arrowstyle="-|>",color=color,lw=2.7,mutation_scale=16))
    ax.set_xlim(-mx,mx);ax.set_ylim(-mx,mx);ax.set_aspect("equal",adjustable="box")
    ax.grid(alpha=.17);ax.set_axisbelow(True);ax.set_xlabel("水平座標");ax.set_ylabel("垂直座標")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,fontsize=10,framealpha=.96)

def composition(p):
    fig,axs=plt.subplots(1,2,figsize=(11.2,5.2))
    vectors(axs[0],np.column_stack([a(p,k)[:,0] for k in ["V","AV","BAV"]]),["x","Ax","B(Ax)"],"先 A 後 B：BAx")
    vectors(axs[1],np.column_stack([a(p,k)[:,0] for k in ["V","BV","ABV"]]),["x","Bx","A(Bx)"],"先 B 後 A：ABx")
    return finish(fig,"比較同一個輸入（V 的第一欄）走過兩條路")

def diagonal(p):
    fig,axs=plt.subplots(1,3,figsize=(12,4.7))
    for ax,key,title in zip(axs,["A","B","AB"],["A 的對角線","B 的對角線","同位置相乘"]):table(ax,p,key,title,diagonal=True)
    return finish(fig,"對角線逐項相乘；零也保留在自己的位置")

def scaling(p):
    fig,axs=plt.subplots(2,2,figsize=(11.3,7.7))
    for ax,key,title in zip(axs.flat,["M","LM","MR","LMR"],["原矩陣 M","左乘：每列乘一個數","右乘：每欄乘一個數","兩側都乘：列倍數 × 原值 × 欄倍數"]):table(ax,p,key,title)
    return finish(fig,"列倍數 "+str([r[0] for r in e(p,"left_factors")])+"；欄倍數 "+str([r[0] for r in e(p,"right_factors")]))

def triangle(p):
    fig,axs=plt.subplots(2,2,figsize=(11.4,7.8))
    for ax,key,title in zip(axs.flat[:3],["A","B","AB"],["A","B","AB：同一側仍為零"]):table(ax,p,key,title,diagonal=True)
    mask=a(p,"allowed_term_mask");ax=axs[1,1]
    ax.imshow(mask,cmap="Blues",vmin=0,vmax=1,aspect="auto")
    n=a(p,"A").shape[0];ax.set_xticks(range(n),[str(k+1) for k in range(n)])
    ax.set_yticks(range(n*n),[f"({i+1},{j+1})" for i in range(n) for j in range(n)],fontsize=max(7,11-n//3))
    ax.set_xlabel("中間編號 k");ax.set_ylabel("乘積位置 (i,j)")
    ax.set_title("深色：兩個因子都允許非零",pad=12)
    return finish(fig,p["label"]+"：追蹤每一項可能留下的位置")

def powers(p):
    fig,axs=plt.subplots(1,3,figsize=(12,4.8))
    table(axs[0],p,"N","嚴格三角：對角線也為零")
    profile=a(p,"power_profile");ax=axs[1]
    ax.plot(profile[:,0],profile[:,1],"o-",color=BLUE,lw=2.5);ax.set_xlabel("冪次 k");ax.set_ylabel("rank(N 的 k 次方)")
    ax.set_xticks(profile[:,0]);ax.grid(alpha=.2);ax.set_title("包含 k=0 的單位矩陣")
    table(axs[2],p,"dimension_power",f"N 的 {p['info']['dimension']} 次方")
    return finish(fig,"每乘一次，可能非零的位置離對角線更遠")

def kernel(p):
    fig,axs=plt.subplots(2,2,figsize=(11.6,8))
    table(axs[0,0],p,"kernel_rref","A 的 RREF：讀出自由變數")
    table(axs[0,1],p,"N","核的基底 N")
    table(axs[1,0],p,"B",f"B = NC；rank B = {p['info']['rank_B']}")
    table(axs[1,1],p,"AB","直接相乘得到 AB")
    return finish(fig,f"核有 {p['info']['nullity']} 個自由方向；B 有 {p['info']['B_columns']} 欄")

def zero_pair(p):
    fig,axs=plt.subplots(2,2,figsize=(10.8,7.5))
    for ax,key,title in zip(axs.flat,["A","B","AB","BA"],["A","B",f"AB；rank = {e(p,'rank_pair')[0][0]}",f"BA；rank = {e(p,'rank_pair')[0][1]}"]):table(ax,p,key,title)
    return finish(fig,"同一對矩陣，交換順序後重新看乘積")

def trace(p):
    fig,axs=plt.subplots(1,3,figsize=(12.2,4.8))
    table(axs[0],p,"trace_terms","同一批 a(i,k)b(k,i) 乘積")
    table(axs[1],p,"AB","AB：先把每列加總",diagonal=True)
    table(axs[2],p,"BA","BA：先把每欄加總",diagonal=True)
    return finish(fig,f"兩種加總順序，跡都是 {e(p,'traces')[0][0]}")

def cycle(p):
    fig,axs=plt.subplots(1,4,figsize=(13,4.7))
    keys=["ABC","BCA","CAB","BAC"] if "BAC" in p["exact"] else ["A","ABC","BCA","CAB"]
    for ax,key in zip(axs,keys):table(ax,p,key,("輸入 A" if key=="A" else key),diagonal=(key!="A"))
    title="循環排列的跡："+", ".join(e(p,"cyclic_traces")[0])
    if "noncyclic_trace" in p["exact"]:title+="；BAC 的跡："+e(p,"noncyclic_trace")[0][0]
    return finish(fig,title)

def unit(p):
    fig,axs=plt.subplots(2,2,figsize=(11.4,7.7));r=p["info"]["r"];s=p["info"]["s"]
    for ax,key,title in zip(axs.flat,["E","B","EB","BE"],[f"E({r},{s})","原矩陣 B",f"左乘：第 {s} 列搬到第 {r} 列",f"右乘：第 {r} 欄搬到第 {s} 欄"]):table(ax,p,key,title)
    return finish(fig,"矩陣單位把指定列或欄留下來，其餘清成零")

def unit_product(p):
    fig,axs=plt.subplots(1,3,figsize=(11.8,4.7))
    for ax,key,title in zip(axs,["A","B","AB"],["第一個矩陣單位","第二個矩陣單位","相乘結果"]):table(ax,p,key,title)
    info=p["info"]
    return finish(fig,f"中間編號 {info['s']} 與 {info['t']} "+("接得上" if info["connect"] else "不同，乘積為零"))

def symmetric(p):
    fig,axs=plt.subplots(2,3,figsize=(12.8,7.5))
    for ax,key,title in zip(axs.flat,["A","B","AB","BA","AB_transpose","commutator"],["A：對稱","B：對稱","AB","BA","AB 的轉置","AB − BA"]):table(ax,p,key,title)
    return finish(fig,"AB "+("對稱，兩者可交換" if p["info"]["AB_symmetric"] else "不對稱，兩者不可交換"))

def polynomial(p):
    fig,axs=plt.subplots(1,4,figsize=(13,4.8))
    for ax,key,title in zip(axs,["A","B","AB","commutator"],["對稱矩陣 A","B 是 A 的多項式","AB","AB − BA = 0"]):table(ax,p,key,title)
    return finish(fig,"由同一個 A 的冪組成，乘法順序可以交換")

RENDERERS={"product":product,"composition":composition,"diagonal":diagonal,"scaling":scaling,"triangle":triangle,"powers":powers,"kernel":kernel,"zero_pair":zero_pair,"trace":trace,"cycle":cycle,"unit":unit,"unit_product":unit_product,"symmetric":symmetric,"polynomial":polynomial}
META=[
("01-entry","entry","product","每個結果都保留了逐項乘積；先看同一欄的輸入，再看 A 如何組合它。","A、B、AB 及每個元素的逐項乘積表。"),
("02-source58","source58","composition","原題的 A 轉半圈、B 對 x 軸反射；合起來得到對 y 軸反射。","同一個輸入先 A 後 B 與先 B 後 A 的箭頭比較。"),
("03-order","order","composition","換成旋轉 90 度與水平拉長兩倍，兩條路徑落在不同位置。","旋轉與不等向伸縮交換順序後，輸出向量不同。"),
("04-rotation45","rotation45","composition","把旋轉角改成 45 度、鏡射軸改成 30 度，仍可沿中間向量讀出乘法順序。","兩種旋轉與反射順序的實際輸入、中間與輸出箭頭。"),
("05-diagonal","diagonal","diagonal","第二個對角位置含零，所以乘積的第二個對角位置也為零。","兩個三乘三對角矩陣及其逐項對角乘積。"),
("06-scaling","row_column_scaling","scaling","左乘管每一列，右乘管每一欄；右側倍數為零時，整欄都變成零。","原二乘三矩陣與左縮放、右縮放、兩側縮放的結果。"),
("07-lower","lower","triangle","右上角每一項至少碰到一個零；深色標記列出真正可能留下的中間編號。","兩個下三角矩陣、乘積與各位置允許的 k 編號。"),
("08-upper","upper","triangle","上三角把不等式反過來：允許的 k 落在列號與欄號之間。","兩個上三角矩陣、乘積與允許乘積項的位置。"),
("09-mixed","mixed","product","一個下三角、一個上三角相乘，兩側都可能出現非零元素。","混合上下三角矩陣的乘積與全部逐項相乘結果。"),
("10-strict","strict","powers","對角線也清零後，每乘一次就少掉一條可能傳遞的路；四維例子在第四次冪歸零。","嚴格上三角矩陣、各次冪的 rank，以及第四次冪零矩陣。"),
("11-source62","source62","kernel","兩個自由變數各開一次，就得到兩個核方向；把它們排成 B，AB 直接歸零。","原題 A 的 RREF、核基底 N、B 與 AB。"),
("12-kernel-mixed","kernel_mixed","kernel","重新組合兩個核方向，只要組合矩陣可逆，B 的兩欄仍獨立。","核基底乘上可逆 C 後的新 B，其 rank 為二且 AB 為零。"),
("13-kernel-singular","kernel_singular","kernel","C 的第二欄變成第一欄兩倍，B 也跟著只剩一個獨立方向；零乘積照樣成立。","奇異 C 形成 rank 一的 B，同時保留 AB 為零。"),
("14-source63","source63","zero_pair","B 的像落在 A 的核裡，所以 AB 為零；反向的 BA 留下一個方向。","二乘二反例中 AB 為零矩陣、BA 的 rank 為一。"),
("15-zero3","zero3","zero_pair","把同一個二維構造放進三維，兩個乘積的 rank 差異仍保留下來。","三乘三的 AB 為零、BA 非零構造。"),
("16-trace","trace","trace","AB 的對角線先按列加，BA 的對角線先按欄加，總和使用的是同一批數。","乘積項表、二乘二 AB 與三乘三 BA，對角線突出顯示。"),
("17-trace-cycle","trace_cycle","cycle","循環移動因子保留跡；交換 A、B 的位置，這個例子的跡就改變。","ABC、BCA、CAB 的跡皆為一，BAC 的跡為零。"),
("18-unit","unit","unit","E₁₃ 左乘把第三列搬到第一列；右乘則把第一欄搬到第三欄。","矩陣單位 E13、原矩陣及左右乘的列欄搬移結果。"),
("19-unit-connect","unit_connect","unit_product","第一個的欄號接上第二個的列號，乘積就留下外側那一對編號。","E12 乘 E23 得到 E13。"),
("20-unit-miss","unit_miss","unit_product","中間編號對不上，每一個乘積項都含零，最後整張矩陣歸零。","E12 乘 E31 得到零矩陣。"),
("21-symmetric","symmetric_counter","symmetric","A、B 各自對稱，AB 的兩個非對角元素卻不同；轉置後正好換成 BA。","對稱 A、B 的乘積、反序乘積、轉置及交換子。"),
("22-polynomial","symmetric_commute","polynomial","令 B=A²+I，A 與 B 由同一組冪組成，交換子為零，AB 也對稱。","對稱 A、多項式 B、對稱乘積 AB 與零交換子。")
]
def build(data_path,out,asset_dir):
    data=json.loads(Path(data_path).read_text(encoding="utf-8"));out=Path(out);asset_dir=Path(asset_dir)
    out.mkdir(parents=True,exist_ok=True);asset_dir.mkdir(parents=True,exist_ok=True);manifest=[]
    for name,case,renderer,caption,alt in META:
        fig=RENDERERS[renderer](data["cases"][case])
        png=out/(name+".png");webp=asset_dir/(name+".webp")
        fig.savefig(png,dpi=145,bbox_inches="tight");plt.close(fig)
        with Image.open(png) as im:
            w,h=im.size;im.convert("RGB").save(webp,format="WEBP",quality=94,method=6)
        manifest.append(dict(name=name,case=case,renderer=renderer,path=webp.as_posix(),native_path=png.as_posix(),kind="computed_figure",width=w,height=h,caption=caption,alt=alt,data_path=str(data_path).replace("\\","/")))
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(figures=len(manifest),manifest=(out/"manifest.json").as_posix()),ensure_ascii=False))
    return manifest
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--data",default="experiments/output/matrix-products-exercises-2021/main/calculations.json");ap.add_argument("--out",default="experiments/output/matrix-products-exercises-2021/main/figures");ap.add_argument("--assets",default="assets/diagrams/matrix-products-exercises-2021");x=ap.parse_args();build(x.data,x.out,x.assets)
