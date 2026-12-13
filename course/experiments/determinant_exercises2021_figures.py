"""Determinant diagrams built from the saved exact experiment packets."""
from pathlib import Path
from fractions import Fraction
import argparse,json,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Polygon

LESSON="determinant-exercises-2021"
for name in ("Microsoft JhengHei","Noto Sans CJK TC","Microsoft YaHei","DejaVu Sans"):
    if any(f.name==name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"]=[name,"DejaVu Sans"];break
plt.rcParams.update({"axes.unicode_minus":False,"figure.facecolor":"#f6f8fc",
    "axes.facecolor":"white","font.size":14,"savefig.facecolor":"#f6f8fc"})
BLUE="#2166ac";RED="#c64a54";GREEN="#19836b";INK="#243449";GREY="#687789";GOLD="#bc7b16"

def load_cases(path):
    data=json.loads(Path(path).read_text(encoding="utf-8"));out={}
    for name,p in data["cases"].items():
        out[name]={"kind":p["kind"],"info":p["info"],
            "matrices":{k:np.array([[float(Fraction(x)) for x in row] for row in v["values"]],float).reshape(v["shape"]) for k,v in p["matrices"].items()},
            "labels":{k:v["values"] for k,v in p["matrices"].items()}}
    return out

def from_packet(p):
    return {"kind":p["kind"],"info":p["info"],
        "matrices":{k:np.array(a.tolist(),float).reshape(a.rows,a.cols) for k,a in p["matrices"].items()},
        "labels":{k:[[str(a[r,c]) for c in range(a.cols)] for r in range(a.rows)] for k,a in p["matrices"].items()}}

def canvas(title,rows=1,cols=3,figsize=None):
    fig,axs=plt.subplots(rows,cols,figsize=figsize or (5.2*cols,4.8*rows),squeeze=False)
    fig.suptitle(title,fontsize=22,fontweight="bold",color=INK,y=.975)
    fig.subplots_adjust(left=.045,right=.97,bottom=.14 if rows==1 else .09,
        top=.80 if rows==1 else .88,wspace=.25,hspace=.45)
    return fig,axs.ravel()

def footer(fig,text):
    fig.text(.5,.025,text,ha="center",va="bottom",fontsize=14,color=INK)

def matrix(ax,d,key,title=None):
    a=d["matrices"][key];ax.axis("off");ax.set_title(title or key,fontsize=16,color=INK,pad=12)
    if not a.size:
        ax.text(.5,.5,f"{a.shape[0]} × {a.shape[1]}\n空矩陣",ha="center",va="center",color=GREY,fontsize=17);return
    labels=d["labels"].get(key,[[f"{v:g}" for v in row] for row in a])
    size=min(18,78/max(4,a.shape[1]),125/max(6,a.shape[0]))
    tab=ax.table(cellText=labels,cellLoc="center",bbox=[.02,.13,.96,.72])
    tab.auto_set_font_size(False);tab.set_fontsize(size)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor("#cdd8e5");cell.set_linewidth(.8)
        cell.set_facecolor("#eaf2fb" if a[r,c]!=0 else "#f5f7fa")
        cell.get_text().set_color(BLUE if a[r,c]!=0 else GREY)
    ax.text(.5,.025,f"{a.shape[0]} × {a.shape[1]}",ha="center",fontsize=12,color=GREY)

def mats(d,keys,title,titles=None,note=""):
    rows=math.ceil(len(keys)/3);cols=min(3,len(keys))
    fig,axs=canvas(title,rows,cols)
    for ax,k,t in zip(axs,keys,titles or keys):matrix(ax,d,k,t)
    for ax in axs[len(keys):]:ax.axis("off")
    footer(fig,note);return fig

def axes2(ax,title,lim):
    ax.set_title(title,fontsize=16,pad=12,color=INK)
    ax.axhline(0,color="#bbc5d2",lw=1);ax.axvline(0,color="#bbc5d2",lw=1)
    ax.grid(alpha=.18);ax.set_aspect("equal");ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim)

def area_panel(ax,a,title,first_offset=(8,10)):
    v=np.array([[0,0],a[:,0],a[:,0]+a[:,1],a[:,1],[0,0]])
    lim=max(1,float(np.max(np.abs(v))))*1.35
    axes2(ax,title,lim)
    ax.add_patch(Polygon(v,closed=True,facecolor=BLUE,edgecolor=BLUE,alpha=.16))
    for col,color,label,offset in [(0,BLUE,"第一欄",first_offset),(1,RED,"第二欄",(8,-20))]:
        ax.annotate("",xy=a[:,col],xytext=(0,0),arrowprops={"arrowstyle":"->","lw":2.7,"color":color})
        ax.annotate(label,xy=a[:,col],xytext=offset,textcoords="offset points",color=color,fontsize=12,
            bbox={"facecolor":"white","edgecolor":"none","alpha":.88,"pad":2})
    ax.plot(v[:,0],v[:,1],color=BLUE,lw=1.7)

def area(d):
    fig,axs=canvas("行列式同時記錄面積倍率與方向",cols=2,figsize=(12,5.2))
    area_panel(axs[0],np.eye(2),"原本的單位正方形")
    area_panel(axs[1],d["matrices"]["A"],"兩個欄向量張出的平行四邊形")
    i=d["info"];direction={1:"方向保持",-1:"方向反轉",0:"面積壓成零"}[int(i["orientation"])]
    footer(fig,f"det(A) = {i['det']}；面積 = {i['area']}；{direction}")
    return fig

def row_operations(d):
    i=d["info"];keys=sorted(k for k in d["matrices"] if k.startswith("state_"))
    labels=["原矩陣"]
    for op in i["operations"]:
        r=op["row"]+1
        if op["kind"]=="swap":s=f"交換第 {r}、{op['other']+1} 列"
        elif op["kind"]=="scale":s=f"第 {r} 列乘 {op['factor']}"
        else:s=f"第 {r} 列加 {op['factor']} 倍第 {op['other']+1} 列"
        labels.append(s)
    ds=d["labels"]["determinants"]
    labels=[a+"\ndet = "+ds[j][0] for j,a in enumerate(labels)]
    return mats(d,keys,"每一種列運算，對應一個行列式倍率",labels,
        f"累積倍率 = {i['multiplier']}；{i['det_A']} × {i['multiplier']} = {i['det_final']}")

def multilinear(d):
    i=d["info"]
    return mats(d,["A_u","A_v","combined"],"其餘列固定，改寫其中一列",
        ["放入 u","放入 v",f"放入 {i['alpha']}u + ({i['beta']})v"],
        f"det = {i['alpha']} × ({i['det_u']}) + ({i['beta']}) × ({i['det_v']}) = {i['det_combined']}")

def scaling(d):
    i=d["info"]
    return mats(d,["A","one_row","all_rows"],"一列乘倍率，與所有列都乘倍率",
        ["原矩陣 A",f"第 {int(i['row_index'])+1} 列乘 {i['scale']}",f"整個矩陣乘 {i['scale']}"],
        f"原 det = {i['det_A']}；單列 det = {i['det_one']}；全部 {i['n']} 列的 det = {i['det_all']}")

def triangular(d):
    i=d["info"];keys=["A","diagonal"]
    return mats(d,keys,"三角矩陣沿對角線相乘",
        ["上三角矩陣","對角線數值"],f"對角線乘積 = {i['diagonal_product']} = det(A)；零對角也適用")

def elimination(d):
    i=d["info"];keys=sorted(k for k in d["matrices"] if k.startswith("state_"))
    ds=d["labels"]["determinants"];titles=[f"第 {j} 步\ndet = {ds[j][0]}" for j in range(len(keys))]
    return mats(d,keys,"消去到三角形，再補回交換列的負號",titles,
        f"交換 {i['swaps']} 次；det(A) = (-1)^{i['swaps']} × ({i['diagonal_product']}) = {i['det_A']}")

def cofactor(d):
    i=d["info"];fig,axs=canvas("沿選定的一列，逐項展開行列式")
    matrix(axs[0],d,"A",f"第 {int(i['row_index'])+1} 列")
    matrix(axs[1],d,"cofactors","各位置的餘因子")
    matrix(axs[2],d,"terms","元素 × 餘因子")
    footer(fig,f"所有項相加 = {i['sum']} = det(A)");return fig

def product(d):
    i=d["info"]
    return mats(d,["A","B","AB"],"先做 B，再做 A：行列式倍率相乘",
        ["A","B","AB"],f"det(A) = {i['det_A']}；det(B) = {i['det_B']}；det(AB) = {i['det_AB']}")

def addition(d):
    i=d["info"]
    fig=mats(d,["A","cross_AB","cross_BA","B","sum","terms"],
        "兩列都相加，展開後會出現四項",
        ["A","上列取 A、下列取 B","上列取 B、下列取 A","B","A+B","四項的行列式"],
        f"det(A+B) = {i['det_sum']}；det(A)+det(B) = {i['sum_of_dets']}；交叉項之和 = {i['cross_sum']}")
    return fig

def inverse_power(d):
    i=d["info"]
    return mats(d,["A","inverse","power"],"反矩陣取倒數，次方連乘倍率",
        ["A","A 的反矩陣",f"A 的 {i['exponent']} 次方"],
        f"det(A) = {i['det_A']}；反矩陣 det = {i['det_inverse']}；次方 det = {i['det_power']}")

def transpose(d):
    i=d["info"]
    return mats(d,["A","transpose"],"轉置改變排列方向，保留行列式",
        ["A","A 的轉置"],f"det(A) = {i['det_A']}；det(Aᵀ) = {i['det_transpose']}")

def block_swap(d):
    i=d["info"]
    return mats(d,["P","final"],"兩塊單位矩陣換位置",
        [f"上 {i['m']} 列、下 {i['n']} 列","交換後的單位矩陣"],
        f"{i['m']} × {i['n']} = {i['swap_count']} 次相鄰交換；det(P) = {i['det']}")

def block_path(d):
    i=d["info"];orders=d["matrices"]["orders"].astype(int)
    selected=list(range(len(orders))) if len(orders)<=13 else list(range(0,len(orders),int(i["m"])))
    data=orders[selected];cols=data.shape[1]
    fig,axs=canvas("每次相鄰交換，行列式就翻一次號",cols=1,
        figsize=(max(10,cols*1.25),max(5.6,len(selected)*.52+2)))
    ax=axs[0];ax.axis("off")
    rows=[]
    signs=d["labels"]["signs"]
    for k,row in zip(selected,data):rows.append([str(k)]+[str(x+1) for x in row]+[signs[k][0]])
    tab=ax.table(cellText=rows,colLabels=["步數"]+[f"位置 {j+1}" for j in range(cols)]+["det"],
        cellLoc="center",bbox=[0,.04,1,.95])
    tab.auto_set_font_size(False);tab.set_fontsize(min(16,110/(cols+2)))
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor("#d1dbe8")
        if r==0:cell.set_facecolor("#dce8f6")
        elif 1<=c<=cols:
            original=data[r-1,c-1];cell.set_facecolor("#e8f1fb" if original<int(i["m"]) else "#e4f3eb")
        else:cell.set_facecolor("white")
    note="每格是原始列編號；" + ("列出每次相鄰交換" if len(selected)==len(orders) else "列出每搬完一整列的狀態")
    footer(fig,note+f"；總共 {i['swap_count']} 次，最後 det = 1")
    return fig

def permutation(d):
    i=d["info"]
    return mats(d,["P","order","inversion_pairs"],"數逆序對，就能判斷置換的正負號",
        ["置換矩陣","每列的 1 所在欄（從 0 起算）","逆序位置配對（從 0 起算）"],
        f"逆序對 {i['inversions']} 組；det(P) = (-1)^{i['inversions']} = {i['det']}")

def similarity(d):
    i=d["info"]
    return mats(d,["A","B","similar"],"換了座標，行列式保留",
        ["A","換座標矩陣 B","B⁻¹AB"],
        f"det(B⁻¹) × det(A) × det(B) = ({i['det_inverse_B']}) × ({i['det_A']}) × ({i['det_B']}) = {i['det_similar']}")

def diagonalization(d):
    i=d["info"]
    return mats(d,["P","D","A"],"對角化把行列式化成一串乘積",
        ["P","對角矩陣 D","A = PDP⁻¹"],f"det(D) = {i['det_D']} = det(A)")

def nilpotent(d):
    i=d["info"];keys=[f"power_{k:02d}" for k in range(1,int(i["n"])+1)]
    return mats(d,keys,"冪零矩陣：反覆作用後走到零",
        [f"A 的 {k} 次方" for k in range(1,int(i["n"])+1)],
        f"第一次變成零矩陣：第 {i['nilpotency_index']} 次方；det(A) = {i['det']}")

def powers(d):
    i=d["info"];keys=[f"power_{k:02d}" for k in range(1,min(int(i["steps"]),6)+1)]
    return mats(d,keys,"逐次計算矩陣冪",
        [f"A 的 {k} 次方" for k in range(1,len(keys)+1)],
        f"det(A) = {i['det_A']}；前 {i['steps']} 次正整數冪中出現零矩陣：{'有' if i['zero_power_within_range'] else '沒有'}")

def orthogonal(d):
    i=d["info"];fig,axs=canvas("正交矩陣保留長度，行列式可正可負",cols=2,figsize=(12,5.3))
    area_panel(axs[0],d["matrices"]["Q"],"欄向量保持互相垂直")
    matrix(axs[1],d,"gram","QᵀQ")
    footer(fig,f"det(Q) = {i['det']}；"+("包含反射" if i["reflection"] else "旋轉"))
    return fig

def shear(d):
    i=d["info"];fig,axs=canvas("面積保持時，角度仍可以改變",cols=2,figsize=(12,5.3))
    area_panel(axs[0],d["matrices"]["A"],f"剪切量 = {i['amount']}",first_offset=(8,-24))
    matrix(axs[1],d,"gram","AᵀA")
    footer(fig,f"det(A) = 1；兩欄內積 = {i['column_dot']}；正交矩陣：{'是' if i['orthogonal'] else '否'}")
    return fig

def skew(d):
    i=d["info"]
    return mats(d,["A","transpose","kernel"],"三階反對稱矩陣必有零方向",
        ["A","Aᵀ = -A","核空間的一組基底"],
        f"det(A) = {i['det']}；rank(A) = {i['rank']}；核空間維度 = {d['matrices']['kernel'].shape[1]}")

def skew_blocks(d):
    i=d["info"]
    return mats(d,["A","block_determinants","kernel"],"偶數階反對稱矩陣，看各塊的實際倍率",
        ["A","各個二階塊的行列式","核空間的一組基底"],
        f"det(A) = {i['det']}；rank(A) = {i['rank']}；"+("可逆" if i["invertible"] else "奇異"))

def skew_pair(d,other):
    fig,axs=canvas("偶數階同時容得下可逆與奇異兩種情況",cols=2,figsize=(12,5))
    matrix(axs[0],d,"A",f"det = {d['info']['det']}；rank = {d['info']['rank']}")
    matrix(axs[1],other,"A",f"det = {other['info']['det']}；rank = {other['info']['rank']}")
    footer(fig,"每個二階塊 [[0,a],[-a,0]] 的行列式是 a²");return fig

def parameter(d):
    i=d["info"];fig,axs=canvas("從行列式找出奇異的參數值",cols=2,figsize=(12,5.2))
    matrix(axs[0],d,"A",f"c = {i['c']}")
    matrix(axs[1],d,"kernel","核空間的一組基底")
    footer(fig,f"det(A(c)) = -3c-9；本例 det = {i['det']}，rank = {i['rank']}");return fig

def generalized_block(d):
    i=d["info"]
    return mats(d,["A","P","right_factor"],"換位的負號，再乘上兩塊自己的行列式",
        ["分塊矩陣","換位矩陣 P","右乘的區塊對角矩陣"],
        f"det(A) = (-1)^({i['m']}×{i['n']}) × ({i['det_C']}) × ({i['det_D']}) = {i['det']}")

RENDERERS={name:globals()[name] for name in [
    "area","row_operations","multilinear","scaling","triangular","elimination","cofactor","product",
    "addition","inverse_power","transpose","block_swap","block_path","permutation","similarity",
    "diagonalization","nilpotent","powers","orthogonal","shear","skew","skew_blocks","parameter","generalized_block"]}

FIGURES=[
("01-oriented-area","area_positive","area","兩個欄向量張出面積 5 的平行四邊形，行列式的正號表示方向保持。"),
("02-row-operations","row_operations","row_operations","每一步都保存實際矩陣；交換、縮放與加列倍數對應不同的倍率。"),
("03-one-row-linearity","multilinear","multilinear","只改一列時，線性組合可以拆成兩個行列式。"),
("04-one-row-versus-all","scaling","scaling","二階矩陣全部乘負一，會累積兩個負號。"),
("05-triangular","triangular","triangular","上三角矩陣的行列式由對角線三個數直接相乘。"),
("06-zero-diagonal","triangular_zero","triangular","對角線包含零時，對角線乘積與行列式一同為零。"),
("07-elimination","elimination","elimination","先交換列取得非零主元，再逐步消去到上三角。"),
("08-cofactor","cofactor","cofactor","沿第一列展開，把元素乘上對應餘因子後相加。"),
("09-product","product","product","先做 B 再做 A，兩段的有向面積倍率相乘。"),
("10-addition-cross-terms","addition","addition","I₂+I₂ 的行列式是 4；兩個交叉項補上了單純相加所少的部分。"),
("11-inverse-power","inverse_power","inverse_power","反矩陣的行列式取倒數，連乘三次則把行列式乘三次。"),
("12-transpose","transpose","transpose","同一個矩陣轉置後，行列式保留原值。"),
("13-block-swap","block_3_2","block_swap","m=3、n=2 的換位矩陣，總共需要六次相鄰交換。"),
("14-block-swap-steps","block_3_2","block_path","每一列數字記錄當下的原始列順序，旁邊的行列式逐步翻號。"),
("15-permutation","permutation","permutation","四階置換用逆序對數量決定正負號。"),
("16-similarity","similarity","similarity","換座標前後的矩陣不同，行列式相同。"),
("17-diagonalization","diagonalization","diagonalization","對角線上的 2 與 5 相乘，得到原矩陣的行列式 10。"),
("18-nilpotent","nilpotent","nilpotent","鏈上的權重逐次相乘，第四次作用後成為零矩陣。"),
("19-singular-powers","singular_not_nilpotent","powers","diag(1,0) 每次冪仍是自己，提供行列式為零而非冪零的例子。"),
("20-orthogonal","reflection","orthogonal","正交矩陣的反射例子，長度與直角保留，行列式為負一。"),
("21-shear","shear","shear","剪切的行列式為 1，但兩欄內積不是零。"),
("22-skew-odd","skew_odd","skew","三階反對稱矩陣的核空間提供一個實際被送到零的方向。"),
("23-skew-even","skew_even_invertible","skew_pair","二個二階反對稱塊都可逆時，整體可逆；把其中一塊設成零就得到奇異例子。"),
("24-parameter","parameter_root","parameter","官方補充例子在 c=-3 時，行列式為零，核空間出現一個方向。"),
("25-generalized-block","generalized_block","generalized_block","把單位矩陣換成一般方塊後，原本的換位符號再乘上兩塊的行列式。")
]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",default="output/"+LESSON+"/main/results.json")
    parser.add_argument("--out",default="assets/diagrams/"+LESSON)
    args=parser.parse_args();cases=load_cases(args.data);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for name,case,renderer,caption in FIGURES:
        fig=skew_pair(cases[case],cases["skew_even_singular"]) if renderer=="skew_pair" else RENDERERS[renderer](cases[case])
        path=out/(name+".png");fig.savefig(path,dpi=110);plt.close(fig)
        manifest.append({"id":name,"case":case,"renderer":renderer,"path":path.as_posix(),
            "caption":caption,"alt":caption,"data":args.data})
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"status":"rendered","figures":len(manifest),"manifest":str(out/"manifest.json")},ensure_ascii=False))

if __name__=="__main__":main()
