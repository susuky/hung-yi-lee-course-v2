"""Figures from saved exact calculations; no core calculation is repeated."""
from pathlib import Path
import argparse,json
from fractions import Fraction
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

LESSON="matrix-rank-transpose-exercises-2021"
for name in ("Microsoft JhengHei","Noto Sans CJK TC","Microsoft YaHei","DejaVu Sans"):
    if any(f.name==name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"]=[name,"DejaVu Sans"];break
plt.rcParams.update({"axes.unicode_minus":False,"figure.facecolor":"#f6f8fc","axes.facecolor":"white","font.size":14,"savefig.facecolor":"#f6f8fc"})
BLUE="#2166ac";RED="#c64a54";GREEN="#19836b";INK="#243449";GREY="#687789"

def load_cases(path):
    d=json.loads(Path(path).read_text(encoding="utf-8"));out={}
    for name,p in d["cases"].items():
        out[name]={"kind":p["kind"],"info":p["info"],
            "matrices":{k:np.array([[float(Fraction(x)) for x in row] for row in v["values"]],float).reshape(v["shape"]) for k,v in p["matrices"].items()},
            "labels":{k:v["values"] for k,v in p["matrices"].items()}}
    return out

def from_packet(p):
    return {"kind":p["kind"],"info":p["info"],
        "matrices":{k:np.array(a.tolist(),float).reshape(a.rows,a.cols) for k,a in p["matrices"].items()},
        "labels":{k:[[str(a[r,c]) for c in range(a.cols)] for r in range(a.rows)] for k,a in p["matrices"].items()}}

def canvas(title,rows=1,cols=3,figsize=None):
    fig,axes=plt.subplots(rows,cols,figsize=figsize or (5.0*cols,4.5*rows),squeeze=False)
    fig.suptitle(title,fontsize=22,fontweight="bold",color=INK,y=.975)
    fig.subplots_adjust(left=.035,right=.975,bottom=.10,top=.82 if rows==1 else .88,wspace=.18,hspace=.50)
    return fig,axes.ravel()

def matrix(ax,d,key,title=None,color=BLUE):
    a=d["matrices"][key];ax.axis("off")
    ax.set_title(title or key,fontsize=16,color=INK,pad=14)
    if a.shape[0]==0 or a.shape[1]==0:
        ax.text(.5,.5,f"{a.shape[0]} × {a.shape[1]}\n空矩陣",ha="center",va="center",fontsize=18,color=GREY)
        return
    labels=d["labels"].get(key,[[f"{v:g}" for v in row] for row in a])
    size=min(18,74/max(a.shape[1],4),110/max(a.shape[0],6))
    t=ax.table(cellText=labels,cellLoc="center",bbox=[.02,.16,.96,.69])
    t.auto_set_font_size(False);t.set_fontsize(size)
    for (r,c),cell in t.get_celld().items():
        cell.set_edgecolor("#ccd6e2");cell.set_linewidth(.8)
        cell.set_facecolor("#eaf2fb" if a[r,c]!=0 else "#f5f7fa")
        cell.get_text().set_color(color if a[r,c]!=0 else GREY)
    ax.text(.5,.04,f"{a.shape[0]} × {a.shape[1]}",ha="center",va="center",fontsize=12,color=GREY)

def footer(fig,text):
    fig.text(.5,.025,text,ha="center",va="bottom",fontsize=14,color=INK,wrap=True)

def three(d,keys,titles,title,note):
    fig,axs=canvas(title)
    for ax,key,t in zip(axs,keys,titles):matrix(ax,d,key,t)
    footer(fig,note);return fig

def left(d):
    i=d["info"]
    note=f"rank(A) = {i['rank_A']}；rank(PA) = {i['rank_product']}；P "+("可逆" if i["invertible"] else "為奇異矩陣")
    return three(d,["A","P","PA"],["原矩陣 A","左乘矩陣 P","乘積 PA"],"左乘後，追蹤秩有沒有改變",note)

def right(d):
    i=d["info"]
    return three(d,["A","Q","AQ"],["原矩陣 A","右乘矩陣 Q","乘積 AQ"],"右乘會重新組合 A 的欄",
        f"rank(A) = {i['rank_A']}；rank(AQ) = {i['rank_product']}；Q "+("可逆" if i["invertible"] else "為奇異矩陣"))

def product(d):
    i=d["info"]
    return three(d,["A","B","AB"],["A","B","AB"],"乘積保留下來的方向",
        f"rank(A) = {i['rank_A']}，rank(B) = {i['rank_B']}，rank(AB) = {i['rank_AB']}；上界 = {i['upper_bound']}")

def zero_rows(d):
    i=d["info"]
    return three(d,["R","B","RB"],["R：底部保留零列","B","RB"],"零列留下來，非零列還可能互相依賴",
        f"RB 有 {i['nonzero_rows_RB']} 個非零列，rank(RB) = {i['rank_RB']}")

def axes2(ax,title,lim=3):
    ax.set_title(title,fontsize=16,pad=12,color=INK)
    ax.axhline(0,color="#b0bac7",lw=1);ax.axvline(0,color="#b0bac7",lw=1)
    ax.set_aspect("equal");ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim);ax.grid(alpha=.18)

def arrow(ax,v,label,color,offset=(6,8)):
    v=np.asarray(v).reshape(-1)
    if len(v)!=2:return
    ax.annotate("",xy=v,xytext=(0,0),arrowprops={"arrowstyle":"->","lw":2.6,"color":color})
    ax.annotate(label,xy=v,xytext=offset,textcoords="offset points",fontsize=12,color=color)

def geometry(d):
    m,i=d["matrices"],d["info"]
    if m["A"].shape[1]!=2 or m["A"].shape[0]!=2:return product(d)
    lim=max(2.0,float(np.max(abs(m["B"]))) if m["B"].size else 0,float(np.max(abs(m["AB"]))) if m["AB"].size else 0)*1.5
    fig,axs=canvas("B 送來的方向，會不會被 A 壓成零？",cols=2,figsize=(13,6))
    axes2(axs[0],"中間空間：im(B) 與 ker(A)",lim)
    for key,label,color in [("kernel_A","ker(A)",RED),("column_B","im(B)",BLUE)]:
        c=m[key]
        if c.shape[1]==1:
            v=c[:,0];v=v/max(np.linalg.norm(v),1e-12);t=np.array([-lim,lim])
            axs[0].plot(v[0]*t,v[1]*t,color=color,lw=3,label=label)
        elif c.shape[1]==2:
            axs[0].text(.04,.93 if key=="kernel_A" else .85,label+" = 整個平面",transform=axs[0].transAxes,color=color,fontsize=12)
        else:
            axs[0].scatter([0],[0],color=color,s=45,label=label+" = {0}")
    handles,labels=axs[0].get_legend_handles_labels()
    if handles:axs[0].legend(handles,labels,loc="lower left",fontsize=11)
    axes2(axs[1],"輸出空間：AB 的欄向量",lim)
    for j in range(min(m["AB"].shape[1],4)):
        v=m["AB"][:,j]
        if np.linalg.norm(v)==0:
            axs[1].scatter([0],[0],s=50,color=GREEN)
            axs[1].annotate(f"第 {j+1} 欄 = 0",(0,0),xytext=(8,10+18*j),textcoords="offset points",fontsize=12,color=GREEN)
        else:arrow(axs[1],v,f"第 {j+1} 欄",GREEN,(8,8+17*j))
    footer(fig,f"im(B) 維度 {i['rank_B']} − 被 A 消去的維度 {i['lost_dimension']} = rank(AB) {i['rank_AB']}")
    return fig

def transpose(d):
    i=d["info"];fig,axs=canvas("轉置前後，獨立方向的數量相同",rows=2,cols=2,figsize=(13,9))
    for ax,key,title in zip(axs,["A","R","R_T","R_T_rref"],["A","A 的 RREF","R 的轉置","Rᵀ 再消去"]):matrix(ax,d,key,title)
    footer(fig,f"rank(A) = rank(Aᵀ) = {i['rank']}");return fig

def nullities(d):
    i=d["info"];fig,axs=canvas("秩相同，核空間的維度取決於輸入有幾維",rows=2,cols=2,figsize=(13,9))
    for ax,key,title in zip(axs,["A","A_T","A_kernel","A_T_kernel"],["A","Aᵀ","ker(A) 的基底","ker(Aᵀ) 的基底"]):matrix(ax,d,key,title)
    footer(fig,f"A：{i['columns']} − {i['rank']} = {i['nullity_A']}；Aᵀ：{i['rows']} − {i['rank']} = {i['nullity_A_T']}")
    return fig

def prefix(d):
    i=d["info"];fig,axs=canvas("RREF 的前綴欄，保留原來的主元結構",rows=2,cols=2,figsize=(13,8.8))
    for ax,key,title in zip(axs,["R","prefix","suffix","suffix_rref"],["完整 RREF","取前 "+str(i["split"])+" 欄","其餘欄","其餘欄重新消去"]):matrix(ax,d,key,title)
    footer(fig,f"前綴的 rank = {i['rank_prefix']}；完整矩陣的 rank = {i['rank_R']}；後綴原樣是 RREF：{i['suffix_is_rref']}")
    return fig

def right_solve(d):
    fig,axs=canvas("先消去轉置，再把右半邊轉回來",rows=2,cols=2,figsize=(14,9.4))
    for ax,key,title in zip(axs,["augmented","reduced","X","XB"],["[Bᵀ | Aᵀ]","消成 [I | Xᵀ]","X = AB⁻¹","乘回 XB = A"]):matrix(ax,d,key,title)
    footer(fig,"列運算左乘 (Bᵀ)⁻¹；右半邊因此是 (AB⁻¹)ᵀ。");return fig

def transform(d):
    i=d["info"]
    if i["full_row_rank"]:
        fig,axs=canvas("主元欄決定唯一的消去矩陣",rows=2,cols=2,figsize=(13,9))
        keys=["A","pivot_columns","unique_P","R"];titles=["原矩陣 A","原 A 的主元欄 C","P = C⁻¹","PA = R"]
        note="主元欄索引（從 1 起算）："+", ".join(str(x+1) for x in i["pivots"])
    else:
        fig,axs=canvas("縮放零列，得到同一個 R",rows=2,cols=3,figsize=(16,9))
        keys=["A","R","D","E","P2","P2A"];titles=["A","R","零列縮放 D","原消去矩陣 E","新的 P = DE","PA"]
        note=f"倍率 {i['scale']}；新 P 可逆：{i['P2_invertible']}；與 E 不同：{i['P2_distinct']}"
    for ax,key,title in zip(axs,keys,titles):matrix(ax,d,key,title)
    footer(fig,note);return fig

def family(d):
    i=d["info"];fig,axs=canvas("在消去矩陣裡加入左核方向",rows=2,cols=3,figsize=(16,9))
    for ax,key,title in zip(axs,["E","N","H","delta","P","PA"],["一個解 E","ker(Aᵀ) 的基底 N","自由係數 H","改動 HNᵀ","P = E + HNᵀ","PA 仍是 R"]):matrix(ax,d,key,title)
    footer(fig,f"自由係數共有 {i['family_dimension']} 個；目前 P 可逆：{i['invertible']}");return fig

def similarity(d):
    i=d["info"]
    return three(d,["A","P","B"],["A","換座標矩陣 P","B = P⁻¹AP"],"相似變換保存秩",
        f"rank(A) = {i['rank_A']}，rank(B) = {i['rank_B']}")

def similarity_transpose(d):
    fig,axs=canvas("取轉置後，新的換座標矩陣是 P⁻ᵀ",rows=2,cols=2,figsize=(13,9))
    for ax,key,title in zip(axs,["A_T","Q","B_T","transposed_similarity"],["Aᵀ","Q = P⁻ᵀ","Bᵀ","Q⁻¹ Aᵀ Q"]):matrix(ax,d,key,title)
    footer(fig,"(P⁻¹ A P)ᵀ = Pᵀ Aᵀ P⁻ᵀ");return fig

def symmetric(d):
    i=d["info"];fig,axs=canvas("兩個對稱矩陣相乘，檢查順序能否交換",rows=2,cols=3,figsize=(16,9))
    for ax,key,title in zip(axs,["A","B","AB","BA","AB_T","commutator"],["對稱 A","對稱 B","AB","BA","(AB)ᵀ","AB − BA"]):matrix(ax,d,key,title)
    footer(fig,f"AB = BA：{i['commute']}；AB 對稱：{i['product_symmetric']}");return fig

def scaling(d):
    i=d["info"]
    return three(d,["A","LA","AR"],["原矩陣 A","左乘：縮放各列","右乘：縮放各欄"],"左乘縮放各列，右乘縮放各欄",
        "列倍率 "+", ".join(i["left_factors"])+"；欄倍率 "+", ".join(i["right_factors"]))

def basis(d):
    i=d["info"]
    return three(d,["A","R","kernel"],["欄向量矩陣 A","RREF","係數核空間基底"],"欄獨立與生成整個輸出空間",
        f"{i['columns']} 個 {i['rows']} 維向量；rank = {i['rank']}；獨立：{i['independent_columns']}；生成整個空間：{i['spans_ambient']}")

def factor(d):
    i=d["info"]
    return three(d,["A","C","F"],["A","獨立原欄 C","每欄的係數 F"],"A = CF：把方向和係數分開",
        f"rank = {i['rank']}；C 的每一欄取自原 A，F 保存其餘欄的組合係數。")

def rectangular_inverse(d):
    i=d["info"];fig,axs=canvas("矩形矩陣，乘法順序決定單位矩陣的尺寸",rows=2,cols=2,figsize=(13,9))
    for ax,key,title in zip(axs,["A","B","AB","BA"],["A","B","AB","BA"]):matrix(ax,d,key,title)
    footer(fig,f"AB 是單位矩陣：{i['AB_identity']}；BA 是單位矩陣：{i['BA_identity']}");return fig

def transpose_product(d):
    keys=["AB_T","B_T_A_T"];titles=["(AB)ᵀ","BᵀAᵀ"]
    if "A_T_B_T" in d["matrices"]:keys.append("A_T_B_T");titles.append("AᵀBᵀ")
    fig,axs=canvas("轉置乘積時，左右順序會對調",cols=len(keys),figsize=(5*len(keys),4.8))
    for ax,key,title in zip(axs,keys,titles):matrix(ax,d,key,title)
    footer(fig,"共同的第 (i,j) 項，是 A 第 j 列與 B 第 i 欄的內積。");return fig

def two_sided(d):
    i=d["info"]
    return three(d,["A","P","PAQ"],["A","左側 P","PAQ"],"左右兩側的乘法，會留下多少秩？",
        f"左側可逆：{i['left_invertible']}；右側可逆：{i['right_invertible']}；rank {i['rank_A']} → {i['rank_output']}")

META=[
("01-left-invertible","left_invertible","left","可逆左乘把矩陣的列重新組合，秩由2保留為2。","A、可逆P與PA的精確矩陣"),
("02-singular-left","left_singular_preserves","left","這個奇異P保留了A真正用到的方向，所以秩仍為1。","奇異左乘矩陣保留一維欄空間的例子"),
("03-right-invertible","right_invertible","right","可逆右乘重新組合欄向量，原來的獨立方向都能找回。","A、可逆Q與AQ的精確矩陣"),
("04-zero-rows","zero_rows","zero_rows","RB有兩個非零列，但第二列是第一列的2倍，秩只有1。","R乘B之後的零列與相依非零列"),
("05-product-zero","product_zero","geometry","B送來的方向恰好落在A的核中，整個乘積成為零。","imB與kerA重合並使AB為零的二維圖"),
("06-product-survives","product_aligned","geometry","改動B送來的方向後，有一個方向穿過A，乘積的秩回到1。","imB離開kerA後AB留下非零方向"),
("07-rectangular-product","product_rectangular","product","矩形乘積也遵守同一個秩上界；每個元素由完整矩陣相乘求出。","矩形A、B與AB及三個秩"),
("08-transpose-rref","transpose_rectangular","transpose","把R轉置後再消去，前兩欄成為標準向量，秩仍為2。","A至R以及R轉置的逐段矩陣"),
("09-transpose-nullities","transpose_rectangular","nullities","A與Aᵀ的秩同為2；輸入分別有4維和3維，核的維度因此是2和1。","轉置前後的矩陣與各自核空間基底"),
("10-prefix","prefix","prefix","左側前綴本身仍是RREF；右側兩欄的首個主元是2，還要繼續正規化。","完整RREF、前綴與後綴重新消去的比較"),
("11-right-inverse-square","right_solve_square","right_solve","消去[Bᵀ Aᵀ]後，右半邊再轉置就是AB⁻¹，乘回B可得A。","以轉置增廣矩陣計算AB逆因子的四步"),
("12-right-inverse-rectangular","right_solve_rectangular","right_solve","A有兩列、B有三列時，轉置增廣法同樣得到2×3的解X。","矩形A右乘B逆矩陣的精確解"),
("13-unique-transform","unique_full_row","transform","A的第2、4欄形成可逆C，唯一的P正是C⁻¹。","非連續主元欄組成C並決定唯一消去矩陣"),
("14-nonunique-transform","nonunique","transform","R最後一列為零，把它乘2得到同一個R，消去矩陣則改成DE。","零列縮放產生不同消去矩陣的六個矩陣"),
("15-transform-family","all_transform_family","family","每一列加入A的左核向量後，PA的結果不變；H直接控制這些改動。","以左核基底建立PA等於R的解族"),
("16-similarity","similarity","similarity","左右兩個可逆因子對應到同一次換座標，A與B的秩相同。","相似矩陣A、P與B的精確值"),
("17-similarity-transpose","similarity","similarity_transpose","取轉置後以Q=P⁻ᵀ改寫，就回到Q⁻¹AᵀQ的相似形式。","相似關係轉置後的換座標矩陣"),
("18-symmetric-noncommuting","symmetric_noncommuting","symmetric","A與B各自對稱，但AB≠BA，因此AB不對稱。","兩個對稱矩陣的不同順序乘積"),
("19-symmetric-commuting","symmetric_commuting","symmetric","這組對角矩陣能交換順序，乘積也保留對稱。","可交換對稱矩陣的乘積與零交換差"),
("20-row-column-scaling","row_column_scaling","scaling","左邊乘對角矩陣會改列；右邊乘對角矩陣會改欄。","原矩陣、列縮放與欄縮放的數字比較"),
("21-independent-versus-spanning","independent_not_spanning","basis","兩個三維標準方向獨立，生成範圍是平面；欄數與空間維度要一起看。","兩個三維向量的RREF與零維係數核"),
("22-rank-factorization","rank_factorization","factor","兩個獨立原欄放進C，F的每一欄記錄重建A該欄的係數。","矩陣A的精確秩分解CF"),
("23-rectangular-inverse","rectangular_inverse","rectangular_inverse","AB得到2階單位矩陣；BA的第三個方向被歸零。","矩形左右乘積的不同單位矩陣結果"),
("24-transpose-order","transpose_product","transpose_product","(AB)ᵀ與BᵀAᵀ逐項相同；這個例子的AᵀBᵀ有不同數值。","乘積轉置的反向順序與同向順序比較")
]

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",default="output/"+LESSON+"/main/results.json")
    p.add_argument("--out",default="assets/diagrams/"+LESSON);args=p.parse_args()
    cases=load_cases(args.data);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for name,case,renderer,caption,alt in META:
        fig=globals()[renderer](cases[case]);path=out/(name+".png")
        fig.savefig(path,dpi=130);plt.close(fig)
        manifest.append({"name":name,"case":case,"renderer":renderer,"path":path.as_posix(),"caption":caption,"alt":alt})
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"status":"rendered","figures":len(manifest),"manifest":str(out/"manifest.json")},ensure_ascii=False))
if __name__=="__main__":main()
