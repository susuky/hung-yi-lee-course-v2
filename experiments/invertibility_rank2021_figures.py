"""Read exact saved packets and draw the matrices used in the lesson."""
from pathlib import Path
import argparse,json,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image
FONT=next((p for p in [Path("C:/Windows/Fonts/msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
if FONT:plt.rcParams["font.family"]=[FontProperties(fname=str(FONT)).get_name(),"DejaVu Sans"]
plt.rcParams.update({"font.size":12,"axes.titlesize":14,"axes.labelsize":12,"axes.unicode_minus":False,"mathtext.fontset":"stix","figure.facecolor":"#f8fafc","axes.facecolor":"white","savefig.facecolor":"#f8fafc"})
BLUE="#2369bd";ORANGE="#d97816";GREEN="#237c5e";RED="#bb414d";PURPLE="#7756a6";COLORS=[BLUE,ORANGE,GREEN,RED,PURPLE,"#4e8190"]
def a(p,k):return np.array(p["arrays"][k],float).reshape(p["shapes"][k])
def e(p,k):return p["exact"][k]
def finish(fig,title):
    fig.suptitle(title,fontsize=18,fontweight="bold",y=.985)
    fig.tight_layout(rect=(.01,.02,.99,.91),pad=1.8)
    return fig
def values(ax,rows,title,headers=None):
    ax.axis("off");ax.set_title(title,pad=13)
    if not rows or not rows[0]:
        ax.text(.5,.45,"沒有欄向量",ha="center",va="center",fontsize=15);return
    nr=len(rows)+bool(headers);nc=len(rows[0])
    tb=ax.table(cellText=rows,colLabels=headers,cellLoc="center",bbox=[.02,.05,.96,.73])
    tb.auto_set_font_size(nc>=6);tb.set_fontsize(max(8,min(15,112/max(nr,nc,7))))
    for (i,j),cell in tb.get_celld().items():
        cell.set_edgecolor("#d8e1ec")
        if headers and i==0:cell.set_facecolor(BLUE);cell.set_text_props(color="white")
        else:cell.set_facecolor("#edf3fb" if (i+j)%2==0 else "white");cell.set_text_props(color="#14283f")
def table(ax,p,key,title):
    if key not in p["exact"]:
        ax.axis("off");ax.set_title(title,pad=13);ax.text(.5,.45,"此輸入沒有這項結果",ha="center",va="center");return
    nums=a(p,key);rows=[[v if len(v)<=16 else f"{nums[i,j]:.5g}" for j,v in enumerate(row)] for i,row in enumerate(e(p,key))]
    if min(p["shapes"][key])==0:
        ax.axis("off");ax.set_title(title,pad=13);r,c=p["shapes"][key];ax.text(.5,.45,f"{r} × {c}\n沒有欄向量" if c==0 else f"{r} × {c}\n沒有列向量",ha="center",va="center",fontsize=15);return
    values(ax,rows,title)
def grid(p,items,title,cols=3):
    rows=math.ceil(len(items)/cols);fig,axs=plt.subplots(rows,cols,figsize=(4.5*cols,3.6*rows),squeeze=False)
    for ax,item in zip(axs.flat,items):
        key,label=item;table(ax,p,key,label)
    for ax in list(axs.flat)[len(items):]:ax.axis("off")
    return finish(fig,title)
def system(p):
    info=p["info"];items=[("A","A"),("RREF_A","RREF(A)"),("transformed_augmented","把 b 跟著同樣列運算")]
    if info["consistent"]:
        items+=[("particular_solution","把自由變數設零的一個解"),("kernel_basis","所有可加上的核方向"),("solution_residual","代回 A x − b")]
        state="唯一解" if info["unique_solution"] else "有自由方向，可得到無窮多解"
    else:
        items+=[("inconsistency_vector","左核向量 z"),("left_null_residual","z^T A = 0"),("inconsistency_value","z^T b 卻非零")]
        state="這個右邊無解"
    return grid(p,items,f"rank={info['rank']}，nullity={info['nullity']}：{state}")
def inverse_status(p):
    return grid(p,[("A","A"),("inverse","消去得到的反矩陣"),("right_inverse_product","A 乘上反矩陣"),("particular_solution","這個 b 對應的解")],
                "滿秩方陣：列運算一路做到 I",2)
def one_side(p):
    info=p["info"]
    if info["has_left_inverse"]:
        items=[("A","A"),("left_inverse","左反矩陣 L"),("LA","L A"),("AL","A L")]
        title="先看 L A；再看反向的 A L"
    elif info["has_right_inverse"]:
        items=[("A","A"),("right_inverse","右反矩陣 B"),("AB","A B"),("BA","B A")]
        title="先看 A B；再看反向的 B A"
    else:
        items=[("A","A"),("RREF_A","RREF(A)"),("column_gram","A^T A"),("row_gram","A A^T")]
        title="列與欄都未滿秩：這個輸入沒有單側反矩陣"
    return grid(p,items,title,2)
def vectors(ax,V,title):
    ax.set_title(title,pad=42);ax.axhline(0,color="#788496",lw=.8);ax.axvline(0,color="#788496",lw=.8)
    lim=max(1,float(np.max(np.abs(V))))*1.35
    for j in sorted(range(V.shape[1]),key=lambda i:-np.linalg.norm(V[:,i])):
        x,y=V[:,j];c=COLORS[j%len(COLORS)]
        ax.plot([],[],lw=2.5,color=c,label=f"第 {j+1} 欄"+(" = 0" if x==y==0 else ""))
        if x==y==0:ax.scatter([0],[0],s=45,marker="o",color=c,zorder=5)
        else:ax.annotate("",xy=(x,y),xytext=(0,0),arrowprops=dict(arrowstyle="-|>",color=c,lw=2.5,mutation_scale=16));ax.scatter([x],[y],s=25,color=c,zorder=5)
    ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim);ax.set_aspect("equal",adjustable="box");ax.grid(alpha=.17);ax.set_axisbelow(True)
    ax.set_xlabel("第 1 座標");ax.set_ylabel("第 2 座標")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=min(V.shape[1],3),fontsize=10,framealpha=.96)
def change(p):
    U=a(p,"U");V=a(p,"QU")
    if U.shape[0]!=2 or U.shape[1]>6:return grid(p,[("Q","可逆 Q"),("U","輸入 U"),("QU","輸出 Q U"),("RREF_U","RREF(U)"),("RREF_QU","RREF(QU)"),("kernel_U","共同的係數核")],"可逆變換前後，RREF 與相依係數相同")
    fig,axs=plt.subplots(2,2,figsize=(12,8.7))
    vectors(axs[0,0],U,"輸入 U 的各欄");vectors(axs[0,1],V,"輸出 Q U 的各欄")
    table(axs[1,0],p,"RREF_U","RREF(U)");table(axs[1,1],p,"RREF_QU","RREF(QU)")
    return finish(fig,f"形狀可以改變，rank 仍是 {p['info']['rank_U']}")
def rank_product(p):
    fig,axs=plt.subplots(2,3,figsize=(13.5,7.7))
    for ax,key,label in zip(list(axs.flat)[:5],["B","AB","lost_basis","RREF_B","RREF_AB"],["輸入 B","輸出 A B","被 A 消掉的獨立方向","RREF(B)","RREF(AB)"]):table(ax,p,key,label)
    ax=axs[1,2];z=a(p,"prefix_ranks")
    ax.plot(z[:,0],z[:,1],marker="o",color=BLUE,label="B");ax.plot(z[:,0],z[:,2],marker="s",ls="--",color=ORANGE,label="AB")
    ax.set_xticks(z[:,0]);ax.set_yticks(range(int(max(z[:,1:].max(),1))+1));ax.set_xlabel("取前幾欄");ax.set_ylabel("rank");ax.set_title("逐欄累積的秩");ax.grid(alpha=.2);ax.legend(loc="best")
    return finish(fig,f"rank(B)={p['info']['rank_B']} → rank(AB)={p['info']['rank_AB']}；少了 {p['info']['rank_loss']} 個方向")
def block(p):
    items=[("A","第一塊 A"),("B","第二塊 B"),("M","分塊對角矩陣 M"),("RREF_M","RREF(M)")]
    if p["info"]["invertible"]:items+=[("block_inverse","把各塊的逆放回原位"),("M_times_inverse","乘回單位矩陣")]
    else:items+=[("block_kernel","整塊矩陣的核方向"),("block_kernel_residual","M 乘上核方向")]
    i=p["info"];return grid(p,items,f"兩塊的秩相加：{i['rank_A']} + {i['rank_B']} = {i['rank_M']}")
def inverse_columns(p,column=1):
    n=p["info"]["dimension"];j=int(column)-1
    if j+1!=column or not 0<=j<n:raise ValueError("COLUMN 使用 1 到 n 的整數。")
    return grid(p,[("A","A"),("augmented_initial","從 [A | I] 開始"),("augmented_reduced","消去後 [I | A 的逆]"),
                   (f"rhs_{j}",f"第 {j+1} 個單位右邊"),(f"solution_{j}",f"反矩陣第 {j+1} 欄"),(f"residual_{j}","代回後的殘差")],
                f"第 {j+1} 欄：解 A x = e{j+1}")
def cancellation(p):
    state="B 與 C 相同" if p["info"]["same_inputs"] else "B 與 C 不同"
    return grid(p,[("A","共同左因子 A"),("B","B"),("C","C"),("kernel_basis","A 的核基底"),("difference","B − C"),("output_difference","AB − AC")],f"{state}；輸出差仍為零")
def normal(p):
    return grid(p,[("A","原矩陣 A"),("P","第一次消去的 P"),("Q","第二次消去的 Q"),("R","R = P A"),("RREF_transpose","Q R^T"),("PAQT","P A Q^T")],
                f"{p['info']['rows']} × {p['info']['columns']} 矩陣，最後留下 {p['info']['rank']} 階單位方塊")
def transpose(p):
    return grid(p,[("R","第一輪的 RREF"),("RT","轉置後 R^T"),("RREF_transpose","再做 RREF"),("J","最後再轉置")],
                "把轉置前後的列與欄一路追完",2)
def elimination(p,name="RREF_A"):
    red=p["info"]["row_reductions"][name];keys=[red["initial_array"]]+red["state_arrays"];labels=["初始矩陣"]+[o["label"] for o in red["operations"]]
    ids=list(range(len(keys))) if len(keys)<=9 else sorted(set([0,1,2,len(keys)//2,len(keys)-2,len(keys)-1]))
    items=[(keys[i],labels[i]) for i in ids]
    return grid(p,items,"逐步消去；每張表使用保存的實際結果",min(3,len(items)))
def gram(p):
    return grid(p,[("R","RREF 矩陣 R"),("RT","R^T"),("G","R^T R"),("RT_basis","R^T 的前 r 欄"),("G_pivot_basis","R^T R 的主元欄"),("coefficients","其餘欄沿用 R 的係數")],
                f"兩組基底逐項相同；rank 都是 {p['info']['rank']}")
def gram_reconstruction(p):
    return grid(p,[("G","R^T R"),("column_selection","從主元位置取回欄的矩陣"),("RT_from_G","乘出 R^T"),("RT_reconstruction_residual","與 R^T 相減")],
                "把欄空間相同，寫成一個可直接相乘的等式",2)
def elementary(p):
    n=p["info"]["factor_count"];ids=sorted(set([0,min(1,n),min(2,n),max(0,n-1),n]))
    items=[("A","要組回的 A")]+[(f"reconstruction_{i}",f"乘上前 {i} 個 E 的逆") for i in ids]
    return grid(p,items,"消去時左乘；還原時把逆矩陣按正確次序組回")
def inverse_product(p):
    return grid(p,[("A","因子 A"),("B","因子 B"),("AB_inverse","直接求 (AB) 的逆"),("reverse_product","B 的逆 × A 的逆"),("same_order_product","A 的逆 × B 的逆"),("same_order_residual","同序候選代回後的殘差")],
                "反轉一串動作，從最後一步先倒回來")
RENDERERS={"system":system,"inverse_status":inverse_status,"one_side":one_side,"change":change,"rank_product":rank_product,
 "block":block,"inverse_columns":inverse_columns,"cancellation":cancellation,"normal":normal,"transpose":transpose,
 "elimination":elimination,"gram":gram,"gram_reconstruction":gram_reconstruction,"elementary":elementary,"inverse_product":inverse_product}
META=[
("01-invertible","invertible","inverse_status","消去的累積矩陣就是 A 的逆；把它乘回去，得到單位矩陣。","可逆二乘二矩陣、反矩陣、單位乘積與右邊 b 的解。"),
("02-singular-solutions","singular_consistent","system","這個右邊仍有解，但可以加上任意倍的核向量，得到更多解。","秩一的 A、變換後增廣矩陣、特解與一個核方向。"),
("03-inconsistent","singular_inconsistent","system","同一個奇異矩陣換了右邊，最後一列變成 0 等於非零數。","無解增廣矩陣，以及 z^T A=0、z^T b非零的數值證據。"),
("04-left-inverse","left_inverse","one_side","三維輸出足以把二維輸入分開；左乘 L 能還原輸入。","三乘二 A、左反矩陣 L、LA 為二階單位矩陣、AL 為三乘三投影。"),
("05-right-inverse","right_inverse","one_side","每個二維目標都能找到一個三維輸入，右反矩陣把這個選擇寫成矩陣。","二乘三 A、右反矩陣 B、AB 為單位矩陣、BA 為三乘三矩陣。"),
("06-independent","change_independent","change","剪切讓第二支向量偏斜，兩個獨立方向仍然保留下來。","U 與 QU 的二維箭頭、相同的 RREF，rank 都為二。"),
("07-dependent","change_dependent","change","原本沿同一直線的三欄，經過可逆變換後仍沿同一直線。","三個相依向量及剪切後的輸出，兩邊 RREF 完全相同。"),
("08-rank-loss","rank_loss","rank_product","B 的第二個方向落進 A 的核，三欄最後只能留下單一獨立方向。","B 與 AB 的矩陣、RREF、被消掉的方向與前綴秩。"),
("09-rank-preserved","rank_preserved","rank_product","這次 B 的像避開 A 的核，原本兩個獨立方向都留下來。","二乘三 A 作用於秩二 B，rank(AB)=rank(B)=2。"),
("10-rank-zero","rank_zero","rank_product","B 的像全部落在 A 的核，乘積整張歸零。","rank(B)=1、rank(AB)=0，保存一個被完全消掉的基底方向。"),
("11-block-inverse","block_invertible","block","兩個可逆方塊各自反轉，組起來仍是分塊對角矩陣。","二階與一階方塊的組合、RREF、分塊逆與單位乘積。"),
("12-block-singular","block_singular","block","第二塊留下的核方向，也會直接成為整個 M 的核方向。","第二塊為零的分塊矩陣、秩二 RREF 與整體核基底。"),
("13-inverse-columns","inverse_columns","inverse_columns","把單位向量當右邊，各欄的解就一起排在消去後的右半部。","三乘三 A 的增廣消去、第一欄反矩陣解及零殘差。"),
("14-cancellation-fails","cancellation_singular","cancellation","B 與 C 相差的每一欄都藏在核裡，A 乘過去便看不到差異。","奇異 A、不同 B/C、核基底、非零輸入差與零輸出差。"),
("15-cancellation","cancellation_invertible","cancellation","A 的核只剩零，輸出相同時，B 與 C 的差也只能是零。","可逆 A、相同 B/C、零維核與零輸入輸出差。"),
("16-normal-wide","normal_wide","normal","原矩陣三列五欄，兩輪消去後只保留左上的二階單位方塊。","A、P、Q、R、RREF(R^T) 與三乘五 PAQ^T。"),
("17-normal-tall","normal_tall","normal","把輸入改成高矩陣，P、Q 的尺寸隨著列數與欄數交換。","五乘三 A 的左右可逆變換，最終仍留下秩二標準形。"),
("18-normal-zero","normal_zero","normal","rank=0 時單位方塊的大小為零，整個標準形就是零矩陣。","二乘三零矩陣的 P、Q、RREF 與零標準形。"),
("19-gram-columns","gram","gram","R 的第2、4欄是主元欄；R^T R 的相同兩個位置，恰好取回 R^T 的兩個非零欄。","R、R^T、R^T R，以及兩組逐項相同的欄基底。"),
("20-zero-gram","gram_zero","gram","零矩陣的兩個欄空間都只有零向量，基底沒有向量。","零 R、零 Gram 矩陣與零欄基底，尺寸仍明列。"),
("21-elementary","elementary","elementary","把消去用的初等矩陣各自取逆，依保存的次序逐步組回 A。","原矩陣與乘上各個反向初等矩陣後的部分乘積。"),
("22-inverse-order","inverse_product","inverse_product","(AB) 的反矩陣是 B 的逆乘 A 的逆；作用在向量上，先用 A 的逆。圖中同序候選留下非零殘差。","兩個因子、正確逆序反矩陣、同序候選與其殘差。"),
("23-elimination","normal_wide","elimination","每一列改動都留下來，最後兩個主元落在第2、4欄。","三乘五例子的完整第一輪列消去步驟。"),
("24-transpose","normal_wide","transpose","轉置後再消去，把非零的單位列移到前方，最後轉回秩的標準形。","R、R^T、RREF(R^T) 與最終三乘五標準形。"),
("25-gram-selection","gram","gram_reconstruction","用一個選欄矩陣，就能從 R^T R 取回整個 R^T，連最後的零欄一起取回。","Gram 矩陣、選欄矩陣、重建 R^T 與零殘差。")
]
def build(data_path,out,asset_dir):
    data=json.loads(Path(data_path).read_text(encoding="utf-8"));out=Path(out);asset_dir=Path(asset_dir)
    out.mkdir(parents=True,exist_ok=True);asset_dir.mkdir(parents=True,exist_ok=True);manifest=[]
    for name,case,renderer,caption,alt in META:
        fig=RENDERERS[renderer](data["cases"][case]);png=out/(name+".png");webp=asset_dir/(name+".webp")
        fig.savefig(png,dpi=145,bbox_inches="tight");plt.close(fig)
        with Image.open(png) as im:
            w,h=im.size;im.convert("RGB").save(webp,format="WEBP",quality=94,method=6)
        manifest.append(dict(name=name,case=case,renderer=renderer,path=webp.as_posix(),native_path=png.as_posix(),kind="computed_figure",width=w,height=h,caption=caption,alt=alt,data_path=str(data_path).replace("\\","/")))
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"manifest":(out/"manifest.json").as_posix()},ensure_ascii=False))
    return manifest
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--data",default="experiments/output/invertibility-rank-exercises-2021/main/calculations.json");ap.add_argument("--out",default="experiments/output/invertibility-rank-exercises-2021/main/figures");ap.add_argument("--assets",default="assets/diagrams/invertibility-rank-exercises-2021")
    x=ap.parse_args();build(x.data,x.out,x.assets)
