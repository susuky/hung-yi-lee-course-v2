"""Render exact saved matrices and solution sets for Exercise 1.4."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Patch

plt.rcParams.update({
    "font.family":["Microsoft JhengHei","DejaVu Sans"],"axes.unicode_minus":False,
    "font.size":11,"axes.titlesize":13,"figure.facecolor":"#f7fafc",
    "axes.facecolor":"white","savefig.facecolor":"#f7fafc","figure.dpi":110,
})
BLUE="#2468bf";GREEN="#187b62";ORANGE="#bf6b0b";RED="#b93d52";GRAY="#57657a"
TYPE={"none":"無解","unique":"唯一解","infinite":"無限多解"}
COLORS={"none":RED,"unique":BLUE,"infinite":GREEN}

def from_packet(p):
    import sympy as sp
    arrays={}; exact={}
    for k,M in p["matrices"].items():
        shape=M.shape
        if 0 in shape:
            arrays[k]=np.empty(shape,dtype=float);exact[k]={"shape":list(shape),"values":[[] for _ in range(shape[0])]}
        else:
            arrays[k]=np.array(M.tolist(),dtype=float)
            exact[k]={"shape":list(shape),"values":[[str(v) for v in row] for row in M.tolist()]}
    return {"kind":p["kind"],"info":p["info"],"arrays":arrays,"exact":exact}

def load_cases(directory):
    d=Path(directory)
    records=json.loads((d/"results.json").read_text(encoding="utf-8"))
    with np.load(d/"arrays.npz") as ar:
        return {name:{**record,"arrays":{key.split("__",1)[1]:ar[key].copy() for key in ar.files if key.startswith(name+"__")}} for name,record in records["cases"].items()}

def a(p,key):return p["arrays"][key]
def exact(p,key):return p["exact"][key]["values"]
def nice(x):
    x=float(x)
    return str(round(x)) if abs(x-round(x))<1e-10 else f"{x:.4g}"

def finish(fig,title,note=""):
    fig.suptitle(title,fontsize=18,fontweight="bold",y=.98)
    fig.subplots_adjust(left=.055,right=.965,top=.82,bottom=.15,wspace=.24,hspace=.5)
    if note:fig.text(.5,.035,note,ha="center",va="bottom",fontsize=11,color=GRAY)
    return fig

def mat(ax,p,key,title="",pivots=None,split=None,labels=None):
    M=a(p,key)
    ax.axis("off");ax.set_title(title,pad=9)
    if M.size==0:
        ax.text(.5,.5,f"{M.shape[0]}×{M.shape[1]}：沒有這類方向",ha="center",va="center",fontsize=14,color=GRAY)
        return
    strings=exact(p,key)
    rows,cols=M.shape
    size=max(9,min(18,80/max(cols,4),105/max(rows,5)))
    box=[.035,.08,.93,.78]
    tab=ax.table(cellText=strings,cellLoc="center",bbox=box)
    tab.auto_set_font_size(False);tab.set_fontsize(size)
    for (i,j),cell in tab.get_celld().items():
        cell.set_edgecolor("#d3dce7");cell.set_linewidth(.8);cell.set_facecolor("white")
        if pivots is not None and i<len(pivots) and j==pivots[i]:
            cell.set_facecolor("#dceafb");cell.get_text().set_color(BLUE);cell.get_text().set_weight("bold")
        if np.all(M[i,:]==0):
            cell.set_facecolor("#f0f3f7");cell.get_text().set_color(GRAY)
    if split is not None and 0<split<cols:
        x=box[0]+box[2]*split/cols
        ax.plot([x,x],[box[1],box[1]+box[3]],transform=ax.transAxes,color=GRAY,lw=2)
    if labels:
        for j,label in enumerate(labels):
            ax.text(box[0]+box[2]*(j+.5)/cols,.91,label,transform=ax.transAxes,ha="center",fontsize=10)
    return tab

def summary(p):
    i=p["info"]
    return f"rank(A)={i['rank']}　rank([A b])={i['augmented_rank']}　自由變數={i['nullity']}　→ {TYPE[i['solution_type']]}"

def overview(p,title="先看有沒有解，再看自由變數"):
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.7))
    mat(axs[0],p,"augmented","原來的 [A b]",split=p["info"]["n"])
    mat(axs[1],p,"rref_augmented","化成 RREF 後",pivots=p["info"]["augmented_pivots"],split=p["info"]["n"])
    return finish(fig,title,summary(p))

def trace(p,title="每一步都對整列運算",prefix="trace_aug",info_key="augmented_operations"):
    keys=sorted(k for k in p["arrays"] if k.startswith(prefix+"_"))
    if not keys:
        return overview(p,title)
    count=len(keys);cols=min(3,count);rows=int(np.ceil(count/cols))
    fig,axs=plt.subplots(rows,cols,figsize=(4.2*cols,2.7*rows+1),squeeze=False)
    operations=p["info"][info_key]
    for j,ax in enumerate(axs.flat):
        if j>=count:ax.axis("off");continue
        mat(ax,p,keys[j],f"{j}. {operations[j]}",split=p["info"]["n"] if prefix=="trace_aug" else None)
    return finish(fig,title,summary(p))

def nonzero_rows(p):
    fig,axs=plt.subplots(1,2,figsize=(10,4.8))
    m=int(np.sum(np.any(a(p,"A")!=0,axis=1)))
    mat(axs[0],p,"A",f"原矩陣：{m} 列非零")
    mat(axs[1],p,"rref_A",f"RREF：{p['info']['rank']} 列非零",pivots=p["info"]["pivots"])
    return finish(fig,"數非零列，先看矩陣是否已經化成階梯形")

def dimensions(packets):
    fig,axs=plt.subplots(2,2,figsize=(10.5,7))
    for ax,p in zip(axs.flat,packets):
        i=p["info"];mat(ax,p,"A",f"{i['m']}×{i['n']}：rank={i['rank']}，nullity={i['nullity']}",pivots=i["pivots"])
    return finish(fig,"rank 的上限與 nullity 的下限","max rank=min(m,n)；min nullity=max(n−m,0)")

def contradiction(p,title="消去後留下 0=1"):
    if p["info"]["solution_type"]!="none":
        return overview(p,"這組 b 有解")
    fig,axs=plt.subplots(1,3,figsize=(12,4.8))
    mat(axs[0],p,"rref_augmented","增廣矩陣的 RREF",pivots=p["info"]["augmented_pivots"],split=p["info"]["n"])
    mat(axs[1],p,"left_witness","把原方程式照這些係數加起來")
    mat(axs[2],p,"witness_on_columns","左邊係數全部變 0")
    return finish(fig,title,"同一組係數作用在 b 上得到 1，因此加總後是 0=1。")

def target_plane(good,bad):
    A=a(good,"A")
    if A.shape!=(3,2) or np.linalg.matrix_rank(A)!=2:
        return overview(good,"目前這組矩陣與目標")
    u,v=A[:,0],A[:,1]
    g,b=a(good,"b").ravel(),a(bad,"b").ravel()
    span=max(2.5,float(np.max(np.abs(np.r_[g,b])))*1.2)
    s,t=np.meshgrid(np.linspace(-span,span,7),np.linspace(-span,span,7))
    P=s[...,None]*u+t[...,None]*v
    fig=plt.figure(figsize=(10.5,6.2));ax=fig.add_subplot(111,projection="3d")
    ax.plot_surface(P[:,:,0],P[:,:,1],P[:,:,2],alpha=.16,color=BLUE)
    for vec,color,label in [(u,BLUE,"a1"),(v,GREEN,"a2")]:
        ax.quiver(0,0,0,*vec,color=color,arrow_length_ratio=.12,lw=2)
        ax.text(*(vec*1.15),label,color=color,fontsize=12)
    ax.scatter(*g,color=GREEN,s=65,label="b 在欄空間內")
    ax.scatter(*b,color=RED,s=65,marker="X",label="b 離開欄空間")
    ax.plot(*np.stack([g,b]).T,color=RED,ls="--",lw=1.5)
    ax.set_xlabel("第 1 個輸出");ax.set_ylabel("第 2 個輸出");ax.set_zlabel("第 3 個輸出")
    ax.view_init(elev=22,azim=-55);ax.legend(loc="upper left")
    return finish(fig,"同一個 A，兩個 b 的位置決定有沒有解","平面是所有 x1 a1 + x2 a2；兩個欄向量彼此獨立。")

def solution_samples(p,title="把自由參數換掉，仍然得到同一個 b"):
    if p["info"]["solution_type"]=="none":
        return contradiction(p)
    X=a(p,"solution_samples");n=X.shape[0]
    if n not in [2,3] or p["info"]["nullity"]!=1:
        fig,axs=plt.subplots(1,2,figsize=(10.5,4.8))
        mat(axs[0],p,"solution_samples","每一欄是一個解")
        mat(axs[1],p,"sample_images","每個解乘上 A，得到同一個 b")
        return finish(fig,title)
    pvals=a(p,"parameters").ravel()
    order=np.argsort(pvals)
    fig=plt.figure(figsize=(10.5,5.2));ax=fig.add_subplot(121,projection="3d" if n==3 else None)
    color=GREEN
    if n==3:
        ax.plot(*X[:,order],color=color,marker="o")
        ax.set_xlabel("x1");ax.set_ylabel("x2");ax.set_zlabel("x3")
        ax.view_init(elev=22,azim=35)
    else:
        ax.plot(X[0,order],X[1,order],color=color,marker="o")
        ax.set_xlabel("x1");ax.set_ylabel("x2");ax.grid(alpha=.2)
        ax.set_aspect("equal",adjustable="datalim")
    ax.set_title("解集上的取樣點")
    ax2=fig.add_subplot(122);mat(ax2,p,"sample_images","各點送入 A 後的輸出")
    finish(fig,title,f"rank={p['info']['rank']}；nullity=1，解集沿著一個核方向延伸。")
    if n==2:fig.subplots_adjust(left=.09)
    return fig

def targets(p):
    B=a(p,"targets");types=p["info"]["solution_types"]
    if B.shape[0]!=2:
        fig,axs=plt.subplots(1,2,figsize=(10.5,4.6))
        mat(axs[0],p,"targets","每一欄是一個目標 b")
        mat(axs[1],p,"augmented_ranks","依序對應 rank([A b])")
        return finish(fig,"固定 A，逐個換 b",f"rank(A)={p['info']['rank']}；比較增廣後是否增加主元。")
    fig,axs=plt.subplots(1,2,figsize=(10.5,5.1))
    seen=set()
    for j,(point,typ) in enumerate(zip(B.T,types)):
        label=TYPE[typ] if typ not in seen else None;seen.add(typ)
        axs[0].scatter(*point,s=70,c=COLORS[typ],marker="X" if typ=="none" else "o",label=label)
        axs[0].annotate(f"b{j+1}",point,xytext=(5,7),textcoords="offset points",fontsize=10)
    axs[0].axhline(0,color="#b8c4d2");axs[0].axvline(0,color="#b8c4d2")
    axs[0].set_xlabel("b 的第 1 分量");axs[0].set_ylabel("b 的第 2 分量")
    axs[0].margins(.3);axs[0].grid(alpha=.2);axs[0].legend()
    mat(axs[1],p,"transformed_targets","Eb：零列對應的位置是否也為 0")
    finish(fig,"這個 b 有解，和每個 b 都有解",f"A 的 rank={p['info']['rank']}；一個新增的目標只會讓 rank 增加 0 或 1。")
    fig.subplots_adjust(left=.09)
    return fig

def inverse(p):
    fig,axs=plt.subplots(2,2,figsize=(10.5,7))
    mat(axs[0,0],p,"A","A")
    mat(axs[0,1],p,"right_inverse","一個右逆 B")
    mat(axs[1,0],p,"A_times_right_inverse","AB = I")
    mat(axs[1,1],p,"solutions","把各個目標放進 Bb")
    return finish(fig,"rank(A)=m：每個 b 都能先找到一組解","x=Bb 給出一個解；其他解再加上 A 的核方向。")

def compare_systems(p,q,title="加進 b 後，rank 有沒有變？"):
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.7))
    for ax,d in zip(axs,[p,q]):
        i=d["info"];mat(ax,d,"rref_augmented",f"rank(A)={i['rank']} → rank([A b])={i['augmented_rank']}",pivots=i["augmented_pivots"],split=i["n"])
    return finish(fig,title,f"左：{TYPE[p['info']['solution_type']]}　　右：{TYPE[q['info']['solution_type']]}")

def block(p,title=None):
    i=p["info"];mode=i["mode"]
    labels={"zeros":"接上零欄，零欄仍然是零","prefix":"先取前 k 欄，再化簡","copy":"兩塊一起做相同的列運算"}
    if mode=="selected":
        fig,axs=plt.subplots(1,3,figsize=(12,4.7))
        mat(axs[0],p,"R","完整 R")
        mat(axs[1],p,"selected_R","從 R 挑出指定欄")
        mat(axs[2],p,"output_rref","選出欄位後真正的 RREF",pivots=i["pivots"])
        note="這次選出的 R 子矩陣已是 RREF。" if i["selected_R_already_reduced"] else "選出欄位後，主元可能要重新正規化。"
        return finish(fig,title or "任意挑欄，先檢查新的主元",note)
    if mode=="scale":
        fig,axs=plt.subplots(1,3,figsize=(12,4.7))
        mat(axs[0],p,"input_block",f"cA，c={i['c']}")
        mat(axs[1],p,"c_times_R","cR")
        mat(axs[2],p,"output_rref","cA 的 RREF",pivots=i["pivots"])
        return finish(fig,title or ("乘零後得到零矩陣" if i["c"]=="0" else "非零倍數可以由列運算消掉"),"c=0 時輸入變成零矩陣；c≠0 時得到原來的 R。")
    if mode=="identity":
        fig,axs=plt.subplots(2,1,figsize=(10,7))
        mat(axs[0],p,"input_block","[I  A]：原本就符合 RREF",split=i["m"],pivots=list(range(i["m"])))
        mat(axs[1],p,"same_row_operations","使用 EA=R 的同一個 E，變成 [E  R]",split=i["m"])
        return finish(fig,title or "左半部也要跟著列運算","第二排是列等價矩陣；左邊的 I 已經變成 E。")
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.7))
    split=i["n"] if mode in ["zeros","copy"] else None
    mat(axs[0],p,"input_block","題目給的矩陣",split=split)
    mat(axs[1],p,"output_rref","化成 RREF 後",pivots=i["pivots"],split=split)
    note=f"rank={i['rank_block']}"
    if mode=="prefix":note+=f"；取的是前 {i['k']} 欄。"
    if mode=="copy":note+=f"；c={i['c']}。"
    return finish(fig,title or labels.get(mode,"分塊矩陣的 RREF"),note)

def relations(p):
    fig,axs=plt.subplots(2,2,figsize=(10.5,7))
    mat(axs[0,0],p,"A","原來的 A")
    mat(axs[0,1],p,"R","列運算後的 R")
    mat(axs[1,0],p,"original_combinations","用指定係數組合 A 的欄")
    mat(axs[1,1],p,"reduced_combinations","用同樣係數組合 R 的欄")
    return finish(fig,"欄向量的位置會變，欄之間的係數關係保留","EA=R，且 E 可逆；Ac=0 與 Rc=0 等價。")

def prefix_plot(p):
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.9))
    mat(axs[0],p,"R","RREF 中的主元欄",pivots=p["info"]["pivots"])
    k=a(p,"prefix_lengths").ravel();r=a(p,"ranks").ravel()
    axs[1].plot(k,r,color=BLUE,marker="o")
    axs[1].set_xticks(k);axs[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    axs[1].set_xlabel("保留前 k 欄");axs[1].set_ylabel("這些欄的 rank")
    axs[1].set_ylim(-.15,max(1,float(np.max(r)))+.4);axs[1].grid(alpha=.2)
    return finish(fig,"每多看一欄，rank 增加 0 或 1","增加 1 的位置，正是原矩陣的主元欄。")

def parameters(packets):
    fig,axs=plt.subplots(1,len(packets),figsize=(4.1*len(packets),4.7),squeeze=False)
    for ax,p in zip(axs.flat,packets):
        i=p["info"];mat(ax,p,"rref_augmented",f"t={i['parameter_t']}，s={i['parameter_s']}\n{TYPE[i['solution_type']]}",split=2,pivots=i["augmented_pivots"])
    return finish(fig,"同一個方程組，參數一改就跨過三種解況","x1+x2=1；x1+t x2=s。")

def row_orders(p,q):
    fig,axs=plt.subplots(2,2,figsize=(10.5,7))
    mat(axs[0,0],p,"rref_A","先挑上方可用主元")
    mat(axs[0,1],q,"rref_A","先挑下方可用主元")
    mat(axs[1,0],p,"row_transform","第一條路的 E")
    mat(axs[1,1],q,"row_transform","第二條路的 E")
    return finish(fig,"列運算路徑可以不同，RREF 唯一","兩個 E 都滿足 EA=R；中間步驟可以不同。")

def render_main(packets,outdir):
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    p=packets
    jobs=[
        ("01-opening",lambda:overview(p["opening"]),"增廣矩陣的兩個主元留下 1 個自由變數。"),
        ("02-elimination",lambda:trace(p["opening"]),"把每次列運算寫在矩陣上方，讀出 x1+2x2=1、x3=1。"),
        ("03-nonzero-rows",lambda:nonzero_rows(p["nonzero_rows"]),"原矩陣三列都非零，化成 RREF 後只有一列非零。"),
        ("04-rank-extremes",lambda:dimensions([p["zero"],p["extreme_2x4"],p["extreme_4x2"],p["extreme_3x3"]]),"四個矩陣把 rank 0、寬矩陣、長矩陣和方陣的極值放在一起。"),
        ("05-tall-unique",lambda:overview(p["tall_unique"],"三條方程式，兩個未知數，也能有唯一解"),"最後一列變成 0=0，前兩列決定 x1=2、x2=−1。"),
        ("06-tall-inconsistent",lambda:contradiction(p["tall_none"]),"第三個右邊值從 1 改成 2，留下矛盾；把第三條減去前兩條便得到 0=1。"),
        ("07-column-plane",lambda:target_plane(p["tall_unique"],p["tall_none"]),"兩個獨立欄向量張成平面；綠點在平面，紅點離開平面。"),
        ("08-under-solutions",lambda:solution_samples(p["under_infinite"]),"不同 t 給出 (2−t,1−t,t)，送入 A 都得到 (2,1)。"),
        ("09-under-inconsistent",lambda:contradiction(p["under_none"],"方程式較少，也可以互相矛盾"),"第二條左邊是第一條的兩倍，右邊卻是 3 而非 2。"),
        ("10-over-solutions",lambda:solution_samples(p["over_infinite"],"方程式較多，仍可能留下一整條解線"),"三條方程式都只要求 x1+x2=1，留下 (1−t,t)。"),
        ("11-fixed-targets",lambda:targets(p["target_grid"]),"A 只輸出第二分量為零的向量；在這條線上的 b 有解，離開便無解。"),
        ("12-right-inverse",lambda:inverse(p["all_targets"]),"AB=I 讓 x=Bb 對每個目標都能成立，核方向仍可帶來其他解。"),
        ("13-four-by-three",lambda:contradiction(p["four_by_three"],"四個輸出方向，三欄裝不滿"),"前三條要求 x=0，第四條卻要求 x1+x2+x3=1。"),
        ("14-rank-augmentation",lambda:compare_systems(p["rank_equal"],p["rank_added"]),"b=(4,8) 沿原方向，rank 保持 1；b=(4,9) 增加新方向，rank 變 2。"),
        ("15-row-transform",lambda:trace(p["row_trace"],"把 A 化成 R 的列運算路徑",prefix="trace_A",info_key="row_operations"),"同一條列運算路徑也能套用在右邊的分塊。"),
        ("16-append-zero",lambda:block(p["block_zeros"]),"接上零欄後，右邊那一欄在每次列運算中都保持為零。"),
        ("17-prefix",lambda:block(p["block_prefix"]),"前兩欄的 RREF 就是完整 R 的前兩欄。"),
        ("18-selected-columns",lambda:block(p["arbitrary_columns"]),"取第 2、3 欄後，第一個 leading entry 變成 2，還要除以 2。"),
        ("19-scaling",lambda:block(p["block_scale"]),"c=−3/2 時，cA 的 RREF 回到 R；直接乘出的 cR 主元不是 1。"),
        ("20-identity-left",lambda:block(p["block_identity"]),"[I A] 原本已是 RREF；若沿用 EA=R 的列運算，左邊也會變成 E。"),
        ("21-scaled-copy",lambda:block(p["block_copy"]),"左半變 R 的同時，右半按同一組列運算變成 cR。"),
        ("22-column-relations",lambda:relations(p["column_relations"]),"第一組係數 (−2,1,0) 在 A 和 R 都組出零向量；其他組合則一起被 E 改變。"),
        ("23-prefix-ranks",lambda:prefix_plot(p["prefix_rank"]),"第 1、3 欄各增加一個獨立方向，前綴 rank 依序為 0、1、1、2、2。"),
        ("24-parameter-cases",lambda:parameters([p["parameters_1_1"],p["parameters_1_2"],p["parameters_2_3"]]),"t=1 時由 s 決定同一條式子或矛盾；t=2 時兩式獨立，解唯一。"),
    ]
    manifest=[]
    for name,fn,caption in jobs:
        fig=fn();path=out/(name+".png");fig.savefig(path,dpi=135);plt.close(fig)
        manifest.append({"name":name,"path":path.as_posix(),"caption":caption,"alt":caption})
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",default="experiments/output/rank-and-solution-exercises-2021/main")
    parser.add_argument("--output",default="assets/diagrams/rank-and-solution-exercises-2021")
    args=parser.parse_args()
    print(json.dumps({"figures":len(render_main(load_cases(args.data),args.output))},ensure_ascii=False))
