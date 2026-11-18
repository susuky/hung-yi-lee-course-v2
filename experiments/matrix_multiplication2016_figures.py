"""Figures from saved integer examples and actual timing records."""
from pathlib import Path
import json,argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.ticker import MaxNLocator,LogLocator,ScalarFormatter,FuncFormatter
from PIL import Image

BLUE="#2563eb";ORANGE="#d97706";GREEN="#059669";PURPLE="#9333ea";INK="#172033"
plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],"font.size":15,"axes.titlesize":18,"axes.labelsize":15,"figure.facecolor":"white","axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,"savefig.facecolor":"white"})
def matrix(ax,a,title="",limit=None,cmap="RdBu_r",font=23,partitions=None):
    a=np.atleast_2d(a);lim=limit or max(1,float(np.max(np.abs(a))))
    ax.imshow(a,cmap=cmap,vmin=-lim,vmax=lim,aspect="equal")
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            v=a[i,j];txt=str(int(v)) if float(v).is_integer() else f"{v:.3g}"
            ax.text(j,i,txt,ha="center",va="center",fontsize=font,color="white" if abs(v)>.63*lim else INK)
    ax.set_xticks([]);ax.set_yticks([]);ax.set_title(title,pad=15)
    ax.set_xticks(np.arange(-.5,a.shape[1],1),minor=True);ax.set_yticks(np.arange(-.5,a.shape[0],1),minor=True)
    ax.grid(which="minor",color="white",linewidth=2);ax.tick_params(which="minor",length=0)
    if partitions:
        for k in partitions[0]:ax.axhline(k-.5,color=INK,lw=3)
        for k in partitions[1]:ax.axvline(k-.5,color=INK,lw=3)
    for s in ax.spines.values():s.set_visible(False)
def plane(ax,lim=3):
    ax.set_aspect("equal");ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim)
    ax.axhline(0,color="#aab4c3",lw=.8);ax.axvline(0,color="#aab4c3",lw=.8);ax.grid(color="#e6eaf0")
    ax.set_xlabel("x");ax.set_ylabel("y");ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.yaxis.set_major_locator(MaxNLocator(integer=True))
def polygon(ax,a,color,label):
    ax.plot(a[0],a[1],color=color,lw=2.5,marker="o",ms=5,label=label)
    ax.fill(a[0],a[1],color=color,alpha=.11)
def table(ax,rows,cols,widths=None,font=17):
    ax.axis("off")
    t=ax.table(cellText=rows,colLabels=cols,colWidths=widths,loc="center",cellLoc="center",bbox=[0,0,1,.9])
    t.auto_set_font_size(False);t.set_fontsize(font)
    for (r,c),cell in t.get_celld().items():
        cell.set_edgecolor("#d5dce6");cell.set_linewidth(.6)
        cell.set_facecolor("#e8eef9" if r==0 else("#f7f9fc" if r%2 else"white"))
    return t
def save(fig,folder,name,title,inventory):
    for ax in fig.axes:
        if ax.get_yscale() in ("log","symlog"):
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f"{v:g}"))
    fig.savefig(folder/f"{name}.png",dpi=150,bbox_inches="tight",pad_inches=.22)
    plt.close(fig)
    with Image.open(folder/f"{name}.png") as im:w,h=im.size
    inventory.append({"file":(folder/f"{name}.png").as_posix(),"name":name,"title":title,"width":w,"height":h})
def make(data_dir,figure_dir,benchmark_dir=None):
    root=Path(data_dir);out=Path(figure_dir);out.mkdir(parents=True,exist_ok=True)
    r=json.loads((root/"results.json").read_text(encoding="utf-8"));z=np.load(root/"arrays.npz")
    inv=[]
    def finish(fig,name,title):save(fig,out,name,title,inv)
    fig,axs=plt.subplots(1,3,figsize=(11,4),layout="constrained")
    for ax,a,t in zip(axs,[z["source_A"],z["source_B"],z["source_product"]],["A：3 × 2","B：2 × 2","AB：3 × 2"]):matrix(ax,a,t)
    finish(fig,"01-source-product","同一組原課矩陣的完整乘積")
    rows=[]
    for i in range(3):
        for j in range(2):
            u,v=z["source_terms"][i,j];rows.append([f"c{i+1}{j+1}",str(int(u)),str(int(v)),str(int(u+v))])
    fig,ax=plt.subplots(figsize=(9,4.8),layout="constrained");table(ax,rows,["輸出位置","第 1 項乘積","第 2 項乘積","相加"],font=19)
    ax.set_title("每一格都由同一個內部索引 k 相加");finish(fig,"02-six-inner-products","六格內積的逐項計算")
    fig,axs=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    for j,ax in enumerate(axs):
        x=np.arange(3);a=z["source_A"];b=z["source_B"]
        ax.bar(x-.25,a[:,0]*b[0,j],.24,color=BLUE,label=f"{int(b[0,j])} a₁")
        ax.bar(x,a[:,1]*b[1,j],.24,color=ORANGE,label=f"{int(b[1,j])} a₂")
        ax.bar(x+.25,z["source_product"][:,j],.24,color=GREEN,label="相加")
        ax.axhline(0,color=INK,lw=.8);ax.set_xticks(x,["分量 1","分量 2","分量 3"]);ax.set_ylabel("數值")
        ax.set_title(f"AB 的第 {j+1} 欄");ax.legend(loc="upper center",bbox_to_anchor=(.5,-.14),ncol=3,frameon=False)
    finish(fig,"03-column-combinations","用 B 的一欄當係數，組合 A 的欄")
    fig,axs=plt.subplots(1,3,figsize=(12,4.4),layout="constrained")
    for i,ax in enumerate(axs):
        x=np.arange(2);a=z["source_A"];b=z["source_B"]
        ax.bar(x-.25,a[i,0]*b[0],.24,color=BLUE,label=f"{int(a[i,0])} B 第 1 列")
        ax.bar(x,a[i,1]*b[1],.24,color=ORANGE,label=f"{int(a[i,1])} B 第 2 列")
        ax.bar(x+.25,z["source_product"][i],.24,color=GREEN,label="相加")
        ax.axhline(0,color=INK,lw=.8);ax.set_xticks(x,["分量 1","分量 2"]);ax.set_title(f"AB 第 {i+1} 列")
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),fontsize=11,frameon=False,ncol=1)
    finish(fig,"04-row-combinations","用 A 的一列當係數，組合 B 的列")
    fig,axs=plt.subplots(1,3,figsize=(11,4.2),layout="constrained")
    for ax,a,t in zip(axs,[*z["source_outer_terms"],z["source_product"]],["第 1 個外積：rank 1","第 2 個外積：rank 1","兩項相加：rank 2"]):matrix(ax,a,t,limit=18)
    finish(fig,"05-outer-sum","兩個 rank 1 矩陣相加")
    fig,axs=plt.subplots(1,3,figsize=(11,4),layout="constrained")
    for ax,a,t in zip(axs,[z["standard_basis"],z["basis_after_B"],z["basis_after_A"]],["輸入 e₁、e₂","通過 B：抽出 B 的欄","再通過 A：得到 AB 的欄"]):matrix(ax,a,t,font=22)
    finish(fig,"06-basis-probes","用標準基底找出複合映射")
    fig=plt.figure(figsize=(13,4.2),layout="constrained");a1=fig.add_subplot(131);a2=fig.add_subplot(132);a3=fig.add_subplot(133,projection="3d")
    color=np.linspace(0,1,25)
    for ax,a,t in [(a1,z["input_grid"],"25 個輸入 x"),(a2,z["composition_intermediate"],"第一步 Bx")]:
        ax.scatter(*a,c=color,cmap="viridis",s=45);ax.set_aspect("equal");ax.grid(alpha=.3);ax.set_title(t);ax.set_xlabel("第 1 分量");ax.set_ylabel("第 2 分量")
    y=z["composition_combined"];a3.scatter(*y,c=color,cmap="viridis",s=30);a3.set_title("第二步 A(Bx)");a3.set_xlabel("y₁",labelpad=6);a3.set_ylabel("y₂",labelpad=6);a3.set_zlabel("y₃",labelpad=6);a3.view_init(23,-58)
    finish(fig,"07-composition-inputs","25 個輸入經過兩次線性映射")
    fig,axs=plt.subplots(1,3,figsize=(12,4.2),layout="constrained")
    for ax,key,title,col in zip(axs,["shape_points","geometry_180_first","geometry_180_then_reflect"],["原圖","先轉 180°","再沿 x 軸鏡射"],[BLUE,GREEN,ORANGE]):
        plane(ax);polygon(ax,z[key],col,title);ax.set_title(title)
    finish(fig,"08-rotation-reflection","原課的旋轉與鏡射組合")
    fig,axs=plt.subplots(2,2,figsize=(8.5,7.4),layout="constrained")
    for ax,key,title in zip(axs.flat,["noncomm_A","noncomm_B","noncomm_AB","noncomm_BA"],["原課 A","原課 B","AB","BA"]):matrix(ax,z[key],title,font=27)
    finish(fig,"09-noncommuting-source","原課的非交換數值反例")
    fig,axs=plt.subplots(1,2,figsize=(9,4.1),layout="constrained")
    matrix(axs[0],z["rectangular_AB"],"AB：2 × 2");matrix(axs[1],z["rectangular_BA"],"BA：3 × 3")
    finish(fig,"10-rectangular-both-orders","長方形矩陣的兩種乘法都能存在")
    fig,axs=plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
    matrix(axs[0],z["transpose_product"],"(AB)ᵀ：2 × 3");matrix(axs[1],z["transpose_reversed"],"BᵀAᵀ：2 × 3")
    finish(fig,"11-transpose-reversal","轉置後把相乘次序反過來")
    fig,axs=plt.subplots(1,2,figsize=(10,4.3),layout="constrained")
    matrix(axs[0],z["gram_rows"],"AAᵀ：3 × 3，rank 2",font=24);matrix(axs[1],z["gram_columns"],"AᵀA：2 × 2，rank 2",font=26)
    finish(fig,"12-gram-products","行向量與欄向量的成對內積")
    fig,axs=plt.subplots(1,3,figsize=(12,4.8),layout="constrained")
    for ax,key,title,part in zip(axs,["block_A","block_B","block_product"],["A：3 × 4","B：4 × 3","AB：3 × 3"],[([2],[2]),([2],[2]),([2],[2])]):matrix(ax,z[key],title,font=22,partitions=part)
    finish(fig,"13-block-partitions","分塊邊界與完整乘積")
    fig,axs=plt.subplots(1,3,figsize=(10.5,3.8),layout="constrained")
    for ax,key,title in zip(axs,["block_term_11_1","block_term_11_2","block_C11"],["A₁₁B₁₁","A₁₂B₂₁","兩項相加 = C₁₁"]):matrix(ax,z[key],title,font=25)
    finish(fig,"14-block-entry","左上結果區塊的兩項計算")
    fig,axs=plt.subplots(1,4,figsize=(14,4.2),layout="constrained")
    for k,ax in enumerate(axs):matrix(ax,z["power_matrices"][k],f"K^{k}",font=17,partitions=([2],[2]))
    finish(fig,"15-block-powers","分塊冪的前四個狀態")
    fig,axs=plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
    k=np.arange(9);coef=z["power_coefficients"]
    axs[0].plot(k,coef,"o-",color=BLUE);axs[0].set_yscale("symlog",linthresh=1);axs[0].set_xlabel("乘上 K 的次數 k");axs[0].set_ylabel("G 的倍數");axs[0].set_title("0、1、6、31、156…");axs[0].grid(alpha=.25)
    for j in range(4):axs[1].plot(k,z["power_states"][:,j],marker="o",label=f"第 {j+1} 分量")
    axs[1].set_yscale("symlog",linthresh=1);axs[1].set_xlabel("k");axs[1].set_ylabel("輸出值");axs[1].set_title("輸入 (1,−1,0,0) 的演化");axs[1].legend(loc="upper center",bbox_to_anchor=(.5,-.17),ncol=2,fontsize=12,frameon=False);axs[1].grid(alpha=.25)
    finish(fig,"16-geometric-block-growth","分塊冪中的等比累積")
    fig,axs=plt.subplots(1,3,figsize=(11,4.2),layout="constrained")
    vals=[z["outer_cancellation"][0],z["outer_cancellation"][1],z["outer_cancellation"].sum(0)]
    for ax,a,title in zip(axs,vals,["uvᵀ：rank 1","−uvᵀ：rank 1","相加：rank 0"]):matrix(ax,a,title,limit=6)
    finish(fig,"17-rank-cancellation","外積相加也可能完全抵消")
    fig,axs=plt.subplots(1,2,figsize=(10,4.7),layout="constrained")
    for ax,vals,title,unit in zip(axs,[[2000000,2000],[1000000,1]],["純量乘法次數","中間矩陣大小"],["次","純量個數"]):
        bars=ax.bar(["A(CP)","(AC)P"],vals,color=[ORANGE,BLUE]);ax.set_yscale("log");ax.set_ylim(.5,max(vals)*6);ax.set_ylabel(unit);ax.set_title(title)
        for bar,v in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,v*1.3,f"{v:,}",ha="center",fontsize=16)
    finish(fig,"18-chain-cost-memory","同一乘積的兩種計算預算")
    fig,ax=plt.subplots(figsize=(10,7),layout="constrained")
    plans=r["examples"]["chain_plans"]["plans"];idx=np.argsort([p["cost"] for p in plans])
    labels=[plans[i]["expression"] for i in idx];cost=[plans[i]["cost"] for i in idx]
    ax.barh(np.arange(14),cost,color=[GREEN]+[BLUE]*13);ax.set_yticks(np.arange(14),labels,fontsize=12);ax.invert_yaxis();ax.set_xlabel("純量乘法次數");ax.set_title("同一組五矩陣：全部 14 種加括號方式");ax.set_xlim(0,max(cost)*1.2)
    for i,v in enumerate(cost):ax.text(v+max(cost)*.012,i,f"{v:,}",va="center",fontsize=12)
    finish(fig,"19-fourteen-parenthesizations","十四種括號的計算成本")
    fig,axs=plt.subplots(2,1,figsize=(12,5.4),layout="constrained")
    for ax,p in zip(axs,r["examples"]["precision"]):
        rows=[["精確整數",str(p["M"]),"M + 1","1","1"],[p["dtype"],str(p["M"]),str(int(p["M_plus_1_float"])),"0","1"]]
        table(ax,rows,["計算方式","M","AB 的第 1 項","(AB)C","A(BC)"],widths=[.15,.24,.31,.15,.15],font=14);ax.set_title(f"{p['dtype']}：M = 2^{24 if p['dtype']=='float32' else 53}",fontsize=17)
    finish(fig,"20-rounding-first-one","第一個被捨掉的 1")
    fig,axs=plt.subplots(1,2,figsize=(10,4.3),layout="constrained")
    matrix(axs[0],z["source_product"],"取 B 的直欄係數：AB",limit=27)
    matrix(axs[1],z["source_A"]@z["source_B"].T,"取 B 的橫列係數：ABᵀ",limit=27)
    finish(fig,"21-index-direction","欄係數的下標方向")
    fig,axs=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    matrix(axs[0],z["numpy_matmul"],"A @ B：矩陣乘法");matrix(axs[1],z["numpy_elementwise"],"A * B：逐格相乘")
    finish(fig,"22-numpy-operators","NumPy 的兩種乘法")
    fig,axs=plt.subplots(1,3,figsize=(12,4.8),layout="constrained")
    for ax,key in zip(axs,["A","B","product"]):
        arr=z["fresh_00_"+key];matrix(ax,arr,f"新例 1：{key}，{arr.shape[0]} × {arr.shape[1]}",font=18)
    finish(fig,"23-fresh-compatible-example",f"seed {r['seed']} 的新尺寸例")
    if benchmark_dir:
        br=Path(benchmark_dir);t=json.loads((br/"results.json").read_text(encoding="utf-8"))
        fig,axs=plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
        for dtype,col in [("float32",BLUE),("float64",ORANGE)]:
            rows=[q for q in t["squares"] if q["dtype"]==dtype];ns=np.array([q["n"] for q in rows]);med=np.array([q["median_ms"] for q in rows]);lo=np.array([q["min_ms"] for q in rows]);hi=np.array([q["max_ms"] for q in rows])
            axs[0].plot(ns,med,"o-",color=col,label=dtype);axs[0].fill_between(ns,lo,hi,color=col,alpha=.15)
            axs[1].plot(ns,med*1e6/ns**3,"o-",color=col,label=dtype)
        for ax in axs:ax.set_xscale("log",base=2);ax.set_xticks([64,256,1024,2048],[64,256,1024,2048]);ax.grid(alpha=.2);ax.legend(frameon=False)
        axs[0].set_yscale("log");axs[0].set_ylabel("每次矩陣乘法（毫秒）");axs[0].set_title("9 次量測：中位數與最小—最大")
        axs[1].set_ylabel("毫秒 × 10⁶ / n³");axs[1].set_title("以純量乘法次數正規化")
        for ax in axs:ax.set_xlabel("方陣邊長 n")
        finish(fig,"24-cpu-size-timing","本機單執行緒矩陣乘法耗時")
        fig,ax=plt.subplots(figsize=(8.5,4.7),layout="constrained");xx=np.arange(2)
        slow=[q["slow_median_ms"] for q in t["chains"]];fast=[q["fast_median_ms"] for q in t["chains"]]
        ax.bar(xx-.18,slow,.35,color=ORANGE,label="A(CP)");ax.bar(xx+.18,fast,.35,color=BLUE,label="(AC)P")
        ax.set_yscale("log");ax.set_xticks(xx,[q["dtype"] for q in t["chains"]]);ax.set_ylabel("每次連乘（毫秒，中位數）");ax.set_title("包含中間矩陣配置的實際耗時")
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2,frameon=False)
        for i,q in enumerate(t["chains"]):ax.text(i,slow[i]*1.4,f"{q['ratio']:.1f} 倍",ha="center")
        ax.set_ylim(min(fast)*.5,max(slow)*4)
        finish(fig,"25-chain-real-timing","連乘順序的本機實測")
        fig,ax=plt.subplots(figsize=(8.5,4.7),layout="constrained");rows=t["python_loops"];xx=np.arange(2)
        py=[q["python_median_ms"] for q in rows];nu=[q["numpy_median_ms"] for q in rows]
        ax.bar(xx-.18,py,.35,color=ORANGE,label="Python 三層迴圈");ax.bar(xx+.18,nu,.35,color=BLUE,label="NumPy @")
        ax.set_yscale("log");ax.set_xticks(xx,[f"{q['n']} × {q['n']}" for q in rows]);ax.set_ylabel("每次乘法（毫秒，中位數）");ax.set_title("相同 int64 輸入與相同乘積")
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2,frameon=False);ax.set_ylim(min(nu)*.5,max(py)*4)
        for i,q in enumerate(rows):ax.text(i,py[i]*1.4,f"{q['ratio']:.0f} 倍",ha="center")
        finish(fig,"26-python-and-numpy","逐項迴圈與 NumPy 實作的時間")
    (out/"inventory.json").write_text(json.dumps(inv,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"figure_count":len(inv),"path":out.as_posix(),"seed":r["seed"]},ensure_ascii=False),flush=True)
    return inv

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",default="experiments/output/matrix-multiplication-2016/main");p.add_argument("--figures",default="assets/figures/matrix-multiplication-2016");p.add_argument("--benchmark",default="experiments/output/matrix-multiplication-2016/cpu-benchmark");a=p.parse_args();make(a.data,a.figures,a.benchmark)
