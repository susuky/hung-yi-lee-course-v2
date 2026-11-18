"""由保存的真實推論與機制結果繪圖。"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

plt.rcParams.update({"font.family":["DejaVu Sans","Microsoft JhengHei"],"mathtext.fontset":"dejavusans","axes.unicode_minus":False,
                     "font.size":11,"figure.dpi":130,"savefig.dpi":130})
BLUE="#286486";GREEN="#287862";ORANGE="#c58a25";RED="#ad514e";GRAY="#d9dce0"

def finish(fig,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    return path.as_posix()

def vectors(result,path):
    d=result["mechanics"]["gradient"];e0=np.array(d["original"])
    fig,ax=plt.subplots(1,2,figsize=(9.3,4.1),layout="constrained")
    ax[0].scatter(*e0,s=80,color="black",zorder=3);ax[0].annotate("原字 e₀=(1,1)",e0,xytext=(8,12),textcoords="offset points")
    for name,p,col in zip(d["names"][:2],d["candidates"][:2],[GREEN,RED]):
        p=np.array(p);ax[0].annotate("",p,e0,arrowprops=dict(arrowstyle="->",color=col,lw=2.5))
        ax[0].scatter(*p,s=65,color=col)
        ax[0].annotate(f"{name}=({p[0]:g},{p[1]:g})",p,xytext=(8,5),textcoords="offset points",color=col)
    ax[0].set(xlim=(-.4,3),ylim=(-.4,2.6),xlabel="向量第 1 維",ylabel="向量第 2 維",title="箭頭從原字指向候選")
    ax[0].set_aspect("equal");ax[0].grid(alpha=.2)
    x=np.arange(3);w=.34
    ax[1].bar(x-w/2,d["candidate_minus_original"],w,color=BLUE,label="g · (候選 − 原字)")
    ax[1].bar(x+w/2,d["reversed_sign"],w,color=ORANGE,label="把差寫反")
    ax[1].axhline(0,color="black",lw=.7);ax[1].set_xticks(x,d["names"])
    ax[1].set(title="g=(2,−1)：正確估計選 A",ylabel="預估 loss 變化",ylim=(-4,4))
    ax[1].legend(loc="upper center",bbox_to_anchor=(.5,-.12),fontsize=9)
    return finish(fig,path)

def local_curve(result,path):
    d=result["probes"]["gradient"]
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    for name,col in [("enjoy",GREEN),("doubt",BLUE),("hate",RED)]:
        row=next(r for r in d["candidates"] if r["candidate"]==name)
        x=[r["t"] for r in row["curve"]];y=[r["actual_loss"] for r in row["curve"]];z=[r["linear_loss"] for r in row["curve"]]
        for i,ax in enumerate(axes):
            take=[j for j,t in enumerate(x) if i==1 or t<=.25]
            ax.plot([x[j] for j in take],[y[j] for j in take],"o-",color=col,label=name+" 實算")
            ax.plot([x[j] for j in take],[z[j] for j in take],"--",color=col,alpha=.8,label=name+" 一階估計")
    axes[0].set(xlim=(-.005,.255),ylim=(0, max(r["actual_loss"] for row in d["candidates"] for r in row["curve"] if r["t"]<=.25)*1.1),
                title="靠近原字：t ≤ 0.25",xlabel="e(t) = e₀ + t · (e候選 − e₀)",ylabel="正類 cross-entropy")
    axes[1].set(yscale="log",title="整段替換：t = 1 換成新 token",xlabel="插值 t",ylabel="loss（對數刻度）")
    axes[1].legend(fontsize=8,loc="upper left")
    for ax in axes:ax.grid(alpha=.2)
    return finish(fig,path)

def mlm(result,path):
    versions=result["probes"]["mlm"]["versions"]
    fig,axes=plt.subplots(1,2,figsize=(10.5,5.2),layout="constrained")
    for ax,kind,label in zip(axes,["masked","unmasked"],["遮掉 recommend","保留 recommend"]):
        rows=versions[kind]["top10"][:6]
        y=np.arange(len(rows));vals=[r["probability"] for r in rows]
        colors=[GREEN if r["sentiment_probabilities"][1]>=.5 else RED for r in rows]
        ax.barh(y,vals,color=colors);ax.set_yticks(y,[r["token"] for r in rows]);ax.invert_yaxis()
        for yy,v in zip(y,vals):ax.text(v+.012,yy,f"{100*v:.3f}%",va="center",fontsize=9)
        ax.set(xlim=(0,1.08),title=label,xlabel="BERT 在此位置的填字機率")
    fig.suptitle("同一句 I highly … it.：前六個候選",fontsize=14)
    fig.legend(handles=[Patch(color=GREEN,label="代入後情感分類為正面"),Patch(color=RED,label="代入後情感分類為負面")],
               loc="outside lower center",ncol=2,fontsize=9)
    return finish(fig,path)

def edit_matrix(result,path):
    d=result["mechanics"]["edit"];a=np.array(d["matrix"])
    fig,ax=plt.subplots(figsize=(6.4,5.3),layout="constrained")
    ax.imshow(a,cmap="Blues",vmin=0,vmax=max(7,int(a.max())))
    ax.set_xticks(np.arange(a.shape[1]),["∅"]+list(d["target"]))
    ax.set_yticks(np.arange(a.shape[0]),["∅"]+list(d["source"]))
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):ax.text(j,i,str(a[i,j]),ha="center",va="center",color="white" if a[i,j]>4 else "#172b3a")
    for i,j in d["trace"]:ax.add_patch(Rectangle((j-.47,i-.47),.94,.94,fill=False,edgecolor=ORANGE,lw=2))
    ax.set(xlabel="目標前綴",ylabel="原字串前綴",title=f'{d["source"]} → {d["target"]}：最少 {d["distance"]} 次編輯')
    return finish(fig,path)

def rank_case(result,path):
    d=result["ranking_case"]
    rows=sorted(d["words"],key=lambda r:-r["weighted_score"])[:8]
    labels=[str(r["position"])+": "+r["word"]+" → "+r["candidate"] for r in rows]
    fig,axes=plt.subplots(1,2,figsize=(11, max(4.7,len(rows)*.47)),layout="constrained",sharey=True)
    y=np.arange(len(rows))
    for ax,key,title,col in zip(axes,["saliency","weighted_score"],["遮成 [UNK] 的機率下降","softmax 權重 × 最佳候選下降"],[BLUE,GREEN]):
        vals=[r[key] for r in rows];ax.barh(y,vals,color=col);ax.axvline(0,color="black",lw=.6)
        span=max(max(vals)-min(vals),max(abs(v) for v in vals),1e-5)
        ax.set_xlim(min(0,min(vals))-.05*span,max(0,max(vals))+.43*span)
        for yy,v in zip(y,vals):ax.text(max(0,v)+.02*span,yy,f"{v:.5f}",va="center",fontsize=9)
        ax.set(title=title)
    axes[0].set_yticks(y,labels);axes[0].invert_yaxis()
    fig.suptitle(f'第 {d["idx"]} 句：同一候選池的兩個排序分數',fontsize=14)
    return finish(fig,path)

def genetic(result,path):
    d=result["mechanics"]["genetic"];x=np.arange(len(d["fitness"]))
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    for ax,key,title in zip(axes,["fitness","probabilities"],["目標類機率／fitness","抽選親代的機率"]):
        vals=d[key];ax.bar(x,vals,color=BLUE if key=="fitness" else GREEN)
        for xx,v in zip(x,vals):ax.text(xx,v+.012,f"{v:.4f}" if key=="fitness" else f"{100*v:.2f}%",ha="center")
        ax.set_xticks(x,["個體 "+str(i+1) for i in x]);ax.set(ylim=(0,.75),title=title,ylabel="機率")
    fig.suptitle(f'先除以總和 {d["total"]:.2f}，四個親代權重才合計 100%',fontsize=13)
    return finish(fig,path)

def paired_labels(result):
    names={"weighted":"加權排序","saliency":"純重要度排序"}
    extra=[k for k in result["paired_different_keys"] if k!="ranking"]
    return [names[arm]+("\n"+", ".join(f'{k}={result["paired_configs"][arm][k]}' for k in extra) if extra else "")
            for arm in ["weighted","saliency"]]

def audit_counts(result,path):
    pairs=result["paired"]; audits=[pairs["weighted_audit"],pairs["saliency_audit"]]
    fig,ax=plt.subplots(figsize=(10,4.5),layout="constrained")
    bottom=np.zeros(2);colors=[GREEN,ORANGE,RED,"#805b9c",GRAY]
    keys=["pass","borderline","reject","unreviewed","not_flipped"];labs=["通過原意及句法條件","有疑點","原意／結構改變","尚無逐句審讀","未改判"]
    for key,lab,col in zip(keys,labs,colors):
        vals=np.array([a["counts"].get(key,0) if key!="not_flipped" else a["initially_correct"]-sum(a["counts"].values()) for a in audits])
        ax.bar(np.arange(2),vals,bottom=bottom,color=col,label=lab,width=.48)
        for i,v in enumerate(vals):
            if v:ax.text(i,bottom[i]+v/2,str(v),ha="center",va="center",color="white" if key in ["pass","reject","unreviewed"] else "#25313b")
        bottom+=vals
    labels=[f'{n}\n全部改判 {sum(a["counts"].values())}/{a["initially_correct"]}' for n,a in zip(paired_labels(result),audits)]
    ax.set_xticks([0,1],labels);ax.set(ylabel="原本答對的句子數",title="每一次改判，都再讀回原句與最終句")
    ax.legend(loc="upper left",bbox_to_anchor=(1,1),fontsize=9)
    return finish(fig,path)

def paired_matrix(result,path):
    c=result["paired"]["counts"];mat=np.array([[c["both"],c["weighted_only"]],[c["saliency_only"],c["neither"]]])
    fig,ax=plt.subplots(figsize=(6,4.5),layout="constrained")
    ax.imshow(mat,cmap="Blues",vmin=0,vmax=max(mat.max(),1))
    for i in range(2):
        for j in range(2):ax.text(j,i,str(mat[i,j]),ha="center",va="center",fontsize=26,color="white" if mat[i,j]>mat.max()/2 else BLUE)
    weighted_label,saliency_label=paired_labels(result)
    ax.set_xticks([0,1],["改判","未改判"])
    ax.set_yticks([0,1],["改判","未改判"])
    ax.set_xlabel(saliency_label)
    ax.set_ylabel(weighted_label)
    ax.set_title(f'相同 {result["paired"]["eligible"]} 句逐筆配對')
    return finish(fig,path)

def case_probabilities(result,examples,other,path):
    now={x["idx"]:x for x in examples}; old={x["idx"]:x for x in other}
    w,s=(now,old) if result["local"]["config"]["ranking"]=="weighted" else (old,now)
    ids=[i for i in [31,37,38,44,59,62] if i in w and i in s]
    fig,ax=plt.subplots(figsize=(10,4.8),layout="constrained")
    y=np.arange(len(ids));h=.23
    weighted_label,saliency_label=paired_labels(result)
    for off,label,vals,col in [(-h,"原句",[w[i]["clean_probabilities"][w[i]["label"]] for i in ids],GRAY),
                              (0,weighted_label+" 最終句",[w[i]["final_probabilities"][w[i]["label"]] for i in ids],BLUE),
                              (h,saliency_label+" 最終句",[s[i]["final_probabilities"][s[i]["label"]] for i in ids],ORANGE)]:
        ax.barh(y+off,vals,height=h,color=col,label=label)
    ax.set_yticks(y,["第 "+str(i)+" 句" for i in ids]);ax.invert_yaxis();ax.axvline(.5,ls="--",color=RED,lw=1)
    title=("同一句、同一分類器，只改替換排序"
           if result["paired_different_keys"]==["ranking"]
           else "同一句、同一分類器\n不同設定："+", ".join(result["paired_different_keys"]))
    ax.set(xlim=(0,1),xlabel="原資料標籤的機率",title=title)
    ax.legend(loc="upper left",bbox_to_anchor=(1,1))
    return finish(fig,path)

def tokenization(result,path):
    rows=result["probes"]["tokenization"]
    fig,ax=plt.subplots(figsize=(10.3,5.4),layout="constrained");ax.axis("off")
    body=[[r["word"]," · ".join(r["tokens"]),str(len(r["tokens"]))] for r in rows]
    table=ax.table(cellText=body,colLabels=["輸入字","DistilBERT WordPiece","token 數"],loc="center",
                   colWidths=[.22,.65,.13],cellLoc="left")
    table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,1.8)
    for (i,j),cell in table.get_celld().items():
        cell.set_edgecolor("#d9dee3")
        if i==0:cell.set_facecolor("#e5edf1");cell.set_text_props(weight="bold")
    ax.set_title("字面相近的字，可能走過不同的 token 序列",pad=18)
    return finish(fig,path)

def counterfit(result,path):
    d=result["mechanics"]["counterfit"];rows=d["antonyms"]
    fig,axes=plt.subplots(1,2,figsize=(9.2,4.1),layout="constrained")
    vals=[r["antonym_cost"] for r in rows];x=np.arange(len(rows))
    axes[0].bar(x,vals,color=RED);axes[0].set_xticks(x,[str(r["angle"])+"°" for r in rows])
    for xx,v in zip(x,vals):axes[0].text(xx,v+.02,f"{v:.3f}",ha="center")
    axes[0].set(title="反義詞：達到直角後代價已為 0",ylabel="max(0, δ − 距離)",ylim=(0,max(.65,max(vals)*1.3)))
    axes[1].bar([0,1],[d["synonym_cost"],d["preservation_cost"]],color=[GREEN,BLUE])
    axes[1].set_xticks([0,1],["同義詞夾角 45°","鄰居距離 0.1 → 0.4"])
    for xx,v in enumerate([d["synonym_cost"],d["preservation_cost"]]):axes[1].text(xx,v+.02,f"{v:.4f}",ha="center")
    axes[1].set(ylim=(0,.5),title="另外兩項保留語義結構",ylabel="hinge 代價")
    return finish(fig,path)

def universal(result,path):
    d=result["mechanics"]["gradient"];v=np.array(d["deltas"]);g=np.array(d["batch_gradients"])
    matrix=np.vstack((g@v.T,np.array(d["targeted_scores"])))
    fig,ax=plt.subplots(figsize=(7.8,4.1),layout="constrained")
    lim=max(abs(matrix.min()),abs(matrix.max()));ax.imshow(matrix,cmap="RdBu_r",vmin=-lim,vmax=lim,aspect="auto")
    ax.set_xticks([0,1,2],d["names"]);ax.set_yticks([0,1,2],["句 1 的目標 loss","句 2 的目標 loss","兩句平均"])
    for i in range(3):
        for j in range(3):ax.text(j,i,f"{matrix[i,j]:g}",ha="center",va="center",fontsize=20,color="white" if abs(matrix[i,j])>lim*.65 else "#172b3a")
    ax.add_patch(Rectangle((d["targeted_choice"]-.48,1.52),.96,.96,fill=False,edgecolor=ORANGE,lw=3))
    ax.set_title("共用一個 trigger token：選平均目標 loss 下降最多的 B")
    return finish(fig,path)

def all_figures(result,examples,other,folder):
    folder=Path(folder);items=[]
    functions=[("01-vector-direction",vectors),("02-local-linear-curve",local_curve),
               ("03-masked-unmasked",mlm),("04-edit-distance",edit_matrix),
               ("05-ranking-case",rank_case),("06-genetic-normalization",genetic),
               ("07-sentence-audit",audit_counts),("08-paired-flips",paired_matrix)]
    for name,fn in functions:items.append(fn(result,folder/(name+".png")))
    items.append(case_probabilities(result,examples,other,folder/"09-case-probabilities.png"))
    for name,fn in [("10-tokenization",tokenization),("11-counterfitting",counterfit),("12-batch-target",universal)]:
        items.append(fn(result,folder/(name+".png")))
    return items
