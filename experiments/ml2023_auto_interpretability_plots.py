"""Plots built from the executed neuron replay results."""
from pathlib import Path
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
FONT=Path("C:/Windows/Fonts/msjh.ttc")
if FONT.exists():
    fm.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"]=fm.FontProperties(fname=str(FONT)).get_name()
plt.rcParams.update({"font.size":12,"axes.titlesize":15,"axes.labelsize":12,
    "axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,
    "figure.facecolor":"#faf9f6","axes.facecolor":"#faf9f6","savefig.facecolor":"#faf9f6"})
COLORS=["#187e83","#d38d32","#7861ad","#b05254"]
LABELS=["做對事情","明喻","錯字後方","規律中斷","all 的語境"]
RULES={"all":"任何 all","adjacent":"緊接 not / n't","nearby":"前方否定語境"}

def finish(fig,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=140,bbox_inches="tight");plt.close(fig)
    return path

def normalization(r,out):
    d=r["normalization"];x=np.arange(len(d["raw"]))
    fig,axes=plt.subplots(2,1,figsize=(9,6),layout="constrained",sharex=True)
    for ax,vals,label,color in zip(axes,[d["raw"],d["normalized"]],["原活化","提示中的 0–10 整數"],COLORS):
        ax.bar(x,vals,color=color)
        for i,v in enumerate(vals):
            ax.annotate(f"{v:g}",(i,v),xytext=(0,5 if v>=0 else -15),textcoords="offset points",ha="center")
        ax.set_ylabel(label);ax.axhline(0,color="#999",lw=.7);ax.margins(y=.25)
    axes[1].set_xticks(x,[f"x{i}" for i in x])
    axes[0].set_title(f'先截負值、除以 M={d["maximum"]:g}、乘 10 再向下取整，最後封頂 10')
    return finish(fig,Path(out)/"01-normalization.png")

def trace(r,out):
    d=r["focus_window"];rows=d["rows"]
    labels=[str(a["position"])+": "+a["token"].replace("\n","NL").replace(" ","·") for a in rows]
    fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True,layout="constrained")
    for ax,field,color,title in zip(axes,["actual","predicted"],COLORS,
                                   ["GPT-2 XL：原始活化","GPT-4 模擬：0–10 候選的期望值"]):
        vals=[a[field] for a in rows];ax.plot(range(len(rows)),vals,"o-",color=color)
        ax.set_ylabel(title);ax.axhline(0,color="#999",lw=.7);ax.margins(y=.3)
        j=next(i for i,a in enumerate(rows) if a["position"]==d["peak"])
        ax.annotate(f'{vals[j]:.4f}',(j,vals[j]),xytext=(8,8),textcoords="offset points",fontsize=12)
    axes[-1].set_xticks(range(len(rows)),labels,rotation=40,ha="right",fontsize=10)
    axes[0].set_title(f'神經元 {d["neuron"]}，公開評分序列 {d["sequence"]}：對齊同一個 token 看高峰')
    return finish(fig,Path(out)/"02-token-trace.png")

def distribution(r,out):
    d=r["expected_value"];fig,axes=plt.subplots(1,2,figsize=(11,5),layout="constrained")
    for ax,item,name in zip(axes,[d["toy"],d["actual"]],["三個候選的算例","公開模擬記錄"]):
        probs=item.get("conditional",item.get("probabilities"))
        ax.bar(item["values"],probs,color=COLORS[1],width=.65)
        ax.axvline(item["expected"],color=COLORS[0],lw=2,label=f'期望值 {item["expected"]:.4f}')
        ax.axvline(item["argmax"],color=COLORS[2],lw=1.5,ls="--",label=f'最大機率候選 {item["argmax"]:g}')
        ax.set_xticks(item["values"]);ax.set(xlabel="活化候選值",ylabel="保留候選內的條件機率",ylim=(0,max(probs)*1.6))
        ax.set_title(name);ax.legend(loc="upper left",fontsize=10)
    axes[1].set_title(f'神經元 {d["actual"]["neuron"]}：{d["actual"]["token"].strip()}')
    return finish(fig,Path(out)/"03-expected-value.png")

def scores(r,out):
    rows=r["summaries"];fig,ax=plt.subplots(figsize=(11,6),layout="constrained")
    pos=np.arange(len(rows));width=.25
    for j,(key,label) in enumerate([("top","高活化段"),("random","隨機段"),("combined","合併全部 token")]):
        vals=[s[key]["correlation"] if key=="combined" else s["slices"][key]["correlation"] for s in rows]
        bars=ax.bar(pos+(j-1)*width,vals,width,color=COLORS[j],label=label)
        for b,v in zip(bars,vals):
            ax.annotate(f"{v:.3f}",(b.get_x()+b.get_width()/2,v),xytext=(0,4 if v>=0 else -13),
                        textcoords="offset points",ha="center",fontsize=10)
    ax.set_xticks(pos,[f'{s["id"]}\n{label}\nn={s["combined"]["n"]}' for s,label in zip(rows,LABELS)])
    ax.axhline(0,color="#888",lw=.8);ax.set_ylim(-.12,.80);ax.set_ylabel("逐 token Pearson 相關係數")
    ax.set_title("同一份解釋，換一批上下文，分數就會變")
    ax.legend(ncol=3,loc="upper left")
    return finish(fig,Path(out)/"04-five-neuron-scores.png")

def mixture(r,out):
    d=r["mixture"];fig,ax=plt.subplots(figsize=(9,5.6),layout="constrained")
    ax.plot([p["top_weight"] for p in d["points"]],[p["correlation"] for p in d["points"]],"-o",color=COLORS[0],ms=4)
    ax.scatter([d["original_top_weight"]],[d["original_correlation"]],s=80,c=COLORS[1],zorder=3,
               label=f'原檔 token 權重 {d["top_tokens"]}/{d["top_tokens"]+d["random_tokens"]}；ρ={d["original_correlation"]:.4f}')
    ax.set(xlabel="高活化那組的總權重",ylabel="加權 Pearson 相關係數",xlim=(-.02,1.02))
    ax.set_title(f'神經元 {d["neuron"]}：保留每筆預測，只改評分時兩組的比重')
    ax.axhline(0,color="#888",lw=.8);ax.legend(loc="best",fontsize=11);ax.margins(y=.25)
    return finish(fig,Path(out)/"05-mixture-weight.png")

def sequence_scores(r,out):
    focus="/".join(map(str,r["config"]["focus"]))
    d=next(s for s in r["summaries"] if s["id"]==focus)
    fig,ax=plt.subplots(figsize=(10,5.5),layout="constrained")
    rows=d["sequences"];colors=[COLORS[0] if x["group"]=="top" else COLORS[1] for x in rows]
    ax.bar(range(len(rows)),[x["correlation"] for x in rows],color=colors)
    ax.axhline(d["combined"]["correlation"],color=COLORS[2],lw=2,label=f'全部 token 合併：{d["combined"]["correlation"]:.4f}')
    ax.axhline(d["sequence_mean_correlation"],color=COLORS[3],lw=2,ls="--",label=f'各段相關係數平均：{d["sequence_mean_correlation"]:.4f}')
    ax.axhline(0,color="#999",lw=.6);ax.set_xticks(range(len(rows)),[f'{x["index"]}\n{x["n"]} tokens' for x in rows],fontsize=10)
    ax.set_ylim(-.25,1.25);ax.set_ylabel("Pearson 相關係數")
    ax.set_title(f'神經元 {focus}：逐段分數與合併分數');ax.legend(loc="upper right",fontsize=10)
    return finish(fig,Path(out)/"06-sequence-scores.png")

def calibration(r,out):
    d=r["calibration"];a=d["arrays"];actual=np.array(a["actual"])
    fig,axes=plt.subplots(1,2,figsize=(11,5.6),layout="constrained")
    for ax,field,title,color in zip(axes,["predicted","calibrated"],["校準前","用獨立段落擬合後"],COLORS):
        pred=np.array(a[field]);low=min(actual.min(),pred.min());high=max(actual.max(),pred.max())
        ax.scatter(actual,pred,s=16,alpha=.5,c=color);ax.plot([low,high],[low,high],"--",color="#888")
        key="heldout_raw" if field=="predicted" else "heldout_calibrated"
        ax.set(xlabel="原始真活化",ylabel="預測數值",title=f'{title}\nρ={d[key]["correlation"]:.4f}；MSE={d[key]["mse"]:.4f}')
    fig.suptitle(f'{d["neuron"]}：用 {d["fit_n"]} tokens 校準，另 {d["heldout_n"]} tokens 評估\n'
                 f'映射 a = {d["slope"]:.5f} × s {d["intercept"]:+.5f}',fontsize=14)
    return finish(fig,Path(out)/"07-heldout-calibration.png")

def contrast(r,out):
    d=r["lexical"]
    requests=[("top",2,42),("top",2,62),("top",25,17),("random",7,51)]
    selected=[next(c for c in d["cases"] if (c["group"],c["source_index"],c["position"])==key) for key in requests]
    fig,axes=plt.subplots(2,2,figsize=(11.5,8.8),layout="constrained")
    for ax,c in zip(axes.flat,selected):
        vals=[c["actual"]]+[rule["intercept"]+rule["slope"]*c["active"][rule["rule"]] for rule in d["rules"]]
        ax.bar(range(4),vals,color=COLORS)
        for i,v in enumerate(vals):
            ax.annotate(f"{v:.3f}",(i,v),xytext=(0,5 if v>=0 else -14),textcoords="offset points",ha="center",fontsize=11)
        ax.set_xticks(range(4),["真活化","任何 all","緊接否定",f'前 {d["lookback"]} 詞有否定'],fontsize=10)
        ax.set_ylim(min(-.8,min(vals)-.4),max(5,max(vals)+.6));ax.axhline(0,color="#888",lw=.6)
        context=c["context"].replace("\n"," ")
        ax.set_title("\n".join(textwrap.wrap(context,52))+f'\n{c["group"]}[{c["source_index"]}]，位置 {c["position"]}',fontsize=11)
        ax.set_ylabel("原始活化單位")
    return finish(fig,Path(out)/"08-all-contexts.png")

def hypotheses(r,out):
    d=r["lexical"];rules=d["rules"];pos=np.arange(3)
    fig,axes=plt.subplots(1,2,figsize=(11,5.7),layout="constrained")
    for ax,metric,title in zip(axes,["correlation","mse"],["相關係數","平方誤差"]):
        for j,(key,label) in enumerate([("validation",f'原評分池 {d["validation_tokens"]} tokens'),
                                        ("diagnostic",f'追加檢查池 {d["diagnostic_tokens"]} tokens')]):
            values=[x[key][metric] for x in rules]
            bars=ax.bar(pos+(j-.5)*.32,values,.32,color=COLORS[j],label=label)
            for bar,value in zip(bars,values):
                ax.annotate(f"{value:.3f}",(bar.get_x()+bar.get_width()/2,value),xytext=(0,4),
                            textcoords="offset points",ha="center",fontsize=10)
        ax.set_xticks(pos,["任何 all","緊接否定",f'前 {d["lookback"]} 詞有否定'],fontsize=11)
        ax.set_ylabel(title);ax.set_title(title+("：越高越好" if metric=="correlation" else "：越低越好"));ax.margins(y=.35)
    axes[0].legend(fontsize=10,loc="upper left")
    fig.suptitle("三條可直接改寫的規則：幅度只由 320 個訓練 token 擬合",fontsize=14)
    return finish(fig,Path(out)/"09-hypothesis-scores.png")

def intervention(r,out):
    d=r["intervention"];fig,axes=plt.subplots(2,2,figsize=(10,8),layout="constrained")
    names=[("original","原神經元"),("raw_simulator","直接塞入模擬數字"),
           ("mean_replacement","固定為訓練平均"),("calibrated","先映回原始單位")]
    for ax,(key,title) in zip(axes.flat,names):
        values=np.array(d["probabilities"][key])
        im=ax.imshow(values,vmin=0,vmax=1,cmap="YlGnBu",aspect="auto")
        for i in range(4):
            for j in range(3):
                ax.text(j,i,f"{values[i,j]:.3f}",ha="center",va="center",
                        color="white" if values[i,j]>.55 else "#17232c",fontsize=12)
        ax.set_xticks(range(3),["詞彙 A","詞彙 B","詞彙 C"])
        ax.set_yticks(range(4),[f'a={v:g}' for v in d["values"]["original"]])
        ax.set_title(f'{title}\n替換分數={d["ablation_score"][key]:.3f}',fontsize=13)
    fig.colorbar(im,ax=axes.ravel().tolist(),label="下一個 token 的機率",shrink=.8)
    fig.suptitle(f'受控算例：logits = {d["gain"]:g} × [a-2, 0, 1-a]',fontsize=15)
    return finish(fig,Path(out)/"10-intervention.png")

def direction(r,out):
    d=r["direction"];pos=np.arange(len(d["signal"]))
    fig,axes=plt.subplots(1,2,figsize=(11,5.4),layout="constrained")
    a=np.array(d["neurons"])
    for j in range(2):
        axes[0].plot(pos,a[:,j],"o-",color=COLORS[j],label=f'座標 {j+1}，ρ={d["correlations"][j]:.3f}')
    axes[0].plot(pos,d["signal"],"k--",label="想追蹤的訊號 s");axes[0].legend(fontsize=10)
    axes[0].set_title("每一個座標都混著干擾")
    axes[1].plot(pos,d["signal"],"o-",color=COLORS[0],lw=4,label="s")
    axes[1].plot(pos,d["direction"],"x--",color=COLORS[2],lw=2,ms=9,label="(座標1＋座標2)／2")
    axes[1].set_title(f'沿方向取值後，ρ={d["direction_correlation"]:.0f}');axes[1].legend(fontsize=10)
    for ax in axes:ax.set_xlabel("六個觀察位置");ax.set_ylabel("受控算例的活化值");ax.axhline(0,color="#999",lw=.7)
    return finish(fig,Path(out)/"11-direction.png")

FUNCTIONS=[normalization,trace,distribution,scores,mixture,sequence_scores,calibration,contrast,hypotheses,intervention,direction]
def all_figures(result,out):
    return [f(result,out) for f in FUNCTIONS]
