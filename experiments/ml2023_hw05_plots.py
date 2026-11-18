"""Figures read the active run's settings and real saved outputs."""
from pathlib import Path
import json, math, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({"font.family":"Microsoft JhengHei","axes.unicode_minus":False,
                     "font.size":11,"axes.spines.top":False,"axes.spines.right":False})
COLORS={"constant":"#d6753e","noam":"#2679aa"}
LABELS={"constant":"固定學習率","noam":"暖身後遞減"}

def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def wrap(text,width=25): return "\n".join(textwrap.wrap(text,width,break_long_words=True,replace_whitespace=False))
def finish(fig,path):
    fig.savefig(path,dpi=130,bbox_inches="tight",facecolor="white")
    plt.close(fig);return str(path)

def make_figures(output,figures):
    output=Path(output);figures=Path(figures);figures.mkdir(parents=True,exist_ok=True)
    all_results=read(output/"results.json");settings=all_results["settings"]
    data=read(output/"data.json");mechanics=read(output/"mechanics.json")
    arms={n:read(output/n/"results.json") for n in ("constant","noam")}
    paths=[]
    # 01: actual full-corpus cleaning.
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    counts=mechanics["source_data_counts"];raw=counts["raw_counts"]["en"];kept=counts["clean_counts"]["en"]
    bars=ax[0].bar(["原始成對列","通過清理"],[raw,kept],color=["#9aa3ad","#2679aa"])
    for b in bars:ax[0].text(b.get_x()+b.get_width()/2,b.get_height(),f"{int(b.get_height()):,}",ha="center",va="bottom")
    ax[0].set_ylim(0,raw*1.15);ax[0].set_ylabel("中英配對列數")
    reasons=["too_short","ratio","too_long"];values=[counts["classification"][k] for k in reasons]
    bars=ax[1].bar(["空句／過短","長度比 > 9","任一側 > 1,000"],values,color=["#d6753e","#bd8447","#8f7185"])
    ax[1].set_yscale("log");ax[1].set_ylabel("移除列數（對數軸）")
    for b,v in zip(bars,values):ax[1].text(b.get_x()+b.get_width()/2,v*1.12,str(v),ha="center")
    ax[1].set_ylim(.7,max(values)*3);fig.suptitle("同一份官方資料，逐列執行保存本的 clean_corpus")
    fig.tight_layout();paths.append(finish(fig,figures/"01-data-cleaning.png"))
    # 02: selected actual token lengths.
    fig,ax=plt.subplots(figsize=(8,5))
    for split,color in [("train","#2679aa"),("valid","#d6753e")]:
        rows=data["rows"][split]
        ax.scatter([len(r["src"]) for r in rows],[len(r["tgt"]) for r in rows],
                   alpha=.65,s=23,label=f'{split}：{len(rows)} 列',color=color)
    ax.set(xlabel="英文 subword 數，含 EOS",ylabel="中文 subword 數，含 EOS",
           title=f'固定資料抽樣；詞表實際 {data["vocab_size_actual"]:,} 個 token')
    ax.legend();ax.grid(alpha=.2);fig.tight_layout();paths.append(finish(fig,figures/"02-selected-lengths.png"))
    # 03: source schedule versus actual run.
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    steps=np.arange(1,12001);original=2/np.sqrt(256)*np.minimum(steps**-.5,steps*4000**-1.5)
    ax[0].plot(steps,original,label="完成公式 × factor 2",color="#2679aa")
    ax[0].axhline(.002,color="#d6753e",label="原空格 0.001 × factor 2")
    ax[0].axvline(4000,color="#89939c",linestyle=":",label="warmup 4,000")
    ax[0].set(title="2023 保存本的 NoamOpt 包裝",xlabel="optimizer update",ylabel="實際學習率")
    ax[0].legend(fontsize=9)
    for n,r in arms.items():ax[1].plot([x["step"] for x in r["trace"]],[x["lr"] for x in r["trace"]],label=LABELS[n],color=COLORS[n])
    ax[1].axvline(settings["warmup"],color="#89939c",linestyle=":")
    ax[1].set(title=f'本次暖身 {settings["warmup"]} 次；兩臂 {settings["updates"]} 次更新',xlabel="optimizer update",ylabel="實際學習率")
    ax[1].legend();fig.tight_layout();paths.append(finish(fig,figures/"03-learning-rates.png"))
    # 04: loss. The plotted smoothing window is explicit.
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for n,r in arms.items():
        v=np.array([x["loss"] for x in r["trace"]]);window=min(20,len(v))
        averaged=np.convolve(v,np.ones(window)/window,mode="valid")
        ax[0].plot(np.arange(window,len(v)+1),averaged,label=LABELS[n],color=COLORS[n])
        ax[1].plot([x["step"] for x in r["validation"]],[x["loss"] for x in r["validation"]],
                   marker="o",label=LABELS[n],color=COLORS[n])
    ax[0].set(title=f"訓練 loss：每 {window} 次移動平均",xlabel="optimizer update",ylabel="每個非 PAD token 的平滑交叉熵")
    ax[1].set(title=f'固定 {data["selected_counts"]["valid"]} 列的 teacher-forced loss',xlabel="optimizer update",ylabel="每個非 PAD token 的平滑交叉熵")
    for a in ax:a.legend();a.grid(alpha=.2)
    fig.tight_layout();paths.append(finish(fig,figures/"04-losses.png"))
    # 05: all gradients, before and after clipping.
    fig,ax=plt.subplots(2,1,figsize=(11,6),sharex=True)
    for a,(n,r) in zip(ax,arms.items()):
        trace=r["trace"];x=[t["step"] for t in trace];before=[t["preclip_norm"] for t in trace];after=[t["postclip_norm"] for t in trace]
        a.plot(x,before,color=COLORS[n],lw=.9,label="裁切前")
        a.plot(x,after,color="#677780",lw=.8,alpha=.8,label="裁切後")
        a.axhline(settings["clip_norm"],color="#342a26",ls="--",lw=1,label=f'門檻 {settings["clip_norm"]:g}')
        chosen=r["gradient_summary"]["first_two_clipped"]
        if chosen:a.scatter([t["step"] for t in chosen],[t["preclip_norm"] for t in chosen],s=65,facecolors="none",edgecolors="red",linewidths=1.4,zorder=4)
        a.set_ylabel("全模型梯度 L2 norm")
        a.set_title(f'{LABELS[n]}：{r["gradient_summary"]["clipped_updates"]}/{len(trace)} 次超過門檻；紅圈為最早兩次')
        a.legend(loc="upper right",ncol=3,fontsize=9)
    ax[-1].set_xlabel("optimizer update");fig.tight_layout();paths.append(finish(fig,figures/"05-gradient-clipping.png"))
    # 06: actual Fairseq 3f6ba43 position table.
    arrays=np.load(output/"mechanics-arrays.npz");sim=arrays["similarity"]
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    im=ax[0].imshow(sim[2:130,2:130],vmin=-1,vmax=1,cmap="coolwarm",origin="lower",extent=[2,129,2,129])
    ax[0].set(title="1026 × 256 原公式：取索引 2–129",xlabel="位置表索引",ylabel="位置表索引")
    fig.colorbar(im,ax=ax[0],label="cosine")
    distance=np.arange(100);ax[1].plot(distance,sim[2,2:102],color="#2679aa")
    ax[1].scatter([24,25],[sim[2,26],sim[2,27]],color="#d6753e",zorder=4)
    ax[1].set(title="與索引 2 的距離；局部會回升",xlabel="位置距離",ylabel="cosine")
    ax[1].grid(alpha=.2);fig.tight_layout();paths.append(finish(fig,figures/"06-positions.png"))
    # 07: actual attention with its future mask.
    diag=arms["noam"]["diagnostics"];arr=np.load(output/"noam"/"diagnostic-arrays.npz")
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    ax[0].imshow(arr["causal_mask"],vmin=0,vmax=1,cmap="Greys")
    ax[0].set(title="True = 禁止讀取；第 0–7 個 prefix token",xlabel="key 位置",ylabel="query 位置")
    attention=arr["attention"].mean(0)
    im=ax[1].imshow(attention,vmin=0,vmax=1,cmap="Blues")
    ax[1].set(title=f'{settings["heads"]} 個 head 平均的實際 attention',xlabel="key 位置",ylabel="query 位置")
    fig.colorbar(im,ax=ax[1],label="權重");fig.tight_layout();paths.append(finish(fig,figures/"07-causal-attention.png"))
    # 08: same row, unchanged earlier inputs, different future input.
    fig,ax=plt.subplots(figsize=(10,4))
    names=["因果遮罩：改未來 token","移除因果遮罩：同樣修改","來源 PAD 遮罩：加 3 個 PAD","移除來源 PAD 遮罩：同樣加 PAD"]
    keys=["causal_earlier_max_abs_delta","unmasked_earlier_max_abs_delta","source_pad_masked_max_abs_delta","source_pad_unmasked_max_abs_delta"]
    values=[diag[k] for k in keys]
    ax.barh(names,values,color=["#2679aa","#d6753e","#2679aa","#d6753e"])
    maxv=max(values)
    for i,v in enumerate(values):ax.text(v+maxv*.015,i,f"{v:.3g}",va="center")
    ax.set_xlim(0,maxv*1.22);ax.invert_yaxis();ax.set_xlabel("logits 最大絕對差")
    ax.set_title(f'同一個已訓練模型，固定 raw_id={diag["raw_id"]} 的輸入')
    fig.tight_layout();paths.append(finish(fig,figures/"08-mask-interventions.png"))
    # 09: scored actual generations.
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for k,(n,r) in enumerate(arms.items()):
        ax[0].bar(k,r["bleu"]["score"],color=COLORS[n])
        ax[0].text(k,r["bleu"]["score"],f'{r["bleu"]["score"]:.3f}',ha="center",va="bottom")
        ax[1].plot(range(1,5),r["bleu"]["precisions"],marker="o",color=COLORS[n],
                   label=f'{LABELS[n]}；BP={r["bleu"]["bp"]:.3f}')
    ax[0].set_xticks([0,1],list(LABELS.values()));ax[0].set_ylabel("corpus BLEU（0–100）")
    ax[0].set_ylim(0,max(r["bleu"]["score"] for r in arms.values())*1.25+0.1)
    ax[0].set_title(f'{data["selected_counts"]["valid"]} 列，自由生成對人工參考譯文')
    ax[1].set(title="逐階精確率（含 exp 平滑）",xlabel="n-gram",ylabel="百分比")
    ax[1].set_xticks(range(1,5));ax[1].legend();fig.tight_layout();paths.append(finish(fig,figures/"09-generation-bleu.png"))
    # 10: tokenizer coverage from saved IDs, including EOS in each denominator.
    fig,ax=plt.subplots(figsize=(9,4))
    labels=[];values=[];counts=[]
    for split in ("train","valid"):
        st=data["split_token_counts"][split]
        for lang,key in [("英文","source"),("中文","target")]:
            denom=st["source"] if key=="source" else st["target_including_eos"]
            num=st[key+"_unk"];labels.append(f"{split} {lang}");values.append(100*num/denom);counts.append((num,denom))
    bars=ax.bar(labels,values,color=["#2679aa","#2679aa","#d6753e","#d6753e"])
    for b,v,(num,denom) in zip(bars,values,counts):ax.text(b.get_x()+b.get_width()/2,v,f"{num}/{denom}\n{v:.2f}%",ha="center",va="bottom")
    ax.set_ylim(0,max(values)*1.4+.2);ax.set_ylabel("UNK 占 token 的百分比（分母含 EOS）")
    ax.set_title("詞表只用訓練列建立：把未知字造成的資訊損失列出來")
    fig.tight_layout();paths.append(finish(fig,figures/"10-tokenizer-coverage.png"))
    return paths

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--figures",required=True)
    a=p.parse_args();print(json.dumps(make_figures(a.output,a.figures),ensure_ascii=False))
