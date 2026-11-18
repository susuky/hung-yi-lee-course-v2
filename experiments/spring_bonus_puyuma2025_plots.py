"""Plots for the public Puyuma metric notebook; every value comes from results."""
from pathlib import Path
import json
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
FONT = Path("C:/Windows/Fonts/msjh.ttc")
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(FONT)).get_name()
plt.rcParams.update({"font.size": 12, "axes.titlesize": 15, "axes.labelsize": 12,
                     "axes.unicode_minus": False, "figure.facecolor": "#fffefa",
                     "axes.facecolor": "#fffefa", "text.color": "#243746",
                     "axes.labelcolor": "#243746", "xtick.color": "#243746",
                     "ytick.color": "#243746", "savefig.facecolor": "#fffefa"})
TEAL, AMBER, BLUE, GREY = "#20756e", "#d39735", "#4a76a8", "#83969d"

def finish(fig, path, note):
    fig.text(.04,.025,note,fontsize=10,color="#52646e",va="bottom")
    fig.savefig(path,dpi=140,bbox_inches="tight",pad_inches=.22)
    plt.close(fig)
    return str(path)

def clean(ax, grid="x"):
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis=grid,alpha=.18)
    ax.set_axisbelow(True)

def plot_aggregation(r, path):
    a=r["aggregation"];scores=a["scores"]
    names={"pyu_zh_bleu":"卑南→中文 BLEU","zh_pyu_bleu":"中文→卑南 BLEU",
           "pyu_zh_chrf":"卑南→中文 chrF","zh_pyu_chrf":"中文→卑南 chrF"}
    keys=list(scores)
    fig,axs=plt.subplots(1,2,figsize=(13,6.6),gridspec_kw={"width_ratios":[1.35,1]})
    fig.suptitle("先得到四個分數，再各取四分之一",fontsize=20,y=.98)
    y=np.arange(len(keys))
    bars=axs[0].barh(y,[scores[k] for k in keys],color=[TEAL if k.startswith("pyu_zh") else AMBER for k in keys])
    axs[0].set_yticks(y,[names[k] for k in keys]);axs[0].invert_yaxis()
    axs[0].set_xlim(0,max(scores.values())*1.25);axs[0].set_xlabel("教學用分數")
    for bar,k in zip(bars,keys):
        axs[0].text(bar.get_width()+1,bar.get_y()+bar.get_height()/2,
                    f"{scores[k]:g}  × {a['score_weights'][k]:g}",va="center")
    vals=[a["official_four_score_mean"],a["count_weighted_comparison"]]
    bars=axs[1].bar(["四項等權平均","按句數加權"],vals,color=[TEAL,GREY],width=.58)
    for b,v in zip(bars,vals):axs[1].text(b.get_x()+b.get_width()/2,v+.6,f"{v:.3f}",ha="center")
    axs[1].set_ylim(0,max(vals)*1.25);axs[1].set_ylabel("聚合後分數")
    counts=a["test_counts"]
    axs[1].set_title(f"句數：卑南→中文 {counts['pyu_zh']}；中文→卑南 {counts['zh_pyu']}",fontsize=12)
    for ax in axs:clean(ax,"y" if ax is axs[1] else "x")
    fig.tight_layout(rect=[.01,.09,.99,.92])
    return finish(fig,path,"分數為手設算例。左側四項等權符合官方公式；右側灰柱示範改用句數權重時的結果。")

def plot_bleu(r,path):
    rows=r["bleu_candidates"];data=np.array([x["precisions"] for x in rows])
    fig,axs=plt.subplots(1,2,figsize=(13,7),gridspec_kw={"width_ratios":[1.6,1]})
    fig.suptitle("BLEU：命中數、字數懲罰與平滑一起決定結果",fontsize=19,y=.99)
    axs[0].imshow(data,vmin=0,vmax=100,cmap="YlGnBu",aspect="auto")
    axs[0].set_xticks(range(data.shape[1]),[f"{n}-gram" for n in range(1,data.shape[1]+1)])
    axs[0].set_yticks(range(len(rows)),[f"{x['label']}\nBP={x['bp']:.3f}" for x in rows])
    for i,row in enumerate(rows):
        for j,(c,t,p) in enumerate(zip(row["counts"],row["totals"],row["precisions"])):
            axs[0].text(j,i,f"{c}/{t}\n{p:.1f}%",ha="center",va="center",
                        color="white" if p>65 else "#243746",fontsize=12)
    vals=[x["score"] for x in rows];y=np.arange(len(rows))
    axs[1].barh(y,vals,color=[TEAL,AMBER,BLUE,GREY])
    axs[1].set_yticks(y,[x["label"] for x in rows]);axs[1].invert_yaxis()
    axs[1].set_xlim(0,116);axs[1].set_xlabel("BLEU（0–100）")
    for i,v in enumerate(vals):axs[1].text(v+1,i,f"{v:.2f}",va="center")
    clean(axs[1])
    fig.text(.04,.095,"參考句："+r["config"]["reference"],fontsize=12)
    fig.tight_layout(rect=[.01,.15,.99,.92])
    return finish(fig,path,"SacreBLEU 2.6.0；13a、exp smoothing、4 階、effective_order=False。格內第一行是原始命中數／候選數，色階與百分比含平滑。")

def plot_chrf(r,path):
    fig,axs=plt.subplots(1,2,figsize=(13,7),gridspec_kw={"width_ratios":[1.3,1]})
    ref=r["config"]["morphology_reference"]
    fig.suptitle("字元很接近時，chrF 會留下多少分？",fontsize=20,y=.99)
    sets=r["beta_sensitivity"];hyp=[x["hypothesis"] for x in sets[0]["rows"]]
    y=np.arange(len(hyp));h=.23
    for i,(group,color) in enumerate(zip(sets,[BLUE,TEAL,AMBER])):
        vals=[x["score"] for x in group["rows"]]
        bars=axs[0].barh(y+(i-1)*h,vals,height=h,color=color,label=f"β={group['beta']}")
        for b,v in zip(bars,vals):axs[0].text(v+.7,b.get_y()+h/2,f"{v:.1f}",va="center",fontsize=10)
    axs[0].set_yticks(y,hyp);axs[0].invert_yaxis();axs[0].set_xlim(0,116)
    axs[0].set_xlabel("chrF 分數");axs[0].legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,fontsize=10)
    chosen=r["chrf_morphology"][min(1,len(r["chrf_morphology"])-1)]
    ns=[x["order"] for x in chosen["rows"]]
    axs[1].plot(ns,[x["precision"] for x in chosen["rows"]],"o-",label="precision",color=TEAL)
    axs[1].plot(ns,[x["recall"] for x in chosen["rows"]],"s-",label="recall",color=AMBER)
    axs[1].set_ylim(0,1.08);axs[1].set_xticks(ns);axs[1].set_xlabel("字元 n-gram 的 n")
    axs[1].set_title(chosen["hypothesis"]+"\n對照 "+ref,fontsize=12);axs[1].legend()
    for ax in axs:clean(ax,"y" if ax is axs[1] else "x")
    fig.tight_layout(rect=[.01,.13,.99,.92])
    return finish(fig,path,f"參考形態：{ref}。字元 1–{r['config']['char_order']} 階、忽略空白、保留大小寫與連字號；詞義依官方投影片的同一組構詞例子。")

def plot_orthography(r,path):
    d=r["orthography"]
    fig,axs=plt.subplots(1,2,figsize=(13,7.5),gridspec_kw={"width_ratios":[1.7,1]})
    fig.suptitle("先固定字形與切詞，再解讀分數",fontsize=20,y=.99)
    rows=d["apostrophes"];y=np.arange(len(rows));h=.34
    axs[0].barh(y-h/2,[x["chrf2"] for x in rows],height=h,color=TEAL,label="原字串 chrF (β=2)")
    axs[0].barh(y+h/2,[x["chrf2_both_apostrophes_normalized"] for x in rows],height=h,color=AMBER,label="兩側統一撇號後")
    axs[0].set_yticks(y,[x["label"] for x in rows]);axs[0].invert_yaxis();axs[0].set_xlim(0,115)
    for i,row in enumerate(rows):
        for offset,key in [(-h/2,"chrf2"),(h/2,"chrf2_both_apostrophes_normalized")]:
            axs[0].text(row[key]+1,i+offset,f"{row[key]:.1f}",va="center",fontsize=10)
    axs[0].legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,fontsize=10);axs[0].set_xlabel("chrF (β=2)")
    cs=d["chinese"]
    vals=[x["score"] for x in cs]
    axs[1].bar([x["tokenizer"] for x in cs],vals,color=[GREY,BLUE],width=.6)
    axs[1].set_ylim(0,max(vals+[30])*1.3);axs[1].set_ylabel("BLEU")
    for i,v in enumerate(vals):axs[1].text(i,v+.8,f"{v:.2f}",ha="center")
    axs[1].set_title("候選：我要地瓜。\n參考：我要買地瓜。",fontsize=13)
    for ax in axs:clean(ax,"y" if ax is axs[1] else "x")
    fig.tight_layout(rect=[.01,.12,.99,.92])
    return finish(fig,path,"左圖只把 ‘ 和 ’ 映成 '，不刪除這個字母；大小寫、空白與其他字元各依顯示設定處理。右圖仍用 4 階、exp smoothing、effective_order=False。")

def plot_retrieval(r,path):
    d=r["retrieval"];fig,axs=plt.subplots(1,2,figsize=(13,6.8),sharex=True)
    fig.suptitle("重複詞條會佔掉檢索名額",fontsize=20,y=.99)
    for ax,kind,title,color in zip(axs,["raw_top_k","deduplicated_top_k"],
            ["保留示範重複列","依完整詞條去重後"],[GREY,TEAL]):
        hits=d[kind];ys=np.arange(len(hits))
        ax.barh(ys,[x["score"] for x in hits],color=color)
        ax.set_yticks(ys,[x["pyu"]+"\n"+x["zh"] for x in hits]);ax.invert_yaxis()
        ax.set_xlim(0,1.15);ax.set_xlabel("字元 unigram / bigram 集合 Dice")
        distinct=len({(x["pyu"],x["zh"]) for x in hits})
        ax.set_title(f"{title}\n{len(hits)} 個位置，{distinct} 個不同詞條",fontsize=14)
        for i,x in enumerate(hits):ax.text(x["score"]+.02,i,f"{x['score']:.3f}",va="center")
        clean(ax)
    fig.tight_layout(rect=[.01,.15,.99,.9])
    return finish(fig,path,f"查詢：{d['query']}；k={d['k']}。這個小實驗另插入 {d['inserted_demo_duplicate_copies']} 份相同詞條；實際競賽檔案的重複數尚未取得。")

def plot_paper(r,path):
    rows=r["paper_ablation"]["rows"];ys=np.arange(len(rows))
    fig,axs=plt.subplots(1,2,figsize=(13,7.1),gridspec_kw={"width_ratios":[1,1.3]})
    fig.suptitle("文法書裡，哪種內容帶來翻譯訊號？",fontsize=20,y=.99)
    toks=[x["tokens_nltk"]/1000 for x in rows]
    axs[0].barh(ys,toks,color=GREY)
    axs[0].set_yticks(ys,[x["label"] for x in rows]);axs[0].invert_yaxis()
    axs[0].set_xlim(0,max(toks)*1.25);axs[0].set_xlabel("提示長度（千個 NLTK tokens）")
    for i,v in enumerate(toks):axs[0].text(v+1,i,f"{v:g}k",va="center")
    h=.34
    for off,key,label,color in [(-h/2,"eng_kgv","英文→Kalamang",TEAL),(h/2,"kgv_eng","Kalamang→英文",AMBER)]:
        vals=[x[key] for x in rows];axs[1].barh(ys+off,vals,height=h,color=color,label=label)
        for i,v in enumerate(vals):axs[1].text(v+.25,i+off,f"{v:.1f}",va="center",fontsize=11)
    axs[1].set_yticks(ys,[x["condition"] for x in rows]);axs[1].invert_yaxis();axs[1].set_xlim(0,41)
    axs[1].set_xlabel("chrF++");axs[1].legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,fontsize=10)
    for ax in axs:clean(ax)
    fig.tight_layout(rect=[.01,.14,.99,.91])
    return finish(fig,path,"重繪 ICLR 2025 Aycock 等人 Table 2：Gemini-1.5-Flash-001，100 句／方向。數字來自原論文；本機重算的是差值與比例。")

def plot_corpus(r,path):
    c=r["corpus"];fig,axs=plt.subplots(1,2,figsize=(13,6.8))
    fig.suptitle("整批 n-gram 加總後，分數和逐句平均不同",fontsize=19,y=.99)
    dirs=["pyu_zh","zh_pyu"];labels=["卑南→中文","中文→卑南"];xs=np.arange(2);w=.32
    for off,key,label,color in [(-w/2,"corpus_bleu","整批 BLEU",TEAL),(w/2,"mean_sentence_bleu","逐句 BLEU 平均",GREY)]:
        vals=[c[d][key] for d in dirs];bs=axs[0].bar(xs+off,vals,width=w,label=label,color=color)
        for b,v in zip(bs,vals):axs[0].text(b.get_x()+w/2,v+.8,f"{v:.2f}",ha="center",fontsize=11)
    axs[0].set_xticks(xs,labels);axs[0].set_ylim(0,108);axs[0].legend(loc="upper right",fontsize=10)
    axs[0].set_ylabel("BLEU")
    scores=[c["pyu_zh"]["corpus_bleu"],c["zh_pyu"]["corpus_bleu"],
            c["pyu_zh"]["chrf"],c["zh_pyu"]["chrf"]]
    names=["卑南→中\nBLEU","中→卑南\nBLEU","卑南→中\nchrF","中→卑南\nchrF"]
    bs=axs[1].bar(names,scores,color=[TEAL,AMBER,TEAL,AMBER],width=.62)
    for b,v in zip(bs,scores):axs[1].text(b.get_x()+b.get_width()/2,v+.8,f"{v:.2f}",ha="center",fontsize=10)
    axs[1].axhline(c["four_score_mean"],ls="--",color=BLUE,label=f"四項平均 {c['four_score_mean']:.3f}")
    axs[1].set_ylim(0,108);axs[1].legend(loc="upper right",fontsize=10)
    for ax in axs:clean(ax,"y")
    fig.tight_layout(rect=[.01,.13,.99,.91])
    return finish(fig,path,"三組官方公開句子，候選譯文以刪詞、重複等方式手設。左圖逐句版啟用有效階數；右圖是此算例的四項分數。")

PLOTS={"four-scores":plot_aggregation,"bleu-counts":plot_bleu,
       "chrf-morphology":plot_chrf,"orthography":plot_orthography,
       "retrieval-duplicates":plot_retrieval,"grammar-ablation":plot_paper,
       "corpus-scores":plot_corpus}

def render_all(result, output_dir=None):
    out=Path(output_dir or ROOT/"assets/figures/spring-bonus-puyuma2025")
    out.mkdir(parents=True,exist_ok=True)
    return {name:fn(result,out/f"{name}.png") for name,fn in PLOTS.items()}

if __name__=="__main__":
    r=json.loads((ROOT/"experiments/output/spring-bonus-puyuma2025/results.json").read_text(encoding="utf-8"))
    print(json.dumps(render_all(r),ensure_ascii=False,indent=2))
