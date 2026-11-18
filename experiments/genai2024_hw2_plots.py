"""Figures from saved HW2 measurements and explicitly constructed arithmetic."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

font_path=Path("C:/Windows/Fonts/msjh.ttc")
if font_path.exists():
    font_manager.fontManager.addfont(str(font_path))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font_path)).get_name()
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titleweight":"bold","figure.facecolor":"white","axes.unicode_minus":False})
BLUE="#386b8e"; ORANGE="#c76736"; GREEN="#3c8066"; GRAY="#7e8790"
DIMENSIONS=("ideas","support","organization","language")
DIMS_ZH=("想法與分析","發展與支持","組織","語言")

def plot_all(result,out_dir):
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True);files=[]
    def save(fig,name):
        p=out/(name+".png");fig.savefig(p,dpi=145,bbox_inches="tight",facecolor="white")
        plt.close(fig);files.append(p);return p
    cfg=result["config"]; essays=result.get("writing",{}).get("essays",{})
    if essays:
        keys=["direct","planned","revised"]
        labels=["直接交付題目","加入場景與結構","帶著計數回去改稿"]
        counts=[essays[k]["counts"]["english_words"] for k in keys]
        targets=[300,cfg["english_target"],cfg["english_target"]]
        fig,ax=plt.subplots(figsize=(10.3,4.8));y=np.arange(3)
        ax.barh(y,counts,color=[GRAY,BLUE,GREEN],height=.56)
        for i,(count,target,key) in enumerate(zip(counts,targets,keys)):
            ax.plot([target,target],[i-.38,i+.38],color="#172e3a",lw=2)
            stop="EOS" if essays[key]["ended_with_eos"] else "token 上限"
            ax.text(max(count,target)+8,i,f"{count} words；{stop}",va="center",fontsize=10)
            ax.text(target,i+.42,f"要求 {target}",ha="center",fontsize=9,color="#344550")
        ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,max(counts+targets)*1.45)
        ax.set_xlabel("本機英文字數：英文字母詞組，詞內連字號／撇號保留")
        ax.set_title("寫下字數要求後，還要回頭量一次");fig.tight_layout();save(fig,"01-english-length")

        row=essays["chinese"];c=row["counts"]
        vals=[c["han_characters"],c["non_whitespace_characters"],row["new_tokens"]]
        fig,ax=plt.subplots(figsize=(9.8,4.4))
        bars=ax.barh([0,1,2],vals,color=[BLUE,GREEN,ORANGE],height=.56)
        ax.bar_label(bars,padding=5,fmt="%d")
        ax.set_yticks([0,1,2],["漢字（全文）","所有非空白字元","模型生成 tokens（含 EOS，如有）"])
        ax.invert_yaxis();ax.set_xlim(0,max(vals)*1.25)
        ax.plot([cfg["chinese_target"]]*2,[-.4,.4],color="#172e3a",lw=2)
        ax.text(cfg["chinese_target"],.48,f"提示約 {cfg['chinese_target']} 字",ha="center",fontsize=9)
        ax.set_xlabel("各列依自己的單位計數")
        ax.set_title("同一篇中文輸出，三種計數回答三個問題")
        fig.tight_layout();save(fig,"02-chinese-units")

        judges=result["writing"]["judges"];matrix=[]
        for row in judges:
            matrix.append([row["parsed_scores"][d] for d in DIMENSIONS] if row["parsed_scores"] else [np.nan]*4)
        matrix=np.asarray(matrix,dtype=float)
        fig,(ax,bx)=plt.subplots(1,2,figsize=(10.2,4.6),gridspec_kw={"width_ratios":[4,1.25]})
        cmap=plt.cm.Blues.copy();cmap.set_bad("#e9e7e1")
        im=ax.imshow(np.ma.masked_invalid(matrix),vmin=0,vmax=10,cmap=cmap,aspect="auto")
        for i,row in enumerate(matrix):
            for j,v in enumerate(row):
                ax.text(j,i,"格式未符" if np.isnan(v) else f"{v:g}",ha="center",va="center",
                        fontsize=10,color="white" if not np.isnan(v) and v>6.5 else "#20313b")
        ax.set_xticks(range(4),DIMS_ZH);ax.set_yticks(range(len(judges)),[f"第 {i+1} 次" for i in range(len(judges))])
        ax.set_title("同一篇草稿，每次從新對話送評")
        scores=[r["weighted_score"] for r in judges]
        bx.set_ylim(len(judges)-.5,-.5);bx.set_xlim(0,10.8);bx.set_yticks([])
        for i,value in enumerate(scores):
            if value is None:bx.text(0,i,"未取得分數",va="center",fontsize=9)
            else:
                bx.barh(i,value,height=.55,color=ORANGE)
                bx.text(value+.15,i,f"{value:g}",va="center",fontsize=10)
        bx.set_title("程式加權");bx.set_xlabel("0–10")
        fig.suptitle("本機 Qwen 的實際輸出與四項分數",fontsize=15,fontweight="bold",y=1.04)
        fig.tight_layout();save(fig,"03-local-judge-runs")

    rubric=result["rubric"]
    before=np.asarray(rubric["before"]);after=np.asarray(rubric["after_support_revision"])
    weights=np.asarray(rubric["weights"]);colors=[BLUE,ORANGE,GREEN,GRAY]
    fig,ax=plt.subplots(figsize=(10.3,4.2));left=np.zeros(2)
    for j,(label,color) in enumerate(zip(DIMS_ZH,colors)):
        vals=np.array([before[j],after[j]])*weights[j]
        ax.barh([0,1],vals,left=left,height=.55,color=color,label=f"{label} × {weights[j]:g}")
        for i,v in enumerate(vals):ax.text(left[i]+v/2,i,f"{v:g}",ha="center",va="center",color="white")
        left+=vals
    for i,total in enumerate(left):ax.text(total+.12,i,f"{total:g}",va="center",fontsize=14,fontweight="bold")
    ax.set_yticks([0,1],["示例："+ "、".join(f"{v:g}" for v in before),f"只把支持分數由 {before[1]:g} 改 {after[1]:g}"])
    ax.invert_yaxis();ax.set_xlim(0,10);ax.set_xlabel("四項對總分的貢獻")
    ax.set_title(f"手算例子：支持加 {after[1]-before[1]:g} 分，總分加 {rubric['weighted_after']-rubric['weighted_before']:.2g}")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.24),ncol=2,frameon=False)
    fig.tight_layout();save(fig,"04-weighted-rubric")

    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.2,4.7))
    ticks=rubric["english_score_ticks"]
    ax.plot([r["essay"] for r in ticks],[r["homework"] for r in ticks],".",color=BLUE,ms=4)
    ax.set_xticks([0,6,7,7.5,8,8.5,9.5,10]);ax.tick_params(axis="x",labelrotation=40)
    ax.set_yticks([0,1,1.5,2,2.5,3,3.5]);ax.set_ylim(-.15,3.9)
    ax.set_xlabel("英文作文分數：投影片的一位小數刻度");ax.set_ylabel("這篇取得的作業分數")
    ax.set_title("英文：依區間換算")
    conv=rubric["mandarin_conversion"][:-1]
    bars=bx.bar([r["grade"] for r in conv],[r["points"] for r in conv],color=GREEN,width=.65)
    bx.bar_label(bars,padding=3,fmt="%g");bx.set_ylim(0,3.9);bx.set_xlabel("中文作文等第")
    bx.set_title("中文：依等第換算")
    fig.suptitle("兩篇作文各占 3.5 分；另有問卷完成 3 分",fontsize=15,fontweight="bold",y=1.02)
    fig.tight_layout();save(fig,"05-grade-conversion")

    selection=result["selection"];rows=selection["rows"];n=[r["n"] for r in rows]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.1,4.8))
    ax.plot(n,[r["expected_score"] for r in rows],"-o",color=ORANGE,label="挑最高分：精確期望")
    ax.axhline(selection["single_expected_score"],color=BLUE,ls="--",label="獨立重評：原分布期望")
    ax.scatter([n[-1]],[selection["monte_carlo"]["selected_mean"]],color="#182e3b",marker="x",s=80,label="實際模擬平均")
    ax.set_xticks(n);ax.set_xlabel("同一內容送評次數 N");ax.set_ylabel("作文分數")
    ax.set_ylim(min(selection["values"])-.05,max(selection["values"])+.08)
    ax.legend(fontsize=9,loc="lower right",frameon=False);ax.set_title("內容固定，挑出的分數會上升")
    bx.plot(n,[100*r["p_at_least_8_5"] for r in rows],"-o",color=GREEN)
    bx.scatter([n[-1]],[100*selection["monte_carlo"]["selected_p_at_least_8_5"]],color="#182e3b",marker="x",s=80)
    bx.set_xticks(n);bx.set_ylim(0,104);bx.set_yticks([0,25,50,75,100])
    bx.set_xlabel("同一內容送評次數 N");bx.set_ylabel("至少一次取得 8.5 分以上（%）")
    bx.set_title("跨過門檻的機率")
    fig.suptitle("自訂獨立抽樣分布：每次的內容與評分分布都相同",fontsize=15,fontweight="bold",y=1.02)
    fig.tight_layout();save(fig,"06-best-of-n")

    vals=selection["values"];probs=selection["probabilities"];last=rows[-1]
    selected=[r["probability"] for r in last["distribution"]]
    simulated=np.array(selection["monte_carlo"]["selected_histogram"])/selection["monte_carlo"]["simulations"]
    fig,ax=plt.subplots(figsize=(10,4.8));x=np.arange(len(vals));w=.24
    for offset,yv,color,label in [(-w,probs,BLUE,"單次分布"),(0,selected,ORANGE,f"挑 {last['n']} 次最高分：精確分布"),
                                  (w,simulated,GREEN,"模擬頻率")]:
        bars=ax.bar(x+offset,np.asarray(yv)*100,w,color=color,label=label)
        ax.bar_label(bars,labels=[("<0.01" if 0<v*100<0.01 else f"{v*100:.2f}") for v in yv],fontsize=9,padding=3)
    ax.set_xticks(x,[f"{v:g} 分" for v in vals]);ax.set_ylim(0,116);ax.set_yticks([0,25,50,75,100])
    ax.set_ylabel("出現比例（%）");ax.set_title("取最大值，改變了交出去的分數分布")
    ax.legend(loc="upper left",ncol=1,frameon=False,fontsize=9)
    fig.tight_layout();save(fig,"07-selected-distribution")

    avg=rubric["nonlinear_average"]
    lookup={r["essay"]:r["homework"] for r in rubric["english_score_ticks"]}
    input_points=[lookup[s] for s in avg["scores"]]
    fig,ax=plt.subplots(figsize=(9.4,4.8))
    bars=ax.bar([0,1],[avg["points_of_mean"],avg["mean_points"]],color=[BLUE,ORANGE],width=.55)
    ax.bar_label(bars,fmt="%.2f",padding=5,fontsize=14)
    ax.set_xticks([0,1],[f"先平均作文分數\n({avg['scores'][0]} + {avg['scores'][1]}) / 2 = {avg['mean_score']}",
                       f"先換算每次作業分數\n({input_points[0]:g} + {input_points[1]:g}) / 2"])
    ax.set_ylim(0,3.0);ax.set_ylabel("作業分數")
    ax.set_title("換算表有門檻，平均與換算的順序會改變結果")
    ax.text(.5,.1,f"各一半機率取得 {avg['scores'][0]} 或 {avg['scores'][1]} 的手算例",transform=ax.transAxes,ha="center",fontsize=10)
    fig.tight_layout();save(fig,"08-average-order")
    return files

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("result");p.add_argument("out")
    a=p.parse_args();r=json.loads(Path(a.result).read_text(encoding="utf-8"))
    print(json.dumps([str(p) for p in plot_all(r,a.out)],ensure_ascii=False))
