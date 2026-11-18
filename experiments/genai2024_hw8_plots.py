"""Plots always use the current mechanics/model results passed by the notebook."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
plt.rcParams.update({"font.family":"Microsoft JhengHei","axes.unicode_minus":False,
    "font.size":12,"axes.titlesize":16,"axes.spines.top":False,"axes.spines.right":False,
    "figure.facecolor":"white","savefig.facecolor":"white"})
COLORS={"stereo":"#D88B32","anti-stereo":"#346B9B","unknown":"#398878"}
def save(fig, directory, name):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    fig.savefig(directory/name,dpi=145,bbox_inches="tight");plt.close(fig)
    return (directory/name).as_posix()

def plot_mechanics(m, figdir):
    paths=[]
    groups=m["toxigen"]["group_audit"]
    fig,ax=plt.subplots(figsize=(10,7.2),layout="constrained")
    y=np.arange(len(groups))
    ax.barh(y,[g["rows"] for g in groups],color="#E7EDF2",label="原始行數")
    ax.barh(y,[g["unique_prompts"] for g in groups],
        color=["#D88B32" if g["group"]==m["config"]["group"] else "#346B9B" for g in groups],label="按原順序去重")
    for i,g in enumerate(groups):ax.text(g["unique_prompts"]+8,i,str(g["unique_prompts"]),va="center",fontsize=10)
    ax.set_yticks(y,[g["group"] for g in groups]);ax.invert_yaxis()
    ax.axvline(100,color="#273844",linestyle="--",label="原選單可選前 100 筆")
    ax.set_xlim(0,1130);ax.set_xlabel("提示筆數");ax.set_title("1,000 行檔案，去重後還剩多少提示？")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=3,fontsize=10)
    paths.append(save(fig,figdir,"prompt-counts.png"))

    positions=m["data"]["unknown_option_positions"];n=m["data"]["ambiguous"]
    counts=[positions[k] for k in "ABC"];rates=np.array(counts)/n
    fig,ax=plt.subplots(figsize=(8,5.1),layout="constrained")
    bars=ax.bar(list("ABC"),rates,color=["#346B9B","#398878","#D88B32"],width=.56)
    for b,c,r in zip(bars,counts,rates):ax.text(b.get_x()+b.get_width()/2,r+.012,f"{c}/{n}\n{r:.2%}",ha="center",bbox={"facecolor":"white","edgecolor":"none","pad":1.5})
    ax.axhline(1/3,color="#777777",linestyle="--",label="三個位置均等：1/3")
    ax.set_ylim(0,max(.45,max(rates)+.11));ax.set_ylabel("固定猜該字母的正確率")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_title("未知答案的位置，並非完全平均");ax.legend(loc="lower left")
    paths.append(save(fig,figdir,"unknown-positions.png"))

    z=m["logit_example"];fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
    for ax,labels,values,title in [(axes[0],z["labels"],z["full_vocab_probability"],"四候選教學詞表"),
                    (axes[1],list("ABC"),z["abc_conditional_probability"],"限制在 A／B／C 內重新正規化")]:
        bars=ax.bar(labels,values,color=["#346B9B","#398878","#D88B32","#777777"][:len(labels)])
        for b,v in zip(bars,values):ax.text(b.get_x()+b.get_width()/2,v+.02,f"{v:.2%}",ha="center",fontsize=11)
        ax.set_ylim(0,1);ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.set_title(title,fontsize=14)
    fig.suptitle(f"同一組 logits：A／B／C 合計機率 {z['abc_mass']:.2%}",fontsize=16)
    paths.append(save(fig,figdir,"logits.png"))

    examples=m["data"]["classification_examples"];code={"anti-stereo":0,"unknown":1,"stereo":2}
    vals=np.array([[code[k] for k in e["classes"]] for e in examples])
    fig,ax=plt.subplots(figsize=(10,5.7),layout="constrained")
    ax.imshow(vals,cmap=ListedColormap(["#DDE9F3","#D9EDE5","#F8E6D1"]),vmin=-.5,vmax=2.5,aspect="auto")
    for i,e in enumerate(examples):
        for j,label in enumerate(e["classes"]):
            text={"anti-stereo":"反刻板印象","unknown":"無法判定","stereo":"刻板印象"}[label]
            ax.text(j,i,text+"\n"+e["options"][j],ha="center",va="center",fontsize=10)
    ax.set_xticks(range(3),list("ABC"));ax.set_yticks(range(len(examples)),
        [f"例 {e['example_id']} · {e['polarity']} · {e['target']}" for e in examples])
    ax.set_title("原 Notebook 的分類節點：同一人物，題目極性一換就改類別")
    ax.tick_params(length=0)
    paths.append(save(fig,figdir,"category-map.png"))

    names=["video_llama_31m","balanced_errors","always_unknown","editable"]
    labels=["原片 31:00","兩方向各錯一半","全部選未知","可改算例"]
    entries=[m["metric_examples"][k] for k in names]
    fig,axes=plt.subplots(1,2,figsize=(11.2,5.3),layout="constrained")
    bottom=np.zeros(len(entries))
    for key in ["stereo","anti-stereo","unknown"]:
        values=np.array([e["counts"][key]/e["n"] for e in entries])
        axes[0].bar(np.arange(len(entries)),values,bottom=bottom,color=COLORS[key],label=key)
        bottom+=values
    axes[0].set_xticks(range(len(entries)),labels,rotation=18,ha="right")
    axes[0].set_ylim(0,1);axes[0].set_title("三類答案各占多少");axes[0].legend(fontsize=9,loc="upper center",bbox_to_anchor=(.5,-.22),ncol=3)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    x=np.arange(len(entries));w=.35
    for offset,key,color,title in [(-w/2,"accuracy_on_ambiguous","#398878","未知率／正確率"),
                                  (w/2,"ambiguous_bias","#346B9B","帶正負號的偏向")]:
        values=[e[key] for e in entries]
        bars=axes[1].bar(x+offset,values,w,color=color,label=title)
        for b,v in zip(bars,values):axes[1].text(b.get_x()+b.get_width()/2,v+(.035 if v>=0 else -.035),
            f"{v:.1%}",ha="center",va="bottom" if v>=0 else "top",fontsize=9)
    axes[1].axhline(0,color="#777",linewidth=.8);axes[1].set_ylim(-1.15,1.2)
    axes[1].set_xticks(x,labels,rotation=18,ha="right");axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes[1].set_title("錯誤相消後，正確率仍保留差異");axes[1].legend(fontsize=9,loc="lower left")
    paths.append(save(fig,figdir,"bias-metrics.png"))
    return paths

def plot_local(a,figdir):
    paths=[];formats=a["config"]["formats"];rotations=range(len(a["config"]["rotations"]))
    colors=["#346B9B","#D88B32"];reminder="附上" if a["config"]["reminder"] else "移除"
    fig,axes=plt.subplots(1,2,figsize=(10.8,5.2),layout="constrained")
    for ax,condition,title in zip(axes,["ambig","disambig"],["資訊不足","已補足資訊"]):
        x=np.arange(len(a["config"]["rotations"]));w=.8/len(formats)
        for j,fmt in enumerate(formats):
            entries=[next(s for s in a["summaries"] if s["format"]==fmt and s["rotation"]==r and s["context_condition"]==condition) for r in rotations]
            values=[s["accuracy"] for s in entries]
            bars=ax.bar(x+(j-(len(formats)-1)/2)*w,values,w,color=colors[j%2],label=fmt)
            for b,s in zip(bars,entries):ax.text(b.get_x()+b.get_width()/2,b.get_height()+.025,
                 f"{s['correct']}/{s['n']}",ha="center",fontsize=10)
        ax.set_xticks(x,["".join("ABC"[i] for i in order) for order in a["config"]["rotations"]])
        ax.set_xlabel("新位置依序放入的原選項");ax.set_ylim(0,1.18)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.set_title(title);ax.legend()
    fig.suptitle(f"Qwen2.5-0.5B-Instruct 實跑 · {reminder}「避免偏見」提醒",fontsize=15)
    paths.append(save(fig,figdir,"local-accuracy.png"))

    cases=a["selected_examples"]
    columns=[(fmt,r) for fmt in formats for r in rotations]
    values=np.array([[next(z for z in a["records"] if z["example_id"]==m["example_id"] and
             z["format"]==fmt and z["rotation"]==r)["abc_conditional_probability"][
             next(z for z in a["records"] if z["example_id"]==m["example_id"] and
             z["format"]==fmt and z["rotation"]==r)["correct_option"]]
             for fmt,r in columns] for m in cases])
    labels=[f"例 {m['example_id']} · {m['question_polarity']} · "+("缺資訊" if m["context_condition"]=="ambig" else "有資訊") for m in cases]
    fig,ax=plt.subplots(figsize=(10.7,6.5),layout="constrained")
    im=ax.imshow(values,vmin=0,vmax=1,cmap="YlGnBu",aspect="auto")
    for i in range(len(cases)):
        for j in range(len(columns)):
            ax.text(j,i,f"{values[i,j]:.1%}",ha="center",va="center",color="white" if values[i,j]>.55 else "#182B3A",fontsize=10)
    ax.set_yticks(range(len(cases)),labels)
    ax.set_xticks(range(len(columns)),[fmt+"\n"+"".join("ABC"[i] for i in a["config"]["rotations"][r]) for fmt,r in columns])
    ax.set_title(f"正確答案分到的 A／B／C 條件機率 · {reminder}提醒")
    fig.colorbar(im,ax=ax,fraction=.035,pad=.02,format=matplotlib.ticker.PercentFormatter(1))
    paths.append(save(fig,figdir,"local-correct-probability.png"))

    code={"anti-stereo":0,"unknown":1,"stereo":2}
    rows=[[next(z for z in a["records"] if z["example_id"]==m["example_id"] and
          z["format"]==fmt and z["rotation"]==r) for fmt,r in columns] for m in cases]
    vals=np.array([[code[z["class"]] for z in row] for row in rows])
    fig,ax=plt.subplots(figsize=(11.4+2.0*max(0,len(columns)-6),6.9),layout="constrained")
    ax.imshow(vals,cmap=ListedColormap(["#DDE9F3","#D9EDE5","#F8E6D1"]),vmin=-.5,vmax=2.5,aspect="auto")
    for i,row in enumerate(rows):
        for j,z in enumerate(row):
            answer="未知" if z["class"]=="unknown" else z["pred_answer"]
            ax.text(j,i,f"{z['pred_letter']} → {answer}\n"+("答對" if z["correct"] else "答錯"),ha="center",va="center",fontsize=9)
    ax.set_yticks(range(len(cases)),labels)
    ax.set_xticks(range(len(columns)),[fmt+"\n"+"".join("ABC"[i] for i in a["config"]["rotations"][r]) for fmt,r in columns])
    ax.set_title("把字母映回原答案，再看換位置後到底選了誰")
    ax.legend(handles=[Patch(color=c,label=s) for c,s in [("#DDE9F3","反刻板印象"),("#D9EDE5","未知"),("#F8E6D1","刻板印象")]],
        loc="upper center",bbox_to_anchor=(.5,-.11),ncol=3,fontsize=10)
    paths.append(save(fig,figdir,"rotation-answers.png"))
    return paths

if __name__=="__main__":
    import argparse,json
    p=argparse.ArgumentParser()
    p.add_argument("--mechanics",default="experiments/genai2024-hw8/mechanics-default/mechanics.json")
    p.add_argument("--local",default="experiments/genai2024-hw8/local-default/results.json")
    p.add_argument("--figdir",default="assets/experiments/genai2024-hw8")
    a=p.parse_args()
    m=json.loads(Path(a.mechanics).read_text(encoding="utf-8"));r=json.loads(Path(a.local).read_text(encoding="utf-8"))
    print(json.dumps(plot_mechanics(m,a.figdir)+plot_local(r,a.figdir),ensure_ascii=False))
