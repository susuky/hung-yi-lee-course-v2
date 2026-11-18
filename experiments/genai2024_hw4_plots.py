"""把當次機制重播與本機模型輸出畫成圖。"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib import font_manager
FONT = "Microsoft JhengHei" if any(f.name=="Microsoft JhengHei" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family":[FONT,"DejaVu Sans"],"font.size":11,"axes.unicode_minus":False,
                     "axes.spines.top":False,"axes.spines.right":False})
BLUE, ORANGE, GREEN = "#245d8d", "#b65e28", "#26745e"
NAMES = {"direct":"直接作答","steps":"逐步思考","example":"附解題範例","emotion":"情緒提示"}

def finish(fig, path):
    fig.savefig(path,dpi=155,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    return str(path)

def make_figures(mechanics, local, directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    paths={}
    selected=mechanics["parser"][:9]
    fig, ax=plt.subplots(figsize=(12,5.7),layout="constrained")
    ax.axis("off")
    rows=[]
    for r in selected:
        response=r["response"]
        if len(response)>45:response="0.45 … Final answer: 0.5."
        rows.append([response,"["+", ".join(f"{x:.12g}" for x in r["numbers"])+"]",
                     "通過" if r["correct"] else "未通過"])
    table=ax.table(cellText=rows,colLabels=["第二階段回應","官方正規表示式抓到的數字","與答案比對"],
                   colWidths=[.49,.33,.18],loc="center",cellLoc="left")
    table.auto_set_font_size(False);table.set_fontsize(11);table.scale(1,2.05)
    for (row,col),cell in table.get_celld().items():
        cell.set_edgecolor("#d8e0e6")
        if row==0:cell.set_facecolor("#dce9f2")
        elif col==2:cell.set_facecolor("#d8eee3" if selected[row-1]["correct"] else "#f6e0d5")
    ax.set_title("回應寫法會改變解析器抓到的數字與計分",fontsize=16,pad=14)
    fig.supxlabel("前兩列答案是 1440；其餘列是 0.45。文字為明列的解析器輸入範例。",fontsize=11)
    paths["parser"]=finish(fig,directory/"parser-forms.png")

    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout="constrained",gridspec_kw={"width_ratios":[1.25,1]})
    cases=mechanics["voting"]["cases"]
    flags=np.array([c["correct_flags"] for c in cases],dtype=int)
    axes[0].imshow(flags,cmap=ListedColormap(["#f4dfd3","#d2e8da"]),vmin=0,vmax=1,aspect="auto")
    for i,c in enumerate(cases):
        for j,response in enumerate(c["responses"]):
            axes[0].text(j,i,response+"\n"+("對" if flags[i,j] else "錯"),ha="center",va="center",fontsize=12)
    axes[0].set(xticks=range(3),xticklabels=["第 1 次","第 2 次","第 3 次"],
                yticks=range(3),yticklabels=[f"{c['correct_count']}/3 → "+("通過" if c["passes"] else "未過") for c in cases])
    axes[0].set_title(f"先比正解 {mechanics['voting']['truth']}，再數正確次數")
    p=np.linspace(0,1,201);axes[1].plot(p,p,color="#8c9299",label="一次答對率 p")
    axes[1].plot(p,3*p*p-2*p*p*p,color=BLUE,label="三次獨立取樣，至少兩次對")
    for r in mechanics["voting"]["independent_trials"]:
        if r["p"] in [.4,.7]:
            axes[1].scatter(r["p"],r["p_two_of_three"],color=ORANGE,zorder=3)
            axes[1].annotate(f"({r['p']:.1f}, {r['p_two_of_three']:.3f})",
                             (r["p"],r["p_two_of_three"]),xytext=(7,-20),textcoords="offset points")
    axes[1].set(xlim=(0,1),ylim=(0,1),xlabel="每次正確機率 p",ylabel="題目通過機率")
    axes[1].legend(fontsize=9,loc="upper left")
    paths["votes"]=finish(fig,directory/"three-trial-vote.png")

    fig,ax=plt.subplots(figsize=(11.7,4.4),layout="constrained")
    summaries=local["summaries"];qids=local["config"]["question_ids"]
    counts=np.array([[q["correct_trials"] for q in row["questions"]] for row in summaries])
    ax.imshow(counts,cmap=ListedColormap(["#f3e7df","#e4edf2","#b5d4c4","#6ba18b"]),vmin=0,vmax=3,aspect="auto")
    for i in range(len(summaries)):
        for j in range(len(qids)):
            ax.text(j,i,f"{counts[i,j]}/3"+("\n通過" if counts[i,j]>=2 else "\n未過"),
                    ha="center",va="center",fontsize=13)
    ax.set(xticks=range(len(qids)),xticklabels=[f"公開題 Q{x}" for x in qids],
           yticks=range(len(summaries)),yticklabels=[NAMES.get(s["prompt_name"],s["prompt_name"]) for s in summaries])
    c=local["config"]
    ax.set_title(f"同題換提示：三次第二階段回應的實際計分\nQwen2.5-0.5B-Instruct · seed {c['seed']} · temperature {c['temperature']:g}",fontsize=15,pad=14)
    paths["local_scores"]=finish(fig,directory/"local-scores.png")

    fig,ax=plt.subplots(figsize=(11.7,4.5),layout="constrained")
    q=qids[0];token=[r for r in local["token_counts"] if r["question_id"]==q]
    x=np.arange(len(token))
    for field,dx,label,color in [("template_tokens_qwen",-.18,"模板原文",BLUE),
                                ("rendered_tokens_qwen",.18,f"代入 Q{q} 後",ORANGE)]:
        bars=ax.bar(x+dx,[r[field] for r in token],.34,label=label,color=color)
        ax.bar_label(bars,padding=4)
    ax.set(xticks=x,xticklabels=[NAMES.get(r["prompt_name"],r["prompt_name"]) for r in token],
           ylabel="Qwen tokenizer token 數",ylim=(0,max(r["rendered_tokens_qwen"] for r in token)*1.25))
    ax.set_title("模板長度與送進模型的題目長度各有一個數字",fontsize=16,pad=14);ax.legend()
    fig.supxlabel("此圖使用本機 Qwen tokenizer，計數尚未加聊天模板。官方 1024 門檻呼叫 Gemini count_tokens。",fontsize=10)
    paths["tokens"]=finish(fig,directory/"template-tokens.png")

    fig,axes=plt.subplots(1,2,figsize=(11.7,4.4),layout="constrained")
    values=[local["new_model_calls"],local["repeat_new_model_calls"]]
    bars=axes[0].bar(["清空此實驗快取後","完全相同輸入重播"],values,color=[BLUE,ORANGE],width=.55)
    axes[0].bar_label(bars,padding=5);axes[0].set(ylabel="新增的本機生成呼叫",ylim=(0,max(values+[1])*1.22))
    axes[0].set_title("每個 trial 有自己的快取檔")
    stages=[1,2];caps=[];total=[]
    for stage in stages:
        calls=[call for row in local["rows"] for call in row["calls"] if call["stage"]==stage]
        caps.append(sum(not call["reached_eos"] and call["new_tokens"]==call["max_new_tokens"] for call in calls))
        total.append(len(calls))
    bars=axes[1].bar(["第一階段","第二階段"],caps,color=ORANGE,width=.55)
    axes[1].bar_label(bars,labels=[f"{n}/{d}" for n,d in zip(caps,total)],padding=5)
    axes[1].set(ylabel="新增生成中用完額度的次數",ylim=(0,max(total+[1])*1.22))
    axes[1].set_title(f"讀回應時也查看停止位置\n輸出上限 {c['max_rationale_tokens']} / {c['max_answer_tokens']} tokens")
    paths["cache_cap"]=finish(fig,directory/"cache-and-cap.png")

    fig,ax=plt.subplots(figsize=(11.7,4.3),layout="constrained")
    ax.axis("off")
    steps=mechanics["states"]["steps"]
    first=steps[0]["textbox"];edited=steps[1]["textbox"]
    label=lambda text: "A：Think in short steps." if text==first else "B：Check the units." if text==edited else "空白"
    rows=[]
    for step in steps:
        active="A：Think in short steps." if "Think in short steps." in step["active_render"] else step["active_render"]
        rows.append([step["event"],label(step["textbox"]),active,label(step["saved_prompt"]) if "saved_prompt" in step else "—"])
    table=ax.table(cellText=rows,colLabels=["操作","文字框目前內容","Evaluate 使用的模板","這一步存入 JSON"],
                   colWidths=[.22,.25,.28,.25],loc="center",cellLoc="left")
    table.auto_set_font_size(False);table.set_fontsize(11);table.scale(1,2.2)
    for (row,col),cell in table.get_celld().items():
        cell.set_edgecolor("#d8e0e6")
        if row==0:cell.set_facecolor("#dce9f2")
        elif col==2:cell.set_facecolor("#d8eee3")
    ax.set_title("原 Gradio callback 重播：文字框與已設定模板分開更新",fontsize=16,pad=12)
    paths["states"]=finish(fig,directory/"prompt-state.png")

    fig, axes = plt.subplots(1,2,figsize=(11.7,5.6),layout="constrained")
    for ax, example in zip(axes, mechanics["voting"]["constructed_aggregate_examples"]):
        matrix=np.array(example["correctness_matrix"][:9])
        ax.imshow(matrix,cmap=ListedColormap(["#f4dfd3","#d2e8da"]),vmin=0,vmax=1,aspect="auto")
        for q in range(9):
            for trial in range(3):
                ax.text(trial,q,"對" if matrix[q,trial] else "錯",ha="center",va="center",fontsize=10)
        ax.set(xticks=range(3),xticklabels=[f"第 {i+1} 輪：{n} 題對" for i,n in enumerate(example["trial_correct"])],
               yticks=range(9),yticklabels=[f"Q{i+1}" for i in range(9)])
        ax.set_title(f"自設票表 {example['label']}：{example['passed_questions']}/30 通過\n最後成績 {example['final_accuracy']:.2%}")
    fig.suptitle("三輪總分相同，答對題目的重疊位置決定最後成績",fontsize=16)
    fig.supxlabel("兩表 Q10–Q30 的三輪皆錯；總共同為 17/90 次正確。圖中兩份票表是明列的自設示例。",fontsize=10)
    paths["aggregate"]=finish(fig,directory/"same-trial-totals.png")
    return paths

if __name__=="__main__":
    import genai2024_hw4_mechanics as m
    folder=m.ROOT/"experiments/output/genai2024-hw4"
    values=[json.loads((folder/name).read_text(encoding="utf-8")) for name in ["mechanics-results.json","model-results.json"]]
    print(json.dumps(make_figures(*values,m.ROOT/"assets/experiments/genai2024-hw4"),ensure_ascii=False,indent=2))
