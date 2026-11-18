"""Figures read the active run's data and settings."""
from pathlib import Path
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
plt.rcParams.update({"font.family":"Microsoft JhengHei","axes.unicode_minus":False,
 "font.size":11,"axes.spines.top":False,"axes.spines.right":False})
BLUE="#346c91";RED="#b64b42";GREEN="#387c65";ORANGE="#c58532";GRAY="#87919b"
FIGURES=["01-token-boundary","02-action-scores","03-stop-rules","04-plan-trace",
 "05-paper-metrics","06-story-candidates","07-re3-calls","08-dependency-time",
 "09-resource-results","10-terminal-state"]
def save(fig,directory,name):
    p=Path(directory)/(name+".png");p.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(p,dpi=140,bbox_inches="tight");plt.close(fig);return p
def wrap(s,width=33):return "\n".join(textwrap.wrap(s,width=width,break_long_words=False))
def token_boundary(m,r,out):
    d=m["token_index"];rows=d["rows"];fig,ax=plt.subplots(1,2,figsize=(12,5),gridspec_kw={"width_ratios":[1.25,1]})
    ax[0].axis("off")
    cell=[[x["action"],x["newline_char_index"],x["prefix_token_count"],x["original_tokens_kept"]] for x in rows]
    table=ax[0].table(cellText=cell,colLabels=["動作","換行字元索引","正確 token 數","原式保留數"],loc="center",cellLoc="center",colWidths=[.38,.22,.2,.2])
    table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,2.5)
    ax[0].set_title("實際 Qwen tokenizer 的切分")
    x=np.arange(len(rows));w=.34
    for dx,key,label,color in [(-w/2,"original_score","用字元索引切 token",RED),(w/2,"fixed_score","依 token 邊界",BLUE)]:
        vals=[v[key] for v in rows];bars=ax[1].bar(x+dx,vals,w,label=label,color=color)
        ax[1].bar_label(bars,fmt="%.3f",padding=4)
    ax[1].set_xticks(x,[v["action"] for v in rows]);ax[1].set_ylabel("cosine + β × 平均 log p")
    values=[v[k] for v in rows for k in ["original_score","fixed_score"]]
    ax[1].set_ylim(min(0,min(values))-.15,max(values)+.22)
    ax[1].legend(loc="upper right",fontsize=9)
    fig.suptitle(f'同一批測試分數，β={d["beta"]}：{d["original_choice"]} → {d["fixed_choice"]}',fontsize=14)
    fig.text(.5,.03,"log p 與 cosine 為指定的反例輸入；token 邊界由實際 tokenizer 計算。",ha="center",fontsize=10)
    fig.tight_layout(rect=[0,.09,1,.92]);return save(fig,out,FIGURES[0])
def action_scores(m,r,out):
    d=m["score"];v=np.array(d["scores"]);v2=np.array(d["scores_after_repeat"])
    fig,axs=plt.subplots(1,2,figsize=(11.5,5))
    lo=min(v.min(),v2.min());hi=max(v.max(),v2.max())
    for ax,a,title,key in [(axs[0],v,"原始合成分數","best_pair"),(axs[1],v2,"上一步已開冰箱：重複動作扣分","repeat_best_pair")]:
        im=ax.imshow(a,cmap="RdYlGn",vmin=lo,vmax=hi)
        ax.set_xticks(range(3),["open\nfridge","walk to\nkitchen","grab\nmilk"])
        ax.set_yticks(range(3),["提案 A","提案 B","提案 C"])
        for i in range(3):
            for j in range(3):ax.text(j,i,f"{0.0 if abs(a[i,j])<.0005 else a[i,j]:.3f}",ha="center",va="center",color="black")
        i,j=d[key];ax.scatter([j],[i],s=1100,facecolors="none",edgecolors="black",linewidths=2)
        ax.set_title(title,fontsize=12);ax.set_xlabel("允許動作")
    fig.suptitle(f'同時比較提案與動作；β={d["beta"]}，重複懲罰={d["repeat_penalty"]}',fontsize=14)
    fig.tight_layout(rect=[0,0,1,.91]);return save(fig,out,FIGURES[1])
def stop_rules(m,r,out):
    fig,axs=plt.subplots(1,2,figsize=(11,5))
    for ax,d in zip(axs,m["stops"]):
        order=np.argsort(d["log_probs"])[::-1]
        vals=np.array(d["log_probs"])[order]
        labels=[("空白" if not d["samples"][i] else d["samples"][i]) for i in order]
        ax.barh(range(len(vals)),vals,color=[GRAY if not d["samples"][i] else BLUE for i in order])
        ax.set_yticks(range(len(vals)),labels);ax.invert_yaxis();ax.axhspan(-.5,1.5,color=ORANGE,alpha=.14)
        for i,v in enumerate(vals):ax.text(v-.05,i,f"{v:.1f}",ha="right",va="center")
        ax.set_xlim(min(vals)-.8,.2);ax.set_xlabel("指定平均 log p；上方兩列是分數前半")
        ax.set_title(f'空白 {d["empty_fraction"]:.0%}\n論文：{"停下" if d["paper_stop"] else "繼續"}；Notebook：{"停下" if d["notebook_stop"] else "繼續"}')
    fig.suptitle("相同四個提案，兩種停止規則給出不同決定",fontsize=14)
    fig.tight_layout(rect=[0,0,1,.9]);return save(fig,out,FIGURES[2])
def plan_trace(m,r,out):
    d=r["planner"];steps=d["steps"];n=len(steps)
    fig,ax=plt.subplots(figsize=(12,max(4,n*.65+1.7)));ax.axis("off")
    executed={x["step"]:x for x in d["mapped_execution"]["trace"]}
    cells=[];colors=[]
    for x in steps:
        status="未加入計畫" if not x.get("appended") else "未執行"
        if x["step"] in executed:
            event=executed[x["step"]];status="已執行" if event["executed"] else event["reason"]
        cells.append([x["step"],wrap(x["selected_phrase"],28),x["selected_action"],
          "—" if x["best_score"] is None else f'{x["best_score"]:.3f}',wrap(status,24)])
        color="#e4f0e9" if status=="已執行" else "#f7e6e2" if x["step"] in executed else "#eef0f2"
        colors.append([color]*5)
    table=ax.table(cellText=cells,colLabels=["步驟","所選原提案","對應後動作","分數","執行狀態"],cellColours=colors,loc="center",cellLoc="left",colWidths=[.06,.31,.23,.08,.32])
    table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,2.8)
    fig.suptitle(f'真實 Qwen 候選 → MiniLM 對應；β={r["settings"]["beta"]}',fontsize=14)
    fig.text(.5,.035,f'規劃停止原因：{d["stop_reason"]}；合法字串={d["mapped_execution"]["parseable"]}，可執行={d["mapped_execution"]["executable"]}，拿到牛奶且關門={d["mapped_execution"]["goal"]}',ha="center",fontsize=10)
    fig.tight_layout(rect=[0,.1,1,.9]);return save(fig,out,FIGURES[3])
def paper_metrics(m,r,out):
    d=m["paper_numbers"]["planners"];fig,axs=plt.subplots(1,2,figsize=(12,5))
    colors=[RED,GREEN,ORANGE,BLUE,GRAY]
    offsets=[(4,4),(-9,9),(-3,-10),(0,-11),(-28,7)]
    for name,x,y,c,off in zip(d["models"],d["executability"],d["correctness"],colors,offsets):
        axs[0].scatter([x],[y],s=80,color=c)
        axs[0].annotate(name,(x,y),xytext=off,textcoords="offset points",fontsize=9)
    axs[0].set(xlim=(0,108),ylim=(0,100),xlabel="可執行 (%)",ylabel="人類判為正確 (%)",title="Table 1 的兩個評估面向")
    axs[0].grid(alpha=.2)
    bars=axs[1].barh(d["models"],d["joint"],color=colors)
    axs[1].bar_label(bars,fmt="%.2f%%",padding=4)
    axs[1].set_xlim(0,80);axs[1].invert_yaxis();axs[1].set_xlabel("同時通過 (%)")
    axs[1].set_title("Figure 4：可執行且至少 7/10 人判對")
    fig.suptitle("原論文結果：改寫動作後的收益與代價",fontsize=14)
    fig.tight_layout(rect=[0,0,1,.92]);return save(fig,out,FIGURES[4])
def story_candidates(m,r,out):
    d=r["story"];rows=d["candidates"];fig,ax=plt.subplots(figsize=(10,4.8))
    x=np.arange(len(rows));w=.23
    for i,key,label,color in [(0,"outline_similarity","接下來綱要",BLUE),(1,"previous_similarity","上一段文字",ORANGE),(2,"mean_similarity","兩項平均",GREEN)]:
        bars=ax.bar(x+(i-1)*w,[v[key] for v in rows],w,label=label,color=color)
        ax.bar_label(bars,fmt="%.3f",padding=3,fontsize=9)
    ax.set_xticks(x,[f"候選 {i+1}"+("（選中）" if i==d["chosen_index"] else "") for i in range(len(rows))])
    values=[v[k] for v in rows for k in ["outline_similarity","previous_similarity","mean_similarity"]]
    ax.set_ylim(min(0,min(values))-.06,max(values)+.18);ax.set_ylabel("實際 MiniLM cosine")
    ax.legend(loc="upper right",fontsize=9);ax.set_title(f'Qwen 生成三段，再按兩個上下文分數排序；Liza 年齡={r["settings"]["story_age"]}',fontsize=13)
    fig.tight_layout();return save(fig,out,FIGURES[5])
def re3_calls(m,r,out):
    d=m["paper_numbers"]["re3"];fig,ax=plt.subplots(figsize=(10,4.7))
    bars=ax.barh(d["call_names"],d["calls"],color=[BLUE,GREEN,ORANGE,GRAY]);ax.invert_yaxis()
    ax.bar_label(bars,fmt="%.1f",padding=5);ax.set_xlim(0,max(d["calls"])*1.18)
    ax.set_xlabel("每篇故事平均 API 呼叫次數")
    ax.set_title(f'Re3 Table 12：四種模型合計 {d["total_calls"]:.1f} 次',fontsize=14)
    fig.tight_layout();return save(fig,out,FIGURES[6])
def dependency_time(m,r,out):
    d=m["dag"];fig,ax=plt.subplots(figsize=(11,5))
    palette=[BLUE,BLUE,ORANGE,GREEN,GREEN,GRAY]
    for i,t in enumerate(d["tasks"]):
        ax.barh(i,t["duration"],left=t["start"],color=palette[i],height=.6)
        ax.text(t["start"]+t["duration"]/2,i,f'{t["start"]}–{t["finish"]}',ha="center",va="center",color="white")
    ax.set_yticks(range(len(d["tasks"])),[f'T{t["id"]} {t["name"]}  ← {t["dep"] or "輸入"}' for t in d["tasks"]])
    ax.invert_yaxis();ax.set_xlim(0,d["parallel"]+1);ax.set_xlabel("給定耗時單位（可同時啟動所有已備妥的任務）")
    ax.grid(axis="x",alpha=.2);ax.set_title(f'序列總長 {d["serial"]}；相依圖最早完成 {d["parallel"]}',fontsize=14)
    fig.tight_layout();return save(fig,out,FIGURES[7])
def resource_results(m,r,out):
    d=r["dag"];a=np.array(d["input_array"]);result=d["results"]
    components=result.get(1,result.get("1"));colors=result.get(2,result.get("2"))
    labels=np.zeros_like(a)
    for k,pixels in enumerate(components["components"],start=1):
        for y,x in pixels:labels[y,x]=k
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    axs[0].imshow(a,cmap=ListedColormap(["#f1f2f3",RED,BLUE]),vmin=0,vmax=2)
    axs[0].set_title("實際輸入陣列"+("（加上連接段）" if d["bridge"] else ""))
    axs[1].imshow(labels,cmap="tab10",vmin=0,vmax=9);axs[1].set_title(f'四鄰接連通區：{components["objects"]} 個')
    for k,pixels in enumerate(components["components"],start=1):
        center=np.mean(pixels,axis=0);axs[1].text(center[1],center[0],str(k),ha="center",va="center",fontsize=15,color="white",weight="bold")
    bars=axs[2].bar(["紅","藍"],[colors["red_pixels"],colors["blue_pixels"]],color=[RED,BLUE])
    axs[2].bar_label(bars,padding=4);axs[2].set_ylim(0,max(colors["red_pixels"],colors["blue_pixels"])*1.3)
    axs[2].set_title("像素數");axs[2].set_ylabel("像素")
    for ax in axs[:2]:ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle("每一項結果都沿相依資源讀取",fontsize=14)
    fig.tight_layout(rect=[0,0,1,.9]);return save(fig,out,FIGURES[8])
def terminal_state(m,r,out):
    fixed=m["terminal"];actual=r["rci"]
    n=max(len(actual["trace"]),4)
    fig,axs=plt.subplots(1,2,figsize=(13,max(4.8,n*.55+2)))
    for ax in axs:ax.axis("off")
    left=[[x["action"],x["after"]["buffer"] or "（空）",
        "已移除" if fixed["target"] not in x["after"]["files"] else "仍存在"] for x in fixed["trace"]]
    t=axs[0].table(cellText=left,colLabels=["參照動作","輸入欄","目標檔"],loc="center",cellLoc="left",colWidths=[.46,.32,.22])
    t.auto_set_font_size(False);t.set_fontsize(10);t.scale(1,2.7)
    axs[0].set_title("輸入文字後，按 Enter 才執行")
    right=[]
    for x in actual["trace"]:
        event=x.get("event",{})
        status="格式錯誤" if not x["format_valid"] else event.get("error") or event.get("after",{}).get("output","")
        right.append([x["step"],wrap(x["action"],25),wrap(status,30)])
    t=axs[1].table(cellText=right,colLabels=["步驟","Qwen 實際動作","環境回傳"],loc="center",cellLoc="left",colWidths=[.1,.45,.45])
    t.auto_set_font_size(False);t.set_fontsize(9);t.scale(1,2.7)
    axs[1].set_title(f'實跑目標 {r["settings"]["extension"]}；完成={actual["goal"]}')
    fig.suptitle("HTML 狀態、動作字串與執行結果",fontsize=14)
    fig.tight_layout(rect=[0,0,1,.92]);return save(fig,out,FIGURES[9])
FUNCTIONS=[token_boundary,action_scores,stop_rules,plan_trace,paper_metrics,
 story_candidates,re3_calls,dependency_time,resource_results,terminal_state]
def plot_all(mechanics,result,out):
    return [fn(mechanics,result,out) for fn in FUNCTIONS]
