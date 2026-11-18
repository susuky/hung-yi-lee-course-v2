"""Greedy-prefix examples and the LLMA target-guided replay planner.

The first example uses an explicit finite table of target choices.
The reference example takes a known output Y and reconstructs its decoding
schedule, following LLMA Algorithm 2. It does not run a neural language model.
All timings below are declared arithmetic inputs, not hardware measurements.
"""
from pathlib import Path
import json
import random
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/"experiments/morning_specdecoding2024"
FIGURES=ROOT/"assets/experiments/morning-specdecoding2024"
Y="The museum opens at nine . Tickets cost five dollars . The museum closes at six . Students pay three dollars . <EOS>".split()
REFERENCES=[
    "The museum opens at ten . Tickets cost five dollars . The museum closes at six .".split(),
    "The museum opens at nine . Tickets cost seven dollars . Students pay three dollars .".split(),
    "A cafe opens at nine . Coffee costs three dollars .".split(),
]
plt.rcParams.update({"font.family":"Microsoft JhengHei","font.size":11,
    "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False})

def table_target(prefix):
    rules={
        ():"紅", ("紅",):"黃", ("紅","黃"):"綠",
        ("紅","灰"):"藍", ("灰",):"紫", ("灰","灰"):"黑",
        ("紅","黃","綠"):"<EOS>",
    }
    return rules[tuple(prefix)]

def greedy_round(draft,max_new_tokens=None):
    outputs=[table_target(draft[:i]) for i in range(len(draft)+1)]
    accepted=0
    while accepted<len(draft) and draft[accepted]==outputs[accepted]:
        accepted+=1
    emitted=outputs[:accepted+1]
    if max_new_tokens is not None:emitted=emitted[:max_new_tokens]
    kept_draft=min(accepted,len(emitted))
    rows=[]
    for i,o in enumerate(outputs):
        if i>=len(emitted):action="輸出額度已滿" if max_new_tokens is not None and len(emitted)>=max_new_tokens else "下一輪重算"
        elif i<accepted:action="沿用草稿"
        elif accepted<len(draft):action="目標修正"
        else:action="額外一字"
        rows.append({"input_prefix":["P"]+draft[:i],"draft_token":draft[i] if i<len(draft) else None,
                     "target_choice":o,"action":action})
    return {"draft":draft,"target_outputs":outputs,"accepted_before_limit":accepted,
            "accepted_emitted":kept_draft,"emitted":emitted,
            "new_draft_KV_to_keep":kept_draft,
            "last_emitted_needs_next_input":len(emitted)>kept_draft,"rows":rows}

def candidates(prefix,references,n):
    """Match at least n recent generated tokens; rank by full matching suffix."""
    result=[]
    if len(prefix)<n:return result
    for di,doc in enumerate(references):
        # A usable match must have at least one reference token after it.
        for pos in range(n,len(doc)):
            length=0
            while length<min(len(prefix),pos) and prefix[-1-length]==doc[pos-1-length]:
                length+=1
            if length>=n:
                result.append({"document":di,"next_position":pos,"matched_length":length,
                               "matched_text":doc[pos-length:pos],
                               "following":doc[pos:]})
    return result

def replay(target,references,n=2,k=4,seed=20261112,limit=None):
    """Plan positions from an already-known target, as in LLMA Algorithm 2."""
    rng=random.Random(seed)
    stop=len(target) if limit is None else min(limit,len(target))
    cursor=0
    rows=[]
    while cursor<stop:
        prefix=target[:cursor]
        options=candidates(prefix,references,n)
        chosen=None
        if options:
            best=max(o["matched_length"] for o in options)
            tied=[o for o in options if o["matched_length"]==best]
            chosen=rng.choice(tied)
            draft=chosen["following"][:k]
        else:
            tied=[]
            draft=[]
        accepted=0
        while (accepted<len(draft) and cursor+accepted<len(target)
               and draft[accepted]==target[cursor+accepted]):
            accepted+=1
        take=min(accepted+1,stop-cursor)
        kept=min(accepted,take)
        emitted=target[cursor:cursor+take]
        rows.append({"round":len(rows)+1,"start":cursor,"end":cursor+take,
                     "prefix":prefix,"candidate_matches":len(options),"tied_best_matches":len(tied),
                     "selected":chosen,"draft":draft,"accepted_before_output_limit":accepted,
                     "accepted_emitted":kept,"target_additions":take-kept,
                     "emitted":emitted,"scored_positions":1+len(draft)})
        cursor+=take
    return {"n":n,"k":k,"seed":seed,"target":target,"output_limit":stop,
            "references":references,"rounds":rows,"round_count":len(rows),
            "copy_triggers":sum(bool(r["draft"]) for r in rows),
            "drafted_tokens":sum(len(r["draft"]) for r in rows),
            "accepted_tokens":sum(r["accepted_emitted"] for r in rows),
            "target_additions":sum(r["target_additions"] for r in rows),
            "scored_positions":sum(r["scored_positions"] for r in rows),
            "planned_output":[t for r in rows for t in r["emitted"]],
            "baseline_rounds":stop,"baseline_scored_positions":stop}

def run(n=2,k=4,seed=20261112,references=None,base_ms=30,verify_ms=34,
        draft_ms=2,bookkeeping_ms=1):
    refs=[list(x) for x in (REFERENCES if references is None else references)]
    cases=[]
    for name,d in [("兩個都猜中",["紅","黃"]),("第二個不同",["紅","灰"]),("第一個不同",["灰","灰"])]:
        r=greedy_round(d)
        r["name"]=name
        total=verify_ms+draft_ms+bookkeeping_ms
        r["cost"]={"baseline_ms_per_token":base_ms,"draft_ms":draft_ms,
                   "verify_ms":verify_ms,"bookkeeping_ms":bookkeeping_ms,
                   "block_ms":total,"ms_per_emitted_token":total/len(r["emitted"]),
                   "speed_ratio":base_ms*len(r["emitted"])/total}
        cases.append(r)
    main=replay(Y,refs,n,k,seed)
    scenario_defs=[
        (f"目前參考（{len(refs)} 份）",refs),
        ("完整文字（不含 EOS）",[Y[:-1]]),
        ("沒有共同 token 的參考",[["rain","wind","cloud","snow"]]),
    ]
    scenarios=[{"name":name,"plan":replay(Y,docs,n,k,seed)} for name,docs in scenario_defs]
    sweep=[]
    for match_n in [1,2,3]:
        for copy_k in [1,2,4,8,12]:
            plan=replay(Y,refs,match_n,copy_k,seed)
            sweep.append({"n":match_n,"k":copy_k,"round_count":plan["round_count"],
                          "scored_positions":plan["scored_positions"],
                          "drafted_tokens":plan["drafted_tokens"],
                          "accepted_tokens":plan["accepted_tokens"]})
    return {"parameters":{"n":n,"k":k,"seed":seed,"base_ms":base_ms,"verify_ms":verify_ms,
                          "draft_ms":draft_ms,"bookkeeping_ms":bookkeeping_ms},
            "greedy_cases":cases,"one_token_limit":greedy_round(["紅","黃"],max_new_tokens=1),
            "lookup_example":{"prefix":Y[:7],"n":2,"candidates":candidates(Y[:7],refs,2)},
            "reference_plan":main,"reference_scenarios":scenarios,"sweep":sweep,
            "output_limit_7":replay(Y,refs,n,k,seed,limit=7),
            "paper_table3":[
                {"model":"7B","baseline_seconds":511.2,"llma_seconds":206.0,"reported_speedup":2.48},
                {"model":"13B","baseline_seconds":658.4,"llma_seconds":296.8,"reported_speedup":2.22},
                {"model":"30B","baseline_seconds":2503.2,"llma_seconds":1005.8,"reported_speedup":2.49},
            ],
            "paper_protocol":{"reference":"2304.04487v1 pp5–6","method":"target-guided simulation",
                              "dev_samples_per_scenario":100,"test_samples_per_scenario":100,
                              "timing_runs":3,"batch_size":1,"dtype":"half precision",
                              "7B_13B_hardware":"one 32GB V100","30B_hardware":"four 32GB V100s"}}

def save_results(result,output_dir=OUTPUT):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    p=out/"results.json";p.write_text(json.dumps(result,ensure_ascii=False,indent=2)+chr(10),encoding="utf-8")
    return p

def plot_all(result,figure_dir=FIGURES):
    dest=Path(figure_dir);dest.mkdir(parents=True,exist_ok=True)
    files=[]
    def finish(fig,name):
        p=dest/(name+".png");fig.savefig(p,dpi=150,bbox_inches="tight",facecolor="white")
        plt.close(fig);files.append(p)
    cases=result["greedy_cases"]
    fig,ax=plt.subplots(figsize=(12,5));ax.axis("off")
    data=[]
    for c in cases:
        for row in c["rows"]:
            data.append([c["name"]," ".join(row["input_prefix"]),
                         row["draft_token"] or "—",row["target_choice"],row["action"]])
    tab=ax.table(cellText=data,colLabels=["草稿分支","這一列讀到的條件","草稿候選","目標選擇","本輪處理"],
                 colWidths=[.18,.30,.15,.15,.22],loc="center",cellLoc="center")
    tab.auto_set_font_size(False);tab.set_fontsize(12);tab.scale(1,2)
    for i,row in enumerate(data,1):
        color="#d9ebdf" if row[4]=="沿用草稿" else ("#fff0ce" if row[4] in ["目標修正","額外一字"] else "#edf0f4")
        for col in range(5):tab[i,col].set_facecolor(color)
    ax.set_title("同一個目標規則表：每列在自己的候選前綴下計算",pad=20)
    finish(fig,"conditional-rows")
    fig,ax=plt.subplots(figsize=(10,4.5),layout="constrained")
    vals=[c["cost"]["ms_per_emitted_token"] for c in cases]
    ax.bar(range(3),vals,color=["#529373","#e0ac58","#6e8caa"])
    ax.set_xticks(range(3),[c["name"]+"\n輸出 "+str(len(c["emitted"]))+" 個 token" for c in cases])
    base=result["parameters"]["base_ms"];ax.axhline(base,color="#9e3333",ls="--",label=f"逐字基準 {base:g} ms/token")
    for i,c in enumerate(cases):
        ax.text(i,vals[i]+max(vals)*.03,f"{vals[i]:.2f} ms/token\n{c['cost']['speed_ratio']:.2f}×",ha="center")
    ax.set_ylim(0,max(max(vals),base)*1.35);ax.set_ylabel("指定成本下的平均時間")
    cost=cases[0]["cost"]
    ax.set_title(f"每輪 {cost['draft_ms']:g}＋{cost['verify_ms']:g}＋{cost['bookkeeping_ms']:g}＝{cost['block_ms']:g} ms")
    ax.legend(loc="upper left");finish(fig,"round-costs")
    ex=result["lookup_example"];cand=ex["candidates"]
    fig,ax=plt.subplots(figsize=(10.5,4.4),layout="constrained")
    lengths=[c["matched_length"] for c in cand]
    ax.bar(range(len(cand)),lengths,color=["#4a8d73" if x==max(lengths,default=0) else "#91a9bd" for x in lengths])
    ax.set_xticks(range(len(cand)),[f"文件 {c['document']}\n後文從索引 {c['next_position']} 開始" for c in cand],fontsize=10)
    for i,length in enumerate(lengths):ax.text(i,length+.1,str(length),ha="center")
    ax.set_ylim(0,max(lengths,default=1)+2);ax.set_ylabel("與已輸出尾端相同的 token 數")
    ax.set_title("查找尾端："+ " ".join(ex["prefix"])+"\n先滿足 n＝2，再比較完整相同尾段")
    finish(fig,"suffix-matches")
    plan=result["reference_plan"];rounds=plan["rounds"];target=plan["planned_output"]
    fig,ax=plt.subplots(figsize=(14,max(4.8,.62*len(rounds)+1.8)),layout="constrained")
    for ri,row in enumerate(rounds):
        for pos in range(len(target)):
            ax.add_patch(Rectangle((pos,ri),.95,.75,facecolor="#f0f2f5",edgecolor="white"))
        for offset,tok in enumerate(row["emitted"]):
            pos=row["start"]+offset
            color="#71ab8d" if offset<row["accepted_emitted"] else "#e5b75d"
            ax.add_patch(Rectangle((pos,ri),.95,.75,facecolor=color,edgecolor="white"))
        ax.text(-.3,ri+.37,f"第 {ri+1} 輪：{row['accepted_emitted']}＋{row['target_additions']}",ha="right",va="center")
    ax.set_xlim(-.3,len(target));ax.set_ylim(len(rounds),-.4)
    ax.set_xticks(np.arange(len(target))+.48,target,rotation=55,ha="right",fontsize=10)
    ax.set_yticks([]);ax.set_xlabel("這個規劃器已知的目標輸出 Y")
    ax.set_title(f"參考複製排程：n＝{plan['n']}，k＝{plan['k']}，{len(target)} tokens 分成 {len(rounds)} 輪")
    ax.legend(handles=[Patch(color="#71ab8d",label="沿用複製片段"),Patch(color="#e5b75d",label="目標新增一字")],
              loc="upper right",bbox_to_anchor=(1,1.2),ncol=2)
    finish(fig,"reference-trace")
    ns=[1,2,3];ks=[1,2,4,8,12]
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
    for ax,key,title in zip(axes,["round_count","scored_positions"],["相依驗證輪數","按 1＋草稿長度計的總位置數"]):
        matrix=np.array([[next(x[key] for x in result["sweep"] if x["n"]==n and x["k"]==k) for k in ks] for n in ns])
        ax.imshow(matrix,cmap="YlGnBu",aspect="auto")
        ax.set_xticks(range(len(ks)),ks);ax.set_yticks(range(len(ns)),ns)
        ax.set_xlabel("複製長度 k");ax.set_ylabel("最低匹配長度 n");ax.set_title(title)
        midpoint=(matrix.max()+matrix.min())/2
        for i in range(len(ns)):
            for z in range(len(ks)):ax.text(z,i,str(matrix[i,z]),ha="center",va="center",color="white" if matrix[i,z]>midpoint else "#132333")
    finish(fig,"copy-length-grid")
    scenarios=result["reference_scenarios"];fig,axes=plt.subplots(1,2,figsize=(11.5,4.4),layout="constrained")
    names=[s["name"].replace("（", "\n（").replace("沒有共同 token 的參考", "沒有共同 token") for s in scenarios]
    for ax,key,title in zip(axes,["round_count","scored_positions"],["驗證輪數","計分位置總數"]):
        vals=[s["plan"][key] for s in scenarios]
        ax.bar(range(3),vals,color=["#6e8caa","#529373","#e0ac58"])
        ax.set_xticks(range(3),names,fontsize=10);ax.set_ylim(0,max(vals)*1.3)
        for i,v in enumerate(vals):ax.text(i,v+.3,str(v),ha="center")
        ax.axhline(plan["baseline_rounds"],ls="--",color="#9e3333",label="逐字基準")
        ax.set_title(title);ax.legend(loc="upper left")
    fig.suptitle(f"同一份 {len(Y)}-token 已知輸出，改變可複製的參考")
    finish(fig,"reference-scenarios")
    return files

if __name__=="__main__":
    r=run();p=save_results(r);fs=plot_all(r)
    print(json.dumps({"results":p.as_posix(),"figures":[f.as_posix() for f in fs],
        "rounds":r["reference_plan"]["round_count"],"scored_positions":r["reference_plan"]["scored_positions"],
        "target_tokens":len(Y)},ensure_ascii=False))
