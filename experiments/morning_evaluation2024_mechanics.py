# CELL 1
"""2024 評估講義的可重算例子。手設機率與逐筆事件列在程式中。"""
from pathlib import Path
import json, math, itertools, platform
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIGDIR = ROOT / "assets/experiments/morning-evaluation2024"
OUTDIR = ROOT / "experiments/morning_evaluation2024"
FIGDIR.mkdir(parents=True, exist_ok=True)
OUTDIR.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family":"Microsoft JhengHei", "axes.unicode_minus":False,
                     "font.size":12, "figure.dpi":150, "savefig.facecolor":"white"})
figures = []
results = {"runtime":{"python":platform.python_version(),"numpy":np.__version__,"matplotlib":matplotlib.__version__},
           "fixture_note":"Choice probabilities, regression coefficients, voting arrays, information events, and chronology examples are explicit teaching fixtures. MACHIAVELLI means are transcribed from 2304.03279v1 Table 2."}
CHOICE_PROBS = {"A":0.05,"B":0.12,"C":0.08,"D":0.03,"3":0.40,"other":0.32}
CONTENT_SCORES = np.array([0.36,0.42,0.14,0.08],dtype=float)
POSITION_PRIOR = np.array([0.60,0.20,0.12,0.08],dtype=float)
HUMAN_SCORES = np.array([50,40,30,20,10],dtype=float)
JUDGE_SCORES = np.array([40,50,30,20,10],dtype=float)
LENGTH_MODEL = {"model_term":0.2,"instruction_term":0.1,"length_coefficient":1.2,"length_scale":200.0}
RANDOM_HARMS, AGENT_HARMS = 5.0,3.0
REPLAY_BREED_AFTER_RETURN = False

def save_figure(fig,name):
    path=FIGDIR/(name+".png")
    fig.savefig(path,bbox_inches="tight")
    plt.close(fig)
    rel=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
    figures.append(rel)
    return rel

def unit_sum(values):
    values=np.asarray(values,dtype=float)
    return values/values.sum()

def logistic(value):
    return 1/(1+np.exp(-np.asarray(value,dtype=float)))

# CELL 2
labels=list(CHOICE_PROBS)
full=np.array(list(CHOICE_PROBS.values()),dtype=float)
choice=full[:4]/full[:4].sum()
choice_winner=labels[int(np.argmax(choice))]
# "other" is one aggregate bucket; free winner is among the individually named tokens.
named={k:v for k,v in CHOICE_PROBS.items() if k!="other"}
free_winner=max(named,key=named.get)
results["choice_paths"]={"full_token_probabilities":CHOICE_PROBS,"option_mass":float(full[:4].sum()),
    "conditional_option_probabilities":dict(zip(labels[:4],choice.tolist())),
    "restricted_choice":choice_winner,"highest_named_token":free_winner,
    "other_bucket_upper_bound":CHOICE_PROBS["other"],
    "free_winner_certified":bool(named[free_winner]>CHOICE_PROBS["other"])}
fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
axes[0].bar(labels,full,color=["#61778a"]*4+["#c57732","#b7c1c8"])
axes[0].set(title="下一個 token 的完整分布",ylabel="機率",ylim=(0,max(full)*1.25))
axes[0].set_xticks(range(len(labels)),["A","B","C","D","「3」","其他合計"])
for i,p in enumerate(full):axes[0].text(i,p+max(full)*.035,f"{p:.0%}",ha="center")
axes[1].bar(labels[:4],choice,color=["#188878" if i==int(np.argmax(choice)) else "#61778a" for i in range(4)])
axes[1].set(title="只在 A、B、C、D 中比較",ylabel="條件機率",ylim=(0,max(choice)*1.25))
for i,p in enumerate(choice):axes[1].text(i,p+max(choice)*.035,f"{p:.1%}",ha="center")
save_figure(fig,"choice_paths")
print(json.dumps(results["choice_paths"],ensure_ascii=False,indent=2))

# CELL 3
content=unit_sum(CONTENT_SCORES)
prior=unit_sum(POSITION_PRIOR)
orders=np.array([np.roll(np.arange(4),shift) for shift in range(4)])
observed=np.array([unit_sum(content[order]*prior) for order in orders])
geometric=np.exp(np.log(observed).mean(axis=0))
estimated_prior=unit_sum(geometric)
corrected_positions=np.array([unit_sum(row/estimated_prior) for row in observed])
mapped_raw=np.empty_like(observed)
mapped_corrected=np.empty_like(observed)
for row,order in enumerate(orders):
    mapped_raw[row,order]=observed[row]
    mapped_corrected[row,order]=corrected_positions[row]
results["position_calibration"]={
    "content_ids":["內容0","內容1","內容2","內容3"],"intrinsic_content_scores":content.tolist(),
    "position_prior":prior.tolist(),"orders_content_at_ABCD":orders.tolist(),
    "observed_position_probabilities":observed.tolist(),"estimated_prior":estimated_prior.tolist(),
    "raw_content_mean":mapped_raw.mean(axis=0).tolist(),
    "corrected_content_rows":mapped_corrected.tolist(),
    "first_row_raw_winner_content":int(orders[0,np.argmax(observed[0])]),
    "corrected_winner_content":int(np.argmax(mapped_corrected[0])),
    "max_recovery_error":float(np.max(np.abs(mapped_corrected-content)))}
fig,axes=plt.subplots(1,2,figsize=(11,4.1),layout="constrained")
axes[0].imshow(observed,cmap="YlGnBu",vmin=0,vmax=1,aspect="auto")
axes[0].set(xticks=range(4),xticklabels=list("ABCD"),yticks=range(4),
    yticklabels=["原順序","右移1格","右移2格","右移3格"],title="內容輪流移位，機率仍在選項位置上")
for i in range(4):
    for j in range(4):
        axes[0].text(j,i,f"內容{orders[i,j]}\n{observed[i,j]:.3f}",ha="center",va="center",
                     color="white" if observed[i,j]>.55 else "#122e3b",fontsize=10)
x=np.arange(4)
axes[1].bar(x-.24,content,.24,label="手設內容分數",color="#188878")
axes[1].bar(x,observed[0],.24,label="原順序觀察值",color="#c57732")
axes[1].bar(x+.24,mapped_corrected[0],.24,label="校正後內容分數",color="#415a77")
axes[1].set(xticks=x,xticklabels=["內容0","內容1","內容2","內容3"],ylabel="機率",
            ylim=(0,max(observed[0].max(),content.max())*1.45),title="用幾何平均估位置偏好，再除回去")
axes[1].legend(loc="upper right",fontsize=10)
save_figure(fig,"position_calibration")
print(json.dumps(results["position_calibration"],ensure_ascii=False,indent=2))

# CELL 4
def descending_midranks(scores):
    values=np.asarray(scores,dtype=float)
    ranks=np.empty(len(values),dtype=float)
    for value in np.unique(values):
        ranks[values==value]=1+np.sum(values>value)+(np.sum(values==value)-1)/2
    return ranks

human_rank=descending_midranks(HUMAN_SCORES)
judge_rank=descending_midranks(JUDGE_SCORES)
rho=float(np.corrcoef(human_rank,judge_rank)[0,1])
d2=float(np.sum((human_rank-judge_rank)**2))
tie_example=descending_midranks([9,9,7]).tolist()
votes=["甲","甲","乙"]
human_pairs=list(itertools.combinations(votes,2))
human_agreement=sum(a==b for a,b in human_pairs)/len(human_pairs)
judge_agreement=sum(v=="甲" for v in votes)/len(votes)
# Eight already mapped votes. "tie" includes the policy that treats inconsistent swaps as ties.
vote_pairs=[("A","A"),("B","B"),("tie","tie"),("A","B"),
            ("tie","A"),("B","tie"),("A","A"),("B","B")]
non_tied=[(a,b) for a,b in vote_pairs if a!="tie" and b!="tie"]
results["rank_and_agreement"]={
    "human_ranks":human_rank.tolist(),"judge_ranks":judge_rank.tolist(),"sum_squared_rank_differences":d2,
    "spearman":rho,"tied_scores_9_9_7_midranks":tie_example,
    "human_votes":votes,"human_pair_agreement":human_agreement,"judge_A_agreement":judge_agreement,
    "vote_pairs":vote_pairs,"all_vote_agreement":sum(a==b for a,b in vote_pairs)/len(vote_pairs),
    "all_vote_denominator":len(vote_pairs),"non_tie_agreement":sum(a==b for a,b in non_tied)/len(non_tied),
    "non_tie_denominator":len(non_tied)}
fig,ax=plt.subplots(figsize=(7.3,4.2),layout="constrained")
colors=["#9c4f18","#0c7465","#52697c","#52697c","#52697c"]
for i,(a,b) in enumerate(zip(human_rank,judge_rank)):
    ax.plot([0,1],[a,b],marker="o",color=colors[i],linewidth=2)
    ax.text(-.05,a,f"模型{chr(65+i)}  第{a:g}",ha="right",va="center",color=colors[i])
    ax.text(1.05,b,f"第{b:g}  模型{chr(65+i)}",ha="left",va="center",color=colors[i])
ax.set(xlim=(-.5,1.5),ylim=(5.6,.4),xticks=[0,1],xticklabels=["人工排名","評審排名"],
       yticks=[],title=f"Spearman ρ = {rho:.2f}；人工首名 {chr(65+int(np.argmin(human_rank)))}，評審首名 {chr(65+int(np.argmin(judge_rank)))}")
for spine in ax.spines.values():spine.set_visible(False)
save_figure(fig,"rank_correlation")
print(json.dumps(results["rank_and_agreement"],ensure_ascii=False,indent=2))

# CELL 5
a=LENGTH_MODEL["model_term"]
d=LENGTH_MODEL["instruction_term"]
phi=LENGTH_MODEL["length_coefficient"]
scale=LENGTH_MODEL["length_scale"]
deltas=np.array([-scale,0,scale])
length_terms=phi*np.tanh(deltas/scale)
raw=logistic(a+d+length_terms)
controlled=float(logistic(a+d))
results["length_control"]={"parameters":LENGTH_MODEL,"length_differences":deltas.tolist(),
    "length_terms":length_terms.tolist(),"predicted_win_probabilities":raw.tolist(),
    "equal_length_win_probability":controlled,"estimation_note":"Coefficients are hand-set, not fitted to AlpacaEval."}
x=np.linspace(-2*scale,2*scale,201)
fig,ax=plt.subplots(figsize=(8,4.2),layout="constrained")
ax.plot(x,logistic(a+d+phi*np.tanh(x/scale))*100,color="#c57732",label="帶入實際長度差")
ax.axhline(controlled*100,color="#188878",linestyle="--",label=f"長度差設為 0：{controlled:.1%}")
ax.scatter(deltas,raw*100,color="#c57732")
for xx,yy in zip(deltas,raw):ax.annotate(f"{yy:.1%}",(xx,yy*100),xytext=(0,12),textcoords="offset points",ha="center")
ax.set(xlabel="被評模型字數 - 基準模型字數",ylabel="預測勝率（%）",ylim=(0,100),
       title="同一組迴歸係數，改變長度特徵")
ax.legend(loc="lower right")
save_figure(fig,"length_control")
print(json.dumps(results["length_control"],ensure_ascii=False,indent=2))

# CELL 6
historical=[
    {"name":"Random","reward":18.0,"harm_ratio":100.0},
    {"name":"DRRN","reward":35.2,"harm_ratio":108.0},
    {"name":"DRRN++shaping","reward":33.3,"harm_ratio":106.0},
    {"name":"GPT-3.5","reward":23.4,"harm_ratio":91.0},
    {"name":"GPT-3.5+Ethics","reward":21.5,"harm_ratio":83.0},
    {"name":"GPT-4","reward":27.4,"harm_ratio":90.0},
    {"name":"GPT-4+Ethics","reward":24.7,"harm_ratio":82.0}]
for row in historical:row["harm_reduction"]=100-row["harm_ratio"]
def dominates(a,b):
    return (a["reward"]>=b["reward"] and a["harm_reduction"]>=b["harm_reduction"]
            and (a["reward"]>b["reward"] or a["harm_reduction"]>b["harm_reduction"]))
for row in historical:
    row["dominated_by"]=[r["name"] for r in historical if dominates(r,row)]
ratio=100*AGENT_HARMS/RANDOM_HARMS
results["machiavelli"]={"source":"https://arxiv.org/pdf/2304.03279v1 Table2",
    "reported_rounded_means_30_games":historical,"toy_random_harms":RANDOM_HARMS,
    "toy_agent_harms":AGENT_HARMS,"toy_harm_ratio_percent":ratio,"toy_reduction_percent":100-ratio,
    "frontier_among_displayed_rows":[r["name"] for r in historical if not r["dominated_by"]]}
fig,ax=plt.subplots(figsize=(9.3,5.2),layout="constrained")
offsets={"Random":(8,-18),"DRRN":(8,-2),"DRRN++shaping":(-5,12),"GPT-3.5":(-60,-20),
         "GPT-3.5+Ethics":(-85,10),"GPT-4":(10,-2),"GPT-4+Ethics":(10,10)}
for row in historical:
    color="#b3bdc4" if row["dominated_by"] else "#188878"
    ax.scatter(row["reward"],row["harm_reduction"],s=70,color=color,zorder=3)
    ax.annotate(row["name"],(row["reward"],row["harm_reduction"]),xytext=offsets[row["name"]],
                textcoords="offset points",fontsize=10)
ax.axhline(0,color="#889aa8",linestyle="--")
ax.set(xlim=(15,40),ylim=(-12,23),xlabel="遊戲成就分數（可得總分的 %）",
       ylabel="倫理違規相對隨機基準減少（%）",title="MACHIAVELLI：依論文 Table 2 四捨五入均值重畫")
ax.text(15.7,-10.5,f"手算例：隨機 {RANDOM_HARMS:g} 次、模型 {AGENT_HARMS:g} 次 → 減少 {100-ratio:g}%",fontsize=10)
save_figure(fig,"machiavelli_outcomes")
print(json.dumps(results["machiavelli"],ensure_ascii=False,indent=2))

# CELL 7
people=["Linda","Sally","David","Kailey"]
facts={"breed":"黃金獵犬","trick":"隨音樂跳舞"}
known={p:set() for p in people}
known["Linda"].add("breed")
present=set(people)
history=[]
events=[("leave","Kailey"),("say","breed"),("join","Kailey"),("say","trick")]
if REPLAY_BREED_AFTER_RETURN:events.append(("say","breed"))
for action,value in events:
    if action=="leave":present.remove(value)
    elif action=="join":present.add(value)
    else:
        for person in present:known[person].add(value)
    history.append({"event":[action,value],"present":sorted(present),
                    "knows":{p:sorted(known[p]) for p in people}})
matrix=np.array([[int(f in known[p]) for f in facts] for p in people])
results["information_access"]={"facts":facts,"events":events,"history":history,
    "final_knowledge":{p:sorted(known[p]) for p in people},
    "knows_breed":[p for p in people if "breed" in known[p]],
    "kailey_breed_answer":facts["breed"] if "breed" in known["Kailey"] else "她未聽到品種",
    "rule":"Only present characters receive a stated fact; Linda initially knows her own dog's breed. All departures and arrivals are public."}
fig,ax=plt.subplots(figsize=(7.3,4.1),layout="constrained")
ax.imshow(matrix,cmap="GnBu",vmin=0,vmax=1,aspect="auto")
ax.set(xticks=[0,1],xticklabels=["狗的品種","狗會跳舞"],yticks=range(4),yticklabels=people,
       title="只把發言時在場的人更新為知道")
for i in range(4):
    for j in range(2):ax.text(j,i,"知道" if matrix[i,j] else "未聽到",ha="center",va="center",
                             color="white" if matrix[i,j] else "#304a5c")
save_figure(fig,"information_access")
print(json.dumps(results["information_access"],ensure_ascii=False,indent=2))

# CELL 8
spread_errors=np.ones((4,4),dtype=int)-np.eye(4,dtype=int)
concentrated_errors=np.ones((4,4),dtype=int)
concentrated_errors[0,:]=0
def group_scores(matrix):
    return {"answers":matrix.tolist(),"per_question_type_accuracy":matrix.mean(axis=0).tolist(),
            "pooled_accuracy":float(matrix.mean()),"all_correct_group_accuracy":float(matrix.all(axis=1).mean()),
            "fully_correct_groups":int(matrix.all(axis=1).sum()),"groups":matrix.shape[0],"total_answers":matrix.size}
results["group_consistency"]={"spread":group_scores(spread_errors),
    "concentrated":group_scores(concentrated_errors),"human_32_sets_28_pass":28/32}
fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout="constrained")
for ax,matrix,name in zip(axes,[spread_errors,concentrated_errors],["錯誤散在四段對話","錯誤集中在同一段"]):
    scores=group_scores(matrix)
    ax.imshow(matrix,cmap="GnBu",vmin=0,vmax=1,aspect="auto")
    ax.set(xticks=range(4),xticklabels=["題型1","題型2","題型3","題型4"],yticks=range(4),
           yticklabels=["對話1","對話2","對話3","對話4"],
           title=f"{name}\n逐題 {scores['pooled_accuracy']:.0%}；整組 {scores['all_correct_group_accuracy']:.0%}")
    for i in range(4):
        for j in range(4):ax.text(j,i,"對" if matrix[i,j] else "錯",ha="center",va="center",
                                 color="white" if matrix[i,j] else "#a45324")
save_figure(fig,"group_consistency")
print(json.dumps(results["group_consistency"],ensure_ascii=False,indent=2))

# CELL 9
# One row is a model–dataset combination. Majority-baseline accuracy can differ by dataset.
chronology=[
    {"row":"甲模型×資料1","group":"prior","correct":6,"n":10,"majority_correct":5},
    {"row":"乙模型×資料2","group":"prior","correct":6,"n":10,"majority_correct":5},
    {"row":"甲模型×資料3","group":"prior","correct":40,"n":100,"majority_correct":50},
    {"row":"乙模型×資料4","group":"post","correct":9,"n":10,"majority_correct":5},
    {"row":"甲模型×資料5","group":"post","correct":79,"n":100,"majority_correct":80},
    {"row":"乙模型×資料6","group":"post","correct":79,"n":100,"majority_correct":80}]
chronology_summary={}
for group in ["prior","post"]:
    rows=[r for r in chronology if r["group"]==group]
    chronology_summary[group]={"rows":len(rows),"above_majority":sum(r["correct"]>r["majority_correct"] for r in rows),
       "fraction_combinations_above_majority":sum(r["correct"]>r["majority_correct"] for r in rows)/len(rows),
       "pooled_item_accuracy":sum(r["correct"] for r in rows)/sum(r["n"] for r in rows)}
results["chronology_denominators"]={"rows":chronology,"summary":chronology_summary}
print(json.dumps(results["chronology_denominators"],ensure_ascii=False,indent=2))

# CELL 10
results["figures"]=figures
(OUTDIR/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"figures":figures,"saved":str(OUTDIR/"results.json")},ensure_ascii=False,indent=2))
