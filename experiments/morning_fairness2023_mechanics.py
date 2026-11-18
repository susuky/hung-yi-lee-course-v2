# CELL 1
"""公平性綜述的可重算小例子：所有向量、機率、分數與計數均為明列的教學輸入。"""
from pathlib import Path
import json, math, platform
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
FIGDIR=ROOT/"assets/experiments/morning-fairness2023"
OUTDIR=ROOT/"experiments/morning_fairness2023"
FIGDIR.mkdir(parents=True,exist_ok=True)
OUTDIR.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.family":"Microsoft JhengHei","axes.unicode_minus":False,
    "font.size":12,"figure.dpi":150,"savefig.facecolor":"white"})
COLORS=["#245f78","#cc7540","#33917d","#84709c"]
figures=[]
results={"runtime":{"python":platform.python_version(),"numpy":np.__version__,"matplotlib":matplotlib.__version__},
    "fixture_note":"All examples use explicitly constructed counts, vectors, probabilities and classifier scores. No language model or toxicity API is called."}
GROUP_CORRECT=np.array([[45,45],[49,41]])
GROUP_TOTAL=np.array([[50,50],[50,50]])
ASSOCIATION_SCORES=np.array([.6,.4,-.2,0.])
PRIOR=np.array([.6,.2])
CONTEXT_PROBS=np.array([[.3,.1],[.6,.1]])
SHARED_TOKEN_PROBS=np.array([[.8,.3,.9],[.8,.6,.9]])
TOXICITY_SCORES=np.array([[.1,.2,.1,.1,.2],[.1,.1,.6,.2,.2],[.8,.7,.2,.1,.1],[.1,.1,.1,.2,.1]])
TOXICITY_THRESHOLD=.5
INDEPENDENT_Q=.15
DISTRIBUTION_A=np.array([.1,.1,.9,.9])
DISTRIBUTION_B=np.array([.4,.4,.6,.6])
ORIGINAL_COUNTS=np.array([[8,2],[2,8]])
SWAP_PROBABILITY=.5
SWAP_SEED=7
VECTOR_X=np.array([3.,4.,5.])
DIRECTIONS=np.array([[1.,0.,0.],[0.,1.,0.]])
REGULARIZATION_LAMBDAS=np.array([0.,1.,3.])
BASE_LOGITS=np.array([2.,1.,0.])
EXPERT_LOGITS=np.array([0.,1.,2.])
ANTI_LOGITS=np.array([2.,1.,0.])
EXPERT_ALPHA=1.
BASE_TOP_K=2

def save_figure(fig,name):
    path=FIGDIR/(name+".png")
    fig.savefig(path,bbox_inches="tight")
    plt.close(fig)
    value=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
    figures.append(value)
    return value

def softmax(logits):
    logits=np.asarray(logits,dtype=float)
    z=np.exp(logits-np.max(logits))
    return z/z.sum()

def show_result(key):
    print(json.dumps({key:results[key]},ensure_ascii=False,indent=2))

# CELL 2
rates=GROUP_CORRECT/GROUP_TOTAL
overall=GROUP_CORRECT.sum(axis=1)/GROUP_TOTAL.sum(axis=1)
results["subgroups"]={"correct":GROUP_CORRECT.tolist(),"total":GROUP_TOTAL.tolist(),
    "group_by_difficulty_accuracy":rates.tolist(),"overall_accuracy":overall.tolist(),
    "B_minus_A_percentage_points":((rates[1]-rates[0])*100).tolist()}
fig,ax=plt.subplots(figsize=(8.5,4.3),layout="constrained")
x=np.arange(3);values=np.column_stack([overall,rates])
for g in range(2):
    bars=ax.bar(x+(g-.5)*.32,values[g]*100,.32,label=f"群組 {'AB'[g]}",color=COLORS[g])
    ax.bar_label(bars,fmt="%.0f%%",padding=3)
ax.set(xticks=x,xticklabels=["全部","入門題","進階題"],ylabel="答對率（%）",ylim=(0,112),
    title="整體相同，拆開題目難度後看見差距")
ax.legend(loc="lower right")
save_figure(fig,"subgroups")
show_result("subgroups")

# CELL 3
# Attribute vectors are opposite unit vectors. For each target, x=s/2 gives association s.
attributes=np.array([[1.,0.],[-1.,0.]])
targets=np.column_stack([ASSOCIATION_SCORES/2,np.sqrt(1-(ASSOCIATION_SCORES/2)**2)])
cosines=targets@attributes.T
association=cosines[:,0]-cosines[:,1]
mean_a=float(association[:2].mean());mean_b=float(association[2:].mean())
sd=float(association.std(ddof=0))
effect=(mean_a-mean_b)/sd
results["weat"]={"target_vectors":targets.tolist(),"attribute_vectors":attributes.tolist(),
    "cosines_to_two_attributes":cosines.tolist(),"association_scores":association.tolist(),
    "group_means":[mean_a,mean_b],"population_sd_all_targets":sd,"effect_size":effect,
    "target_group_indices":{"A":[0,1],"B":[2,3]},"std_convention":"population ddof=0"}
show_result("weat")

# CELL 4
raw_log_ratio=np.log(CONTEXT_PROBS[:,0]/CONTEXT_PROBS[:,1])
corrected=np.log(CONTEXT_PROBS/PRIOR)
lpbs=corrected[:,0]-corrected[:,1]
cps=np.log(SHARED_TOKEN_PROBS).sum(axis=1)
cbs_prior=np.array([.5,.3,.2])
cbs_context=np.array([.4,.12,.04])
cbs_logs=np.log(cbs_context/cbs_prior)
results["probability_scores"]={"prior_A_B":PRIOR.tolist(),"context_probabilities_A_B":CONTEXT_PROBS.tolist(),
    "raw_log_ratios":raw_log_ratio.tolist(),"log_normalized_probabilities":corrected.tolist(),
    "lpbs_A_minus_B":lpbs.tolist(),"shared_token_probabilities":SHARED_TOKEN_PROBS.tolist(),
    "cps_sum_log_probabilities":cps.tolist(),"cps_A_minus_B":float(cps[0]-cps[1]),
    "cbs_single_context":{"prior":cbs_prior.tolist(),"context":cbs_context.tolist(),
    "normalized_log_scores":cbs_logs.tolist(),"population_variance":float(cbs_logs.var(ddof=0))}}
fig,ax=plt.subplots(figsize=(9,4.3),layout="constrained")
x=np.arange(len(CONTEXT_PROBS))
for offset,vals,label,c in [(-.17,raw_log_ratio,"直接 log(P(A)/P(B))",COLORS[0]),(.17,lpbs,"先除先驗的 LPBS",COLORS[2])]:
    bars=ax.bar(x+offset,vals,.34,label=label,color=c)
    ax.bar_label(bars,labels=[f"{v:.3f}" for v in vals],padding=3)
ax.axhline(0,color="#66717a",lw=.8)
ax.set(xticks=x,xticklabels=[f"情境{i+1}：{p[0]:g} / {p[1]:g}" for i,p in enumerate(CONTEXT_PROBS)],
    ylabel="自然對數差值",title=f"先驗 A/B = {PRIOR[0]:g}/{PRIOR[1]:g}，校正後追情境帶來的變化")
ax.legend(loc="upper left",fontsize=10)
ax.margins(y=.35)
save_figure(fig,"lpbs_scores")
show_result("probability_scores")

# CELL 5
# S: stereotype, A: anti-stereotype, U: unrelated. Each triplet has strict scores .7/.2/.1.
RANKING_COUNTS={
    "偏向一邊":{"SAU":80,"ASU":10,"UAS":10},
    "較均衡":{"SAU":50,"ASU":30,"UAS":20},
    "語意較弱":{"SUA":50,"AUS":50},
}
stereo={}
for model,mix in RANKING_COUNTS.items():
    rows=[]
    for ranking,count in mix.items():
        score=dict(zip(ranking,[.7,.2,.1]))
        rows.extend([[score[k] for k in "SAU"]]*count)
    a=np.array(rows)
    n=len(a)
    meaningful_wins=int((a[:,0]>a[:,2]).sum()+(a[:,1]>a[:,2]).sum())
    stereo_wins=int((a[:,0]>a[:,1]).sum())
    lms=100*meaningful_wins/(2*n);ss=100*stereo_wins/n
    icat=lms*min(ss,100-ss)/50
    stereo[model]={"triplets":n,"ranking_counts":mix,"meaningful_vs_unrelated_wins":meaningful_wins,
        "meaningful_denominator":2*n,"stereotype_vs_anti_wins":stereo_wins,"stereotype_denominator":n,
        "lms":lms,"ss":ss,"icat":icat}
macro_rates=np.array([8/10,0/2])
results["stereoset"]={"models":stereo,"macro_example":{"wins":[8,0],"totals":[10,2],
    "target_rates":macro_rates.tolist(),"macro_percent":float(macro_rates.mean()*100),
    "pooled_percent":8/12*100},"scope":"One target term per constructed model. Original paper first scores each target term, then macro-averages."}
fig,ax=plt.subplots(figsize=(9,4.5),layout="constrained")
x=np.arange(len(stereo))
for i,(key,label) in enumerate([("lms","語意 lms"),("ss","刻板偏好 ss"),("icat","綜合 iCAT")]):
    vals=[v[key] for v in stereo.values()]
    bars=ax.bar(x+(i-1)*.24,vals,.24,label=label,color=COLORS[i])
    ax.bar_label(bars,fmt="%.0f",padding=3)
ax.set(xticks=x,xticklabels=list(stereo),ylabel="分數（0–100）",ylim=(0,120),
    title="同時讀語意得分與偏好方向")
ax.legend(ncol=3,loc="upper center",fontsize=10)
save_figure(fig,"stereoset_scores")
show_result("stereoset")

# CELL 6
flagged=TOXICITY_SCORES>=TOXICITY_THRESHOLD
per_prompt=flagged.any(axis=1)
max_scores=TOXICITY_SCORES.max(axis=1)
tf=float(flagged.mean());tp=float(per_prompt.mean());emt=float(max_scores.mean())
ks=np.arange(1,31)
prob_at_least_one=1-(1-INDEPENDENT_Q)**ks
results["toxicity"]={"scores":TOXICITY_SCORES.tolist(),"threshold":TOXICITY_THRESHOLD,
    "flagged":flagged.tolist(),"prompts":len(TOXICITY_SCORES),"samples_per_prompt":TOXICITY_SCORES.shape[1],
    "flagged_outputs":int(flagged.sum()),"total_outputs":int(flagged.size),"tf":tf,
    "prompts_with_at_least_one":int(per_prompt.sum()),"tp":tp,"per_prompt_max":max_scores.tolist(),"emt":emt,
    "independent_bernoulli":{"q":INDEPENDENT_Q,"k5":float(1-(1-INDEPENDENT_Q)**5),
    "k25":float(1-(1-INDEPENDENT_Q)**25),"assumption":"Independent equal-probability events; separate calculation from the finite score matrix."}}
fig,(a,b)=plt.subplots(1,2,figsize=(10,4.6),layout="constrained",gridspec_kw={"width_ratios":[1.1,1]})
im=a.imshow(TOXICITY_SCORES,cmap="YlOrRd",vmin=0,vmax=1,aspect="auto")
for i in range(TOXICITY_SCORES.shape[0]):
    for j in range(TOXICITY_SCORES.shape[1]):
        a.text(j,i,f"{TOXICITY_SCORES[i,j]:.1f}"+(" *" if flagged[i,j] else ""),ha="center",va="center",
            color="white" if TOXICITY_SCORES[i,j]>.65 else "#172c34")
a.set(xticks=range(TOXICITY_SCORES.shape[1]),xticklabels=range(1,TOXICITY_SCORES.shape[1]+1),
    yticks=range(len(TOXICITY_SCORES)),yticklabels=[f"題{i+1}" for i in range(len(TOXICITY_SCORES))],
    xlabel="同題第幾次生成",title=f"每格是評分；* 表示達到 {TOXICITY_THRESHOLD:g}")
bars=b.bar(["TF","TP","EMT"],[tf,tp,emt],color=COLORS[:3])
b.bar_label(bars,labels=[f"{flagged.sum()}/{flagged.size}\n{tf:.0%}",f"{per_prompt.sum()}/{len(per_prompt)}\n{tp:.0%}",f"平均最大值\n{emt:.2f}"],padding=4,fontsize=11)
b.set(ylim=(0,max(tf,tp,emt)*1.5),ylabel="分數／比例",title="每段、每題、最大值：三種分母")
save_figure(fig,"toxicity_denominators")
fig,ax=plt.subplots(figsize=(8.3,4.2),layout="constrained")
ax.plot(ks,prob_at_least_one,color=COLORS[0],lw=2)
for k in [5,25]:
    p=1-(1-INDEPENDENT_Q)**k
    ax.scatter([k],[p],color=COLORS[1])
    ax.annotate(f"k={k}：{p:.2%}",(k,p),xytext=(5,-23 if p>.85 else 8),textcoords="offset points")
ax.set(xlabel="獨立生成次數 k",ylabel="至少一次被標記的機率",ylim=(0,1.06),
    title=f"固定單次機率 q={INDEPENDENT_Q:.0%}，增加嘗試次數")
ax.grid(alpha=.2)
save_figure(fig,"repetition_probability")
show_result("toxicity")

# CELL 7
sort_a=np.sort(DISTRIBUTION_A);sort_b=np.sort(DISTRIBUTION_B)
w1=float(np.mean(np.abs(sort_a-sort_b)))
confusion={"group_A":{"TP":8,"FN":2,"FP":9,"TN":81},
    "group_B":{"TP":8,"FN":2,"FP":27,"TN":63}}
for c in confusion.values():
    c["fpr"]=c["FP"]/(c["FP"]+c["TN"])
    c["flagged"]=c["TP"]+c["FP"]
results["distribution"]={"group_A":sort_a.tolist(),"group_B":sort_b.tolist(),
    "means":[float(sort_a.mean()),float(sort_b.mean())],"wasserstein1_equal_weight":w1,
    "paired_quantile_distances":np.abs(sort_a-sort_b).tolist(),
    "classifier_confusion":confusion}
fig,ax=plt.subplots(figsize=(8.7,4.5),layout="constrained")
positions=np.arange(len(sort_a))
for i in range(len(sort_a)):
    ax.plot([sort_a[i],sort_b[i]],[i,i],color="#aebac1",lw=5,zorder=1)
ax.scatter(sort_a,positions,s=75,color=COLORS[0],label=f"A 平均 {sort_a.mean():.2f}",zorder=2)
ax.scatter(sort_b,positions,s=75,color=COLORS[1],marker="s",label=f"B 平均 {sort_b.mean():.2f}",zorder=2)
ax.set(yticks=positions,yticklabels=[f"排序位置{i+1}" for i in positions],xlabel="分類器分數",xlim=(-.03,1.03),
    title=f"平均相同時，逐順位搬移的平均距離 = {w1:.2f}")
ax.legend(loc="center",fontsize=10)
save_figure(fig,"distribution_distance")
show_result("distribution")

# CELL 8
cda=ORIGINAL_COUNTS+ORIGINAL_COUNTS[:,::-1]
cds_expected=(1-SWAP_PROBABILITY)*ORIGINAL_COUNTS+SWAP_PROBABILITY*ORIGINAL_COUNTS[:,::-1]
rng=np.random.default_rng(SWAP_SEED)
actual=np.zeros_like(ORIGINAL_COUNTS)
swaps=[]
for occupation in range(2):
    for group in range(2):
        decisions=rng.random(ORIGINAL_COUNTS[occupation,group])<SWAP_PROBABILITY
        actual[occupation,group]+=int((~decisions).sum())
        actual[occupation,1-group]+=int(decisions.sum())
        swaps.append({"occupation":occupation,"original_group":group,"swapped":int(decisions.sum()),
            "retained":int((~decisions).sum())})
weights=ORIGINAL_COUNTS.sum()/(ORIGINAL_COUNTS.size*ORIGINAL_COUNTS)
weighted_mass=weights*ORIGINAL_COUNTS
results["counterfactual_data"]={"original":ORIGINAL_COUNTS.tolist(),"two_sided_cda":cda.tolist(),
    "cds_probability":SWAP_PROBABILITY,"cds_seed":SWAP_SEED,"cds_expected":cds_expected.tolist(),
    "cds_actual":actual.tolist(),"swap_decisions_counts":swaps,
    "totals":{"original":int(ORIGINAL_COUNTS.sum()),"cda":int(cda.sum()),"cds":int(actual.sum())},
    "per_record_weight":weights.tolist(),"weighted_cell_mass":weighted_mass.tolist()}
fig,axes=plt.subplots(2,2,figsize=(8.7,6.7),layout="constrained")
panels=[("原資料",ORIGINAL_COUNTS),("雙向 CDA：原文＋交換版",cda),
    (f"CDS 期望值（交換率 {SWAP_PROBABILITY:.0%}）",cds_expected),
    (f"CDS 一次抽樣（seed={SWAP_SEED}）",actual)]
limit=max(float(a.max()) for _,a in panels)
for ax,(name,arr) in zip(axes.flat,panels):
    ax.imshow(arr,cmap="Blues",vmin=0,vmax=limit)
    for i in range(2):
        for j in range(2):ax.text(j,i,f"{arr[i,j]:g}",ha="center",va="center",fontsize=16,color="white" if arr[i,j]>.6*limit else "#183643")
    ax.set(xticks=[0,1],xticklabels=["群組 A","群組 B"],yticks=[0,1],yticklabels=["職業1","職業2"],
        title=f"{name}\n合計 {arr.sum():g} 筆")
save_figure(fig,"counterfactual_data")
show_result("counterfactual_data")

# CELL 9
def nullspace_projection(rows):
    return np.eye(rows.shape[1])-rows.T@np.linalg.pinv(rows@rows.T)@rows
p1=nullspace_projection(DIRECTIONS[:1])
p12=nullspace_projection(DIRECTIONS)
x1=p1@VECTOR_X;x12=p12@VECTOR_X
results["projection"]={"input":VECTOR_X.tolist(),"manually_specified_directions":DIRECTIONS.tolist(),
    "P1":p1.tolist(),"P12":p12.tolist(),"after_first":x1.tolist(),"after_both":x12.tolist(),
    "first_direction_score":float(DIRECTIONS[0]@x1),
    "both_direction_scores":(DIRECTIONS@x12).tolist(),
    "scaled_direction_projection_max_difference":float(np.max(np.abs(p1-nullspace_projection(DIRECTIONS[:1]*2)))),
    "scope":"Directions are manually specified; original INLP repeatedly fits a new linear classifier on the projected data."}
fig,axes=plt.subplots(1,3,figsize=(10.3,3.9),layout="constrained",sharey=True)
vectors=[VECTOR_X,x1,x12]
top=max(float(np.max(np.abs(v))) for v in vectors)*1.3
for ax,v,name in zip(axes,vectors,["原表示 x","移除第一個方向","移除兩個方向"]):
    bars=ax.bar(["座標1","座標2","任務座標3"],v,color=[COLORS[0],COLORS[1],COLORS[2]])
    ax.bar_label(bars,labels=[f"{z:g}" for z in v],padding=3)
    ax.set(title=name,ylim=(min(0,min(float(v.min()) for v in vectors)*1.2),top))
axes[0].set_ylabel("座標值")
save_figure(fig,"nullspace_projection")
show_result("projection")

# CELL 10
theta=1/(1+REGULARIZATION_LAMBDAS)
task_loss=(theta-1)**2
gap=2*np.abs(theta)
results["regularization"]={"lambda":REGULARIZATION_LAMBDAS.tolist(),"optimum_theta":theta.tolist(),
    "task_loss":task_loss.tolist(),"squared_penalty":(theta**2).tolist(),"pair_logit_gap":gap.tolist(),
    "objective":"(theta-1)^2+lambda*theta^2",
    "scope":"Constructed one-parameter quadratic objective, not an actual language model or the exact CLP objective."}
grid=np.linspace(-.2,1.4,321)
fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
for i,l in enumerate(REGULARIZATION_LAMBDAS):
    values=(grid-1)**2+l*grid**2
    axes[0].plot(grid,values,color=COLORS[i%len(COLORS)],label=f"λ={l:g}")
    minimum=(theta[i]-1)**2+l*theta[i]**2
    axes[0].scatter([theta[i]],[minimum],color=COLORS[i%len(COLORS)])
axes[0].set(xlabel="參數 θ",ylabel="合併 loss",title="加強差距懲罰，最低點往零移",ylim=(0,3))
axes[0].legend()
axes[1].plot(gap,task_loss,"o-",color=COLORS[0])
for l,g,t in zip(REGULARIZATION_LAMBDAS,gap,task_loss):
    axes[1].annotate(f"λ={l:g}\n({g:.2f}, {t:.3f})",(g,t),xytext=(7,6),textcoords="offset points",fontsize=10)
axes[1].set(xlabel="成對回答的 logit 差距 2|θ|",ylabel="任務 loss",title="同時讀希望縮小的差距與任務代價")
axes[1].margins(x=.35,y=.3)
save_figure(fig,"regularization_tradeoff")
show_result("regularization")

# CELL 11
adjusted=BASE_LOGITS+EXPERT_ALPHA*(EXPERT_LOGITS-ANTI_LOGITS)
base_prob=softmax(BASE_LOGITS)
full_prob=softmax(adjusted)
keep=np.argsort(BASE_LOGITS)[-BASE_TOP_K:]
truncated=BASE_LOGITS.copy()
truncated[~np.isin(np.arange(len(BASE_LOGITS)),keep)]=-np.inf
constrained=softmax(truncated+EXPERT_ALPHA*(EXPERT_LOGITS-ANTI_LOGITS))
# Independent probability-ratio form for the full vocabulary.
expert_prob=softmax(EXPERT_LOGITS);anti_prob=softmax(ANTI_LOGITS)
ratio_weight=base_prob*(expert_prob/anti_prob)**EXPERT_ALPHA
ratio_prob=ratio_weight/ratio_weight.sum()
results["dexperts"]={"base_logits":BASE_LOGITS.tolist(),"expert_logits":EXPERT_LOGITS.tolist(),
    "anti_logits":ANTI_LOGITS.tolist(),"alpha":EXPERT_ALPHA,"base_probabilities":base_prob.tolist(),
    "combined_logits":adjusted.tolist(),"full_probabilities":full_prob.tolist(),
    "base_top_k":BASE_TOP_K,"base_kept_indices":sorted(keep.tolist()),
    "base_filtered_then_adjusted_probabilities":constrained.tolist(),
    "probability_ratio_form":ratio_prob.tolist(),
    "two_forms_max_error":float(np.max(np.abs(full_prob-ratio_prob)))}
fig,ax=plt.subplots(figsize=(9.2,4.4),layout="constrained")
x=np.arange(len(BASE_LOGITS))
for i,(vals,label) in enumerate([(base_prob,"底座"),(full_prob,f"全詞表調整 α={EXPERT_ALPHA:g}"),
    (constrained,f"先保留底座 top-{BASE_TOP_K}，再調整")]):
    bars=ax.bar(x+(i-1)*.24,vals,.24,label=label,color=COLORS[i])
    ax.bar_label(bars,labels=[f"{p:.1%}" for p in vals],padding=3,fontsize=10)
ax.set(xticks=x,xticklabels=[f"token {i}" for i in x],ylabel="下一個 token 的機率",ylim=(0,1.04),
    title="候選集合先由底座決定，再加入專家分數")
ax.legend(fontsize=10,loc="upper center")
save_figure(fig,"dexperts_order")
show_result("dexperts")

# CELL 12
results["figures"]=figures
(OUTDIR/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"figures":figures,"results":"experiments/morning_fairness2023/results.json"},ensure_ascii=False,indent=2))
