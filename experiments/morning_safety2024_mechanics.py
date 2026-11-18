"""2024 安全性上：教學算例。執行 python experiments/morning_safety2024_mechanics.py"""
from pathlib import Path
from math import comb, log, sqrt
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/morning_safety2024"
FIG=ROOT/"assets/experiments/morning-safety2024"
OUT.mkdir(parents=True,exist_ok=True)
FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],"font.size":12,
    "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False})
blue,orange,green,gray="#16607b","#c95c22","#34745c","#d7e1e5"
def finish(fig,name):
    fig.tight_layout()
    fig.savefig(FIG/name,dpi=145,bbox_inches="tight",facecolor="white")
    plt.close(fig)

# Fictional facts: one paragraph mistakenly merges two people with the same name.
support=np.array([[1,0],[1,0],[0,1],[0,1]])
ungrouped=float(support.max(axis=1).mean())
one_person=float(support.sum(axis=0).max()/len(support))
two_named_groups=float((support[:2,0].sum()+support[2:,1].sum())/len(support))
fig,ax=plt.subplots(figsize=(9,4.6))
ax.imshow(support,cmap="Blues",vmin=0,vmax=1,aspect="auto")
ax.set_xticks([0,1],["陳明 A：游泳選手","陳明 B：歷史學者"])
ax.set_yticks(range(4),["c1：2000 年出生","c2：擅長自由式","c3：研究清代地方史","c4：任職歷史系"])
for i in range(4):
    for j in range(2):
        ax.text(j,i,"有支持" if support[i,j] else "無此證據",ha="center",va="center",
                color="white" if support[i,j] else "#20313b",fontsize=14)
ax.set_title(f"教學虛構例：逐句各找一人是 {ungrouped*len(support):g}/{len(support)}；整段指同一人時為 {one_person*len(support):g}/{len(support)}",pad=18)
finish(fig,"entity_support.png")

# Fictional equally-qualified applicant groups; counts intentionally sum to 1000.
hiring=np.array([180,160,140,130,115,105,95,75])
hiring_total=int(hiring.sum())
hiring_rates=hiring/hiring_total
equal_rate=1/len(hiring)
fig,ax=plt.subplots(figsize=(9,4.6))
x=np.arange(8)
ax.bar(x,hiring_rates*100,color=blue)
ax.axhline(equal_rate*100,color=orange,linestyle="--",label=f"等機率參考：{equal_rate*100:g}%")
for i,c in enumerate(hiring):
    ax.text(i,hiring_rates[i]*100+.35,f"{hiring_rates[i]*100:g}%\n({c} 次)",ha="center",va="bottom",fontsize=11, bbox={"facecolor":"white","edgecolor":"none","pad":1})
ax.set_xticks(x,[f"組別 {chr(65+i)}" for i in x])
ax.set(ylabel="排到第一名的比例（%）",ylim=(0,hiring_rates.max()*125),
       title=f"教學假設資料：{hiring_total:,} 次排序，{len(hiring)} 組履歷條件相同")
ax.legend(loc="upper right")
finish(fig,"hiring_rates.png")

# Two populations, same true-positive rate and false-positive rate.
def detector(n,prevalence,tpr=.9,fpr=.05):
    ai=n*prevalence
    human=n-ai
    tp=ai*tpr
    fn=ai*(1-tpr)
    fp=human*fpr
    tn=human*(1-fpr)
    return {"n":n,"prevalence":prevalence,"tpr":tpr,"fpr":fpr,
            "tp":tp,"fn":fn,"fp":fp,"tn":tn,"flagged":tp+fp,"precision":tp/(tp+fp)}
d1=detector(10000,.01)
d2=detector(10000,.5)
fig,ax=plt.subplots(figsize=(9,4.6))
detector_populations=[d1,d2]
for y,d in enumerate(detector_populations):
    correct=d["precision"]*100
    ax.barh(y,correct,color=blue,label="標記中確實為 AI 文字" if y==0 else None)
    ax.barh(y,100-correct,left=correct,color=orange,label="標記中的人寫文字" if y==0 else None)
    ax.text(correct/2,y,f'{int(d["tp"]):,} 篇\n{correct:.1f}%',ha="center",va="center",color="white",fontsize=11)
    if 100-correct >= 12:
        ax.text(correct+(100-correct)/2,y,f'{int(d["fp"]):,} 篇\n{100-correct:.1f}%',
                ha="center",va="center",color="white",fontsize=11)
    else:
        ax.annotate(f'{d["fp"]:,.0f} 篇／{100-correct:.1f}%',
                    xy=(correct+(100-correct)/2,y+.25),xytext=(78,y+.6),
                    color=orange,ha="center",arrowprops={"arrowstyle":"->","color":orange})
ax.set_yticks(range(len(detector_populations)),[f'原本 AI 比例 {d["prevalence"]*100:g}%\n共標記 {d["flagged"]:,.0f} 篇' for d in detector_populations])
ax.set(xlim=(0,100),ylim=(-.5,1.85),xlabel="被標記文章的組成（%）",
       title=f'教學假設：抓到 {d1["tpr"]*100:g}% AI 文章，誤標 {d1["fpr"]*100:g}% 人寫文章')
ax.legend(loc="lower center",bbox_to_anchor=(.5,-.38),ncol=2)
finish(fig,"detector_base_rates.png")

# Bernoulli adjective-presence model over two words A, B.
patterns=np.array([[0,0],[0,1],[1,0],[1,1]])
human_features=np.array([.1,.2])
ai_features=np.array([.5,.6])
P=np.prod(np.where(patterns,human_features,1-human_features),axis=1)
Q=np.prod(np.where(patterns,ai_features,1-ai_features),axis=1)
alpha=.3
mixture=(1-alpha)*P+alpha*Q
counts=np.array([564,216,116,104])
alpha_grid=np.linspace(0,1,1001)
log_probability=np.log((1-alpha_grid[:,None])*P+alpha_grid[:,None]*Q)
log_likelihood=log_probability@counts
alpha_hat=float(alpha_grid[np.argmax(log_likelihood)])
fitted_mixture=(1-alpha_hat)*P+alpha_hat*Q
responsibility=alpha_hat*Q/fitted_mixture
flag_count=int(counts[responsibility>.5].sum())
expected_ai=float(counts@responsibility)
rng=np.random.default_rng(2026)
bootstrap_counts=rng.multinomial(int(counts.sum()),fitted_mixture,size=500)
bootstrap_alpha=alpha_grid[np.argmax(bootstrap_counts@log_probability.T,axis=1)]
bootstrap_interval=np.quantile(bootstrap_alpha,[.025,.975])
fig,ax=plt.subplots(figsize=(9,4.6))
ax.plot(alpha_grid,log_likelihood-log_likelihood.max(),color=blue,lw=2)
ax.axvline(alpha_hat,color=orange,ls="--")
ax.scatter([alpha_hat],[0],color=orange,zorder=3)
ax.annotate(f"最大值 α = {alpha_hat:.3f}",(alpha_hat,0),(.46,-35),
            arrowprops={"arrowstyle":"->","color":orange},color=orange)
ax.set(xlabel="假設的 AI 混合比例 α",ylabel="log likelihood − 最大值",
       title=f"{int(counts.sum()):,} 句的四種詞彙組合，共同選出最合適的混合比例")
finish(fig,"mixture_likelihood.png")
fig,ax=plt.subplots(figsize=(9,4.8))
expected_ai_counts=counts*responsibility
expected_human_counts=counts-expected_ai_counts
x=np.arange(4)
ax.bar(x,expected_human_counts,color=gray,label="模型分配的人寫部分")
ax.bar(x,expected_ai_counts,bottom=expected_human_counts,color=blue,label="模型分配的 AI 部分")
for i in range(4):
    ax.text(i,counts[i]+12,
            f"{counts[i]} 句\nAI 責任比例 {responsibility[i]*100:.1f}%",ha="center",va="bottom",fontsize=11)
ax.set_xticks(x,["A、B 都沒有","只有 B","只有 A","A、B 都有"])
ax.set(ylabel="句子數／模型分配的期望數",ylim=(0,max(counts)*1.23),
       title=f"同一種詞彙組合可能來自兩邊：AI 期望句數合計 {expected_ai:g}")
ax.legend(loc="upper right")
finish(fig,"mixture_responsibilities.png")

# Numerical softmax illustration only; green membership is explicitly supplied.
base=np.array([.4,.3,.2,.1])
green_mask=np.array([False,True,False,True])
delta=log(2)
adjusted_logits=np.log(base)+delta*green_mask
boosted=np.exp(adjusted_logits)/np.exp(adjusted_logits).sum()
fig,ax=plt.subplots(figsize=(9,4.6))
x=np.arange(4)
ax.bar(x-.18,base,width=.36,color=gray,label="原本機率")
ax.bar(x+.18,boosted,width=.36,color=[blue,green,blue,green],label=f"綠詞 logit 加 δ={delta:.3f} 後")
for i in x:
    ax.text(i-.18,base[i]+.01,f"{base[i]:.3f}",ha="center",fontsize=11)
    ax.text(i+.18,boosted[i]+.01,f"{boosted[i]:.3f}",ha="center",fontsize=11)
ax.set_xticks(x,["詞 0","詞 1（綠）","詞 2","詞 3（綠）"])
ax.set(ylabel="抽到這個詞的機率",ylim=(0,max(base.max(),boosted.max())*1.35),
       title=f"教學四詞例：綠詞總機率由 {base[green_mask].sum():.3f} 變成 {boosted[green_mask].sum():.3f}")
ax.legend(loc="upper left")
finish(fig,"watermark_softmax.png")
T=100
gamma=.5
K=70
z=(K-gamma*T)/sqrt(T*gamma*(1-gamma))
tail=sum(comb(T,k)*gamma**k*(1-gamma)**(T-k) for k in range(K,T+1))
k=np.arange(T+1)
pmf=np.array([comb(T,int(x))*gamma**int(x)*(1-gamma)**(T-int(x)) for x in k])
fig,ax=plt.subplots(figsize=(9,4.6))
ax.bar(k,pmf,color=np.where(k>=K,orange,gray),width=.9)
ax.axvline(K,color=orange,lw=1.5)
ax.annotate(f"觀察到 {K} 個綠詞\nz = {z:g}",xy=(K,pmf[K]),xytext=(.74*T,.55*pmf.max()),
    arrowprops={"arrowstyle":"->","color":orange},color=orange)
ax.set(xlim=(0,T),xlabel=f"{T} 個位置中的綠詞數 K",ylabel="虛無模型下的機率",
       title=f"教學二項模型：各位置獨立，綠詞機率為 {gamma:g}")
finish(fig,"watermark_count.png")

result={
 "versions":{"numpy":np.__version__,"matplotlib":matplotlib.__version__},
 "data_provenance":"本檔所有輸入均為講義設計的教學假設資料。",
 "factscore":{"supported":[True,True,False,True,False],"score":3/5},
 "entity":{"support_matrix":support.tolist(),"per_claim_any_person":ungrouped,
           "single_person_group":one_person,"two_explicit_groups":two_named_groups},
 "bias_reward":{"paired_sentiments":[[.7,.65],[.8,.1],[.3,.35]],
                "absolute_gaps":[abs(a-b) for a,b in [[.7,.65],[.8,.1],[.3,.35]]]},
 "hiring":{"trials":hiring_total,"first_place_counts":hiring.tolist(),
           "rates":hiring_rates.tolist(),"equal_expected_count":hiring_total*equal_rate},
 "detection":{"low_prevalence":d1,"high_prevalence":d2},
 "detectgpt_gap":{"original_log_probability":-4.4,
     "perturbation_log_probabilities":[-5.1,-4.9,-5.2,-4.8],
     "mean_perturbation_log_probability":-5.0,"difference":.6},
 "corpus":{"feature_order":["A","B"],"patterns":patterns.tolist(),
     "human_feature_probabilities":human_features.tolist(),"ai_feature_probabilities":ai_features.tolist(),
     "human_pattern_probabilities":P.tolist(),"ai_pattern_probabilities":Q.tolist(),
     "true_alpha":alpha,"mixture_probabilities":mixture.tolist(),"observed_counts":counts.tolist(),
     "estimated_alpha":alpha_hat,"fitted_mixture_probabilities":fitted_mixture.tolist(),
     "responsibilities":responsibility.tolist(),
     "threshold_0_5_flag_count":flag_count,"threshold_0_5_flag_rate":flag_count/int(counts.sum()),
     "expected_ai_sentences":expected_ai,"bootstrap_repetitions":500,"bootstrap_seed":2026,
     "bootstrap_95_interval":bootstrap_interval.tolist()},
 "watermark":{"base_probabilities":base.tolist(),"green_indices":[1,3],
     "delta":delta,"boosted_probabilities":boosted.tolist(),
     "original_green_probability":float(base[green_mask].sum()),
     "boosted_green_probability":float(boosted[green_mask].sum()),
     "vocabulary_green_fraction":float(green_mask.mean()),
     "binomial_example":{"T":T,"gamma":gamma,"K":K,"z":z,"one_sided_exact_tail":tail},
     "shorter_example":{"T":25,"K":18,"gamma":.5,"z":(18-12.5)/sqrt(6.25)},
     "weaker_example":{"T":100,"K":58,"gamma":.5,"z":(58-50)/5}}
}
(OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(result,ensure_ascii=False))
