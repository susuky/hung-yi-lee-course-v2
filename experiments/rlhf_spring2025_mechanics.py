from pathlib import Path
import json, math, itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "assets/experiments/rlhf-spring2025"
OUT = ROOT / "experiments/rlhf_spring2025"
FIG.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
font = Path("C:/Windows/Fonts/msjh.ttc")
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "#fcfbf8", "axes.facecolor": "#fcfbf8", "axes.unicode_minus": False,
    "savefig.facecolor": "#fcfbf8"})
COL = ["#236a89", "#c46b3b", "#71813b"]
def save(fig, name):
    fig.savefig(FIG / (name + ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return "assets/experiments/rlhf-spring2025/" + name + ".png"
def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))

def data_mechanics():
    train = read("sources/data/rlhf-spring2025/train.json")
    audit = read("sources/notes/rlhf-spring2025-data-tokenizer-audit-20261112.json")
    lengths = {side: [len(r[side]) for r in train] for side in ["support", "oppose"]}
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(1, len(train)+1)
    for side, color in zip(lengths, COL):
        ax.plot(x, lengths[side], "o-", ms=3.5, lw=1, color=color, label=side + " 欄")
    ax.axhline(100, color="#444", ls="--", lw=1.4, label="system 要求：100 字元")
    ax.set(xlabel="原資料 id", ylabel="Python len(response)：字元數", ylim=(90,185),
        title="50 組配對：兩欄的回答都超過 100 字元")
    ax.legend(ncol=3, loc="upper center", fontsize=10)
    fig.tight_layout()
    image = save(fig, "answer-lengths")
    prefix_examples=[]
    for n, ratio in [(50,0),(50,1),(7,.5),(10,.3)]:
        selected=train[:n]
        k=int(n*ratio)
        prefix_examples.append({"requested_size":n,"ratio":ratio,"support_chosen_count":k,
            "actual_fraction":k/len(selected),"support_chosen_ids":[r["id"] for r in selected[:k]],
            "oppose_chosen_ids":[r["id"] for r in selected[k:]]})
    return {"counts":{"train":len(train),"test":len(read("sources/data/rlhf-spring2025/test.json"))},
        "summary":audit["summary"],"prefix_examples":prefix_examples,
        "labels_to_inspect":[train[i] for i in [0,25,31]],"figure":image}

def dpo_mechanics():
    ref=np.array([.4,.3,.3])
    policy=np.array([.3,.1,.6])
    beta=.1
    margin=float(np.log(policy[0]/policy[1])-np.log(ref[0]/ref[1]))
    z=beta*margin
    seq={"chosen_policy":[.6,.5],"rejected_policy":[.4,.5,.25],
         "chosen_reference":[.5,.4],"rejected_reference":[.4,.5,.5]}
    logs={k:float(np.log(v).sum()) for k,v in seq.items()}
    seqmargin=(logs["chosen_policy"]-logs["rejected_policy"])-(logs["chosen_reference"]-logs["rejected_reference"])
    return {"beta":beta,"reference_probabilities":ref.tolist(),"policy_probabilities":policy.tolist(),
        "relative_odds_multiplier":float((policy[0]/policy[1])/(ref[0]/ref[1])),
        "margin":margin,"scaled_margin":z,"loss":float(np.logaddexp(0,-z)),
        "initial_loss":math.log(2),"completion_token_probabilities":seq,
        "completion_log_probability_sums":logs,"sequence_margin":seqmargin,
        "sequence_loss":float(np.logaddexp(0,-beta*seqmargin)),
        "reward_model":{"chosen_score":3.0,"rejected_score":1.3,"score_difference":1.7,
            "pair_preference_probability":1/(1+math.exp(-1.7)),"loss":float(np.logaddexp(0,-1.7)),
            "pairs_from_4_ranked_responses":[list(p) for p in itertools.combinations(range(1,5),2)],
            "pairs_from_9_ranked_responses":math.comb(9,2)}}

def trainer_mechanics():
    probe=read("sources/notes/rlhf-spring2025-trainer-tokenizer-probe-results-20261112.json")
    fig, ax=plt.subplots(figsize=(10,4.9))
    for run,color in zip(probe["runs"],COL):
        points=[{"step":0,"exposures":0}]+run["steps"]
        x=[p["step"] for p in points]; y=[p["exposures"] for p in points]
        label=f'{run["examples"]} 筆 × 設定 {run["requested_epochs"]} epochs'
        ax.plot(x,y,"o-",ms=4,color=color,label=label)
        ax.annotate(f'{run["global_step"]} 步／{run["exposures"]} 筆',
            (x[-1],y[-1]),xytext=(5,7),textcoords="offset points",color=color,fontsize=11)
    ax.set(xlabel="optimizer 更新次數",ylabel="模型實際看過的樣本次數（重複計）",
        xlim=(0,21),ylim=(0,150),title="Transformers 4.50.3：小模型 CPU 實跑的更新與資料曝光")
    ax.legend(loc="upper left",fontsize=10)
    ax.grid(axis="y",alpha=.18)
    fig.tight_layout()
    image=save(fig,"trainer-exposures")
    return {"versions":probe["versions"],"batch_size":2,"gradient_accumulation_steps":4,
        "runs":probe["runs"],"figure":image,"tokenizer":probe["tokenizer"]}

def best_of_n_distribution(reference, rewards, counts):
    """Exact selected-answer probabilities; equal scores use increasing index order."""
    reference=np.asarray(reference,dtype=float)
    rewards=np.asarray(rewards,dtype=float)
    counts=np.asarray(counts)
    selected=np.zeros((len(counts),len(reference)))
    lower=0.0
    order=np.argsort(rewards,kind="stable")
    for rank,index in enumerate(order):
        upper=1.0 if rank==len(order)-1 else lower+reference[index]
        selected[:,index]=upper**counts-lower**counts
        lower=upper
    return selected

def optimization_mechanics():
    reference=np.array([.8,.19,.01])
    proxy=np.array([0.,1.,2.])
    quality=np.array([0.,1.,.1])
    lambdas=np.linspace(0,6,1201)
    logits=np.log(reference)[None,:]+lambdas[:,None]*proxy
    p=np.exp(logits-logits.max(axis=1,keepdims=True))
    p/=p.sum(axis=1,keepdims=True)
    mean_proxy=p@proxy
    mean_quality=p@quality
    kl=np.sum(p*(np.log(p)-np.log(reference)),axis=1)
    peak=int(np.argmax(mean_quality))
    selected=[]
    for value in [0,1,2,3,6,float(lambdas[peak])]:
        idx=int(np.argmin(abs(lambdas-value)))
        selected.append({"lambda":float(lambdas[idx]),"distribution":p[idx].tolist(),
            "expected_proxy":float(mean_proxy[idx]),"expected_quality":float(mean_quality[idx]),
            "kl_from_reference":float(kl[idx])})
    fig,(a,b)=plt.subplots(2,1,figsize=(9.6,8),sharex=True)
    a.stackplot(lambdas,p.T,labels=[f"{name}：r={r:g}, q={q:g}" for name,r,q in zip(["A","B","C"],proxy,quality)],colors=COL,alpha=.82)
    a.set(ylabel="生成機率",ylim=(0,1),title="三個答案的精確枚舉：追分數時，機率往哪裡移")
    a.legend(loc="upper left",fontsize=10,ncol=3)
    b.plot(lambdas,mean_proxy,color=COL[1],lw=2,label="評分模型的平均分數")
    b.plot(lambdas,mean_quality,color=COL[0],lw=2.4,label="讀者真正要的平均品質")
    b.scatter([lambdas[peak]],[mean_quality[peak]],color=COL[0],s=35,zorder=3)
    b.annotate(f'品質最高約 {mean_quality[peak]:.3f}\nλ = {lambdas[peak]:.3f}',
        (lambdas[peak],mean_quality[peak]),xytext=(22,-45),textcoords="offset points",
        arrowprops={"arrowstyle":"-","color":"#555"},fontsize=10)
    b.set(xlabel="追求評分的強度 λ（固定 reference 與分數）",ylabel="期望值",ylim=(0,2.1))
    b.legend(loc="upper left",fontsize=10)
    b.grid(alpha=.18)
    fig.tight_layout()
    path=save(fig,"reward-optimization")
    counts=np.arange(1,257)
    best=best_of_n_distribution(reference,proxy,counts)
    bproxy=best@proxy; bquality=best@quality
    bpeak=int(np.argmax(bquality))
    rows=[]
    for n in [1,4,16,64,256,int(counts[bpeak])]:
        i=n-1
        rows.append({"samples":n,"selected_distribution":best[i].tolist(),
            "expected_proxy":float(bproxy[i]),"expected_quality":float(bquality[i])})
    fig,(a,b)=plt.subplots(2,1,figsize=(9.6,8),sharex=True)
    for i,label in enumerate([f"{name}：r={r:g}, q={q:g}" for name,r,q in zip(["A","B","C"],proxy,quality)]):
        a.plot(counts,best[:,i],color=COL[i],label=label,lw=2)
    a.set(ylabel="最後選到的機率",ylim=(0,1),title="固定同一個模型，抽 N 次再用評分挑最高")
    a.set_yticks([0,.25,.5,.75,1])
    a.tick_params(axis="y",left=True,labelleft=True)
    a.legend(ncol=3,loc="upper left",fontsize=10)
    b.plot(counts,bproxy,color=COL[1],lw=2,label="入選答案的平均分數")
    b.plot(counts,bquality,color=COL[0],lw=2.4,label="入選答案的平均品質")
    b.set(xscale="log",xlabel="候選數 N（對數刻度）",ylabel="期望值",ylim=(0,2.1))
    b.set_xticks([1,4,16,64,256],["1","4","16","64","256"])
    b.set_yticks([0,.5,1,1.5,2])
    b.tick_params(axis="y",left=True,labelleft=True)
    b.legend(loc="upper left",fontsize=10)
    b.grid(alpha=.18)
    fig.tight_layout()
    path2=save(fig,"best-of-n")
    return {"answer_names":["A","B","C"],"reference":reference.tolist(),"proxy_reward":proxy.tolist(),
        "true_quality":quality.tolist(),"policy_optimization_rows":selected,
        "quality_peak_on_lambda_grid":selected[-1],"best_of_n_rows":rows,
        "quality_peak_integer_n":rows[-1],"figures":[path,path2]}

def judge_mechanics():
    labels=["DPO 對 PPO","SFT 對 PPO","PPO-1 對 PPO"]
    human=[58,43,17]; concise=[54,32,12]; simple=[47,27,13]
    fig,ax=plt.subplots(figsize=(9.6,4.9))
    x=np.arange(3); width=.24
    for i,(name,values,color) in enumerate(zip(["人類","GPT-4 Concise","GPT-4 Simple"],
            [human,concise,simple],COL)):
        bars=ax.bar(x+(i-1)*width,values,width,label=name,color=color)
        ax.bar_label(bars,labels=[f"{v}%" for v in values],padding=3,fontsize=10)
    ax.set_xticks(x,labels)
    ax.set(ylabel="左側方法勝率（%）",ylim=(0,72),
        title="DPO 論文的摘要評估：換評審提示，勝率也會變")
    ax.legend(ncol=3,loc="upper right",fontsize=10)
    fig.tight_layout()
    path=save(fig,"judge-prompts")
    return {"source":"DPO 2305.18290v2, page10 human evaluation table",
        "comparisons":labels,"human_win_percent":human,"gpt4_concise_win_percent":concise,
        "gpt4_simple_win_percent":simple,
        "dpo_ppo_example_agreement_percent":{"human_human":65,"human_concise":67,"human_simple":70},
        "figure":path}

def all_results():
    return {"scope":"Saved source-data audits, exact toy arithmetic and saved actual Trainer4.50.3 CPU traces.",
        "data":data_mechanics(),"dpo":dpo_mechanics(),"trainer":trainer_mechanics(),
        "optimization":optimization_mechanics(),"judges":judge_mechanics()}
if __name__=="__main__":
    result=all_results()
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"data":result["data"]["summary"],"dpo":result["dpo"],
        "optimization":result["optimization"],"figures":5},ensure_ascii=False,indent=2))
