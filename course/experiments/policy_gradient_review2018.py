# %% [markdown]
# # Policy Gradient 複習：漏抽的動作、過去的分數與看不見的速度
# 原片：https://www.youtube.com/watch?v=z95ZYgPgXOY
# 官方課表：https://speech.ee.ntu.edu.tw/~hylee/mlds/2018-spring.php
# 官方教材：https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2018/Lecture/PPO%20(v3).pdf （前 16 頁）
# 
# 先把原課的三動作採樣圖與 +5／−5 的 credit 例子算完，再做一個只有兩次觀察的記憶任務。課堂提供演算法與圖例；三動作的具體機率／reward、二選一的分支機率，以及記憶任務的環境是這份跟做本設定的。
# 
# 每格由上往下執行。數值表、四張圖與實際訓練都從當次計算產生。

# %%
import json, math, sys, itertools
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)
np.set_printoptions(precision=9, suppress=True)
ROOT=Path.cwd()
if not (ROOT/"content").exists() and (ROOT.parent/"content").exists():
    ROOT=ROOT.parent
OUT=ROOT/"experiments/output/policy-gradient-review2018"
FIG=ROOT/"assets/figures/policy-gradient-review2018"
OUT.mkdir(parents=True,exist_ok=True)
FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
    "axes.spines.top":False,"axes.spines.right":False,
    "figure.facecolor":"#faf8f4","axes.facecolor":"#faf8f4","savefig.facecolor":"#faf8f4"})
results={"source_video":"z95ZYgPgXOY","environment":{
    "python":sys.version.split()[0],"numpy":np.__version__,"torch":torch.__version__,
    "device":"cpu","dtype":"float64"}}
print(json.dumps(results["environment"],ensure_ascii=False))

# %% [markdown]
# ## 1. 三個動作，全部 reward 都是正的
# 動作 a／b／c 的機率設為 0.2／0.5／0.3，reward 設為 20／4／1。想換一個任務，先改 BANDIT_REWARDS。
# 對 logits 的完整期望梯度可以直接算成 p × (reward − 平均 reward)。這裡也讓 PyTorch 對完整期望微分。

# %%
BANDIT_P=np.array([.2,.5,.3])
BANDIT_REWARDS=np.array([20.,4.,1.])
BANDIT_ACTIONS=np.array([1,2])
BANDIT_STEP=.1
bandit_value=float(BANDIT_P@BANDIT_REWARDS)
scores=np.eye(3)-BANDIT_P[None,:]
exact_gradient=BANDIT_P*(BANDIT_REWARDS-bandit_value)
logits=torch.tensor(np.log(BANDIT_P),requires_grad=True)
exact_objective=(torch.softmax(logits,0)*torch.tensor(BANDIT_REWARDS)).sum()
autograd_exact=torch.autograd.grad(exact_objective,logits)[0].numpy()
assert np.allclose(exact_gradient,autograd_exact,atol=1e-12)
results["three_actions"]={"probabilities":BANDIT_P.tolist(),"rewards":BANDIT_REWARDS.tolist(),
    "expected_reward":bandit_value,"exact_logit_gradient":exact_gradient.tolist(),
    "autograd_gradient":autograd_exact.tolist(),"score_vectors":scores.tolist()}
print(json.dumps(results["three_actions"],indent=2))
results["baseline_vs_advantage"]=[{"baseline":b,"weights":(BANDIT_REWARDS-b).tolist(),"mean_weight":float(BANDIT_P@(BANDIT_REWARDS-b)),"mean_score_gradient":(BANDIT_P@((BANDIT_REWARDS-b)[:,None]*scores)).tolist()} for b in [bandit_value,5.]]
print(json.dumps(results["baseline_vs_advantage"],indent=2))


# %% [markdown]
# ## 2. 這次剛好只抽到 b、c
# 兩筆資料的 action 固定為 [1,2]。baseline 先取完整期望 6.3，方便隔離「減一個已知常數」的效果。
# 每個動作的樣本梯度是 (reward−baseline) × (one_hot−p)。再枚舉全部九種兩筆批次，算出期望與變異數。

# %%
batch_rows=[]
all_pairs=list(itertools.product(range(3),repeat=2))
pair_prob=np.array([BANDIT_P[i]*BANDIT_P[j] for i,j in all_pairs])
for baseline in [0.,bandit_value]:
    z=torch.tensor(np.log(BANDIT_P),requires_grad=True)
    logp=torch.log_softmax(z,0)
    weights=torch.tensor(BANDIT_REWARDS[BANDIT_ACTIONS]-baseline)
    objective=(logp[torch.tensor(BANDIT_ACTIONS)]*weights).mean()
    grad=torch.autograd.grad(objective,z)[0].numpy()
    after=torch.softmax(z.detach()+BANDIT_STEP*torch.tensor(grad),0).numpy()
    every_batch=np.array([np.mean([(BANDIT_REWARDS[a]-baseline)*scores[a] for a in pair],axis=0)
                         for pair in all_pairs])
    mean=pair_prob@every_batch
    trace_variance=float(pair_prob@np.sum((every_batch-mean)**2,axis=1))
    assert np.allclose(mean,exact_gradient,atol=1e-12)
    batch_rows.append({"baseline":baseline,"observed_actions":BANDIT_ACTIONS.tolist(),
        "observed_weights":weights.tolist(),"observed_gradient":grad.tolist(),
        "after_probabilities":after.tolist(),"step_size":BANDIT_STEP,
        "all_pair_mean":mean.tolist(),"trace_variance_of_batch_gradient":trace_variance,
        "probability_gradient_a_negative":float(pair_prob[every_batch[:,0]<0].sum())})
results["finite_batch"]={"rows":batch_rows,
    "probability_no_a_in_two_draws":float((1-BANDIT_P[0])**2),
    "probability_ordered_b_then_c":float(BANDIT_P[1]*BANDIT_P[2])}
print(json.dumps(results["finite_batch"],indent=2))
fig,ax=plt.subplots(1,2,figsize=(10.8,4.2),layout="constrained")
x=np.arange(3)
for j,(label,values,color) in enumerate([
    ("Before",BANDIT_P,"#888888"),
    ("b=0",np.array(batch_rows[0]["after_probabilities"]),"#d26c3b"),
    (f"b={bandit_value:g}",np.array(batch_rows[1]["after_probabilities"]),"#197388")]):
    ax[0].bar(x+(j-1)*.24,values,.23,label=label,color=color)
ax[0].set(xticks=x,xticklabels=["a (not sampled)","b","c"],ylabel="Probability",
          title="One update after sampling b, c",ylim=(0,.66))
ax[0].legend()
values=[r["trace_variance_of_batch_gradient"] for r in batch_rows]
ax[1].bar(["b=0",f"b={bandit_value:g}"],values,color=["#d26c3b","#197388"])
ax[1].set(ylabel="Sum of component variances",title="All nine two-sample batches")
for i,v in enumerate(values):ax[1].text(i,v+.02*max(values),f"{v:.4f}",ha="center")
ax[1].set_ylim(0,1.2*max(values))
fig.savefig(FIG/"01-missing-action.png",dpi=150);plt.close(fig)

# %% [markdown]
# ## 3. 移動平均在這筆 reward 前更新，還是之後更新？
# alpha=0.2。使用目前 baseline 算 advantage，之後再把新 reward 放進移動平均；這樣 baseline 對當前 action 是抽樣前已知的量。
# 若先把當前 reward 加入 baseline，當筆 advantage 會變成原來的 (1−alpha) 倍。
# 下格對兩次獨立抽樣的九條路徑完整枚舉。兩筆期間先固定策略，最後才合併更新。

# %%
EMA_ALPHA=.2
EMA_INITIAL=bandit_value
ema_mean_before=np.zeros(3)
ema_mean_after=np.zeros(3)
ema_paths=[]
for pair,prob in zip(all_pairs,pair_prob):
    baseline=EMA_INITIAL
    before=[];after=[];history=[]
    for action in pair:
        reward=BANDIT_REWARDS[action]
        old=baseline
        new=(1-EMA_ALPHA)*old+EMA_ALPHA*reward
        before.append((reward-old)*scores[action])
        after.append((reward-new)*scores[action])
        history.append({"action":action,"reward":float(reward),"baseline_before":float(old),
                        "baseline_after":float(new),"advantage_before":float(reward-old),
                        "advantage_after":float(reward-new)})
        baseline=new
    g_before=np.mean(before,axis=0);g_after=np.mean(after,axis=0)
    ema_mean_before+=prob*g_before;ema_mean_after+=prob*g_after
    ema_paths.append({"actions":list(pair),"probability":float(prob),"history":history,
                     "gradient_before":g_before.tolist(),"gradient_after":g_after.tolist()})
assert np.allclose(ema_mean_before,exact_gradient,atol=1e-12)
assert np.allclose(ema_mean_after,(1-EMA_ALPHA)*exact_gradient,atol=1e-12)
results["moving_baseline"]={"alpha":EMA_ALPHA,"initial":EMA_INITIAL,
    "expected_gradient_using_old_baseline":ema_mean_before.tolist(),
    "expected_gradient_using_updated_baseline":ema_mean_after.tolist(),"paths":ema_paths}
print(json.dumps({k:v for k,v in results["moving_baseline"].items() if k!="paths"},indent=2))
print("b then c:",json.dumps(next(r for r in ema_paths if r["actions"]==[1,2]),indent=2))

# %% [markdown]
# ## 4. 原課 +5／−5 的歷史分數，怎麼放大梯度噪音？
# 在同一個中途狀態，動作 bad 以 p_bad=0.4 抽到，未來只得 −2；另一動作 safe 的未來分數是 +1。
# 先前已發生的分數 Z，等機率為 +5 或 −5，且不影響目前策略的動作分布。
# 對 bad 的單一 logit，score 是 1{bad}−p_bad。完整枚舉四種結果。

# %%
CREDIT_P_BAD=.4
CREDIT_PAST_SIZE=5.
credit_rows=[]
for past in [CREDIT_PAST_SIZE,-CREDIT_PAST_SIZE]:
    for bad in [1,0]:
        prob=.5*(CREDIT_P_BAD if bad else 1-CREDIT_P_BAD)
        future=-2. if bad else 1.
        score=bad-CREDIT_P_BAD
        credit_rows.append({"past":past,"action":"bad" if bad else "safe",
            "probability":prob,"future":future,"score":score,
            "full_return":past+future,"full_gradient":(past+future)*score,
            "future_gradient":future*score})
cp=np.array([r["probability"] for r in credit_rows])
cg_full=np.array([r["full_gradient"] for r in credit_rows])
cg_future=np.array([r["future_gradient"] for r in credit_rows])
credit_stats={}
for name,values in [("full",cg_full),("future",cg_future)]:
    mean=float(cp@values);variance=float(cp@((values-mean)**2))
    credit_stats[name]={"mean":mean,"variance":variance}
expected_credit=-3*CREDIT_P_BAD*(1-CREDIT_P_BAD)
assert all(abs(v["mean"]-expected_credit)<1e-12 for v in credit_stats.values())
removed_variance=CREDIT_PAST_SIZE**2*CREDIT_P_BAD*(1-CREDIT_P_BAD)
assert abs(credit_stats["full"]["variance"]-credit_stats["future"]["variance"]-removed_variance)<1e-12
CREDIT_BATCH=8
batch_values=[];batch_probabilities=[]
for n0 in range(CREDIT_BATCH+1):
 for n1 in range(CREDIT_BATCH-n0+1):
  for n2 in range(CREDIT_BATCH-n0-n1+1):
   counts=np.array([n0,n1,n2,CREDIT_BATCH-n0-n1-n2])
   coefficient=math.factorial(CREDIT_BATCH)
   for n in counts:coefficient/=math.factorial(int(n))
   probability=float(coefficient*np.prod(cp**counts))
   batch_values.append(float(counts@cg_full/CREDIT_BATCH))
   batch_probabilities.append(probability)
batch_values=np.array(batch_values);batch_probabilities=np.array(batch_probabilities)
results["credit"]={"rows":credit_rows,"statistics":credit_stats,
    "removed_variance":removed_variance,"batch_size":CREDIT_BATCH,
    "probability_full_batch_gradient_positive":float(batch_probabilities[batch_values>0].sum()),
    "probability_future_batch_gradient_positive":0.,
    "enumerated_count_vectors":len(batch_values)}
print(json.dumps(results["credit"],indent=2))

# %% [markdown]
# 同一條樣本路徑，換成未來回報後，bad 的兩個梯度都是 −1.2。完整軌跡版本則可能是 +1.8 或 −4.2。
# 下圖右邊列的是八筆批次的精確分布：對 165 組計數組合按多項分布機率加權。

# %%
fig,ax=plt.subplots(1,2,figsize=(11.4,4.4),layout="constrained")
x=np.arange(4)
ax[0].bar(x-.18,cg_full,.36,color="#d26c3b",label="Full return")
ax[0].bar(x+.18,cg_future,.36,color="#197388",label="Future return")
ax[0].axhline(expected_credit,color="#222222",ls="--",label=f"Mean {expected_credit:.2f}")
ax[0].set(xticks=x,xticklabels=[f"Z={r['past']:+g}\n{r['action']}" for r in credit_rows],
          ylabel="Gradient toward bad-action logit",title="Same mean; different sample directions")
ax[0].legend(fontsize=9)
ax[1].hist(batch_values,bins=24,weights=batch_probabilities,color="#d26c3b",alpha=.85)
ax[1].axvline(0,color="#222222",ls="--")
ax[1].set(xlabel=f"Mean full-return gradient, batch={CREDIT_BATCH}",ylabel="Probability mass",
          title=f"Wrong direction: {results['credit']['probability_full_batch_gradient_positive']:.1%}")
fig.savefig(FIG/"02-credit-noise.png",dpi=150);plt.close(fig)

# %% [markdown]
# ## 5. 原課口述的 1 + 3 gamma − 5 gamma²
# 這是從目前動作起算的三個 reward：+1、+3、−5。改 GAMMAS 就能比較不同折扣率。
# 對任意 rewards 都可用 discounted() 重算；預設三個值的零點則由二次方程求出。

# %%
DISCOUNT_REWARDS=np.array([1.,3.,-5.])
GAMMAS=[.5,.9,.99,1.]
def discounted(rewards,gamma):
    out=np.zeros(len(rewards));tail=0.
    for i in range(len(rewards)-1,-1,-1):
        tail=float(rewards[i])+gamma*tail
        out[i]=tail
    return out
discount_rows=[{"gamma":g,"weights":(g**np.arange(len(DISCOUNT_REWARDS))).tolist(),
                "terms":(DISCOUNT_REWARDS*g**np.arange(len(DISCOUNT_REWARDS))).tolist(),
                "returns":discounted(DISCOUNT_REWARDS,g).tolist()} for g in GAMMAS]
roots=np.polynomial.polynomial.polyroots(DISCOUNT_REWARDS)
roots_in_unit=[float(z.real) for z in roots if abs(z.imag)<1e-12 and 0<=z.real<=1]
results["discount"]={"rewards":DISCOUNT_REWARDS.tolist(),"rows":discount_rows,
                     "zeros_between_0_and_1":roots_in_unit}
print(json.dumps(results["discount"],indent=2))
grid=np.linspace(0,1,201)
curve=[discounted(DISCOUNT_REWARDS,g)[0] for g in grid]
fig,ax=plt.subplots(figsize=(8.8,4.3),layout="constrained")
ax.plot(grid,curve,color="#197388",lw=2)
ax.axhline(0,color="#666666",lw=1)
for row in discount_rows:
    g=row["gamma"];v=row["returns"][0]
    ax.scatter([g],[v],zorder=3,label=f"gamma={g:g}: {v:+.4f}")
ax.legend(loc="lower left",fontsize=10)
for root in roots_in_unit:
    ax.axvline(root,color="#888888",ls="--")
    ax.annotate(f"zero at {root:.6f}",(root,0),xytext=(-100,35),textcoords="offset points")
ax.set(xlabel="Discount factor gamma",ylabel="Return from the selected action",
       title="Rewards +1, +3, -5: discount changes the sign")
fig.savefig(FIG/"03-discount-sign.png",dpi=150);plt.close(fig)

# %% [markdown]
# ## 6. 最後一張畫面相同，前一張卻藏著方向
# 一局先看 x0=−1 或 +1（各半），再看 x1=0，這時才選左／右。選對 x0 的方向得 1 分。
# 只讀 x1 的策略，兩種情況都輸出相同分布，完整期望成功率是 0.5。
# 記憶策略用四個參數 w、u、v、b：
# h1=tanh(w*x0)，h2=tanh(u*h1+w*x1)，右的 logit=v*h2+b。
# 
# 目前把四種「觀察序列 × 動作」全部列出。對每條固定觀察序列，score function 仍然會沿 h1、h2 回傳到 w、u。

# %%
MEMORY_INITIAL=[1.,1.,1.,0.]
observations=torch.tensor([[-1.,0.],[1.,0.]])
def memory_logits(theta,obs):
    w,u,v,b=theta
    h1=torch.tanh(w*obs[:,0])
    h2=torch.tanh(u*h1+w*obs[:,1])
    return v*h2+b
def exact_success(theta,use_memory=True):
    z=memory_logits(theta,observations) if use_memory else theta[0].expand(2)
    pr=torch.sigmoid(z)
    return ((1-pr[0])+pr[1])/2
theta=torch.tensor(MEMORY_INITIAL,requires_grad=True)
J=exact_success(theta)
g_true=torch.autograd.grad(J,theta)[0]
g_score=torch.zeros_like(theta)
memory_paths=[]
for i in range(2):
 for action in [0.,1.]:
    logits=memory_logits(theta,observations[i:i+1])
    dist=torch.distributions.Bernoulli(logits=logits)
    logp=dist.log_prob(torch.tensor([action]))[0]
    probability=float(logp.detach().exp())
    reward=float(action==float(i))
    score=torch.autograd.grad(logp,theta)[0]
    contribution=.5*probability*reward*score
    g_score+=contribution
    memory_paths.append({"observations":observations[i].tolist(),"action":action,
        "probability_given_observations":probability,"reward":reward,
        "score":score.tolist(),"expected_gradient_contribution":contribution.tolist()})
step=1e-5
base=theta.detach()
fd=[]
for j in range(4):
    shift=torch.zeros(4);shift[j]=step
    fd.append(float((exact_success(base+shift)-exact_success(base-shift))/(2*step)))
assert torch.allclose(g_score,g_true,atol=1e-12)
assert np.allclose(fd,g_true.numpy(),atol=1e-9)
h1=torch.tanh(theta[0]*observations[:,0])
h2=torch.tanh(theta[1]*h1+theta[0]*observations[:,1])
frozen_memory_logits=theta[2]*h2.detach()+theta[3]
pr=torch.sigmoid(frozen_memory_logits)
g_frozen=torch.autograd.grad(((1-pr[0])+pr[1])/2,theta)[0]
results["memory_gradient"]={"initial_parameters":MEMORY_INITIAL,
    "h1":h1.detach().tolist(),"h2":h2.detach().tolist(),
    "expected_success":float(J.detach()),"true_gradient":g_true.tolist(),
    "score_function_gradient":g_score.tolist(),"finite_difference":fd,
    "gradient_if_hidden_memory_is_detached":g_frozen.tolist(),"paths":memory_paths}
print(json.dumps(results["memory_gradient"],indent=2))

# %% [markdown]
# ## 7. 真正抽樣、收 reward、更新一次、重新收資料
# TRAIN 可改 updates、batch_size、learning_rate 或 seed。batch_size 保持偶數，讓每批的兩種方向各占一半。
# 兩個模型共用事先產生的方向順序與均勻亂數；每輪都依自己的當前機率產生新動作。
# baseline 固定 0.5；每局只有最後那一次動作，因此 loss 是局平均。
# 環境只回傳動作是否選對，reward 不參與微分；log_prob 保留整條記憶計算。

# %%
TRAIN={"updates":150,"batch_size":64,"learning_rate":.2,"seed":20261114}
rng=np.random.default_rng(TRAIN["seed"])
contexts=np.tile(np.array([-1.,1.]),TRAIN["batch_size"]//2)
context_batches=np.stack([rng.permutation(contexts) for _ in range(TRAIN["updates"])])
uniform_batches=rng.random((TRAIN["updates"],TRAIN["batch_size"]))
def train_memory(use_memory):
    theta=torch.tensor(MEMORY_INITIAL if use_memory else [0.],requires_grad=True)
    optimizer=torch.optim.SGD([theta],lr=TRAIN["learning_rate"])
    history=[];first_batch=None
    for k in range(TRAIN["updates"]):
        obs=torch.tensor(np.column_stack([context_batches[k],np.zeros(TRAIN["batch_size"])]))
        z=memory_logits(theta,obs) if use_memory else theta[0].expand(TRAIN["batch_size"])
        dist=torch.distributions.Bernoulli(logits=z)
        action=torch.tensor((uniform_batches[k]<dist.probs.detach().numpy()).astype(float))
        reward=(action==(obs[:,0]>0).to(torch.float64)).to(torch.float64)
        logp=dist.log_prob(action)
        advantage=reward-.5
        loss=-(logp*advantage).mean()
        optimizer.zero_grad()
        loss.backward()
        gradient=theta.grad.detach().clone()
        optimizer.step()
        current=float(exact_success(theta.detach(),use_memory))
        history.append({"update":k+1,"episodes":(k+1)*TRAIN["batch_size"],
            "sampled_success_before_update":float(reward.mean()),
            "exact_success_after_update":current,
            "gradient_norm":float(gradient.norm()),"parameters":theta.detach().tolist()})
        if first_batch is None:
            first_batch={"observations":obs.tolist(),"actions":action.tolist(),
                "rewards":reward.tolist(),"log_probabilities":logp.detach().tolist(),
                "loss":float(loss.detach()),"loss_gradient":gradient.tolist(),
                "reward_requires_grad":reward.requires_grad}
    return {"name":"memory" if use_memory else "last_frame_only","parameters":theta.detach().tolist(),
        "parameter_count":theta.numel(),"episodes":TRAIN["updates"]*TRAIN["batch_size"],
        "observation_count":2*TRAIN["updates"]*TRAIN["batch_size"],
        "updates":TRAIN["updates"],"final_exact_success":history[-1]["exact_success_after_update"],
        "history":history,"first_batch":first_batch}
print("Prepared fresh-rollout training:",TRAIN)

# %% [markdown]
# ## 8. 跑完兩組訓練，讀完整期望成功率
# 最後一張畫面模型只學一個 bias；記憶模型學四個參數。兩組都用相同 9,600 局與 150 次更新。
# 評估直接枚舉兩種觀察和兩種動作，取得策略本身的完整期望成功率。

# %%
training_runs=[train_memory(False),train_memory(True)]
results["memory_training"]={"config":TRAIN,"task":"observe x0 in {-1,+1}, then x1=0; one left/right action",
    "reward":"1 iff action matches sign of x0, else 0","baseline":.5,"optimizer":"SGD",
    "loss_reduction":"mean over episodes","runs":training_runs}
for run in training_runs:
    print(json.dumps({k:v for k,v in run.items() if k not in ["history","first_batch"]},indent=2))
    print("first update:",json.dumps(run["history"][0]))
    print("first loss gradient:",run["first_batch"]["loss_gradient"])
    assert not run["first_batch"]["reward_requires_grad"]
assert all(abs(x["exact_success_after_update"]-.5)<1e-12 for x in training_runs[0]["history"])

# %% [markdown]
# 畫圖時，左邊保留每次參數更新後的精確成功率；右邊把兩種觀察的「選右機率」拆開。
# x0=−1 應選左，x0=+1 應選右。最後一張畫面都等於 0。

# %%
fig,ax=plt.subplots(1,2,figsize=(11.2,4.3),layout="constrained")
prediction_rows=[]
for run,color in zip(training_runs,["#888888","#197388"]):
    memory=run["name"]=="memory"
    initial=float(exact_success(torch.tensor(MEMORY_INITIAL if memory else [0.]),memory))
    ax[0].plot([0]+[v["episodes"] for v in run["history"]],
        [initial]+[v["exact_success_after_update"] for v in run["history"]],
        label=run["name"].replace("_"," "),color=color)
    params=torch.tensor(run["parameters"])
    z=memory_logits(params,observations) if memory else params[0].expand(2)
    probabilities=torch.sigmoid(z).tolist()
    prediction_rows.append({"name":run["name"],"right_probability_for_x0_minus1_plus1":probabilities})
    ax[1].plot([-1,1],probabilities,marker="o",color=color,label=run["name"].replace("_"," "))
ax[0].set(xlabel="Collected episodes",ylabel="Exact expected success",
          title="Policy gradient with and without the earlier frame",ylim=(.45,1.02))
ax[0].legend();ax[0].grid(alpha=.2)
ax[1].set(xticks=[-1,1],xlabel="Earlier observation x0 (last frame x1=0)",
          ylabel="Probability of choosing right",title="Memory separates the two cases",ylim=(0,1))
ax[1].legend();ax[1].grid(alpha=.2)
results["memory_training"]["final_predictions"]=prediction_rows
fig.savefig(FIG/"04-memory-training.png",dpi=150);plt.close(fig)
print(json.dumps(prediction_rows,indent=2))

# %% [markdown]
# ## 9. 保存結果，再改一個設定
# - BANDIT_REWARDS：讓 b 的 reward 從 4 改成 10，先預測這次只抽 b、c 時，baseline 會把哪個 action 推高。
# - EMA_ALPHA：從 0.2 改成 0.5，檢查「先更新 baseline」的期望梯度變成幾倍。
# - CREDIT_PAST_SIZE：從 5 改成 10，過去分數造成的額外變異數會乘四。
# - GAMMAS：加入 0.8、0.85，比較折扣回報跨過零點的方向。
# - TRAIN：改更新次數或 learning rate；輸出與圖會使用新設定重算。
# 
# 想把這些規則搬到完整遊戲，可以接 reinforcement-learning-workshop；想重用同一批 rollout，可以接 ppo-policy-updates-2018。

# %%
results["figures"]=["assets/figures/policy-gradient-review2018/"+name for name in [
    "01-missing-action.png","02-credit-noise.png","03-discount-sign.png","04-memory-training.png"]]
(OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("Saved:",(OUT/"results.json").relative_to(ROOT).as_posix())
print("Code cells executed: 12; figures written: 4")

