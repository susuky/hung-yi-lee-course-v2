# %% [markdown]
# # PPO：舊資料怎麼重用，更新又該走多遠
# 跟著 2018 年 DRL Lecture 2，把重要性取樣、替代目標、KL 與 clipping 算成可以逐格觀察的數字。
# 原片：https://www.youtube.com/watch?v=OAKAZhFmYoI
# 官方教材：https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2018/Lecture/PPO%20(v3).pdf
# 原論文：Schulman et al., 2017, https://arxiv.org/abs/1707.06347v2
# 
# 這份跟做本依序使用離散分布、兩步小遊戲，以及每回合只有一步的 contextual bandit。前兩個例子可以把所有可能性列完；最後一個實驗真的抽動作、收 reward、跑多輪 PPO 更新。

# %% [markdown]
# ## 1. 執行環境

# %%
import json, math, sys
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
OUT=ROOT/"experiments/output/ppo-2018"
FIG=ROOT/"assets/figures/ppo-2018"
OUT.mkdir(parents=True,exist_ok=True)
FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
    "axes.spines.top":False,"axes.spines.right":False,
    "figure.facecolor":"#faf8f4","axes.facecolor":"#faf8f4","savefig.facecolor":"#faf8f4"})
results={"source_video":"OAKAZhFmYoI","environment":{"python":sys.version.split()[0],
    "numpy":np.__version__,"torch":torch.__version__,"device":"cpu","dtype":"float64"},
    "example_origin":"Original numerical examples built for this lesson; lecture and paper supply the algorithms."}
print(json.dumps(results["environment"],ensure_ascii=False))

# %% [markdown]
# ## 2. 同一個期望值，三種取樣方式
# 左區的 f 是 −1，右區是 +1。目標分布 p = (0.9, 0.1)，所以真正的平均值為 −0.8。
# 改從 q 抽樣後，逐點乘 p/q。直接列出兩個結果，就能精確計算期望值與變異數。

# %%
p=np.array([.9,.1])
f=np.array([-1.,1.])
is_rows=[]
for name,q in [("direct",p.copy()),("near",np.array([.8,.2])),("far",np.array([.01,.99]))]:
    w=p/q
    z=w*f
    mean=float(q@z)
    variance=float(q@(z*z)-mean*mean)
    is_rows.append({"sampling":name,"q":q.tolist(),"weights":w.tolist(),"weighted_values":z.tolist(),
        "mean":mean,"variance_per_draw":variance})
results["importance_sampling"]=is_rows
for row in is_rows:print(json.dumps(row))
assert all(abs(row["mean"]+.8)<1e-12 for row in is_rows)

# %% [markdown]
# ## 3. 只抽 20 次，為什麼常常連正負號都猜錯
# q 把左區的機率壓到 1%。20 次完全沒抽到左區的機率是 0.99^20。
# 左區一出現，單筆加權值就是 −90；右區每次只有約 +0.101。

# %%
n=20
qfar=np.array([.01,.99])
weighted=f*p/qfar
rng=np.random.default_rng(20261114)
rare_counts=rng.binomial(n,.01,size=50000)
estimates=(rare_counts*weighted[0]+(n-rare_counts)*weighted[1])/n
count_examples=[{"rare_count":k,"estimate":float((k*weighted[0]+(n-k)*weighted[1])/n),
    "probability":math.comb(n,k)*.01**k*.99**(n-k)} for k in range(5)]
results["finite_sample"]={"draws_per_batch":n,"repetitions":len(estimates),
    "probability_no_rare":.99**n,"exact_batch_variance":is_rows[2]["variance_per_draw"]/n,
    "empirical_mean":float(estimates.mean()),"empirical_variance":float(estimates.var()),
    "empirical_positive_fraction":float(np.mean(estimates>0)),"count_examples":count_examples}
print(json.dumps(results["finite_sample"],indent=2))
fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
x=np.arange(2)
ax[0].bar(x-.17,p,.34,label="Target p",color="#197388")
ax[0].bar(x+.17,qfar,.34,label="Sampling q",color="#d26c3b")
ax[0].set(xticks=x,xticklabels=["Left: f = -1","Right: f = +1"],ylabel="Probability",
    title="The important left region is rarely sampled",ylim=(0,1.08))
ax[0].legend()
ax[1].bar(range(5),[r["probability"] for r in count_examples],color="#197388")
ax[1].set(xticks=range(5),xlabel="Rare left draws among 20 samples",ylabel="Probability",
    title="81.79% of batches estimate +0.101",ylim=(0,.95))
for row in count_examples[:3]:
    ax[1].text(row["rare_count"],row["probability"]+.025,
        f"estimate {row['estimate']:+.3f}",ha="center",fontsize=10)
fig.savefig(FIG/"01-importance-sampling.png",dpi=150)
plt.close(fig)

# %% [markdown]
# ## 4. 把狀態分布與 advantage 固定在 old，會得到什麼
# 下一格的 pq 控制新策略；修改後，完整路徑機率、結果欄位與下一張圖的黃點會一起變動。
# 兩步遊戲：以 p 的機率進門，進門後以 q 的機率按中按鈕；只有兩步都成功才得 1 分。因此 J(p,q)=pq。
# old 的 p=q=0.5。起點的 advantage 是 ±0.25，門內是 ±0.5，門內在 old 下有 0.5 的到達機率。
# 依 old 的狀態權重加總，替代目標 L = 0.5(p+q−1)；真正的改善量是 pq−0.25。

# %%
pq=torch.tensor([.8,.2],requires_grad=True)
p_new,q_new=pq.detach().tolist()
true_return=pq.prod()
surrogate=.5*(pq.sum()-1)
true_gradient=torch.autograd.grad(true_return,pq,retain_graph=True)[0]
surrogate_gradient=torch.autograd.grad(surrogate,pq)[0]
current_probs=np.array([1-p_new,p_new*(1-q_new),p_new*q_new])
old_probs=np.array([.5,.25,.25])
trajectory_rewards=np.array([0.,0.,1.])
trajectory_weights=current_probs/old_probs
is_return=float(old_probs@(trajectory_weights*trajectory_rewards))
old_point=torch.tensor([.5,.5],requires_grad=True)
g_true_old=torch.autograd.grad(old_point.prod(),old_point,retain_graph=True)[0]
g_sur_old=torch.autograd.grad(.5*(old_point.sum()-1),old_point)[0]
results["two_step_surrogate"]={"old":[.5,.5],"new":[p_new,q_new],
    "old_return":.25,"new_return":float(true_return.detach()),
    "true_improvement":float(true_return.detach())-.25,"surrogate_improvement":float(surrogate.detach()),
    "gap_formula":"(p-0.5)*(q-0.5)","new_state_visit_probability":p_new,"old_state_visit_probability":.5,
    "true_gradient_new":true_gradient.tolist(),"surrogate_gradient_new":surrogate_gradient.tolist(),
    "true_gradient_old":g_true_old.tolist(),"surrogate_gradient_old":g_sur_old.tolist(),
    "trajectory_old_probabilities":old_probs.tolist(),"trajectory_new_probabilities":current_probs.tolist(),
    "trajectory_weights":trajectory_weights.tolist(),"full_trajectory_is_return":is_return}
print(json.dumps(results["two_step_surrogate"],indent=2))
assert abs(is_return-p_new*q_new)<1e-12
assert torch.allclose(g_true_old,g_sur_old)

# %% [markdown]
# ## 5. 替代目標與真正改善量的差，從 old 往外展開

# %%
grid=np.linspace(.05,.95,101)
pp,qq=np.meshgrid(grid,grid)
actual=pp*qq-.25
local=.5*(pp+qq-1)
gap=actual-local
fig,axs=plt.subplots(1,3,figsize=(12.8,4.2),layout="constrained")
for ax,values,title,limits in zip(axs,[actual,local,gap],
    ["Actual return improvement","Old-policy surrogate","Actual minus surrogate"],
    [(-.25,.65),(-.25,.65),(-.21,.21)]):
    im=ax.imshow(values,origin="lower",extent=(.05,.95,.05,.95),cmap="RdBu_r",
        vmin=limits[0],vmax=limits[1])
    ax.scatter([.5,p_new],[.5,q_new],c=["black","#f5c35b"],s=[30,55],edgecolor="white")
    ax.set(title=title,xlabel="p: enter",ylabel="q: success after entering")
    fig.colorbar(im,ax=ax,shrink=.8)
fig.savefig(FIG/"02-surrogate-gap.png",dpi=150);plt.close(fig)
print("At",(p_new,q_new),"actual =",float(p_new*q_new-.25),"surrogate =",float(.5*(p_new+q_new-1)))
print("Difference is exactly (p-.5)*(q-.5).")

# %% [markdown]
# ## 6. KL 比較的是同一狀態下的動作分布
# 統一採用 D_KL(old || new)，並用自然對數。把所有 logits 加同一個常數，動作分布不變。
# 另一方面，權重只改 0.01，若輸入特徵是 1000，logit 仍會改變 10。

# %%
def kl(old,new):
    old=np.asarray(old,dtype=float);new=np.asarray(new,dtype=float)
    return float(np.sum(old*np.log(old/new)))
old=np.array([.5,.3,.2]);new=np.array([.6,.25,.15])
same0=torch.softmax(torch.tensor([0.,0.,0.]),dim=0)
same100=torch.softmax(torch.tensor([100.,100.,100.]),dim=0)
large_behavior=torch.softmax(torch.tensor([.01*1000,0.]),dim=0)
state_kl=[kl([.5,.5],[.6,.4]),kl([.8,.2],[.5,.5])]
results["behavior_kl"]={"old":old.tolist(),"new":new.tolist(),
    "old_to_new":kl(old,new),"new_to_old":kl(new,old),
    "logit_shift_l2":float(np.sqrt(3*100**2)),"logit_shift_kl":kl(same0.numpy(),same100.numpy()),
    "weight_change":.01,"input_feature":1000,"new_binary_probability":large_behavior.tolist(),
    "small_weight_change_kl":kl([.5,.5],large_behavior.numpy()),
    "per_state_kl":state_kl,"batch_state_counts":[8,2],"batch_mean_kl":float(np.dot([.8,.2],state_kl))}
print(json.dumps(results["behavior_kl"],indent=2))

# %% [markdown]
# ## 7. 一個能解到底的 trust region
# 單一狀態、兩個動作，old=(0.5,0.5)，advantage=(+1,−1)。新策略選好動作的機率記作 p。
# L=2p−1，KL=−0.5 log[4p(1−p)]。
# TRPO 的限制取 δ=0.01；penalty 則比較四個 β。這裡直接解這個小問題，讓目標與限制的作用清楚可見。

# %%
delta=.01
trpo_p=(1+math.sqrt(1-math.exp(-2*delta)))/2
penalty_rows=[]
for beta in [1.,2.,4.,8.]:
    v=(math.sqrt(beta*beta+4)-beta)/2
    bestp=(1+v)/2
    penalty_rows.append({"beta":beta,"optimal_p":bestp,"surrogate":2*bestp-1,
        "kl":kl([.5,.5],[bestp,1-bestp])})
results["trust_region"]={"delta":delta,"optimal_p":trpo_p,"surrogate":2*trpo_p-1,
    "kl":kl([.5,.5],[trpo_p,1-trpo_p]),"penalty_solutions":penalty_rows}
print(json.dumps(results["trust_region"],indent=2))
pg=np.linspace(.01,.99,600)
base=2*pg-1
d=-.5*np.log(4*pg*(1-pg))
clip_value=.5*np.minimum(2*pg,np.clip(2*pg,.8,1.2))+.5*np.minimum(-2*(1-pg),-np.clip(2*(1-pg),.8,1.2))
fig,ax=plt.subplots(1,2,figsize=(11.6,4.4),layout="constrained")
ax[0].plot(pg,base,label="Surrogate L",color="#197388")
ax[0].plot(pg,clip_value,label="PPO-Clip",color="#d26c3b",lw=2.5)
ax[0].plot(pg,base-8*d,label="L - 8 KL",color="#735b9c")
ax[0].axvline(trpo_p,color="#333333",ls="--",label=f"TRPO p={trpo_p:.4f}")
ax[0].set(xlim=(.35,.9),ylim=(-.5,.9),xlabel="Probability of good action",ylabel="Objective",title="Three ways to choose an update")
ax[0].legend(fontsize=9)
ax[1].plot(pg,d,color="#197388")
ax[1].axhline(delta,color="#d26c3b",ls="--",label="KL target 0.01")
ax[1].scatter([trpo_p,.6,.9],[delta,kl([.5,.5],[.6,.4]),kl([.5,.5],[.9,.1])],color="#d26c3b")
ax[1].set(xlim=(.45,.95),ylim=(0,.9),xlabel="Probability of good action",ylabel="KL(old || new)",title="A flat clip objective can coexist with larger KL")
ax[1].legend()
fig.savefig(FIG/"03-trust-region.png",dpi=150);plt.close(fig)

# %% [markdown]
# ## 8. Adaptive β 與正負 advantage 的分支
# 原論文的簡單規則以 target/1.5 和 target×1.5 為門檻，β 除以或乘以 2，供下一輪使用。
# 接著固定 ε=0.2，讓 autograd 算四個倍率的目標與斜率；所有點都避開轉折點。

# %%
target=.01
adaptive=[{"measured_kl":d,"beta_before":1.,
    "beta_next":.5 if d<target/1.5 else 2. if d>target*1.5 else 1.}
    for d in [.003,.01,.02]]
clip_rows=[]
for advantage in [2.,-2.]:
    ratios=torch.tensor([.5,.9,1.1,1.5],requires_grad=True)
    raw=ratios*advantage
    clipped=ratios.clamp(.8,1.2)*advantage
    objective=torch.minimum(raw,clipped)
    grad=torch.autograd.grad(objective.sum(),ratios)[0]
    for ratio,a,b,c,g in zip(ratios.detach(),raw.detach(),clipped.detach(),objective.detach(),grad):
        clip_rows.append({"ratio":float(ratio),"advantage":advantage,"raw":float(a),"clipped_branch":float(b),
            "objective":float(c),"derivative_wrt_ratio":float(g)})
results["adaptive_beta"]={"target":target,"lower":target/1.5,"upper":target*1.5,"examples":adaptive}
results["clipping"]=clip_rows
print(json.dumps(results["adaptive_beta"],indent=2))
print(json.dumps(clip_rows,indent=2))

# %% [markdown]
# ## 9. 把 advantage 也乘進去，直接畫真正要最大化的目標

# %%
ratios=np.linspace(.05,1.8,600)
fig,axs=plt.subplots(1,2,figsize=(11.6,4.4),layout="constrained")
for ax,A in zip(axs,[2.,-2.]):
    raw=ratios*A;clipped=np.clip(ratios,.8,1.2)*A;objective=np.minimum(raw,clipped)
    ax.plot(ratios,raw,ls=":",color="#5f8c71",label="ratio x A")
    ax.plot(ratios,clipped,ls="--",color="#9b92b7",label="clip(ratio) x A")
    ax.plot(ratios,objective,color="#c95436",lw=2.8,label="minimum")
    ax.axvspan(.8,1.2,color="#197388",alpha=.08)
    ax.scatter([1],[A],color="#333333",s=35)
    ax.set(xlabel="Probability ratio",ylabel="Objective contribution",title=f"Advantage A = {A:+.0f}")
    ax.set_xticks([.5,.8,1.,1.2,1.5])
    ax.grid(alpha=.18);ax.legend(fontsize=9)
fig.savefig(FIG/"04-clipped-objective.png",dpi=150);plt.close(fig)
print("A>0: derivative becomes 0 above 1.2. A<0: derivative becomes 0 below 0.8.")

# %% [markdown]
# ## 10. 一次有限步長，與共用 softmax 的其他樣本
# 第一個例子從 p=0.5 做一次步長 1 的 gradient ascent。
# 第二個例子有三個動作：第一筆好動作已在平台，第二筆壞動作仍有梯度。兩筆資料共用同一個 softmax。

# %%
theta=torch.tensor(0.,requires_grad=True)
prob=torch.sigmoid(theta)
r=torch.stack([prob/.5,(1-prob)/.5])
A=torch.tensor([1.,-1.])
objective=torch.minimum(r*A,r.clamp(.8,1.2)*A).mean()
gradient=torch.autograd.grad(objective,theta)[0]
newtheta=theta.detach()+gradient
newp=float(torch.sigmoid(newtheta))
old3=torch.tensor([.2,.3,.5])
z=torch.log(torch.tensor([.3,.3,.4])).requires_grad_()
current=torch.softmax(z,dim=0)
actions=torch.tensor([0,1])
adv=torch.tensor([2.,-2.])
rat=current[actions]/old3[actions]
parts=torch.minimum(rat*adv,rat.clamp(.8,1.2)*adv)
row0grad=torch.autograd.grad(parts[0],z,retain_graph=True)[0]
shared_grad=torch.autograd.grad(parts.mean(),z)[0]
after=torch.softmax(z.detach()+.5*shared_grad,dim=0)
results["finite_update"]={"initial_p":.5,"gradient_logit":float(gradient),"step_size":1.,
    "next_p":newp,"good_action_ratio":newp/.5,"next_kl":kl([.5,.5],[newp,1-newp])}
results["shared_softmax"]={"old_probabilities":old3.tolist(),"before":current.detach().tolist(),
    "advantages":adv.tolist(),"actions":actions.tolist(),"row0_gradient":row0grad.tolist(),
    "mean_objective_gradient":shared_grad.tolist(),"step_size":.5,"after":after.tolist(),
    "row0_ratio_before":float(rat[0].detach()),"row0_ratio_after":float(after[0]/old3[0])}
print(json.dumps(results["finite_update"],indent=2))
print(json.dumps(results["shared_softmax"],indent=2))

# %% [markdown]
# ## 11. old log-prob 究竟要存在哪裡
# 目前 logit 是 0.4，收資料時的舊策略則是 logit 0、p=0.5。
# 比較三種寫法：讀保存的舊值、兩邊都使用目前網路、每次重算目前網路再 detach。

# %%
theta=torch.tensor(.4,requires_grad=True)
logp=torch.nn.functional.logsigmoid(theta)
saved_old_logp=torch.tensor(math.log(.5))
good=torch.exp(logp-saved_old_logp)
both_live=torch.exp(logp-logp)
recompute_and_detach=torch.exp(logp-logp.detach())
grads=[float(torch.autograd.grad(value,theta,retain_graph=True)[0]) for value in [good,both_live,recompute_and_detach]]
results["old_log_probability"]={"new_logit":.4,"saved_old_log_probability":float(saved_old_logp),
    "new_log_probability":float(logp.detach()),"ratios":[float(x.detach()) for x in [good,both_live,recompute_and_detach]],
    "gradients":[*grads],"order":["saved old value","same live graph on both sides","fresh current value detached each time"]}
print(json.dumps(results["old_log_probability"],indent=2))

# %% [markdown]
# ## 12. 建立真的會抽動作的 PPO 小實驗
# epoch_settings 指定兩組訓練每批的 epochs，預設 (1,4)；改成 (1,8) 後重跑本節以下，會重新準備對應輪數的 minibatch 順序。
# 每局只出現一個狀態 x∈{−1,+1}。x=−1 時選動作 0 得 1 分；x=+1 時選動作 1 得 1 分，其餘得 0 分。
# 策略是 Bernoulli(logit=w·x)。這個對稱環境的平均回報恰為 sigmoid(w)，可精確評估。
# 每輪收集 256 局，使用固定的 old log-prob 和 reward−V_old。baseline 可由這個小環境直接算出。
# 比較同樣 5120 局資料，在每批資料上跑 1 epoch 或 4 epochs；每個 minibatch 有 64 局，SGD 學習率固定 0.1。

# %%
epoch_settings=(1,4)
environment_rng=np.random.default_rng(918)
context_batches=environment_rng.choice([-1.,1.],size=(20,256))
uniform_batches=environment_rng.random((20,256))
permutation_batches=np.stack([[environment_rng.permutation(256) for _ in range(max(epoch_settings))] for _ in range(20)])
def train_bandit(epochs):
    w=torch.tensor(0.,requires_grad=True)
    optimizer=torch.optim.SGD([w],lr=.1)
    outer=[];first_inner=[];updates=0
    for iteration in range(20):
        x=torch.tensor(context_batches[iteration])
        with torch.no_grad():
            old_dist=torch.distributions.Bernoulli(logits=w*x)
            action=torch.tensor((uniform_batches[iteration]<old_dist.probs.numpy()).astype(float))
            reward=(action==(x>0).to(torch.float64)).to(torch.float64)
            old_logp=old_dist.log_prob(action).clone()
            old_correct=float(torch.sigmoid(w))
            advantage=(reward-old_correct).clone()
            saved_first=float(old_logp[0])
        for epoch in range(epochs):
            for indices in permutation_batches[iteration,epoch].reshape(4,64):
                dist=torch.distributions.Bernoulli(logits=w*x[indices])
                ratio=torch.exp(dist.log_prob(action[indices])-old_logp[indices])
                raw=ratio*advantage[indices]
                bounded=ratio.clamp(.8,1.2)*advantage[indices]
                loss=-torch.minimum(raw,bounded).mean()
                optimizer.zero_grad();loss.backward();optimizer.step()
                updates+=1
                if iteration==0:
                    with torch.no_grad():
                        now=float(torch.sigmoid(w))
                        first_inner.append({"update":len(first_inner)+1,"exact_return":now,
                            "good_action_ratio":now/old_correct,"bad_action_ratio":(1-now)/(1-old_correct),
                            "saved_old_logp_first":float(old_logp[0]),"old_logp_before_updates":saved_first})
        with torch.no_grad():
            current_dist=torch.distributions.Bernoulli(logits=w*x)
            ratios=torch.exp(current_dist.log_prob(action)-old_logp)
            current_correct=float(torch.sigmoid(w))
            outside=float(((ratios<.8)|(ratios>1.2)).to(torch.float64).mean())
            active=float((((advantage>0)&(ratios>1.2))|((advantage<0)&(ratios<.8))).to(torch.float64).mean())
            outer.append({"iteration":iteration+1,"environment_samples":256*(iteration+1),
                "gradient_updates":updates,"old_exact_return":old_correct,"exact_return":current_correct,
                "sampled_batch_return":float(reward.mean()),
                "kl_old_to_new":kl([old_correct,1-old_correct],[current_correct,1-current_correct]),
                "outside_ratio_fraction":outside,"active_clip_fraction":active,"w":float(w)})
    return {"epochs":epochs,"environment_samples":20*256,"gradient_updates":updates,
        "final_exact_return":outer[-1]["exact_return"],"outer":outer,"first_rollout_updates":first_inner}
print("Environment and trainer defined. Each rollout stores old_logp once.")

# %% [markdown]
# ## 13. 執行兩組訓練

# %%
training_runs=[train_bandit(epochs) for epochs in epoch_settings]
results["bandit_training"]={"environment":"one-step two-context deterministic reward bandit",
    "policy":"Bernoulli(logits=w*x)","initial_w":0.,"learning_rate":.1,"minibatch_size":64,
    "batch_size":256,"outer_iterations":20,"advantage":"reward - exact old-policy value",
    "advantage_normalized":False,"entropy_bonus":0.,"runs":training_runs}
for run in training_runs:
    print(json.dumps({k:run[k] for k in ["epochs","environment_samples","gradient_updates","final_exact_return"]}))
    print("first batch:",json.dumps(run["outer"][0]))
    print("last batch:",json.dumps(run["outer"][-1]))

# %% [markdown]
# ## 14. 同樣的環境互動次數，多輪更新走了多遠

# %%
fig,ax=plt.subplots(1,2,figsize=(11.6,4.3),layout="constrained")
for run,color in zip(training_runs,["#197388","#d26c3b"]):
    ax[0].plot([0]+[v["environment_samples"] for v in run["outer"]],
        [.5]+[v["exact_return"] for v in run["outer"]],marker=".",color=color,label=f"{run['epochs']} epoch(s)")
ax[0].set(xlabel="Collected episodes",ylabel="Exact expected reward",ylim=(.48,1.01),
    title="Same 5,120 episodes; different update counts")
ax[0].legend();ax[0].grid(alpha=.2)
inner=training_runs[1]["first_rollout_updates"]
ax[1].plot([v["update"] for v in inner],[v["good_action_ratio"] for v in inner],label="Good action ratio",color="#197388")
ax[1].plot([v["update"] for v in inner],[v["bad_action_ratio"] for v in inner],label="Bad action ratio",color="#d26c3b")
ax[1].axhline(1.2,color="#777777",ls="--");ax[1].axhline(.8,color="#777777",ls="--")
ax[1].set(xlabel="Minibatch update within the first rollout",ylabel="New / saved old probability",
    title=f"One frozen denominator for all {len(inner)} updates")
ax[1].legend();ax[1].grid(alpha=.2)
fig.savefig(FIG/"05-bandit-training.png",dpi=150);plt.close(fig)
print("Old log-prob, first sample across all first-rollout updates:",
      [v["saved_old_logp_first"] for v in inner])

# %% [markdown]
# ## 15. 保存可以直接對照的數字
# 試著把 ε 改成 0.1，重算正負 advantage 的分支；再把 epoch_settings 改成 (1,2)，比較相同互動次數下的改善與 KL。
# 兩步遊戲也可以把新策略設成 (0.8,0.8)，看看 surrogate 的誤差為什麼換了符號。

# %%
results["figures"]=["assets/figures/ppo-2018/"+name for name in [
    "01-importance-sampling.png","02-surrogate-gap.png","03-trust-region.png",
    "04-clipped-objective.png","05-bandit-training.png"]]
(OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("Saved experiments/output/ppo-2018/results.json")
print("Executed 15 code cells; wrote 5 figures.")

