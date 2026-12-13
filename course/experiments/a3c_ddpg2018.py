# %% [markdown]
# # A3C 與 DDPG：梯度怎麼送回去，連續動作怎麼學？
# 原片：https://www.youtube.com/watch?v=j82QLgfhFiY
# 官方課件：https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2018/Lecture/AC.pdf
# A3C：https://arxiv.org/abs/1602.01783
# DPG：https://proceedings.mlr.press/v32/silver14.html
# DDPG：https://arxiv.org/abs/1509.02971v5
#
# 從原課的五條回報路徑走到 A3C 的 local gradient，再把 DDPG 的四處改動接成一次完整更新與真正的訓練。
# 五條路徑的等機率設定、手算參數、控制環境都是本跟做本給的具體例子。原課給出演算法與流程圖。
# 依序執行全部儲存格；最後會保存八張圖、數值表，以及訓練好的 actor／critic 權重。

# %%
import copy, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
ROOT=Path.cwd()
if not (ROOT/"content").exists() and (ROOT.parent/"content").exists():
    ROOT=ROOT.parent
OUT=ROOT/"experiments/output/a3c-ddpg-2018"
FIG=ROOT/"assets/figures/a3c-ddpg-2018"
OUT.mkdir(parents=True,exist_ok=True)
FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
    "axes.spines.top":False,"axes.spines.right":False,
    "figure.facecolor":"#faf8f4","axes.facecolor":"#faf8f4","savefig.facecolor":"#faf8f4"})
results={"source_video":"j82QLgfhFiY","environment":{
    "python":sys.version.split()[0],"numpy":np.__version__,"torch":torch.__version__,
    "device":"cpu","hand_calculations_dtype":"float64","training_dtype":"float32"}}
def save_plot(fig,name):
    fig.savefig(FIG/name,dpi=150)
    plt.close(fig)
def show_json(value):
    print(json.dumps(value,ensure_ascii=False,indent=2))
print(results["environment"])

# %% [markdown]
# ## 1. 五種回報，接到 Q 與一筆 TD error
# 原課列出 1、−10、2、3、100 五種可能回報。跟做例把每種機率設為 1/5，再計算完整平均與樣本平均的變異數。
# 下一個小例子列出 (reward, next state value) 的聯合結果，直接驗算 E[delta|s,a]=Q(s,a)−V(s)。

# %%
RETURNS=np.array([1.,-10.,2.,3.,100.])
RETURN_PROBS=np.full(5,.2)
q_value=float(RETURN_PROBS@RETURNS)
return_variance=float(RETURN_PROBS@((RETURNS-q_value)**2))
TRANSITION_PROBS=np.array([.25,.75])
REWARDS=np.array([2.,-1.])
NEXT_VALUES=np.array([4.,8.])
TD_GAMMA=.9
CURRENT_VALUE=5.
td_targets=REWARDS+TD_GAMMA*NEXT_VALUES
td_errors=td_targets-CURRENT_VALUE
results["q_and_td"]={
    "returns":RETURNS.tolist(),"toy_probabilities":RETURN_PROBS.tolist(),
    "q":q_value,"return_variance":return_variance,
    "sample_mean_variance":[{"n":n,"variance":return_variance/n} for n in [1,5,25]],
    "transition_probabilities":TRANSITION_PROBS.tolist(),"rewards":REWARDS.tolist(),
    "next_values":NEXT_VALUES.tolist(),"gamma":TD_GAMMA,"current_value":CURRENT_VALUE,
    "targets":td_targets.tolist(),"td_errors":td_errors.tolist(),
    "expected_target":float(TRANSITION_PROBS@td_targets),
    "expected_td_error":float(TRANSITION_PROBS@td_errors)}
show_json(results["q_and_td"])

# %% [markdown]
# ## 2. Entropy 會把 0.99 的動作機率往哪裡推？
# 二選一任務：好動作 Q=1，另一動作 Q=0.7；p=sigmoid(z) 是選好動作的機率。
# 目標 F=p×1+(1−p)×0.7+beta×H(p)，直接對 logit z 微分。
# 改 ENTROPY_BETA 可觀察 reward 梯度與 entropy 梯度的拉扯。

# %%
ENTROPY_P=.99
ENTROPY_BETA=.2
ENTROPY_Q=np.array([.7,1.])
ENTROPY_STEP=.5
z=torch.tensor(math.log(ENTROPY_P/(1-ENTROPY_P)),requires_grad=True)
p=torch.sigmoid(z)
reward=(1-p)*ENTROPY_Q[0]+p*ENTROPY_Q[1]
entropy=-p*torch.log(p)-(1-p)*torch.log1p(-p)
g_reward=torch.autograd.grad(reward,z,retain_graph=True)[0]
g_entropy=torch.autograd.grad(entropy,z)[0]
g_total=g_reward+ENTROPY_BETA*g_entropy
p_after=float(torch.sigmoid(z.detach()+ENTROPY_STEP*g_total))
gap=float(ENTROPY_Q[1]-ENTROPY_Q[0])
optimum=1/(1+math.exp(-gap/ENTROPY_BETA)) if ENTROPY_BETA>0 else float(gap>0)
assert np.allclose(float(g_entropy),ENTROPY_P*(1-ENTROPY_P)*math.log((1-ENTROPY_P)/ENTROPY_P))
results["entropy"]={"p":ENTROPY_P,"beta":ENTROPY_BETA,"q":ENTROPY_Q.tolist(),
    "reward":float(reward.detach()),"entropy_nats":float(entropy.detach()),
    "reward_logit_gradient":float(g_reward),"entropy_logit_gradient":float(g_entropy),
    "weighted_entropy_gradient":float(ENTROPY_BETA*g_entropy),"total_gradient":float(g_total),
    "step_size":ENTROPY_STEP,"after_p":p_after,"optimal_p":optimum}
show_json(results["entropy"])
grid=np.linspace(.001,.999,600)
h=-grid*np.log(grid)-(1-grid)*np.log1p(-grid)
rew=(1-grid)*ENTROPY_Q[0]+grid*ENTROPY_Q[1]
fig,ax=plt.subplots(1,2,figsize=(10.8,4.3),layout="constrained")
ax[0].plot(grid,rew,label="Expected reward",color="#888888")
ax[0].plot(grid,rew+ENTROPY_BETA*h,label=f"Reward + {ENTROPY_BETA:g} H",color="#197388")
ax[0].axvline(optimum,ls="--",color="#197388",alpha=.7,label=f"Best p = {optimum:.4f}")
ax[0].set(xlabel="Probability of the higher-Q action",ylabel="Objective",title="Entropy changes the preferred probability")
ax[0].legend(fontsize=9)
ax[1].plot(grid,gap*grid*(1-grid),label="Reward gradient",color="#888888")
ax[1].plot(grid,ENTROPY_BETA*grid*(1-grid)*np.log((1-grid)/grid),label="Entropy gradient",color="#d26c3b")
ax[1].plot(grid,grid*(1-grid)*(gap+ENTROPY_BETA*np.log((1-grid)/grid)),label="Total",color="#197388")
ax[1].axhline(0,color="#999999",lw=.8)
ax[1].scatter([ENTROPY_P],[float(g_total)],color="#197388",zorder=4)
ax[1].set(xlabel="Probability p",ylabel="Gradient with respect to logit z",title=f"At p={ENTROPY_P:g}, total gradient = {float(g_total):.5f}")
ax[1].legend(fontsize=9)
save_plot(fig,"01-entropy.png")

# %% [markdown]
# ## 3. Worker 的三步 rollout，先在自己的副本算完
# 這筆紀錄有三個不同狀態，動作 [1,0,1]，每個狀態各有一個 Bernoulli logit 和一個 V 值。
# 尾端尚未終止，先用 local V(s_tail)=0.5；由後往前 R=r+gamma R。
# 用 sum 累積三步梯度，對應 A3C supplementary Algorithm S3 的寫法。actor 的 advantage 與 critic 的 target 都先固定。

# %%
WORKER_REWARDS=np.array([0.,1.,-.2])
WORKER_VALUES=np.array([.4,.7,.2])
WORKER_PROBS=np.array([.6,.4,.75])
WORKER_ACTIONS=np.array([1.,0.,1.])
WORKER_GAMMA=.9
WORKER_TAIL_VALUE=.5
acc=WORKER_TAIL_VALUE
worker_returns=[]
for r in WORKER_REWARDS[::-1]:
    acc=float(r+WORKER_GAMMA*acc);worker_returns.append(acc)
worker_returns=np.array(worker_returns[::-1])
worker_advantages=worker_returns-WORKER_VALUES
worker_actor_gradient=worker_advantages*(WORKER_ACTIONS-WORKER_PROBS)
worker_critic_gradient=WORKER_VALUES-worker_returns
local_z=torch.tensor(np.log(WORKER_PROBS/(1-WORKER_PROBS)),requires_grad=True)
local_v=torch.tensor(WORKER_VALUES,requires_grad=True)
dist=torch.distributions.Bernoulli(logits=local_z)
local_actor_objective=(dist.log_prob(torch.tensor(WORKER_ACTIONS))*torch.tensor(worker_advantages)).sum()
local_value_loss=.5*((local_v-torch.tensor(worker_returns))**2).sum()
assert np.allclose(torch.autograd.grad(local_actor_objective,local_z)[0],worker_actor_gradient)
assert np.allclose(torch.autograd.grad(local_value_loss,local_v)[0],worker_critic_gradient)
results["worker_rollout"]={"rewards":WORKER_REWARDS.tolist(),"values":WORKER_VALUES.tolist(),
    "probabilities":WORKER_PROBS.tolist(),"actions":WORKER_ACTIONS.tolist(),
    "gamma":WORKER_GAMMA,"tail_value":WORKER_TAIL_VALUE,"returns":worker_returns.tolist(),
    "advantages":worker_advantages.tolist(),"actor_ascent_gradient":worker_actor_gradient.tolist(),
    "critic_half_squared_loss_gradient":worker_critic_gradient.tolist(),"reduction":"sum"}
show_json(results["worker_rollout"])

# %% [markdown]
# ## 4. 同一份舊梯度，送回去時中央已經變了
# 用 J(theta)=−(theta−1)^2/2 看清楚時間差。worker 在 local theta=0 算出 g=1，
# 回傳時中央已經是 1.2。以 step=0.3 加上舊梯度，中央會到 1.5。
# 這格是指定事件順序的數值例子；完整訓練放在後面的 DDPG 控制任務。

# %%
STALE_LOCAL=0.
STALE_GLOBAL=1.2
STALE_STEP=.3
peak=1.
def scalar_objective(t):
    return -.5*(np.asarray(t)-peak)**2
old_gradient=peak-STALE_LOCAL
fresh_gradient=peak-STALE_GLOBAL
async_after=STALE_GLOBAL+STALE_STEP*old_gradient
fresh_after=STALE_GLOBAL+STALE_STEP*fresh_gradient
overwrite_after=STALE_LOCAL+STALE_STEP*old_gradient
results["stale_gradient"]={"local_snapshot":STALE_LOCAL,"global_on_arrival":STALE_GLOBAL,
    "step_size":STALE_STEP,"old_gradient":old_gradient,"fresh_gradient":fresh_gradient,
    "async_add_to_current":async_after,"fresh_update":fresh_after,"overwrite_with_local":overwrite_after,
    "objectives":{"before":float(scalar_objective(STALE_GLOBAL)),
        "async":float(scalar_objective(async_after)),"fresh":float(scalar_objective(fresh_after)),
        "overwrite":float(scalar_objective(overwrite_after))}}
show_json(results["stale_gradient"])
fig,ax=plt.subplots(figsize=(9.6,4.7),layout="constrained")
xx=np.linspace(-.15,1.85,500);ax.plot(xx,scalar_objective(xx),color="#888888")
for t,label,color,yoff in [(STALE_LOCAL,"Worker snapshot","#888888",-22),
    (STALE_GLOBAL,"Global on arrival","#333333",20),
    (async_after,"Apply old gradient","#d26c3b",-28),(fresh_after,"Use current gradient","#197388",-57)]:
    ax.scatter([t],[scalar_objective(t)],color=color,zorder=4)
    ax.annotate(f"{label}\n{t:.2f}",(t,float(scalar_objective(t))),xytext=(0,yoff),
        textcoords="offset points",ha="center",fontsize=10,color=color)
ax.annotate("",xy=(async_after,scalar_objective(async_after)),xytext=(STALE_GLOBAL,scalar_objective(STALE_GLOBAL)),arrowprops={"arrowstyle":"->","color":"#d26c3b","lw":2})
ax.set(xlabel="Parameter theta",ylabel="J(theta)",title="A gradient computed at 0 arrives when the global parameter is 1.2",ylim=(-.73,.12))
save_plot(fig,"02-stale-gradient.png")

# %% [markdown]
# ## 5. DPG：先求 Q 對 action 的斜率，再乘 actor 的 Jacobian
# 兩個狀態 s=[−1,2]。actor mu(s)=theta0+theta1 s，theta=[0.1,0.2]。
# 固定 critic Q=3−(a−c)^2，兩個狀態的中心 c=[−0.5,1]。
# 先手算每個樣本，再和 autograd、有限差分核對。

# %%
DPG_STATES=np.array([-1.,2.])
DPG_CENTRES=np.array([-.5,1.])
DPG_THETA=np.array([.1,.2])
DPG_STEP=.1
design=np.column_stack([np.ones(2),DPG_STATES])
actions=design@DPG_THETA
dq_da=-2*(actions-DPG_CENTRES)
per_state_grad=dq_da[:,None]*design
dpg_grad=per_state_grad.mean(axis=0)
theta=torch.tensor(DPG_THETA,requires_grad=True)
centres=torch.tensor(DPG_CENTRES)
a=torch.tensor(design)@theta
q=3-(a-centres)**2
autograd=torch.autograd.grad(q.mean(),theta)[0].numpy()
def batch_score(th):
    return float(np.mean(3-(design@np.asarray(th)-DPG_CENTRES)**2))
eps=1e-6
fd=np.array([(batch_score(DPG_THETA+eps*np.eye(2)[i])-batch_score(DPG_THETA-eps*np.eye(2)[i]))/(2*eps) for i in range(2)])
assert np.allclose(autograd,dpg_grad,atol=1e-12)
assert np.allclose(fd,dpg_grad,atol=1e-9)
after_theta=DPG_THETA+DPG_STEP*dpg_grad
results["dpg_chain"]={"states":DPG_STATES.tolist(),"centres":DPG_CENTRES.tolist(),
    "before_theta":DPG_THETA.tolist(),"actions":actions.tolist(),"dq_da":dq_da.tolist(),
    "actor_jacobian":design.tolist(),"per_state_gradients":per_state_grad.tolist(),
    "mean_ascent_gradient":dpg_grad.tolist(),"autograd":autograd.tolist(),"finite_difference":fd.tolist(),
    "step_size":DPG_STEP,"after_theta":after_theta.tolist(),
    "after_actions":(design@after_theta).tolist(),"before_q":batch_score(DPG_THETA),
    "after_q":batch_score(after_theta)}
show_json(results["dpg_chain"])

# %% [markdown]
# ## 6. Freeze critic parameters 時，action 這條導數仍然要接著
# centres 充當固定的 critic 參數。保留 mu(theta) 的計算圖時，可以算出 actor 梯度。
# 把 action detach 後，或把整個 Q forward 放進 no_grad 後，輸出就不再連到 actor。
# replay action 也可以拿來學 critic；actor 的更新則在自己的當前 mu(s) 上求斜率。

# %%
th=torch.tensor(DPG_THETA,requires_grad=True)
fixed_c=nn.Parameter(torch.tensor(DPG_CENTRES),requires_grad=False)
current_a=torch.tensor(design)@th
current_q=3-(current_a-fixed_c)**2
correct=torch.autograd.grad(current_q.mean(),th)[0]
detached_q=3-(current_a.detach()-fixed_c)**2
with torch.no_grad():
    no_grad_q=3-(torch.tensor(design)@th-fixed_c)**2
replay_a=torch.tensor([.8,-.1])
replay_q=3-(replay_a-fixed_c)**2
results["gradient_path"]={"fixed_critic_parameter_requires_grad":fixed_c.requires_grad,
    "correct_actor_gradient":correct.tolist(),"detached_action_q_requires_grad":detached_q.requires_grad,
    "no_grad_q_requires_grad":no_grad_q.requires_grad,"replay_action_q_requires_grad":replay_q.requires_grad}
show_json(results["gradient_path"])
fig,ax=plt.subplots(1,2,figsize=(10.6,4.2),layout="constrained")
aa=np.linspace(-1.2,1.5,350)
for i,color in enumerate(["#197388","#d26c3b"]):
    ax[i].plot(aa,3-(aa-DPG_CENTRES[i])**2,color=color)
    before=actions[i];after=(design@after_theta)[i]
    ax[i].scatter([before,after],[3-(before-DPG_CENTRES[i])**2,3-(after-DPG_CENTRES[i])**2],color=["#555555",color],zorder=4)
    ax[i].annotate("",xy=(after,3-(after-DPG_CENTRES[i])**2),xytext=(before,3-(before-DPG_CENTRES[i])**2),arrowprops={"arrowstyle":"->","color":color,"lw":2})
    ax[i].set(xlabel="Action a",ylabel="Fixed critic Q(s,a)",title=f"State s={DPG_STATES[i]:g}: action {before:.2f} to {after:.2f}")
    ax[i].grid(alpha=.2)
save_plot(fig,"03-dpg-chain.png")

# %% [markdown]
# ## 7. 看 action 斜率：Q 值差 0.02，方向可能變多少？
# 固定一個狀態，真實曲線 Q=3−(a−0.5)^2。另一條曲線加上 0.02 sin(80a)。
# 在 a=0.45，分別算值的差距與導數；這個小例子把 critic 的局部斜率誤差放大給我們看。

# %%
SLOPE_A=.45
SLOPE_EPS=.02
SLOPE_FREQ=80.
true_q=lambda a:3-(np.asarray(a)-.5)**2
approx_q=lambda a:true_q(a)+SLOPE_EPS*np.sin(SLOPE_FREQ*np.asarray(a))
true_slope=-2*(SLOPE_A-.5)
approx_slope=true_slope+SLOPE_EPS*SLOPE_FREQ*math.cos(SLOPE_FREQ*SLOPE_A)
results["critic_slope"]={"action":SLOPE_A,"epsilon":SLOPE_EPS,"frequency":SLOPE_FREQ,
    "true_value":float(true_q(SLOPE_A)),"approx_value":float(approx_q(SLOPE_A)),
    "value_error":float(approx_q(SLOPE_A)-true_q(SLOPE_A)),
    "true_slope":true_slope,"approx_slope":approx_slope,
    "max_absolute_value_error":SLOPE_EPS,"max_absolute_slope_error":SLOPE_EPS*SLOPE_FREQ}
show_json(results["critic_slope"])
fig,ax=plt.subplots(1,2,figsize=(10.5,4.2),layout="constrained")
aa=np.linspace(.3,.65,700)
ax[0].plot(aa,true_q(aa),label="True Q",color="#197388")
ax[0].plot(aa,approx_q(aa),label="Q + 0.02 sin(80a)",color="#d26c3b")
ax[0].axvline(SLOPE_A,color="#777777",ls="--")
ax[0].set(xlabel="Action a",ylabel="Value",title="Small value error");ax[0].legend()
ax[1].plot(aa,-2*(aa-.5),label="True slope",color="#197388")
ax[1].plot(aa,-2*(aa-.5)+SLOPE_EPS*SLOPE_FREQ*np.cos(SLOPE_FREQ*aa),label="Approximate slope",color="#d26c3b")
ax[1].axvline(SLOPE_A,color="#777777",ls="--");ax[1].axhline(0,color="#999999",lw=.8)
ax[1].set(xlabel="Action a",ylabel="dQ/da",title=f"At a={SLOPE_A:g}, the two slopes have opposite signs")
ax[1].legend()
save_plot(fig,"04-critic-slope.png")

# %% [markdown]
# ## 8. 兩筆 replay，完整做一次 DDPG 更新
# mu_theta(s)=theta*s；Q_w(s,a)=w0+ws*s+wa*a+waa*a^2。
# 先用 target actor 與 target critic 算 y，再更新 critic，再沿更新後的 critic 求 actor 梯度，最後 Polyak 更新兩份 target。
# critic loss 使用 0.5×mean((Q−y)^2)，方便手算。完整神經網路訓練則使用標準 MSE。
# 第二筆轉移為真正 terminal，future 項乘以零。

# %%
MANUAL_S=torch.tensor([.5,-.5])
MANUAL_A=torch.tensor([.1,-.4])
MANUAL_R=torch.tensor([.2,-.3])
MANUAL_NEXT=torch.tensor([.25,0.])
MANUAL_DONE=torch.tensor([0.,1.])
MANUAL_GAMMA=.9
MANUAL_CRITIC_LR=.1
MANUAL_ACTOR_LR=.1
MANUAL_TAU=.2
manual_theta=torch.tensor(.4,requires_grad=True)
manual_w=torch.tensor([.2,.5,1.,-.5],requires_grad=True)
target_theta=torch.tensor(.3)
target_w=torch.tensor([.1,.4,.8,-.25])
def polynomial_q(w,s,a):
    return w[0]+w[1]*s+w[2]*a+w[3]*a*a
with torch.no_grad():
    target_actions=target_theta*MANUAL_NEXT
    future_q=polynomial_q(target_w,MANUAL_NEXT,target_actions)
    y=MANUAL_R+MANUAL_GAMMA*(1-MANUAL_DONE)*future_q
prediction=polynomial_q(manual_w,MANUAL_S,MANUAL_A)
loss=.5*((prediction-y)**2).mean()
gw=torch.autograd.grad(loss,manual_w)[0]
w_after=(manual_w-MANUAL_CRITIC_LR*gw).detach()
actor_actions=manual_theta*MANUAL_S
actor_objective=polynomial_q(w_after,MANUAL_S,actor_actions).mean()
gtheta=torch.autograd.grad(actor_objective,manual_theta)[0]
theta_after=(manual_theta+MANUAL_ACTOR_LR*gtheta).detach()
new_target_theta=MANUAL_TAU*theta_after+(1-MANUAL_TAU)*target_theta
new_target_w=MANUAL_TAU*w_after+(1-MANUAL_TAU)*target_w
analytic_gw=((prediction.detach()-y)[:,None]*torch.stack([torch.ones_like(MANUAL_S),MANUAL_S,MANUAL_A,MANUAL_A**2],1)).mean(0)
analytic_gtheta=((w_after[2]+2*w_after[3]*actor_actions.detach())*MANUAL_S).mean()
assert torch.allclose(gw,analytic_gw)
assert torch.allclose(gtheta,analytic_gtheta)
results["ddpg_manual"]={"states":MANUAL_S.tolist(),"replay_actions":MANUAL_A.tolist(),
    "rewards":MANUAL_R.tolist(),"next_states":MANUAL_NEXT.tolist(),"terminal":MANUAL_DONE.tolist(),
    "gamma":MANUAL_GAMMA,"critic_lr":MANUAL_CRITIC_LR,"actor_lr":MANUAL_ACTOR_LR,"tau":MANUAL_TAU,
    "theta_before":float(manual_theta.detach()),"w_before":manual_w.detach().tolist(),
    "target_theta_before":float(target_theta),"target_w_before":target_w.tolist(),
    "target_actions":target_actions.tolist(),"future_q":future_q.tolist(),"y":y.tolist(),
    "predictions":prediction.detach().tolist(),"half_mean_square_loss":float(loss.detach()),
    "critic_gradient":gw.tolist(),"w_after":w_after.tolist(),"actor_current_actions":actor_actions.detach().tolist(),
    "actor_ascent_gradient_after_critic":float(gtheta),"theta_after":float(theta_after),
    "target_theta_after":float(new_target_theta),"target_w_after":new_target_w.tolist(),
    "target_requires_grad":y.requires_grad}
show_json(results["ddpg_manual"])

# %% [markdown]
# ## 9. 同一批資料，兩個 loss 讀取的 action
# 左圖讓 replay action 和當前 actor action 並列；右圖顯示共享參數更新後，兩筆預測各自移動多少。

# %%
updated_predictions=polynomial_q(w_after,MANUAL_S,MANUAL_A).numpy()
results["ddpg_manual"]["predictions_after_critic"]=updated_predictions.tolist()
results["ddpg_manual"]["half_mse_after_critic"]=float(.5*np.mean((updated_predictions-y.numpy())**2))
fig,ax=plt.subplots(1,2,figsize=(10.7,4.2),layout="constrained")
x=np.arange(2)
ax[0].bar(x-.16,MANUAL_A.numpy(),.3,label="Stored behavior action",color="#d26c3b")
ax[0].bar(x+.16,actor_actions.detach().numpy(),.3,label="Current actor action",color="#197388")
ax[0].axhline(0,color="#999999",lw=.8)
ax[0].set(xticks=x,xticklabels=["s=0.5","s=-0.5"],ylabel="Action",title="Critic reads stored a; actor computes mu(s)")
ax[0].legend(fontsize=9)
for vals,label,color,offset in [(prediction.detach().numpy(),"Before Q","#888888",-.22),(updated_predictions,"After Q","#197388",0),(y.numpy(),"Fixed target","#d26c3b",.22)]:
    ax[1].bar(x+offset,vals,.21,label=label,color=color)
ax[1].set(xticks=x,xticklabels=["Nonterminal","Terminal"],ylabel="Q or target y",title="The terminal target is the observed reward")
ax[1].legend(fontsize=9)
save_plot(fig,"05-ddpg-one-update.png")

# %% [markdown]
# ## 10. Hard copy 與 Polyak：target 什麼時候移動？
# 原課每 C 步複製一次；DDPG 原論文每步做 tau*online+(1−tau)*target。
# 這裡把 online 固定為 1、target 起點為 0，讓兩種更新的步伐直接看得見。

# %%
TARGET_TAU=.1
TARGET_COPY_EVERY=5
TARGET_STEPS=20
soft=[0.];hard=[0.]
for k in range(1,TARGET_STEPS+1):
    soft.append(TARGET_TAU+(1-TARGET_TAU)*soft[-1])
    hard.append(1. if k%TARGET_COPY_EVERY==0 else hard[-1])
results["target_tracking"]={"tau":TARGET_TAU,"copy_every":TARGET_COPY_EVERY,
    "online_value":1.,"soft":soft,"hard":hard,
    "soft_after_10":soft[10] if TARGET_STEPS>=10 else None}
assert np.allclose(soft,1-(1-TARGET_TAU)**np.arange(TARGET_STEPS+1))
fig,ax=plt.subplots(figsize=(9.6,4.1),layout="constrained")
ax.axhline(1,color="#999999",ls="--",label="Online = 1")
ax.step(range(TARGET_STEPS+1),hard,where="post",label=f"Hard copy every {TARGET_COPY_EVERY}",color="#d26c3b")
ax.plot(soft,marker="o",ms=3,label=f"Polyak tau={TARGET_TAU:g}",color="#197388")
ax.set(xlabel="Update count",ylabel="Target parameter",title="Both actor and critic targets follow their online networks",ylim=(-.03,1.08))
ax.legend();ax.grid(alpha=.2)
save_plot(fig,"06-target-tracking.png")
show_json(results["target_tracking"])

# %% [markdown]
# ## 11. 準備真正的控制環境
# x_next=0.75*x+0.5*a，reward=−(x_next^2+0.05*a^2)，每局 12 步；action 範圍 [−1,1]。
# 觀察包含 x 和 remaining_steps/12，所以有限局長是狀態的一部分。
# 訓練從 [−0.6,0.6] 均勻抽初始 x。評估使用固定 41 個起點，全程沒有探索雜訊。
# 參考控制器用已知的環境方程做有限期二次規劃遞迴；它的數值用於讀結果，訓練資料只來自環境互動。

# %%
TRAIN={"seed":23,"steps":6500,"warmup":400,"horizon":12,"gamma":.95,"tau":.02,
    "batch":64,"actor_lr":.001,"critic_lr":.002,"actor_width":32,"critic_width":64,
    "replay_capacity":10000,"noise_start":.25,"noise_end":.06,"reset_limit":.6,
    "dynamics_a":.75,"dynamics_b":.5,"action_cost":.05,"eval_every":500}
EVAL_STARTS=np.linspace(-TRAIN["reset_limit"],TRAIN["reset_limit"],41)
def transition(x,a):
    nx=TRAIN["dynamics_a"]*np.asarray(x)+TRAIN["dynamics_b"]*np.asarray(a)
    return nx,-(nx**2+TRAIN["action_cost"]*np.asarray(a)**2)
reference_p=[0.];reference_k=[0.]
for h in range(1,TRAIN["horizon"]+1):
    c=1+TRAIN["gamma"]*reference_p[-1]
    den=TRAIN["action_cost"]+TRAIN["dynamics_b"]**2*c
    reference_k.append(TRAIN["dynamics_a"]*TRAIN["dynamics_b"]*c/den)
    reference_p.append(TRAIN["dynamics_a"]**2*c*TRAIN["action_cost"]/den)
def evaluate(policy,starts=None):
    initial=EVAL_STARTS if starts is None else np.asarray(starts,dtype=float)
    x=initial.copy();returns=np.zeros_like(x);states=[x.copy()];actions_list=[]
    for t in range(TRAIN["horizon"]):
        obs=np.column_stack([x,np.full_like(x,(TRAIN["horizon"]-t)/TRAIN["horizon"])])
        if isinstance(policy,nn.Module):
            with torch.no_grad():
                a=policy(torch.tensor(obs,dtype=torch.float32)).numpy().ravel()
        else:
            a=np.asarray(policy(x,TRAIN["horizon"]-t))
        nx,r=transition(x,a)
        returns+=TRAIN["gamma"]**t*r
        x=nx;states.append(x.copy());actions_list.append(a.copy())
    return {"mean":float(returns.mean()),"per_start":returns.tolist(),
        "states":np.asarray(states).tolist(),"actions":np.asarray(actions_list).tolist()}
reference_eval=evaluate(lambda x,h:np.clip(-reference_k[h]*x,-1,1))
zero_eval=evaluate(lambda x,h:np.zeros_like(x))
reference_actions=np.array(reference_eval["actions"])
results["control_reference"]={"P":reference_p,"K":reference_k,"starts":EVAL_STARTS.tolist(),
    "reference_mean_return":reference_eval["mean"],"zero_mean_return":zero_eval["mean"],
    "reference_max_absolute_action":float(np.max(np.abs(reference_actions))),
    "unconstrained_reference_cost":float(-reference_p[-1]*np.mean(EVAL_STARTS**2))}
show_json(results["control_reference"])

# %% [markdown]
# ## 12. 兩個 online network，加上各自的 target 副本
# actor 輸出 tanh，critic 接 (state, action)。兩者最後一層從小權重起步。
# target 參數先完整複製，再以 TRAIN["tau"] 緩慢跟上。actor／critic 的參數數量從實際模型取得。

# %%
class ControlActor(nn.Module):
    def __init__(self):
        super().__init__();w=TRAIN["actor_width"]
        self.net=nn.Sequential(nn.Linear(2,w,dtype=torch.float32),nn.ReLU(),
            nn.Linear(w,w,dtype=torch.float32),nn.ReLU(),nn.Linear(w,1,dtype=torch.float32),nn.Tanh())
        nn.init.uniform_(self.net[-2].weight,-.003,.003)
        nn.init.zeros_(self.net[-2].bias)
    def forward(self,s):
        return self.net(s)
class ControlCritic(nn.Module):
    def __init__(self):
        super().__init__();w=TRAIN["critic_width"]
        self.net=nn.Sequential(nn.Linear(3,w,dtype=torch.float32),nn.ReLU(),
            nn.Linear(w,w,dtype=torch.float32),nn.ReLU(),nn.Linear(w,1,dtype=torch.float32))
        nn.init.uniform_(self.net[-1].weight,-.003,.003)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,s,a):
        return self.net(torch.cat([s,a],-1))
print("Networks prepared; dimensions are controlled by TRAIN.")

# %% [markdown]
# ## 13. Replay → critic → actor → 兩個 target
# 前 400 步均勻抽 action，之後使用 actor+Gaussian noise，再裁切到 [−1,1]。
# 先做 critic MSE 更新；actor 更新時凍結 critic 權重，保留 Q 對 action 的導數。
# 每個步驟都記錄實際互動次數。評估另用固定起點，不寫進 replay。

# %%
def train_ddpg():
    torch.manual_seed(TRAIN["seed"])
    rng=np.random.default_rng(TRAIN["seed"])
    actor=ControlActor();critic=ControlCritic()
    target_actor=copy.deepcopy(actor);target_critic=copy.deepcopy(critic)
    for network in [target_actor,target_critic]:
        for parameter in network.parameters():
            parameter.requires_grad_(False)
    actor_optimizer=torch.optim.Adam(actor.parameters(),lr=TRAIN["actor_lr"])
    critic_optimizer=torch.optim.Adam(critic.parameters(),lr=TRAIN["critic_lr"])
    buffer=[]
    history=[{"step":0,**{k:v for k,v in evaluate(actor).items() if k in ["mean","per_start"]}}]
    x=float(rng.uniform(-TRAIN["reset_limit"],TRAIN["reset_limit"]))
    t=0;completed_episodes=0;first_batch=None;last_losses=None
    started=time.perf_counter()
    for step in range(1,TRAIN["steps"]+1):
        obs=np.array([x,(TRAIN["horizon"]-t)/TRAIN["horizon"]],dtype=np.float32)
        sigma=TRAIN["noise_start"]+(TRAIN["noise_end"]-TRAIN["noise_start"])*(step-1)/max(1,TRAIN["steps"]-1)
        if step<=TRAIN["warmup"]:
            action=float(rng.uniform(-1,1))
        else:
            with torch.no_grad():
                action=float(actor(torch.tensor(obs)).item())
            action=float(np.clip(action+rng.normal(0,sigma),-1,1))
        next_x,reward=transition(x,action)
        next_x=float(next_x);reward=float(reward)
        terminal=t+1==TRAIN["horizon"]
        next_obs=np.array([next_x,(TRAIN["horizon"]-t-1)/TRAIN["horizon"]],dtype=np.float32)
        row=(obs,np.array([action],dtype=np.float32),reward,next_obs,float(terminal))
        if len(buffer)<TRAIN["replay_capacity"]:
            buffer.append(row)
        else:
            buffer[(step-1)%TRAIN["replay_capacity"]]=row
        if step>TRAIN["warmup"]:
            indices=rng.integers(0,len(buffer),TRAIN["batch"])
            states=torch.tensor(np.stack([buffer[i][0] for i in indices]))
            actions=torch.tensor(np.stack([buffer[i][1] for i in indices]))
            rewards=torch.tensor([[buffer[i][2]] for i in indices],dtype=torch.float32)
            next_states=torch.tensor(np.stack([buffer[i][3] for i in indices]))
            terminals=torch.tensor([[buffer[i][4]] for i in indices],dtype=torch.float32)
            with torch.no_grad():
                targets=rewards+TRAIN["gamma"]*(1-terminals)*target_critic(next_states,target_actor(next_states))
            predictions=critic(states,actions)
            critic_loss=((predictions-targets)**2).mean()
            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_grad_norm=float(torch.sqrt(sum((p.grad**2).sum() for p in critic.parameters())))
            critic_optimizer.step()
            for parameter in critic.parameters():
                parameter.requires_grad_(False)
            actor_loss=-critic(states,actor(states)).mean()
            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_grad_norm=float(torch.sqrt(sum((p.grad**2).sum() for p in actor.parameters())))
            actor_optimizer.step()
            for parameter in critic.parameters():
                parameter.requires_grad_(True)
            with torch.no_grad():
                for parameter,target in zip(actor.parameters(),target_actor.parameters()):
                    target.lerp_(parameter,TRAIN["tau"])
                for parameter,target in zip(critic.parameters(),target_critic.parameters()):
                    target.lerp_(parameter,TRAIN["tau"])
            last_losses={"critic_mse":float(critic_loss.detach()),"actor_negative_mean_q":float(actor_loss.detach()),
                "critic_gradient_norm":critic_grad_norm,"actor_gradient_norm":actor_grad_norm}
            if first_batch is None:
                first_batch={"environment_step":step,"indices":indices.tolist(),"states":states.tolist(),
                    "stored_actions":actions.tolist(),"rewards":rewards.tolist(),"next_states":next_states.tolist(),
                    "terminal":terminals.tolist(),"target":targets.tolist(),"predicted_before_update":predictions.detach().tolist(),
                    "target_requires_grad":targets.requires_grad,**last_losses}
        if terminal:
            completed_episodes+=1
            x=float(rng.uniform(-TRAIN["reset_limit"],TRAIN["reset_limit"]));t=0
        else:
            x=next_x;t+=1
        if step%TRAIN["eval_every"]==0 or step==TRAIN["steps"]:
            ev=evaluate(actor)
            history.append({"step":step,"mean":ev["mean"],"per_start":ev["per_start"]})
            print(f"{step:5d} interactions: evaluation return {ev['mean']:.9f}",flush=True)
    training={"config":dict(TRAIN),"environment_steps":TRAIN["steps"],
        "completed_episodes":completed_episodes,"unfinished_episode_steps":t,
        "gradient_updates":max(0,TRAIN["steps"]-TRAIN["warmup"]),
        "replay_rows":len(buffer),"actor_parameters":sum(p.numel() for p in actor.parameters()),
        "critic_parameters":sum(p.numel() for p in critic.parameters()),
        "history":history,"first_batch":first_batch,"last_losses":last_losses,
        "elapsed_seconds":time.perf_counter()-started}
    return actor,critic,training
print("DDPG loop is ready.")

# %% [markdown]
# ## 14. 執行 6,500 次互動，保留整條評估曲線
# 固定 seed=23、41 個評估起點。最後一次與中間每次評估都會保存。
# 想觀察探索量的影響，可以只改 TRAIN 的 noise_start/noise_end，再重新跑第 11 節之後的格子。

# %%
trained_actor,trained_critic,training=train_ddpg()
final_eval=evaluate(trained_actor)
initial_obs=torch.tensor(np.column_stack([EVAL_STARTS,np.ones_like(EVAL_STARTS)]),dtype=torch.float32)
with torch.no_grad():
    initial_actions=trained_actor(initial_obs)
    predicted_return=trained_critic(initial_obs,initial_actions).numpy().ravel()
actual_return=np.array(final_eval["per_start"])
training["final_mean_return"]=final_eval["mean"]
training["zero_mean_return"]=zero_eval["mean"]
training["reference_mean_return"]=reference_eval["mean"]
training["evaluation"]={"starts":EVAL_STARTS.tolist(),"actor_actions":initial_actions.numpy().ravel().tolist(),
    "predicted_q":predicted_return.tolist(),"actual_return":actual_return.tolist(),
    "value_rmse":float(np.sqrt(np.mean((predicted_return-actual_return)**2))),
    "mean_q_minus_return":float(np.mean(predicted_return-actual_return))}
results["ddpg_training"]=training
show_json({k:v for k,v in training.items() if k not in ["history","first_batch","evaluation"]})
show_json({k:v for k,v in training["evaluation"].items() if k not in ["starts","actor_actions","predicted_q","actual_return"]})

# %% [markdown]
# ## 15. 評估曲線與最後的動作
# 左圖保留所有 checkpoint。右圖看同一個剩餘步數下，actor 對不同初始位置給出的力道。

# %%
fig,ax=plt.subplots(1,2,figsize=(11.2,4.4),layout="constrained")
ax[0].plot([h["step"] for h in training["history"]],[h["mean"] for h in training["history"]],
    marker="o",ms=3,color="#197388",label="DDPG, fixed 41 starts")
ax[0].axhline(reference_eval["mean"],ls="--",color="#d26c3b",label="Model-based reference")
ax[0].axhline(zero_eval["mean"],ls=":",color="#888888",label="Zero action")
ax[0].set(xlabel="Environment interactions",ylabel="Mean discounted return",title="All evaluations, without exploration noise")
ax[0].legend(fontsize=9);ax[0].grid(alpha=.2)
ax[1].plot(EVAL_STARTS,initial_actions.numpy().ravel(),color="#197388",label="Learned actor")
ax[1].plot(EVAL_STARTS,-reference_k[-1]*EVAL_STARTS,ls="--",color="#d26c3b",label="Reference first action")
ax[1].set(xlabel="Initial position x",ylabel="Action",title=f"Actions with {TRAIN['horizon']} steps remaining")
ax[1].legend(fontsize=9);ax[1].grid(alpha=.2)
save_plot(fig,"07-ddpg-training.png")

# %% [markdown]
# ## 16. 把回報真的走完，再跟 critic 比
# 左圖從五個位置出發，逐步畫出 actor 控制後的位置；右圖比較相同起點的 Q(s,mu(s)) 和實際折扣回報。
# 這個環境的轉移是確定的，評估也關閉探索，所以一個起點可直接走完得到該策略的回報。

# %%
display_starts=np.linspace(-TRAIN["reset_limit"],TRAIN["reset_limit"],5)
trajectories=evaluate(trained_actor,display_starts)
training["display_trajectories"]={"starts":display_starts.tolist(),**trajectories}
fig,ax=plt.subplots(1,2,figsize=(11.2,4.4),layout="constrained")
xs=np.array(trajectories["states"])
for i,x0 in enumerate(display_starts):
    ax[0].plot(range(TRAIN["horizon"]+1),xs[:,i],marker="o",ms=3,label=f"x0={x0:g}")
ax[0].axhline(0,color="#999999",lw=.8)
ax[0].set(xlabel="Step within the episode",ylabel="Position x",title="The same learned actor from five starts")
ax[0].legend(fontsize=9);ax[0].grid(alpha=.2)
ax[1].plot(EVAL_STARTS,actual_return,label="Actual discounted return",color="#197388")
ax[1].plot(EVAL_STARTS,predicted_return,label="Critic Q(s, mu(s))",color="#d26c3b")
ax[1].set(xlabel="Initial position x",ylabel="Value or return",
    title=f"Critic value RMSE = {training['evaluation']['value_rmse']:.5f}")
ax[1].legend(fontsize=9);ax[1].grid(alpha=.2)
save_plot(fig,"08-control-and-critic.png")

# %% [markdown]
# ## 17. 保存結果，再改一項設定
# - ENTROPY_BETA：改成 0.05，預測最適 p 和 p=0.99 時的更新方向。
# - STALE_GLOBAL：改成 0.8，觀察舊梯度與當前梯度是否同方向。
# - DPG_CENTRES：改第二個中心，讓共享 theta 的兩個樣本提出不同更新方向。
# - MANUAL_DONE：把第一筆也設成 1，重算兩個 target。
# - TRAIN["noise_start"] / TRAIN["noise_end"]：改探索幅度，重新比較同一組固定起點。
#
# figures、results 與權重都取自這次執行。網路寬度、局長及訓練步數也集中在 TRAIN。

# %%
results["figures"]=["assets/figures/a3c-ddpg-2018/"+name for name in [
    "01-entropy.png","02-stale-gradient.png","03-dpg-chain.png","04-critic-slope.png",
    "05-ddpg-one-update.png","06-target-tracking.png","07-ddpg-training.png","08-control-and-critic.png"]]
torch.save(trained_actor.state_dict(),OUT/"actor.pt")
torch.save(trained_critic.state_dict(),OUT/"critic.pt")
(OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("Saved:",(OUT/"results.json").relative_to(ROOT).as_posix())
