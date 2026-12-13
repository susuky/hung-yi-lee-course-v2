# %% [markdown]
# # 稀疏獎勵：把練習起點與子目標做成程式
# 對照 2018 DRL Lecture 7。依序跑 UNREAL 輔助損失、反向課程、2018 HierQ，
# 再用 2019 HAC 的獎勵慣例逐欄計算 replay。所有實驗只用 CPU。
# results.json 寫入 experiments/output/sparse-reward-curriculum2018；
# 圖片寫入 assets/diagrams/sparse-reward-curriculum-2018。
# %% 
from pathlib import Path
import json, time, copy, sys, platform
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from io import BytesIO

ROOT = Path.cwd()
if not (ROOT / "content").exists():
    ROOT = ROOT.parent
OUT = ROOT / "experiments/output/sparse-reward-curriculum2018"
FIG = ROOT / "assets/diagrams/sparse-reward-curriculum-2018"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
torch.manual_seed(2018)
np.set_printoptions(precision=6, suppress=True)
RUN_STARTED = time.monotonic()
CONFIG = {"curriculum_states": 41, "curriculum_horizon": 80,
          "curriculum_budget": 400000, "curriculum_seeds": list(range(8)),
          "hierarchy_states": 9, "hierarchy_budget": 2500,
          "hierarchy_seeds": list(range(16)),
          "device": "cpu"}
VERSIONS = {"python": platform.python_version(), "numpy": np.__version__,
            "torch": torch.__version__, "matplotlib": matplotlib.__version__}
print(VERSIONS)
print(CONFIG)

def save_plot(fig, name):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    Image.open(buf).convert("RGB").save(FIG / (name + ".webp"), quality=94)
    plt.close(fig)
    if "ipykernel" in sys.modules:
        from IPython.display import Image as NotebookImage, display
        display(NotebookImage(data=buf.getvalue(), format="png"))

# %% [markdown]
# ## 1. 同一個 encoder，三種額外練習
# 8×8 RGB 圖切成 2×2 格，每格 4×4 像素。模型是小型全連接版本；
# 原 UNREAL 使用 CNN-LSTM 與 20×20 的 pixel-control 區域。
# actor、value、pixel-control、reward-prediction 各有獨立輸出頭。
# %%
class TinyAuxAgent(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(3*8*8, 16), nn.Tanh())
        self.actor = nn.Linear(16, 2)
        self.value = nn.Linear(16, 1)
        self.pixel = nn.Linear(16, 2*2*2)
        self.reward_predictor = nn.Linear(3*16, 3)

    def encode(self, x):
        return self.encoder(x)

    def pixel_q(self, x):
        return self.pixel(self.encode(x)).reshape(-1, 2, 2, 2)

    def predict_reward(self, last_three):
        b = last_three.shape[0]
        encoded = self.encode(last_three.reshape(b*3, 3, 8, 8))
        return self.reward_predictor(encoded.reshape(b, 3*16))

agent = TinyAuxAgent()
batch = torch.rand(12, 3, 3, 8, 8)
current = batch[:, -1]
next_frame = (current + torch.linspace(-0.12, 0.12, 3*8*8).reshape(1,3,8,8)).clamp(0,1)
# 每個 4×4 區域對 RGB 三通道取絕對變化平均。
pixel_reward = (next_frame-current).abs().reshape(12,3,2,4,2,4).mean((1,3,5))
actions = torch.tensor([0,1]*6)
external_reward = torch.tensor([0,0,0,0,0,0,1,1,1,-1,-1,-1], dtype=torch.float32)
reward_class = torch.tensor([0,0,0,0,0,0,1,1,1,2,2,2])
# 取樣構成：zero = 6 / 12；nonzero = 6 / 12，正負各 3 是本例設定。
frozen_pixel_target = pixel_reward + 0.9*agent.pixel_q(next_frame).detach().max(1).values
frozen_value_target = external_reward + 0.9*agent.value(agent.encode(next_frame)).detach().squeeze(1)
print("pixel reward of first image:\n", pixel_reward[0])
print("reward classes:", torch.bincount(reward_class).tolist())

# %% [markdown]
# ## 2. 直接問 autograd：梯度流向哪裡？
# value replay 用環境分數；pixel control 用影像變化；reward prediction 猜環境獎勵類別。
# 頭部沒有梯度時記為 None，共用 encoder 的梯度則以 L2 norm 記錄。
# %%
def auxiliary_losses(model):
    q = model.pixel_q(current)
    chosen_q = q[torch.arange(len(current)), actions]
    return {
        "pixel_control": F.mse_loss(chosen_q, frozen_pixel_target),
        "reward_prediction": F.cross_entropy(model.predict_reward(batch), reward_class),
        "value_replay": F.mse_loss(model.value(model.encode(current)).squeeze(1), frozen_value_target)
    }

def group_gradient_norm(model, prefix):
    grads = [p.grad for name, p in model.named_parameters()
             if name.startswith(prefix) and p.grad is not None]
    return None if not grads else float(torch.sqrt(sum((g*g).sum() for g in grads)))

gradient_routes = {}
for loss_name in ["pixel_control", "reward_prediction", "value_replay"]:
    agent.zero_grad(set_to_none=True)
    auxiliary_losses(agent)[loss_name].backward()
    gradient_routes[loss_name] = {
        name: group_gradient_norm(agent, name)
        for name in ["encoder", "actor", "value", "pixel", "reward_predictor"]
    }
print(json.dumps(gradient_routes, indent=2))
before_actor = [p.detach().clone() for p in agent.actor.parameters()]
before_logits = agent.actor(agent.encode(current)).detach().clone()
single_update = torch.optim.SGD(agent.parameters(), lr=0.02)
single_update.zero_grad(set_to_none=True)
auxiliary_losses(agent)["pixel_control"].backward()
single_update.step()
actor_parameter_delta = max(float((p.detach()-old).abs().max()) for p,old in zip(agent.actor.parameters(),before_actor))
policy_logit_delta = float((agent.actor(agent.encode(current)).detach()-before_logits).abs().max())
print("actor parameter maximum change:", actor_parameter_delta)
print("policy logit maximum change:", policy_logit_delta)

# %% [markdown]
# ## 3. 實際訓練輔助損失
# 固定 targets，觀察三個損失 120 次 Adam 更新。這個小樣本用來看梯度與共享表徵。
# %%
optim = torch.optim.Adam(agent.parameters(), lr=0.005)
aux_history = []
for step in range(121):
    losses = auxiliary_losses(agent)
    aux_history.append({"step":step, **{k:float(v.detach()) for k,v in losses.items()}})
    if step < 120:
        optim.zero_grad(set_to_none=True)
        sum(losses.values()).backward()
        optim.step()
unreal = {
    "seed":2018, "model":"8x8 RGB -> 16-dimensional shared encoder; independent heads",
    "parameters":sum(p.numel() for p in agent.parameters()),
    "reward_class_counts":torch.bincount(reward_class).tolist(),
    "external_reward_sum":float(external_reward.sum()),
    "first_pixel_reward":pixel_reward[0].tolist(),
    "first_pixel_target":frozen_pixel_target[0].tolist(),
    "first_value_target":float(frozen_value_target[0]),
    "gradient_routes":gradient_routes,
    "actor_parameter_max_delta":actor_parameter_delta,
    "policy_logit_max_delta":policy_logit_delta,
    "loss_history":aux_history
}
fig, ax = plt.subplots(1,2,figsize=(10.8,4.0),gridspec_kw={"width_ratios":[1.3,1]})
for k in ["pixel_control","reward_prediction","value_replay"]:
    ax[0].plot([r["step"] for r in aux_history],[r[k] for r in aux_history],label=k.replace("_"," "))
ax[0].set(xlabel="Auxiliary updates",ylabel="Loss",yscale="log",title="Shared features learn from three losses")
ax[0].legend(fontsize=8); ax[0].grid(alpha=.2)
names=["encoder","actor","value","pixel","reward_predictor"]
matrix=np.array([[gradient_routes[k][n] is not None for n in names] for k in gradient_routes],dtype=int)
ax[1].imshow(matrix,cmap="Blues",vmin=0,vmax=1,aspect="auto")
ax[1].set_xticks(range(5),["encoder","actor","value","pixel","reward"],rotation=40,ha="right")
ax[1].set_yticks(range(3),["pixel control","reward prediction","value replay"])
for i in range(3):
    for j in range(5):
        ax[1].text(j,i,"gradient" if matrix[i,j] else "None",ha="center",va="center",color="white" if matrix[i,j] else "#444",fontsize=8)
ax[1].set_title("Which parameter group receives a gradient?")
fig.tight_layout()
save_plot(fig,"01-unreal-gradient-routes")
print({k:(aux_history[0][k],aux_history[-1][k]) for k in ["pixel_control","reward_prediction","value_replay"]})

# %% [markdown]
# ## 4. 40 步遠的目標：固定原始考試分布
# 狀態 0..40，40 是成功且終止的目標。左右動作、左端反射，最多 80 步。
# 原始評估起點均勻分布於 0..39；另外單列最遠起點 0。
# 動態規劃精確算出當前隨機策略在 80 步內成功的機率，評估不消耗訓練亂數。
# %%
def right_probability(theta):
    return 1/(1+np.exp(-theta))

def exact_success(theta, horizon=80):
    n=len(theta)
    p=right_probability(theta)
    v=np.zeros(n+1)
    v[n]=1.
    for _ in range(horizon):
        nxt=v.copy()
        nxt[:n]=p*v[1:] + (1-p)*v[np.maximum(np.arange(n)-1,0)]
        v=nxt
    return v

initial_exact=exact_success(np.zeros(40))
print("initial P(success | state 0):", initial_exact[0])
print("initial P(success | uniform original starts):", initial_exact[:-1].mean())

# %% [markdown]
# ## 5. 反向課程的完整訓練迴圈
# 每批凍結策略收樣本；baseline 只用前批資料。成功回報為 1，失敗為 0。
# SampleNearby 以隨機動作產生鄰近起點，這些步數也計入 400,000 步預算。
# 根據這批觀測成功率保留 [0.1,0.9] 的起點；更新後重用這份估計挑下一批。
# 最後一局若被預算截斷，記為 censored，不拿未完整的結果當失敗更新。
# %%
def train_curriculum(mode, seed, n=40, horizon=80, budget=400000, lr=1., batch_size=96):
    rng=np.random.default_rng(seed)
    theta=np.zeros(n)
    baseline=np.zeros(n+1)
    good=[n]
    old=[n]
    cost=0
    rollout_steps=0
    generation_steps=0
    episodes=0
    successes=0
    censored=0
    history=[]
    start_counts=np.zeros(n+1,int)
    iteration=0
    stop_reason="budget"
    while cost<budget:
        iteration+=1
        if mode=="reverse":
            pool=list(good)
            while len(pool)<120 and cost<budget:
                state=int(rng.choice(pool))
                for _ in range(8):
                    if cost>=budget:
                        break
                    state=int(np.clip(state+(-1 if rng.random()<.5 else 1),0,n))
                    pool.append(state)
                    cost+=1
                    generation_steps+=1
            if cost>=budget:
                stop_reason="budget_during_start_generation"
                break
            candidates=rng.choice(pool,16).tolist()+rng.choice(old,8).tolist()
            starts=np.repeat(candidates,4)
            rng.shuffle(starts)
        elif mode=="uniform":
            starts=rng.integers(0,n,size=batch_size)
        else:
            starts=np.zeros(batch_size,int)
        probabilities=right_probability(theta)
        gradient=np.zeros(n)
        rewards_by_start={}
        used=0
        sampled_starts=[]
        batch_returns=[]
        for start in starts:
            if cost>=budget:
                break
            state=int(start)
            states=[]
            actions_list=[]
            for _ in range(horizon):
                if state==n or cost>=budget:
                    break
                action=int(rng.random()<probabilities[state])
                states.append(state)
                actions_list.append(action)
                state=max(0,state+(1 if action else -1))
                cost+=1
                rollout_steps+=1
            complete=(state==n or len(states)==horizon)
            if not complete:
                censored+=1
                break
            reward=float(state==n)
            episodes+=1
            successes+=int(reward)
            used+=1
            start_counts[start]+=1
            sampled_starts.append(int(start))
            batch_returns.append(reward)
            rewards_by_start.setdefault(int(start),[]).append(reward)
            if states:
                score=np.array(actions_list)-probabilities[states]
                np.add.at(gradient,states,score*(reward-baseline[start]))
        if used:
            theta+=lr*gradient/used
        # after policy update, update EMA for use in the next batch
        for start,rewards in rewards_by_start.items():
            baseline[start]=.8*baseline[start]+.2*np.mean(rewards)
        values=exact_success(theta,horizon)
        selected=[s for s,rewards in rewards_by_start.items() if .1<=np.mean(rewards)<=.9]
        history.append({
            "iteration":iteration, "cost":cost, "rollout_steps":rollout_steps,
            "generation_steps":generation_steps,
            "p_left":float(values[0]), "p_uniform":float(values[:-1].mean()),
            "batch_success":float(np.mean(batch_returns)) if batch_returns else None,
            "start_mean":float(np.mean(sampled_starts)) if sampled_starts else None,
            "good":selected, "sample_success_by_start":{str(s):float(np.mean(v)) for s,v in rewards_by_start.items()},
            "policy_right_before_update":probabilities.tolist()
        })
        if mode=="reverse":
            good=selected
            old.extend(selected)
            if not good and cost<budget:
                stop_reason="no_sampled_intermediate_starts"
                break
    values=exact_success(theta,horizon)
    return {
        "mode":mode, "seed":seed, "episodes":episodes, "successes":successes,
        "cost":cost, "rollout_steps":rollout_steps, "generation_steps":generation_steps,
        "censored":censored, "iterations":iteration, "stop_reason":stop_reason,
        "p_left":float(values[0]), "p_uniform":float(values[:-1].mean()),
        "right":right_probability(theta).tolist(), "exact_by_start":values.tolist(),
        "counts":start_counts.tolist(), "history":history
    }

# %% [markdown]
# ## 6. 三種起點策略，各跑 8 個固定 seed
# fixed 每次從最左端出發；uniform 從原始起點分布出發；reverse 從目標附近向外擴展。
# 先保留全部結果，再算跨 seed 的平均、標準差與範圍。
# %%
curriculum_rows=[
    train_curriculum(mode, seed, budget=CONFIG["curriculum_budget"])
    for mode in ["fixed","uniform","reverse"]
    for seed in CONFIG["curriculum_seeds"]
]
curriculum_summary={}
for mode in ["fixed","uniform","reverse"]:
    rows=[r for r in curriculum_rows if r["mode"]==mode]
    curriculum_summary[mode]={}
    for key in ["p_left","p_uniform","cost","generation_steps","episodes","successes"]:
        vals=np.array([r[key] for r in rows],float)
        curriculum_summary[mode][key]={"mean":float(vals.mean()),"sd":float(vals.std(ddof=1)),
                                      "min":float(vals.min()),"max":float(vals.max())}
    curriculum_summary[mode]["stopped_without_intermediate"]=sum(r["stop_reason"]=="no_sampled_intermediate_starts" for r in rows)
print(json.dumps(curriculum_summary,indent=2))

# %% [markdown]
# ## 7. 看固定考試、最難起點，以及課程走到哪裡
# 曲線在已完成更新的步數上取值；提早停止的 run 保持最後策略，圖中不補訓練。
# %%
colors={"fixed":"#64748b","uniform":"#db7b25","reverse":"#167d9b"}
grid=np.arange(0,CONFIG["curriculum_budget"]+1,10000)
fig,ax=plt.subplots(1,2,figsize=(10.8,4.2))
for panel,key,initial,title in [(0,"p_uniform",float(initial_exact[:-1].mean()),"Uniform original starts"),
                                  (1,"p_left",float(initial_exact[0]),"Farthest start: state 0")]:
    for mode in ["fixed","uniform","reverse"]:
        curves=[]
        for row in curriculum_rows:
            if row["mode"]!=mode:
                continue
            times=np.array([0]+[x["cost"] for x in row["history"]])
            vals=np.array([initial]+[x[key] for x in row["history"]])
            indices=np.searchsorted(times,grid,side="right")-1
            curves.append(vals[indices])
        curves=np.array(curves)
        ax[panel].plot(grid,curves.mean(0),label=mode,color=colors[mode])
        ax[panel].fill_between(grid,curves.min(0),curves.max(0),color=colors[mode],alpha=.14)
    ax[panel].set(xlabel="Environment actions, including start generation",
                  ylabel="Exact success probability",title=title,ylim=(-.02,1.02))
    ax[panel].ticklabel_format(style="sci",axis="x",scilimits=(0,0))
    ax[panel].grid(alpha=.2)
ax[0].legend()
fig.suptitle("8 seeds: line = mean; band = minimum to maximum",fontsize=11)
fig.tight_layout()
save_plot(fig,"02-curriculum-fixed-evaluation")
fig,ax=plt.subplots(1,2,figsize=(10.8,4.2))
for mode in ["fixed","uniform","reverse"]:
    rows=[r for r in curriculum_rows if r["mode"]==mode]
    mean_counts=np.mean([r["counts"] for r in rows],axis=0)
    ax[0].plot(range(41),mean_counts,label=mode,color=colors[mode])
    ax[1].plot(range(40),np.mean([r["exact_by_start"][:-1] for r in rows],axis=0),
               label=mode,color=colors[mode])
ax[0].set(xlabel="Training start state (goal = 40)",ylabel="Completed episodes per seed",yscale="symlog",title="Which starting states were practiced?")
ax[1].set(xlabel="Evaluation start state",ylabel="Exact success probability",ylim=(-.02,1.02),title="Final policy on all original starts")
for a in ax:
    a.legend()
    a.grid(alpha=.2)
fig.tight_layout()
save_plot(fig,"03-curriculum-starts")

# %% [markdown]
# ## 8. 五格路徑：重現 2018 論文的更新波
# 這個案例固定每步往右，並讓高層每兩步結束一次動作。α=1、γ=0.9。
# 平層只學最後的目標；低層每次以所有目標重播，高層以實際抵達狀態作動作。
# %%
def low_goal_update(q, state, action, next_state, alpha=1., gamma=.9):
    updates=0
    n=q.shape[0]
    for goal in range(n):
        if state==goal:
            continue
        reward=float(next_state==goal)
        target=reward if reward else gamma*q[next_state,:,goal].max()
        q[state,action,goal]+=alpha*(target-q[state,action,goal])
        updates+=1
    return updates

def chain_case_study():
    flat=np.zeros((5,2))
    low=np.zeros((5,2,5))
    high=np.zeros((5,5,5))
    rows=[]
    trace=[]
    for episode in range(1,5):
        for state in range(4):
            next_state=state+1
            flat[state,1]=float(next_state==4)+(.9*flat[next_state].max() if next_state!=4 else 0)
            low_goal_update(low,state,1,next_state)
            if next_state in [2,4]:
                start=next_state-2
                reward=float(next_state==4)
                high[start,next_state,4]=reward+(.9*high[next_state,:,4].max() if next_state!=4 else 0)
            trace.append({"episode":episode,"step":state+1,"flat_start":float(flat[0,1]),
                          "high_start_to_middle":float(high[0,2,4]),
                          "low_start_to_middle":float(low[0,1,2]),
                          "low_middle_to_goal":float(low[2,1,4])})
        rows.append({"episode":episode,"flat_right_q":flat[:4,1].tolist(),
                     "high_start_to_middle":float(high[0,2,4]),
                     "low_start_to_middle":float(low[0,1,2]),
                     "low_middle_to_goal":float(low[2,1,4])})
    return {"rows":rows,"trace":trace}
chain_case=chain_case_study()
print(json.dumps(chain_case["rows"],indent=2))

# %% [markdown]
# ## 9. 九格路徑：讓 agent 自己挑動作
# 這次取消「永遠往右」設定。比較平層、平層加 all-goal replay、兩層 HierQ。
# 三者從 0 出發、目標 8；ε=0.2，α=1，γ=0.9。低層最多兩步完成子目標。
# 高層的可選子目標為其餘狀態，排除目前位置，避免零步的空動作。
# %%
def choose_greedy(values, rng, epsilon=0., candidates=None):
    candidates=np.arange(len(values)) if candidates is None else np.asarray(candidates)
    if rng.random()<epsilon:
        return int(rng.choice(candidates))
    maximum=values[candidates].max()
    tied=candidates[np.isclose(values[candidates],maximum,rtol=0,atol=1e-12)]
    return int(rng.choice(tied))

def evaluate_chain(mode, flat, low, high, n=9, horizon=80):
    # 固定的評估亂數與 50 回合；只在 Q 同值時隨機打破平手。
    rng=np.random.default_rng(91018)
    success=0
    steps_list=[]
    for _ in range(50):
        state=0
        steps=0
        while state!=n-1 and steps<horizon:
            if mode=="hierq":
                subgoal=choose_greedy(high[state,:,n-1],rng,candidates=[s for s in range(n) if s!=state])
                for _ in range(2):
                    action=choose_greedy(low[state,:,subgoal],rng)
                    state=int(np.clip(state+(1 if action else -1),0,n-1))
                    steps+=1
                    if state in [subgoal,n-1] or steps>=horizon:
                        break
            else:
                values=flat[state] if mode=="flat" else low[state,:,n-1]
                action=choose_greedy(values,rng)
                state=int(np.clip(state+(1 if action else -1),0,n-1))
                steps+=1
        success+=int(state==n-1)
        steps_list.append(steps)
    return {"success":success/50,"mean_steps":float(np.mean(steps_list))}

def train_hierq(mode,seed,n=9,budget=2500,epsilon=.2,alpha=1.,gamma=.9):
    rng=np.random.default_rng(seed)
    flat=np.zeros((n,2))
    low=np.zeros((n,2,n))
    high=np.zeros((n,n,n))
    state=0
    episode_steps=0
    cost=0
    scalar_updates=0
    successes=0
    completed=0
    next_eval=100
    records=[{"cost":0,**evaluate_chain(mode,flat,low,high,n)}]
    while cost<budget:
        if mode=="hierq":
            parent_start=state
            subgoal=choose_greedy(high[state,:,n-1],rng,epsilon,candidates=[s for s in range(n) if s!=state])
            for _ in range(2):
                action=choose_greedy(low[state,:,subgoal],rng,epsilon)
                nxt=int(np.clip(state+(1 if action else -1),0,n-1))
                scalar_updates+=low_goal_update(low,state,action,nxt,alpha,gamma)
                state=nxt
                cost+=1
                episode_steps+=1
                if state in [subgoal,n-1] or episode_steps>=80 or cost>=budget:
                    break
            reward=float(state==n-1)
            target=reward if reward else gamma*high[state,np.arange(n)!=state,n-1].max()
            high[parent_start,state,n-1]+=alpha*(target-high[parent_start,state,n-1])
            scalar_updates+=1
        else:
            action=choose_greedy(flat[state] if mode=="flat" else low[state,:,n-1],rng,epsilon)
            nxt=int(np.clip(state+(1 if action else -1),0,n-1))
            if mode=="flat":
                reward=float(nxt==n-1)
                target=reward if reward else gamma*flat[nxt].max()
                flat[state,action]+=alpha*(target-flat[state,action])
                scalar_updates+=1
            else:
                scalar_updates+=low_goal_update(low,state,action,nxt,alpha,gamma)
            state=nxt
            cost+=1
            episode_steps+=1
        if state==n-1 or episode_steps>=80:
            completed+=1
            successes+=int(state==n-1)
            state=0
            episode_steps=0
        if cost>=next_eval or cost>=budget:
            records.append({"cost":cost,**evaluate_chain(mode,flat,low,high,n)})
            next_eval+=100
    return {"mode":mode,"seed":seed,"cost":cost,"scalar_updates":scalar_updates,
            "completed_episodes":completed,"training_successes":successes,
            "final":records[-1],"history":records,
            "low_right_to_final":low[:-1,1,n-1].tolist() if mode!="flat" else flat[:-1,1].tolist(),
            "high_from_start_to_final_goal":high[0,:,n-1].tolist() if mode=="hierq" else None}

# %% [markdown]
# ## 10. 每個方法實跑 16 個 seed
# 除了互動步數，同時記錄 Q 表被更新的項目數，對照重播帶來的計算量。
# %%
hierarchy_rows=[
    train_hierq(mode,seed,budget=CONFIG["hierarchy_budget"])
    for mode in ["flat","flat_all_goals","hierq"]
    for seed in CONFIG["hierarchy_seeds"]
]
hierarchy_summary={}
for mode in ["flat","flat_all_goals","hierq"]:
    rows=[r for r in hierarchy_rows if r["mode"]==mode]
    first_full=[next((h["cost"] for h in r["history"] if h["success"]==1.),None) for r in rows]
    reached=[x for x in first_full if x is not None]
    hierarchy_summary[mode]={
        "final_success_mean":float(np.mean([r["final"]["success"] for r in rows])),
        "final_steps_mean":float(np.mean([r["final"]["mean_steps"] for r in rows])),
        "first_full_eval_median":float(np.median(reached)) if reached else None,
        "full_eval_runs":len(reached),
        "scalar_updates_mean":float(np.mean([r["scalar_updates"] for r in rows])),
        "training_successes_mean":float(np.mean([r["training_successes"] for r in rows])),
        "first_full_eval_by_seed":first_full
    }
print(json.dumps(hierarchy_summary,indent=2))

# %% [markdown]
# ## 11. 將更新波與實際探索放在一起
# 五格案例的兩層 Q 依各層動作計折扣，與平層四個動作的 Q 數值分開讀。
# %%
fig,ax=plt.subplots(1,2,figsize=(10.8,4.3),gridspec_kw={"width_ratios":[.85,1.15]})
heat=np.array([r["flat_right_q"] for r in chain_case["rows"]])
im=ax[0].imshow(heat,vmin=0,vmax=1,cmap="Blues",aspect="auto")
ax[0].set_xticks(range(4),["1→2","2→3","3→4","4→5"])
ax[0].set_yticks(range(4),["episode 1","episode 2","episode 3","episode 4"])
for i in range(4):
    for j in range(4):
        ax[0].text(j,i,f"{heat[i,j]:.3f}",ha="center",va="center",color="white" if heat[i,j]>.5 else "#444",fontsize=8)
ax[0].set_title("Flat Q: five-state rightward trace")
g=np.arange(0,2501,100)
for mode,color in [("flat","#64748b"),("flat_all_goals","#db7b25"),("hierq","#167d9b")]:
    curves=[]
    for row in hierarchy_rows:
        if row["mode"]!=mode:
            continue
        ts=np.array([h["cost"] for h in row["history"]])
        vals=np.array([h["success"] for h in row["history"]])
        curves.append(vals[np.searchsorted(ts,g,side="right")-1])
    curves=np.array(curves)
    ax[1].plot(g,curves.mean(0),color=color,label=mode.replace("_"," "),
               linewidth=3 if mode=="flat" else 1.8, linestyle="--" if mode=="flat_all_goals" else "-")
    ax[1].fill_between(g,curves.min(0),curves.max(0),color=color,alpha=.12)
ax[1].set(xlabel="Training environment actions",ylabel="Greedy evaluation success",ylim=(-.02,1.02),title="Nine states: 16 seeds, 50 evaluation episodes")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=.2)
fig.tight_layout()
save_plot(fig,"04-hierq-learning")

# %% [markdown]
# ## 12. 後來的 HAC：把一段失敗經驗改寫成三筆資料
# 本格採 2019 版的 r=-1/0，測試失敗為 -H，與上面的 2018 HierQ r=0/1 分別記錄。
# s=1，要求的子目標 a=5，三步後實際到 s'=3，上層自己的目標 g=8。
# %%
hac_transitions=[
    {"kind":"action_hindsight","state":1,"action":3,"goal":8,"next_state":3,"reward":-1.,"discount":.9,"next_q":-.4},
    {"kind":"goal_hindsight","state":1,"action":3,"goal":3,"next_state":3,"reward":0.,"discount":0.,"next_q":-.4},
    {"kind":"failed_subgoal_test","state":1,"action":5,"goal":8,"next_state":3,"reward":-3.,"discount":0.,"next_q":-.4}
]
for row in hac_transitions:
    row["target"]=row["reward"]+row["discount"]*row["next_q"]
    row["old_q"]=-.2
    row["alpha"]=.25
    row["updated_q"]=row["old_q"]+row["alpha"]*(row["target"]-row["old_q"])
print(json.dumps(hac_transitions,indent=2))
fig,ax=plt.subplots(figsize=(9.5,3.5))
xs=np.arange(3)
ax.bar(xs-.17,[r["target"] for r in hac_transitions],width=.34,label="target",color="#167d9b")
ax.bar(xs+.17,[r["updated_q"] for r in hac_transitions],width=.34,label="Q after one update",color="#db7b25")
ax.axhline(-.2,color="#64748b",ls="--",label="old Q = -0.2")
ax.set_xticks(xs,["Action hindsight\n(a=3, g=8)","Goal hindsight\n(a=3, g=3)","Failed subgoal test\n(a=5, g=8)"])
ax.set(ylabel="Value (2019 reward convention)",title="One physical transition, three learning signals")
for i,row in enumerate(hac_transitions):
    ax.text(i-.17,row["target"]-.14,f'{row["target"]:.2f}',ha="center",va="top",fontsize=9)
    ax.text(i+.17,row["updated_q"]+.06,f'{row["updated_q"]:.2f}',ha="center",va="bottom",fontsize=9)
ax.set_ylim(-3.5,.35)
ax.legend(loc="lower left",fontsize=8)
ax.grid(axis="y",alpha=.2)
fig.tight_layout()
save_plot(fig,"05-hac-replay-targets")

# %% [markdown]
# ## 13. 保存實跑數字
# 可修改 CONFIG 的預算、seed；改環境長度時同步修改 n 與 horizon 的傳入值。
# 每次執行都會重新訓練，JSON 留下每批起點、成功率與停止原因。
# %%
results={
    "title":"Sparse reward curriculum and hierarchy (2018 lecture, executed teaching examples)",
    "versions":VERSIONS,"config":CONFIG,
    "unreal":unreal,
    "curriculum":{"initial_left":float(initial_exact[0]),
                  "initial_original_uniform":float(initial_exact[:-1].mean()),
                  "summary":curriculum_summary,"runs":curriculum_rows},
    "chain_case":chain_case,
    "hierarchy":{"summary":hierarchy_summary,"runs":hierarchy_rows},
    "hac_2019_transitions":hac_transitions,
    "elapsed_seconds":time.monotonic()-RUN_STARTED,
    "sources":{
        "unreal":"https://arxiv.org/abs/1611.05397",
        "reverse_curriculum":"https://proceedings.mlr.press/v78/florensa17a.html",
        "hierq_2018":"https://arxiv.org/abs/1805.08180v1",
        "hac_2019":"https://arxiv.org/abs/1712.00948"
    }
}
(OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
print("saved",OUT/"results.json")
print("elapsed seconds",results["elapsed_seconds"])
