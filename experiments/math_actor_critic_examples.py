"""Actor-Critic worked examples for the 2021 third RL lecture.
CPU-only float64. All training data below come from explicitly defined toy environments.
"""
from pathlib import Path
import hashlib, json, math, platform
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"experiments/output/actor-critic"
FIG = ROOT/"assets/diagrams/actor-critic"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
groups, checks = {}, []

def plain(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: plain(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [plain(v) for v in value]
    return value

def check(name, actual, expected, atol=1e-10, rtol=1e-10):
    a,b=np.asarray(plain(actual),dtype=float),np.asarray(plain(expected),dtype=float)
    ok=a.shape==b.shape and bool(np.allclose(a,b,atol=atol,rtol=rtol))
    checks.append({"name":name,"actual":plain(actual),"expected":plain(expected),"passed":ok})
    if not ok: raise AssertionError(name)

def finite_difference(fn, value, eps=1e-6):
    x=np.array(value,dtype=float)
    result=np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        lo=x.copy();hi=x.copy();lo[idx]-=eps;hi[idx]+=eps
        result[idx]=(fn(hi)-fn(lo))/(2*eps)
    return result

def moments(prob, values):
    prob=np.asarray(prob);values=np.asarray(values)
    mean=np.einsum("n,n...->...",prob,values)
    variance=np.einsum("n,n...->...",prob,(values-mean)**2)
    return {"mean":mean,"variance":variance}

# 1. Policy-dependent state and action values in the two-step lesson environment.
p,q=.4,.6
value=np.array([1-p+5*p*q,5*q])
q0=np.array([1,5*q]);q1=np.array([0,5])
a0=q0-value[0];a1=q1-value[1]
groups["policy_values"]={"p_prepare":p,"q_shoot":q,"state_values":value,
 "q_at_start":q0,"q_after_prepare":q1,"advantage_start":a0,"advantage_prepared":a1,
 "policy_weighted_advantage":[np.dot([1-p,p],a0),np.dot([1-q,q],a1)],
 "same_state_other_q":[{"q":x,"V_prepared":5*x} for x in [.1,.6,.8]]}
check("V at p=.4,q=.6",value,[1.8,3])
check("advantages",np.r_[a0,a1],[-.8,1.2,-3,2])
check("policy-weighted advantage is zero",groups["policy_values"]["policy_weighted_advantage"],[0,0])

# 2. Exact Bellman expectation and iterative evaluation of a continuing reward process.
P=np.array([[.5,.5],[.25,.75]]);reward=np.array([1.,2.]);gamma=.9
bellman=np.linalg.solve(np.eye(2)-gamma*P,reward)
iter_value=np.zeros(2)
for _ in range(500): iter_value=reward+gamma*P@iter_value
groups["bellman_expectation"]={"P":P,"expected_reward":reward,"gamma":gamma,
 "linear_system_matrix":np.eye(2)-gamma*P,"solution":bellman,"iteration500":iter_value,
 "residual":bellman-reward-gamma*P@bellman}
check("Bellman analytic",bellman,[490/31,530/31])
check("Bellman iteration",iter_value,bellman)
check("Bellman residual",groups["bellman_expectation"]["residual"],[0,0])

# 3. The lecture's eight complete episodes, with nine state visits.
episodes=[[("A",0,"B"),("B",0,None)]]+[[("B",1,None)] for _ in range(6)]+[[("B",0,None)]]
observed={s:[] for s in ["A","B"]}
for episode in episodes:
    G=0
    for state,r,_ in reversed(episode):
        G=r+G
        observed[state].append(G)
mc_value=np.array([np.mean(observed[s]) for s in ["A","B"]])
groups["eight_episode_mc"]={"episodes":episodes,"returns_per_state":observed,
 "state_visits":[len(observed["A"]),len(observed["B"])],"least_squares_value":mc_value,
 "half_mean_squared_error":sum((mc_value[i]-g)**2 for i,s in enumerate(["A","B"]) for g in observed[s])/18}
check("eight-episode MC",mc_value,[0,.75])
check("MC half MSE",groups["eight_episode_mc"]["half_mean_squared_error"],1/12)

# 4. Batch TD: use all nine fixed transitions each sweep; apply summed updates at once.
td=np.zeros(2);mc=np.zeros(2);history=[]
for sweep in range(201):
    if sweep in [0,1,2,3,4,5,10,20,30,50,100,200]:
        history.append({"sweep":sweep,"td":td.copy(),"mc":mc.copy()})
    if sweep==200: break
    td += .1*np.array([td[1]-td[0],6-8*td[1]])
    mc += .1*np.array([-mc[0],6-8*mc[1]])
groups["eight_episode_batch_td"]={"alpha_for_summed_updates":.1,"sweeps":200,
 "fixed_point":[.75,.75],"final":td,"history":history,
 "empirical_P_transient":[[0,1],[0,0]],"empirical_reward":[0,.75]}
check("batch TD fixed point",td,[.75,.75],atol=1e-8)
check("batch MC fixed point",mc,[0,.75],atol=1e-8)

# 5. One chronological online pass is a different calculation from a batch fixed point.
online={"A":0.,"B":0.};online_trace=[]
for episode_index,episode in enumerate(episodes):
    for state,r,next_state in episode:
        target=r+(online[next_state] if next_state else 0.)
        old=online[state];online[state]+=.5*(target-old)
        online_trace.append({"episode":episode_index+1,"state":state,"target":target,
                             "before":old,"after":online[state]})
groups["online_one_pass"]={"alpha":.5,"trace":online_trace,"final":online}
check("online one pass",list(online.values()),[0,.4921875])

# 6. History-augmented states fit the same finite records with different conditional values.
groups["history_aliasing"]={"B_after_A":{"count":1,"value":0},
 "B_at_episode_start":{"count":7,"value":6/7},
 "pooled_B":{"count":8,"value":6/8},"history_model_A_value":0,
 "pooled_markov_model_A_value":.75}
check("pooled conditional values",(1*0+7*(6/7))/8,.75)

# 7. Semi-gradient freezes the bootstrap target; residual-gradient differentiates it.
phi=torch.tensor(1.,requires_grad=True)
v_cur=phi;v_next=2*phi;target=1+.9*v_next
semi_loss=.5*(v_cur-target.detach())**2
full_loss=.5*(v_cur-target)**2
semi_grad=torch.autograd.grad(semi_loss,phi,retain_graph=True)[0]
full_grad=torch.autograd.grad(full_loss,phi)[0]
semi_after=1-.1*semi_grad.item();full_after=1-.1*full_grad.item()
groups["semi_gradient"]={"phi":1.,"features_current_next":[1.,2.],"reward":1.,"gamma":.9,
 "target":target.item(),"delta":target.item()-1,"loss":semi_loss.item(),
 "semi_gradient":semi_grad.item(),"full_residual_gradient":full_grad.item(),
 "eta":.1,"semi_after":semi_after,"full_after":full_after,
 "frozen_target_loss_after_semi":.5*(semi_after-2.8)**2,
 "live_residual_loss_after_semi":.5*(1+.8*semi_after)**2,
 "live_residual_loss_after_full":.5*(1+.8*full_after)**2}
check("semi-gradient versus full", [semi_grad,full_grad],[-1.8,1.44])
check("semi/full updates",[semi_after,full_after],[1.18,.856])
check("frozen target improvement",groups["semi_gradient"]["frozen_target_loss_after_semi"],1.3122)

# 8. One transition is a random Bellman sample.
outcomes=np.array([1+.9*2,1+.9*6])
groups["random_td_target"]={"next_values":[2,6],"probabilities":[.5,.5],"reward":1,
 "targets":outcomes,"mean":outcomes.mean(),"variance":outcomes.var(),
 "current_exact_value":4.6,"deltas":outcomes-4.6}
check("random targets mean and variance",[outcomes.mean(),outcomes.var()],[4.6,3.24])
check("random TD mean zero",(outcomes-4.6).mean(),0)

# 9. Exact advantage-weighted actor gradient over all three complete trajectories.
prob=np.array([1-p,p*(1-q),p*q])
scores=np.array([[-p,0],[1-p,-q],[1-p,1-q]])
mc_adv=np.array([[1-value[0],0],[0-value[0],0-value[1]],[5-value[0],5-value[1]]])
mc_g=scores*mc_adv
groups["exact_actor_gradient"]={"trajectory_probabilities":prob,"scores":scores,
 "MC_advantage_by_time":mc_adv,"actor_gradient_by_trajectory":mc_g,**moments(prob,mc_g)}
check("exact actor gradient with value baseline",groups["exact_actor_gradient"]["mean"],[.48,.48])

# 10. Exact one-step critic removes the random second action from the first update.
td_adv=np.array([[1-value[0],0],[value[1]-value[0],-value[1]],
                 [value[1]-value[0],5-value[1]]])
td_g=scores*td_adv
groups["mc_td_actor_variance"]={"probabilities":prob,"MC_gradients":mc_g,"TD_gradients":td_g,
 "MC":moments(prob,mc_g),"TD":moments(prob,td_g)}
check("TD exact actor mean",groups["mc_td_actor_variance"]["TD"]["mean"],[.48,.48])
check("first gradient variances",[groups["mc_td_actor_variance"]["MC"]["variance"][0],
 groups["mc_td_actor_variance"]["TD"]["variance"][0]],[.9024,.0384])

# 11. Baseline error at the current state cancels; bootstrap error at the next state can bias.
bias_rows=[]
for e0,e1 in [(0,0),(7,0),(0,-3),(0,2)]:
    current,next_v=value+[e0,e1]
    td_first=np.array([1-current,next_v-current,next_v-current])*scores[:,0]
    mc_first=np.array([1-current,-current,5-current])*scores[:,0]
    row={"current_error":e0,"next_error":e1,"TD_mean":np.dot(prob,td_first),
         "MC_mean":np.dot(prob,mc_first),"formula":.48+p*(1-p)*e1}
    check("bootstrap bias "+str((e0,e1)),row["TD_mean"],row["formula"])
    check("MC state baseline "+str((e0,e1)),row["MC_mean"],.48)
    bias_rows.append(row)
groups["critic_error_bias"]={"rows":bias_rows}

# 12. Multi-step return: append a value only when the rollout ends before the task.
rs=np.array([1.,2.,3.]);vs=np.array([4.,5.,6.,7.]);discount=.9
n_step=[sum(discount**k*rs[k] for k in range(n))+discount**n*vs[n] for n in [1,2,3]]
delta=rs+discount*vs[1:]-vs[:-1]
telescoped=sum(discount**k*delta[k] for k in range(3))
groups["n_step_return"]={"rewards":rs,"values":vs,"gamma":discount,"n_step":n_step,
 "three_step_if_terminal":sum(discount**k*rs[k] for k in range(3)),
 "td_deltas":delta,"discounted_sum_deltas":telescoped,"three_step_advantage":n_step[2]-vs[0]}
check("n-step targets",n_step,[5.5,7.66,10.333])
check("terminal three-step",groups["n_step_return"]["three_step_if_terminal"],5.23)
check("telescoping TD",telescoped,n_step[2]-vs[0])

# 13. End-of-task and collection-limit flags select the bootstrap value.
flags=[{"name":"continuing","terminated":False,"truncated":False},
       {"name":"true terminal","terminated":True,"truncated":False},
       {"name":"collection time limit","terminated":False,"truncated":True}]
for row in flags: row["target"]=1+.9*4*(not row["terminated"])
groups["termination_bootstrap"]={"reward":1,"last_observation_value":4,"rows":flags,
 "incorrect_auto_reset_observation_value":10,"incorrect_reset_target":1+.9*10,
 "assumption":"time limit interrupts a continuing task; final observation is preserved"}
check("bootstrap flags",[x["target"] for x in flags],[4.6,1,4.6])

# 14. Shared linear trunk, two actor outputs and one critic output; all shapes explicit.
x=torch.tensor([1.,2.])
W=torch.tensor([[.2,-.1],[.3,.4]],requires_grad=True)
U=torch.tensor([[-.2,.5],[.4,-.3]],requires_grad=True)
c=torch.tensor([.6,-.2],requires_grad=True)
hidden=W@x;logits=U@hidden;pi=torch.softmax(logits,dim=0);v=c@hidden
R=torch.tensor(3.);adv=(R-v).detach()
actor_loss=-adv*F.log_softmax(logits,dim=0)[1]
critic_loss=.5*(v-R)**2
ga=torch.autograd.grad(actor_loss,(W,U,c),retain_graph=True,allow_unused=True)
gc=torch.autograd.grad(critic_loss,(W,U,c),retain_graph=True,allow_unused=True)
combined=torch.autograd.grad(actor_loss+.5*critic_loss,(W,U,c))
manual_actor_h=adv*(U.T@(pi-torch.tensor([0.,1.])))
manual_critic_h=(v-R)*c
manual_W=torch.outer(manual_actor_h+.5*manual_critic_h,x)
frozen_adv=adv.item()
def frozen_surrogate(w):
    h=torch.tensor(w)@x
    z=U.detach()@h
    val=c.detach()@h
    return (-frozen_adv*F.log_softmax(z,dim=0)[1]+.25*(val-R)**2).item()
fdW=finite_difference(frozen_surrogate,W.detach().numpy())
groups["shared_network_gradients"]={"x":x,"W":W,"actor_W":U,"critic_w":c,
 "hidden":hidden,"logits":logits,"policy":pi,"value":v,"target":R,"frozen_advantage":adv,
 "actor_loss":actor_loss,"critic_loss":critic_loss,"value_loss_coefficient":.5,
 "actor_trunk_gradient":ga[0],"critic_trunk_gradient":gc[0],
 "combined_gradients":{"W":combined[0],"actor_W":combined[1],"critic_w":combined[2]},
 "manual_combined_W_gradient":manual_W,"finite_difference_W_frozen_advantage":fdW,
 "actor_does_not_update_critic_head":ga[2] is None,
 "critic_does_not_update_actor_head":gc[1] is None,
 "finite_difference_condition":"hold the numerical advantage fixed throughout the local surrogate check"}
check("shared combined equals sum",combined[0],ga[0]+.5*gc[0])
check("shared manual gradient",combined[0],manual_W)
check("shared frozen-surrogate finite difference",combined[0],fdW,atol=1e-8)
check("head isolation",[ga[2] is None,gc[1] is None],[True,True])

# 15. A detached bootstrap vector for two complete episodes, summed per episode.
states=torch.tensor([0,0,1]);actions=torch.tensor([0.,1.,1.]);rewards=torch.tensor([1.,0.,5.])
nexts=torch.tensor([0,1,0]);term=torch.tensor([True,False,True])
theta=torch.logit(torch.tensor([p,q])).requires_grad_()
phi=torch.tensor([1.8,3.],requires_grad=True)
prediction=phi[states]
targets=(rewards+(~term)*phi[nexts]).detach()
advantages=(targets-prediction).detach()
logprobs=actions*F.logsigmoid(theta[states])+(1-actions)*F.logsigmoid(-theta[states])
actorL=-(logprobs*advantages).sum()/2
valueL=.5*((prediction-targets)**2).sum()/2
dtheta=torch.autograd.grad(actorL,theta)[0];dphi=torch.autograd.grad(valueL,phi)[0]
groups["one_actor_critic_update"]={"state_indices":states,"actions":actions,"rewards":rewards,
 "terminated":term,"targets":targets,"advantages":advantages,
 "actor_loss_gradient":dtheta,"critic_loss_gradient":dphi,
 "actor_eta":.1,"critic_eta":.1,
 "new_probabilities":torch.sigmoid(theta.detach()-.1*dtheta),
 "new_values":phi.detach()-.1*dphi}
check("one-update TD targets",targets,[1,3,5])
check("one-update advantages",advantages,[-.8,1.2,2])
check("one-update actor loss gradient",dtheta,[-.52,-.4])
check("one-update critic loss gradient",dphi,[-.2,-1.])

# 16. Actual sampled on-policy actor-critic learning with a separately learned value table.
rng=np.random.default_rng(731)
theta=torch.zeros(2,requires_grad=True);phi=torch.zeros(2,requires_grad=True)
training=[];total_steps=0
for update in range(601):
    with torch.no_grad():
        pp,qq=torch.sigmoid(theta).tolist()
        exact=np.array([1-pp+5*pp*qq,5*qq])
    if update in [0,1,2,5,10,20,40,60,80,100,150,200,300,400,500,600]:
        training.append({"update":update,"p_prepare":pp,"q_shoot":qq,
          "exact_values":exact,"critic_values":phi.detach().numpy().copy(),
          "exact_return":float(exact[0]),"cumulative_episodes":update*64,
          "cumulative_transitions":total_steps})
    if update==600:break
    S=[];A=[];R=[];N=[];T=[]
    for _ in range(64):
        prepare=bool(rng.random()<pp)
        S.append(0);A.append(float(prepare));R.append(0. if prepare else 1.)
        N.append(1 if prepare else 0);T.append(not prepare)
        if prepare:
            shoot=bool(rng.random()<qq)
            S.append(1);A.append(float(shoot));R.append(5. if shoot else 0.)
            N.append(0);T.append(True)
    total_steps+=len(S)
    S=torch.tensor(S);A=torch.tensor(A);R=torch.tensor(R);N=torch.tensor(N);T=torch.tensor(T)
    pred=phi[S];target=(R+(~T)*phi[N]).detach();adv=(target-pred).detach()
    lp=A*F.logsigmoid(theta[S])+(1-A)*F.logsigmoid(-theta[S])
    actor_loss=-(lp*adv).sum()/64
    value_loss=.5*((pred-target)**2).sum()/64
    dt=torch.autograd.grad(actor_loss,theta)[0]
    dv=torch.autograd.grad(value_loss,phi)[0]
    with torch.no_grad():
        theta-=.08*dt;phi-=.1*dv
groups["sampled_actor_critic_training"]={"seed":731,"updates":600,"episodes_per_update":64,
 "actor_lr":.08,"critic_lr":.1,"gamma":1.,"initial_logits":[0,0],"initial_values":[0,0],
 "entropy_coefficient":0,"loss_reduction":"sum transitions / number of episodes",
 "checkpoints":training,"final":training[-1]}
check("A2C learned high-return policy",training[-1]["exact_return"]>4.7,True)
check("A2C both action probabilities",min(pp,qq)>.9,True)
check("A2C critic tracks final values",np.max(np.abs(training[-1]["critic_values"]-exact))<.3,True)

# 17. A terminal reward moves one edge per synchronous TD backup on an unvisited chain.
chain_td=np.zeros(5);propagation=[chain_td.copy()]
for _ in range(5):
    chain_td=np.r_[chain_td[1:],1.]
    propagation.append(chain_td.copy())
groups["reward_propagation"]={"chain_states":5,"gamma":1,"terminal_reward":1,
 "synchronous_TD_sweeps":propagation,"MC_after_one_complete_episode":np.ones(5)}
check("TD first synchronous sweep",propagation[1],[0,0,0,0,1])
check("TD fifth sweep",propagation[5],[1,1,1,1,1])

# 18. Critic shape check: a column target can silently create all-pairs error.
vals=torch.tensor([1.,2.,3.],requires_grad=True);target=torch.tensor([2.,2.,4.])
correct=.5*((vals-target)**2).mean()
wrong=.5*((vals-target[:,None])**2).mean()
dg=torch.autograd.grad(correct,vals,retain_graph=True)[0]
wg=torch.autograd.grad(wrong,vals)[0]
groups["value_tensor_shapes"]={"values_shape":list(vals.shape),"target_shape":list(target.shape),
 "wrong_difference_shape":list((vals-target[:,None]).shape),"correct_loss":correct,
 "broadcast_loss":wrong,"correct_gradient":dg,"broadcast_gradient":wg}
check("critic shape loss",[correct,wrong],[1/3,1])
check("critic shape gradient",dg,[-1/3,0,-1/3])
check("broadcast gradient",wg,[-5/9,-2/9,1/9])

# 19. One-step policy evaluation versus greedy optimality target.
nextQ=np.array([2.,5.]);nextpi=np.array([.8,.2])
groups["value_based_outlook"]={"next_Q":nextQ,"policy":nextpi,"reward":1,"gamma":.9,
 "policy_evaluation_target":1+.9*np.dot(nextpi,nextQ),
 "greedy_Q_target":1+.9*nextQ.max(),
 "meanings":["evaluate the specified next-action distribution","select the maximum next action"]}
check("expected versus greedy target",
 [groups["value_based_outlook"]["policy_evaluation_target"],groups["value_based_outlook"]["greedy_Q_target"]],[3.34,5.5])

# Figures use the actual saved computations.
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"svg.hashsalt":"math-actor-critic-20261110"})
def savefig(fig,name):
    fig.savefig(FIG/(name+".svg"),bbox_inches="tight")
    fig.savefig(FIG/(name+".png"),dpi=180,bbox_inches="tight")
    plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(10.2,3.6))
hs=groups["eight_episode_batch_td"]["history"]
for j,title in enumerate(["A: one observed visit","B: eight observed visits"]):
    ax[j].plot([h["sweep"] for h in hs],[h["td"][j] for h in hs],"o-",label="batch TD")
    ax[j].plot([h["sweep"] for h in hs],[h["mc"][j] for h in hs],"s--",label="batch MC")
    ax[j].set(xlim=(-1,50),ylim=(-.04,.82),xlabel="sweeps over the same eight episodes",ylabel="estimated value",title=title)
    ax[j].legend();ax[j].grid(alpha=.2)
fig.tight_layout();savefig(fig,"eight-episode-values")
fig,ax=plt.subplots(1,2,figsize=(10.2,3.6))
steps=[r["update"] for r in training]
ax[0].plot(steps,[r["exact_return"] for r in training],label="exact policy return")
ax[0].plot(steps,[r["critic_values"][0] for r in training],"--",label="critic V(start)")
ax[0].plot(steps,[r["critic_values"][1] for r in training],":",label="critic V(prepared)")
ax[0].set(xlabel="fresh-batch updates",ylabel="value",ylim=(-.1,5.2));ax[0].legend()
ax[1].plot(steps,[r["p_prepare"] for r in training],label="P(prepare)")
ax[1].plot(steps,[r["q_shoot"] for r in training],label="P(shoot | prepared)")
ax[1].set(xlabel="fresh-batch updates",ylabel="probability",ylim=(0,1.04));ax[1].legend()
for a in ax:a.grid(alpha=.2)
fig.tight_layout();savefig(fig,"learned-actor-and-critic")
fig,ax=plt.subplots(1,2,figsize=(10.2,3.6))
xx=np.arange(3);width=.33
ax[0].bar(xx-width/2,mc_g[:,0],width,label="MC advantage")
ax[0].bar(xx+width/2,td_g[:,0],width,label="TD advantage")
ax[0].set_xticks(xx,["safe\np=.60","prepare, rest\np=.16","prepare, shoot\np=.24"])
ax[0].axhline(.48,color="#333333",ls="--",label="mean = .48")
ax[0].set(ylabel="first-logit gradient contribution");ax[0].legend(fontsize=9)
bars=ax[1].bar(["MC","TD"],[.9024,.0384],color=["#4477aa","#ee7733"])
ax[1].bar_label(bars,fmt="%.4f");ax[1].set(ylabel="gradient variance",ylim=(0,1.05))
fig.tight_layout();savefig(fig,"mc-td-actor-variance")
result={"script":Path(__file__).relative_to(ROOT).as_posix(),
 "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 "python":platform.python_version(),"torch":torch.__version__,"dtype":"float64","threads":2,
 "groups":plain(groups),"checks":checks,"checks_passed":sum(c["passed"] for c in checks),
 "groups_count":len(groups),"plots":["eight-episode-values","learned-actor-and-critic","mc-td-actor-variance"]}
(OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"groups":len(groups),"checks":len(checks),"passed":sum(c["passed"] for c in checks),
                 "final_training":plain(training[-1])}),flush=True)
