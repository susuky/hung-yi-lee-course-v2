"""Exact reward-shaping examples and small tabular/ICM runs, CPU float64.
All environments and numbers other than the lecture's seven reward weights are
constructed teaching examples. No game engine or original research model is run.
"""
from pathlib import Path
import itertools, json, math, hashlib, platform
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/sparse-reward-shaping";OUT.mkdir(parents=True,exist_ok=True)
FIG=ROOT/"assets/diagrams/sparse-reward-shaping";FIG.mkdir(parents=True,exist_ok=True)
groups={};checks=[]
def plain(x):
 if isinstance(x,torch.Tensor):return x.detach().cpu().tolist()
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [plain(v) for v in x]
 return x
def ck(name,actual,expected,atol=1e-10):
 ok=bool(np.allclose(plain(actual),plain(expected),atol=atol,rtol=1e-10))
 checks.append({"name":name,"actual":plain(actual),"expected":plain(expected),"passed":ok})
 if not ok:raise AssertionError(name)
def group(name,**kw):groups[name]=plain(kw)
def discounted(r,g):return float(np.dot(np.asarray(r),g**np.arange(len(r))))
def savefig(fig,name):
 fig.savefig(FIG/(name+".svg"),bbox_inches="tight")
 fig.savefig(FIG/(name+".png"),dpi=145,bbox_inches="tight");plt.close(fig)

# 1. A rare event is different from a reward arriving late.
p=4.0**-8;n95=math.ceil(math.log(.05)/math.log1p(-p))
budgets=[64,1000,10000,n95]
prob=[-math.expm1(n*math.log1p(-p)) for n in budgets]
group("rare_success",actions=4,required_correct_steps=8,p_success=p,
      expected_first_success=1/p,budgets=budgets,p_at_least_one=prob,n_for_95_percent=n95)
ck("rare exact denominator",1/p,65536)
ck("95 percent lower boundary",(1-p)**n95<=.05,True)
ck("95 percent previous misses",(1-p)**(n95-1)>.05,True)
theta=torch.tensor([0.,0.],requires_grad=True)
actions=torch.tensor([0,1,0,1]);returns=torch.zeros(4)
loss=-(F.log_softmax(theta,dim=0)[actions]*returns).mean()
grad=torch.autograd.grad(loss,theta)[0]
group("zero_reward_gradient",logits=theta,actions=actions,returns=returns,
      loss=loss,gradient=grad,baseline=0,entropy_coefficient=0)
ck("zero sampled returns zero gradient",grad,[0,0])

# 2. Units transcribed from the original slide at 08:55.
weights={"living":-.008,"health_loss":-.05,"ammo_loss":-.04,
         "health_pickup":.04,"ammo_pickup":.15,"stationary":-.03,"distance":9e-5}
events={"living":1,"health_loss":2,"ammo_loss":3,
        "health_pickup":0,"ammo_pickup":5,"stationary":0,"distance":100}
parts={k:weights[k]*events[k] for k in weights}
idle=weights["living"]+weights["stationary"]
moving=weights["living"]+100*weights["distance"]
group("lecture_reward_units",weights=weights,counts=events,contributions=parts,
      added_reward=sum(parts.values()),idle_reward=idle,moving_100_reward=moving,
      distance_covering_living_cost=-weights["living"]/weights["distance"])
ck("seven event reward sum",sum(parts.values()),.531)
ck("idle living plus stationary",idle,-.038)
ck("100 distance living net",moving,.001)
living=[]
for cost in [.1,2.]:
 living.append({"per_step_cost":cost,"goal_10_steps":10-10*cost,"quit_1_step":-cost})
group("living_cost",gamma=1,task_goal_reward=10,quit_reward=0,rows=living,crossing_cost=10/9)
ck("small living cost goal",living[0]["goal_10_steps"],9)
ck("large living cost reverses order",living[1]["quit_1_step"]>living[1]["goal_10_steps"],True)

# 3. A five-state MDP: a nearby dead end competes with an initially distant detour.
g=.9;names=["Start","Trap","Detour","Near","Goal"]
nxt=np.array([[1,2],[1,1],[3,3],[4,4],[4,4]])
raw=np.zeros((5,2));raw[3,:]=1
dist=np.array([2.,.1,3.,1.,0.]);phi=-dist
shape=g*phi[nxt]-phi[:,None];shaped=raw+shape
dense=raw-dist[nxt]
def optimal(rewards):
 v=np.zeros(5)
 for _ in range(1000):
  q=rewards+g*v[nxt];nv=q.max(1)
  if np.max(abs(nv-v))<1e-13:v=nv;break
  v=nv
 return v,rewards+g*v[nxt]
v0,q0=optimal(raw);vd,qd=optimal(dense);vs,qs=optimal(shaped)
group("distance_trap",state_names=names,next_states=nxt,distance=dist,phi=phi,gamma=g,
      raw_rewards=raw,negative_distance_rewards=dense,potential_rewards=shaped,
      raw_values=v0,dense_values=vd,shaped_values=vs,
      first_action_values={"raw":q0[0],"negative_distance":qd[0],"potential":qs[0]})
ck("original start choices",q0[0],[0,.81])
ck("distance penalty chooses trap",qd[0],[-1,-3.09],atol=1e-11)
ck("potential start choices",qs[0],[2,2.81],atol=1e-11)
ck("optimal value shifts",vs,v0-phi,atol=2e-11)
path=[0,2,3,4];rewards=np.array([0,0,1.])
bonus=g*phi[path[1:]]-phi[path[:-1]]
base_return=discounted(rewards,g);new_return=discounted(rewards+bonus,g)
cycle=np.array([-3.,-1.,-3.]);cycle_bonus=g*cycle[1:]-cycle[:-1]
group("potential_path",path=[names[s] for s in path],phi=phi[path],rewards=rewards,
      bonus=bonus,shaped=rewards+bonus,raw_return=base_return,shaped_return=new_return,
      boundary=-phi[path[0]]+g**3*phi[path[-1]],
      cycle_phi=cycle,cycle_bonus=cycle_bonus,discounted_cycle_bonus=discounted(cycle_bonus,g),
      infinite_repeated_cycle_bonus=discounted(cycle_bonus,g)/(1-g*g))
ck("potential path three bonus terms",bonus,[-.7,2.1,1])
ck("potential telescoping",new_return-base_return,2)
ck("discounted loop boundary",discounted(cycle_bonus,g),.57)
ck("discounted repeated loop constant",discounted(cycle_bonus,g)/(1-g*g),3)
terminal_task=np.array([1.,0.]);terminal_phi=np.array([0.,2.])
terminal_bad=terminal_task+g*terminal_phi
group("terminal_potential",one_step_task=terminal_task,start_phi=0,
      terminal_phi=terminal_phi,shaped_without_zeroing=terminal_bad,
      shaped_with_zero_terminal=terminal_task,preferred_before=0,preferred_after_bad=1)
ck("nonzero terminal reverses one step",terminal_bad,[1,1.8])
invariance=[]
for policy in itertools.product([0,1],repeat=5):
 rows=np.arange(5);P=np.eye(5)[nxt[rows,policy]]
 a=np.linalg.solve(np.eye(5)-g*P,raw[rows,policy])
 b=np.linalg.solve(np.eye(5)-g*P,shaped[rows,policy])
 invariance.append(float(np.max(abs(b-(a-phi)))))
group("policy_invariance",policies_checked=len(invariance),
      max_all_state_value_error=max(invariance),formula="V_shaped_pi(s)=V_original_pi(s)-Phi(s)",
      potential_bounded=True,terminal_potential=0)
ck("all 32 policies preserve value shift",max(invariance),0,atol=1e-12)
r=1.;vc=3.;vn=4.;pc=-2.;pn=-1.
delta=r+g*vn-vc;rs=r+g*pn-pc;deltas=rs+g*(vn-pn)-(vc-pc)
group("td_invariance",reward=r,gamma=g,V_current=vc,V_next=vn,Phi_current=pc,Phi_next=pn,
      shaped_reward=rs,V_shaped_current=vc-pc,V_shaped_next=vn-pn,
      original_delta=delta,shaped_delta=deltas)
ck("shaped TD residual equality",delta,deltas)
ck("TD numerical residual",delta,1.6)

# 4. Tabular shaping and Q initialization: same transition stream, exact update identity.
L=12;gamma=.95;alpha=.3;epsilon=.2;episodes=600;max_steps=48;seed=713
Phi=np.arange(L+1,dtype=float)/L;Phi[-1]=0.
def greedy(q):
 return int(np.flatnonzero(q>=q.max()-1e-12)[0])
def evaluate(q):
 s=0;total=0.;trajectory=[s]
 for t in range(max_steps):
  a=greedy(q[s]);s=min(s+1,L) if a else max(s-1,0);trajectory.append(s)
  if s==L:return {"success":1,"steps":t+1,"discounted_task_return":gamma**t,"states":trajectory}
 return {"success":0,"steps":max_steps,"discounted_task_return":0.,"states":trajectory}
def train(method,potential=Phi):
 rng=np.random.default_rng(seed)
 q=np.repeat(potential[:,None],2,axis=1) if method=="raw_phi_init" else np.zeros((L+1,2))
 q[-1]=0.;history=[];goals=0;steps=0;trace=[];all_q=[]
 for ep in range(episodes):
  s=0;task_return=0.
  for t in range(max_steps):
   explore=rng.random()<epsilon
   a=int(rng.integers(2)) if explore else greedy(q[s])
   ns=min(s+1,L) if a else max(s-1,0);done=ns==L;rew=float(done)
   extra=gamma*potential[ns]-potential[s] if method=="shaped" else 0.
   target=rew+extra+(0. if done else gamma*q[ns].max())
   q[s,a]+=alpha*(target-q[s,a]);steps+=1;trace.append((s,a,ns,done))
   task_return+=gamma**t*rew;s=ns
   if done:goals+=1;break
  if ep in [0,1,2,4,9,19,29,49,74,99,149,199,299,399,499,599]:
   ev=evaluate(q);history.append({"episodes":ep+1,"environment_steps":steps,"goals":goals,
                    "task_return_this_episode":task_return,"eval_return":ev["discounted_task_return"],
                    "eval_steps":ev["steps"],"Q_start":q[0].copy()})
  all_q.append(q.copy())
 return {"method":method,"episodes":episodes,"environment_steps":steps,"goals":goals,
         "history":history,"Q":q,"evaluation_from_zero":evaluate(q)},trace,np.array(all_q)
trained={}
raw_run,raw_trace,raw_hist=train("raw_zero")
shaped_run,shaped_trace,shaped_hist=train("shaped")
init_run,init_trace,init_hist=train("raw_phi_init")
err=float(np.max(abs(shaped_hist+Phi[None,:,None]-init_hist)))
group("q_learning_equivalence_training",seed=seed,chain_goal=L,episode_collection_limit=max_steps,
      gamma=gamma,alpha=alpha,epsilon=epsilon,tie_breaking="first maximizer within1e-12",
      truncation_bootstraps=True,shaping_potential=Phi,runs=[raw_run,shaped_run,init_run],
      same_shaped_and_initialized_trace=shaped_trace==init_trace,
      max_Q_history_shift_error=err)
ck("shaped versus potential initialization transitions",shaped_trace==init_trace,True)
ck("shaped versus potential initialization every Q",err,0,atol=1e-10)
ck("learned shaped greedy reaches goal",shaped_run["evaluation_from_zero"]["success"],1)
ck("learned shaped greedy shortest path",shaped_run["evaluation_from_zero"]["steps"],L)
negative_potential=np.arange(L+1,dtype=float)-L
negative_run,_,_=train("shaped",potential=negative_potential)
group("potential_geometry",same_gamma=gamma,same_epsilon=epsilon,same_episode_budget=episodes,
      negative_distance_potential=negative_potential,negative_distance_run=negative_run,
      progress_potential=Phi,progress_run_goal_count=shaped_run["goals"],
      interpretation="The potential preserves the return ranking but changes initialization and sampled learning behavior.")
starts=[]
for depth in [1,2,4,8]:
 ps=4.**-depth;starts.append({"remaining_correct_choices":depth,"success_probability":ps,
                            "expected_trials":1/ps,"chance_in_64":-math.expm1(64*math.log1p(-ps))})
rates=np.array([0.,.05,.2,.5,.95,1.])
group("start_state_curriculum",four_actions_at_each_decision=starts,
      example_start_success_rates=rates,intermediate_band=[.1,.9],
      selected_indices=np.flatnonzero((rates>.1)&(rates<.9)),
      evaluation_start_distribution="Fixed target starts; training starts may change.")
ck("intermediate difficulty selects .2 and .5",np.flatnonzero((rates>.1)&(rates<.9)),[2,3])

# 5. ICM mechanics, explicit target/gradient boundaries.
features=torch.tensor([1.,2.]);action=torch.tensor([0.,1.])
W=torch.tensor([[.5,.2,1.,-1.],[-.3,.4,.5,2.]],requires_grad=True)
inp=torch.cat([features,action]);pred=W@inp;target=torch.tensor([.5,3.])
lf=.5*(pred-target).square().sum();wg=torch.autograd.grad(lf,W)[0];eta=.2
group("icm_forward",features=features,action_onehot=action,W=W,prediction=pred,
      target_features=target,error=pred-target,half_squared_error=lf,
      curiosity_scale=eta,intrinsic_reward=eta*lf,weight_gradient=wg)
ck("forward predicted feature",pred,[-.1,2.5])
ck("forward half error",lf.detach(),.305)
ck("forward curiosity reward",eta*lf.detach(),.061)
ck("forward outer product gradient",wg,np.outer([-.6,-.5],[1,2,0,1]))
logits=torch.tensor([0.,2.],requires_grad=True)
li=F.cross_entropy(logits[None,:],torch.tensor([1]))
ig=torch.autograd.grad(li,logits)[0]
group("icm_inverse",logits=logits,target_action=1,probabilities=logits.softmax(0),
      loss=li,logit_gradient=ig)
ck("inverse cross entropy",li.detach(),math.log1p(math.exp(-2)))
ck("inverse logit gradient",ig,logits.detach().softmax(0)-torch.tensor([0.,1.]))
noise=np.array([-1.,1.]);noise_cases=[]
for c in [0.,.5,1.]:
 noise_cases.append({"predictor":c,"MSE":float(np.mean((noise-c)**2)),
                     "variance_plus_bias_squared":1+c*c})
group("noisy_prediction",noise_values=noise,noise_probabilities=[.5,.5],best_constant_prediction=0,
      minimum_MSE=1,half_squared_error_floor=.5,cases=noise_cases,
      state_coordinates=["controlled_position_x","independent_noise_z"],
      hand_selected_feature="phi(x,z)=x",x_next="x+a",feature_prediction_MSE=0,
      inverse_action="a=x_next-x")
ck("noise variance decomposition",[v["MSE"] for v in noise_cases],[1,1.25,2])
# Balanced16transitions: x in{0,1}, a in{-1,+1}, z,z_next independent{-1,+1}.
data=list(itertools.product([0.,1.],[-1.,1.],[-1.,1.],[-1.,1.]))
current=torch.tensor([[x,z] for x,a,z,zn in data])
following=torch.tensor([[x+a,zn] for x,a,z,zn in data])
a=torch.tensor([a for x,a,z,zn in data]);labels=((a+1)/2).long()
w=torch.nn.Parameter(torch.tensor([.4,.7]));b=torch.nn.Parameter(torch.tensor(.4))
k=torch.nn.Parameter(torch.tensor(1.));opt=torch.optim.Adam([w,b,k],lr=.03)
icm_history=[]
for step in range(801):
 z=current@w;zn=following@w;pred=z+b*a
 logits=torch.stack([-k*(zn-z),k*(zn-z)],dim=1)
 forward=.5*(pred-zn).square().mean();inverse=F.cross_entropy(logits,labels)
 total=.8*inverse+.2*forward
 if step in [0,1,2,5,10,20,40,80,120,200,400,600,800]:
  icm_history.append({"step":step,"encoder":w.detach().clone(),"forward_action_weight":b.detach().clone(),
                      "inverse_scale":k.detach().clone(),"forward_half_MSE":forward.item(),
                      "inverse_CE":inverse.item(),"total":total.item(),
                      "action_accuracy":(logits.argmax(1)==labels).double().mean().item()})
 if step==800:break
 opt.zero_grad();total.backward();opt.step()
group("learned_icm_features",training_transitions=len(data),data=data,steps=800,optimizer="Adam",
      learning_rate=.03,encoder_initial=[.4,.7],feature_formula="phi(x,z)=w_x*x+w_z*z",
      forward_formula="phi_hat_next=phi_current+b*a",
      inverse_logits="[-k*(phi_next-phi_current),+k*(phi_next-phi_current)]",
      loss=".8*inverse_CE+.2*forward_half_MSE",history=icm_history,
      final_encoder=w,final_forward_weight=b,final_inverse_scale=k,
      final_forward_half_MSE=forward,final_inverse_CE=inverse,
      intrinsic_MSE_raw_noise_floor=1,environment_policy_trained=False)
ck("ICM suppresses independent nuisance",abs(w[1].item())<1e-4,True)
ck("ICM retains action direction",w[0].item()>.1,True)
ck("ICM final action accuracy",icm_history[-1]["action_accuracy"],1.)
ck("ICM prediction improves",forward.item()<icm_history[0]["forward_half_MSE"],True)
t=torch.tensor(0.,requires_grad=True);fwd=torch.tensor(0.,requires_grad=True)
intrinsic=.5*(fwd-1).square()
actor=-F.logsigmoid(t)*intrinsic.detach()
tg,fg=torch.autograd.grad(actor,[t,fwd],allow_unused=True)
model_grad=torch.autograd.grad(intrinsic,fwd)[0]
group("reward_gradient_boundary",policy_logit=0,chosen_action=1,intrinsic_reward=intrinsic,
      actor_gradient=tg,forward_gradient_from_actor=fg,forward_loss_gradient=model_grad,
      reward_detached_in_actor_loss=True)
ck("detached intrinsic actor gradient",tg,-.25)
ck("actor leaves predictor disconnected",fg is None,True)
ck("forward learner gradient",model_grad,-1)
ws=np.array([0.,.5,.9,1.]);ri=.5*(ws-1)**2
group("changing_intrinsic_reward",fixed_target_feature=1,predictor_weights=ws,
      reward_for_same_transition=ri)
ck("same transition less surprising",ri,[.5,.125,.005,0])
betas=[0.,.1,.5,1.];trades=[]
for beta in betas:trades.append({"beta":beta,"goal_route":1+.2*beta,"novelty_route":3*beta})
group("task_intrinsic_tradeoff",task_returns=[1,0],intrinsic_returns=[.2,3],
      crossing_beta=1/(3-.2),rows=trades)
ck("mixing crossing",1+.2*(1/2.8),3/2.8)
ck("large curiosity selects novelty",trades[2]["novelty_route"]>trades[2]["goal_route"],True)

# Three exact plots.
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(1,2,figsize=(12.2,4.2),gridspec_kw={"width_ratios":[1.2,1]})
xy={"Start":(0,.5),"Trap":(1.5,1),"Detour":(1.1,0),"Near":(2.4,0),"Goal":(3.6,0)}
for u,v in [("Start","Trap"),("Start","Detour"),("Detour","Near"),("Near","Goal")]:
 ax[0].annotate("",xy=xy[v],xytext=xy[u],arrowprops={"arrowstyle":"->","color":"#596775","lw":1.8,"shrinkA":26,"shrinkB":26})
for i,name in enumerate(names):
 xx,yy=xy[name];ax[0].scatter([xx],[yy],s=1900,c=["#d9eee7" if name=="Goal" else "#e6edf4"],edgecolor="#375369")
 ax[0].text(xx,yy,name,ha="center",va="center",fontsize=10)
 ax[0].text(xx,yy-.34,"d="+str(dist[i]),ha="center",fontsize=9)
ax[0].text(1.5,1.3,"stays here",ha="center",fontsize=10)
ax[0].set(xlim=(-.5,4.1),ylim=(-.5,1.65),title="A close dead end versus a route to the goal");ax[0].axis("off")
xs=np.arange(3)
ax[1].bar(xs-.18,[q0[0,0],qd[0,0],qs[0,0]],.36,label="Trap",color="#c76c51")
ax[1].bar(xs+.18,[q0[0,1],qd[0,1],qs[0,1]],.36,label="Detour",color="#43867a")
ax[1].set_xticks(xs,["Task reward","Task - distance","Task + potential"])
ax[1].set(ylabel="Start action value",title="Which action receives the higher return?")
ax[1].axhline(0,color="#555",lw=.8);ax[1].legend(loc="lower right")
for i,pair in enumerate([q0[0],qd[0],qs[0]]):
 for j,val in enumerate(pair):ax[1].text(i+(-.18 if j==0 else .18),val+(.12 if val>=0 else -.2),f"{val:.2f}",ha="center",va="bottom" if val>=0 else "top",fontsize=9)
ax[1].set_ylim(-3.8,3.4);fig.tight_layout();savefig(fig,"distance-and-potential")
fig,ax=plt.subplots(1,2,figsize=(11.8,4))
for run,label,col,ls in [(raw_run,"Raw; zero Q","#9d514b","-"),(shaped_run,"Shaped; zero Q","#287f71","-"),(init_run,"Raw; Q initialized by Phi","#3f5fa3","--")]:
 h=run["history"];x=[z["episodes"] for z in h]
 ax[0].plot(x,[z["eval_return"] for z in h],label=label,color=col,ls=ls,lw=2)
 ax[1].plot(x,[z["goals"] for z in h],label=label,color=col,ls=ls,lw=2)
ax[0].set(xlabel="Collected episodes",ylabel="Task return from state 0",title="Fixed-start greedy evaluation")
ax[1].set(xlabel="Collected episodes",ylabel="Goal-reaching training episodes",title="All three runs start at state 0")
ax[0].legend(fontsize=9,loc="lower right");ax[0].grid(alpha=.2);ax[1].grid(alpha=.2)
fig.tight_layout();savefig(fig,"shaping-and-initialization")
fig,ax=plt.subplots(1,2,figsize=(11.8,4))
x=[r["step"] for r in icm_history];enc=np.array([plain(r["encoder"]) for r in icm_history])
ax[0].plot(x,enc[:,0],label="Position coefficient w_x",color="#287f71",lw=2)
ax[0].plot(x,enc[:,1],label="Noise coefficient w_z",color="#c76c51",lw=2)
ax[0].set(xlabel="Module training step",ylabel="Encoder coefficient",title="Learn a feature for action prediction")
ax[0].legend();ax[0].grid(alpha=.2)
ax[1].semilogy(x,[max(1e-16,r["forward_half_MSE"]) for r in icm_history],label="Feature forward half-MSE",color="#287f71",lw=2)
ax[1].semilogy(x,[r["inverse_CE"] for r in icm_history],label="Inverse action CE",color="#3f5fa3",lw=2)
ax[1].axhline(.5,label="Raw independent-noise half-MSE floor",color="#c76c51",ls="--")
ax[1].set(xlabel="Module training step",ylabel="Loss",title="Balanced 16-transition toy dataset")
ax[1].legend(fontsize=9,loc="lower left");ax[1].grid(alpha=.2)
fig.tight_layout();savefig(fig,"icm-controlled-feature")
result={"experiment":"sparse-reward-shaping","source_script":str(Path(__file__).relative_to(ROOT)).replace("\\","/"),
        "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "environment":{"python":platform.python_version(),"numpy":np.__version__,"torch":torch.__version__,"threads":2,"dtype":"float64"},
        "groups":groups,"checks":checks,"check_count":len(checks),"all_passed":all(c["passed"] for c in checks)}
pout=OUT/"results.json";pout.write_text(json.dumps(plain(result),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"groups":len(groups),"checks":len(checks),"all_passed":result["all_passed"],
                 "script_sha256":result["script_sha256"],"results_sha256":hashlib.sha256(pout.read_bytes()).hexdigest(),
                 "training_goal_counts":[r["goals"] for r in [raw_run,shaped_run,init_run]]}),flush=True)
