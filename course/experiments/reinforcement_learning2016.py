"""Policy-gradient experiments for ML Lecture 23-1.
Run from the repository root with the project Torch environment.
All environments, policies, episodes and gradient calculations are included here.
"""
from pathlib import Path
import json, math, itertools, datetime
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/reinforcement-learning-2016"
SEEDS = [20261114, 20261115, 20261116]
STEPS, BATCH, LR = 320, 64, 0.025
ROUTES = ["full-return", "reward-to-go", "value-baseline", "learned-baseline", "immediate-only", "greedy-behavior"]
LABELS = {
    "full-return":"整局回報", "reward-to-go":"從現在往後的回報",
    "value-baseline":"回報減精確 V", "learned-baseline":"回報減學到的 V",
    "immediate-only":"只看眼前獎勵", "greedy-behavior":"收資料只選最大機率",
}
PATHS = [
    {"name":"領小獎","actions":[0],"rewards":[1.0],"environment_probability":1.0},
    {"name":"進通道後退回","actions":[1,0],"rewards":[-0.25,0.0],"environment_probability":1.0},
    {"name":"拿鑰匙開普通箱","actions":[1,1,0],"rewards":[-0.25,-0.25,1.0],"environment_probability":1.0},
    {"name":"大箱成功","actions":[1,1,1],"rewards":[-0.25,-0.25,6.0],"environment_probability":0.75},
    {"name":"大箱失手","actions":[1,1,1],"rewards":[-0.25,-0.25,-2.0],"environment_probability":0.25},
]
EYE = torch.eye(3)

def dump(path, obj):
    path=Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")

class Actor(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.first=nn.Linear(3,8)
        self.last=nn.Linear(8,2)
        rng=np.random.default_rng(seed)
        with torch.no_grad():
            self.first.weight.copy_(torch.from_numpy(rng.normal(0,0.18,(8,3))))
            self.first.bias.copy_(torch.from_numpy(rng.normal(0,0.04,8)))
            self.last.weight.copy_(torch.from_numpy(rng.normal(0,0.04,(2,8))))
            self.last.bias.copy_(torch.tensor([0.15,-0.15]))
    def forward(self,x):
        return self.last(torch.tanh(self.first(x)))

def flat(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()]).numpy().copy()

def unflat(model, x):
    k=0
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.as_tensor(x[k:k+p.numel()]).reshape_as(p));k+=p.numel()

def paramdict(model):
    return {name:p.detach().numpy().tolist() for name,p in model.named_parameters()}

def values_np(prob):
    q=np.zeros((3,2),dtype=np.float64)
    q[2]=[1.0,0.75*6+0.25*(-2)]
    v2=float(prob[2]@q[2])
    q[1]=[0.0,-0.25+v2]
    v1=float(prob[1]@q[1])
    q[0]=[1.0,-0.25+v1]
    v0=float(prob[0]@q[0])
    return np.array([v0,v1,v2]),q

def paths_torch(prob,gamma=1.0):
    probabilities=[];returns=[]
    for path in PATHS:
        pr=torch.as_tensor(path["environment_probability"])
        for s,a in enumerate(path["actions"]):pr=pr*prob[s,a]
        probabilities.append(pr)
        returns.append(sum(gamma**t*r for t,r in enumerate(path["rewards"])))
    ps=torch.stack(probabilities)
    rs=torch.tensor(returns)
    return ps,rs

def objective(model,gamma=1.0):
    probs=torch.softmax(model(EYE),dim=-1)
    ps,rs=paths_torch(probs,gamma)
    return (ps*rs).sum()

def rollout(prob, uniforms, greedy=False):
    n=len(uniforms)
    actions=(uniforms[:,:3] < prob[:,1][None,:]).astype(np.int64)
    if greedy: actions[:]=np.argmax(prob,axis=1)[None,:]
    mask=np.ones((n,3),dtype=np.float64)
    mask[:,1]=(actions[:,0]==1)
    mask[:,2]=mask[:,1]*(actions[:,1]==1)
    rewards=np.zeros((n,3),dtype=np.float64)
    rewards[:,0]=np.where(actions[:,0]==0,1.0,-0.25)
    rewards[:,1]=mask[:,1]*np.where(actions[:,1]==0,0.0,-0.25)
    big=np.where(uniforms[:,3]<0.75,6.0,-2.0)
    rewards[:,2]=mask[:,2]*np.where(actions[:,2]==0,1.0,big)
    actions[mask==0]=0
    rtg=np.flip(np.cumsum(np.flip(rewards,axis=1),axis=1),axis=1).copy()
    total=rewards.sum(axis=1)
    return actions,mask,rewards,rtg,total

def train(seed,route,tapes,steps=STEPS):
    model=Actor(seed)
    opt=torch.optim.Adam(model.parameters(),lr=LR)
    critic=nn.Parameter(torch.zeros(3))
    critic_opt=torch.optim.Adam([critic],lr=0.05)
    arrays={
      "parameters":np.empty((steps+1,50)), "policy":np.empty((steps+1,3,2)),
      "critic":np.empty((steps+1,3)), "actions":np.zeros((steps,BATCH,3),np.int64),
      "mask":np.zeros((steps,BATCH,3)), "rewards":np.zeros((steps,BATCH,3)),
      "return_to_go":np.zeros((steps,BATCH,3)), "weights":np.zeros((steps,BATCH,3)),
      "gradient":np.zeros((steps,50)), "actor_loss":np.zeros(steps),
      "critic_loss":np.zeros(steps), "sample_mean_return":np.zeros(steps),
      "expected_return":np.zeros(steps+1), "exact_values":np.zeros((steps+1,3)),
    }
    for step in range(steps+1):
        logits=model(EYE); logp=torch.log_softmax(logits,dim=-1)
        prob=logp.exp().detach().numpy()
        v,q=values_np(prob)
        arrays["parameters"][step]=flat(model)
        arrays["policy"][step]=prob
        arrays["critic"][step]=critic.detach().numpy()
        arrays["expected_return"][step]=v[0]
        arrays["exact_values"][step]=v
        if step==steps:break
        actions,mask,rewards,rtg,total=rollout(prob,tapes[step],route=="greedy-behavior")
        if route in ["full-return","greedy-behavior"]:weights=np.repeat(total[:,None],3,axis=1)
        elif route=="reward-to-go":weights=rtg.copy()
        elif route=="value-baseline":weights=rtg-v[None,:]
        elif route=="learned-baseline":weights=rtg-critic.detach().numpy()[None,:]
        elif route=="immediate-only":weights=rewards.copy()
        else:raise ValueError(route)
        weights=weights*mask
        selected=logp[torch.arange(3)[None,:],torch.as_tensor(actions)]
        loss=-(selected*torch.as_tensor(weights)).sum()/BATCH
        opt.zero_grad();loss.backward()
        arrays["gradient"][step]=np.concatenate([p.grad.numpy().reshape(-1) for p in model.parameters()])
        arrays["actor_loss"][step]=float(loss.detach())
        opt.step()
        if route=="learned-baseline":
            closs=(((critic[None,:]-torch.as_tensor(rtg))**2)*torch.as_tensor(mask)).sum()/mask.sum()
            critic_opt.zero_grad();closs.backward();critic_opt.step()
            arrays["critic_loss"][step]=float(closs.detach())
        for key,val in [("actions",actions),("mask",mask),("rewards",rewards),("return_to_go",rtg),("weights",weights)]:
            arrays[key][step]=val
        arrays["sample_mean_return"][step]=total.mean()
    path=OUT/f"{route}-seed-{seed}.npz"
    np.savez_compressed(path,**arrays)
    hidden=torch.tanh(model.first(EYE))
    final_probs=torch.softmax(model(EYE),dim=-1).detach().numpy()
    v,q=values_np(final_probs)
    final_paths=[]
    for p in PATHS:
        probability=p["environment_probability"]*np.prod([final_probs[s,a] for s,a in enumerate(p["actions"])])
        final_paths.append({**p,"probability":float(probability),"return":sum(p["rewards"])})
    final={
      "seed":seed,"route":route,"label":LABELS[route],"steps":steps,"batch_size":BATCH,
      "actor_parameters":paramdict(model),"actor_parameter_count":50,
      "hidden":hidden.detach().numpy().tolist(),"logits":model(EYE).detach().numpy().tolist(),
      "probabilities":final_probs.tolist(),"exact_values":v.tolist(),"exact_q":q.tolist(),
      "expected_return":float(v[0]),"critic_values":critic.detach().numpy().tolist(),
      "paths":final_paths,"episodes":int(steps*BATCH),"transitions":int(arrays["mask"].sum()),
      "optimizer_updates":{"actor":steps,"critic":steps if route=="learned-baseline" else 0},
      "history_path":str(path.relative_to(ROOT)).replace("\\","/"),
    }
    dump(OUT/f"{route}-seed-{seed}-final.json",final)
    return final

def softmax(z):
    x=np.exp(z-np.max(z));return x/x.sum()

def mechanisms():
    m=Actor(SEEDS[0])
    theta=flat(m)
    prob=torch.softmax(m(EYE),-1)
    ps,rs=paths_torch(prob)
    grad=np.concatenate([g.detach().numpy().reshape(-1) for g in torch.autograd.grad((ps*rs).sum(),tuple(m.parameters()),retain_graph=True)])
    score={}
    for s in range(3):
        for a in range(2):
            gs=torch.autograd.grad(torch.log(prob[s,a]),tuple(m.parameters()),retain_graph=True)
            score[(s,a)]=np.concatenate([g.detach().numpy().reshape(-1) for g in gs])
    v,q=values_np(prob.detach().numpy())
    path_data=[];estimators={k:[] for k in ["full_return","reward_to_go","value_baseline","immediate_only"]}
    for i,p in enumerate(PATHS):
        t=len(p["actions"]);r=np.array(p["rewards"]);gt=np.cumsum(r[::-1])[::-1]
        grads=np.array([score[(s,a)] for s,a in enumerate(p["actions"])])
        estimators["full_return"].append(r.sum()*grads.sum(axis=0))
        estimators["reward_to_go"].append((gt[:,None]*grads).sum(axis=0))
        estimators["value_baseline"].append(((gt-v[:t])[:,None]*grads).sum(axis=0))
        estimators["immediate_only"].append((r[:,None]*grads).sum(axis=0))
        path_data.append({**p,"probability":float(ps[i].detach()),"return":float(r.sum()),"return_to_go":gt.tolist()})
    probs=ps.detach().numpy()
    est={}
    for k,vs in estimators.items():
        a=np.array(vs);mean=probs@a
        trace=float((probs[:,None]*(a-mean)**2).sum())
        est[k]={"mean_gradient":mean.tolist(),"trace_variance":trace,"max_abs_difference_from_true_gradient":float(np.max(np.abs(mean-grad))),"path_gradients":a.tolist()}
    finite=[]
    for k in range(len(theta)):
        lo=theta.copy();hi=theta.copy();lo[k]-=1e-6;hi[k]+=1e-6
        unflat(m,hi);jhi=float(objective(m).detach())
        unflat(m,lo);jlo=float(objective(m).detach())
        finite.append((jhi-jlo)/(2e-6))
    unflat(m,theta)
    finite_error=float(np.max(np.abs(np.array(finite)-grad)))
    assert finite_error<2e-8
    assert est["full_return"]["max_abs_difference_from_true_gradient"]<1e-12
    assert est["reward_to_go"]["max_abs_difference_from_true_gradient"]<1e-12
    assert est["value_baseline"]["max_abs_difference_from_true_gradient"]<1e-12
    p=np.array([.2,.3,.5]);r=np.array([2.,1.,4.])
    scores=np.eye(3)-p[None,:];j=float(p@r);g=(p*r)@scores
    weighted_norm=(scores**2).sum(axis=1)
    bstar=float((p*r*weighted_norm).sum()/(p*weighted_norm).sum())
    baseline_table=[]
    for name,b in [("zero",0.),("value",j),("minimum_trace",bstar),("too_large",10.)]:
        pathg=(r-b)[:,None]*scores;mean=p@pathg
        baseline_table.append({"name":name,"baseline":b,"mean_gradient":mean.tolist(),"trace_variance":float((p[:,None]*(pathg-mean)**2).sum())})
    batch_baselines=[]
    for n in range(1,6):
        ordinary=np.zeros(3);centered=np.zeros(3);loo=np.zeros(3)
        for acts in itertools.product(range(3),repeat=n):
            a=np.array(acts);pr=float(np.prod(p[a]));re=r[a];sc=scores[a]
            ordinary+=pr*(re[:,None]*sc).mean(axis=0)
            centered+=pr*((re-re.mean())[:,None]*sc).mean(axis=0)
            if n>1:loo+=pr*((re-(re.sum()-re)/(n-1))[:,None]*sc).mean(axis=0)
        batch_baselines.append({"episodes":n,"plain":ordinary.tolist(),"same_batch_mean":centered.tolist(),"leave_one_out":loo.tolist() if n>1 else None,"expected_same_batch_multiplier":(n-1)/n})
    two_p=np.array([.25,.75]);two_r=np.array([2.,1.])
    two_score=np.eye(2)-two_p[None,:]
    two_dprob=two_p[:,None]*two_score
    correct=(two_p*two_r)@two_score;wrong=(two_p*two_r)@two_dprob
    eta=.2;z=np.log(p);chosen=1
    single_updates=[]
    for name,b in [("without_baseline",0.),("value_baseline",j)]:
        gg=(r[chosen]-b)*scores[chosen]
        single_updates.append({"name":name,"baseline":b,"sampled_action":chosen,"sampled_reward":float(r[chosen]),"ascent_gradient":gg.tolist(),"learning_rate":eta,"before":p.tolist(),"after":softmax(z+eta*gg).tolist()})
    discount=[]
    for gamma in [0.,.25,.5,.6,.75,.9,1.]:
        long=-.25-.25*gamma+4*gamma**2
        discount.append({"gamma":gamma,"small_prize":1.,"big_box_expected_return":long,"preferred":"big_box" if long>1 else "small_prize"})
    mc=np.array([0.,.75]);td=np.array([.75,.75])
    result={
      "environment":{"states":["入口","通道","寶箱前"],"terminal":"結束","paths":PATHS,
        "gamma":1.0,"optimal_values":[3.5,3.75,4.0],"optimal_actions":[1,1,1],"optimal_expected_return":3.5},
      "actor":{"structure":"3 one-hot inputs → Linear(3,8) → tanh → Linear(8,2) → softmax","parameters":50,"initial":paramdict(m)},
      "initial":{"probabilities":prob.detach().numpy().tolist(),"values":v.tolist(),"q":q.tolist(),"paths":path_data,"expected_return":float(v[0]),"true_gradient":grad.tolist(),"finite_difference_gradient":finite,"finite_difference_max_abs_error":finite_error,"estimators":est},
      "bandit_baselines":{"probabilities":p.tolist(),"rewards":r.tolist(),"expected_reward":j,"true_gradient":g.tolist(),"scores":scores.tolist(),"table":baseline_table,"same_batch":batch_baselines,"single_updates":single_updates},
      "log_probability_example":{"probabilities":two_p.tolist(),"rewards":two_r.tolist(),"four_samples":{"action_a":1,"action_b":3},"correct_score_gradient":correct.tolist(),"incorrect_probability_gradient":wrong.tolist()},
      "return_example":{"rewards":[-.25,-.25,6.],"full_return":[5.5,5.5,5.5],"reward_to_go":[5.5,5.75,6.],"immediate":[-.25,-.25,6.]},
      "discount":discount,
      "per_step_cost":{"original":{"small":1.,"long":3.5},"subtract_two_each_step":{"small":-1.,"long":-2.5}},
      "mc_td_official_example":{"episodes":[{"states":["A","B"],"rewards":[0,0]}]+[{"states":["B"],"rewards":[1]}]*6+[{"states":["B"],"rewards":[0]}],"batch_mc_values":mc.tolist(),"batch_td_fixed_point":td.tolist(),"terminal_value":0,"gamma":1,"empirical_reward_B":.75},
    }
    dump(OUT/"mechanisms.json",result)
    return result

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    mech=mechanisms()
    results=[]
    for seed in SEEDS:
        tapes=np.random.default_rng(seed+1000).random((STEPS,BATCH,4))
        np.savez_compressed(OUT/f"uniforms-seed-{seed}.npz",uniforms=tapes)
        for route in ROUTES:
            record=train(seed,route,tapes)
            results.append(record)
            print(f"{seed} {route:18s} J={record['expected_return']:.6f} p1={np.array(record['probabilities'])[:,1].round(4).tolist()}",flush=True)
    summary={
      "status":"completed","created_at":datetime.datetime.now(datetime.timezone.utc).isoformat(),
      "torch_version":torch.__version__,"numpy_version":np.__version__,"device":"cpu","dtype":"float64",
      "seeds":SEEDS,"steps_per_run":STEPS,"episodes_per_batch":BATCH,"actor_learning_rate":LR,
      "actor_optimizer":"Adam defaults, no weight decay","critic_optimizer":"Adam lr=0.05",
      "initialization":"same actor initialization and common uniform tapes across routes within each seed",
      "objective":"expected undiscounted return per episode; sum each episode's step terms then divide by 64",
      "evaluation":"exact enumeration of the five possible terminal trajectories",
      "routes":ROUTES,"labels":LABELS,"runs":results,
      "optimizer_updates":{"actor":len(SEEDS)*len(ROUTES)*STEPS,"critic":len(SEEDS)*STEPS},
      "episodes":sum(r["episodes"] for r in results),"transitions":sum(r["transitions"] for r in results),
      "true_gradient_check":mech["initial"]["finite_difference_max_abs_error"],
    }
    dump(OUT/"results.json",summary)
    print("COMPLETED",json.dumps({"runs":len(results),"updates":summary["optimizer_updates"],"episodes":summary["episodes"],"max_gradient_error":summary["true_gradient_check"]}),flush=True)
    return summary

if __name__=="__main__":main()
