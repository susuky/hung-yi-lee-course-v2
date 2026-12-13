"""Learned dynamics, receding-horizon planning, population learning and worked numbers."""
from pathlib import Path
import json, time
import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/rl2020-advanced-ta";OUT.mkdir(parents=True,exist_ok=True)
SEEDS=[17,29,43]
torch.set_num_threads(1)
def save_json(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def true_step(x,a):return np.clip(.9*x+.35*a-.12*np.sin(2*x),-2.,2.)
def cost(x,a,g):return (x-g)**2+.02*a*a
def softmax(z):
    y=np.exp(z-np.max(z,axis=-1,keepdims=True));return y/y.sum(axis=-1,keepdims=True)
class Dynamics(nn.Module):
    def __init__(self):
        super().__init__();self.hidden=nn.Linear(2,16,dtype=torch.float64);self.out=nn.Linear(16,1,dtype=torch.float64)
    def forward(self,xa):return self.out(torch.tanh(self.hidden(xa))).squeeze(-1)
def packed(m):return {k.replace(".","__"):v.detach().numpy().copy() for k,v in m.named_parameters()}
def np_model(w,x,a):
    xa=np.stack([x,a],axis=-1)
    return (np.tanh(xa@w["hidden__weight"].T+w["hidden__bias"])@w["out__weight"].T+w["out__bias"])[...,0]
def train_model(seed,domain):
    torch.manual_seed(seed);m=Dynamics();optim=torch.optim.Adam(m.parameters(),lr=.01)
    rng=np.random.default_rng(seed+1000)
    width=2. if domain=="broad" else .45
    x=rng.uniform(-width,width,1024);a=rng.integers(-1,2,1024);y=true_step(x,a)
    xa=torch.tensor(np.stack([x,a],1));yt=torch.tensor(y)
    trace=[];checkpoints=[]
    for t in range(1600):
        loss=((m(xa)-yt)**2).mean()
        optim.zero_grad();loss.backward();optim.step()
        if t%20==0 or t==1599:trace.append([t+1,float(loss.detach())])
        if t%400==0 or t==1599:checkpoints.append({"update":t+1,"parameters":{k:v.tolist() for k,v in packed(m).items()}})
    w=packed(m)
    grid=np.linspace(-2,2,241)
    aa=np.tile(np.array([-1,0,1]),len(grid));xx=np.repeat(grid,3)
    predicted=np_model(w,xx,aa);truth=true_step(xx,aa)
    native_x=np.linspace(-width,width,241);native_a=np.tile([-1,0,1],241);native_x=np.repeat(native_x,3)
    native_error=np.mean((np_model(w,native_x,native_a)-true_step(native_x,native_a))**2)
    report={"seed":seed,"domain":domain,"updates":1600,"transitions":1024,"optimizer":"Adam","learning_rate":.01,
            "state_interval":[-width,width],"training_mse":float(np.mean((np_model(w,x,a)-y)**2)),
            "within_domain_grid_mse":float(native_error),"full_grid_mse":float(np.mean((predicted-truth)**2)),
            "parameters":65,"dtype":"float64"}
    np.savez_compressed(OUT/f"dynamics-{domain}-seed-{seed}.npz",train_x=x,train_a=a,train_y=y,
                        grid_x=xx,grid_a=aa,grid_true=truth,grid_predicted=predicted,trace=np.array(trace),**w)
    save_json(OUT/f"dynamics-{domain}-seed-{seed}.json",{**report,"checkpoints":checkpoints})
    print(json.dumps(report),flush=True)
    return w,report

def control_rollout(seed,w,label,horizon):
    n=48;steps=24;budget=192
    rng=np.random.default_rng(seed+8000)
    initial=rng.uniform(-1.5,1.5,n)
    goals=np.where(np.arange(n)%2==0,-1.,1.)
    # Identical action tapes are generated for all methods before use.
    tapes=rng.integers(-1,2,(steps,n,budget,8))
    tapes[:,:,0,:]=-1;tapes[:,:,1,:]=0;tapes[:,:,2,:]=1
    x=initial.copy();states=[x.copy()];actions=[];rewards=[];planned=[];actual=[];plans=[]
    for t in range(steps):
        if label=="random":
            a=tapes[t,:,3,0]
            prediction=np.full(n,np.nan);true_plan=np.full(n,np.nan);selected=np.zeros((n,8),int)
        else:
            candidate=tapes[t,:,:,:horizon]
            xx=np.broadcast_to(x[:,None],(n,budget)).copy()
            total=np.zeros((n,budget))
            for k in range(horizon):
                aa=candidate[:,:,k]
                xx=true_step(xx,aa) if w is None else np_model(w,xx,aa)
                total+=cost(xx,aa,goals[:,None])
            index=np.argmin(total,axis=1)
            selected=np.zeros((n,8),int);selected[:,:horizon]=candidate[np.arange(n),index]
            a=selected[:,0]
            prediction=total[np.arange(n),index]
            yy=x.copy();true_plan=np.zeros(n)
            for k in range(horizon):
                yy=true_step(yy,selected[:,k]);true_plan+=cost(yy,selected[:,k],goals)
        x=true_step(x,a);r=-cost(x,a,goals)
        states.append(x.copy());actions.append(a.copy());rewards.append(r.copy())
        planned.append(prediction);actual.append(true_plan);plans.append(selected)
    data={"initial":initial,"goals":goals,"states":np.stack(states,1),"actions":np.stack(actions,1),
          "rewards":np.stack(rewards,1),"predicted_plan_cost":np.stack(planned,1),
          "true_same_plan_cost":np.stack(actual,1),"selected_action_sequences":np.stack(plans,1),
          "candidate_action_sequences":tapes,"horizon":np.array(horizon)}
    np.savez_compressed(OUT/f"control-{label}-seed-{seed}.npz",**data)
    sums=data["rewards"].sum(1)
    return {"seed":seed,"method":label,"horizon":horizon,"planning_candidates":budget,"episodes":n,"steps":steps,
            "mean_return":float(sums.mean()),"std_return":float(sums.std(ddof=1)),
            "final_abs_error":float(np.abs(x-goals).mean()),
            "mean_plan_optimism":None if label=="random" else float(np.mean(data["true_same_plan_cost"]-data["predicted_plan_cost"]))}

def multistep_probe(seed,w,domain):
    rng=np.random.default_rng(seed+9500)
    x0=rng.uniform(-1.5,1.5,300);aa=rng.integers(-1,2,(300,20))
    true=[x0.copy()];pred=[x0.copy()]
    for t in range(20):
        true.append(true_step(true[-1],aa[:,t]));pred.append(np_model(w,pred[-1],aa[:,t]))
    truth=np.stack(true,1);prediction=np.stack(pred,1)
    mse=((truth-prediction)**2).mean(0)
    np.savez_compressed(OUT/f"rollout-error-{domain}-seed-{seed}.npz",initial=x0,actions=aa,truth=truth,prediction=prediction,mse_by_step=mse)
    return {"seed":seed,"domain":domain,"mse_by_step":mse.tolist()}

A=np.array([[0.,-1.,1.],[1.,0.,-1.],[-1.,1.,0.]]) # rock, paper, scissors
def policy_metrics(p,q):
    current=float(p@A@q)
    row_gap=float(np.max(A@q)-current)
    col_gap=float(current-np.min(p@A))
    return current,row_gap+col_gap
def league_one(seed,route):
    rng=np.random.default_rng(seed)
    zp=rng.normal(0,.6,3);zq=rng.normal(0,.6,3)
    history_p=[softmax(zp)];history_q=[softmax(zq)]
    archives_p=[history_p[0].copy()];archives_q=[history_q[0].copy()]
    gradp=[];gradq=[];opponents_p=[];opponents_q=[]
    update_count=2000;lr=.3
    for t in range(update_count):
        p=history_p[-1];q=history_q[-1]
        if route=="latest":
            oppq=q;oppp=p
        elif route=="archive":
            oppq=np.mean(archives_q,axis=0);oppp=np.mean(archives_p,axis=0)
        else:
            # A specialist probes the current weakest matchup; it is mixed with old opponents.
            best_col=np.eye(3)[np.argmin(p@A)]
            best_row=np.eye(3)[np.argmax(A@q)]
            oppq=.5*np.mean(archives_q,axis=0)+.5*best_col
            oppp=.5*np.mean(archives_p,axis=0)+.5*best_row
        utility_p=A@oppq;utility_q=-(oppp@A)
        gp=p*(utility_p-p@utility_p);gq=q*(utility_q-q@utility_q)
        zp=zp+lr*gp;zq=zq+lr*gq
        history_p.append(softmax(zp));history_q.append(softmax(zq))
        gradp.append(gp);gradq.append(gq);opponents_q.append(oppq);opponents_p.append(oppp)
        if (t+1)%20==0:
            archives_p.append(history_p[-1].copy());archives_q.append(history_q[-1].copy())
    hp=np.array(history_p);hq=np.array(history_q)
    average_p=np.cumsum(hp,0)/np.arange(1,len(hp)+1)[:,None]
    average_q=np.cumsum(hq,0)/np.arange(1,len(hq)+1)[:,None]
    metrics=np.array([policy_metrics(p,q) for p,q in zip(hp,hq)])
    avgmetrics=np.array([policy_metrics(p,q) for p,q in zip(average_p,average_q)])
    np.savez_compressed(OUT/f"league-{route}-seed-{seed}.npz",payoff=A,policy_p=hp,policy_q=hq,
                        gradient_p=np.array(gradp),gradient_q=np.array(gradq),opponent_p=np.array(opponents_p),
                        opponent_q=np.array(opponents_q),average_p=average_p,average_q=average_q,
                        metrics=metrics,average_metrics=avgmetrics)
    return {"seed":seed,"route":route,"updates":update_count,"learning_rate":lr,"archive_every":20,
            "final_p":hp[-1].tolist(),"final_q":hq[-1].tolist(),"current_nashconv":float(metrics[-1,1]),
            "average_nashconv":float(avgmetrics[-1,1]),"last200_current_nashconv":float(metrics[-200:,1].mean()),
            "last200_average_nashconv":float(avgmetrics[-200:,1].mean())}

def mechanisms():
    p=np.array([.8,.2]);q0=np.array([.5,.5]);q_good=np.array([.75,.25]);q_bad=np.array([.1,.9])
    kl=lambda p,q:float(np.sum(p*np.log(p/q)))
    cond=np.array([[.8,.2],[.2,.8]])
    action_prior=np.array([.5,.5]);marginal=action_prior@cond
    influence=[kl(row,marginal) for row in cond]
    skew=np.array([.9,.1]);skew_marginal=skew@cond
    skew_influence=[kl(row,skew_marginal) for row in cond]
    gamma=.9;lam=.6;rewards=np.array([1.,0.,2.]);values=np.array([.4,.7,0.])
    target=0.;return_trace=[]
    for r,v in zip(rewards[::-1],values[::-1]):
        target=float(r+gamma*((1-lam)*v+lam*target));return_trace.append(target)
    def lreturn(l):
        g=0.
        for r,v in zip(rewards[::-1],values[::-1]):g=r+gamma*((1-l)*v+l*g)
        return float(g)
    eps=1e-6
    theta=.2;alpha=.1;task_targets=np.array([-1.,2.])
    adapted=theta-alpha*2*(theta-task_targets)
    outer_gradient=float(np.mean(2*(adapted-task_targets)*(1-2*alpha)))
    ref={"kl":{"p":p.tolist(),"uniform":kl(p,q0),"learned_prior":kl(p,q_good),"mismatched_prior":kl(p,q_bad),
               "entropy":float(-np.sum(p*np.log(p))),"log_action_count":float(np.log(2))},
         "influence":{"conditional":cond.tolist(),"action_prior":action_prior.tolist(),"marginal":marginal.tolist(),
                      "conditional_kl":influence,"mutual_information":float(action_prior@influence),
                      "skew_action_prior":skew.tolist(),"skew_marginal":skew_marginal.tolist(),
                      "skew_conditional_kl":skew_influence,"skew_mutual_information":float(skew@skew_influence)},
         "lambda_return":{"rewards":rewards.tolist(),"next_values":values.tolist(),"gamma":gamma,"lambda":lam,
                          "targets":return_trace[::-1],"lambda0":lreturn(0),"lambda1":lreturn(1),
                          "derivative_wrt_lambda":(lreturn(lam+eps)-lreturn(lam-eps))/(2*eps)},
         "maml_quadratic":{"theta":theta,"alpha":alpha,"tasks":task_targets.tolist(),"adapted":adapted.tolist(),
                           "outer_loss":float(np.mean((adapted-task_targets)**2)),
                           "full_outer_gradient":outer_gradient,
                           "first_order_gradient":float(np.mean(2*(adapted-task_targets)))},
         "centralized_critic":{"reward_table":[[1,0],[0,1]],"other_chooses_action0":[.2,.8],
                               "expected_q_own_action0":[.2,.8],"expected_q_own_action1":[.8,.2]},
         "rps":{"payoff":A.tolist(),"uniform_nashconv":policy_metrics(np.ones(3)/3,np.ones(3)/3)[1],
                "pure_rock_pair_nashconv":policy_metrics(np.array([1.,0,0]),np.array([1.,0,0]))[1]}}
    save_json(OUT/"mechanisms.json",ref)
    return ref

def main():
    start=time.perf_counter();models=[];controls=[];probes=[];leagues=[]
    for seed in SEEDS:
        for domain in ["broad","narrow"]:
            w,rec=train_model(seed,domain);models.append(rec)
            probes.append(multistep_probe(seed,w,domain))
            for h in [1,3,8]:
                r=control_rollout(seed,w,domain+"_h"+str(h),h);controls.append(r);print(json.dumps(r),flush=True)
        for label,h in [("oracle_h8",8),("random",1)]:
            controls.append(control_rollout(seed,None,label,h))
        save_json(OUT/"model-results.json",{"complete":False,"models":models,"control":controls,"rollout_probes":probes})
    save_json(OUT/"model-results.json",{"complete":True,"models":models,"control":controls,"rollout_probes":probes})
    for seed in SEEDS:
        for route in ["latest","archive","archive_specialist"]:
            r=league_one(seed,route);leagues.append(r);print(json.dumps(r),flush=True)
    save_json(OUT/"league-results.json",{"complete":True,"runs":leagues})
    mechanisms()
    print(json.dumps({"stage":"complete","model_runs":len(models),"control_runs":len(controls),"league_runs":len(leagues),"elapsed_seconds":time.perf_counter()-start}),flush=True)
if __name__=="__main__":main()
