"""Experiments for the 2020 advanced-RL TA lesson. All data are generated locally."""
from pathlib import Path
import argparse, json, time
import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/rl2020-advanced-ta"
OUT.mkdir(parents=True,exist_ok=True)
SEEDS=[17,29,43]
HORIZON=12
BATCH=128
UPDATES=1000
torch.set_num_threads(1)

def save_json(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

class Agent(nn.Module):
    def __init__(self,feedback=True):
        super().__init__()
        self.memory=nn.GRUCell(4,12)
        self.head=nn.Linear(12,2)
        self.feedback=feedback
    def one_step(self,inp,hidden):
        if not self.feedback:
            inp=torch.cat([torch.zeros_like(inp[:,:3]),inp[:,3:]],dim=1)
        hidden=self.memory(inp,hidden)
        return self.head(hidden),hidden

def play(agent,p0,ua,ur,track=False):
    n=len(p0)
    hidden=torch.zeros((n,12),dtype=torch.float32)
    inp=torch.zeros((n,4),dtype=torch.float32);inp[:,3]=1.
    logs=[];ent=[];reward=[];action=[];probs=[];hiddens=[]
    for t in range(HORIZON):
        logits,hidden=agent.one_step(inp,hidden)
        p=torch.softmax(logits,dim=-1)
        a=(ua[:,t]>=p[:,0]).long()
        pr=torch.where(a==0,p0[:,t],1-p0[:,t])
        r=(ur[:,t]<pr).float()
        logs.append(torch.log(p.gather(1,a[:,None])[:,0]))
        ent.append(-(p*torch.log(p)).sum(1))
        reward.append(r);action.append(a);probs.append(p)
        if track:hiddens.append(hidden)
        inp=torch.cat([torch.nn.functional.one_hot(a,2).float(),r[:,None],torch.zeros(n,1)],dim=1)
    return {"logp":torch.stack(logs,1),"entropy":torch.stack(ent,1),
            "rewards":torch.stack(reward,1),"actions":torch.stack(action,1),
            "probabilities":torch.stack(probs,1),
            "hidden":torch.stack(hiddens,1) if track else None}

def parameter_pack(agent):
    result={name.replace(".","__"):p.detach().cpu().numpy().copy() for name,p in agent.named_parameters()}
    return result

def bayes_policy(p0,ua,ur):
    # The prior has two equally likely tasks: p(arm0)=.8 or .2.
    # For this complementary family either arm gives equally informative feedback.
    evidence_count=np.zeros(len(p0),dtype=np.int64); acts=[];rews=[];beliefs=[]
    for t in range(HORIZON):
        belief=1/(1+np.power(4.,-evidence_count))
        # Ties are sampled uniformly.
        p_arm0=np.where(evidence_count>0,1.,np.where(evidence_count<0,0.,.5))
        a=(ua[:,t]>=p_arm0).astype(int)
        r=(ur[:,t]<np.where(a==0,p0[:,t],1-p0[:,t])).astype(float)
        evidence=np.where(a==0,2*r-1,1-2*r)
        evidence_count+=evidence.astype(np.int64)
        acts.append(a);rews.append(r);beliefs.append(belief)
    return np.stack(acts,1),np.stack(rews,1),np.stack(beliefs,1)

def score(rewards):
    total=rewards.sum(1)
    return {"mean_total_reward":float(total.mean()),"std_total_reward":float(total.std(ddof=1)),
            "standard_error":float(total.std(ddof=1)/np.sqrt(len(total))),
            "reward_by_pull":rewards.mean(0).tolist(),
            "episodes":len(total)}

def evaluate(agent,seed,route):
    data={}
    reports={}
    rng=np.random.default_rng(seed+90000)
    n=2048
    task=(rng.random(n)<.5)
    ua=rng.random((n,HORIZON),dtype=np.float32)
    ur=rng.random((n,HORIZON),dtype=np.float32)
    for label,good in [("matched",.8),("closer_arms",.65),("switch_after_six",.8)]:
        p0=np.broadcast_to(np.where(task,good,1-good)[:,None],(n,HORIZON)).copy().astype(np.float32)
        if label=="switch_after_six":p0[:,6:]=1-p0[:,6:]
        with torch.no_grad():
            rollout=play(agent,torch.tensor(p0),torch.tensor(ua),torch.tensor(ur),track=True)
        for k in ["rewards","actions","probabilities","hidden"]:
            data[label+"__"+k]=rollout[k].numpy()
        data[label+"__p0"]=p0
        reports[label]=score(data[label+"__rewards"])
        reports[label]["mean_good_arm_probability"]=float(np.where(p0>.5,data[label+"__probabilities"][:,:,0],data[label+"__probabilities"][:,:,1]).mean())
        if label=="matched":
            ba,br,belief=bayes_policy(p0,ua,ur)
            ra=(ua>=.5).astype(int)
            rr=(ur<np.where(ra==0,p0,1-p0)).astype(float)
            oa=np.where(p0>.5,0,1)
            ore=(ur<np.maximum(p0,1-p0)).astype(float)
            data.update(bayes_actions=ba,bayes_rewards=br,bayes_beliefs=belief,random_actions=ra,random_rewards=rr,oracle_actions=oa,oracle_rewards=ore)
            reports["bayes_greedy"]=score(br)
            reports["random"]=score(rr)
            reports["oracle"]=score(ore)
    data.update(uniform_actions=ua,uniform_rewards=ur,**parameter_pack(agent))
    np.savez_compressed(OUT/f"metarl-{route}-seed-{seed}-evaluation.npz",**data)
    return reports

def run_one(seed,feedback):
    route="history" if feedback else "feedback_removed"
    torch.manual_seed(seed)
    agent=Agent(feedback)
    optimizer=torch.optim.Adam(agent.parameters(),lr=.003)
    rng=np.random.default_rng(seed+1000)
    baseline=torch.zeros(HORIZON)
    logs=[]
    checkpoints=[]
    start=time.perf_counter()
    for step in range(UPDATES):
        p0=np.broadcast_to(np.where(rng.random(BATCH)<.5,.8,.2)[:,None],(BATCH,HORIZON)).copy().astype(np.float32)
        ua=rng.random((BATCH,HORIZON),dtype=np.float32)
        ur=rng.random((BATCH,HORIZON),dtype=np.float32)
        roll=play(agent,torch.tensor(p0),torch.tensor(ua),torch.tensor(ur))
        returns=torch.flip(torch.cumsum(torch.flip(roll["rewards"],[1]),1),[1])
        advantage=returns-baseline[None,:]
        actor=-(roll["logp"]*advantage.detach()).mean()
        entropy=roll["entropy"].mean()
        loss=actor-.01*entropy
        optimizer.zero_grad();loss.backward()
        before_clip=float(torch.sqrt(sum((p.grad*p.grad).sum() for p in agent.parameters())))
        torch.nn.utils.clip_grad_norm_(agent.parameters(),1.)
        optimizer.step()
        baseline=.95*baseline+.05*returns.detach().mean(0)
        logs.append([step+1,float(roll["rewards"].sum(1).mean()),float(loss.detach()),float(entropy.detach()),before_clip])
        if step%100==0 or step==UPDATES-1:
            checkpoints.append({"update":step+1,"parameters":{k:v.tolist() for k,v in parameter_pack(agent).items()}})
        if (step+1)%250==0:print(json.dumps({"stage":"metarl","route":route,"seed":seed,"update":step+1,"last50_mean_return":float(np.array(logs[-50:])[:,1].mean())}),flush=True)
    evaluations=evaluate(agent,seed,route)
    np.savez_compressed(OUT/f"metarl-{route}-seed-{seed}-training.npz",trace=np.asarray(logs),**parameter_pack(agent))
    report={"route":route,"seed":seed,"updates":UPDATES,"batch_size":BATCH,"horizon":HORIZON,
            "training_interactions":UPDATES*BATCH*HORIZON,"input":"previous_action_onehot,previous_reward,trial_start",
            "feedback_removed":not feedback,"optimizer":"Adam","learning_rate":.003,"entropy_coefficient":.01,
            "gradient_clip_norm":1.,"baseline":"per-time-step exponential moving mean of sampled return-to-go, updated after gradient",
            "test_weight_updates":0,"dtype":"float32","evaluations":evaluations,
            "elapsed_seconds":time.perf_counter()-start,"checkpoints":checkpoints}
    save_json(OUT/f"metarl-{route}-seed-{seed}.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="checkpoints"},ensure_ascii=False),flush=True)
    return {k:v for k,v in report.items() if k!="checkpoints"}

def main():
    start=time.perf_counter()
    reports=[]
    for seed in SEEDS:
        for feedback in [True,False]:
            reports.append(run_one(seed,feedback))
            save_json(OUT/"metarl-results.json",{"experiment":"recurrent two-arm adaptation","runs":reports,"complete":False})
    save_json(OUT/"metarl-results.json",{"experiment":"recurrent two-arm adaptation","runs":reports,"complete":True,"elapsed_seconds":time.perf_counter()-start})
if __name__=="__main__":main()
