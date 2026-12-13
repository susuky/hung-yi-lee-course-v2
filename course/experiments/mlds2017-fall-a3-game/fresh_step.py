"""One on-policy REINFORCE update and one replay-based DQN update."""
import json
import numpy as np
import torch
from torch.distributions import Categorical
from core import ROOT,OUT,Policy,QNet,seed_all,dqn_update
from envs import make_pong,pg_preprocess,rally_returns

def collect_policy_episode():
    seed_all(20171217)
    model=Policy()
    data=torch.load(OUT/"pg-reinforce.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(data["state_dict"]);model.eval()
    torch.manual_seed(20171217)
    env=make_pong();obs,info=env.reset(seed=20171217)
    states=[];actions=[];rewards=[];old_log_probs=[];previous=None
    while True:
        frame=pg_preprocess(obs)
        delta=frame if previous is None else frame-previous
        previous=frame
        with torch.no_grad():
            distribution=Categorical(logits=model(torch.from_numpy(delta[None])))
            action=distribution.sample()
            logp=float(distribution.log_prob(action))
        states.append(delta);actions.append(int(action));old_log_probs.append(logp)
        obs,reward,terminated,truncated,info=env.step(int(action));rewards.append(float(reward))
        if terminated or truncated:break
    env.close()
    np.savez_compressed(ROOT/"data/pong-on-policy.npz",states=np.stack(states),actions=actions,
                        rewards=rewards,old_log_probs=old_log_probs)
    return {"seed":20171217,"steps":len(rewards),"raw_score":sum(rewards),
            "checkpoint":"outputs/pg-reinforce.pt","policy":"categorical draw from the unchanged checkpoint"}

def policy_step():
    model=Policy()
    data=torch.load(OUT/"pg-reinforce.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(data["state_dict"]);model.train()
    sample=np.load(ROOT/"data/pong-on-policy.npz")
    states=sample["states"];actions=sample["actions"]
    returns=rally_returns(sample["rewards"])
    weights=(returns-returns.mean())/(returns.std()+1e-8)
    before=model.net[-1].weight.detach().clone()
    opt=torch.optim.RMSprop(model.parameters(),lr=0.0001)
    opt.zero_grad();total_loss=0.;log_error=0.
    for first in range(0,len(actions),256):
        logits=model(torch.from_numpy(states[first:first+256]))
        logp=Categorical(logits=logits).log_prob(torch.tensor(actions[first:first+256]))
        old=torch.tensor(sample["old_log_probs"][first:first+256],dtype=logp.dtype)
        log_error=max(log_error,float((logp.detach()-old).abs().max()))
        loss=-(logp*torch.from_numpy(weights[first:first+256])).sum()
        loss.backward();total_loss+=float(loss.detach())
    grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),10.0))
    opt.step()
    return {"trajectory_steps":len(actions),"raw_score":float(sample["rewards"].sum()),
            "maximum_old_log_probability_difference":log_error,
            "return_mean":float(returns.mean()),"return_std":float(returns.std()),
            "loss_sum":total_loss,"gradient_norm_before_clip":grad,
            "last_layer_weight_change_l2":float((model.net[-1].weight.detach()-before).norm()),
            "optimizer":"fresh RMSprop state; learning_rate=0.0001","saved_checkpoint_modified":False}

def q_step():
    seed_all(20171217)
    model=QNet();target=QNet()
    data=torch.load(OUT/"dqn-lr-3e-4.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(data["state_dict"]);target.load_state_dict(model.state_dict())
    sample=np.load(ROOT/"data/breakout-transitions.npz")
    ids=np.random.default_rng(20171217).choice(len(sample["actions"]),32,replace=False)
    batch=(torch.from_numpy(sample["states"][ids]),torch.tensor(sample["actions"][ids]),
           torch.tensor(sample["rewards"][ids],dtype=torch.float32),
           torch.from_numpy(sample["next_states"][ids]),
           torch.tensor(sample["terminals"][ids],dtype=torch.float32))
    before=model.advantage.weight.detach().clone()
    opt=torch.optim.Adam(model.parameters(),lr=0.0003)
    metrics=dqn_update(model,target,opt,batch)
    metrics.update({"sampled_indices":ids.tolist(),"terminal_transitions":int(batch[-1].sum()),
        "target_gradient_tensors":sum(p.grad is not None for p in target.parameters()),
        "last_layer_weight_change_l2":float((model.advantage.weight.detach()-before).norm()),
        "optimizer":"fresh Adam state; learning_rate=0.0003","saved_checkpoint_modified":False})
    return metrics

def main():
    trajectory=collect_policy_episode()
    record={"trajectory":trajectory,"pg_update":policy_step(),"dqn_update":q_step()}
    (OUT/"fresh-one-step.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(record,ensure_ascii=False),flush=True)

if __name__=="__main__":main()
