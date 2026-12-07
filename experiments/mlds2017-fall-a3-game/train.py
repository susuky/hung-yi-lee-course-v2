"""Train and evaluate real Atari policies; no downloaded model weights."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from core import ROOT,OUT,Policy,QNet,Replay,seed_all,dqn_update
from envs import make_pong,make_breakout,pg_preprocess,rally_returns

def write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")

@torch.no_grad()
def evaluate(kind,model=None,episodes=None,seed=11037,epsilon=0.01,episode_life=True):
    rng=seed_all(seed)
    env=make_pong() if kind=="pg" else make_breakout(training=False,episode_life=episode_life)
    episodes=episodes or (30 if kind=="pg" else 100)
    obs,info=env.reset(seed=seed)
    scores,lengths,game_overs,life_losses=[],[],0,0
    started=time.perf_counter()
    for ep in range(episodes):
        if ep:
            obs,info=env.reset()
        prev=None;score=0.;steps=0
        while True:
            if model is None:
                action=int(rng.integers(env.action_space.n))
            elif kind=="pg":
                current=pg_preprocess(obs)
                delta=current if prev is None else current-prev
                prev=current
                logits=model(torch.from_numpy(delta[None]))
                action=int(Categorical(logits=logits).sample().item())
            elif rng.random()<epsilon:
                action=int(rng.integers(env.action_space.n))
            else:
                action=int(model(torch.from_numpy(obs[None])).argmax(1).item())
            obs,reward,terminated,truncated,info=env.step(action)
            score+=float(reward);steps+=1
            if terminated or truncated:
                game_overs+=int(info.get("real_game_over",terminated or truncated))
                life_losses+=int(info.get("life_lost",False))
                break
        scores.append(score);lengths.append(steps)
    env.close()
    return {"episodes":episodes,"episode_life":episode_life if kind=="dqn" else False,
            "reward_clipping":False,"seed":seed,"selection":"uniform" if model is None else ("categorical" if kind=="pg" else f"epsilon_greedy_{epsilon}"),
            "scores":scores,"lengths":lengths,"mean":float(np.mean(scores)),"std":float(np.std(scores)),
            "real_game_over_count":game_overs,"life_loss_count":life_losses,
            "elapsed_seconds":time.perf_counter()-started}

def pg_train(args):
    seed_all(args.seed)
    model=Policy()
    opt=torch.optim.RMSprop(model.parameters(),lr=args.lr)
    env=make_pong()
    obs,info=env.reset(seed=args.seed)
    log=[];total_steps=0;start=time.perf_counter()
    for episode in range(1,args.episodes+1):
        if episode>1:obs,info=env.reset()
        states,actions,rewards=[],[],[]
        previous=None
        while True:
            frame=pg_preprocess(obs)
            delta=frame if previous is None else frame-previous
            previous=frame
            with torch.no_grad():
                action=int(Categorical(logits=model(torch.from_numpy(delta[None]))).sample().item())
            obs,reward,terminated,truncated,info=env.step(action)
            states.append(delta);actions.append(action);rewards.append(float(reward));total_steps+=1
            if terminated or truncated:break
        returns=rally_returns(rewards,args.gamma)
        advantage=(returns-returns.mean())/(returns.std()+1e-8)
        opt.zero_grad();loss_sum=0.
        # Chunking preserves the sum over time while bounding activation memory.
        for first in range(0,len(states),256):
            x=torch.from_numpy(np.stack(states[first:first+256]))
            act=torch.tensor(actions[first:first+256])
            weight=torch.from_numpy(advantage[first:first+256])
            loss=-(Categorical(logits=model(x)).log_prob(act)*weight).sum()
            loss.backward();loss_sum+=float(loss.detach())
        grad=float(nn.utils.clip_grad_norm_(model.parameters(),10.0))
        opt.step()
        row={"episode":episode,"steps":total_steps,"episode_steps":len(rewards),
             "raw_return":sum(rewards),"loss_sum":loss_sum,"grad_norm_before_clip":grad,
             "nonzero_rewards":int(np.count_nonzero(rewards))}
        log.append(row)
        write_json(OUT/f"{args.label}-progress.json",{"config":vars(args),"history":log,"elapsed_seconds":time.perf_counter()-start})
        if episode%5==0:print(json.dumps({"label":args.label,**row}),flush=True)
    env.close()
    checkpoint={"kind":"pg","state_dict":model.state_dict(),"config":vars(args),"steps":total_steps}
    torch.save(checkpoint,OUT/f"{args.label}.pt")
    result={"kind":"pg","config":vars(args),"parameters":sum(p.numel() for p in model.parameters()),
            "history":log,"training_seconds":time.perf_counter()-start,
            "test":evaluate("pg",model,episodes=args.eval_episodes or 30)}
    write_json(OUT/f"{args.label}.json",result)
    print(json.dumps({"label":args.label,"steps":total_steps,"train_seconds":result["training_seconds"],"test_mean":result["test"]["mean"]}),flush=True)

def dqn_train(args):
    rng=seed_all(args.seed)
    model=QNet(dueling=args.dueling);target=QNet(dueling=args.dueling)
    target.load_state_dict(model.state_dict());target.eval()
    opt=torch.optim.Adam(model.parameters(),lr=args.lr)
    replay=Replay(args.capacity)
    env=make_breakout(training=True)
    obs,info=env.reset(seed=args.seed)
    episodes=[];updates=[];raw_total=0.;clipped_total=0.;ep_steps=0;update_count=0
    start=time.perf_counter()
    for step in range(1,args.steps+1):
        epsilon=1.0-0.9*min(step/args.exploration_steps,1.)
        if rng.random()<epsilon:
            action=int(rng.integers(env.action_space.n))
        else:
            with torch.no_grad():
                action=int(model(torch.from_numpy(obs[None])).argmax(1).item())
        nxt,reward,terminated,truncated,info=env.step(action)
        # Life-loss is terminal under the original wrapper; time-limit truncation bootstraps.
        replay.add(obs,action,reward,nxt,terminated)
        raw_total+=info["raw_reward"];clipped_total+=reward;ep_steps+=1
        obs=nxt
        if step>=args.warmup and step%args.train_every==0:
            values=dqn_update(model,target,opt,replay.sample(args.batch_size,rng),args.gamma,args.double)
            update_count+=1
            if update_count%25==0 or update_count==1:
                updates.append({"steps":step,"update":update_count,"epsilon":epsilon,**values})
        if step%args.target_every==0:
            target.load_state_dict(model.state_dict())
        if terminated or truncated:
            episodes.append({"episode":len(episodes)+1,"steps":step,"episode_steps":ep_steps,
                             "raw_return":raw_total,"clipped_return":clipped_total,
                             "real_game_over":bool(info.get("real_game_over",False)),
                             "life_lost":bool(info.get("life_lost",False))})
            obs,info=env.reset();raw_total=0.;clipped_total=0.;ep_steps=0
        if step%1000==0:
            progress={"config":vars(args),"history":episodes,"updates":updates,"steps":step,
                      "elapsed_seconds":time.perf_counter()-start}
            write_json(OUT/f"{args.label}-progress.json",progress)
            print(json.dumps({"label":args.label,"steps":step,"episodes":len(episodes),
                              "recent30_raw":float(np.mean([r["raw_return"] for r in episodes[-30:]])) if episodes else None,
                              "seconds":progress["elapsed_seconds"]}),flush=True)
    env.close()
    checkpoint={"kind":"dqn","state_dict":model.state_dict(),"config":vars(args),"steps":args.steps}
    torch.save(checkpoint,OUT/f"{args.label}.pt")
    result={"kind":"dqn","config":vars(args),"parameters":sum(p.numel() for p in model.parameters()),
            "history":episodes,"updates":updates,"update_count":update_count,
            "training_seconds":time.perf_counter()-start,
            "test":evaluate("dqn",model,episodes=args.eval_episodes or 100)}
    write_json(OUT/f"{args.label}.json",result)
    print(json.dumps({"label":args.label,"train_seconds":result["training_seconds"],"test_mean":result["test"]["mean"]}),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["pg","dqn","random"])
    p.add_argument("--label",default="pg")
    p.add_argument("--seed",type=int,default=20171127)
    p.add_argument("--lr",type=float,default=0.0003)
    p.add_argument("--gamma",type=float,default=0.99)
    p.add_argument("--episodes",type=int,default=60)
    p.add_argument("--steps",type=int,default=16000)
    p.add_argument("--eval-episodes",type=int,default=0)
    p.add_argument("--capacity",type=int,default=4096)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--warmup",type=int,default=512)
    p.add_argument("--train-every",type=int,default=4)
    p.add_argument("--target-every",type=int,default=500)
    p.add_argument("--exploration-steps",type=int,default=10000)
    p.add_argument("--double",action="store_true")
    p.add_argument("--dueling",action="store_true")
    args=p.parse_args()
    if args.mode=="random":
        out={"pg":evaluate("pg"),"dqn":evaluate("dqn")}
        write_json(OUT/"random-baselines.json",out)
        print(json.dumps({k:{"mean":v["mean"],"episodes":v["episodes"]} for k,v in out.items()}),flush=True)
    elif args.mode=="pg":
        pg_train(args)
    else:
        dqn_train(args)
if __name__=="__main__":main()
