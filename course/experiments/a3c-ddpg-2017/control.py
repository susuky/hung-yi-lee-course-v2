"""A3C (CartPole) and DDPG (Pendulum), added executable examples for MLDS2017.
Run as a script for Windows spawn: python control.py a3c --steps 200000
or: python control.py ddpg --steps 30000
"""
from pathlib import Path
import argparse, copy, csv, json, math, platform, time
import numpy as np
import torch
from torch import nn
import torch.multiprocessing as mp
import gymnasium as gym

HERE = Path(__file__).resolve().parent


def runtime():
    return {'python': platform.python_version(), 'torch': torch.__version__,
            'numpy': np.__version__, 'gymnasium': gym.__version__, 'device': 'cpu'}


def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(4,64), nn.Tanh(), nn.Linear(64,64), nn.Tanh())
        self.policy = nn.Linear(64,2)
        self.value = nn.Linear(64,1)
        for layer in self.modules():
            if isinstance(layer,nn.Linear):
                nn.init.orthogonal_(layer.weight, math.sqrt(2)); nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.policy.weight, .01)
        nn.init.orthogonal_(self.value.weight, 1.)

    def forward(self, x):
        h = self.trunk(x)
        return self.policy(h), self.value(h).squeeze(-1)


def n_step_returns(rewards, bootstrap, gamma):
    """The rollout stops at an episode boundary; bootstrap is zero only at termination."""
    out = []
    r = float(bootstrap)
    for reward in reversed(rewards):
        r = float(reward) + gamma*r
        out.append(r)
    return list(reversed(out))


def shared_rmsprop_step(global_model, square_avgs, local_model, lr, alpha=.99, eps=1e-5):
    """Hogwild parameter/statistic updates. Each worker owns its gradient buffers."""
    with torch.no_grad():
        for global_p, avg, local_p in zip(global_model.parameters(), square_avgs, local_model.parameters()):
            g = local_p.grad
            avg.mul_(alpha).addcmul_(g,g,value=1-alpha)
            global_p.addcdiv_(g, avg.sqrt().add_(eps), value=-lr)


def a3c_worker(rank, global_model, square_avgs, steps_counter, updates_counter, cfg, output):
    torch.set_num_threads(1)
    seed = cfg['seed'] + 1000*rank
    torch.manual_seed(seed)
    env = gym.make('CartPole-v1')
    obs, _ = env.reset(seed=seed)
    local = ActorCritic()
    steps = 0; episode_return = 0.; episode_length = 0
    episodes = []; updates = []
    budget = cfg['steps']//cfg['workers'] + int(rank < cfg['steps']%cfg['workers'])
    while steps < budget:
        # There is no barrier: another worker may update the shared model during collection.
        copied_after = updates_counter.value
        local.load_state_dict(global_model.state_dict())
        log_probs = []; values = []; entropies = []; rewards = []
        terminated = truncated = False
        for _ in range(min(cfg['n_steps'], budget-steps)):
            logits, value = local(torch.as_tensor(obs, dtype=torch.float32))
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            next_obs, reward, terminated, truncated, _ = env.step(int(action))
            log_probs.append(dist.log_prob(action)); values.append(value)
            entropies.append(dist.entropy()); rewards.append(float(reward))
            obs = next_obs; steps += 1; episode_return += reward; episode_length += 1
            if terminated or truncated: break
        with torch.no_grad():
            bootstrap = 0. if terminated else float(local(torch.as_tensor(obs,dtype=torch.float32))[1])
        returns = torch.tensor(n_step_returns(rewards,bootstrap,cfg['gamma']),dtype=torch.float32)
        value_tensor = torch.stack(values)
        advantage = returns - value_tensor
        policy_loss = -(torch.stack(log_probs)*advantage.detach()).sum()
        value_loss = advantage.square().sum()
        entropy = torch.stack(entropies).sum()
        loss = policy_loss + cfg['value_coef']*value_loss - cfg['entropy_coef']*entropy
        local.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(nn.utils.clip_grad_norm_(local.parameters(),cfg['grad_clip']))
        # This lock counts samples only. Model parameters and RMSProp statistics remain unlocked.
        with steps_counter.get_lock():
            steps_counter.value += len(rewards)
            global_steps = steps_counter.value
        lr = cfg['lr'] * max(0.,1-global_steps/cfg['steps'])
        finished_before = updates_counter.value
        shared_rmsprop_step(global_model,square_avgs,local,lr,cfg['rms_alpha'],cfg['rms_eps'])
        with updates_counter.get_lock():
            updates_counter.value += 1
            global_update = updates_counter.value
        updates.append({'worker':rank,'local_steps':steps,'global_steps':global_steps,
                        'global_update':global_update,'rollout_length':len(rewards),
                        'other_completed_updates':finished_before-copied_after,
                        'bootstrap':bootstrap,'terminated':bool(terminated),'truncated':bool(truncated),
                        'policy_loss':float(policy_loss.detach()),'value_squared_sum':float(value_loss.detach()),
                        'entropy_sum':float(entropy.detach()),'grad_norm_before_clip':grad_norm,'lr':lr})
        if terminated or truncated:
            episodes.append({'worker':rank,'seed':seed,'global_steps':global_steps,
                             'return':float(episode_return),'length':episode_length,
                             'terminated':bool(terminated),'truncated':bool(truncated)})
            obs, _ = env.reset()
            episode_return = 0.; episode_length = 0
    env.close()
    save_json(Path(output)/f'worker-{rank}.json',{'worker':rank,'seed':seed,'steps':steps,
              'unfinished_episode_steps':episode_length,'episodes':episodes,'updates':updates})
    print(json.dumps({'worker':rank,'steps':steps,'episodes':len(episodes),
          'last20_return_mean':float(np.mean([x['return'] for x in episodes[-20:]]))}),flush=True)


def evaluate_a3c(model, seeds, stochastic=False):
    env = gym.make('CartPole-v1')
    records = []
    model.eval()
    with torch.no_grad():
        for seed in seeds:
            obs,_ = env.reset(seed=int(seed)); torch.manual_seed(int(seed)+900000)
            steps = []; total = 0.
            while True:
                logits,value = model(torch.as_tensor(obs,dtype=torch.float32))
                probs = logits.softmax(-1)
                action = int(torch.distributions.Categorical(probs=probs).sample()) if stochastic else int(logits.argmax())
                next_obs,reward,terminated,truncated,_ = env.step(action)
                steps.append({'state':obs.tolist(),'action':action,'probabilities':probs.tolist(),
                              'value':float(value),'reward':float(reward),
                              'terminated':bool(terminated),'truncated':bool(truncated)})
                total += reward; obs = next_obs
                if terminated or truncated: break
            records.append({'seed':int(seed),'return':float(total),'length':len(steps),'trajectory':steps})
    env.close()
    returns = [x['return'] for x in records]
    return {'mode':'sample' if stochastic else 'argmax','episodes':len(records),
            'mean':float(np.mean(returns)),'std_population':float(np.std(returns)),
            'min':float(min(returns)),'max':float(max(returns)),'records':records}


def train_a3c(cfg, output):
    output = Path(output); output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1); torch.manual_seed(cfg['seed'])
    global_model = ActorCritic()
    seeds = list(range(201700,201720))
    torch.save(global_model.state_dict(),output/'initial.pt')
    initial = evaluate_a3c(global_model,seeds)
    global_model.share_memory()
    square_avgs = [torch.zeros_like(p).share_memory_() for p in global_model.parameters()]
    ctx = mp.get_context('spawn')
    sample_counter = ctx.Value('i',0); update_counter = ctx.Value('i',0)
    start = time.perf_counter()
    workers = [ctx.Process(target=a3c_worker,args=(i,global_model,square_avgs,sample_counter,update_counter,cfg,str(output)))
               for i in range(cfg['workers'])]
    for worker in workers: worker.start()
    for worker in workers: worker.join()
    codes = [w.exitcode for w in workers]
    if any(code != 0 for code in codes): raise RuntimeError(f'worker exits {codes}')
    elapsed = time.perf_counter()-start
    torch.save(global_model.state_dict(),output/'trained.pt')
    torch.save(square_avgs,output/'rmsprop-state.pt')
    final = evaluate_a3c(global_model,seeds)
    sample = evaluate_a3c(global_model,seeds,True)
    rows = [json.loads((output/f'worker-{i}.json').read_text(encoding='utf-8')) for i in range(cfg['workers'])]
    episodes = sorted([e for row in rows for e in row['episodes']],key=lambda x:x['global_steps'])
    updates = [u for row in rows for u in row['updates']]
    assert sum(r['steps'] for r in rows)==sample_counter.value==cfg['steps']
    result = {'algorithm':'A3C','environment':'CartPole-v1','runtime':runtime(),'config':cfg,
              'training_seconds':elapsed,'environment_steps':sample_counter.value,'updates':update_counter.value,
              'completed_training_episodes':len(episodes),'unfinished_steps':sum(r['unfinished_episode_steps'] for r in rows),
              'staleness':{'definition':'completed updates by other workers after local synchronization began and before this commit',
                           'mean':float(np.mean([u['other_completed_updates'] for u in updates])),
                           'max':max(u['other_completed_updates'] for u in updates)},
              'initial':initial,'final_argmax':final,'final_sample':sample,'training_episodes':episodes}
    save_json(output/'results.json',result)
    print(json.dumps({k:result[k] for k in ['algorithm','training_seconds','environment_steps','updates','completed_training_episodes','staleness']}),flush=True)
    print(json.dumps({'initial_mean':initial['mean'],'final_argmax_mean':final['mean'],'final_sample_mean':sample['mean']}),flush=True)
    return result


class DeterministicActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,1),nn.Tanh())
        nn.init.uniform_(self.net[-2].weight,-.003,.003); nn.init.uniform_(self.net[-2].bias,-.003,.003)
    def forward(self,state): return 2*self.net(state)


class ActionCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.state_layer = nn.Linear(3,128)
        self.joint_layer = nn.Linear(129,128)
        self.output = nn.Linear(128,1)
        nn.init.uniform_(self.output.weight,-.003,.003); nn.init.uniform_(self.output.bias,-.003,.003)
    def forward(self,state,action):
        h = torch.relu(self.state_layer(state))
        return self.output(torch.relu(self.joint_layer(torch.cat((h,action),dim=-1)))).squeeze(-1)


class ReplayBuffer:
    def __init__(self,capacity):
        self.state=np.zeros((capacity,3),np.float32); self.next_state=np.zeros((capacity,3),np.float32)
        self.action=np.zeros((capacity,1),np.float32); self.reward=np.zeros(capacity,np.float32)
        self.terminated=np.zeros(capacity,np.float32); self.truncated=np.zeros(capacity,np.float32)
        self.capacity=capacity; self.position=0; self.size=0
    def add(self,s,a,r,ns,terminated,truncated):
        i=self.position
        self.state[i]=s;self.action[i]=a;self.reward[i]=r;self.next_state[i]=ns
        self.terminated[i]=terminated;self.truncated[i]=truncated
        self.position=(i+1)%self.capacity;self.size=min(self.size+1,self.capacity)
    def batch(self,n,rng):
        indices=rng.integers(0,self.size,n)
        return tuple(torch.from_numpy(x[indices]) for x in [self.state,self.action,self.reward,self.next_state,self.terminated])


def ddpg_update(actor,critic,target_actor,target_critic,actor_optimizer,critic_optimizer,batch,cfg):
    state,action,reward,next_state,terminated=batch
    with torch.no_grad():
        target=reward+cfg['gamma']*(1-terminated)*target_critic(next_state,target_actor(next_state))
    critic_optimizer.zero_grad(set_to_none=True)
    critic_loss=(critic(state,action)-target).square().mean()
    critic_loss.backward();critic_optimizer.step()
    # Freeze critic parameters while retaining dQ/da for the actor.
    critic_optimizer.zero_grad(set_to_none=True)
    for p in critic.parameters():p.requires_grad_(False)
    actor_optimizer.zero_grad(set_to_none=True)
    actor_loss=-critic(state,actor(state)).mean()
    actor_loss.backward();actor_optimizer.step()
    for p in critic.parameters():p.requires_grad_(True)
    with torch.no_grad():
        for target_p,p in zip(target_actor.parameters(),actor.parameters()):target_p.lerp_(p,cfg['tau'])
        for target_p,p in zip(target_critic.parameters(),critic.parameters()):target_p.lerp_(p,cfg['tau'])
    return float(critic_loss.detach()),float(actor_loss.detach())


def evaluate_ddpg(actor,seeds):
    env=gym.make('Pendulum-v1');records=[];actor.eval()
    with torch.no_grad():
        for seed in seeds:
            obs,_=env.reset(seed=int(seed));steps=[];total=0.
            while True:
                action=actor(torch.as_tensor(obs,dtype=torch.float32)).numpy()
                ns,r,terminated,truncated,_=env.step(action)
                steps.append({'state':obs.tolist(),'action':action.tolist(),'reward':float(r),
                              'terminated':bool(terminated),'truncated':bool(truncated)})
                total+=r;obs=ns
                if terminated or truncated:break
            records.append({'seed':int(seed),'return':float(total),'length':len(steps),'trajectory':steps})
    env.close();returns=[x['return'] for x in records]
    return {'mode':'deterministic_no_noise','episodes':len(records),'mean':float(np.mean(returns)),
            'std_population':float(np.std(returns)),'min':float(min(returns)),'max':float(max(returns)),'records':records}


def train_ddpg(cfg,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.manual_seed(cfg['seed']);rng=np.random.default_rng(cfg['seed'])
    actor=DeterministicActor();critic=ActionCritic()
    target_actor=copy.deepcopy(actor);target_critic=copy.deepcopy(critic)
    for p in list(target_actor.parameters())+list(target_critic.parameters()):p.requires_grad_(False)
    actor_opt=torch.optim.Adam(actor.parameters(),lr=cfg['actor_lr'])
    critic_opt=torch.optim.Adam(critic.parameters(),lr=cfg['critic_lr'])
    buffer=ReplayBuffer(cfg['buffer_capacity'])
    env=gym.make('Pendulum-v1');obs,_=env.reset(seed=cfg['seed'])
    seeds=list(range(201700,201720));initial=evaluate_ddpg(actor,seeds)
    torch.save(actor.state_dict(),output/'initial.pt')
    episodes=[];checkpoints=[];loss_rows=[];ep_return=0.;ep_length=0;ou=np.zeros(1,np.float32);start=time.perf_counter()
    for step in range(1,cfg['steps']+1):
        with torch.no_grad():
            if step<=cfg['random_steps']:action=rng.uniform(-2,2,1).astype(np.float32)
            else:
                ou += cfg['ou_theta']*(-ou)+cfg['ou_sigma']*rng.normal(size=1).astype(np.float32)
                action=np.clip(actor(torch.as_tensor(obs,dtype=torch.float32)).numpy()+ou,-2,2)
        ns,r,terminated,truncated,_=env.step(action)
        buffer.add(obs,action,r,ns,terminated,truncated)
        obs=ns;ep_return+=r;ep_length+=1
        if step>cfg['random_steps']:
            cl,al=ddpg_update(actor,critic,target_actor,target_critic,actor_opt,critic_opt,buffer.batch(cfg['batch_size'],rng),cfg)
            if step%100==0:loss_rows.append({'step':step,'critic_mse':cl,'actor_loss':al})
        if terminated or truncated:
            episodes.append({'step':step,'return':float(ep_return),'length':ep_length,'terminated':bool(terminated),'truncated':bool(truncated)})
            obs,_=env.reset();ep_return=0.;ep_length=0;ou[:]=0
        if step%5000==0 or step==cfg['steps']:
            path=output/f'actor-{step:06d}.pt';torch.save(actor.state_dict(),path)
            evaluation=evaluate_ddpg(actor,seeds)
            checkpoints.append({'step':step,'path':path.name,'evaluation':evaluation})
            print(json.dumps({'step':step,'evaluation_mean':evaluation['mean'],'elapsed':time.perf_counter()-start}),flush=True)
    env.close();elapsed=time.perf_counter()-start
    torch.save({'actor':actor.state_dict(),'critic':critic.state_dict(),'target_actor':target_actor.state_dict(),
                'target_critic':target_critic.state_dict(),'actor_optimizer':actor_opt.state_dict(),
                'critic_optimizer':critic_opt.state_dict()},output/'trained.pt')
    np.savez_compressed(output/'sample-transitions.npz',state=buffer.state[:min(buffer.size,256)],
                        action=buffer.action[:min(buffer.size,256)],reward=buffer.reward[:min(buffer.size,256)],
                        next_state=buffer.next_state[:min(buffer.size,256)],terminated=buffer.terminated[:min(buffer.size,256)],
                        truncated=buffer.truncated[:min(buffer.size,256)])
    result={'algorithm':'DDPG','environment':'Pendulum-v1','runtime':runtime(),'config':cfg,
            'training_seconds':elapsed,'environment_steps':cfg['steps'],'gradient_updates':max(0,cfg['steps']-cfg['random_steps']),
            'initial':initial,'checkpoints':checkpoints,'final':checkpoints[-1]['evaluation'],
            'training_episodes':episodes,'loss_samples':loss_rows,'unfinished_steps':ep_length}
    save_json(output/'results.json',result)
    print(json.dumps({'initial_mean':initial['mean'],'final_mean':result['final']['mean'],'training_seconds':elapsed}),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('algorithm',choices=['a3c','ddpg']);p.add_argument('--steps',type=int)
    p.add_argument('--seed',type=int,default=20170602);p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.algorithm=='a3c':
        cfg={'seed':args.seed,'steps':args.steps or 200000,'workers':4,'n_steps':5,'gamma':.99,
             'lr':.0007,'rms_alpha':.99,'rms_eps':1e-5,'entropy_coef':.01,'value_coef':.5,'grad_clip':40.}
        train_a3c(cfg,args.output or HERE/'output'/'a3c')
    else:
        cfg={'seed':args.seed,'steps':args.steps or 30000,'gamma':.99,'tau':.005,'actor_lr':.001,'critic_lr':.001,
             'buffer_capacity':100000,'batch_size':64,'random_steps':2000,'ou_theta':.15,'ou_sigma':.2}
        train_ddpg(cfg,args.output or HERE/'output'/'ddpg')

if __name__=='__main__':
    mp.freeze_support()
    main()
