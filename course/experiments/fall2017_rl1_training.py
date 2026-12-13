"""Train a small neural policy, then compare Q-learning with learned-model planning.

python experiments/fall2017_rl1_training.py
The saved environment and checkpoints make every reported evaluation reproducible.
"""
from pathlib import Path
import json
import time
import numpy as np
import torch
from fall2017_rl1_numeric import OUT, plain, student_mdp, evaluate_policy, maze_environment, maze_calculations

CONFIG={"seed":20261121,"dtype":"float64","architecture":[4,8,2],"gamma":.9,"iterations":500,"episodes_per_batch":64,"max_episode_steps":80,"optimizer":"Adam","learning_rate":.02,"clip_gradient_norm":5.,"baseline_ema":.1,"maze_seed":2468,"maze_observations":4000,"maze_alpha":.2,"maze_gamma":1.,"planning_backups_per_observation":5}

class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden=torch.nn.Linear(4,8)
        self.output=torch.nn.Linear(8,2)
    def forward(self,state):
        x=torch.nn.functional.one_hot(state,num_classes=4).to(torch.float64)
        return self.output(torch.tanh(self.hidden(x)))

def policy_table(model):
    with torch.no_grad():p=model(torch.arange(4)).softmax(-1).numpy()
    return np.r_[p,[[.5,.5]]]

def save_checkpoint(model,iteration,baseline,optimizer):
    record={"iteration":iteration,"parameters":{k:v.detach().numpy().tolist() for k,v in model.state_dict().items()},"baseline":baseline.tolist(),"policy":policy_table(model).tolist(),"exact_evaluation":plain(evaluate_policy(policy_table(model),CONFIG['gamma']))}
    (OUT/f'policy-checkpoint-{iteration:04d}.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'iteration':iteration,'config':CONFIG},OUT/f'policy-checkpoint-{iteration:04d}.pt')
    return record

def train_policy():
    torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    torch.manual_seed(CONFIG['seed']);rng=np.random.default_rng(CONFIG['seed'])
    model=Policy();opt=torch.optim.Adam(model.parameters(),lr=CONFIG['learning_rate'])
    names,actions,P,R=student_mdp();gamma=CONFIG['gamma'];B=CONFIG['episodes_per_batch']
    baseline=np.zeros(4);initial=save_checkpoint(model,0,baseline,opt);history=[];examples=[];started=time.perf_counter()
    for step in range(1,CONFIG['iterations']+1):
        states=np.ones(B,dtype=np.int64);active=np.ones(B,dtype=bool)
        saved_states=[];saved_actions=[];rewards=[];masks=[];logps=[]
        # Parameters remain fixed throughout collection of this entire batch.
        for t in range(CONFIG['max_episode_steps']):
            tensor=torch.from_numpy(np.minimum(states,3))
            logp=model(tensor).log_softmax(-1)
            p=logp.detach().exp().numpy()
            actions_taken=(rng.random(B)>=p[:,0]).astype(np.int64)
            reward=R[states,actions_taken]*active
            probs=P[states,actions_taken]
            next_states=np.sum(rng.random(B)[:,None]>=probs.cumsum(axis=1),axis=1)
            saved_states.append(states.copy());saved_actions.append(actions_taken.copy())
            rewards.append(reward);masks.append(active.copy())
            logps.append(logp[torch.arange(B),torch.from_numpy(actions_taken)])
            states=next_states;active &= states!=4
            if not active.any():break
        rr=np.stack(rewards);mask=np.stack(masks);ss=np.stack(saved_states);aa=np.stack(saved_actions)
        G=np.zeros_like(rr);running=np.zeros(B)
        for t in range(len(rr)-1,-1,-1):
            running=rr[t]+gamma*running;G[t]=running
        baseline_before=baseline.copy()
        adv=G-baseline[np.minimum(ss,3)]
        factors=(gamma**np.arange(len(rr)))[:,None]*mask
        loss=-(torch.stack(logps)*torch.from_numpy(adv*factors)).sum()/B
        opt.zero_grad();loss.backward()
        raw_grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),CONFIG['clip_gradient_norm'])
        opt.step()
        # MC state baseline uses completed returns from the just-collected batch.
        # It is held fixed during the actor update and has no gradient path into it.
        for s in range(4):
            selected=(ss==s)&mask
            if selected.any():baseline[s]=(1-CONFIG['baseline_ema'])*baseline[s]+CONFIG['baseline_ema']*G[selected].mean()
        exact=evaluate_policy(policy_table(model),gamma)
        history.append({"iteration":step,"mean_sampled_discounted_return":G[0].mean(),"mean_episode_length":mask.sum(axis=0).mean(),"truncated_episodes":int(active.sum()),"loss":loss.item(),"raw_gradient_norm":raw_grad_norm.item(),"exact_start_value":exact['J'],"policy":exact['pi'],"baseline_before":baseline_before,"baseline_after":baseline.copy()})
        if step in [1,100,500]:
            for j in range(min(8,B)):
                length=int(mask[:,j].sum());examples.append({"iteration":step,"episode_in_batch":j,"states":ss[:length,j],"actions":aa[:length,j],"rewards":rr[:length,j],"returns":G[:length,j],"truncated":bool(active[j]),"actor_baseline_before":baseline_before})
        if step in [100,500]:save_checkpoint(model,step,baseline,opt)
        if step%100==0:print(f'policy iteration {step}: exact J={exact["J"]:.8f}, sampled={G[0].mean():.6f}',flush=True)
    final=evaluate_policy(policy_table(model),gamma)
    result={"config":CONFIG,"initial":initial['exact_evaluation'],"final":final,"history":history,"sample_trajectories":examples,"total_sampled_episodes":CONFIG['iterations']*B,"total_sampled_transitions":sum(int(round(h['mean_episode_length']*B)) for h in history),"truncated_episodes_total":sum(h['truncated_episodes'] for h in history),"training_seconds":time.perf_counter()-started,"evaluation_note":"Exact untruncated start-state return is computed after updates for reporting only. The optimizer receives sampled returns and a previous-batch MC baseline, with no model-derived targets."}
    (OUT/'policy-training-results.json').write_text(json.dumps(plain(result),indent=2)+'\n',encoding='utf-8')
    return result

def greedy_route(q,ns,start,terminal,limit=200):
    s=start;path=[s];seen={s}
    for _ in range(limit):
        if s==terminal:return {'success':True,'steps':len(path)-1,'path':path}
        s=int(ns[s,int(q[s].argmax())]);path.append(s)
        if s in seen:return {'success':False,'steps':None,'path':path}
        seen.add(s)
    return {'success':False,'steps':None,'path':path}

def train_maze():
    cells,index,ns,r=maze_environment();N=len(cells)-1;start=index[(1,0)]
    rng=np.random.default_rng(CONFIG['maze_seed']);planning_rng=np.random.default_rng(CONFIG['maze_seed']+1)
    count=CONFIG['maze_observations'];alpha=CONFIG['maze_alpha'];gamma=CONFIG['maze_gamma']
    # Uniformly reset to one nonterminal state, take one uniform action, record it.
    # Both methods consume exactly this same sequence of actual environment tuples.
    states=rng.integers(N,size=count);actions=rng.integers(4,size=count)
    data=np.c_[states,actions,ns[states,actions],r[states,actions]].astype(int)
    qs=[np.zeros((N+1,4)),np.zeros((N+1,4))]
    model={};seen=[];planning_pairs=[];history=[]
    true=np.asarray(maze_calculations()['Q']);true_v=true.max(axis=1)
    for i,(s,a,sp,reward) in enumerate(data,1):
        for q in qs:q[s,a]+=alpha*(reward+gamma*q[sp].max()-q[s,a])
        if (s,a) not in model:seen.append((s,a))
        model[(s,a)]=(sp,reward)
        this_planning=[]
        for _ in range(CONFIG['planning_backups_per_observation']):
            pair=seen[int(planning_rng.integers(len(seen)))];s0,a0=pair;n0,r0=model[pair]
            qs[1][s0,a0]+=alpha*(r0+gamma*qs[1][n0].max()-qs[1][s0,a0])
            this_planning.append(pair)
        planning_pairs.append(this_planning)
        if i==1 or i%25==0:
            history.append({'observations':i,'known_state_actions':len(model),'q_learning':{'max_Q_error':np.max(abs(qs[0]-true)),'mean_V_error':np.mean(abs(qs[0][:-1].max(axis=1)-true_v[:-1])),'route':greedy_route(qs[0],ns,start,N)},'dyna_5':{'max_Q_error':np.max(abs(qs[1]-true)),'mean_V_error':np.mean(abs(qs[1][:-1].max(axis=1)-true_v[:-1])),'route':greedy_route(qs[1],ns,start,N)}})
    np.savez_compressed(OUT/'maze-recorded-data.npz',transitions=data,planning_pairs=np.array(planning_pairs),next_state=ns,reward=r)
    result={'config':CONFIG,'observations':count,'record_schema':['state','action','next_state','reward'],'generation':'Uniform exploring starts: one random action per random reset. These are one-step samples, not a continuous rollout. Both methods use identical observations.','Q_learning':qs[0],'Q_dyna_5':qs[1],'true_Q':true,'history':history,'direct_backups':count,'dyna_total_backups':count*(1+CONFIG['planning_backups_per_observation']),'final_q_route':greedy_route(qs[0],ns,start,N),'final_dyna_route':greedy_route(qs[1],ns,start,N)}
    (OUT/'maze-training-results.json').write_text(json.dumps(plain(result),indent=2)+'\n',encoding='utf-8')
    return result

def figures(policy,maze):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
    hist=policy['history'];x=[h['iteration'] for h in hist]
    fig,ax=plt.subplots(figsize=(9,4.5));ax.plot(x,[h['mean_sampled_discounted_return'] for h in hist],alpha=.35,color='#7296ad',label='Batch sampled return');ax.plot(x,[h['exact_start_value'] for h in hist],color='#087d83',label='Exact expected return');ax.axhline(4.3,ls='--',color='#bd853e',label='Optimal = 4.3');ax.set_xlabel('Policy updates (64 episodes each)');ax.set_ylabel('Discounted return from C1');ax.legend();fig.tight_layout();fig.savefig(OUT/'policy-training.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));names=['Facebook / Quit','C1 / Study','C2 / Study','C3 / Study'];init=np.asarray(policy['initial']['pi'])[:4,1];last=np.asarray(policy['final']['pi'])[:4,1];xx=np.arange(4);ax.bar(xx-.18,init,.36,label='Initial',color='#9cabb5');ax.bar(xx+.18,last,.36,label='After 500 updates',color='#087d83');ax.set_xticks(xx,names,rotation=10);ax.set_ylim(0,1.05);ax.set_ylabel('Probability of optimal action');ax.legend();fig.tight_layout();fig.savefig(OUT/'policy-actions.png');plt.close(fig)
    hist=maze['history'];x=np.array([h['observations'] for h in hist]);fig,axes=plt.subplots(1,2,figsize=(10,4.4))
    for name,key,color in [('Q-learning','q_learning','#c08438'),('Q + 5 planning backups','dyna_5','#087d83')]:
        y=[h[key]['mean_V_error'] for h in hist];axes[0].plot(x,y,label=name,color=color);axes[1].plot(x*(6 if key=='dyna_5' else 1),y,label=name,color=color)
    axes[0].set_xlabel('Same recorded environment observations');axes[1].set_xlabel('Total Q backups (real + planned)');axes[0].set_ylabel('Mean absolute state-value error');axes[0].legend();fig.tight_layout();fig.savefig(OUT/'maze-planning.png');plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'training-config.json').write_text(json.dumps(CONFIG,indent=2)+'\n',encoding='utf-8')
    p=train_policy();m=train_maze();figures(p,m)
    print(json.dumps({'final_policy_J':p['final']['J'],'initial_policy_J':p['initial']['J'],'episodes':p['total_sampled_episodes'],'truncations':p['truncated_episodes_total'],'q_route':m['final_q_route'],'dyna_route':m['final_dyna_route']},indent=2),flush=True)

if __name__=='__main__':main()
