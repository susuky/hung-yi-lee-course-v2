"""Train a small DDPG agent on an explicitly defined continuous regulator.

python ddpg_train.py --steps 6000 --seeds 17 29 41

The learner observes transitions only. Environment dynamics are used by the
simulator/evaluator, not differentiated by the actor or critic.
"""
from pathlib import Path
import argparse
import copy
import json
import math
import platform
import time
import numpy as np
import torch
from torch import nn
from deeprl2_lab import to_json

HERE = Path(__file__).resolve().parent
CONFIG = dict(
    gamma=.95, tau=.01, actor_lr=.001, critic_lr=.002,
    hidden=32, batch_size=64, warmup_steps=512, buffer_capacity=20000,
    collection_window=40, eval_horizon=40, eval_interval=500,
    ou_theta=.15, ou_sigma=.2, ou_mu=0., ou_dt=1.,
    adam_betas=[.9,.999], adam_eps=1e-8, weight_decay=0.,
    init_output_scale=.003,
    initial_state_low=-1.5, initial_state_high=1.5,
    dynamics_state=.85, dynamics_action=.35, action_penalty=.05,
    action_low=-1., action_high=1.,
    evaluation_initial_states=np.linspace(-1.5,1.5,9).tolist())

def initialize(module):
    for name, layer in module.named_modules():
        if isinstance(layer, nn.Linear):
            scale=CONFIG["init_output_scale"] if name=="out" else 1/math.sqrt(layer.in_features)
            with torch.no_grad():
                layer.weight.uniform_(-scale,scale)
                layer.bias.zero_()

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        h=CONFIG["hidden"]
        self.fc1=nn.Linear(1,h)
        self.fc2=nn.Linear(h,h)
        self.out=nn.Linear(h,1)
        initialize(self)
    def forward(self,s):
        x=torch.relu(self.fc1(s))
        x=torch.relu(self.fc2(x))
        return torch.tanh(self.out(x))

class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        h=CONFIG["hidden"]
        self.fc1=nn.Linear(1,h)
        self.fc2=nn.Linear(h+1,h)
        self.out=nn.Linear(h,1)
        initialize(self)
    def forward(self,s,a):
        x=torch.relu(self.fc1(s))
        x=torch.relu(self.fc2(torch.cat([x,a],dim=-1)))
        return self.out(x)

def model_state(model):
    return {name:value.detach().cpu().numpy().copy()
            for name,value in model.state_dict().items()}

def model_gradients(model):
    return {name:(None if p.grad is None else p.grad.detach().cpu().numpy().copy())
            for name,p in model.named_parameters()}

def optimizer_state(optimizer,model):
    result={}
    for name,p in model.named_parameters():
        state=optimizer.state.get(p,{})
        result[name]=dict(
            step=float(state.get("step",0)),
            exp_avg=(state["exp_avg"].detach().cpu().numpy().copy()
                     if "exp_avg" in state else np.zeros(tuple(p.shape))),
            exp_avg_sq=(state["exp_avg_sq"].detach().cpu().numpy().copy()
                        if "exp_avg_sq" in state else np.zeros(tuple(p.shape))))
    return result

def write_json(path,value):
    Path(path).write_text(json.dumps(to_json(value),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def environment_step(state,action):
    a=np.clip(action,CONFIG["action_low"],CONFIG["action_high"])
    reward=-np.asarray(state)**2-CONFIG["action_penalty"]*np.asarray(a)**2
    sn=CONFIG["dynamics_state"]*np.asarray(state)+CONFIG["dynamics_action"]*np.asarray(a)
    return sn,reward

def evaluate(policy,horizon=None):
    horizon=CONFIG["eval_horizon"] if horizon is None else horizon
    x=np.array(CONFIG["evaluation_initial_states"],dtype=float)
    states=[x.copy()];actions=[];rewards=[]
    discounted=np.zeros_like(x);raw=np.zeros_like(x)
    for t in range(horizon):
        a=np.asarray(policy(x),dtype=float).reshape(x.shape)
        a=np.clip(a,-1.,1.)
        xn,r=environment_step(x,a)
        actions.append(a.copy());rewards.append(r.copy());states.append(xn.copy())
        discounted+=CONFIG["gamma"]**t*r
        raw+=r
        x=xn
    return dict(horizon=horizon,initial_states=states[0],
                states=np.stack(states),actions=np.stack(actions),rewards=np.stack(rewards),
                discounted_returns=discounted,undiscounted_returns=raw,
                mean_discounted_return=discounted.mean(),
                mean_undiscounted_return=raw.mean(),
                mean_absolute_final_state=np.mean(np.abs(x)))

def actor_policy(model):
    def policy(x):
        with torch.no_grad():
            t=torch.as_tensor(np.asarray(x).reshape(-1,1),dtype=torch.float64)
            return model(t).numpy().ravel()
    return policy

def all_networks(actor,critic,target_actor,target_critic):
    return dict(actor=model_state(actor),critic=model_state(critic),
                target_actor=model_state(target_actor),target_critic=model_state(target_critic))

def run_seed(seed,steps=6000):
    torch.manual_seed(seed)
    rng_env,rng_action,rng_noise,rng_batch=[
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    actor,critic=Actor(),Critic()
    target_actor,target_critic=copy.deepcopy(actor),copy.deepcopy(critic)
    target_actor.requires_grad_(False);target_critic.requires_grad_(False)
    opt_actor=torch.optim.Adam(actor.parameters(),lr=CONFIG["actor_lr"],
                               betas=tuple(CONFIG["adam_betas"]),eps=CONFIG["adam_eps"])
    opt_critic=torch.optim.Adam(critic.parameters(),lr=CONFIG["critic_lr"],
                                betas=tuple(CONFIG["adam_betas"]),eps=CONFIG["adam_eps"])
    capacity=CONFIG["buffer_capacity"]
    buffer=np.zeros((capacity,5),dtype=np.float64) # s,a,r,s_next,true_terminal
    trace=np.zeros((steps,10),dtype=np.float64)
    sampled_indices=[];update_steps=[];critic_losses=[];actor_losses=[]
    evaluations=[];checkpoints=[]
    def checkpoint(step):
        path=HERE/f"checkpoint-seed-{seed}-step-{step}.json"
        write_json(path,dict(seed=seed,environment_step=step,config=CONFIG,
                            networks=all_networks(actor,critic,target_actor,target_critic),
                            actor_adam=optimizer_state(opt_actor,actor),
                            critic_adam=optimizer_state(opt_critic,critic),
                            numpy_rng_states=dict(environment=rng_env.bit_generator.state,
                                                  action=rng_action.bit_generator.state,
                                                  noise=rng_noise.bit_generator.state,
                                                  batch=rng_batch.bit_generator.state)))
        checkpoints.append(path.name)
    def eval_step(step):
        e=evaluate(actor_policy(actor));e["environment_step"]=step
        evaluations.append(e)
        print(json.dumps(dict(seed=seed,step=step,
                              mean_return=float(e["mean_discounted_return"]),
                              final_abs_state=float(e["mean_absolute_final_state"]))),flush=True)
    checkpoint(0);eval_step(0)
    state=float(rng_env.uniform(CONFIG["initial_state_low"],CONFIG["initial_state_high"]))
    noise=0.; first_update=None

    for t in range(steps):
        step=t+1
        actor_action=float(actor_policy(actor)(np.array([state]))[0])
        warmup=step<=CONFIG["warmup_steps"]
        if warmup:
            normal=np.nan
            action=float(rng_action.uniform(-1.,1.))
        else:
            normal=float(rng_noise.normal())
            noise+=CONFIG["ou_theta"]*(CONFIG["ou_mu"]-noise)*CONFIG["ou_dt"]
            noise+=CONFIG["ou_sigma"]*math.sqrt(CONFIG["ou_dt"])*normal
            action=float(np.clip(actor_action+noise,-1.,1.))
        next_state,reward=environment_step(state,action)
        next_state,reward=float(next_state),float(reward)
        truncated=step%CONFIG["collection_window"]==0
        true_terminal=False
        buffer[t%capacity]=[state,action,reward,next_state,float(true_terminal)]
        trace[t]=[state,action,reward,next_state,float(true_terminal),
                  float(truncated),actor_action,noise,normal,float(warmup)]
        if step>=CONFIG["warmup_steps"]:
            idx=rng_batch.integers(0,min(step,capacity),size=CONFIG["batch_size"])
            sampled_indices.append(idx.astype(np.int32));update_steps.append(step)
            batch_np=buffer[idx].copy()
            batch=torch.from_numpy(batch_np)
            bs,ba,br,bsn,bd=[batch[:,i:i+1] for i in range(5)]
            capture=first_update is None
            if capture:
                first_update=dict(seed=seed,environment_step=step,config=CONFIG,
                                  replay_indices=idx,batch=batch_np,
                                  batch_columns=["state","replay_action","reward","next_state","true_terminal"],
                                  networks_before=all_networks(actor,critic,target_actor,target_critic),
                                  actor_adam_before=optimizer_state(opt_actor,actor),
                                  critic_adam_before=optimizer_state(opt_critic,critic))
            with torch.no_grad():
                next_actions=target_actor(bsn)
                next_q=target_critic(bsn,next_actions)
                y=br+CONFIG["gamma"]*(1-bd)*next_q
            opt_critic.zero_grad(set_to_none=True)
            prediction=critic(bs,ba)
            critic_loss=.5*((prediction-y)**2).mean()
            critic_loss.backward()
            if capture:
                first_update.update(
                    target_actions=next_actions.numpy().copy(),target_next_q=next_q.numpy().copy(),
                    stopped_targets=y.numpy().copy(),critic_prediction_before=prediction.detach().numpy().copy(),
                    critic_loss=float(critic_loss.detach()),
                    critic_gradients=model_gradients(critic))
            opt_critic.step()
            opt_critic.zero_grad(set_to_none=True)
            # Freeze critic weights while preserving the path through its action input.
            critic.requires_grad_(False)
            opt_actor.zero_grad(set_to_none=True)
            current_actions=actor(bs)
            actor_q=critic(bs,current_actions)
            if capture:
                dQ_da=torch.autograd.grad(actor_q.sum(),current_actions,retain_graph=True)[0]
                first_update.update(
                    critic_after_critic_update=model_state(critic),
                    actor_actions_before=current_actions.detach().numpy().copy(),
                    actor_Q_after_critic_update=actor_q.detach().numpy().copy(),
                    dQ_da=dQ_da.detach().numpy().copy())
            actor_loss=-actor_q.mean()
            actor_loss.backward()
            if capture:
                first_update.update(actor_loss=float(actor_loss.detach()),
                                    actor_loss_gradients=model_gradients(actor),
                                    critic_gradients_during_actor=model_gradients(critic))
            opt_actor.step()
            critic.requires_grad_(True)
            with torch.no_grad():
                for target,online in [(target_actor,actor),(target_critic,critic)]:
                    for tp,p in zip(target.parameters(),online.parameters()):
                        tp.mul_(1-CONFIG["tau"]).add_(p,alpha=CONFIG["tau"])
            critic_losses.append(float(critic_loss.detach()));actor_losses.append(float(actor_loss.detach()))
            if capture:
                first_update.update(
                    networks_after=all_networks(actor,critic,target_actor,target_critic),
                    actor_adam_after=optimizer_state(opt_actor,actor),
                    critic_adam_after=optimizer_state(opt_critic,critic),
                    target_actor_gradients=model_gradients(target_actor),
                    target_critic_gradients=model_gradients(target_critic),
                    loss_conventions=dict(critic="0.5*mean((Q-y)^2)",actor="-mean(Q(s,mu(s)))"),
                    optimizer="Adam, minimize both displayed losses")
                write_json(HERE/f"first-update-seed-{seed}.json",first_update)
                print("FIRST_UPDATE_SAVED",seed,step,flush=True)
        # The recorded next_state belongs to this transition, even at a truncation.
        # Reset only the following collection start; bootstrap remains active.
        if truncated:
            state=float(rng_env.uniform(CONFIG["initial_state_low"],CONFIG["initial_state_high"]))
            noise=0.
        else:
            state=next_state
        if step in {steps//2,steps}:
            checkpoint(step)
        if step%CONFIG["eval_interval"]==0 or step==steps:
            eval_step(step)
    trace_path=HERE/f"training-trace-seed-{seed}.npz"
    np.savez_compressed(trace_path,transitions=trace,
                        sampled_replay_indices=np.stack(sampled_indices),
                        update_environment_steps=np.array(update_steps,dtype=np.int32),
                        critic_losses=np.array(critic_losses),
                        actor_losses=np.array(actor_losses))
    grid=np.linspace(-1.5,1.5,121)
    policy_grid=actor_policy(actor)(grid)
    with torch.no_grad():
        final_q=critic(torch.from_numpy(grid[:,None]),torch.from_numpy(policy_grid[:,None])).numpy().ravel()
    seed_result=dict(
        seed=seed,environment_steps=steps,gradient_updates=len(update_steps),
        eval_history=evaluations,final_evaluation=evaluations[-1],
        checkpoints=checkpoints,first_update=f"first-update-seed-{seed}.json",
        trace=trace_path.name,
        trace_columns=["state","behavior_action","reward","next_state","true_terminal",
                       "truncated","actor_action","OU_noise","standard_normal","uniform_warmup"],
        replay_index_convention="zero-based buffer slot; 6000-step experiment never wraps its 20000-slot buffer",
        loss_summary=dict(
            last100_critic_half_mse=float(np.mean(critic_losses[-100:])),
            last100_actor_loss=float(np.mean(actor_losses[-100:]))),
        final_policy=dict(states=grid,actions=policy_grid,Q_at_actor_action=final_q))
    write_json(HERE/f"training-seed-{seed}.json",seed_result)
    return seed_result

def run_experiment(steps=6000,seeds=(17,29,41)):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    started=time.perf_counter()
    results=[run_seed(int(seed),steps) for seed in seeds]
    baseline_zero=evaluate(lambda x:np.zeros_like(x))
    baseline_feedback=evaluate(lambda x:np.clip(-2*x,-1,1))
    final_returns=[float(r["final_evaluation"]["mean_discounted_return"]) for r in results]
    output=dict(
        metadata=dict(
            title="DDPG on a one-dimensional continuous teaching regulator",
            provenance="Actual model-free training runs of the supplied Python program.",
            python_version=platform.python_version(),numpy_version=np.__version__,
            torch_version=torch.__version__,dtype="float64",device="CPU",threads=1,
            seeds=list(seeds),steps_per_seed=steps,
            seed_streams="NumPy SeedSequence(seed).spawn(4): environment, warmup actions, OU, replay",
            elapsed_seconds=time.perf_counter()-started),
        config=CONFIG,
        architecture=dict(
            actor="Linear(1,32), ReLU, Linear(32,32), ReLU, Linear(32,1), tanh",
            critic="Linear(state:1,32), ReLU; concatenate action; Linear(33,32), ReLU, Linear(32,1)",
            initialization="Hidden weights U[-1/sqrt(fan_in),+1/sqrt(fan_in)], biases zero; output weights U[-.003,.003].",
            optimizer="Adam actor .001, critic .002, beta=(.9,.999), epsilon=1e-8, no weight decay",
            critic_loss="0.5*mean((Q-y)^2)",actor_loss="-mean(Q(s,mu(s)))"),
        task=dict(
            state_transition="x_next=0.85*x+0.35*a",
            reward="-x^2-0.05*a^2",action_interval=[-1.,1.],
            initial_state_distribution="Uniform[-1.5,1.5]",
            true_termination="none",
            collection_limit="40-step windows are truncations; the transition's true next state is stored and bootstrapped.",
            learning_objective="Discounted continuing control, gamma=.95; actor updates average replay states.",
            evaluation="Noise-free finite 40-step discounted reward sum from the same nine initial states for every checkpoint.",
            feedback_reference="a=clip(-2*x,-1,1), an explicitly chosen stabilizing feedback reference."),
        runs=results,
        baselines=dict(zero_action=baseline_zero,feedback=baseline_feedback),
        aggregate=dict(final_seed_mean_returns=final_returns,
                       mean_final_return=float(np.mean(final_returns)),
                       std_final_return_population=float(np.std(final_returns,ddof=0))))
    write_json(HERE/"training-results.json",output)
    print("TRAINING_COMPLETE",json.dumps(output["aggregate"]),flush=True)
    return output

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,default=6000)
    parser.add_argument("--seeds",type=int,nargs="+",default=[17,29,41])
    args=parser.parse_args()
    run_experiment(args.steps,args.seeds)
