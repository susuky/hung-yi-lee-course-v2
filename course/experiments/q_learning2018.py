"""Reproducible Q-learning experiments for ML Lecture 23-3 (published 2018).
Six transient states; action 0 collects 0.8 and ends, action 1 advances with
probability 0.8 or slips one state back. Entering the goal pays 5; other
continue steps cost 0.05. Training resets uniformly; evaluation starts at 0.
"""
from pathlib import Path
import json, datetime, time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/q-learning-2018"
SEEDS=[20261115,20261116,20261117]
GAMMA=.95
STEPS=6000
WIDTH=16
N_PARAMS=146
def dump(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
def model():
    p=np.zeros((6,2,6));r=np.zeros((6,2))
    r[:,0]=.8
    for s in range(6):
        back=max(0,s-1)
        p[s,1,back]+=.2
        if s<5:p[s,1,s+1]+=.8
        r[s,1]=.8*(5 if s==5 else -.05)+.2*(-.05)
    return p,r
P,R=model()
def evaluate(policy,gamma=GAMMA):
    prob=np.asarray(policy)
    if prob.ndim==1:prob=np.eye(2)[prob.astype(int)]
    pp=np.einsum("sa,san->sn",prob,P);rr=(prob*R).sum(1)
    v=np.linalg.solve(np.eye(6)-gamma*pp,rr)
    q=R+gamma*np.einsum("san,n->sa",P,v)
    return v,q
def oracle(gamma=GAMMA):
    v=np.zeros(6)
    for k in range(10000):
        q=R+gamma*np.einsum("san,n->sa",P,v)
        nv=q.max(1)
        if np.max(abs(nv-v))<1e-13:break
        v=nv
    policy=q.argmax(1);v,q=evaluate(policy,gamma)
    return v,q,policy
VSTAR,QSTAR,PSTAR=oracle()
def transition(s,a,u):
    if a==0:return 6,.8,True
    sn=min(6,s+1) if u<.8 else max(0,s-1)
    return sn,(5. if sn==6 else -.05),sn==6
def epsilon(t):return .8-.65*min(t,3000)/3000
def unpack(theta):
    return theta[:96].reshape(6,16),theta[96:112],theta[112:144].reshape(16,2),theta[144:146]
def forward(theta,states):
    w1,b1,w2,b2=unpack(theta);h=np.tanh(w1[np.asarray(states)]+b1)
    return h@w2+b2,h
def initial(seed):
    rng=np.random.default_rng(seed)
    return np.r_[rng.normal(0,.15,96),np.zeros(16),rng.normal(0,.05,32),np.zeros(2)]
def loss_gradient(theta,states,actions,targets):
    q,h=forward(theta,states)
    err=q[np.arange(len(states)),actions]-targets
    dq=np.zeros_like(q);dq[np.arange(len(states)),actions]=2*err/len(states)
    w1,b1,w2,b2=unpack(theta)
    gw2=h.T@dq;gb2=dq.sum(0)
    dh=(dq@w2.T)*(1-h*h)
    gw1=np.zeros_like(w1);np.add.at(gw1,states,dh)
    grad=np.r_[gw1.ravel(),dh.sum(0),gw2.ravel(),gb2]
    return float(np.mean(err**2)),grad,q[np.arange(len(states)),actions]
def make_tape(seed,steps=STEPS):
    rng=np.random.default_rng(seed+77)
    return rng.random((steps,4))
def common_rollout(t,table,state,tape):
    eps=epsilon(t);a=int(tape[t,1]*2) if tape[t,0]<eps else int(table[state].argmax())
    ns,reward,done=transition(state,a,tape[t,2])
    return a,ns,reward,done,eps
def run_tabular(seed,steps=STEPS,save=True):
    tape=make_tape(seed,steps);q=np.zeros((6,2));counts=np.zeros((6,2),int)
    params=[q.copy()];trans=np.zeros((steps,6));alpha=np.zeros(steps);targets=np.zeros(steps)
    metrics=[];episode=0;needs_reset=True
    for t in range(steps):
        if needs_reset:state=int(tape[t,3]*6);needs_reset=False
        a,ns,reward,done,eps=common_rollout(t,q,state,tape)
        trans[t]=[state,a,reward,ns,done,episode]
        counts[state,a]+=1
        lr=.4/(1+counts[state,a]/50)**.6
        target=reward+GAMMA*(not done)*q[min(ns,5)].max()
        alpha[t]=lr;targets[t]=target
        q[state,a]+=lr*(target-q[state,a])
        params.append(q.copy())
        if (t+1)%50==0:
            v,_=evaluate(q.argmax(1));metrics.append([t+1,v[0],np.sqrt(np.mean((q-QSTAR)**2))])
        state=ns
        if done:episode+=1;needs_reset=True
    arrays=dict(parameters=np.array(params),transitions=trans,tape=tape,alpha=alpha,targets=targets,metrics=np.array(metrics),visits=counts)
    if save:np.savez_compressed(OUT/f"tabular-seed-{seed}.npz",**arrays)
    return arrays
def run_dqn(seed,steps=STEPS,save=True):
    tape=make_tape(seed,steps);rng=np.random.default_rng(seed+1000)
    theta=initial(seed);target_theta=theta.copy();target_index=0
    m=np.zeros_like(theta);v=np.zeros_like(theta)
    params=[theta.copy()];grads=[];losses=[];batches=[];target_indices=[];update_steps=[];metrics=[]
    chosen_predictions=[];batch_targets=[]
    trans=np.zeros((steps,6));episode=0;needs_reset=True;updates=0
    for t in range(steps):
        table,_=forward(theta,np.arange(6))
        if needs_reset:state=int(tape[t,3]*6);needs_reset=False
        a,ns,reward,done,eps=common_rollout(t,table,state,tape)
        trans[t]=[state,a,reward,ns,done,episode]
        if t>=63:
            ix=rng.integers(max(0,t-511),t+1,32)
            batch=trans[ix];bs=batch[:,0].astype(int);ba=batch[:,1].astype(int)
            tq,_=forward(target_theta,np.minimum(batch[:,3].astype(int),5))
            y=batch[:,2]+GAMMA*(1-batch[:,4])*tq.max(1)
            loss,grad,pred=loss_gradient(theta,bs,ba,y)
            updates+=1;m=.9*m+.1*grad;v=.999*v+.001*grad**2
            theta=theta-.003*(m/(1-.9**updates))/(np.sqrt(v/(1-.999**updates))+1e-8)
            grads.append(grad);losses.append(loss);batches.append(ix);target_indices.append(target_index)
            chosen_predictions.append(pred);batch_targets.append(y);update_steps.append(t+1);params.append(theta.copy())
            if updates%100==0:target_theta=theta.copy();target_index=updates
        if (t+1)%50==0:
            qq,_=forward(theta,np.arange(6));vv,_=evaluate(qq.argmax(1))
            metrics.append([t+1,vv[0],np.sqrt(np.mean((qq-QSTAR)**2))])
        state=ns
        if done:episode+=1;needs_reset=True
    visits=np.zeros((6,2),int);np.add.at(visits,(trans[:,0].astype(int),trans[:,1].astype(int)),1)
    arrays=dict(parameters=np.array(params),gradients=np.array(grads),loss=np.array(losses),batch_indices=np.array(batches),
        target_parameter_indices=np.array(target_indices),update_env_steps=np.array(update_steps),transitions=trans,
        tape=tape,metrics=np.array(metrics),visits=visits,batch_targets=np.array(batch_targets),chosen_predictions=np.array(chosen_predictions))
    if save:np.savez_compressed(OUT/f"dqn-seed-{seed}.npz",**arrays)
    return arrays
def exact_examples():
    iteration=[];policy=np.zeros(6,int)
    for k in range(20):
        val,q=evaluate(policy);new=q.argmax(1)
        iteration.append(dict(iteration=k,policy=policy.tolist(),value=val.tolist(),q=q.tolist(),next_policy=new.tolist()))
        if np.array_equal(new,policy):break
        policy=new
    discounts=[]
    for gamma in [0,.2,.4,.6,.8,.9,.95,.99]:
        vv,qq,pp=oracle(gamma);discounts.append(dict(gamma=gamma,value=vv.tolist(),q=qq.tolist(),policy=pp.tolist()))
    rng=np.random.default_rng(20261118)
    selection=rng.normal(0,.5,(100000,2));evaluation=rng.normal(0,.5,(100000,2))
    max_samples=selection.max(1);double_samples=evaluation[np.arange(len(selection)),selection.argmax(1)]
    np.savez_compressed(OUT/"max-bias-samples.npz",selection=selection,evaluation=evaluation)
    theta=initial(SEEDS[0]);states=np.array([0,1,2,3,4,5]);actions=np.array([0,1,1,0,1,1]);targets=np.array([.8,.9,1.1,.8,2.,4.])
    loss,grad,_=loss_gradient(theta,states,actions,targets)
    diffs=[]
    for i in range(N_PARAMS):
        plus=theta.copy();minus=theta.copy();plus[i]+=1e-6;minus[i]-=1e-6
        numeric=(loss_gradient(plus,states,actions,targets)[0]-loss_gradient(minus,states,actions,targets)[0])/2e-6
        diffs.append(abs(grad[i]-numeric))
    s=np.array([-1.,0.,1.]);goal=.6*s+.2;w,b=-.5,-.3;continuous=[]
    for k in range(51):
        a=w*s+b;q=2-(a-goal)**2;ga=-2*(a-goal)
        continuous.append(dict(step=k,w=w,b=b,actions=a.tolist(),critic=q.tolist(),mean_q=float(q.mean()),dw=float(np.mean(ga*s)),db=float(ga.mean())))
        w+=.15*np.mean(ga*s);b+=.15*ga.mean()
    return dict(environment=dict(states=6,actions=["quit","continue"],gamma=GAMMA,advance_probability=.8,step_reward=-.05,goal_reward=5,quit_reward=.8,P_nonterminal=P.tolist(),expected_reward=R.tolist(),training_reset="uniform among states 0..5",evaluation_start=0),
       oracle=dict(v=VSTAR.tolist(),q=QSTAR.tolist(),policy=PSTAR.tolist()),policy_iteration=iteration,discounts=discounts,
       mc_td=dict(episodes=[{"start":"A","rewards":[0,0]}]+[{"start":"B","rewards":[1]} for _ in range(6)]+[{"start":"B","rewards":[0]}],gamma=1,mc_A=0,mc_B=.75,batch_td_A=.75,batch_td_B=.75),
       update=dict(reward=-.05,next_q=[.8,2.],gamma=.95,q_learning_target=1.85,sarsa_target=.71,terminal_reward=.8,terminal_target=.8,unmasked_wrong_target=2.7),
       detach=dict(current_v=.5,next_v=.7,reward=.2,gamma=.9,target=.83,delta=.33,semi_gradient_current=-.66,residual_gradient_next=.594,tabular_alpha=.1,new_v=.533),
       max_bias=dict(samples=100000,sigma=.5,theory_max=.5/np.sqrt(np.pi),observed_max=float(max_samples.mean()),observed_double=float(double_samples.mean()),std_max=float(max_samples.std(ddof=1)),std_double=float(double_samples.std(ddof=1))),
       gradient_check=dict(coordinates=N_PARAMS,epsilon=1e-6,max_absolute_error=max(diffs),loss=loss),
       continuous_actor=dict(kind="analytic critic chain-rule experiment",states=s.tolist(),optimal_actions=goal.tolist(),learning_rate=.15,history=continuous))
def main():
    OUT.mkdir(parents=True,exist_ok=True);start=time.time();results=[]
    examples=exact_examples();dump(OUT/"mechanisms.json",examples)
    for route,func in [("tabular",run_tabular),("dqn",run_dqn)]:
        for seed in SEEDS:
            a=func(seed);q=a["parameters"][-1] if route=="tabular" else forward(a["parameters"][-1],np.arange(6))[0]
            vv,_=evaluate(q.argmax(1))
            row=dict(route=route,seed=seed,environment_steps=STEPS,updates=STEPS if route=="tabular" else len(a["loss"]),
               episodes_completed=int(a["transitions"][:,4].sum()),final_q=q.tolist(),final_policy=q.argmax(1).tolist(),exact_start_value=float(vv[0]),rmse_to_qstar=float(np.sqrt(np.mean((q-QSTAR)**2))),
               visits=a["visits"].tolist(),file=f"{route}-seed-{seed}.npz")
            results.append(row);dump(OUT/f"{route}-seed-{seed}-final.json",row)
            print(json.dumps(row,ensure_ascii=False),flush=True)
    summary=dict(created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),seconds=time.time()-start,seeds=SEEDS,steps_per_run=STEPS,runs=results,
        total_environment_steps=6*STEPS,total_tabular_updates=3*STEPS,total_dqn_updates=sum(r["updates"] for r in results if r["route"]=="dqn"),
        dqn=dict(architecture=[6,16,2],activation="tanh",parameters=N_PARAMS,precision="float64",optimizer="Adam",learning_rate=.003,beta1=.9,beta2=.999,epsilon=1e-8,replay_capacity=512,batch_size=32,warmup_transitions=64,target_copy_every_updates=100),
        epsilon_schedule=dict(start=.8,end=.15,anneal_environment_steps=3000),evaluation="exact model value of current greedy policy from state 0; model is not used by either learner")
    dump(OUT/"results.json",summary);print("COMPLETE",summary["seconds"],flush=True)
if __name__=="__main__":main()
