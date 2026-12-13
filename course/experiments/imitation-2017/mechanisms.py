"""Small, inspectable imitation-learning experiments for MLDS 2017.

Run: python mechanisms.py --output results
All reported quantities are computed here. NumPy and CPU PyTorch are required.
The finite-state GAIL example uses exact occupancy and value solves; the original
paper uses sampled trajectories and TRPO. These choices are explicit in results.
"""
from pathlib import Path
import argparse
import json
import math
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

DT = torch.float64
torch.set_num_threads(1)

def plain(x):
    if isinstance(x, (np.ndarray, torch.Tensor)):
        return x.detach().cpu().numpy().tolist() if isinstance(x, torch.Tensor) else x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x

def policy_from_counts(counts, epsilon=0.15):
    p = np.zeros((5, 3))
    for i, row in enumerate(counts):
        if row.sum():
            p[i] = row / row.sum()
        else:
            p[i, 1] = 1.0
    return (1 - epsilon) * p + epsilon / 3

def corridor_rollout(p, uniforms):
    """State offset -2..2; action -1/0/+1; |next offset|=3 ends in failure."""
    n, horizon = uniforms.shape
    states = np.full((n, horizon), 99, dtype=np.int16)
    actions = np.full((n, horizon), 99, dtype=np.int16)
    next_states = np.full((n, horizon), 99, dtype=np.int16)
    valid = np.zeros((n, horizon), dtype=bool)
    y = np.zeros(n, dtype=np.int16)
    alive = np.ones(n, dtype=bool)
    for t in range(horizon):
        ix = np.flatnonzero(alive)
        if not len(ix):
            break
        states[ix, t] = y[ix]
        valid[ix, t] = True
        a = (uniforms[ix, t, None] > p[y[ix] + 2].cumsum(1)).sum(1) - 1
        actions[ix, t] = a
        y[ix] += a
        next_states[ix, t] = y[ix]
        alive[ix[np.abs(y[ix]) >= 3]] = False
    labels = np.where(valid, -np.sign(states), 99).astype(np.int16)
    return dict(states=states, actions=actions, next_states=next_states,
                valid=valid, expert_labels=labels, success=alive)

def exact_corridor_success(p, horizon):
    mass = np.zeros(5)
    mass[2] = 1
    for _ in range(horizon):
        new = np.zeros(5)
        for si in range(5):
            for ai in range(3):
                sj = si + ai - 1
                if 0 <= sj < 5:
                    new[sj] += mass[si] * p[si, ai]
        mass = new
    return float(mass.sum())

def bc_dagger(out):
    seed, horizon, rounds, batch, validation_n, test_n = 2017, 60, 8, 50, 300, 2000
    train_rng = np.random.default_rng(seed)
    val_u = np.random.default_rng(seed + 1).random((validation_n, horizon))
    test_u = np.random.default_rng(seed + 2).random((test_n, horizon))
    counts = np.zeros((5, 3), dtype=int)
    counts[2, 1] = horizon
    bc_counts = counts.copy()
    histories, policies, batches = [], [], []
    for iteration in range(rounds + 1):
        p = policy_from_counts(counts)
        policies.append(p.copy())
        val = corridor_rollout(p, val_u)
        histories.append(dict(iteration=iteration, labels=int(counts.sum()),
                              counts=counts.copy(), policy=p.copy(),
                              validation_success=int(val["success"].sum()),
                              validation_n=validation_n,
                              exact_success=exact_corridor_success(p, horizon)))
        if iteration == rounds:
            break
        roll = corridor_rollout(p, train_rng.random((batch, horizon)))
        m = roll["valid"]
        s, a = roll["states"][m], roll["expert_labels"][m]
        np.add.at(counts, (s + 2, a + 1), 1)
        # Same expert-label count for the BC comparator, all on expert states.
        bc_counts[2, 1] += len(s)
        batches.append(dict(iteration=iteration, new_labels=len(s),
                            visited_counts=np.bincount(s + 2, minlength=5)))
    best = int(np.argmax([h["validation_success"] for h in histories]))
    methods = {"bc": policy_from_counts(bc_counts), "dagger": policies[best]}
    summaries, raw = {}, {}
    for name, p in methods.items():
        r = corridor_rollout(p, test_u)
        summaries[name] = dict(success=int(r["success"].sum()), total=test_n,
                               rate=float(r["success"].mean()), policy=p,
                               exact_success=exact_corridor_success(p, horizon),
                               visited_counts=np.bincount(r["states"][r["valid"]] + 2, minlength=5),
                               mean_survival_steps=float(r["valid"].sum(1).mean()))
        for k, v in r.items():
            raw[name + "_" + k] = v
    np.savez_compressed(out / "corridor-test-rollouts.npz", uniforms=test_u, **raw)
    return plain(dict(seed=seed, horizon=horizon, rounds=rounds, rollout_batch=batch,
                      epsilon=0.15, random_action_probability=0.15,
                      actual_nonexpert_action_probability_at_center=0.1,
                      initial_expert_labels=horizon, expert_query_total=int(counts.sum()),
                      bc_expert_query_total=int(bc_counts.sum()), best_validation_iteration=best,
                      selection="argmax success on the same 300 validation episodes; earliest tie",
                      exploration="15% uniform among three actions in both train and evaluation",
                      environment_noise="none; stochasticity belongs to the policy",
                      test_seed=seed+2, histories=histories, collected_batches=batches, test=summaries))

def compounding():
    epsilon = 0.01
    horizons = np.arange(1, 201)
    absorbing = np.array([sum(1 - (1-epsilon)**t for t in range(1, T+1)) for T in horizons])
    recover = horizons * epsilon
    return plain(dict(epsilon=epsilon, horizons=horizons, absorbing_expected_bad_steps=absorbing,
                      one_step_recovery_expected_bad_steps=recover,
                      small_error_approximation=epsilon*horizons*(horizons+1)/2,
                      assumption="independent chance epsilon of first mistake per correct step; after first mistake every remaining step incurs cost 1"))

def irl_features():
    features = np.array([[2.,0.,0.],[0.,2.,0.],[1.,1.,1.]])
    expert = 2
    w = np.zeros(3)
    history = []
    for iteration in range(20):
        scores = features @ w
        learner = int(np.argmax(scores))
        delta = features[expert] - features[learner]
        history.append(dict(iteration=iteration, w=w.copy(), scores=scores,
                            learner=learner, delta=delta.copy()))
        if learner == expert:
            break
        w += delta
    e, p = np.array([1.,0.]), np.array([2.,1.])
    delta = e-p
    counter = dict(expert=e, learner=p, delta=delta,
                   expert_score_change=float(delta@e),
                   learner_score_change=float(delta@p),
                   gap_change=float(delta@(e-p)),
                   squared_feature_difference=float(delta@delta))
    losses = np.array([1.,1.,0.])
    w_mmp = np.zeros(3)
    mmp_history = []
    for t in range(1, 401):
        scores = features @ w_mmp
        y = int(np.argmax(scores + losses))
        hinge = float(np.max(scores+losses) - scores[expert])
        obj = hinge + 0.05 * float(w_mmp @ w_mmp)
        if t == 1 or t % 10 == 0:
            mmp_history.append(dict(step=t, weights=w_mmp.copy(), hinge=hinge,
                                    objective=obj, loss_augmented_choice=y))
        grad = features[y] - features[expert] + 0.1*w_mmp
        w_mmp -= 0.2 / math.sqrt(t) * grad
    # Time is summed within each trajectory, trajectories are averaged equally.
    trajectories = [np.array([[1,0],[1,0]]), np.array([[0,1],[0,1],[0,1],[0,1]])]
    trajectory_mean = np.mean([x.sum(0) for x in trajectories], 0)
    transition_mean = np.concatenate(trajectories).mean(0)
    return plain(dict(features=features, expert=expert, perceptron=history, final_weights=w,
                      counterexample=counter, mmp=dict(lambda_l2=0.1, losses=losses,
                      history=mmp_history, final_weights=w_mmp,
                      final_scores=features@w_mmp, final_choice=int(np.argmax(features@w_mmp))),
                      normalizations=dict(trajectory_lengths=[2,4],
                      feature_expectation=trajectory_mean, pooled_transition_mean=transition_mean,
                      mean_of_per_trajectory_means=np.mean([x.mean(0) for x in trajectories],0)),
                      reward_nonuniqueness=dict(weights=[[0,0,1],[1,1,2],[0,0,10]],
                                               scores=[features@v for v in [[0,0,1],[1,1,2],[0,0,10]]])))

def delayed_credit():
    left, right = np.array([.7,.1,.1,.1,.1]), np.array([.3,.9,.9,.9,.9])
    histories = {}
    for name, returns in {"return_to_go":[left.sum(),right.sum()],
                          "immediate_only":[left[0],right[0]]}.items():
        z = 0.
        hist = []
        for step in range(41):
            pr = 1/(1+np.exp(-z))
            hist.append(dict(step=step, right_probability=pr,
                             actual_undiscounted_return=(1-pr)*left.sum()+pr*right.sum()))
            grad = pr*(1-pr)*(returns[1]-returns[0])
            z += .5*grad
        histories[name]=hist
    return plain(dict(left_rewards=left,right_rewards=right,initial_right_probability=.5,
                      return_gradient=.25*(right.sum()-left.sum()),
                      immediate_gradient=.25*(right[0]-left[0]),learning_rate=.5, histories=histories))

def mdp_tensors():
    transition = torch.tensor([[[.15,.85,0],[.2,0,.8]],
                               [[.2,.8,0],[0,.15,.85]],
                               [[.7,0,.3],[0,.1,.9]]],dtype=DT)
    initial = torch.tensor([1.,0,0],dtype=DT)
    return transition,initial,.95

def occupancy(pi, transition, initial, gamma):
    p_pi=torch.einsum("sa,saj->sj",pi,transition)
    d_s=torch.linalg.solve(torch.eye(3,dtype=DT)-gamma*p_pi.T,(1-gamma)*initial)
    return d_s[:,None]*pi,d_s,p_pi

def js_distance(p,q):
    m=(p+q)/2
    return .5*torch.sum(p*torch.log(p/m))+.5*torch.sum(q*torch.log(q/m))

def exact_values(pi,reward,transition,gamma):
    p_pi=torch.einsum("sa,saj->sj",pi,transition)
    v=torch.linalg.solve(torch.eye(3,dtype=DT)-gamma*p_pi,(pi*reward).sum(1))
    q=reward+gamma*torch.einsum("saj,j->sa",transition,v)
    return v,q

def gail(out):
    torch.manual_seed(2017)
    transition, initial, gamma = mdp_tensors()
    expert=torch.tensor([[.9,.1],[.85,.15],[.8,.2]],dtype=DT)
    expert_d,_,_=occupancy(expert,transition,initial,gamma)
    logits=nn.Parameter(torch.zeros(3,2,dtype=DT))
    d_logits=nn.Parameter(torch.zeros(3,2,dtype=DT))
    opt_d=torch.optim.Adam([d_logits],lr=.05)
    opt_pi=torch.optim.SGD([logits],lr=.3)
    history=[]
    # Confirm the detached Q/occupancy policy gradient against differentiating
    # the exact discounted-return solve, with discriminator reward held fixed.
    check_logits=torch.tensor([[.3,-.2],[-.4,.1],[.2,.5]],dtype=DT,requires_grad=True)
    reward=torch.tensor([[.3,.8],[.5,.2],[1.,.1]],dtype=DT)
    pi=check_logits.softmax(-1)
    d,ds,_=occupancy(pi,transition,initial,gamma)
    exact_gradient=torch.autograd.grad((d*reward).sum(),check_logits,retain_graph=True)[0]
    v,q=exact_values(pi.detach(),reward,transition,gamma)
    surrogate=(d.detach()*pi.log()*(q-v[:,None]).detach()).sum()
    pg_gradient=torch.autograd.grad(surrogate,check_logits)[0]
    gradient_max_diff=float((pg_gradient-exact_gradient).abs().max())
    for step in range(801):
        with torch.no_grad():
            pi=logits.softmax(-1)
            d,ds,_=occupancy(pi,transition,initial,gamma)
            D=d_logits.sigmoid()
            optimal_D=d/(d+expert_d)
            if step%10==0:
                history.append(dict(step=step,js=float(js_distance(d,expert_d)),
                    total_variation=float(.5*(d-expert_d).abs().sum()),
                    policy=pi.clone(),occupancy=d.clone(),D_learner=D.clone(),
                    discriminator_mse=float(((D-optimal_D)**2).mean())))
        if step==800:
            break
        for _ in range(5):
            opt_d.zero_grad()
            loss_d=-(d*F.logsigmoid(d_logits)+expert_d*F.logsigmoid(-d_logits)).sum()
            loss_d.backward()
            opt_d.step()
        with torch.no_grad():
            r=-F.logsigmoid(d_logits)
            v,q=exact_values(pi,r,transition,gamma)
            advantage=q-v[:,None]
        opt_pi.zero_grad()
        actor_loss=-(d.detach()*logits.log_softmax(-1)*advantage.detach()).sum()
        actor_loss.backward()
        opt_pi.step()
    final_pi=logits.softmax(-1).detach()
    final_d,ds,p_pi=occupancy(final_pi,transition,initial,gamma)
    flow=ds-(1-gamma)*initial-gamma*p_pi.T@ds
    torch.save(dict(policy_logits=logits.detach(),discriminator_logits=d_logits.detach(),
                    transition=transition,expert_policy=expert,initial=initial,gamma=gamma),out/"gail-tables.pt")
    return plain(dict(seed=2017,states=3,actions=2,gamma=gamma,steps=800,
        D_steps_per_actor=5,D_optimizer="Adam lr=0.05",actor_optimizer="SGD lr=0.3",
        D_convention="learner=1, expert=0",actor_reward="-log(D_learner)",
        occupancy_definition="normalized (1-gamma)*sum_t gamma^t P(s_t=s,a_t=a)",
        transition=transition,initial=initial,expert_policy=expert,expert_occupancy=expert_d,
        gradient_check=dict(exact=exact_gradient,policy_gradient=pg_gradient,max_abs_diff=gradient_max_diff),
        history=history,final_policy=final_pi,final_occupancy=final_d,
        occupancy_mass=float(final_d.sum()),max_flow_residual=float(flow.abs().max()),
        computation="exact finite-MDP occupancy and Bellman solves; no sampled rollouts; no TRPO"))

def importance_sampling():
    features=np.array([[1.,0.],[0.,1.],[0.,2.]])
    theta=np.array([.2,1.])
    cost=features@theta
    q=np.array([.1,.3,.6])
    counts=np.array([100,300,600])
    expert=np.array([.5,.3,.2])
    expcost=np.exp(-cost)
    p=expcost/expcost.sum()
    raw=counts*expcost/q
    importance_p=raw/raw.sum()
    biased=counts*expcost
    biased/=biased.sum()
    grad=expert@features-p@features
    def objective(x):
        c=features@x
        return float(expert@c+np.log(np.exp(-c).sum()))
    eps=1e-6
    fd=np.array([(objective(theta+np.eye(2)[j]*eps)-objective(theta-np.eye(2)[j]*eps))/(2*eps) for j in range(2)])
    return plain(dict(theta=theta,features=features,cost=cost,proposal=q,sample_counts=counts,
        exact_distribution=p,importance_distribution=importance_p,without_proposal_correction=biased,
        expert_distribution=expert,exact_partition=expcost.sum(),
        importance_partition=float(np.mean(np.repeat(expcost/q,counts))),
        gradient=grad,central_difference=fd,max_abs_diff=float(abs(grad-fd).max())))

class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        return x.view_as(x)
    @staticmethod
    def backward(ctx,g):
        return -g

def grl():
    x=torch.tensor([[-1.,-1],[-1,1],[1,-1],[1,1]],dtype=DT)
    task=torch.tensor([0.,0,1,1],dtype=DT)
    domain=torch.tensor([0.,1,0,1],dtype=DT)
    W=torch.tensor([[.7,.2],[-.1,.8]],dtype=DT,requires_grad=True)
    u=torch.tensor([.9,.4],dtype=DT,requires_grad=True)
    v=torch.tensor([.6,-.3],dtype=DT,requires_grad=True)
    lam=.3
    z=x@W.T
    task_loss=F.binary_cross_entropy_with_logits(z@u,task)
    domain_loss=F.binary_cross_entropy_with_logits(z@v,domain)
    g_task=torch.autograd.grad(task_loss,W,retain_graph=True)[0]
    g_domain=torch.autograd.grad(domain_loss,W,retain_graph=True)[0]
    expected_u=torch.autograd.grad(task_loss,u,retain_graph=True)[0]
    expected_v=torch.autograd.grad(lam*domain_loss,v,retain_graph=True)[0]
    loss=task_loss+lam*F.binary_cross_entropy_with_logits(Reverse.apply(z)@v,domain)
    gW,gu,gv=torch.autograd.grad(loss,[W,u,v])
    return plain(dict(lambda_domain=lam,inputs=x,task_labels=task,domain_labels=domain,
        feature_gradient_task=g_task,feature_gradient_domain=g_domain,
        expected_feature_gradient=g_task-lam*g_domain,actual_feature_gradient=gW,
        expected_task_head_gradient=expected_u,actual_task_head_gradient=gu,
        expected_domain_head_gradient=expected_v,actual_domain_head_gradient=gv,
        max_feature_diff=float(abs(gW-(g_task-lam*g_domain)).max()),
        max_head_diff=max(float(abs(gu-expected_u).max()),float(abs(gv-expected_v).max())),
        shortcut=dict(confounded_examples=2,domain_only_task_accuracy_confounded=1.,
                      balanced_examples=4,domain_only_task_accuracy_balanced=.5)))

class DemoAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.score=nn.Sequential(nn.Linear(2,24),nn.Tanh(),nn.Linear(24,24),nn.Tanh(),nn.Linear(24,1))
    def forward(self,demo_relative,query_landmarks,query_agent):
        weights=self.score(demo_relative).squeeze(-1).softmax(-1)
        target=(weights[...,None]*query_landmarks).sum(1)
        return target-query_agent,weights

def reaching_batch(rng,n,k):
    demo=rng.uniform(-1,1,(n,k,2)).astype(np.float32)
    goal=rng.integers(0,k,n)
    endpoint=demo[np.arange(n),goal]+rng.normal(0,.01,(n,2)).astype(np.float32)
    relative=demo-endpoint[:,None,:]
    query=rng.uniform(-1,1,(n,k,2)).astype(np.float32)
    agent=rng.uniform(-1,1,(n,2)).astype(np.float32)
    action=query[np.arange(n),goal]-agent
    return relative,query,agent,action,goal

def one_shot(out):
    seed=2017
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=DemoAttention()
    optimizer=torch.optim.Adam(model.parameters(),lr=.003)
    history=[]
    for step in range(1500):
        arrays=reaching_batch(rng,128,4)
        relative,query,agent,action=[torch.tensor(a) for a in arrays[:4]]
        pred,_=model(relative,query,agent)
        loss=F.mse_loss(pred,action)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step%50==0 or step==1499:
            history.append(dict(step=step+1,training_mse=float(loss.detach())))
    torch.save(model.state_dict(),out/"one-shot-attention.pt")
    tests={}
    raw={}
    model.eval()
    for k in [2,4,10]:
        data=reaching_batch(np.random.default_rng(seed+100+k),2000,k)
        relative,query,agent,action,goal=data
        with torch.no_grad():
            pred,weights=model(*[torch.tensor(a) for a in data[:3]])
            perm=np.random.default_rng(55+k).permutation(k)
            perm_pred,_=model(torch.tensor(relative[:,perm]),torch.tensor(query[:,perm]),torch.tensor(agent))
        pred,weights=pred.numpy(),weights.numpy()
        # Execute proportional moves toward the attention-selected target.
        target=pred+agent
        pos=agent.copy()
        for _ in range(8):
            pos += .5*(target-pos)
        distance=np.linalg.norm(pos-query[np.arange(2000),goal],axis=1)
        selected=weights.argmax(1)
        tests[str(k)]=dict(n=2000,seed=seed+100+k,
            target_selection_correct=int((selected==goal).sum()),
            action_mse=float(np.mean((pred-action)**2)),
            query_target_error_mean=float(np.linalg.norm(pred-action,axis=1).mean()),
            reached_within_0_05_after_8_steps=int((distance<.05).sum()),
            reached_rate=float((distance<.05).mean()),
            no_demo_mean_landmark_action_mse=float(np.mean((query.mean(1)-agent-action)**2)),
            simultaneous_permutation=perm,
            max_permutation_prediction_diff=float(np.max(abs(perm_pred.numpy()-pred))))
        for name,value in zip(["demo_relative","query_landmarks","query_agent","expert_action","goal"],data):
            raw[f"k{k}_{name}"]=value
        raw[f"k{k}_predicted_action"]=pred
        raw[f"k{k}_attention"]=weights
        raw[f"k{k}_final_distance"]=distance
    np.savez_compressed(out/"one-shot-tests.npz",**raw)
    return plain(dict(seed=seed,train_steps=1500,batch=128,train_landmarks=4,
        train_examples_generated=1500*128,optimizer="Adam lr=0.003",history=history,
        task="synthetic particle reaching, demonstration-final-state attention variant",
        inputs="relative demonstration-endpoint/landmark geometry; aligned landmark order across two scenes",
        test_parameter_updates=0,query_positions="independently redrawn from demonstration scene",
        rollout_rule="8 proportional updates x <- x + 0.5*(attention_target-x)",tests=tests))

def information(out):
    histories={}
    finals={}
    for name,lam in [("no_information",0.),("with_information",.3)]:
        torch.manual_seed(2017)
        logits=nn.Parameter(torch.tensor([[.04,-.04],[-.04,.04]],dtype=DT))
        q_logits=nn.Parameter(torch.tensor([[.02,-.02],[-.02,.02]],dtype=DT))
        opt_pi=torch.optim.Adam([logits],lr=.03)
        opt_q=torch.optim.Adam([q_logits],lr=.03)
        history=[]
        for step in range(401):
            pi=logits.softmax(-1)
            joint=.5*pi
            marginal=joint.sum(0)
            mi=(joint*torch.log(joint/(.5*marginal[None,:]))).sum()
            lower=math.log(2)+(joint*q_logits.log_softmax(-1).T).sum()
            if step%10==0:
                history.append(dict(step=step,policy=pi.detach().clone(),
                    marginal=marginal.detach().clone(),mutual_information=float(mi.detach()),
                    variational_bound=float(lower.detach()),
                    marginal_js=float(js_distance(marginal,torch.tensor([.5,.5],dtype=DT)).detach())))
            if step==400:
                break
            opt_q.zero_grad()
            loss_q=-(joint.detach()*q_logits.log_softmax(-1).T).sum()
            loss_q.backward()
            opt_q.step()
            opt_pi.zero_grad()
            marginal_js=js_distance(marginal,torch.tensor([.5,.5],dtype=DT))
            code_loss=-(joint*q_logits.log_softmax(-1).T.detach()).sum()
            loss_pi=2*marginal_js+lam*code_loss
            loss_pi.backward()
            opt_pi.step()
        histories[name]=history
        finals[name]=dict(policy=pi.detach(),joint=joint.detach(),marginal=marginal.detach(),
            Q_c_given_action=q_logits.softmax(-1).detach(),mutual_information=float(mi.detach()),
            variational_bound=float(lower.detach()),lambda_information=lam)
    return plain(dict(prior=[.5,.5],expert_action_distribution=[.5,.5],
        steps=400,optimizers="Adam lr=0.03 for policy and predictor",
        objective="2*JS(marginal,expert) + lambda*E[-log Q(code|action)]",
        units="nats",histories=histories,finals=finals,
        exact_examples=dict(code_ignored_joint=[[.25,.25],[.25,.25]],code_ignored_mi=0.,
                            separated_joint=[[.5,0],[0,.5]],separated_mi=math.log(2))))

def run(output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    t=time.perf_counter()
    result={}
    for name,fn in [
        ("bc_dagger",lambda:bc_dagger(output)),("compounding",compounding),
        ("irl",irl_features),("delayed_credit",delayed_credit),
        ("gail",lambda:gail(output)),("importance_sampling",importance_sampling),
        ("grl",grl),("one_shot",lambda:one_shot(output)),
        ("information",lambda:information(output))]:
        result[name]=fn()
        print(name,"complete",flush=True)
    result["runtime"]=dict(seconds=time.perf_counter()-t,torch=torch.__version__,
                           numpy=np.__version__,device="cpu",threads=1)
    (output/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"seconds":result["runtime"]["seconds"],
        "corridor":{k:(v["success"],v["total"]) for k,v in result["bc_dagger"]["test"].items()},
        "gail_js":result["gail"]["history"][-1]["js"],
        "one_shot":{k:v["reached_within_0_05_after_8_steps"] for k,v in result["one_shot"]["tests"].items()},
        "information":{k:v["mutual_information"] for k,v in result["information"]["finals"].items()}}),flush=True)
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default=str(Path(__file__).parent/"results"))
    args=parser.parse_args()
    run(args.output)
