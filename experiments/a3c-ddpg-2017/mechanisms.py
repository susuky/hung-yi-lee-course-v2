"""Small numerical experiments accompanying the complete 2017 A3C/DDPG lesson."""
from pathlib import Path
import itertools, json
import numpy as np
import torch
from control import n_step_returns, save_json, runtime

HERE = Path(__file__).resolve().parent

def central_difference(function, x, h=1e-6):
    x=np.asarray(x,dtype=np.float64)
    out=np.zeros_like(x)
    for i in range(x.size):
        plus=x.copy();minus=x.copy();plus.flat[i]+=h;minus.flat[i]-=h
        out.flat[i]=(function(plus)-function(minus))/(2*h)
    return out

def mc_td_eight():
    episodes=[[('A',0.,'B'),('B',0.,None)]] + [[('B',1.,None)] for _ in range(6)] + [[('B',0.,None)]]
    samples={'A':[],'B':[]}
    for episode in episodes:
        g=0.
        for s,r,ns in reversed(episode):
            g=r+g;samples[s].append(g)
    mc={s:float(np.mean(x)) for s,x in samples.items()}
    # One batch sweep computes all residuals from the same old value table.
    value={'A':0.,'B':0.};history=[dict(sweep=0,**value)]
    for sweep in range(1,201):
        errors={'A':[],'B':[]}
        for ep in episodes:
            for s,r,ns in ep:errors[s].append(r+(value[ns] if ns else 0.)-value[s])
        value={s:value[s]+.2*float(np.mean(errors[s])) for s in value}
        history.append(dict(sweep=sweep,**value))
    assert mc=={'A':0.,'B':.75}
    np.testing.assert_allclose([value['A'],value['B']],[.75,.75],atol=1e-12)
    return {'episodes':episodes,'visit_counts':{s:len(x) for s,x in samples.items()},
            'mc':mc,'batch_td':value,'batch_step_size':.2,'history':history,
            'history_augmented_B_after_A':0.,'history_augmented_B_at_start':6/7}

def policy_gradient():
    p=np.array([.7,.2,.1]);q=np.array([3.,1.,-2.]);v=float(p@q);adv=q-v
    scores=np.eye(3)-p[None,:]
    direct=(p[:,None]*q[:,None]*scores).sum(axis=0)
    baseline=(p[:,None]*adv[:,None]*scores).sum(axis=0)
    zero=(p[:,None]*v*scores).sum(axis=0)
    logits=torch.tensor(np.log(p),dtype=torch.float64,requires_grad=True)
    expected=(logits.softmax(0)*torch.tensor(q)).sum()
    true=torch.autograd.grad(expected,logits)[0].numpy()
    numerical=central_difference(lambda z:float((np.exp(z-z.max())/np.exp(z-z.max()).sum())@q),np.log(p))
    h=float(-(p*np.log(p)).sum())
    z=torch.tensor(np.log(p),dtype=torch.float64,requires_grad=True)
    pp=z.softmax(0);entropy=-(pp*pp.log()).sum()
    entropy_grad=torch.autograd.grad(entropy,z)[0].numpy()
    entropy_formula=-p*(np.log(p)+h)
    observed_gradient=adv[2]*scores[2]
    updated_logits=np.log(p)+.1*observed_gradient
    updated=np.exp(updated_logits-updated_logits.max());updated/=updated.sum()
    np.testing.assert_allclose(direct,[.63,-.22,-.41],atol=1e-14)
    np.testing.assert_allclose([baseline,true,numerical],np.tile(direct,(3,1)),atol=1e-9)
    np.testing.assert_allclose(zero,0,atol=1e-14)
    np.testing.assert_allclose(entropy_grad,entropy_formula,atol=1e-14)
    return {'probabilities':p.tolist(),'q':q.tolist(),'value':v,'advantages':adv.tolist(),
            'direct_gradient':direct.tolist(),'baseline_gradient':baseline.tolist(),
            'removed_baseline_expected_gradient':zero.tolist(),'finite_difference':numerical.tolist(),
            'entropy':h,'entropy_gradient':entropy_grad.tolist(),
            'fire_observed_gradient':observed_gradient.tolist(),'probabilities_after_fire_negative_advantage':updated.tolist()}

def rollout_targets():
    rewards=[1.,2.,-1.];gamma=.9
    continuing=n_step_returns(rewards,4.,gamma)
    terminal=n_step_returns(rewards,0.,gamma)
    values=np.array([3.,4.,5.,4.])
    one=(np.array(rewards)+gamma*values[1:]).tolist()
    np.testing.assert_allclose(continuing,[4.906,4.34,2.6],atol=1e-12)
    np.testing.assert_allclose(terminal,[1.99,1.1,-1.],atol=1e-12)
    return {'rewards':rewards,'gamma':gamma,'values':values.tolist(),
            'one_step_targets':one,'n_step_targets_bootstrap_4':continuing,
            'n_step_advantages':(np.array(continuing)-values[:-1]).tolist(),
            'terminal_targets':terminal,
            'one_step_terminal':1.,'one_step_time_limit':1+.9*5}

def detach_advantage():
    def gradient(detach):
        theta=torch.tensor(.2,dtype=torch.float64,requires_grad=True)
        lp=torch.nn.functional.logsigmoid(theta)
        advantage=1-theta.square()
        loss=-lp*(advantage.detach() if detach else advantage)
        return float(torch.autograd.grad(loss,theta)[0])
    correct=gradient(True);wrong=gradient(False)
    score_term=-(1/(1+np.exp(.2)))*(.96)
    extra=.4*np.log(1/(1+np.exp(-.2)))
    np.testing.assert_allclose([correct,wrong],[score_term,score_term+extra],atol=1e-14)
    return {'theta':.2,'return':1.,'value':.04,'correct_actor_loss_gradient':correct,
            'gradient_without_detach':wrong,'extra_value_derivative_in_actor_loss':extra}

def stale_and_rmsprop():
    old=0.;new_after_other=1.;eta=.25
    old_grad=old-4.;fresh_grad=new_after_other-4.
    stale=new_after_other-eta*old_grad
    fresh=new_after_other-eta*fresh_grad
    grad=np.array([3.,-4.]);avg=.99*np.zeros(2)+.01*grad**2
    delta=-.01*grad/(np.sqrt(avg)+1e-5)
    assert stale==2. and fresh==1.75
    return {'objective':'0.5 * (theta - 4)^2','worker_copy':old,'other_worker_result':new_after_other,
            'copied_gradient':old_grad,'fresh_gradient':fresh_grad,'stale_step_result':stale,
            'fresh_step_result':fresh,'learning_rate':eta,'rms_gradient':grad.tolist(),
            'rms_square_average':avg.tolist(),'rms_parameter_delta':delta.tolist()}

def finite_mdp():
    # States A,B; action 0: A->A/r0, B->terminal/r2;
    # action 1: A->B/r1, B->A/r0.
    transitions=np.array([[[1.,0.],[0.,1.]],[[0.,0.],[1.,0.]]])
    rewards=np.array([[0.,1.],[2.,0.]])
    policy=np.array([[.6,.4],[.5,.5]]);gamma=.9
    def evaluate(pi):
        p=np.einsum('sa,sak->sk',pi,transitions);r=(pi*rewards).sum(1)
        return np.linalg.solve(np.eye(2)-gamma*p,r)
    old=evaluate(policy);q=rewards+gamma*np.einsum('sak,k->sa',transitions,old)
    chosen=q.argmax(1);new_policy=np.eye(2)[chosen];new=evaluate(new_policy)
    iterates=[old.tolist()];v=old.copy()
    p_new=np.einsum('sa,sak->sk',new_policy,transitions)
    r_new=(new_policy*rewards).sum(1)
    for _ in range(200):v=r_new+gamma*p_new@v;iterates.append(v.tolist())
    assert np.all(new>=old)
    np.testing.assert_allclose(new,[1/.19,.9/.19],atol=1e-12)
    np.testing.assert_allclose(v,new,atol=3e-9)
    return {'gamma':gamma,'transitions':transitions.tolist(),'rewards':rewards.tolist(),
            'old_policy':policy.tolist(),'old_value':old.tolist(),'old_q':q.tolist(),
            'greedy_actions':chosen.tolist(),'one_greedy_step_then_old_policy':q[np.arange(2),chosen].tolist(),
            'all_steps_new_policy_value':new.tolist(),'unroll':iterates}

def double_q_noise():
    errors=np.array(list(itertools.product([-1.,1.],repeat=4)));true=2.
    dqn=[];double=[]
    for online in errors:
        for target in errors:
            dqn.append(true+target.max())
            double.append(true+target[int(online.argmax())])
    correlated=[true+e[int(e.argmax())] for e in errors]
    np.testing.assert_allclose([np.mean(dqn),np.mean(double),np.mean(correlated)],[2.875,2.,2.875])
    return {'actions':4,'true_q':true,'independent_joint_cases':len(dqn),
            'dqn_mean':float(np.mean(dqn)),'double_independent_mean':float(np.mean(double)),
            'double_identical_error_mean':float(np.mean(correlated)),
            'dqn_values':dqn,'double_values':double}

def dueling():
    v=5.;a=np.array([1.,2.,3.]);q=v+a-a.mean();policy=np.array([.7,.2,.1])
    vv=torch.tensor(v,dtype=torch.float64,requires_grad=True)
    aa=torch.tensor(a,dtype=torch.float64,requires_grad=True)
    qq=vv+aa-aa.mean();loss=.5*(qq[0]-7)**2
    gv,ga=torch.autograd.grad(loss,(vv,aa))
    np.testing.assert_allclose(q,[4.,5.,6.])
    np.testing.assert_allclose(ga.numpy(),[-2.,1.,1.])
    np.testing.assert_allclose(v+a,(v+7)+(a-7))
    return {'value_head':v,'raw_advantage':a.tolist(),'centered_advantage':(a-a.mean()).tolist(),
            'q':q.tolist(),'mean_q':float(q.mean()),'policy':policy.tolist(),
            'policy_weighted_q':float(policy@q),'value_head_loss_gradient':float(gv),
            'advantage_head_loss_gradient':ga.tolist(),
            'naive_sum_before_shift':(v+a).tolist(),'naive_sum_after_opposite_shift':((v+7)+(a-7)).tolist(),
            'centered_q_after_raw_advantage_shift':(v+(a+7)-(a+7).mean()).tolist()}

def deterministic_policy_gradient():
    state=torch.tensor([.5,1.,2.],dtype=torch.float64)
    theta=torch.tensor(.2,dtype=torch.float64,requires_grad=True)
    phi=torch.tensor(1.5,dtype=torch.float64,requires_grad=False)
    action=theta*state
    q=-phi*(action-1)**2+state
    gradient=torch.autograd.grad(q.mean(),theta)[0]
    analytical=float((-2*phi*(action.detach()-1)*state).mean())
    f=lambda x:float(np.mean(-1.5*(x[0]*np.array([.5,1.,2.])-1)**2+np.array([.5,1.,2.])))
    numerical=float(central_difference(f,np.array([.2]))[0])
    after=.2+.1*float(gradient)
    np.testing.assert_allclose([float(gradient),analytical,numerical],[2.45,2.45,2.45],atol=1e-9)
    return {'states':state.tolist(),'actor_theta':.2,'critic_phi_frozen':1.5,'actions':action.detach().tolist(),
            'mean_q_before':float(q.detach().mean()),'gradient_autograd':float(gradient),
            'gradient_chain_rule':analytical,'gradient_central_difference':numerical,
            'theta_after_ascent':after,'mean_q_after':f([after]),'detached_action_requires_grad':action.detach().requires_grad}

def target_ema():
    tau=.1;online=10.;target=0.;rows=[]
    for k in range(1,11):
        target=(1-tau)*target+tau*online
        rows.append({'step':k,'target':target,'closed_form':online*(1-(1-tau)**k)})
    np.testing.assert_allclose([x['target'] for x in rows],[x['closed_form'] for x in rows],atol=1e-14)
    return {'tau':tau,'fixed_online_parameter':online,'initial_target':0.,'rows':rows}

def run_mechanisms(output=None):
    torch.set_num_threads(1)
    result={'runtime':runtime(),'mc_td':mc_td_eight(),'policy_gradient':policy_gradient(),
            'rollout_targets':rollout_targets(),'detach_advantage':detach_advantage(),
            'async_and_rmsprop':stale_and_rmsprop(),'policy_improvement':finite_mdp(),
            'double_q':double_q_noise(),'dueling':dueling(),'deterministic_gradient':deterministic_policy_gradient(),
            'target_ema':target_ema()}
    if output is not None:save_json(output,result)
    return result

if __name__=='__main__':
    result=run_mechanisms(HERE/'output'/'mechanisms.json')
    print(json.dumps({k:{x:y for x,y in v.items() if x not in ['history','unroll','dqn_values','double_values','episodes']} if isinstance(v,dict) else v for k,v in result.items()},ensure_ascii=False,indent=2))
