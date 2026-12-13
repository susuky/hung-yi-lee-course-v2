"""Deep RL (2), 2017 Fall: small, reproducible worked examples.

Run: python deeprl2_lab.py
All arrays here are authored teaching examples. Source references and the
separate real DDPG training experiment are described in README.md.
"""
from pathlib import Path
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent

def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()

def finite_difference(f, x, eps=1e-6):
    x = np.array(x, dtype=float, copy=True)
    g = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        xp, xm = x.copy(), x.copy()
        xp[idx] += eps
        xm[idx] -= eps
        g[idx] = (f(xp) - f(xm)) / (2 * eps)
    return g

def error_max(x, y):
    return float(np.max(np.abs(np.asarray(x) - np.asarray(y))))

def to_json(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: to_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_json(v) for v in x]
    return x

def mc_td_example():
    rewards = np.array([1., 2., 3.])
    values = np.array([2., 3., 4.])
    gamma, alpha = .9, .1
    returns = np.empty(3)
    g = 0.
    for t in range(2, -1, -1):
        g = rewards[t] + gamma * g
        returns[t] = g
    td_targets = rewards + gamma * np.r_[values[1:], 0.]
    return dict(
        rewards=rewards, initial_values=values, gamma=gamma, alpha=alpha,
        terminal_bootstrap=0., mc_returns=returns,
        mc_errors=returns-values, mc_updated=values+alpha*(returns-values),
        td_targets=td_targets, td_errors=td_targets-values,
        td_updated=values+alpha*(td_targets-values),
        update_convention="All targets use the initial values, then update each distinct state once.")

def dqn_example():
    q, r, gamma, alpha = 2., 1., .9, .1
    target_next = np.array([3., 1.])
    y = r + gamma * target_next.max()
    residual = q-y
    def stopped_loss(z):
        return .5*(z[0]-y)**2
    def unstopped_two_network_loss(z):
        return .5*(z[0]-(r+gamma*np.max(z[1:])))**2
    # A separate illustration where the SAME scalar parameter appears in both sides.
    def tied_loss(z):
        return .5*(z[0]-(r+gamma*max(z[0]+1., z[0]-1.)))**2
    return dict(
        q=q, reward=r, gamma=gamma, alpha=alpha,
        target_next_q=target_next, greedy_action_zero_based=0,
        target=y, td_error=y-q, half_squared_loss=.5*residual**2,
        online_gradient=residual, target_network_gradient=np.zeros(2),
        updated_q=q-alpha*residual,
        finite_difference_online=finite_difference(stopped_loss, [q]),
        unstopped_two_network_gradients=finite_difference(unstopped_two_network_loss, [q, *target_next]),
        tied_parameter_full_gradient=finite_difference(tied_loss, [q]),
        tied_parameter_updated_q=q-alpha*residual*(1-gamma),
        terminal_target=r,
        target_rule="Compute y under no_grad; current Q still receives its own gradient.")

def double_example():
    online = np.array([2., 5.])
    target = np.array([4., 3.])
    r, gamma = 1., .9
    chosen = int(online.argmax())
    errors = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    # Exact enumeration: two independent, zero-mean estimators of (0,0).
    cases = []
    for i, estimate_a in enumerate(errors):
        action = int(np.argmax(estimate_a))  # first action wins a tie
        for j, estimate_b in enumerate(errors):
            cases.append(dict(
                estimator_a=i, estimator_b=j, selected_action=action,
                max_same_estimator=float(estimate_a.max()),
                independently_evaluated=float(estimate_b[action])))
    same_mean = np.mean([x["max_same_estimator"] for x in cases])
    separate_mean = np.mean([x["independently_evaluated"] for x in cases])
    return dict(
        reward=r, gamma=gamma, online_next_q=online, target_next_q=target,
        selected_action_zero_based=chosen,
        double_target=r+gamma*target[chosen],
        dqn_target=r+gamma*target.max(),
        exact_bias_demo=dict(
            true_q=[0., 0.], estimator_errors=errors, joint_cases=cases,
            case_probability=1/16, expected_max=same_mean,
            expected_independent_evaluation=separate_mean,
            max_bias=same_mean, double_bias=separate_mean,
            tie_rule="first index",
            assumption="Independent estimation errors in this exact enumeration."))

def per_example():
    delta = np.array([-.5, 1.5, -3.5, .5])
    epsilon, alpha, beta = .5, 1., 1.
    priorities = np.abs(delta)+epsilon
    def calc(a, b):
        p = priorities**a
        p = p/p.sum()
        w = (len(delta)*p)**(-b)
        wn = w/w.max()  # global maximum across this entire four-item buffer
        return dict(alpha=a, beta=b, probabilities=p, raw_is_weights=w,
                    normalized_is_weights=wn,
                    expected_unweighted_delta=np.dot(p, delta),
                    expected_raw_weighted_delta=np.dot(p, w*delta),
                    expected_normalized_weighted_delta=np.dot(p, wn*delta))
    return dict(
        td_errors=delta, epsilon=epsilon, priorities=priorities,
        uniform_mean_delta=delta.mean(),
        main=calc(alpha, beta), fractional=calc(.6, .4),
        normalization_scope="maximum weight across the entire four-item replay buffer",
        expectation_scope="Sampling with replacement; every stored item has positive probability.")

def dueling_example():
    V = 3.
    raw_A = np.array([1., 2., 6.])
    action, target, alpha = 1, 4., .1
    centered = raw_A-raw_A.mean()
    q = V+centered
    residual = q[action]-target
    J = np.eye(3)-np.ones((3,3))/3.
    gV = residual
    gA = residual*J[action]
    new_V, new_A = V-alpha*gV, raw_A-alpha*gA
    new_Q = new_V+new_A-new_A.mean()
    theta = np.r_[V, raw_A]
    def loss(z):
        qq=z[0]+z[1:]-z[1:].mean()
        return .5*(qq[action]-target)**2
    grad = np.r_[gV, gA]
    return dict(
        V=V, raw_advantages=raw_A, mean_raw_advantage=raw_A.mean(),
        centered_advantages=centered, q=q, action_zero_based=action,
        target=target, alpha=alpha, half_squared_loss=.5*residual**2,
        dq_draw_A=J, gradient_V=gV, gradient_raw_A=gA,
        delta_V=-alpha*gV, delta_raw_A=-alpha*gA,
        updated_V=new_V, updated_raw_A=new_A, updated_q=new_Q,
        common_raw_offset=10., q_after_common_offset=V+(raw_A+10)-(raw_A+10).mean(),
        max_centered_q=V+raw_A-raw_A.max(),
        finite_difference_gradient=finite_difference(loss, theta),
        finite_difference_error=error_max(grad, finite_difference(loss, theta)),
        interpretation="Mean centering makes V=mean(Q); raw A still admits a common offset.")

def policy_gradient_example():
    pi = np.array([.25, .75])
    logits = np.log(pi)
    rewards = np.array([1., 3.])
    scores = np.eye(2)-pi[None,:]
    mean_reward = np.dot(pi, rewards)
    def moments(b):
        samples = (rewards-b)[:,None]*scores
        expected = pi@samples
        variance = pi@((samples-expected)**2)
        return dict(baseline=b, sample_gradients=samples,
                    expected_gradient=expected, coordinate_variance=variance,
                    covariance=sum(pi[i]*np.outer(samples[i]-expected,samples[i]-expected)
                                   for i in range(2)))
    norm2 = np.sum(scores**2, axis=1)
    b_opt = np.dot(pi, rewards*norm2)/np.dot(pi, norm2)
    H = -np.dot(pi, np.log(pi))
    dH = -pi*(np.log(pi)+H)
    eta = .1
    expected_grad = pi@(rewards[:,None]*scores)
    # Shared scalar theta: logits=(theta,0), V=theta, sampled G=2, action=0.
    theta = np.array([.4])
    G = 2.
    p_shared = softmax([theta[0], 0.])
    frozen_adv = G-theta[0]
    stopped = lambda z: -math.log(softmax([z[0],0.])[0])*frozen_adv
    unstopped = lambda z: -math.log(softmax([z[0],0.])[0])*(G-z[0])
    d_policy = -frozen_adv*(1-p_shared[0])
    return dict(
        policy=pi, logits=logits, deterministic_action_returns=rewards,
        score_vectors=scores, expected_reward=mean_reward,
        no_baseline=moments(0.), value_baseline=moments(mean_reward),
        variance_minimizing_baseline=moments(b_opt),
        entropy=H, entropy_gradient=dH, entropy_coefficient=eta,
        expected_reward_gradient=expected_grad,
        entropy_regularized_expected_gradient=expected_grad+eta*dH,
        entropy_finite_difference=finite_difference(
            lambda z:-np.dot(softmax(z),np.log(softmax(z))),logits),
        reward_gradient_finite_difference=finite_difference(
            lambda z:np.dot(softmax(z),rewards),logits),
        shared_trunk_detach=dict(
            theta=theta[0], G=G, V=theta[0], action_zero_based=0,
            action_probability=p_shared[0], frozen_advantage=frozen_adv,
            policy_loss=-math.log(p_shared[0])*frozen_adv,
            correct_policy_loss_gradient=d_policy,
            unstopped_policy_loss_gradient=d_policy+math.log(p_shared[0]),
            separate_half_value_loss=.5*frozen_adv**2,
            separate_value_loss_gradient=theta[0]-G,
            finite_difference_stopped=finite_difference(stopped,theta),
            finite_difference_unstopped=finite_difference(unstopped,theta)),
        objective="Single-state expected return plus entropy; actor advantage is detached.")

def a3c_example():
    rewards = np.array([1., -.5, 2.])
    values = np.array([1.5, 2., 3.])
    gamma, bootstrap = .9, 4.
    def backward_returns(tail):
        result = np.empty(len(rewards))
        for t in range(len(rewards)-1, -1, -1):
            tail = rewards[t]+gamma*tail
            result[t] = tail
        return result
    returns = backward_returns(bootstrap)
    terminal = backward_returns(0.)
    alpha = .1
    initial, optimum = 0., 2.
    ga = optimum-initial
    after_a = initial+alpha*ga
    stale_b = optimum-initial
    fresh_b = optimum-after_a
    return dict(
        gamma=gamma, rewards=rewards, initial_values=values,
        nonterminal_bootstrap=bootstrap, n_step_returns=returns,
        advantages=returns-values, terminal_returns=terminal,
        value_half_losses=.5*(returns-values)**2,
        value_loss_gradients=values-returns,
        asynchronous_scalar_demo=dict(
            objective="-0.5*(theta-2)^2", initial_global_theta=initial,
            worker_a_snapshot=initial, worker_b_snapshot=initial,
            alpha=alpha, worker_a_gradient=ga, global_after_a=after_a,
            stale_worker_b_gradient=stale_b,
            global_after_stale_b=after_a+alpha*stale_b,
            recomputed_worker_b_gradient=fresh_b,
            global_after_fresh_b=after_a+alpha*fresh_b,
            scope="Two-worker arrival-order arithmetic, evaluated sequentially."),
        discount_convention="Original A3C rollout update: discounted n-step returns, no extra absolute gamma^t factor.")

def dpg_example():
    states = np.array([-1., .5, 2.])
    theta = np.array([.2, .1])
    alpha = .1
    features = np.c_[states, np.ones(3)]
    def values(z):
        actions = features@z
        return -(actions-.5*states)**2+.2*states
    actions = features@theta
    dQ_da = -2*(actions-.5*states)
    each_gradient = features*dQ_da[:,None]
    grad = each_gradient.mean(axis=0)
    updated = theta+alpha*grad
    fd = finite_difference(lambda z:values(z).mean(),theta)
    return dict(
        states=states, theta=theta, alpha=alpha,
        actor="mu(s)=theta[0]*s+theta[1]",
        critic="Q(s,a)=-(a-0.5*s)^2+0.2*s",
        actions=actions, q_values=values(theta), mean_Q=values(theta).mean(),
        actor_jacobian_rows=features, dQ_da=dQ_da,
        per_state_actor_gradients=each_gradient, mean_actor_gradient=grad,
        updated_theta=updated, updated_actions=features@updated,
        updated_q_values=values(updated), updated_mean_Q=values(updated).mean(),
        finite_difference_gradient=fd, finite_difference_error=error_max(grad,fd),
        objective="Mean Q over the fixed three-state replay distribution; critic parameters fixed.")

def ddpg_example():
    s = np.array([1., -.5])
    a_buffer = np.array([.2, -.4])
    rewards = np.array([.5, -.2])
    sn = np.array([.8, -.2])
    terminal = np.array([False, True])
    theta = np.array([.2, .1])
    theta_target = np.array([.1, .05])
    w = np.array([.4, .5, .1])           # Q=w_s*s+w_a*a+b
    w_target = np.array([.3, .4, .05])
    gamma, critic_lr, actor_lr, tau = .9, .1, .1, .1
    target_actions = theta_target[0]*sn+theta_target[1]
    target_q = w_target[0]*sn+w_target[1]*target_actions+w_target[2]
    y = rewards+gamma*(~terminal)*target_q
    X = np.c_[s, a_buffer, np.ones(2)]
    q_buffer = X@w
    residual = q_buffer-y
    gcritic = X.T@residual/len(s)
    w_new = w-critic_lr*gcritic
    actor_features = np.c_[s, np.ones(2)]
    actor_actions_before = actor_features@theta
    # Match Algorithm 1 order: update critic, then use that critic in actor ascent.
    dQ_da = np.full(len(s), w_new[1])
    gactor_each = actor_features*dQ_da[:,None]
    gactor = gactor_each.mean(axis=0)
    theta_new = theta+actor_lr*gactor
    target_theta_new = tau*theta_new+(1-tau)*theta_target
    target_w_new = tau*w_new+(1-tau)*w_target
    critic_loss = lambda z:.5*np.mean((X@z-y)**2)
    actor_objective = lambda z:np.mean(w_new[0]*s+w_new[1]*(actor_features@z)+w_new[2])
    # Euler-Maruyama OU step with dt=1 and fixed standard-normal inputs.
    normals=np.array([.5, -1., .25, 0.])
    ou_theta, ou_mu, ou_sigma, dt = .15, 0., .2, 1.
    x=0.; noise=[x]
    for z in normals:
        x += ou_theta*(ou_mu-x)*dt+ou_sigma*math.sqrt(dt)*z
        noise.append(x)
    k=np.arange(21)
    return dict(
        states=s, replay_actions=a_buffer, rewards=rewards,
        next_states=sn, true_terminal=terminal,
        gamma=gamma, critic_lr=critic_lr, actor_lr=actor_lr, tau=tau,
        actor_before=theta, target_actor_before=theta_target,
        critic_before=w, target_critic_before=w_target,
        target_actions=target_actions, target_q=target_q, stopped_targets=y,
        q_on_replay_actions=q_buffer, residual_q_minus_y=residual,
        critic_half_mean_squared_loss=critic_loss(w),
        critic_gradient=gcritic, critic_after=w_new,
        actor_actions_before=actor_actions_before,
        dQ_da_after_critic_step=dQ_da,
        actor_gradient_each=gactor_each, actor_ascent_gradient=gactor,
        actor_after=theta_new, actor_actions_after=actor_features@theta_new,
        target_actor_after=target_theta_new, target_critic_after=target_w_new,
        finite_difference_critic=finite_difference(critic_loss,w),
        finite_difference_actor=finite_difference(actor_objective,theta),
        finite_difference_errors=dict(
            critic=error_max(gcritic,finite_difference(critic_loss,w)),
            actor=error_max(gactor,finite_difference(actor_objective,theta))),
        ou=dict(theta=ou_theta, mu=ou_mu, sigma=ou_sigma, dt=dt,
                initial=0., standard_normals=normals, noise_sequence=noise),
        repeated_soft_update=dict(k=k, fixed_online_parameter=1.,
                                  initial_target=0., tau=tau,
                                  target_value=1-(1-tau)**k,
                                  remaining_gap=(1-tau)**k),
        update_order=["critic descent on replay actions",
                      "actor ascent through updated critic's action derivative",
                      "both targets softly follow updated online parameters"],
        gradient_scope="TD targets detached; actor gradient holds critic weights fixed and keeps dQ/da.")

def model_error_example():
    true_a, learned_a = .9, .95
    initial, horizon, gamma = 1., 10, .9
    t = np.arange(horizon+1)
    true_x=initial*true_a**t
    model_x=initial*learned_a**t
    errors=np.abs(model_x-true_x)
    # |fhat(x)-f(x)| <= .05 on the true trajectory [0,1].
    local_bound=.05
    global_bound=local_bound*(1-learned_a**t)/(1-learned_a)
    true_reward=-true_x[:-1]**2
    model_reward=-model_x[:-1]**2
    discount=gamma**np.arange(horizon)
    return dict(
        initial_state=initial, horizon=horizon, gamma=gamma,
        actions=np.zeros(horizon),
        true_dynamics="x_next=0.9*x+0.5*a",
        learned_dynamics="x_next=0.95*x+0.5*a",
        t=t, true_states=true_x, imagined_states=model_x,
        state_errors=errors, one_step_error_on_true_states=.05*true_x[:-1],
        one_step_error_bound=local_bound, model_lipschitz=learned_a,
        accumulated_error_bound=global_bound,
        true_rewards=true_reward, imagined_rewards=model_reward,
        true_discounted_return=np.dot(discount,true_reward),
        imagined_discounted_return=np.dot(discount,model_reward),
        discounted_return_error=np.dot(discount,model_reward-true_reward),
        scope="Fixed zero-action rollout of the explicitly stated true and learned teaching models.")

def all_examples():
    return dict(
        mc_td=mc_td_example(), dqn=dqn_example(), double=double_example(),
        per=per_example(), dueling=dueling_example(),
        policy_gradient=policy_gradient_example(), a3c=a3c_example(),
        dpg=dpg_example(), ddpg=ddpg_example(), model_error=model_error_example())

def main():
    payload=dict(
        metadata=dict(
            title="Deep RL (2): fixed worked examples",
            lesson="2017 Fall ADL x MLDS",
            dtype="NumPy float64", numpy_version=np.__version__,
            index_convention="Python zero-based action indices",
            loss_convention="One half squared error where explicitly stated",
            provenance="Authored teaching examples; no paper benchmark data in these arrays.",
            training_results="training-results.json",
            sources=[
                "https://www.csie.ntu.edu.tw/~yvchen/f106-adl/doc/171204+171207_DeepRL2.pdf",
                "https://proceedings.mlr.press/v32/silver14.pdf",
                "https://proceedings.mlr.press/v32/silver14-supp.pdf",
                "https://arxiv.org/abs/1509.02971"]),
        examples=all_examples())
    path=HERE/"results.json"
    path.write_text(json.dumps(to_json(payload),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("Wrote",path)
    print(json.dumps(to_json({
        "mc":payload["examples"]["mc_td"]["mc_returns"],
        "td":payload["examples"]["mc_td"]["td_targets"],
        "dqn_target":payload["examples"]["dqn"]["target"],
        "double_target":payload["examples"]["double"]["double_target"],
        "dueling_new_Q":payload["examples"]["dueling"]["updated_q"],
        "dpg_gradient":payload["examples"]["dpg"]["mean_actor_gradient"],
        "ddpg_targets":payload["examples"]["ddpg"]["stopped_targets"],
        "ddpg_actor_after":payload["examples"]["ddpg"]["actor_after"]
    }),indent=2))
    return payload

if __name__ == "__main__":
    main()
