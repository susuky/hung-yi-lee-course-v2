"""李宏毅 MLDS 2017: exact calculations for policy gradients and SeqGAN.
Run: python mechanics.py
All gradients use natural logarithms. Examples are authored for the lesson.
"""
from pathlib import Path
import itertools
import json
import math
import numpy as np
import torch

DT = torch.float64
ROOT = Path(__file__).resolve().parent

def to_json(x):
    if isinstance(x, (np.ndarray, torch.Tensor)):
        return x.detach().cpu().tolist() if isinstance(x, torch.Tensor) else x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, dict):
        return {k: to_json(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [to_json(v) for v in x]
    return x

def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def teacher_forcing():
    correct_prob = np.array([0.8, 0.7, 0.6])
    losses = -np.log(correct_prob)
    # EOS counts; PAD positions after EOS do not contribute.
    logp = np.log([[0.8, 0.9, 0.2], [0.7, 0.6, 0.95]])
    mask = np.array([[1., 1., 0.], [1., 1., 1.]])
    sequence_nll = -(logp * mask).sum(axis=1)
    return dict(correct_probability=correct_prob, token_nll=losses,
                joint_probability=np.prod(correct_prob), sequence_nll=losses.sum(),
                masked_logp=logp, mask=mask, masked_sequence_nll=sequence_nll,
                mean_over_sequences=sequence_nll.mean(),
                mean_over_valid_tokens=sequence_nll.sum()/mask.sum(),
                wrongly_include_pad=-logp.sum()/logp.size)

def score_function():
    p = np.array([.2, .5, .3])
    r = np.array([1., 2., 4.])
    scores = np.eye(3) - p
    j = p @ r
    exact = p * (r-j)
    z = torch.tensor(np.log(p), dtype=DT, requires_grad=True)
    tj = (z.softmax(0)*torch.tensor(r, dtype=DT)).sum()
    autograd = torch.autograd.grad(tj, z)[0].detach().numpy()
    fd = []
    eps = 1e-6
    for k in range(3):
        shift = np.zeros(3); shift[k] = eps
        fd.append((softmax(np.log(p)+shift) @ r -
                   softmax(np.log(p)-shift) @ r)/(2*eps))
    b_opt = (p*r*(scores*scores).sum(1)).sum() / (p*(scores*scores).sum(1)).sum()
    stats = []
    for b in [0., j, b_opt]:
        sample_gradient = (r-b)[:,None]*scores
        mean = (p[:,None]*sample_gradient).sum(0)
        cov = np.einsum('n,ni,nj->ij', p, sample_gradient-mean, sample_gradient-mean)
        stats.append(dict(baseline=b, mean=mean, covariance=cov,
                          variance_trace=np.trace(cov)))
    # A finite batch containing only actions 1 and 2.
    idx = np.array([1,2])
    updates = []
    for b in [0.,j]:
        g = ((r[idx]-b)[:,None]*scores[idx]).mean(0)
        updates.append(dict(baseline=b, gradient=g,
                            probability_after=softmax(np.log(p)+.2*g)))
    # Positive integer rewards correspond to repetitions if the sum is normalized equally.
    idx2 = np.array([0,1]); weights=np.array([3,2])
    weighted_sum=(weights[:,None]*scores[idx2]).sum(0)
    duplicated=scores[np.repeat(idx2,weights)].sum(0)
    return dict(probability=p, reward=r, expected_reward=j, exact_gradient=exact,
                autograd=autograd, finite_difference=fd,
                maximum_autograd_difference=float(abs(exact-autograd).max()),
                maximum_finite_difference=float(abs(exact-np.array(fd)).max()),
                baseline_comparisons=stats, finite_batch_indices=idx,
                learning_rate=.2, finite_batch_updates=updates,
                repetition=dict(weighted_sum=weighted_sum, repeated_sum=duplicated,
                                divide_by_examples=weighted_sum/len(idx2),
                                divide_by_repetitions=duplicated/weights.sum()))

def enumeration_credit():
    # Separate logits for root, next word after 0, next word after 1.
    theta = torch.tensor([.4,-.2,.7],dtype=DT,requires_grad=True)
    outcomes=np.array(list(itertools.product([0,1],repeat=2)))
    rewards=torch.tensor([1.,.1,.1,.8],dtype=DT)
    probs=[]; logps=[]; token_scores=[]
    for a,b in outcomes:
        lp1=torch.nn.functional.logsigmoid(theta[0] if a else -theta[0])
        lp2=torch.nn.functional.logsigmoid(theta[1+a] if b else -theta[1+a])
        lp=lp1+lp2
        s1=torch.autograd.grad(lp1,theta,retain_graph=True)[0]
        s2=torch.autograd.grad(lp2,theta,retain_graph=True)[0]
        probs.append(lp.exp());logps.append(lp);token_scores.append(torch.stack([s1,s2]))
    p=torch.stack(probs); scores=torch.stack(token_scores)
    j=(p*rewards).sum()
    exact=torch.autograd.grad(j,theta,retain_graph=True)[0]
    q=[]
    for a in [0,1]:
        ix=torch.tensor(outcomes[:,0]==a)
        q.append((p[ix]*rewards[ix]).sum()/p[ix].sum())
    q=torch.stack(q).detach()
    whole=rewards[:,None]*scores.sum(1)
    partial=q[torch.tensor(outcomes[:,0])][:,None]*scores[:,0]+rewards[:,None]*scores[:,1]
    def stat(g):
        mean=(p.detach()[:,None]*g).sum(0)
        centered=g-mean
        cov=torch.einsum('n,ni,nj->ij',p.detach(),centered,centered)
        return dict(sample_gradients=g,mean=mean,covariance=cov,
                    variance_trace=cov.trace(),root_variance=cov[0,0])
    # Use four equal-probability completions to reproduce the slide's 0.5.
    d=np.array([1.,.1,.1,.8]); rng=np.random.default_rng(2017)
    draw=rng.choice(4,size=(5000,16))
    mc={}
    for n in [1,4,16]:
        samples=d[draw[:,:n]].mean(1)
        mc[str(n)]=dict(mean=samples.mean(),variance=samples.var(),
                       theoretical_variance=d.var()/n)
    return dict(theta=theta,outcomes=outcomes,probabilities=p,
                terminal_rewards=rewards,expected_reward=j,exact_gradient=exact,
                prefix_q=q,whole_sentence=stat(whole),per_token_q=stat(partial),
                lecture_completion_rewards=d,lecture_mean=d.mean(),
                rollout_mc_5000_trials=mc)

def discrete_path():
    # Draw by inverse-CDF with one fixed random number.
    z=np.linspace(-2.,2.,401); p=1/(1+np.exp(-z));u=.62
    sample=(p>u).astype(float)
    # Action 0 earns -1; action 1 earns +2.
    realized=-1+3*sample;expected=-1+3*p
    z0=.1; eps=1e-5
    hard=lambda a:-1+3*float(1/(1+math.exp(-a))>u)
    prob=1/(1+math.exp(-z0))
    return dict(logit_grid=z,probability=p,hard_reward=realized,expected_reward=expected,
                fixed_uniform=u,logit=z0,
                hard_path_finite_difference=(hard(z0+eps)-hard(z0-eps))/(2*eps),
                expected_reward_gradient=3*prob*(1-prob))

def conditional_discriminator():
    # Real: greeting -> hello; name -> John; goodbye -> bye.
    # Fake rotates replies while preserving their marginal distribution.
    real=np.eye(3)/3
    fake=np.roll(np.eye(3),1,axis=1)/3
    joint_d=np.divide(real,real+fake,out=np.full((3,3),.5),where=(real+fake)>0)
    real_m=real.sum(0);fake_m=fake.sum(0)
    marginal_d=real_m/(real_m+fake_m)
    return dict(contexts=['greeting','name','goodbye'],responses=['hello','John','bye'],
                real_joint=real,fake_joint=fake,conditional_d=joint_d,
                unconditional_d=marginal_d,
                expected_fake_unconditional_score=float(fake_m@marginal_d),
                expected_fake_conditional_score=float((fake*joint_d).sum()))

def partial_discriminator():
    # Both distributions have prefix A, with different completions.
    data=np.array([.45,.05,.15,.35])
    gen=np.array([.05,.45,.35,.15])
    full_d=data/(data+gen)
    # outcomes AX, AY, BX, BY
    pd=np.array([data[:2].sum(),data[2:].sum()])
    pg=np.array([gen[:2].sum(),gen[2:].sum()])
    prefix_d=pd/(pd+pg)
    expected_terminal=np.array([gen[:2]@full_d[:2]/pg[0],
                               gen[2:]@full_d[2:]/pg[1]])
    return dict(outcomes=['AX','AY','BX','BY'],data=data,generator=gen,
                terminal_d=full_d,prefix_d=prefix_d,
                expected_terminal_under_generator=expected_terminal,
                discrepancy=prefix_d-expected_terminal)

def maligan():
    p=np.array([.6,.3,.1]);data=np.array([.2,.3,.5])
    d=data/(data+p);odds=d/(1-d)
    scores=np.eye(3)-p
    exact=(p[:,None]*odds[:,None]*scores).sum(0)
    idx=np.array([0,0,1,2]);w=odds[idx];w=w/w.sum()
    b=1/len(idx);centered=w-b
    batch_gradient=(centered[:,None]*scores[idx]).sum(0)
    # Enumerate all batches: normalized-importance weights have finite-sample bias.
    expectation=[]
    for m in [1,2,4,8]:
        batches=np.array(list(itertools.product(range(3),repeat=m)),dtype=int)
        bp=p[batches].prod(1)
        weights=odds[batches];weights=weights/weights.sum(1,keepdims=True)
        gradient=((weights-1/m)[:,:,None]*scores[batches]).sum(1)
        mean=(bp[:,None]*gradient).sum(0)
        expectation.append(dict(batch_size=m,exact_expected_estimator=mean,
                                difference_from_data_gradient=mean-(data-p),
                                batch_count=len(batches)))
    return dict(generator=p,data=data,optimal_d=d,odds=odds,
                reweighted_distribution=p*odds,exact_expected_gradient=exact,
                data_loglikelihood_gradient=data-p,batch_indices=idx,
                normalized_weights=w,zero_sum_baseline=b,centered_weights=centered,
                centered_weight_sum=centered.sum(),batch_gradient=batch_gradient,
                finite_batch_expectations=expectation)

def oracle_metric():
    p=np.array([.7,.2,.1]);collapsed=np.array([1.,0.,0.])
    entropy=-(p*np.log(p)).sum()
    nll_mode=-(collapsed*np.log(p)).sum()
    # Smoothing makes the forward cross entropy finite and exposes lost coverage.
    q=np.array([.998,.001,.001])
    return dict(oracle=p,oracle_entropy=entropy,
                collapsed_generator=collapsed,collapsed_oracle_nll=nll_mode,
                smoothed_collapsed=q,smoothed_oracle_nll=-(q*np.log(p)).sum(),
                real_data_nll_under_collapsed_model=-(p*np.log(q)).sum(),
                oracle_data_nll_under_oracle=entropy,
                true_entropy=entropy,collapsed_entropy=0.)

def dialogue_rewards():
    # All quantities chosen to make each original reward easy to recompute.
    dull_logp=np.log([.01,.04]);lengths=np.array([2.,2.])
    r1=-(dull_logp/lengths).mean()
    cosine=.8;r2=-np.log(cosine)
    forward=np.log(.03)/3;backward=np.log(.04)/2;r3=forward+backward
    weights=np.array([.25,.25,.5])
    return dict(dull_response_probabilities=np.exp(dull_logp),
                dull_lengths=lengths,ease_of_answering=r1,
                same_speaker_cosine=cosine,information_flow=r2,
                forward_probability=.03,forward_length=3,
                backward_probability=.04,backward_length=2,
                semantic_coherence=r3,weights=weights,
                total_reward=weights@np.array([r1,r2,r3]),
                original_information_flow_domain='cosine > 0')

def compute():
    return to_json(dict(
        teacher_forcing=teacher_forcing(),score_function=score_function(),
        credit_assignment=enumeration_credit(),discrete_path=discrete_path(),
        conditional_discriminator=conditional_discriminator(),
        prefix_discriminator=partial_discriminator(),maligan=maligan(),
        oracle_metric=oracle_metric(),dialogue_rewards=dialogue_rewards()))

def main():
    out=ROOT/'outputs';out.mkdir(exist_ok=True)
    result=compute()
    (out/'mechanics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:'computed' for k in result},ensure_ascii=False))
    print('policy gradient',result['score_function']['exact_gradient'])
    print('credit mean',result['credit_assignment']['per_token_q']['mean'])
    print('MaliGAN gradient',result['maligan']['exact_expected_gradient'])
if __name__=='__main__':
    main()
