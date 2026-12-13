"""Executable numerical examples used in the HW4 lesson."""
import itertools,json,math
from pathlib import Path
import torch
from core import ROOT,bleu2
def main():
    torch.set_default_dtype(torch.float64)
    p=torch.tensor([.2,.5,.3]); reward=torch.tensor([1.,.4,.1])
    expected=float(p@reward)
    score=torch.eye(3)-p
    exact=p*(reward-expected)
    baseline_results=[]
    for b in [0.,.4,expected,float((p*reward*score.square().sum(1)).sum()/(p*score.square().sum(1)).sum())]:
        grads=(reward-b)[:,None]*score
        mean=(p[:,None]*grads).sum(0)
        variance=float((p[:,None]*(grads-mean).square()).sum())
        baseline_results.append({'baseline':b,'per_action_gradients':grads.tolist(),'expected_gradient':mean.tolist(),'trace_variance':variance})
    paired={}
    for method in ['same_batch_mean','leave_one_out']:
        outcomes=[]
        for a,b in itertools.product(range(3),repeat=2):
            if method=='same_batch_mean':
                base=(reward[a]+reward[b])/2
                grad=((reward[a]-base)*score[a]+(reward[b]-base)*score[b])/2
            else:
                grad=((reward[a]-reward[b])*score[a]+(reward[b]-reward[a])*score[b])/2
            outcomes.append((float(p[a]*p[b]),grad))
        mean=sum(w*g for w,g in outcomes)
        variance=sum(w*float((g-mean).square().sum()) for w,g in outcomes)
        paired[method]={'expected_gradient':mean.tolist(),'trace_variance':variance}
    logits=p.log().requires_grad_()
    value=(logits.softmax(0)*reward).sum()
    value.backward()
    gradients={'probabilities':p.tolist(),'rewards':reward.tolist(),'expected_reward':expected,'exact_gradient':exact.tolist(),'autograd':logits.grad.tolist(),'baselines':baseline_results,'two_sample_baselines':paired}
    state_p=torch.tensor([.6,.4]);next_values=torch.tensor([.8,.2])
    target=.1+float(state_p@next_values)
    q=torch.tensor([.3,.9]);pi=torch.tensor([.7,.3])
    v=float(pi@q);actorgradient=pi*(q-v)
    prefix=[0.,.2,.15,.6,.7];shaped=[b-a for a,b in zip(prefix,prefix[1:])]
    td={'reward_now':.1,'next_policy':state_p.tolist(),'next_q':next_values.tolist(),'target':target,'current_estimate':.45,'squared_error':(.45-target)**2,'q_gradient':2*(.45-target),'critic_values':q.tolist(),'actor_policy':pi.tolist(),'state_value':v,'actor_logit_gradient':actorgradient.tolist(),'prefix_scores':prefix,'shaped_rewards':shaped,'shaped_sum':sum(shaped),'soft_update':{'old_target':.4,'trained_value':1.,'rate':.1,'new_target':.46}}
    boring={'reply_probabilities':[.25,.0625],'lengths':[2,4]}
    boring['reward']=-sum(math.log(p)/n for p,n in zip(boring['reply_probabilities'],boring['lengths']))/2
    coherence={'forward_logprob':-6.,'reply_length':3,'backward_logprob':-8.,'input_length':4,'slide_forward_reward':-2.,'paper_bidirectional_reward':-4.}
    examples=[]
    reference='today is very hot'.split()
    for sentence in ['today is very hot','today was so awesome','i do not know','today']:
        examples.append({'reference':' '.join(reference),'hypothesis':sentence,'score':bleu2(sentence.split(),reference)})
    mix={'tokens':['today','is','very','hot','<eos>'],'schedule':[{'s':s,'cross_entropy_positions':list(range(1,s+1)),'reinforce_positions':list(range(s+1,6))} for s in [5,3,1,0]]}
    result={'policy_gradient':gradients,'td_and_shaping':td,'ease_of_answering':boring,'coherence':coherence,'bleu2_examples':examples,'mixer_schedule':mix}
    out=ROOT/'outputs';out.mkdir(exist_ok=True)
    (out/'mechanics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
