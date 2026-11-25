"""MUSE update order and full SGNS policy reward for the Fall 2017 RL(1) lesson.

python experiments/fall2017_rl1_walkthrough.py
The fixed numerical core retains a positive-only log-sigmoid illustration.
This file computes the paper's complete negative-sampling reward separately.
"""
from pathlib import Path
import json
import numpy as np
from fall2017_rl1_numeric import OUT, plain, muse_calculations, softmax, sigmoid, finite_gradient

def supplemental_calculations():
    m=muse_calculations();s=m['sgns'];selected=m['selector_value_update']['selected_index']
    logits=np.asarray(m['logits']);pi=softmax(logits);context=np.asarray(m['context_sum'])
    Q=np.asarray(m['selector_Q']);score=np.eye(3)[selected]-pi
    full_reward=float(s['log_objective']);g=full_reward*score
    fd=finite_gradient(lambda z:full_reward*np.log(softmax(z)[selected]),logits)
    new_u=np.asarray(s['updated_U']);new_v=np.asarray(s['updated_V'])
    dot=float(new_u@new_v[0]);new_y=float(sigmoid(dot));q=float(m['value_sigmoid_logits'][selected])
    delta=q-new_y;value_loss=-new_y*np.log(q)-(1-new_y)*np.log1p(-q)
    g_context=Q.T@g
    return plain({
      'full_sgns_policy':{
        'selected_index':selected,'reward_definition':'log sigma(positive dot) plus all sampled log sigma(-negative dot) terms',
        'frozen_reward':full_reward,'selector_probabilities':pi,'score_gradient_logits':score,
        'ascent_gradient_logits':g,'finite_difference':fd,'gradient_error':np.max(abs(g-fd)),
        'ascent_gradient_Q':np.outer(g,context),'ascent_gradient_context':g_context,
        'ascent_gradient_each_context_word':np.tile(g_context,(3,1)),
      },
      'positive_only_illustration':{
        **m['selector_policy_sample'],
        'reward_definition':'log sigma(positive dot) only; a separate simplified one-step example',
      },
      'value_target_after_representation_update':{
        'order':['update U and V by simultaneous SGNS ascent at learning rate 0.1',
                 'compute the new positive-pair sigmoid reward',
                 'hold that reward fixed and compute selector BCE gradient'],
        'U_new':new_u,'V_positive_new':new_v[0],'dot_new':dot,
        'old_reward':m['selector_value_update']['reward_positive_collocation'],
        'new_reward':new_y,'selector_q_before_update':q,'binary_cross_entropy':value_loss,
        'loss_gradient_selected_logit':delta,'loss_gradient_selected_Q_row':delta*context,
        'loss_gradient_context':delta*Q[selected],
        'loss_gradient_each_context_word':np.tile(delta*Q[selected],(3,1)),
      },
    })

def main():
    result=supplemental_calculations();OUT.mkdir(parents=True,exist_ok=True)
    dest=OUT/'supplemental-results.json'
    dest.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

