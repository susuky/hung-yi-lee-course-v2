from pathlib import Path
import json,math
from fractions import Fraction as F

def softmax(z):
    m=max(z); q=[math.exp(x-m) for x in z]; t=sum(q)
    return [x/t for x in q]
def fd(fun,x,eps=1e-6):
    ans=[]
    for i in range(len(x)):
        a=list(x); b=list(x); a[i]+=eps; b[i]-=eps
        ans.append((fun(a)-fun(b))/(2*eps))
    return ans
def calculate():
    result={}
    probs=[F(7,10),F(2,10),F(1,10)]
    labels=['left','right','fire']; cumulative=[sum(probs[:i+1]) for i in range(3)]
    uniforms=[F(x,100) for x in [20,69,70,85,90,99]]
    acts=[labels[next(i for i,c in enumerate(cumulative) if u<c)] for u in uniforms]
    result['categorical_sampling']={'probabilities':list(map(float,probs)),'cdf':list(map(float,cumulative)),'uniforms':list(map(float,uniforms)),'sampled_actions':acts,'argmax_for_every_draw':'left'}
    p=.2; c=.8*.7*.5
    result['trajectory_probability']={'initial_probability':1.,'policy_right_s1':p,'environment_r0_s2_given_s1_right':.8,'policy_fire_s2':.7,'environment_r5_s3_given_s2_fire':.5,'path_probability':p*c,'new_right_probability':.4,'new_path_probability':.4*c,'theta_parameterization':'p=sigmoid(theta)','d_p_d_theta':p*(1-p),'d_log_path_d_theta':1-p,'d_path_d_theta':c*p*(1-p)}
    probs2=[.25,.75]; returns=[2.,1.]; samples=[0,1,1,1]
    result['sample_average']={'probabilities':probs2,'returns':returns,'observed_actions':samples,'exact_expected_return':sum(p*r for p,r in zip(probs2,returns)),'sample_average':sum(returns[a] for a in samples)/len(samples),'incorrect_extra_probability_average':sum(probs2[a]*returns[a] for a in samples)/len(samples)}
    pi=[.7,.2,.1]; z=list(map(math.log,pi)); selected=[0,2]; rewards=[2.,1.]; n=2
    def loss(logits):
        q=softmax(logits)
        return -sum(r*math.log(q[a]) for r,a in zip(rewards,selected))/n
    total=-sum(r*math.log(pi[a]) for r,a in zip(rewards,selected))
    grad=[sum(r*(pi[j]-(j==a)) for r,a in zip(rewards,selected))/n for j in range(3)]
    result['weighted_cross_entropy']={'probabilities':pi,'selected_actions':['left','fire'],'returns':rewards,'episode_count':n,'per_sample_ce':[-math.log(pi[a]) for a in selected],'weighted_loss_sum':total,'loss_mean_over_episodes':total/n,'duplicated_example_count':3,'duplicated_example_loss_sum':-2*math.log(pi[0])-math.log(pi[2]),'duplicated_example_mean':total/3,'loss_gradient_logits':grad,'finite_difference_logits':fd(loss,z),'single_negative_weight_left':{'weight':-1.,'loss':math.log(pi[0]),'loss_gradient_logits':[(-1)*(pi[j]-(j==0)) for j in range(3)]}}
    w=.4; x=1.; xn=2.; r=.5; gamma=.9; lr=.1
    v=w*x; vn=w*xn; target=r+gamma*vn; delta=target-v
    semi=(v-target)*x; full=delta*(gamma*xn-x)
    result['td_gradient']={'w':w,'x_current':x,'x_next':xn,'reward':r,'gamma':gamma,'learning_rate':lr,'current_value':v,'next_value':vn,'fixed_target':target,'td_error':delta,'half_squared_error':delta**2/2,'semi_gradient':semi,'full_residual_gradient':full,'w_after_td':w-lr*semi,'w_after_full_residual_descent':w-lr*full,'fd_fixed_target':fd(lambda ww:.5*(ww[0]*x-target)**2,[w])[0],'fd_full_target':fd(lambda ww:.5*(r+gamma*ww[0]*xn-ww[0]*x)**2,[w])[0]}
    b_returns=[0]+[1]*6+[0]
    result['mc_td_history']={'episodes':[{'states':['A','B'],'rewards':[0,0]}]+[{'states':['B'],'rewards':[1]} for _ in range(6)]+[{'states':['B'],'rewards':[0]}],'b_visits':8,'b_reward_sum':6,'mc_a':0.,'mc_b':sum(b_returns)/len(b_returns),'batch_td_a_merged_b':sum(b_returns)/len(b_returns),'b_after_a_visits':1,'b_after_a_mean':0.,'b_at_start_visits':7,'b_at_start_mean':6/7,'history_augmented_a':0.}
    s=.5; optimum=.6*s; grid=[-1.,-.5,0.,.5,1.]
    q=lambda a:1-(a-optimum)**2
    a=0.; grad_a=2*(optimum-a); new_a=a+.1*grad_a
    result['continuous_action']={'state':s,'q_definition':'Q(s,a)=1-(a-0.6s)^2, a in [-1,1]','grid_actions':grid,'grid_q':[q(a) for a in grid],'grid_argmax':max(grid,key=q),'continuous_argmax':optimum,'optimal_q':q(optimum),'initial_action':a,'initial_q':q(a),'action_gradient':grad_a,'step_size':.1,'updated_action':new_a,'updated_q':q(new_a)}
    return result

if __name__=='__main__':
    values=calculate()
    destination=Path(__file__).with_name('results.json')
    destination.write_text(json.dumps(values,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(values,ensure_ascii=False,indent=2))
