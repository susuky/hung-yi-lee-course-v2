"""Small numerical exercises for the algorithms named in A3's bonus slides."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parent

def gae(rewards,values,dones,gamma=.9,lam=.95):
    deltas=np.asarray(rewards)+gamma*(1-np.asarray(dones,dtype=float))*np.asarray(values[1:])-np.asarray(values[:-1])
    advantages=np.empty_like(deltas);running=0.
    for t in range(len(deltas)-1,-1,-1):
        running=deltas[t]+gamma*lam*(not dones[t])*running
        advantages[t]=running
    return deltas,advantages

def compute():
    delta,adv=gae([0.,0.,1.],[.5,.4,.2,0.],[False,False,True])
    ppo=[]
    for ratio in [.5,1.5]:
        for advantage in [1.,-1.]:
            unclipped=ratio*advantage
            clipped=np.clip(ratio,.8,1.2)*advantage
            ppo.append({'ratio':ratio,'advantage':advantage,
                        'unclipped':float(unclipped),'clipped':float(clipped),
                        'surrogate':float(min(unclipped,clipped))})
    fisher=np.diag([4.,1.]);g=np.array([2.,2.])
    direction=np.linalg.solve(fisher,g)
    scale=np.sqrt(.02/(g@direction));step=scale*direction
    dueling_a=np.array([1.,3.,-1.]);dueling_v=2.
    priority=np.sqrt([1.,4.,9.]);probability=priority/priority.sum()
    importance=1/(3*probability);importance/=importance.max()
    atoms=np.array([0.,1.,2.])
    distributions=[np.array([.5,0.,.5]),np.array([0.,1.,0.])]
    distribution_examples=[{'probabilities':p.tolist(),'mean':float(p@atoms),
                            'variance':float(p@(atoms-p@atoms)**2)} for p in distributions]
    result={
      'gae':{'rewards':[0,0,1],'values':[.5,.4,.2,0.],'gamma':.9,'lambda':.95,
             'deltas':delta.tolist(),'advantages':adv.tolist(),
             'critic_return_targets':(adv+np.array([.5,.4,.2])).tolist()},
      'importance_ratio':{'new_probability':.6,'old_probability':.4,'ratio':.6/.4},
      'ppo_clip':ppo,
      'natural_gradient':{'fisher':fisher.tolist(),'gradient':g.tolist(),
                          'direction':direction.tolist(),'delta':.01,'step':step.tolist(),
                          'quadratic_kl':float(.5*step@fisher@step)},
      'dueling':{'value':dueling_v,'advantages':dueling_a.tolist(),
                 'advantage_mean':float(dueling_a.mean()),
                 'q':(dueling_v+dueling_a-dueling_a.mean()).tolist()},
      'prioritized_replay':{'absolute_td_errors':[1,4,9],'alpha':.5,'priorities':priority.tolist(),
                            'probabilities':probability.tolist(),'beta':1.,
                            'normalized_importance_weights':importance.tolist()},
      'multi_step':{'rewards':[1,2,3],'gamma':.9,'next_value':4,
                    'three_step_target':1+.9*2+.9**2*3+.9**3*4,
                    'terminal_target':1+.9*2+.9**2*3},
      'distributional':{'atoms':atoms.tolist(),'examples':distribution_examples},
      'noisy_linear':{'input':2,'mu_weight':1,'sigma_weight':.1,
                      'noise':[-1,1],'outputs':[1.8,2.2]}
    }
    path=BASE/'outputs/bonus-numeric.json';path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(2,2,figsize=(10,8),layout='constrained')
    x=np.linspace(.3,1.7,300)
    for a,color in [(1.,'#267a72'),(-1.,'#bd684e')]:
        axes[0,0].plot(x,np.minimum(x*a,np.clip(x,.8,1.2)*a),color=color,label=f'Advantage {a:+g}')
    axes[0,0].axvline(.8,color='gray',linestyle='--');axes[0,0].axvline(1.2,color='gray',linestyle='--')
    axes[0,0].set(xlabel='New / old action probability',ylabel='Clipped surrogate',title='PPO: flatten the beneficial extreme')
    axes[0,0].legend()
    axes[0,1].bar(['error 1','error 4','error 9'],probability,color='#4b6d91')
    axes[0,1].set(ylabel='Sampling probability',title='PER: alpha=0.5 gives priorities 1, 2, 3')
    axes[1,0].plot([1,2,3],delta,'o--',label='One-step TD residual')
    axes[1,0].plot([1,2,3],adv,'s-',label='GAE: gamma=0.9, lambda=0.95')
    axes[1,0].set(xlabel='Decision',ylabel='Advantage estimate',title='The final positive residual reaches earlier steps')
    axes[1,0].legend(fontsize=8)
    axes[1,1].bar(atoms-.14,distributions[0],width=.28,label='Mean 1; variance 1')
    axes[1,1].bar(atoms+.14,distributions[1],width=.28,label='Mean 1; variance 0')
    axes[1,1].set(xlabel='Return value',ylabel='Probability',title='Equal expectations, different return distributions')
    axes[1,1].legend(fontsize=8)
    for ax in axes.flat:ax.grid(alpha=.15)
    fig.savefig(BASE/'figures/09-bonus-mechanisms.png',dpi=150);plt.close(fig)
    return result

if __name__=='__main__':
    print(json.dumps(compute(),ensure_ascii=False,indent=2))
