"""Render data figures used by the two illustrated lessons."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter

HERE=Path(__file__).resolve().parent
COLORS=['#206b93','#db6b42','#4b8a64','#7b5aa6']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':14,
                     'axes.labelsize':11,'figure.facecolor':'#fcfbf7','axes.facecolor':'#fcfbf7',
                     'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'#fcfbf7'})

def read(name):return json.loads((HERE/'output'/name).read_text(encoding='utf-8'))
def save(fig,folder,name):
    fig.tight_layout(pad=2)
    path=folder/name;fig.savefig(path,dpi=150);plt.close(fig)
    return path

def make_figures(folder=None):
    folder=Path(folder or HERE/'output'/'figures');folder.mkdir(parents=True,exist_ok=True)
    m=read('mechanisms.json');a=read('a3c/results.json');d=read('ddpg/results.json');paths=[]
    fig,ax=plt.subplots(1,2,figsize=(11,4.2))
    h=m['mc_td']['history'];x=[z['sweep'] for z in h][:41]
    for i,k in enumerate(['A','B']):ax[0].plot(x,[z[k] for z in h][:41],label='TD '+k,color=COLORS[i],lw=2)
    ax[0].axhline(.75,color='#666666',ls=':',label='TD fixed point 0.75')
    ax[0].set(xlabel='Batch sweep',ylabel='Estimated value',title='Eight fixed episodes, batch TD');ax[0].legend()
    x=np.arange(2);w=.34
    ax[1].bar(x-w/2,[m['mc_td']['mc'][s] for s in ['A','B']],w,label='MC',color=COLORS[0])
    ax[1].bar(x+w/2,[m['mc_td']['batch_td'][s] for s in ['A','B']],w,label='Batch TD',color=COLORS[1])
    ax[1].set(xticks=x,xticklabels=['A: 1 visit','B: 8 visits'],ylabel='Converged value',ylim=(0,.85),title='Different questions use different evidence')
    for xx,yy in [(x[0]-w/2,0),(x[1]-w/2,.75),(x[0]+w/2,.75),(x[1]+w/2,.75)]:ax[1].text(xx,yy+.02,f'{yy:.2f}',ha='center')
    ax[1].legend();paths.append(save(fig,folder,'mc-td-eight.png'))

    fig,ax=plt.subplots(1,2,figsize=(11,4.3))
    p=m['policy_gradient'];x=np.arange(3);w=.34
    ax[0].bar(x-w/2,p['probabilities'],w,color=COLORS[0],label='Before')
    ax[0].bar(x+w/2,p['probabilities_after_fire_negative_advantage'],w,color=COLORS[1],label='After: fire advantage = -4.1')
    ax[0].set(xticks=x,xticklabels=['Left','Right','Fire'],ylabel='Action probability',title='One sampled action changes all softmax outputs');ax[0].legend(fontsize=9)
    t=m['rollout_targets']
    ax[1].plot([0,1,2],t['n_step_targets_bootstrap_4'],'o-',label='Bootstrap V(s3) = 4',color=COLORS[0])
    ax[1].plot([0,1,2],t['terminal_targets'],'s-',label='True terminal: bootstrap = 0',color=COLORS[1])
    for x0,y0 in enumerate(t['n_step_targets_bootstrap_4']):ax[1].annotate(f'{y0:.3f}',(x0,y0),xytext=(4,7),textcoords='offset points')
    for x0,y0 in enumerate(t['terminal_targets']):ax[1].annotate(f'{y0:.2f}',(x0,y0),xytext=(4,-17),textcoords='offset points')
    ax[1].set(xticks=[0,1,2],xlabel='Position inside the rollout',ylabel='Return target',title='Rewards [1, 2, -1], gamma = 0.9');ax[1].legend(fontsize=9)
    paths.append(save(fig,folder,'advantage-and-returns.png'))

    fig,ax=plt.subplots(1,2,figsize=(11,4.3))
    eps=a['training_episodes'];xx=np.array([e['global_steps'] for e in eps]);yy=np.array([e['return'] for e in eps])
    ax[0].scatter(xx,yy,s=6,alpha=.18,color=COLORS[0],label='Completed episode')
    if len(yy)>=50:ax[0].plot(xx[49:],np.convolve(yy,np.ones(50)/50,'valid'),color=COLORS[1],lw=2,label='Last 50 completed episodes')
    ax[0].set(xlabel='Training environment steps (all 4 workers)',ylabel='Episode return',title='A3C: 200,000 training steps',ylim=(0,520));ax[0].legend(fontsize=8)
    ax[0].xaxis.set_major_locator(MaxNLocator(5))
    ax[0].xaxis.set_major_formatter(FuncFormatter(lambda x,pos: f'{x/1000:g}k'))
    updates=[]
    for rank in range(4):updates+=read(f'a3c/worker-{rank}.json')['updates']
    stale=[u['other_completed_updates'] for u in updates];values,counts=np.unique(stale,return_counts=True)
    ax[1].bar(values,counts/len(stale),color=COLORS[2])
    ax[1].set(xlabel='Other completed updates during this rollout/update',ylabel=f'Fraction of {len(stale):,} updates',title=f'Asynchronous updates: mean {np.mean(stale):.2f}')
    ax[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    paths.append(save(fig,folder,'a3c-learning-and-staleness.png'))

    fig,ax=plt.subplots(figsize=(10.5,4.1))
    for key,label,color,marker in [('initial','Initial argmax',COLORS[1],'o'),('final_sample','Trained sample',COLORS[2],'x'),('final_argmax','Trained argmax',COLORS[0],'+')]:
        yy=[r['return'] for r in a[key]['records']]
        ax.plot(range(20),yy,marker+'-',label=f"{label}: mean {np.mean(yy):.2f}",color=color,lw=1,ms=7)
    ax.annotate('Sampled policy: seed 201717 ends at step 45',(17,45),xytext=(7,170),arrowprops={'arrowstyle':'->'},fontsize=10)
    ax.set(xlabel='Evaluation seed minus 201700 (same 20 starts)',ylabel='Undiscounted episode return',title='CartPole-v1: evaluation policy changes the result',ylim=(0,535))
    ax.set_xticks(range(0,20,2));ax.legend(loc='center left')
    paths.append(save(fig,folder,'a3c-fixed-seed-evaluation.png'))

    fig,ax=plt.subplots(1,2,figsize=(11,4.2))
    pi=m['policy_improvement'];uv=np.array(pi['unroll'])
    for i,label in enumerate(['A','B']):
        ax[0].plot(np.arange(41),uv[:41,i],label=f'State {label}',color=COLORS[i],lw=2)
        ax[0].axhline(pi['all_steps_new_policy_value'][i],ls=':',color=COLORS[i],alpha=.7)
    ax[0].set(xlabel='Number of new-policy steps before old-policy tail',ylabel='Expected discounted return',title='Q(old policy, greedy action) is the first step');ax[0].legend()
    vals=[m['double_q'][k] for k in ['dqn_mean','double_independent_mean','double_identical_error_mean']]
    ax[1].bar([0,1,2],vals,color=[COLORS[1],COLORS[0],COLORS[3]])
    ax[1].axhline(2,color='#555555',ls='--',label='True value = 2')
    for i,y in enumerate(vals):ax[1].text(i,y+.05,f'{y:.3f}',ha='center')
    ax[1].set(xticks=[0,1,2],xticklabels=['One estimator\nselects + evaluates','Independent estimators\nselect / evaluate','Identical errors\nselect / evaluate'],ylim=(0,3.3),ylabel='Mean selected estimate',title='Four actions, zero-mean +/-1 errors')
    ax[1].tick_params(axis='x',labelsize=9);ax[1].legend()
    paths.append(save(fig,folder,'policy-improvement-and-double-q.png'))

    fig,ax=plt.subplots(1,2,figsize=(11,4.2))
    grid=np.linspace(-.2,1.2,150);s=np.array([.5,1.,2.])
    yy=np.mean(-1.5*(grid[:,None]*s-1)**2+s,axis=1)
    ax[0].plot(grid,yy,color=COLORS[0]);dp=m['deterministic_gradient']
    ax[0].scatter([.2,dp['theta_after_ascent']],[dp['mean_q_before'],dp['mean_q_after']],color=[COLORS[1],COLORS[2]],zorder=3)
    ax[0].annotate('theta = 0.200',(.2,dp['mean_q_before']),xytext=(.32,-1.15),arrowprops={'arrowstyle':'->'})
    ax[0].annotate(f"theta = {dp['theta_after_ascent']:.3f}",(dp['theta_after_ascent'],dp['mean_q_after']),xytext=(.62,.3),arrowprops={'arrowstyle':'->'})
    ax[0].set(xlabel='Actor parameter theta; action = theta * state',ylabel='Mean fixed-critic Q',title='Gradient through action: dQ/dtheta = 2.45')
    rows=m['target_ema']['rows'];ax[1].plot([0]+[r['step'] for r in rows],[0]+[r['target'] for r in rows],'o-',color=COLORS[0],label='Target, tau = 0.1')
    ax[1].axhline(10,color=COLORS[1],ls='--',label='Fixed online parameter = 10')
    ax[1].set(xlabel='Soft updates',ylabel='One parameter value',title='Target follows a moving average');ax[1].legend()
    paths.append(save(fig,folder,'dpg-and-target-updates.png'))

    fig,ax=plt.subplots(1,2,figsize=(11,4.2))
    ep=d['training_episodes'];x=np.array([e['step'] for e in ep]);y=np.array([e['return'] for e in ep])
    ax[0].scatter(x,y,color=COLORS[0],alpha=.4,s=12,label='Noisy training episode')
    ax[0].plot(x[9:],np.convolve(y,np.ones(10)/10,'valid'),color=COLORS[1],lw=2,label='Last 10 episodes')
    ax[0].axvspan(0,2000,color='#bbbbbb',alpha=.25,label='Random warm-up')
    ax[0].set(xlabel='Training environment steps',ylabel='Undiscounted 200-step return',title='DDPG: 30,000 steps, 28,000 gradient updates');ax[0].legend(fontsize=8)
    ck=[{'step':0,'evaluation':d['initial']}]+d['checkpoints']
    xx=np.array([e['step'] for e in ck]);yy=np.array([e['evaluation']['mean'] for e in ck])
    err=np.array([e['evaluation']['std_population'] for e in ck])
    ax[1].plot(xx,yy,'o-',color=COLORS[2],label='Mean of fixed 20 seeds, no action noise')
    ax[1].fill_between(xx,yy-err,yy+err,color=COLORS[2],alpha=.15,label='+/- 1 population SD across 20 episodes')
    ax[1].set(xlabel='Training steps at checkpoint',ylabel='Undiscounted 200-step return',title='Fixed-seed checkpoint evaluation');ax[1].legend(fontsize=8)
    paths.append(save(fig,folder,'ddpg-learning-and-evaluation.png'))

    fig,ax=plt.subplots(2,1,figsize=(10.5,6),sharex=True)
    for key,label,color in [('initial','Initial actor',COLORS[1]),('final','Trained actor',COLORS[0])]:
        steps=d[key]['records'][0]['trajectory'];state=np.array([t['state'] for t in steps])
        angle=np.arctan2(state[:,1],state[:,0]);torque=np.array([t['action'][0] for t in steps])
        ax[0].plot(angle,color=color,label=label);ax[1].plot(torque,color=color,label=label)
    ax[0].axhline(0,color='#555555',ls=':',lw=1)
    ax[0].set(ylabel='Angle in radians (wrapped)',title='Pendulum-v1, same start seed 201700: swing up, then balance')
    ax[1].set(ylabel='Torque',xlabel='Evaluation step',ylim=(-2.15,2.15))
    ax[0].legend();ax[1].legend()
    paths.append(save(fig,folder,'ddpg-angle-and-torque.png'))
    return paths

if __name__=='__main__':
    print('\n'.join(str(p) for p in make_figures()))
