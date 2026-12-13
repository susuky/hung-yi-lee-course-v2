"""Figures drawn from the saved, reproducible HW4 calculations."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
COLORS=['#1f6caa','#d26b18','#12806b','#8054a6']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':110,'savefig.dpi':160})

def save(fig,folder,name):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);fig.tight_layout();fig.savefig(folder/(name+'.png'),bbox_inches='tight');return fig

def preprocessing(result,folder):
    g=result['groups']['A1-preprocess'];fig,axes=plt.subplots(2,2,figsize=(7,6))
    for ax,key,title in zip(axes.flat,['toy_gray','binary','inverted','sampled_stride2'],['Gray pixels','Foreground mask','Inverted mask','Every second row and column']):
        values=np.array(g[key]);ax.imshow(values,cmap='gray',vmin=0,vmax=255 if key=='toy_gray'else 1);ax.set_title(title);ax.set_xticks(range(values.shape[1]));ax.set_yticks(range(values.shape[0]));ax.set_xlabel('x / column');ax.set_ylabel('y / row')
    return save(fig,folder,'a-preprocessing')

def accumulation(result,folder):
    g=result['groups']['A4-memory-and-batch'];fig,ax=plt.subplots(figsize=(7,4));x=np.arange(2)
    for offset,key,label,col in [(-.25,'full_batch_mean_gradient','Full batch gradient',COLORS[0]),(.05,'accumulated_global_mean_gradient','Accumulated gradient',COLORS[1])]:ax.bar(x+offset,g[key],.25,label=label,color=col)
    ax.axhline(0,color='#52616b',lw=.8);ax.set_xticks(x,labels=['theta[0]','theta[1]']);ax.set_ylabel('Gradient of mean loss');ax.legend();ax.set_title('Same parameters, same per-example loss')
    return save(fig,folder,'a-gradient-accumulation')

def returns_plot(result,folder):
    g=result['groups']['B2-normalized-returns'];fig,axes=plt.subplots(2,1,figsize=(7,6),sharex=True);t=np.arange(len(g['returns']))
    axes[0].plot(t,g['returns'],'o-',color=COLORS[0],label='Discounted return');axes[0].axhline(g['mean'],ls='--',color=COLORS[1],label='Batch mean');axes[0].set_ylabel('Return');axes[0].legend();axes[0].set_title('From final reward to update weights')
    axes[1].bar(t,g['weights'],color=[COLORS[0]if y>=0 else COLORS[1]for y in g['weights']]);axes[1].axhline(0,color='#52616b',lw=.8);axes[1].set_ylabel('Normalized weight');axes[1].set_xlabel('Time step');axes[1].set_xticks(t)
    return save(fig,folder,'b-discount-normalization')

def learning(result,folder):
    b=result['groups']['B3-policy-gradient'];q=result['groups']['B5-dqn-targets'];fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot([x['step']for x in b['bandit_trace']]+[len(b['bandit_trace'])],[x['expected_reward']for x in b['bandit_trace']]+[b['bandit_final_expected_reward']],color=COLORS[0]);axes[0].set_xlabel('Gradient update');axes[0].set_ylabel('Expected reward');axes[0].set_title('Two-action policy')
    values=np.array([x['online_after']for x in q['tiny_q_trace']]);steps=[x['step']for x in q['tiny_q_trace']]
    for i,(s,a)in enumerate([(0,0),(0,1),(1,0),(1,1)]):axes[1].plot(steps,values[:,s,a],label=f'Q({s},{a})',color=COLORS[i])
    axes[1].set_xlabel('Gradient update');axes[1].set_ylabel('Q value');axes[1].set_title('One-hot linear Q model');axes[1].legend(fontsize=9)
    return save(fig,folder,'b-learning-updates')

def optimizers(result,folder):
    g=result['groups']['C3-rmsprop'];fig,ax=plt.subplots(figsize=(8,4.5))
    for i,row in enumerate(g['variants']):ax.plot([x['step']for x in row['trace']],[x['theta_after']for x in row['trace']],'o-',label=row['name'],color=COLORS[i])
    ax.set_xlabel('Update');ax.set_ylabel('Parameter theta');ax.set_title('Same gradient sequence, different optimizer states');ax.legend(fontsize=9)
    return save(fig,folder,'c-rmsprop')

def horizon(result,folder):
    g=result['groups']['C4-discount-horizon'];fig,ax=plt.subplots(figsize=(7,4))
    for i,row in enumerate(g['rows']):ax.plot(range(len(row['powers'])),row['powers'],label=f"gamma = {row['gamma']}",color=COLORS[i])
    ax.set_xlabel('Steps until reward');ax.set_ylabel('Weight on one future reward');ax.set_ylim(0,1.04);ax.set_title('Discount at each distance');ax.legend()
    return save(fig,folder,'c-discount-horizon')

def target_and_epsilon(result,folder):
    g=result['groups']['C5-target-epsilon'];fig,axes=plt.subplots(2,2,figsize=(10,7))
    for ax,item in zip(axes.flat,g['target_schedules']):
        rows=item['rows'];steps=[r['step']for r in rows];ax.plot(steps,[r['online']for r in rows],'o-',label='Online',color=COLORS[0]);ax.step(steps,[r['target']for r in rows],where='post',label='Target',color=COLORS[1]);ax.set_title(f"Copy every {item['interval']} updates");ax.set_xlabel('Update');ax.set_ylabel('Parameter');ax.legend(fontsize=9)
    rows=g['epsilon_schedule'];ax=axes.flat[-1];ax.plot([r['exploration_step']for r in rows],[r['epsilon']for r in rows],'o-',color=COLORS[2]);ax.set_xlabel('Exploration step');ax.set_ylabel('Epsilon');ax.set_title('Random-action probability');ax.ticklabel_format(axis='x',style='sci',scilimits=(0,0))
    return save(fig,folder,'c-target-and-epsilon')

def advantage(result,folder):
    g=result['groups']['C6-actor-critic'];fig,axes=plt.subplots(1,2,figsize=(10,4));t=np.arange(len(g['rewards']))
    axes[0].bar(t,g['td_error'],color=COLORS[0]);axes[0].set_title('One-step TD error');axes[0].set_ylabel('Delta');axes[0].set_xlabel('Time step');axes[0].set_xticks(t)
    for i,row in enumerate(g['by_lambda']):axes[1].plot(t,row['advantages'],'o-',label=f"lambda = {row['lambda']}",color=COLORS[i])
    axes[1].set_title('Advantage from the same trajectory');axes[1].set_xlabel('Time step');axes[1].set_ylabel('Advantage');axes[1].set_xticks(t);axes[1].legend()
    return save(fig,folder,'c-td-gae')

PLOTS={'a':[preprocessing,accumulation],'b':[returns_plot,learning],'c':[optimizers,horizon,target_and_epsilon,advantage]}
def all_plots(result,folder):
    paths=[]
    for group,funcs in PLOTS.items():
        for fn in funcs:
            fig=fn(result,folder);paths.append(str(Path(folder)));plt.close(fig)
    return paths
