"""A3 report exercise: one exploration hyperparameter, four complete learning curves.
python study.py             # reuse saved completed runs; train the missing routes
python study.py --rerun-all # start all four routes from their common initialization
"""
from pathlib import Path
import argparse,json,types,time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import dqn

BASE=Path(__file__).resolve().parent
DECAYS=(200,2000,20000,200000)

def run_study(rerun_all=False):
    routes=[]
    for decay in DECAYS:
        out=BASE/'outputs'/f'epsilon-{decay}'
        out.mkdir(parents=True,exist_ok=True)
        dqn.OUT=out
        record=out/'dqn-training.json'
        checkpoint=out/'dqn-checkpoint.pt'
        if decay==20000 and not rerun_all and not record.exists():
            record=BASE/'pretrained/dqn-20000-training.json'
            checkpoint=BASE/'pretrained/dqn-20000.pt'
            origin='reused completed 2018 follow-along run; original wrappers identical'
        else:
            origin='2017 original wrappers, new Atari training'
        if record.exists() and not rerun_all:
            result=json.loads(record.read_text(encoding='utf-8'))
        else:
            config=dict(dqn.DEFAULT,algorithm='dqn',epsilon_decay_steps=decay)
            args=types.SimpleNamespace(**config)
            torch.manual_seed(args.seed)
            env=dqn.make_env(args.seed,test=False)
            agent=dqn.Agent_DQN(env,args)
            result=agent.train()
            dqn.close_env(env)
        eval_path=out/'evaluation-2017.json'
        if eval_path.exists() and not rerun_all:
            evaluation=json.loads(eval_path.read_text(encoding='utf-8'))
        else:
            evaluation=dqn.evaluate_checkpoint(checkpoint,100)
            dqn.save_json(eval_path,evaluation)
        route={'epsilon_decay_steps':decay,'origin':origin,
               'record':record.relative_to(BASE).as_posix(),
               'checkpoint':checkpoint.relative_to(BASE).as_posix(),
               'config':result['config'],
               'training_seconds':result['seconds'],
               'decisions':result['decisions'],
               'optimizer_updates':result['optimizer_updates'],
               'target_copies':len(result['target_copy_decisions']),
               'segments':result['segments'],
               'last30_mean':float(np.mean([r['raw_reward'] for r in result['segments'][-30:]])),
               'training_raw_reward':result['raw_reward_in_decisions'],
               'training_clipped_reward':result['clipped_reward_in_decisions'],
               'evaluation':evaluation}
        routes.append(route)
        print(json.dumps({k:v for k,v in route.items() if k not in ['segments','evaluation','config']},
                         ensure_ascii=False),flush=True)
    result={'varying_parameter':'epsilon_decay_steps','decay_settings':list(DECAYS),
            'training_seed':2018,'eval_seed':11037,'routes':routes,
            'x_axis':'agent decisions: one call to wrapped env.step',
            'y_axis':'mean raw reward in last 30 completed EpisodicLife segments',
            'rolling_first_episode':30,
            'experiment_question':'How does the time spent exploring change collected experience and the short-run learning curve?'}
    dqn.save_json(BASE/'outputs/study.json',result)
    plot_study(result)
    return result

def plot_study(result):
    fig,axes=plt.subplots(2,1,figsize=(10.5,8),layout='constrained')
    for r in result['routes']:
        x=np.asarray([v['decision'] for v in r['segments']])
        y=np.asarray([v['raw_reward'] for v in r['segments']])
        axes[0].plot(x[29:],np.convolve(y,np.ones(30)/30,mode='valid'),
                     label=f"decay {r['epsilon_decay_steps']:,}")
        steps=np.arange(1,20001)
        eps=1-np.minimum((steps-1)/r['epsilon_decay_steps'],1)*(1-.025)
        axes[1].plot(steps,eps,label=f"decay {r['epsilon_decay_steps']:,}")
    axes[0].set(xlabel='Agent decisions',ylabel='Raw reward: mean of last 30 life segments',
                title='Four DQN runs: same initialization, one exploration setting changed')
    axes[1].set(xlabel='Agent decisions',ylabel='Epsilon',ylim=(0,1.03),
                title='Probability of drawing a random action')
    for ax in axes:
        ax.legend(ncol=2,fontsize=9);ax.grid(alpha=.2)
    p=BASE/'figures/06-four-exploration-settings.png'
    fig.savefig(p,dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.6),layout='constrained')
    labels=[f"{r['epsilon_decay_steps']:,}" for r in result['routes']]
    means=[r['evaluation']['mean_reward'] for r in result['routes']]
    ax.bar(labels,means,color=['#4b6d91','#4e9080','#bf8043','#865a9c'])
    for i,value in enumerate(means):
        ax.text(i,value+.015,f'{value:.3f}',ha='center')
    ax.set(xlabel='Exploration decay decisions',ylabel='Mean raw reward',
           title='Frozen models: original 2017 test(), 100 life segments')
    ax.set_ylim(0,max(means)*1.25+.05)
    ax.grid(axis='y',alpha=.2)
    fig.savefig(BASE/'figures/07-four-frozen-evaluations.png',dpi=150);plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--rerun-all',action='store_true')
    args=parser.parse_args()
    run_study(args.rerun_all)
