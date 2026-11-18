"""Replay the official learn/server cells and inspect environment-history effects."""
from pathlib import Path
import sys,copy,io,contextlib,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments'))
import ml2023_hw12_mechanics as m
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

def original_learn_check():
    torch.manual_seed(2023)
    first=m.OriginalPolicy();second=copy.deepcopy(first)
    states=torch.tensor([[0.,1.,.1,-.2,.03,0.,0.,0.],[.1,.8,-.2,-.1,.1,.03,0.,1.]])
    actions=torch.tensor([2,0]);weights=torch.from_numpy(np.asarray([1.,-.5],dtype=np.float64))
    agent=m.OriginalAgent(first)
    original_logs=m.Categorical(first(states)).log_prob(actions)
    agent.learn(original_logs,weights)
    opt=torch.optim.SGD(second.parameters(),lr=.002)
    repeated_logs=m.Categorical(second(states)).log_prob(actions)
    opt.zero_grad();(-(repeated_logs*weights)).sum().backward();opt.step()
    difference={n:float((p.detach()-dict(second.named_parameters())[n].detach()).abs().max())
                for n,p in first.named_parameters()}
    return {'source_cell':28,'fixed_actions':actions.tolist(),'weights':weights.tolist(),
            'max_parameter_difference':max(difference.values()),'per_parameter_difference':difference,
            'source_fc2_gradient':None if first.fc2.weight.grad is None else first.fc2.weight.grad.tolist()}

def history_replay(actions,warmup=False):
    env=m.make_env()
    warmup_first_state=None;warmup_reward=None
    if warmup:
        m.official_fix(env,2023);warmup_first_state=env.reset().tolist()
        _,warmup_reward,_,_=env.step(1)
    m.official_fix(env,2023)
    rows=[]
    for acts in actions:
        initial=env.reset().tolist();total=0.;end=None
        for j,a in enumerate(acts):
            _,r,done,_=env.step(a);total+=r
            if done:end=j+1;break
        rows.append({'initial_state':initial,'return':total,'done_at':end,'length':len(acts)})
    env.close()
    return {'warmup_one_step':warmup,'warmup_first_state':warmup_first_state,'warmup_reward':warmup_reward,
            'episodes':rows,'mean_return':float(np.mean([r['return'] for r in rows]))}

class RecordedEnvironment:
    def __init__(self,env):self.env=env;self.episodes=[]
    def __getattr__(self,name):return getattr(self.env,name)
    def reset(self,*args,**kwargs):
        self.episodes.append({'steps':0,'done_at':None})
        return self.env.reset(*args,**kwargs)
    def step(self,action):
        result=self.env.step(action);r=self.episodes[-1];r['steps']+=1
        if result[2]:r['done_at']=r['steps']
        return result

def original_server_check(actions,outdir):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for label,change in [('complete',0),('first_episode_short',-1),('first_episode_extra',1)]:
        candidate=copy.deepcopy(actions)
        if change<0:candidate[0]=candidate[0][:-1]
        elif change>0:candidate[0].append(0)
        array=np.empty(5,dtype=object)
        for i,a in enumerate(candidate):array[i]=np.asarray(a,dtype=np.int64)
        path=outdir/(label+'.npy');np.save(path,array)
        env=RecordedEnvironment(m.make_env())
        scope={'np':np,'PATH':str(path),'env':env,'seed':2023,'fix':m.official_fix,
               'agent':m.OriginalAgent(m.OriginalPolicy()),'plt':plt}
        text=io.StringIO()
        with contextlib.redirect_stdout(text):
            exec(compile(''.join(m.cells[49]['source']),'official-cell-49','exec'),scope)
        rows.append({'case':label,'input_lengths':[len(a) for a in candidate],
                     'original_cell_completed':True,'source_text_output':text.getvalue(),
                     'source_returns':scope['test_total_reward'],'recorded_episodes':env.episodes,
                     'exact_last_action_checks':[e['done_at']==len(a) for e,a in zip(env.episodes,candidate)]})
        env.close();plt.close('all')
    return rows

def run(outdir):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    actions=m.source_saved_results()['actions']
    fresh=history_replay(actions,False);used=history_replay(actions,True)
    result={'original_learn':original_learn_check(),'environment_history':{'fresh':fresh,'warmup_then_reseed':used,
            'difference_by_episode':[b['return']-a['return'] for a,b in zip(fresh['episodes'],used['episodes'])],
            'gym_reset_source':'lunar_lander.py reset destroys/rebuilds bodies but retains the Box2D world; this replay compares only the stated warmup history'},
            'original_server':original_server_check(actions,outdir/'action-files')}
    m.write_json(outdir/'results.json',result)
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',default='experiments/output/ml2023-hw12/contracts')
    args=p.parse_args();r=run(args.output)
    print(json.dumps(r,ensure_ascii=False,indent=2))
