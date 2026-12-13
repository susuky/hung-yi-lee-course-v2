"""2023 HW12: original network, LunarLander-v2 updates, and InstructGPT Eq.2."""
from pathlib import Path
import sys,os,json,copy,ast,re,time,argparse
ROOT=Path(__file__).resolve().parents[1]
for folder in [ROOT/'.qa/rl-deps',ROOT/'.qa/ml2023-hw12-gym0252']:
    sys.path.insert(0,str(folder))
os.environ.setdefault('SDL_VIDEODRIVER','dummy')
os.environ.setdefault('SDL_AUDIODRIVER','dummy')
import numpy as np
import torch
from torch import nn,optim
from torch.nn import functional as F
from torch.distributions import Categorical
import gym,Box2D
torch.set_num_threads(2)
cells=json.loads((ROOT/'sources/notebooks/ml2023-hw12-official.ipynb').read_text(encoding='utf-8'))['cells']
SCOPE={'torch':torch,'np':np,'nn':nn,'optim':optim,'F':F,'Categorical':Categorical}
for i in (6,26,28):
    exec(compile(''.join(cells[i]['source']),f'official-cell-{i}','exec'),SCOPE)
OriginalPolicy=SCOPE['PolicyGradientNetwork']
OriginalAgent=SCOPE['PolicyGradientAgent']
official_fix=SCOPE['fix']
DEFAULT={'batches':100,'episodes_per_batch':5,'model_seed':2023,'action_seed':2023,
 'environment_seed':2023,'evaluation_seed':2023,'gamma':0.99,'actor_lr':0.002,
 'critic_lr':0.001,'middle_layer':False,'ptx_weight':0.5,'kl_beta':0.02,
 'answer_probability':0.6,'reference_probability':0.5,'reward_a':2.0,'pretrain_probability_a':0.0}

def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def make_env():
    # Keep the original four-return API. Its passive checker predates NumPy 2.
    return gym.make('LunarLander-v2',disable_env_checker=True)

def make_policy(middle_layer=False):
    if not middle_layer:return OriginalPolicy()
    class WithMiddle(OriginalPolicy):
        def forward(self,state):
            h=torch.tanh(self.fc1(state));h=torch.tanh(self.fc2(h))
            return F.softmax(self.fc3(h),dim=-1)
    return WithMiddle()

class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(8,16),nn.Tanh(),nn.Linear(16,16),nn.Tanh(),nn.Linear(16,1))
    def forward(self,states):return self.layers(states).squeeze(-1)

def discounted(rewards,gamma):
    out=np.empty(len(rewards),dtype=np.float64);tail=0.
    for i in range(len(rewards)-1,-1,-1):
        tail=float(rewards[i])+gamma*tail;out[i]=tail
    return out

def collect(env,policy,episodes,with_grad=True):
    trajectories=[]
    with torch.set_grad_enabled(with_grad):
        for _ in range(episodes):
            state=env.reset()
            tr={'states':[],'actions':[],'rewards':[],'after':[],'logs':[]}
            while True:
                dist=Categorical(policy(torch.as_tensor(state,dtype=torch.float32)))
                action=dist.sample()
                nxt,reward,done,info=env.step(int(action.item()))
                tr['states'].append(np.asarray(state,dtype=np.float32).copy())
                tr['actions'].append(int(action.item()));tr['rewards'].append(float(reward))
                tr['after'].append(np.asarray(nxt,dtype=np.float32).copy())
                if with_grad:tr['logs'].append(dist.log_prob(action))
                state=nxt
                if done:
                    tr['truncated']=bool(info.get('TimeLimit.truncated',False))
                    tr['terminated']=not tr['truncated'];break
            trajectories.append(tr)
    return trajectories

def serial_trajectory(tr):
    return {k:(np.asarray(v).tolist() if k in ('states','after') else v)
            for k,v in tr.items() if k!='logs'}

def architecture_check(config):
    torch.manual_seed(config['model_seed']);model=OriginalPolicy()
    env=make_env();official_fix(env,2023)
    initial=env.reset();action=int(env.action_space.sample())
    _,reward,_,_=env.step(action);env.close()
    states=torch.tensor([initial.tolist(),[0.,1.,.1,-.2,.03,0.,0.,0.]],dtype=torch.float32)
    original=copy.deepcopy(model.state_dict());rows={}
    for label,middle in [('original',False),('with_fc2',True)]:
        m=make_policy(middle);m.load_state_dict(original)
        opt=optim.SGD(m.parameters(),lr=config['actor_lr'])
        probs=m(states);loss=-(probs[[0,1],[2,0]].log()*torch.tensor([1.,-.5])).sum()
        opt.zero_grad();loss.backward()
        grads={n:None if p.grad is None else float(p.grad.norm()) for n,p in m.named_parameters()}
        active=sum(p.numel() for n,p in m.named_parameters() if grads[n] is not None)
        opt.step()
        changes={n:float((p.detach()-original[n]).abs().max()) for n,p in m.named_parameters()}
        m.load_state_dict(original);before=m(states).detach()
        with torch.no_grad():m.fc2.weight.fill_(5.);m.fc2.bias.fill_(-3.)
        rows[label]={'probabilities':probs.detach().tolist(),'registered_parameters':sum(p.numel() for p in m.parameters()),
         'active_parameters':active,'gradient_norms':grads,'sgd_parameter_changes':changes,
         'fc2_perturbation_max_output_change':float((m(states).detach()-before).abs().max())}
    return {'original_cells':[6,26,28],'seed2023_initial_state':initial.tolist(),'seed2023_random_action':action,
            'first_reward':float(reward),'paths':rows,'critic_parameters':sum(p.numel() for p in Value().parameters())}

def source_saved_results():
    text=''.join(cells[41]['outputs'][0]['text'])
    actions=ast.literal_eval(text.split('Action list looks like',1)[1].split("Action list's shape")[0].strip())
    text=''.join(cells[32]['outputs'][-1].get('text',[]))
    steps=[int(x) for x in re.findall(r'rewards looks like\s+\((\d+),\)',text)]
    returns=[float(x) for x in re.findall(r'Your reward is :\s*([-.\d]+)',''.join(cells[49]['outputs'][0]['text']))]
    mean=float(''.join(cells[39]['outputs'][0]['text']).strip())
    return {'batch_steps':steps,'batches':len(steps),'episodes':len(steps)*5,'training_steps':sum(steps),
     'actions':actions,'action_lengths':[len(a) for a in actions],
     'action_counts':[sum(a.count(k) for a in actions) for k in range(4)],
     'printed_episode_returns_rounded':returns,'saved_exact_test_mean':mean,
     'source_runtime':{'gym':'0.25.2','numpy':'1.22.4','python':'3.10',
      'box2d_install_commands':['box2d==2.3.2','box2d-py','box2d-kengz'],
      'last_saved_box2d_distribution':'box2d-kengz 2.3.3'}}

def replay(actions,seed=2023,render_each_step=False,capture_first=False):
    env=make_env();official_fix(env,seed);rows=[];frames=[]
    for ep,acts in enumerate(actions):
        state=env.reset();states=[];after=[];rewards=[];done_at=None
        if render_each_step:env.render(mode='rgb_array')
        for j,a in enumerate(acts):
            states.append(np.asarray(state).copy())
            state,r,done,info=env.step(int(a));after.append(np.asarray(state).copy());rewards.append(float(r))
            if render_each_step:
                im=env.render(mode='rgb_array')
                if capture_first and ep==0:frames.append(im.copy())
            if done:done_at=j+1;break
        rows.append({'length':len(acts),'executed':len(rewards),'done_at':done_at,'matches_end':done_at==len(acts),
         'return':sum(rewards),'final_reward':rewards[-1] if rewards else None,
         'states':np.asarray(states).tolist(),'after':np.asarray(after).tolist(),'rewards':rewards})
    env.close();return rows,frames

def saved_replay_check(saved):
    a,_=replay(saved['actions']);b,_=replay(saved['actions'],render_each_step=True)
    def short(rows):return [{k:v for k,v in r.items() if k not in ('states','after','rewards')} for r in rows]
    return {'original_actions':short(a),'original_actions_with_render_each_step':short(b),
     'mean_without_render':float(np.mean([r['return'] for r in a])),
     'mean_with_render':float(np.mean([r['return'] for r in b])),'saved_original_mean':saved['saved_exact_test_mean'],
     'local_runtime':{'python':sys.version.split()[0],'torch':torch.__version__,'numpy':np.__version__,
                      'gym':gym.__version__,'Box2D':Box2D.__version__}}

def train_mode(mode,config,outdir):
    assert mode in ('immediate','return','baseline')
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(config['model_seed'])
    policy=make_policy(config['middle_layer'])
    optimizer=optim.SGD(policy.parameters(),lr=config['actor_lr'])
    torch.manual_seed(config['model_seed']+500)
    critic=Value() if mode=='baseline' else None
    critic_opt=optim.Adam(critic.parameters(),lr=config['critic_lr']) if critic is not None else None
    env=make_env();official_fix(env,config['environment_seed'])
    torch.manual_seed(config['action_seed'])
    trace=[];first={};started=time.monotonic()
    for batch in range(config['batches']):
        trajectories=collect(env,policy,config['episodes_per_batch'])
        logs=torch.stack([p for t in trajectories for p in t['logs']])
        raw_rewards=np.concatenate([t['rewards'] for t in trajectories])
        returns=np.concatenate([discounted(t['rewards'],config['gamma']) for t in trajectories])
        states=torch.tensor(np.concatenate([t['states'] for t in trajectories]),dtype=torch.float32)
        values=critic(states) if critic is not None else None
        if mode=='immediate':raw_weight=raw_rewards
        elif mode=='return':raw_weight=returns
        else:raw_weight=returns-values.detach().numpy()
        normalized=(raw_weight-np.mean(raw_weight))/(np.std(raw_weight)+1e-9)
        # Preserve the source sum and float64 NumPy weights.
        actor_loss=-(logs*torch.from_numpy(normalized)).sum()
        optimizer.zero_grad()
        if critic is not None:critic_opt.zero_grad()
        actor_loss.backward()
        actor_grads={n:None if p.grad is None else p.grad.detach().clone() for n,p in policy.named_parameters()}
        critic_empty=critic is None or all(p.grad is None for p in critic.parameters())
        if critic is not None:
            critic_loss=F.mse_loss(values,torch.tensor(returns,dtype=torch.float32))
            critic_loss.backward()
            same_actor=all((g is None and dict(policy.named_parameters())[n].grad is None) or
                (g is not None and torch.equal(g,dict(policy.named_parameters())[n].grad)) for n,g in actor_grads.items())
        else:critic_loss=None;same_actor=True
        optimizer.step()
        if critic is not None:critic_opt.step()
        episode_returns=[sum(t['rewards']) for t in trajectories]
        row={'batch':batch+1,'steps':len(logs),'mean_return':float(np.mean(episode_returns)),
             'mean_final_reward':float(np.mean([t['rewards'][-1] for t in trajectories])),
             'landed':sum(t['rewards'][-1]==100 for t in trajectories),
             'truncated':sum(t['truncated'] for t in trajectories),'actor_loss':float(actor_loss.detach()),
             'weight_mean':float(np.mean(raw_weight)),'weight_std_population':float(np.std(raw_weight)),
             'actor_gradient_norm':float(sum(float(g.square().sum()) for g in actor_grads.values() if g is not None)**.5),
             'critic_mse':None if critic_loss is None else float(critic_loss.detach())}
        trace.append(row)
        if batch==0:
            first={'trajectories':[serial_trajectory(t) for t in trajectories],
                   'reward_first10':raw_rewards[:10].tolist(),'return_first10':returns[:10].tolist(),
                   'value_first10':None if values is None else values.detach()[:10].tolist(),
                   'raw_weight_first10':raw_weight[:10].tolist(),'normalized_weight_first10':normalized[:10].tolist(),
                   'gradient_norms':{n:None if g is None else float(g.norm()) for n,g in actor_grads.items()},
                   'critic_grad_empty_after_actor':critic_empty,'actor_grads_unchanged_after_critic':same_actor}
        if (batch+1)%10==0:print(json.dumps({'mode':mode,**row}),flush=True)
    env.close();policy.eval()
    # A fresh world for both evaluation and replay, with the same seed-once protocol.
    test_env=make_env();official_fix(test_env,config['evaluation_seed'])
    torch.manual_seed(config['evaluation_seed'])
    tested=collect(test_env,policy,5,with_grad=False);test_env.close()
    actions=[t['actions'] for t in tested]
    replayed,_=replay(actions,seed=config['evaluation_seed'])
    comparisons=[]
    for a,b in zip(tested,replayed):
        comparisons.append({'matches_end':b['matches_end'],
                            'state_max_abs':float(np.max(np.abs(np.asarray(a['states'])-np.asarray(b['states'])))),
                            'after_max_abs':float(np.max(np.abs(np.asarray(a['after'])-np.asarray(b['after'])))),
                            'reward_max_abs':float(np.max(np.abs(np.asarray(a['rewards'])-np.asarray(b['rewards']))))})
    payload=np.empty(5,dtype=object)
    for i,a in enumerate(actions):payload[i]=np.asarray(a,dtype=np.int64)
    np.save(outdir/'Action_List.npy',payload)
    torch.save({'policy':policy.state_dict(),'critic':None if critic is None else critic.state_dict(),
                'configuration':config,'mode':mode},outdir/'checkpoint.pt')
    result={'mode':mode,'configuration':config,'elapsed_seconds':time.monotonic()-started,'trace':trace,'first_batch':first,
            'training_episodes':config['batches']*config['episodes_per_batch'],'training_steps':sum(x['steps'] for x in trace),
            'test_trajectories':[serial_trajectory(t) for t in tested],
            'test_returns':[sum(t['rewards']) for t in tested],'test_lengths':[len(t['actions']) for t in tested],
            'test_mean':float(np.mean([sum(t['rewards']) for t in tested])),
            'test_landed':sum(t['rewards'][-1]==100 for t in tested),
            'replay':comparisons,'action_file':(outdir/'Action_List.npy').as_posix()}
    write_json(outdir/'results.json',result)
    return result

def pretraining_objective(config):
    p=float(config['answer_probability']);ref=float(config['reference_probability'])
    beta=float(config['kl_beta']);mix=float(config['ptx_weight'])
    q=float(config['pretrain_probability_a']);reward=float(config['reward_a'])
    def terms(z):
        pa=torch.sigmoid(z);pb=1-pa
        expected=reward*pa
        kl=pa*torch.log(pa/ref)+pb*torch.log(pb/(1-ref))
        ll=q*torch.log(pa)+(1-q)*torch.log(pb)
        return expected,kl,ll
    rows=[]
    for weight in sorted(set([0.,0.5,1.,mix])):
        z=torch.tensor(np.log(p/(1-p)),dtype=torch.float64,requires_grad=True)
        expected,kl,ll=terms(z)
        pieces=[expected,-beta*kl,weight*ll]
        gradients=[float(torch.autograd.grad(x,z,retain_graph=True)[0]) for x in pieces]
        objective=sum(pieces);joint=float(torch.autograd.grad(objective,z)[0])
        z2=torch.tensor(np.log(p/(1-p)),dtype=torch.float64,requires_grad=True)
        e2,k2,l2=terms(z2)
        (e2-beta*k2).backward(retain_graph=True);(weight*l2).backward()
        accumulated=float(z2.grad)
        rows.append({'pretraining_weight':weight,'expected_reward':float(expected.detach()),'kl':float(kl.detach()),
                     'pretraining_log_likelihood':float(ll.detach()),'objective':float(objective.detach()),
                     'reward_gradient':gradients[0],'kl_penalty_gradient':gradients[1],'pretrain_gradient':gradients[2],
                     'joint_gradient':joint,'accumulated_gradient':accumulated,
                     'one_step_p_a':float(torch.sigmoid(torch.tensor(np.log(p/(1-p))+.1*joint)))})
    benchmarks={'SQuADv2 zero-shot F1':{'GPT':64.30,'PPO':43.68,'PPO-ptx':59.85},
                'SQuADv2 few-shot F1':{'GPT':69.75,'PPO':51.95,'PPO-ptx':69.93},
                'DROP few-shot F1':{'GPT':35.27,'PPO':27.78,'PPO-ptx':33.34},
                'HellaSwag few-shot accuracy':{'GPT':.791,'PPO':.759,'PPO-ptx':.820}}
    return {'kind':'exact two-output one-logit illustration; not an LLM run',
            'configuration':{k:config[k] for k in ['answer_probability','reference_probability','kl_beta','ptx_weight','pretrain_probability_a','reward_a']},
            'rows':rows,'benchmarks_175B_source_table14_page56':benchmarks,
            'instructgpt_training_source':{'rl_batch':512,'minibatch':64,'pretraining_ratio':8,
                'pretraining_examples_per_rl_batch':4096,'pretraining_examples_per_minibatch':512,
                'pretraining_coefficient':27.8,'kl_coefficient':.02,'clip_ratio':.2,
                'rl_episodes':256000,'pretraining_source':'GPT-3 pretraining distribution',
                'approx_training_time_factor_reported_appendix_E11':2}}

def run_all(config,outdir):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    saved=source_saved_results()
    result={'configuration':config,'versions':{'gym':gym.__version__,'Box2D':Box2D.__version__,
             'torch':torch.__version__,'numpy':np.__version__,'python':sys.version.split()[0]},
             'architecture':architecture_check(config),'source_saved':saved,
             'saved_replay':saved_replay_check(saved),'pretraining':pretraining_objective(config),'training':{}}
    write_json(outdir/'mechanics.json',{k:v for k,v in result.items() if k!='training'})
    for mode in ['immediate','return','baseline']:
        result['training'][mode]=train_mode(mode,config,outdir/mode)
        write_json(outdir/'results.json',result)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='experiments/output/ml2023-hw12/default')
    ap.add_argument('--batches',type=int,default=100);ap.add_argument('--middle-layer',action='store_true')
    args=ap.parse_args();cfg=dict(DEFAULT,batches=args.batches,middle_layer=args.middle_layer)
    result=run_all(cfg,args.output)
    print(json.dumps({'output':args.output,'test_means':{k:v['test_mean'] for k,v in result['training'].items()}},ensure_ascii=False))
