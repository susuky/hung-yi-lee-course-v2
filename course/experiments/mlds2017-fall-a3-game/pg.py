"""Pong REINFORCE for the A3 follow-along package.
python pg.py --evaluate            # 30 games using the supplied 128-game checkpoint
python pg.py --train-games 128     # train a new policy; slide's first-frame rule is default
"""
from pathlib import Path
import argparse,contextlib,importlib.util,io,json,sys,time,types
import numpy as np
import torch
from torch import nn
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import dqn
gym=dqn.gym
BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs/pg'
FIG=BASE/'figures'
OUT.mkdir(parents=True,exist_ok=True)
FIG.mkdir(parents=True,exist_ok=True)
SEED=20180601
ACTION_IDS=(2,3)

def make_env():
    return gym.make('ALE/Pong-v5',frameskip=(2,5),repeat_action_probability=.25,
                    full_action_space=False,render_mode='rgb_array')

def starter_preprocess(obs):
    """The 2017 helper's gray->uint8->bilinear resize->float32 sequence."""
    gray=(.2126*obs[:,:,0]+.7152*obs[:,:,1]+.0722*obs[:,:,2]).astype(np.uint8)
    return np.asarray(Image.fromarray(gray).resize((80,80),Image.Resampling.BILINEAR),
                      dtype=np.float32)[:,:,None]

def preprocess(obs):
    """Preprocessing used by the supplied checkpoint, also available for new training."""
    gray=obs.astype(np.float32)@np.array([.2126,.7152,.0722],np.float32)
    small=gray[35:195,:].reshape(80,2,80,2).mean(axis=(1,3))
    return (small/255.).reshape(-1)

def returns(rewards,gamma=.99,reset_at_point=True):
    values=np.empty(len(rewards),dtype=np.float64);running=0.
    for i in range(len(rewards)-1,-1,-1):
        if reset_at_point and rewards[i]!=0:
            running=0.
        running=float(rewards[i])+gamma*running
        values[i]=running
    return values

def normalize(values):
    values=np.asarray(values,dtype=np.float64)
    std=values.std()
    return (values-values.mean())/std if std>0 else np.zeros_like(values)

class CourseEnvironment:
    def __init__(self):
        self.env=make_env();self.next_seed=None;self.episodes=[];self.steps=0
        self.events=[];self.seen_rewards=set();self.observation=None
    def seed(self,seed):
        self.next_seed=int(seed)
    def reset(self):
        observation,info=self.env.reset(seed=self.next_seed);self.next_seed=None
        self.score=0.;self.episode_steps=0;self.observation=observation
        return observation
    def step(self,action):
        before=self.observation
        state,reward,terminated,truncated,info=self.env.step(int(action))
        self.observation=state;self.steps+=1;self.episode_steps+=1;self.score+=float(reward)
        if reward and reward not in self.seen_rewards:
            label='positive' if reward>0 else 'negative'
            event={'reward':float(reward),'step':self.episode_steps,'total_step':self.steps,
                   'game':len(self.episodes)+1,'action':int(action)}
            for key,frame in [('before',before),('after',state)]:
                path=OUT/f'{label}-{key}.png';Image.fromarray(frame).save(path)
                event[key]=path.relative_to(BASE).as_posix()
            self.events.append(event);self.seen_rewards.add(reward)
        if terminated or truncated:
            self.episodes.append({'score':self.score,'steps':self.episode_steps,
                                  'terminated':bool(terminated),'truncated':bool(truncated)})
        return state,float(reward),bool(terminated or truncated),info
    def close(self):
        self.env.close()

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.network=nn.Sequential(nn.Linear(6400,256),nn.ReLU(),nn.Linear(256,2))
    def forward(self,x):
        return self.network(x)

class Agent_PG:
    def __init__(self,env,args):
        self.env=env;self.args=args;self.model=Policy()
        self.previous=None;self.initializations=0;self.curve=[]
        self.first_frame=getattr(args,'first_frame','current')
        self.generator=torch.Generator().manual_seed(11037 if args.test_pg else SEED+1)
        if args.test_pg:
            data=torch.load(args.model,map_location='cpu',weights_only=True)
            self.model.load_state_dict(data['state_dict'])
            # Supplied 2018 checkpoint was trained with zero on the first observation.
            self.first_frame=data.get('first_frame','zero')
            self.model.eval()
    def init_game_setting(self):
        self.previous=None;self.initializations+=1
    def make_action(self,state,test=True):
        current=preprocess(state)
        if self.previous is None:
            delta=current if self.first_frame=='current' else np.zeros_like(current)
        else:
            delta=current-self.previous
        self.previous=current
        with torch.no_grad():
            probabilities=self.model(torch.from_numpy(delta)[None]).softmax(-1)[0]
            index=int(torch.multinomial(probabilities,1,generator=self.generator))
        self.last_input=delta;self.last_index=index
        return int(ACTION_IDS[index])
    def train(self):
        optimizer=torch.optim.RMSprop(self.model.parameters(),lr=1e-4,alpha=.99)
        self.env.seed(SEED);started=time.perf_counter();total_steps=0
        for episode in range(self.args.episodes):
            state=self.env.reset();self.init_game_setting()
            states=[];actions=[];rewards=[];done=False
            while not done:
                action=self.make_action(state,test=False)
                states.append(self.last_input.copy());actions.append(self.last_index)
                state,reward,done,info=self.env.step(action);rewards.append(reward)
            weights=normalize(returns(rewards,.99)).astype(np.float32)
            optimizer.zero_grad(set_to_none=True);loss_total=0.
            for start in range(0,len(states),256):
                x=torch.from_numpy(np.stack(states[start:start+256]))
                a=torch.tensor(actions[start:start+256],dtype=torch.long)
                logp=self.model(x).log_softmax(-1).gather(1,a[:,None]).squeeze(1)
                loss=-(logp*torch.from_numpy(weights[start:start+256])).sum()
                loss.backward();loss_total+=float(loss.detach())
            grad_norm=float(torch.sqrt(sum(p.grad.square().sum() for p in self.model.parameters())))
            optimizer.step();total_steps+=len(rewards)
            self.curve.append({'episode':episode+1,'environment_steps':total_steps,
                               'episode_steps':len(rewards),'score':float(sum(rewards)),
                               'loss_sum':loss_total,'gradient_norm':grad_norm})
        path=OUT/f'policy-new-{self.args.episodes}-games.pt'
        torch.save({'state_dict':self.model.state_dict(),'first_frame':self.first_frame,
                    'input_features':6400,'hidden_units':256,'action_ids':list(ACTION_IDS),
                    'gamma':.99},path)
        result={'first_frame':self.first_frame,'training_seed':SEED,
                'first_frame_rule_source':'2017 slide 6: sbar_0=s_0',
                'episodes':self.curve,'environment_steps':total_steps,
                'updates':len(self.curve),'seconds':time.perf_counter()-started,
                'checkpoint':path.relative_to(BASE).as_posix()}
        dqn.save_json(OUT/f'train-{self.args.episodes}-games.json',result)
        return result

def original_test():
    previous=sys.modules.get('environment')
    try:
        sys.modules['environment']=dqn.STARTER_ENV
        spec=importlib.util.spec_from_file_location('a3_pong_test',BASE/'original/test.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    finally:
        if previous is None:sys.modules.pop('environment',None)
        else:sys.modules['environment']=previous
    return module

def evaluate():
    env=CourseEnvironment()
    args=types.SimpleNamespace(test_pg=True,model=str(BASE/'pretrained/pong-128-games.pt'))
    agent=Agent_PG(env,args)
    module=original_test();capture=io.StringIO();started=time.perf_counter()
    with contextlib.redirect_stdout(capture):
        module.test(agent,env,total_episodes=30)
    scores=[r['score'] for r in env.episodes]
    result={'official_function':'original/test.py::test','seed':module.seed,
            'policy_sampling_seed':11037,'first_frame':agent.first_frame,
            'preprocessing':'crop35:195, weighted gray,2x2 mean,/255,frame difference',
            'games':len(scores),'scores':scores,'mean':float(np.mean(scores)),
            'minimum':min(scores),'maximum':max(scores),'episodes':env.episodes,
            'environment_steps':env.steps,'initialization_calls':agent.initializations,
            'seconds':time.perf_counter()-started,'stdout':capture.getvalue(),
            'events':env.events,'course_page_threshold':7,'public_pdf_threshold':1}
    env.close();dqn.save_json(OUT/'evaluation-2017.json',result)
    print(capture.getvalue(),end='')
    return result

def numeric_examples():
    r=np.array([0.,0.,1.,0.,0.,-1.])
    point=returns(r,.9);whole=returns(r,.9,False);weights=normalize(point)
    updates=[]
    for weight in [1.,-1.]:
        logits=torch.zeros(2,dtype=torch.float64,requires_grad=True)
        loss=-weight*logits.log_softmax(0)[0];loss.backward()
        after=logits.detach()-.1*logits.grad
        updates.append({'weight':weight,'gradient':logits.grad.tolist(),
                        'probabilities_after':after.softmax(0).tolist()})
    # Three identical decisions make sum loss three times mean loss.
    scaling=[]
    for reduction in ['sum','mean']:
        logits=torch.zeros(2,dtype=torch.float64,requires_grad=True)
        rows=-logits.log_softmax(0)[0].repeat(3)
        loss=rows.sum() if reduction=='sum' else rows.mean()
        loss.backward();scaling.append({'reduction':reduction,'gradient':logits.grad.tolist()})
    result={'rewards':r.tolist(),'gamma':.9,'point_returns':point.tolist(),
            'whole_game_returns':whole.tolist(),'mean':float(point.mean()),
            'population_std':float(point.std()),'normalized':weights.tolist(),
            'positive_negative_update':updates,'sum_vs_mean':scaling,
            'constant_returns_normalized':normalize([1.,1.,1.]).tolist()}
    dqn.save_json(OUT/'numeric.json',result)
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    x=np.arange(1,7)
    axes[0].plot(x,point,'o-',label='Reset at point')
    axes[0].plot(x,whole,'s--',label='Continue across points')
    axes[0].set(xlabel='Decision',ylabel='Discounted return',title='Which later reward reaches this action?')
    axes[0].legend(fontsize=8)
    axes[1].bar(x,weights,color=['#337d74']*3+['#bd6145']*3)
    axes[1].set(xlabel='Decision',ylabel='Normalized return',title='Positive and negative policy weights')
    axes[2].bar(['Before','Weight +1','Weight -1'],
                [.5,updates[0]['probabilities_after'][0],updates[1]['probabilities_after'][0]],
                color=['#81909b','#337d74','#bd6145'])
    axes[2].set(ylabel='Chosen action probability',ylim=(.44,.56),title='One update: learning rate 0.1')
    for ax in axes:ax.grid(axis='y',alpha=.2)
    fig.savefig(FIG/'03-policy-returns-and-update.png',dpi=150);plt.close(fig)
    return result

def probe():
    env=make_env();obs,_=env.reset(seed=SEED)
    for i in range(201):
        before=obs;obs,*_=env.step(ACTION_IDS[i%2])
    old=starter_preprocess(obs)[:,:,0]
    current=preprocess(obs).reshape(80,80)
    delta=current-preprocess(before).reshape(80,80)
    fig,axes=plt.subplots(1,5,figsize=(13,4.4),layout='constrained')
    for ax,im,title,cmap in zip(axes,[obs,old,current,delta,np.zeros_like(current)],
        ['Raw RGB','2017 helper: gray + resize','Checkpoint: crop + average','Current - previous','Alternative first frame: zero'],
        [None,'gray','gray','coolwarm','gray']):
        ax.imshow(im,cmap=cmap,interpolation='nearest');ax.set_title(title,fontsize=9);ax.axis('off')
    fig.savefig(FIG/'04-pong-inputs.png',dpi=150);plt.close(fig)
    out={'raw_shape':list(obs.shape),'starter_shape':[80,80,1],'starter_min':float(old.min()),
         'starter_max':float(old.max()),'checkpoint_shape':[6400],
         'checkpoint_min':float(current.min()),'checkpoint_max':float(current.max()),
         'difference_min':float(delta.min()),'difference_max':float(delta.max()),
         'slide_first_frame':'current preprocessed frame','checkpoint_first_frame':'zero',
         'action_meanings':env.unwrapped.get_action_meanings()}
    np.savez_compressed(OUT/'inputs.npz',raw=obs,previous=before,starter=old,
                        custom=current,difference=delta)
    env.close();dqn.save_json(OUT/'inputs.json',out);return out

def plot_saved(result=None):
    if result is None:result=json.loads((OUT/'evaluation-2017.json').read_text())
    saved=json.loads((BASE/'pretrained/pong-128-games-results.json').read_text())
    rows=saved['training']['episodes']
    x=np.asarray([r['environment_steps'] for r in rows])
    y=np.asarray([r['score'] for r in rows])
    fig,axes=plt.subplots(2,1,figsize=(10,7.5),layout='constrained')
    axes[0].plot(x,y,color='#b1b8bf',alpha=.55,label='One game')
    axes[0].plot(x[29:],np.convolve(y,np.ones(30)/30,'valid'),color='#287c73',label='Last 30 games')
    axes[0].set(xlabel='Agent decisions',ylabel='Pong game score',
                title='Reused 128-game training record: one policy update per complete game')
    axes[0].legend()
    axes[1].bar(np.arange(1,31),result['scores'],color='#287c73')
    axes[1].axhline(result['mean'],color='#bc6548',linestyle='--',label=f"Mean {result['mean']:.3f}")
    axes[1].set(xlabel='Original 2017 test episode',ylabel='Pong game score',
                title='30 fresh evaluation games using the saved weights')
    axes[1].legend()
    for ax in axes:ax.grid(alpha=.15)
    fig.savefig(FIG/'05-pong-training-and-evaluation.png',dpi=150);plt.close(fig)
    if result['events']:
        fig,axes=plt.subplots(len(result['events']),2,figsize=(7,3.8*len(result['events'])),
                              squeeze=False,layout='constrained')
        for i,event in enumerate(result['events']):
            for j,key in enumerate(['before','after']):
                axes[i,j].imshow(Image.open(BASE/event[key]),interpolation='nearest')
                axes[i,j].set_title(f"Game {event['game']}, step {event['step']}: {key}, reward {event['reward']:+g}",fontsize=9)
                axes[i,j].axis('off')
        fig.savefig(FIG/'08-pong-point-events.png',dpi=150);plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--evaluate',action='store_true')
    parser.add_argument('--train-games',type=int,default=0)
    args=parser.parse_args()
    torch.set_num_threads(1)
    numeric_examples();probe()
    if args.train_games:
        torch.manual_seed(SEED);env=CourseEnvironment()
        agent=Agent_PG(env,types.SimpleNamespace(test_pg=False,episodes=args.train_games,first_frame='current'))
        result=agent.train();env.close();print(json.dumps(result,ensure_ascii=False))
    if args.evaluate:
        result=evaluate();plot_saved(result)
