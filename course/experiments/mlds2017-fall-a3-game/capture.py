from pathlib import Path
import json,numpy as np,torch
from PIL import Image
from core import ROOT,OUT,seed_all
from envs import make_pong,make_breakout,pg_preprocess,wrapper_chain
DATA=ROOT/'data';DATA.mkdir(exist_ok=True)
seed_all(20171216)
rng=np.random.default_rng(20171216)
env=make_pong();obs,info=env.reset(seed=20171216)
states=[];actions=[];rewards=[];previous=None;rgb_frames=[]
while True:
    frame=pg_preprocess(obs)
    delta=frame if previous is None else frame-previous
    previous=frame
    if len(states) in (50,51,52):rgb_frames.append(obs.copy())
    action=int(rng.integers(env.action_space.n))
    states.append(delta);actions.append(action)
    obs,r,terminated,truncated,info=env.step(action);rewards.append(r)
    if terminated or truncated:break
env.close()
np.savez_compressed(DATA/'pong-episode.npz',states=np.stack(states),actions=actions,rewards=rewards,rgb_frames=np.stack(rgb_frames))
env=make_breakout();obs,info=env.reset(seed=20171216);rows=[]
for step in range(160):
    action=int(rng.integers(4))
    nxt,r,t,u,info=env.step(action)
    rows.append((obs,action,r,nxt,t,info['raw_reward']))
    obs=nxt
    if t or u:obs,info=env.reset()
s,a,r,ns,d,raw=zip(*rows)
np.savez_compressed(DATA/'breakout-transitions.npz',states=np.stack(s),actions=a,rewards=r,next_states=np.stack(ns),terminals=d,raw_rewards=raw)
env.close()
env=make_breakout(training=False,episode_life=False);obs,info=env.reset(seed=20171216);total=0.;event=None
for step in range(12000):
    rgb=env.last_rgb
    mask=np.all(rgb==[200,72,72],axis=2)
    ball=np.where(mask[93:188,8:152]);paddle=np.where(mask[188:195,8:152])
    bx=float(ball[1].mean()+8) if len(ball[1]) else None
    px=float(paddle[1].mean()+8) if len(paddle[1]) else 80.
    action=1 if bx is None else (2 if bx>px+2 else (3 if bx<px-2 else 0))
    before=rgb.copy()
    obs,r,t,u,info=env.step(action);total+=r
    if r>1:
        Image.fromarray(before).save(DATA/'raw-reward-before.png')
        Image.fromarray(env.last_rgb).save(DATA/'raw-reward-after.png')
        event={'step':step+1,'raw_reward':r,'clipped_reward':float(np.sign(r)),
               'cumulative_raw_reward':total,'action':action,'controller':'handwritten pixel tracker; no trained weights',
               'seed':20171216}
        break
    if t or u:obs,info=env.reset()
env.close()
record={'pong_episode':{'steps':len(rewards),'raw_score':float(sum(rewards))},
        'breakout_transitions':len(rows),'reward_event':event}
(OUT/'captured-observations.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(record,ensure_ascii=False),flush=True)
