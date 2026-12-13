"""Read the original wrapper behavior using a controlled life counter and one Q update."""
from pathlib import Path
import json,types
import numpy as np
import torch
from torch import nn
import dqn
BASE=Path(__file__).resolve().parent

def life_trace():
    class LifeSource:
        def __init__(self):
            self.action_space=dqn.gym.spaces.Discrete(4)
            self.observation_space=dqn.gym.spaces.Box(0,255,(2,2,3),np.uint8)
            self.spec=types.SimpleNamespace(id='ControlledNoFrameskip-v0')
            self.ale=self;self.n=3;self.resets=0;self.calls=[];self.i=0
        @property
        def unwrapped(self):return self
        def lives(self):return self.n
        def reset(self,**kwargs):
            self.resets+=1;self.n=3
            return np.zeros((2,2,3),np.uint8)
        def step(self,action):
            self.calls.append(int(action));self.i+=1
            self.n=2 if self.i<3 else 0
            return np.zeros((2,2,3),np.uint8),0.,self.n==0,{}
    core=LifeSource();wrapped=dqn.WRAPPERS.EpisodicLifeEnv(core)
    wrapped.reset()
    records=[{'operation':'initial reset','lives':core.n,'underlying_resets':core.resets}]
    _,_,done,_=wrapped.step(2)
    records.append({'operation':'lose one life','lives':core.n,'returned_done':done,
                    'real_done':wrapped.was_real_done,'underlying_resets':core.resets})
    wrapped.reset()
    records.append({'operation':'reset after life loss','lives':core.n,
                    'underlying_resets':core.resets,'last_underlying_action':core.calls[-1]})
    _,_,done,_=wrapped.step(3)
    records.append({'operation':'real game over','lives':core.n,'returned_done':done,
                    'real_done':wrapped.was_real_done,'underlying_resets':core.resets})
    wrapped.reset()
    records.append({'operation':'reset after game over','lives':core.n,
                    'underlying_resets':core.resets})
    return records

def numerical_update():
    q=torch.tensor(2.,dtype=torch.float64,requires_grad=True)
    target_scalar=torch.tensor(7.3,dtype=torch.float64)
    loss=(q-target_scalar).square();loss.backward()
    scalar={'prediction':2.,'target':7.3,'squared_error':float(loss.detach()),
            'gradient':float(q.grad),'learning_rate':.1,
            'prediction_after':float(q.detach()-.1*q.grad)}
    torch.manual_seed(17)
    online=dqn.QNetwork();target=dqn.QNetwork()
    target.load_state_dict(online.state_dict())
    for p in target.parameters():p.requires_grad_(False)
    original={k:v.clone() for k,v in online.state_dict().items()}
    x=torch.rand(2,4,84,84)
    batch=(x,torch.tensor([0,2]),torch.tensor([1.,-1.]),x*.5,torch.tensor([False,True]))
    optimizer=torch.optim.Adam(online.parameters(),lr=1.5e-4)
    metrics=dqn.update_q(online,target,optimizer,batch,gamma=.9)
    gap=max(float((a-b).abs().max()) for a,b in zip(online.state_dict().values(),target.state_dict().values()))
    target_unchanged=all(torch.equal(original[k],target.state_dict()[k]) for k in original)
    target.load_state_dict(online.state_dict())
    synchronized=max(float((a-b).abs().max()) for a,b in zip(online.state_dict().values(),target.state_dict().values()))
    result={'scalar':scalar,'actual_q_update':dict(metrics,
             parameters=sum(p.numel() for p in online.parameters()),
             online_target_gap_after_step=gap,target_unchanged_during_step=target_unchanged,
             gap_after_copy=synchronized,target_gradients_absent=all(p.grad is None for p in target.parameters()))}
    return result

def run():
    result={'life_trace':life_trace(),'update':numerical_update()}
    dqn.save_json(BASE/'outputs/protocol.json',result)
    return result

if __name__=='__main__':
    print(json.dumps(run(),ensure_ascii=False,indent=2))
