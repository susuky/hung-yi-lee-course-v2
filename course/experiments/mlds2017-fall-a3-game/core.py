from pathlib import Path
import random
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
OUT.mkdir(exist_ok=True)
torch.set_num_threads(1)

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return np.random.default_rng(seed)

class Policy(nn.Module):
    def __init__(self, actions=6):
        super().__init__()
        self.net=nn.Sequential(nn.Flatten(),nn.Linear(80*80,128),nn.ReLU(),nn.Linear(128,actions))
    def forward(self,x):
        return self.net(x)

class QNet(nn.Module):
    def __init__(self, actions=4, dueling=False):
        super().__init__()
        self.dueling=dueling
        self.conv=nn.Sequential(nn.Conv2d(4,8,8,4),nn.ReLU(),nn.Conv2d(8,16,4,2),nn.ReLU(),nn.Conv2d(16,32,3,1),nn.ReLU(),nn.Flatten())
        self.hidden=nn.Sequential(nn.Linear(32*7*7,128),nn.ReLU())
        self.advantage=nn.Linear(128,actions)
        if dueling:
            self.value=nn.Linear(128,1)
    def forward(self,x):
        z=self.hidden(self.conv(x.float()/255.0))
        a=self.advantage(z)
        return self.value(z)+a-a.mean(dim=-1,keepdim=True) if self.dueling else a

class Replay:
    def __init__(self, capacity=4096):
        self.capacity=capacity
        self.items=[]
        self.index=0
    def add(self,s,a,r,next_s,terminal):
        row=(s,int(a),float(r),next_s,bool(terminal))
        if len(self.items)<self.capacity:
            self.items.append(row)
        else:
            self.items[self.index]=row
        self.index=(self.index+1)%self.capacity
    def sample(self,batch,rng):
        rows=[self.items[i] for i in rng.choice(len(self.items),batch,replace=False)]
        s,a,r,ns,d=zip(*rows)
        return (torch.from_numpy(np.stack(s)),torch.tensor(a),torch.tensor(r,dtype=torch.float32),
                torch.from_numpy(np.stack(ns)),torch.tensor(d,dtype=torch.float32))

def td_target(reward,terminal,target_next,gamma=0.99,online_next=None):
    if online_next is None:
        value=target_next.max(dim=1).values
    else:
        value=target_next.gather(1,online_next.argmax(dim=1,keepdim=True)).squeeze(1)
    return reward+gamma*(1-terminal)*value

def dqn_update(model,target,optimizer,batch,gamma=0.99,double=False):
    s,a,r,ns,d=batch
    with torch.no_grad():
        y=td_target(r,d,target(ns),gamma,model(ns) if double else None)
    q=model(s).gather(1,a[:,None]).squeeze(1)
    loss=nn.functional.smooth_l1_loss(q,y)
    optimizer.zero_grad()
    loss.backward()
    grad=float(nn.utils.clip_grad_norm_(model.parameters(),10.0))
    optimizer.step()
    return {"loss":float(loss.detach()),"q_mean":float(q.detach().mean()),"target_mean":float(y.mean()),
            "td_abs_mean":float((q.detach()-y).abs().mean()),"grad_norm_before_clip":grad}
