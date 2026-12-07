import sys,subprocess
import numpy as np
import torch
from agent_dir.agent import Agent
from core import ROOT,QNet
class Agent_DQN(Agent):
    def __init__(self,env,args):
        super().__init__(env)
        self.args=args
        data=torch.load(args.dqn_model,map_location="cpu",weights_only=True) if getattr(args,"test_dqn",False) else None
        self.model=QNet(dueling=data["config"].get("dueling",False) if data else False)
        if data:
            self.model.load_state_dict(data["state_dict"])
        self.model.eval()
        self.rng=np.random.default_rng(11037)
    def init_game_setting(self):
        pass
    def train(self):
        self.env.close()
        subprocess.run([sys.executable,str(ROOT/"train.py"),"dqn","--label","dqn-lr-3e-4","--steps",str(self.args.steps),"--lr","0.0003"],check=True)
    @torch.no_grad()
    def make_action(self,observation,test=True):
        if self.rng.random()<0.01:
            return int(self.rng.integers(self.env.action_space.n))
        image=np.rint(np.moveaxis(observation,-1,0)*255).astype(np.uint8)
        return int(self.model(torch.from_numpy(image[None])).argmax(1).item())
