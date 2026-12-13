import sys,subprocess
import torch
from torch.distributions import Categorical
from agent_dir.agent import Agent
from core import ROOT,Policy
from envs import pg_preprocess
class Agent_PG(Agent):
    def __init__(self,env,args):
        super().__init__(env)
        self.args=args
        self.model=Policy()
        if getattr(args,"test_pg",False):
            data=torch.load(args.pg_model,map_location="cpu",weights_only=True)
            self.model.load_state_dict(data["state_dict"])
        self.model.eval()
        torch.manual_seed(11037)
        self.previous=None
    def init_game_setting(self):
        self.previous=None
    def train(self):
        self.env.close()
        subprocess.run([sys.executable,str(ROOT/"train.py"),"pg","--label","pg-reinforce","--episodes",str(self.args.episodes),"--lr","0.0001"],check=True)
    @torch.no_grad()
    def make_action(self,observation,test=True):
        frame=pg_preprocess(observation)
        delta=frame if self.previous is None else frame-self.previous
        self.previous=frame
        return int(Categorical(logits=self.model(torch.from_numpy(delta[None]))).sample().item())
