"""Current-runtime adapter used by the unchanged 2017 main.py and test.py."""
import numpy as np
import gymnasium as gym
from envs import make_pong,make_breakout
class Environment:
    def __init__(self,env_name,args,atari_wrapper=False,test=False):
        self.dqn=bool(atari_wrapper)
        self.env=make_breakout(training=not test) if self.dqn else make_pong()
        self.action_space=self.env.action_space
        self.observation_space=gym.spaces.Box(0.,1.,(84,84,4),np.float32) if self.dqn else self.env.observation_space
        self.next_seed=None
    def seed(self,seed):
        self.next_seed=int(seed)
    def convert(self,obs):
        return np.moveaxis(obs,0,-1).astype(np.float32)/255.0 if self.dqn else obs
    def reset(self):
        obs,info=self.env.reset(seed=self.next_seed)
        self.next_seed=None
        return self.convert(obs)
    def step(self,action):
        if not self.action_space.contains(action):
            raise ValueError("action outside the environment action space")
        obs,reward,terminated,truncated,info=self.env.step(action)
        return self.convert(obs),reward,bool(terminated or truncated),info
    def get_random_action(self):
        return self.action_space.sample()
    def get_action_space(self):
        return self.action_space
    def get_observation_space(self):
        return self.observation_space
    def close(self):
        self.env.close()
