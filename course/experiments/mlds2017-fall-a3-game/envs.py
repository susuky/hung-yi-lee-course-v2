"""Gymnasium port of the 2017 teaching environment's observable conventions."""
from collections import deque
import numpy as np
import cv2
import gymnasium as gym
import ale_py

gym.register_envs(ale_py)

class NoopReset(gym.Wrapper):
    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        for _ in range(int(self.unwrapped.np_random.integers(1, 31))):
            obs, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                obs, info = self.env.reset()
        return obs, info

class MaxAndSkip(gym.Wrapper):
    def step(self, action):
        frames, total = deque(maxlen=2), 0.0
        for _ in range(4):
            obs, reward, terminated, truncated, info = self.env.step(int(action))
            frames.append(obs)
            total += float(reward)
            if terminated or truncated:
                break
        # A terminal transition may have fewer than four emulator frames.
        obs = np.maximum(frames[0], frames[-1])
        return obs, total, terminated, truncated, info

class EpisodicLife(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.lives = 0
        self.was_real_done = True

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.was_real_done = bool(terminated or truncated)
        lives = self.unwrapped.ale.lives()
        life_lost = 0 < lives < self.lives
        self.lives = lives
        info = dict(info, real_game_over=self.was_real_done, life_lost=life_lost)
        return obs, reward, bool(terminated or life_lost), truncated, info

    def reset(self, *, seed=None, options=None):
        if self.was_real_done or seed is not None:
            obs, info = self.env.reset(seed=seed, options=options)
        else:
            obs, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                obs, info = self.env.reset()
        self.lives = self.unwrapped.ale.lives()
        return obs, info

class FireReset(gym.Wrapper):
    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        for action in (1, 2):
            obs, _, terminated, truncated, info = self.env.step(action)
            if terminated or truncated:
                obs, info = self.env.reset()
        return obs, info

class GrayStack(gym.Wrapper):
    def __init__(self, env, clip_reward):
        super().__init__(env)
        self.frames = deque(maxlen=4)
        self.clip_reward = clip_reward
        self.observation_space = gym.spaces.Box(0, 255, (4, 84, 84), np.uint8)

    @staticmethod
    def gray(obs):
        return cv2.resize(cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY), (84, 84),
                          interpolation=cv2.INTER_AREA)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.last_rgb = obs.copy()
        frame = self.gray(obs)
        self.frames.clear()
        self.frames.extend([frame] * 4)
        return np.stack(self.frames), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.last_rgb = obs.copy()
        self.frames.append(self.gray(obs))
        info = dict(info, raw_reward=float(reward))
        return np.stack(self.frames), float(np.sign(reward) if self.clip_reward else reward), terminated, truncated, info

def make_pong():
    # The published ALE variant table specifies these for Pong-v0.
    return gym.make("ALE/Pong-v5", frameskip=(2, 5), repeat_action_probability=0.25)

def make_breakout(*, training=True, episode_life=True):
    env = gym.make("ALE/Breakout-v5", frameskip=1, repeat_action_probability=0.0)
    env = NoopReset(env)
    env = MaxAndSkip(env)
    if episode_life:
        env = EpisodicLife(env)
    env = FireReset(env)
    return GrayStack(env, clip_reward=training)

def pg_preprocess(rgb):
    # Same luminance coefficients / full image as the original starter.
    gray = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.uint8)
    return cv2.resize(gray, (80, 80), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

def rally_returns(rewards, gamma=0.99):
    out = np.empty(len(rewards), dtype=np.float32)
    running = 0.0
    for i in reversed(range(len(rewards))):
        if rewards[i] != 0:
            running = 0.0
        running = float(rewards[i]) + gamma * running
        out[i] = running
    return out

def wrapper_chain(env):
    out=[]
    while isinstance(env, gym.Wrapper):
        out.append(type(env).__name__)
        env=env.env
    return out+[type(env).__name__]
