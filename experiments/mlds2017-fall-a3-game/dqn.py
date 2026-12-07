"""ADLxMLDS 2017 A3: execute the original wrappers and train DQN/Double DQN.
Adapted from the repository's 2018 follow-along experiment; the two original
atari_wrapper.py files are identical. The 2017 Environment adds render/video args.

Run from the repository root:
  python dqn.py --steps 20000
The executed notebook calls the same public functions, in the same order.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import contextlib
import importlib.util
import importlib.metadata
import io
import json
import sys
import time
import types
import warnings

ROOT = Path(__file__).resolve().parent
DEPS = next((p / ".qa/hw4-dqn-deps" for p in ROOT.parents if (p / ".qa/hw4-dqn-deps").exists()), ROOT / "optional-deps")
if DEPS.exists():
    sys.path.insert(0, str(DEPS))

import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gymnasium as gym
import ale_py
gym.register_envs(ale_py)

OUT = ROOT / "outputs" / "dqn"
FIG = ROOT / "figures"
SOURCE = ROOT / "original"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)


def save_json(path, value):
    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, Path):
            return x.as_posix()
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert), encoding="utf-8")


class LegacyCore:
    """Only translates the Gym API; the 2017 preprocessing source is loaded unchanged."""

    def __init__(self, env_id):
        if env_id != "BreakoutNoFrameskip-v4":
            raise ValueError("This lesson's adapter is for BreakoutNoFrameskip-v4.")
        self.env = gym.make("ALE/Breakout-v5", frameskip=1, repeat_action_probability=0.0)
        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space
        self.spec = types.SimpleNamespace(id=env_id)
        self.ale = self.env.unwrapped.ale
        self.np_random = np.random.RandomState(0)
        self.pending_seed = None
        self.raw_steps = 0
        self.completed_games = []
        self.game_reward = 0.0
        self.terminated_count = 0
        self.truncated_count = 0
        self.last_raw = None
        self.last_info = {}
        self.trace_enabled = False
        self.trace = []

    @property
    def unwrapped(self):
        return self

    def get_action_meanings(self):
        return self.env.unwrapped.get_action_meanings()

    def seed(self, seed):
        self.pending_seed = int(seed)
        self.np_random = np.random.RandomState(seed)
        self.action_space.seed(seed)
        return [seed]

    def reset(self, **kwargs):
        obs, info = self.env.reset(seed=self.pending_seed)
        self.pending_seed = None
        self.game_reward = 0.0
        self.last_raw, self.last_info = obs.copy(), dict(info)
        return obs

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(int(action))
        self.raw_steps += 1
        self.game_reward += float(reward)
        self.terminated_count += int(terminated)
        self.truncated_count += int(truncated)
        if terminated or truncated:
            self.completed_games.append({
                "raw_steps": self.raw_steps, "reward": self.game_reward,
                "terminated": bool(terminated), "truncated": bool(truncated),
            })
        info = dict(info, raw_terminated=bool(terminated), raw_truncated=bool(truncated))
        self.last_raw, self.last_info = obs.copy(), info
        if self.trace_enabled:
            self.trace.append({"action": int(action), "reward": float(reward),
                               "frame": obs.copy(), "info": info})
        # The old starter has one 'done' bit. Both old endings map into it.
        return obs, float(reward), bool(terminated or truncated), info

    def close(self):
        self.env.close()


class LegacyWrapper:
    def __init__(self, env):
        self.env = env
        self.action_space = env.action_space
        self.observation_space = env.observation_space
        self.spec = env.spec

    @property
    def unwrapped(self):
        return self.env.unwrapped

    def seed(self, seed):
        return self.env.seed(seed)

    def reset(self, **kwargs):
        method = getattr(self, "_reset", None)
        return method(**kwargs) if method is not None else self.env.reset(**kwargs)

    def step(self, action):
        method = getattr(self, "_step", None)
        return method(action) if method is not None else self.env.step(action)

    def close(self):
        return self.env.close()


class LegacyObservationWrapper(LegacyWrapper):
    def reset(self, **kwargs):
        return self._observation(self.env.reset(**kwargs))

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self._observation(obs), reward, done, info


class LegacyRewardWrapper(LegacyWrapper):
    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return obs, self._reward(reward), done, info


def load_original_starter():
    legacy = types.ModuleType("gym")
    legacy.Wrapper = LegacyWrapper
    legacy.ObservationWrapper = LegacyObservationWrapper
    legacy.RewardWrapper = LegacyRewardWrapper
    legacy.spaces = gym.spaces
    legacy.make = LegacyCore

    def load_module(name, filename):
        spec = importlib.util.spec_from_file_location(name, SOURCE / filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    previous = {key: sys.modules.get(key) for key in ("gym", "atari_wrapper")}
    try:
        sys.modules["gym"] = legacy
        wrappers = load_module("a32017_original_wrappers", "atari_wrapper.py")
        sys.modules["atari_wrapper"] = wrappers
        environment = load_module("a32017_original_environment", "environment.py")
    finally:
        for key, value in previous.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
    return wrappers, environment


WRAPPERS, STARTER_ENV = load_original_starter()


def make_env(seed=2018, test=False):
    env = STARTER_ENV.Environment("BreakoutNoFrameskip-v4",
        types.SimpleNamespace(do_render=False,video_dir=None), atari_wrapper=True, test=test)
    env.seed(seed)
    return env


def close_env(env):
    env.env.close()


def to_chw(state):
    # The original Environment returns float32 [0,1], HWC. It has already divided by 255.
    return torch.from_numpy(np.asarray(state)).permute(2, 0, 1).contiguous().float()


def quantize(state):
    return np.rint(np.asarray(state) * 255.0).astype(np.uint8)


class QNetwork(nn.Module):
    def __init__(self, actions=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(4, 16, 8, stride=4), nn.ReLU(),
            nn.Conv2d(16, 32, 4, stride=2), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=1), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(32 * 7 * 7, 128),
                                  nn.ReLU(), nn.Linear(128, actions))

    def forward(self, x):
        return self.head(self.features(x))


class Replay:
    """Store state/next-state as uint8; convert once when sampling a minibatch."""
    def __init__(self, capacity=10000, seed=2018):
        self.capacity = capacity
        self.states = np.empty((capacity, 84, 84, 4), dtype=np.uint8)
        self.next_states = np.empty_like(self.states)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.dones = np.empty(capacity, dtype=np.bool_)
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, state, action, reward, next_state, done):
        i = self.position
        self.states[i], self.next_states[i] = quantize(state), quantize(next_state)
        self.actions[i], self.rewards[i], self.dones[i] = action, reward, done
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        def pixels(a):
            return torch.from_numpy(a[indices]).permute(0, 3, 1, 2).float().div_(255.0)
        return (
            pixels(self.states),
            torch.from_numpy(self.actions[indices]),
            torch.from_numpy(self.rewards[indices]),
            pixels(self.next_states),
            torch.from_numpy(self.dones[indices]),
        )


def update_q(online, target, optimizer, batch, gamma=0.99, double=False):
    states, actions, rewards, next_states, dones = batch
    predictions = online(states).gather(1, actions[:, None]).squeeze(1)
    with torch.no_grad():
        next_target_q = target(next_states)
        if double:
            choices = online(next_states).argmax(dim=1, keepdim=True)
            next_values = next_target_q.gather(1, choices).squeeze(1)
        else:
            next_values = next_target_q.max(dim=1).values
        targets = rewards + gamma * (~dones).float() * next_values
    loss = nn.functional.mse_loss(predictions, targets)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return {
        "loss": float(loss.detach()), "q_mean": float(predictions.detach().mean()),
        "target_mean": float(targets.mean()),
        "target_requires_grad": bool(targets.requires_grad),
    }


class Agent_DQN:
    """The four public method signatures follow the official assignment."""
    def __init__(self, env, args):
        self.env, self.args = env, args
        self.model = QNetwork(env.action_space.n)
        self.rng = np.random.default_rng(getattr(args, "seed", 2018))
        self.epsilon = 1.0
        self.test_epsilon = getattr(args, "test_epsilon", 0.025)
        if getattr(args, "test_dqn", False):
            data = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            self.model.load_state_dict(data["model"])
            self.model.eval()

    def init_game_setting(self):
        # Four frames are prepared by Environment.reset(); there is no recurrent state.
        pass

    def make_action(self, state, test=True):
        epsilon = self.test_epsilon if test else self.epsilon
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.env.action_space.n))
        with torch.no_grad():
            return int(self.model(to_chw(state)[None]).argmax(dim=1).item())

    def train(self):
        return train_agent(self, self.args)


DEFAULT = {
    "steps": 20000, "seed": 2018, "replay_capacity": 10000, "warmup": 256,
    "batch_size": 32, "update_every": 4, "target_every": 1000,
    "learning_rate": 1.5e-4, "gamma": 0.99, "epsilon_end": 0.025,
    "epsilon_decay_steps": 20000, "test_epsilon": 0.025, "test_dqn": False,
}


def train_agent(agent, args):
    torch.manual_seed(args.seed)
    # The caller constructed both routes under the same seed.
    online = agent.model
    target = QNetwork(agent.env.action_space.n)
    target.load_state_dict(online.state_dict())
    target.eval()
    for p in target.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.Adam(online.parameters(), lr=args.learning_rate)
    replay = Replay(args.replay_capacity, args.seed + 1)
    state = agent.env.reset()
    agent.init_game_setting()
    core = agent.env.env.unwrapped
    initial_frames = core.raw_steps
    rows, updates, copies = [], [], []
    segment_raw = segment_clipped = 0.0
    total_raw = total_clipped = 0.0
    steps_in_segment = 0
    started = time.perf_counter()

    for decision in range(1, args.steps + 1):
        agent.epsilon = 1.0 - min((decision - 1) / args.epsilon_decay_steps, 1.0) * (1.0 - args.epsilon_end)
        action = agent.make_action(state, test=False)
        before = core.game_reward
        next_state, reward, done, info = agent.env.step(action)
        # A decision never resets the ALE game; reset happens below, after accounting.
        raw_reward = core.game_reward - before
        replay.add(state, action, float(reward), next_state, bool(done))
        segment_raw += raw_reward
        segment_clipped += float(reward)
        total_raw += raw_reward
        total_clipped += float(reward)
        steps_in_segment += 1

        if replay.size >= args.warmup and decision % args.update_every == 0:
            metrics = update_q(online, target, optimizer, replay.sample(args.batch_size),
                               gamma=args.gamma, double=args.algorithm == "ddqn")
            updates.append(dict(decision=decision, **metrics))
        if decision % args.target_every == 0:
            target.load_state_dict(online.state_dict())
            copies.append(decision)

        state = next_state
        if done:
            rows.append({
                "segment": len(rows) + 1, "decision": decision,
                "steps": steps_in_segment, "raw_reward": segment_raw,
                "clipped_reward": segment_clipped, "epsilon": agent.epsilon,
                "real_terminated": bool(info["raw_terminated"]),
                "real_truncated": bool(info["raw_truncated"]),
            })
            state = agent.env.reset()
            agent.init_game_setting()
            segment_raw = segment_clipped = 0.0
            steps_in_segment = 0

        if decision % 2000 == 0:
            print(f"{args.algorithm}: decisions={decision}, segments={len(rows)}, updates={len(updates)}, raw_reward={total_raw:.1f}", flush=True)

    elapsed = time.perf_counter() - started
    checkpoint = OUT / f"{args.algorithm}-checkpoint.pt"
    torch.save({"model": online.state_dict(), "config": vars(args)}, checkpoint)
    result = {
        "algorithm": args.algorithm, "config": vars(args), "seconds": elapsed,
        "parameters": sum(p.numel() for p in online.parameters()),
        "optimizer_updates": len(updates), "target_copy_decisions": copies,
        "first_update_decision": updates[0]["decision"] if updates else None,
        "raw_frames_including_reset_actions": core.raw_steps,
        "initial_reset_raw_frames": initial_frames,
        "decisions": args.steps, "completed_segments": len(rows),
        "completed_ale_games": len(core.completed_games), "truncations": core.truncated_count,
        "raw_reward_in_decisions": total_raw, "clipped_reward_in_decisions": total_clipped,
        "unfinished_segment": {"steps": steps_in_segment, "raw_reward": segment_raw, "clipped_reward": segment_clipped},
        "segments": rows, "updates": updates, "full_games": core.completed_games,
        "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
    }
    save_json(OUT / f"{args.algorithm}-training.json", result)
    return result


def evaluate_checkpoint(path, episodes=100, seed=11037):
    env = make_env(seed, test=True)
    args = types.SimpleNamespace(seed=seed, test_epsilon=0.025, test_dqn=True, checkpoint=str(path))
    agent = Agent_DQN(env, args)
    core = env.env.unwrapped
    rows = []
    class LoggedEnvironment:
        def seed(self, value):
            return env.seed(value)
        def reset(self):
            self.total, self.steps = 0.0, 0
            return env.reset()
        def step(self, action):
            state, reward, done, info = env.step(action)
            self.total += float(reward)
            self.steps += 1
            if done:
                rows.append({"segment": len(rows)+1, "reward": self.total, "steps": self.steps,
                             "real_terminated": bool(info["raw_terminated"]),
                             "real_truncated": bool(info["raw_truncated"])})
            return state, reward, done, info
    # Load and call the original test() function without editing its source file.
    previous = sys.modules.get("environment")
    try:
        sys.modules["environment"] = STARTER_ENV
        spec = importlib.util.spec_from_file_location("a32017_original_test", SOURCE / "test.py")
        original_test = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original_test)
    finally:
        if previous is None:
            sys.modules.pop("environment", None)
        else:
            sys.modules["environment"] = previous
    original_test.seed = seed
    output = io.StringIO()
    started = time.perf_counter()
    with contextlib.redirect_stdout(output):
        original_test.test(agent, LoggedEnvironment(), total_episodes=episodes)
    elapsed = time.perf_counter()-started
    print(output.getvalue().strip(), flush=True)
    result = {
        "seed": seed, "epsilon": 0.025, "segments": rows, "mean_reward": float(np.mean([r["reward"] for r in rows])),
        "median_reward": float(np.median([r["reward"] for r in rows])),
        "minimum_reward": float(min(r["reward"] for r in rows)),
        "maximum_reward": float(max(r["reward"] for r in rows)),
        "decisions": sum(r["steps"] for r in rows), "raw_frames_including_reset_actions": core.raw_steps,
        "completed_ale_games": len(core.completed_games), "truncations": core.truncated_count,
        "seconds": elapsed, "full_games": core.completed_games,
        "pass_over_40": float(np.mean([r["reward"] for r in rows])) > 40.0,
        "counting_unit": "original EpisodicLifeEnv segment",
        "official_test_entrypoint": "original/test.py::test",
        "official_test_stdout": output.getvalue(),
    }
    close_env(env)
    return result


class SumTree:
    def __init__(self, leaves):
        self.n = len(leaves)
        if self.n & (self.n - 1):
            raise ValueError("The small illustrated example uses a power-of-two number of leaves.")
        self.tree = np.zeros(2 * self.n, dtype=float)
        self.tree[self.n:] = leaves
        for i in range(self.n - 1, 0, -1):
            self.tree[i] = self.tree[2*i] + self.tree[2*i+1]

    def retrieve(self, mass):
        if not 0 <= mass < self.tree[1]:
            raise ValueError("Use cumulative mass in [0,total).")
        i, path = 1, []
        while i < self.n:
            left = 2 * i
            path.append({"node_sum": float(self.tree[i]), "mass": float(mass), "left_sum": float(self.tree[left])})
            if mass < self.tree[left]:
                i = left
            else:
                mass -= self.tree[left]
                i = left + 1
        return i - self.n, path

    def update(self, leaf, value):
        i = self.n + leaf
        self.tree[i] = value
        while i > 1:
            i //= 2
            self.tree[i] = self.tree[2*i] + self.tree[2*i+1]


def figure_save(fig, name):
    path = FIG / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path.relative_to(ROOT).as_posix()


def probe_original_pipeline():
    env = make_env(2018, test=False)
    core = env.env.unwrapped
    state0 = env.reset()
    core.trace_enabled = True
    state1, reward, done, info = env.step(0)
    trace = core.trace
    core.trace_enabled = False
    max_frame = np.maximum(trace[-2]["frame"], trace[-1]["frame"])
    # Call the exact original frame preprocessing code for an independent channel comparison.
    warp = WRAPPERS.WarpFrame(env.env)
    expected_last = warp._observation(max_frame).astype(np.float32)[:, :, 0] / 255.0

    result = {
        "raw_shape": list(core.last_raw.shape), "raw_dtype": str(core.last_raw.dtype),
        "shape": list(state0.shape), "dtype": str(state0.dtype),
        "minimum": float(state0.min()), "maximum": float(state0.max()),
        "declared_observation_space_high": float(env.observation_space.high.max()),
        "reset_channels_equal": bool(all(np.array_equal(state0[:, :, 0], state0[:, :, j]) for j in range(4))),
        "shifted_three_channels_equal": bool(np.array_equal(state1[:, :, :3], state0[:, :, 1:])),
        "last_channel_matches_original_gray_resize_max": bool(np.array_equal(state1[:, :, -1], expected_last)),
        "raw_actions_for_one_decision": [x["action"] for x in trace],
        "raw_rewards_for_one_decision": [x["reward"] for x in trace],
        "returned_reward": float(reward),
        "roundtrip_uint8_max_error": float(np.max(np.abs(quantize(state0).astype(np.float32)/255.0-state0))),
        "double_division_maximum": float((state0/255.0).max()),
        "torch_shape": list(to_chw(state0)[None].shape),
        "action_meanings": core.get_action_meanings(),
        "legacy_source_executed": ["atari_wrapper.py", "environment.py"],
        "adapter_changes": [
            "modern reset(seed)->old seed/reset and five-value step->four-value step",
            "ALE/Breakout-v5 with frameskip=1, repeat_action_probability=0",
            "NumPy RandomState supplies the legacy randint API to NoopResetEnv",
        ],
    }

    fig, ax = plt.subplots(1, 6, figsize=(13.4, 3.1))
    ax[0].imshow(trace[-1]["frame"]); ax[0].set_title("Raw RGB\n210 x 160 x 3")
    ax[1].imshow(max_frame); ax[1].set_title("Max of last 2\nraw frames")
    for k in range(4):
        ax[k+2].imshow(state1[:, :, k], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax[k+2].set_title(f"Stack channel {k}\n84 x 84")
    for a in ax: a.axis("off")
    result["figure"] = figure_save(fig, "01-original-wrapper-output.png")
    np.savez_compressed(OUT / "wrapper-example.npz", state0=state0, state1=state1, raw=trace[-1]["frame"], maximum=max_frame)
    close_env(env)
    save_json(OUT / "pipeline.json", result)
    return result


def numeric_examples():
    state_pixels = 84*84*4
    memory = {
        "state_pixels": state_pixels, "float32_state_bytes": state_pixels*4,
        "float32_state_pair_bytes_10000": state_pixels*4*2*10000,
        "uint8_state_pair_bytes_10000": state_pixels*2*10000,
    }
    online = torch.tensor([[2., 5., 1., 0.], [4., 3., 2., 1.], [1., 2., 3., 8.]])
    target = torch.tensor([[7., 3., 4., 2.], [2., 9., 1., 0.], [8., 6., 4., 2.]])
    rewards = torch.tensor([1., 0., -1.])
    dones = torch.tensor([False, False, True])
    choices = online.argmax(1, keepdim=True)
    dqn = rewards + 0.9*(~dones).float()*target.max(1).values
    ddqn = rewards + 0.9*(~dones).float()*target.gather(1, choices).squeeze(1)
    leaves = [3, 10, 12, 4, 1, 2, 8, 2]
    tree = SumTree(leaves)
    selected, path = tree.retrieve(24.0)
    boundary_choices = {str(u): tree.retrieve(u)[0] for u in [0., 2.999, 3., 12.999, 13., 24., 25., 29., 41.999]}
    rng = np.random.default_rng(2018)
    masses = (np.arange(6) + rng.random(6)) * tree.tree[1] / 6.0
    samples = [tree.retrieve(float(x))[0] for x in masses]
    before = tree.tree[1]
    tree.update(2, 6.)
    tree_result = {
        "leaves": leaves, "root_total": float(before), "largest_leaf": max(leaves),
        "draw_mass": 24., "selected_leaf_index": selected, "selected_priority": leaves[selected],
        "path": path, "boundaries": boundary_choices, "stratified_masses": masses,
        "stratified_indices": samples, "root_after_priority_12_to_6": float(tree.tree[1]),
    }

    # Feed exact original MaxAndSkipEnv and ClipRewardEnv a known four-frame sequence.
    class FourFrames:
        def __init__(self):
            self.i=0
            self.action_space = gym.spaces.Discrete(4)
            self.observation_space = gym.spaces.Box(0,255,(2,2,3),np.uint8)
            self.spec=types.SimpleNamespace(id="SyntheticNoFrameskip-v0")
        @property
        def unwrapped(self): return self
        def step(self, action):
            j=self.i; self.i+=1
            return np.full((2,2,3), j, np.uint8), [0.,1.,0.,3.][j], False, {}
    example = WRAPPERS.ClipRewardEnv(WRAPPERS.MaxAndSkipEnv(FourFrames(),skip=4))
    obs,r,done,info = example.step(2)
    result = {
        "memory": memory,
        "targets": {"online_next": online.tolist(), "target_next": target.tolist(), "rewards": rewards.tolist(),
                    "dones": dones.tolist(), "gamma": .9, "chosen_actions": choices.flatten().tolist(),
                    "dqn": dqn.tolist(), "ddqn": ddqn.tolist()},
        "reward_order": {"four_raw_rewards":[0,1,0,3], "sum":4, "original_wrapper_output":float(r),
                         "sum_of_individual_signs":2, "max_frame_value":int(obs.max())},
        "sum_tree": tree_result,
        "counter_example": {"decisions":6000, "warmup":256, "update_every":4,
                            "optimizer_updates":len(range(256,6001,4)),
                            "target_copies":list(range(1000,6001,1000))},
    }

    fig, ax = plt.subplots(1, 2, figsize=(11,3.6))
    left = np.cumsum([0]+leaves[:-1])
    colors=plt.cm.tab10(np.arange(8)%10)
    for i,(start,width) in enumerate(zip(left,leaves)):
        ax[0].barh(0,width,left=start,color=colors[i])
        if width>=2: ax[0].text(start+width/2,0,str(i),ha="center",va="center",fontsize=10)
    ax[0].axvline(24,color="black",linestyle="--")
    ax[0].set(xlim=(0,42),ylim=(-.7,.7),yticks=[],xlabel="Cumulative priority mass",title="Draw u=24 selects leaf 2 (priority 12)")
    for k in range(1,6):ax[0].axvline(7*k,color="gray",alpha=.35)
    x=np.arange(3)
    ax[1].bar(x-.18,dqn.numpy(),width=.36,label="DQN")
    ax[1].bar(x+.18,ddqn.numpy(),width=.36,label="Double DQN")
    ax[1].set(xticks=x,xticklabels=["row 0","row 1","terminal row"],ylabel="Target",title="Same rewards; different next-action choice")
    ax[1].legend()
    fig.tight_layout()
    result["figure"]=figure_save(fig,"02-targets-and-sum-tree.png")
    save_json(OUT/"numeric-examples.json",result)
    return result


def train_route(algorithm="dqn", steps=20000):
    config = dict(DEFAULT, algorithm=algorithm, steps=steps, epsilon_decay_steps=steps)
    args = types.SimpleNamespace(**config)
    torch.manual_seed(args.seed)
    env = make_env(args.seed, test=False)
    agent = Agent_DQN(env, args)
    result = agent.train()
    probe = np.load(OUT/"wrapper-example.npz")["state1"]
    with torch.no_grad():
        original_q = agent.model(to_chw(probe)[None]).detach()
    data = torch.load(OUT/f"{algorithm}-checkpoint.pt",map_location="cpu",weights_only=True)
    fresh = QNetwork(env.action_space.n)
    fresh.load_state_dict(data["model"])
    with torch.no_grad():
        restored_q = fresh(to_chw(probe)[None])
    result["reload_max_q_difference"] = float((original_q-restored_q).abs().max())
    close_env(env)
    save_json(OUT/f"{algorithm}-training.json",result)
    return result


def plot_training(results):
    fig, ax = plt.subplots(1, 3, figsize=(14.8,4))
    for result in results:
        label = "DQN" if result["algorithm"]=="dqn" else "Double DQN"
        segments = result["segments"]
        x=np.array([s["decision"] for s in segments])
        y=np.array([s["raw_reward"] for s in segments])
        # The report requests an actual 30-episode moving average; start at episode 30.
        if len(y)>=30:
            ax[0].plot(x[29:],np.convolve(y,np.ones(30)/30,mode="valid"),label=label)
        ax[0].scatter(x,y,s=8,alpha=.14)
        updates=result["updates"]
        if len(updates)>=50:
            ux=np.array([u["decision"] for u in updates])
            uy=np.array([u["loss"] for u in updates])
            ax[1].plot(ux[49:],np.convolve(uy,np.ones(50)/50,mode="valid"),label=label)
        ev=result.get("evaluation")
        if ev:
            ax[2].plot(np.arange(1,len(ev["segments"])+1),[v["reward"] for v in ev["segments"]],alpha=.8,label=f'{label}: mean {ev["mean_reward"]:.2f}')
    ax[0].set(xlabel="Agent decisions",ylabel="Raw reward per life segment",title="Training: moving average of last 30 segments")
    ax[1].set(xlabel="Agent decisions",ylabel="MSE",title="Training loss: last 50 optimizer updates")
    ax[2].set(xlabel="Evaluation life segment",ylabel="Unclipped reward",title="100-segment evaluation, epsilon=0.025")
    for a in ax:a.legend(fontsize=8);a.grid(alpha=.2)
    fig.tight_layout()
    return figure_save(fig,"03-actual-dqn-ddqn-training.png")


def compact_summary(result):
    ev=result.get("evaluation",{})
    return {
        "algorithm":result["algorithm"],"decisions":result["decisions"],
        "updates":result["optimizer_updates"],"train_segments":result["completed_segments"],
        "train_seconds":round(result["seconds"],3),"parameters":result["parameters"],
        "reload_max_q_difference":result["reload_max_q_difference"],
        "eval_mean":ev.get("mean_reward"),"eval_segments":len(ev.get("segments",[])),
        "eval_full_games":ev.get("completed_ale_games"),"eval_seconds":round(ev.get("seconds",0.),3),
        "truncations":result["truncations"]+ev.get("truncations",0),
    }


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,default=20000)
    parser.add_argument("--eval-episodes",type=int,default=100)
    parser.add_argument("--algorithms",nargs="+",choices=["dqn","ddqn"],default=["dqn","ddqn"])
    args=parser.parse_args()
    result={"pipeline":probe_original_pipeline(),"numeric":numeric_examples(),"routes":[]}
    for algorithm in args.algorithms:
        route=train_route(algorithm,args.steps)
        route["evaluation"]=evaluate_checkpoint(OUT/f"{algorithm}-checkpoint.pt",args.eval_episodes)
        save_json(OUT/f"{algorithm}-evaluation.json",route["evaluation"])
        result["routes"].append(route)
        print(json.dumps(compact_summary(route),ensure_ascii=False),flush=True)
    result["figure"]=plot_training(result["routes"])
    save_json(OUT/"results.json",result)
    print("Completed.",flush=True)


if __name__=="__main__":
    main()
