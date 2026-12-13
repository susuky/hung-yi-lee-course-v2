"""ML2021 HW12: reproducible, small LunarLander experiments.
Run: .qa/torch-env/Scripts/python.exe experiments/reinforcement_learning_workshop.py
Dependencies: .qa/rl-deps-requirements.txt, installed into .qa/rl-deps.
"""
from __future__ import annotations
import ast
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".qa/rl-deps"))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = ROOT / "experiments/output/reinforcement-learning-workshop"
FIG = ROOT / "assets/experiments/reinforcement-learning-workshop"
ENV_CONFIG = {"id": "LunarLander-v3", "continuous": False, "gravity": -10.0,
              "enable_wind": False, "max_episode_steps": 1000}
CHECKS = []


def check(name, condition, detail=None):
    ok = bool(condition)
    CHECKS.append({"name": name, "passed": ok, "detail": detail})
    if not ok:
        raise AssertionError(name)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(render_mode=None, max_episode_steps=1000):
    args = dict(ENV_CONFIG)
    args["max_episode_steps"] = max_episode_steps
    return gym.make(**args, render_mode=render_mode)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 16)
        self.fc3 = nn.Linear(16, 4)

    def forward(self, state):
        x = torch.tanh(self.fc1(state))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)  # logits; Categorical performs the normalization.


class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(8, 16), nn.Tanh(),
                                    nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, state):
        return self.layers(state).squeeze(-1)


def discounted_returns(rewards, gamma=0.99, bootstrap=0.0):
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    values = np.empty(len(rewards), dtype=np.float32)
    tail = float(bootstrap)
    for index in range(len(rewards) - 1, -1, -1):
        tail = float(rewards[index]) + gamma * tail
        values[index] = tail
    return values


def standardize(values):
    x = torch.as_tensor(values, dtype=torch.float32)
    return (x - x.mean()) / (x.std(unbiased=False) + 1e-9)


def rollout(env, policy, seed=None, mode="sample"):
    state, _ = env.reset(seed=seed)
    states, after, actions, rewards, logs = [], [], [], [], []
    while True:
        tensor = torch.as_tensor(state, dtype=torch.float32)
        dist = Categorical(logits=policy(tensor))
        action = dist.sample() if mode == "sample" else dist.logits.argmax(-1)
        log_prob = dist.log_prob(action)
        next_state, reward, terminated, truncated, _ = env.step(int(action.item()))
        states.append(state.copy())
        after.append(next_state.copy())
        actions.append(int(action.item()))
        rewards.append(float(reward))
        logs.append(log_prob)
        state = next_state
        if terminated or truncated:
            return {"states": np.asarray(states), "after": np.asarray(after),
                    "actions": actions, "rewards": rewards, "log_probs": logs,
                    "terminated": bool(terminated), "truncated": bool(truncated)}


def collect_batch(env, policy, episodes=5, initial_seed=None):
    return [rollout(env, policy, seed=initial_seed if i == 0 else None)
            for i in range(episodes)]


def policy_update(policy, optimizer, trajectories, weighting="discounted"):
    logs = torch.stack([p for tr in trajectories for p in tr["log_probs"]])
    per_episode = [
        np.asarray(tr["rewards"], dtype=np.float32) if weighting == "immediate"
        else discounted_returns(tr["rewards"], gamma=0.99)
        for tr in trajectories
    ]
    weights = standardize(np.concatenate(per_episode))
    loss = -(logs * weights).sum()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = float(torch.sqrt(sum((p.grad ** 2).sum() for p in policy.parameters())))
    optimizer.step()
    return {"loss_sum": float(loss.detach()), "steps": len(logs),
            "loss_per_step": float(loss.detach()) / len(logs),
            "weight_mean": float(weights.mean()), "weight_std": float(weights.std(unbiased=False)),
            "gradient_norm": norm, "episodes": len(trajectories)}


@torch.no_grad()
def evaluate(policy, seeds, mode="sample", sampling_seed=543):
    previous = policy.training
    saved_rng = torch.get_rng_state()
    policy.eval()
    torch.manual_seed(sampling_seed)
    env = make_env()
    try:
        rows = []
        for seed in seeds:
            tr = rollout(env, policy, seed=int(seed), mode=mode)
            rows.append({"seed": int(seed), "return": float(sum(tr["rewards"])),
                         "length": len(tr["actions"]), "final_reward": tr["rewards"][-1],
                         "terminated": tr["terminated"], "truncated": tr["truncated"]})
        return {"mode": mode, "sampling_seed": sampling_seed, "episodes": rows,
                "mean_return": float(np.mean([r["return"] for r in rows])),
                "std_return": float(np.std([r["return"] for r in rows], ddof=0)),
                "terminal_plus_100_count": sum(r["final_reward"] == 100.0 for r in rows)}
    finally:
        env.close()
        policy.train(previous)
        torch.set_rng_state(saved_rng)


def validate_action_lists(action_lists, expected_episodes=5):
    if len(action_lists) != expected_episodes:
        raise ValueError(f"expected {expected_episodes} episodes, got {len(action_lists)}")
    result = []
    for i, row in enumerate(action_lists):
        a = np.asarray(row)
        if a.ndim != 1 or a.size == 0 or a.dtype.kind not in "iu":
            raise ValueError(f"episode {i}: actions must be a nonempty 1D integer array")
        if np.any(a < 0) or np.any(a > 3):
            raise ValueError(f"episode {i}: action must be in [0, 3]")
        result.append(a.astype(np.int64).tolist())
    return result


def write_action_list(path, action_lists):
    rows = validate_action_lists(action_lists)
    payload = np.empty(len(rows), dtype=object)
    for i, row in enumerate(rows):
        payload[i] = np.asarray(row, dtype=np.int64)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, payload)
    return path


def replay_actions(action_lists, seed=543, reseed_each_episode=False):
    rows = validate_action_lists(action_lists)
    env = make_env()
    results = []
    try:
        for i, actions in enumerate(rows):
            state, _ = env.reset(seed=seed if i == 0 or reseed_each_episode else None)
            states, after, rewards = [], [], []
            ended = False
            for j, action in enumerate(actions):
                states.append(state.copy())
                state, reward, terminated, truncated, _ = env.step(action)
                after.append(state.copy())
                rewards.append(float(reward))
                if terminated or truncated:
                    if j != len(actions) - 1:
                        raise ValueError(f"episode {i}: ended at action {j + 1}, list has {len(actions)}")
                    ended = True
                    break
            if not ended:
                raise ValueError(f"episode {i}: list ended before the environment ended")
            results.append({"states": np.asarray(states), "after": np.asarray(after),
                            "rewards": rewards, "return": float(sum(rewards)),
                            "length": len(actions), "terminated": bool(terminated),
                            "truncated": bool(truncated)})
    finally:
        env.close()
    return results


def snapshot_boundary(policy, optimizer, env):
    return {"model": copy.deepcopy(policy.state_dict()),
            "optimizer": copy.deepcopy(optimizer.state_dict()),
            "torch_rng": torch.get_rng_state().clone(), "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
            "environment_rng": copy.deepcopy(env.unwrapped.np_random.bit_generator.state),
            "environment_config": dict(ENV_CONFIG), "at_episode_boundary": True}


def restore_boundary(checkpoint):
    policy = Policy()
    policy.load_state_dict(checkpoint["model"])
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.001)
    optimizer.load_state_dict(checkpoint["optimizer"])
    env = make_env()
    env.unwrapped.np_random.bit_generator.state = copy.deepcopy(checkpoint["environment_rng"])
    np.random.set_state(checkpoint["numpy_rng"])
    random.setstate(checkpoint["python_rng"])
    torch.set_rng_state(checkpoint["torch_rng"])
    return policy, optimizer, env


def numeric_examples():
    result = {}
    episodes = [[-0.3, 0.0, 100.0], [1.0, 2.0]]
    good = np.concatenate([discounted_returns(r) for r in episodes])
    wrong = discounted_returns(sum(episodes, []))
    check("return reset at episode boundary", np.allclose(good, [97.71, 99, 100, 2.98, 2]))
    check("flatten-before-return changes the first episode", not np.allclose(good[:3], wrong[:3]))
    check("gamma zero is immediate", np.allclose(discounted_returns(episodes[0], 0), episodes[0]))
    result["returns"] = {"episodes": episodes, "gamma": 0.99, "correct": good.tolist(),
                         "wrong_flattened": wrong.tolist(),
                         "gamma_one": discounted_returns(episodes[0], 1).tolist()}

    p = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
    signs = []
    for advantage in [2.0, -2.0]:
        z = p.log().detach().requires_grad_()
        loss = -Categorical(logits=z).log_prob(torch.tensor(2)) * advantage
        grad, = torch.autograd.grad(loss, z)
        expected = advantage * (p - torch.tensor([0., 0., 1., 0.], dtype=torch.float64))
        after = torch.softmax(z.detach() - 0.1 * grad, -1)
        check(f"policy-gradient sign {advantage}", torch.allclose(grad, expected))
        signs.append({"advantage": advantage, "loss": float(loss.detach()),
                      "gradient": grad.tolist(), "probabilities_after_lr_0.1": after.tolist()})
    result["policy_gradient"] = {"before": p.tolist(), "action": 2, "examples": signs}
    reward = torch.tensor([-1., 0., 2., 3.], dtype=torch.float64)
    score = torch.eye(4, dtype=torch.float64) - p[None, :]
    raw = ((p * reward)[:, None] * score).sum(0)
    centered = ((p * (reward - 1.7))[:, None] * score).sum(0)
    check("state-only baseline exact expectation", torch.allclose(raw, centered, atol=1e-14))
    result["baseline_expectation"] = {"rewards": reward.tolist(), "baseline": 1.7,
                                      "raw": raw.tolist(), "with_baseline": centered.tolist()}

    x = torch.tensor([1., 2., 3.])
    normalized = standardize(x)
    check("population std matches NumPy", np.allclose(normalized, (x.numpy()-2)/np.std(x.numpy())))
    check("zero-variance weights stay finite zero", torch.equal(standardize([7., 7., 7.]), torch.zeros(3)))
    result["standardization"] = {"input": x.tolist(), "population_std": float(x.std(unbiased=False)),
                                "sample_std": float(x.std(unbiased=True)), "population_z": normalized.tolist(),
                                "sample_z": ((x-x.mean())/x.std()).tolist()}

    gradients = {}
    for reduction in ["sum", "step_mean", "episode_sum_mean", "episode_step_mean"]:
        theta = torch.tensor(0., requires_grad=True)
        logp = torch.log_softmax(torch.stack([theta, theta*0]), 0)[0]
        losses = [-logp * torch.tensor([1.]), -logp * torch.tensor([2., 2., 2.])]
        loss = {"sum": torch.cat(losses).sum(), "step_mean": torch.cat(losses).mean(),
                "episode_sum_mean": torch.stack([v.sum() for v in losses]).mean(),
                "episode_step_mean": torch.stack([v.mean() for v in losses]).mean()}[reduction]
        gradient, = torch.autograd.grad(loss, theta)
        gradients[reduction] = float(gradient)
    check("variable-length denominators", np.allclose(list(gradients.values()), [-3.5, -.875, -1.75, -.75]))
    result["loss_denominators"] = {"episode_weights": [[1.], [2., 2., 2.]], "gradients": gradients}

    a = torch.tensor(0.3, requires_grad=True)
    live = [a*2, a*3]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        detached = torch.tensor(live)
    stacked = torch.stack(live)
    check("stack keeps graph", stacked.requires_grad and not detached.requires_grad)
    stacked.sum().backward()
    check("stack gradient reaches parameter", a.grad.item() == 5.)
    result["autograd"] = {"stack_requires_grad": stacked.requires_grad,
                          "reconstructed_requires_grad": detached.requires_grad, "stack_gradient": a.grad.item()}
    result["td_extension"] = {"reward": -.3, "gamma": .99, "next_value": 12.,
                              "terminated_target": -.3, "truncated_bootstrap_target": -.3+.99*12}
    return result

def source_and_environment_checks(policy):
    result = {"original_notebooks": []}
    x = torch.tensor([[.1, .2, -.3, .4, -.5, .6, 0, 1]], dtype=torch.float32)
    for lang in ["zh", "en"]:
        path = ROOT / f"sources/code/ml2021-hw12-{lang}.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(notebook["cells"]):
            source = "".join(cell.get("source", []))
            if "class PolicyGradientNetwork" not in source:
                continue
            module = ast.parse(source)
            node = next(n for n in module.body if isinstance(n, ast.ClassDef))
            namespace = {"nn": nn, "torch": torch, "F": torch.nn.functional}
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
            original = namespace["PolicyGradientNetwork"]()
            original.load_state_dict(policy.state_dict())
            error = float((original(x)-policy(x).softmax(-1)).abs().max().detach())
            check(f"{lang} original network probability equivalence", error < 1e-7)
            result["original_notebooks"].append({"path": str(path.relative_to(ROOT)), "cell": i,
                                                 "max_probability_difference": error})
    result["parameters"] = {"policy": sum(p.numel() for p in policy.parameters()),
                            "value": sum(p.numel() for p in Value().parameters())}
    check("original policy has 484 parameters", result["parameters"]["policy"] == 484)
    policy.train()
    train_logits = policy(x)
    policy.eval()
    eval_logits = policy(x)
    check("tanh MLP train/eval logits equal", torch.equal(train_logits, eval_logits))
    check("eval leaves autograd enabled", eval_logits.requires_grad)
    result["eval_mode"] = {"logits_difference": float((train_logits-eval_logits).abs().max().detach()),
                            "eval_requires_grad": eval_logits.requires_grad}

    env = make_env()
    state, _ = env.reset(seed=543)
    result["initial_state_seed543"] = state.tolist()
    decomposed = []
    for action in [0, 2, 1, 3, 2]:
        phi_before = env.unwrapped.prev_shaping
        nxt, reward, terminated, truncated, _ = env.step(action)
        phi_after = env.unwrapped.prev_shaping
        fuel = .3 if action == 2 else .03 if action in [1, 3] else 0.
        computed = phi_after - phi_before - fuel
        check(f"actual shaping and fuel action {len(decomposed)}", abs(computed-reward) < 1e-10 and not terminated)
        decomposed.append({"action": action, "phi_before": float(phi_before), "phi_after": float(phi_after),
                           "fuel_cost": fuel, "reward": float(reward), "computed": float(computed)})
    result["reward_decomposition"] = decomposed
    env.close()
    result["contact_only_example"] = {"contacts": [0, 1, 1, 0], "potential": [0, 10, 10, 0],
                                      "changes": [10, 0, -10]}
    small = make_env(max_episode_steps=1)
    small.reset(seed=543)
    _, reward, terminated, truncated, _ = small.step(0)
    check("TimeLimit produces truncation", not terminated and truncated)
    result["one_step_time_limit"] = {"reward": float(reward), "terminated": terminated,
                                     "truncated": truncated, "td_next_value_12": reward+.99*12}
    small.close()
    fresh, repeat = make_env(), make_env()
    initial_stream, initial_repeat = [], []
    for i in range(3):
        a, _ = fresh.reset(seed=543 if i == 0 else None)
        b, _ = repeat.reset(seed=543)
        initial_stream.append(a.tolist())
        initial_repeat.append(b.tolist())
        # Each stream consumes the same 10 physics steps before the next reset.
        for _ in range(10):
            fresh.step(0)
            repeat.step(0)
    fresh.close()
    repeat.close()
    check("reseed repeats initial state", np.allclose(initial_repeat, np.tile(initial_repeat[0], (3, 1))))
    check("seed-once stream changes episode 2", not np.allclose(initial_stream[0], initial_stream[1]))
    result["seed_protocol"] = {"seed_once": initial_stream, "seed_every_reset": initial_repeat,
                               "steps_between_resets": 10}
    torch.manual_seed(42)
    draws = Categorical(probs=torch.tensor([.1, .2, .3, .4])).sample((64,))
    result["sample_vs_greedy"] = {"sample_counts": torch.bincount(draws, minlength=4).tolist(),
                                  "greedy_counts": [0, 0, 0, 64]}
    return result


def actor_critic_example(initial_state):
    seed_all(700)
    actor, critic = Policy(), Value()
    actor.load_state_dict(initial_state)
    env = make_env()
    batch = collect_batch(env, actor, episodes=5, initial_seed=700)
    states = torch.as_tensor(np.concatenate([tr["states"] for tr in batch]), dtype=torch.float32)
    returns = torch.as_tensor(np.concatenate([discounted_returns(tr["rewards"]) for tr in batch]))
    logs = torch.stack([p for tr in batch for p in tr["log_probs"]])
    values = critic(states)
    advantage = returns - values.detach()
    actor_loss = -(logs * advantage).sum() / len(batch)
    critic_loss = torch.nn.functional.mse_loss(values, returns.detach())
    actor_optimizer = torch.optim.SGD(actor.parameters(), lr=.001)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=.001)
    actor_optimizer.zero_grad(set_to_none=True)
    critic_optimizer.zero_grad(set_to_none=True)
    actor_loss.backward()
    no_critic_grad = all(p.grad is None for p in critic.parameters())
    check("actor loss leaves critic gradients empty", no_critic_grad)
    actor_grads = [p.grad.clone() for p in actor.parameters()]
    critic_loss.backward()
    unchanged = all(torch.equal(before, p.grad) for before, p in zip(actor_grads, actor.parameters()))
    check("critic loss leaves actor gradients unchanged", unchanged)
    actor_norm = float(torch.sqrt(sum((p.grad**2).sum() for p in actor.parameters())))
    critic_norm = float(torch.sqrt(sum((p.grad**2).sum() for p in critic.parameters())))
    actor_optimizer.step()
    critic_optimizer.step()
    env.close()
    return {"method": "Monte Carlo REINFORCE with learned baseline, as PDF page 5",
            "episodes": 5, "steps": len(logs), "gamma": .99,
            "actor_reduction": "sum over all steps / 5 episodes", "critic_reduction": "mean squared error over steps",
            "actor_loss": float(actor_loss.detach()), "critic_loss": float(critic_loss.detach()),
            "actor_gradient_norm": actor_norm, "critic_gradient_norm": critic_norm,
            "critic_has_no_gradient_from_actor_loss": no_critic_grad,
            "actor_gradient_unchanged_by_critic_loss": unchanged,
            "first5_returns": returns[:5].tolist(), "first5_values": values[:5].detach().tolist(),
            "first5_advantages": advantage[:5].detach().tolist(),
            "actor_optimizer": "SGD lr=.001", "critic_optimizer": "Adam lr=.001"}


def train_branch(initial_state, weighting, updates=40):
    seed_all(654)
    policy = Policy()
    policy.load_state_dict(initial_state)
    torch.manual_seed(654)
    optimizer = torch.optim.SGD(policy.parameters(), lr=.001)
    env = make_env()
    rows = []
    start = time.perf_counter()
    for update in range(updates):
        policy.train()
        batch = collect_batch(env, policy, episodes=5, initial_seed=100 if update == 0 else None)
        stats = policy_update(policy, optimizer, batch, weighting)
        returns = [float(sum(t["rewards"])) for t in batch]
        stats.update({"update": update+1, "episode_returns": returns,
                      "mean_return": float(np.mean(returns)),
                      "final_rewards": [t["rewards"][-1] for t in batch],
                      "lengths": [len(t["actions"]) for t in batch],
                      "terminated": sum(t["terminated"] for t in batch),
                      "truncated": sum(t["truncated"] for t in batch)})
        check(f"{weighting} update {update+1} finite", np.isfinite(stats["loss_sum"]) and np.isfinite(stats["gradient_norm"]))
        rows.append(stats)
        if (update+1) % 10 == 0:
            print(json.dumps({"arm": weighting, "update": update+1,
                              "mean_return": stats["mean_return"], "steps": stats["steps"]}), flush=True)
    summary = {"weighting": weighting, "updates": updates, "episodes_per_update": 5,
               "total_episodes": updates*5, "environment_steps": sum(r["steps"] for r in rows),
               "training_environment_seed_once": 100, "sampling_seed_at_start": 654,
               "gamma": .99 if weighting == "discounted" else None,
               "optimizer": "SGD lr=.001", "loss": "sum after batch population-standardization",
               "elapsed_seconds": time.perf_counter()-start, "log": rows,
               "evaluation_sample": evaluate(policy, [2021, 2022, 2023, 2024, 2025], "sample", 909),
               "evaluation_greedy": evaluate(policy, [2021, 2022, 2023, 2024, 2025], "greedy", 909)}
    return policy, optimizer, env, summary


def checkpoint_and_export(policy, optimizer, env):
    snapshot = snapshot_boundary(policy, optimizer, env)
    path = OUT / "discounted-final-boundary.pt"
    torch.save(snapshot, path)
    first_batch = collect_batch(env, policy, episodes=5)
    first_update = policy_update(policy, optimizer, first_batch)
    restored = torch.load(path, map_location="cpu", weights_only=False)
    other, other_optimizer, other_env = restore_boundary(restored)
    second_batch = collect_batch(other_env, other, episodes=5)
    second_update = policy_update(other, other_optimizer, second_batch)
    max_param = max(float((a-b).abs().max().detach()) for a,b in zip(policy.parameters(), other.parameters()))
    same_actions = all(a["actions"] == b["actions"] for a,b in zip(first_batch, second_batch))
    max_return = max(abs(sum(a["rewards"])-sum(b["rewards"])) for a,b in zip(first_batch, second_batch))
    check("checkpoint restores next on-policy batch actions", same_actions)
    check("checkpoint restores next rewards", max_return == 0)
    check("checkpoint restores next update exactly", max_param == 0)
    resume = {"path": str(path.relative_to(ROOT)), "at_episode_boundary": True,
              "restored": ["model", "SGD optimizer", "torch RNG", "NumPy RNG", "Python RNG", "environment RNG"],
              "next_batch_same_actions": same_actions, "next_batch_reward_difference": max_return,
              "next_parameter_difference": max_param, "next_batch_steps": first_update["steps"]}
    env.close()
    other_env.close()

    exported_policy = Policy()
    exported_policy.load_state_dict(snapshot["model"])
    exported_policy.eval()
    torch.manual_seed(543)
    test_env = make_env()
    with torch.no_grad():
        test = collect_batch(test_env, exported_policy, episodes=5, initial_seed=543)
    test_env.close()
    rows = [t["actions"] for t in test]
    path = write_action_list(OUT / "Action_List.npy", rows)
    loaded = np.load(path, allow_pickle=True)
    check("action file shape is exactly (5,)", loaded.shape == (5,))
    replay = replay_actions(loaded.tolist(), seed=543)
    max_obs = max(float(np.max(np.abs(a["after"]-b["after"]))) for a,b in zip(test,replay))
    max_reward = max(float(np.max(np.abs(np.asarray(a["rewards"])-b["rewards"]))) for a,b in zip(test,replay))
    check("replay all step observations exact", max_obs == 0)
    check("replay all step rewards exact", max_reward == 0)
    rejected = {}
    altered = {"short": [r.copy() for r in rows], "long": [r.copy() for r in rows],
               "invalid_action": [r.copy() for r in rows]}
    altered["short"][0] = altered["short"][0][:-1]
    altered["long"][0].append(0)
    altered["invalid_action"][0][0] = 4
    for name, data in altered.items():
        try:
            replay_actions(data)
        except ValueError as error:
            rejected[name] = str(error)
        check(f"reject altered action list {name}", name in rejected)
    try:
        replay_actions(rows, reseed_each_episode=True)
        reseed_result = "accepted"
    except ValueError as error:
        reseed_result = str(error)
    output = {"file": str(path.relative_to(ROOT)), "shape": list(loaded.shape), "dtype": str(loaded.dtype),
              "seed_once": 543, "sampling_seed": 543, "mode": "sample",
              "environment_config": dict(ENV_CONFIG), "episodes": [
                  {"length": b["length"], "return": b["return"], "final_reward": b["rewards"][-1],
                   "terminated": b["terminated"], "truncated": b["truncated"]} for b in replay],
              "mean_return": float(np.mean([r["return"] for r in replay])),
              "max_observation_difference": max_obs, "max_reward_difference": max_reward,
              "rejected_examples": rejected, "wrong_reseed_each_episode": reseed_result}
    (OUT / "Action_List.metadata.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    return resume, output, rows, test, exported_policy


def draw_figures(initial_eval, branches, rows, test):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    colors = {"immediate": "#bf5b28", "discounted": "#007f87"}
    for name, item in branches.items():
        x = [r["update"] for r in item["log"]]
        axes[0].plot(x, [r["mean_return"] for r in item["log"]], label=name, color=colors[name])
        axes[1].plot(x, [np.mean(r["lengths"]) for r in item["log"]], label=name, color=colors[name])
    axes[0].set(xlabel="Update (5 episodes each)", ylabel="Mean training return", title="Raw batch scores")
    axes[1].set(xlabel="Update", ylabel="Mean episode length", title="Interaction budget changes")
    evaluations = [initial_eval, branches["immediate"]["evaluation_sample"], branches["discounted"]["evaluation_sample"]]
    for i, result in enumerate(evaluations):
        y = [r["return"] for r in result["episodes"]]
        axes[2].scatter(np.full(len(y), i), y, s=35, alpha=.8)
        axes[2].plot([i-.18, i+.18], [np.mean(y)]*2, color="black")
    axes[2].set(xticks=[0,1,2], xticklabels=["initial","immediate","discounted"],
                ylabel="Return", title="Five fixed evaluation seeds")
    axes[0].legend()
    for ax in axes:
        ax.grid(alpha=.2)
    curves = FIG / "small-policy-training.png"
    fig.savefig(curves, dpi=150)
    plt.close(fig)

    env = make_env(render_mode="rgb_array")
    env.reset(seed=543)
    chosen = set(np.linspace(0, len(rows[0])-1, 6, dtype=int).tolist())
    frames, total, errors = [], 0., []
    for j, action in enumerate(rows[0]):
        obs, reward, terminated, truncated, _ = env.step(action)
        total += reward
        errors.append(float(np.max(np.abs(obs-test[0]["after"][j]))))
        if j in chosen:
            frames.append((j+1, total, env.render()))
    env.close()
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), constrained_layout=True)
    for ax, (step, total_so_far, frame) in zip(axes.flat, frames):
        ax.imshow(frame)
        ax.set_title(f"Step {step} | return so far {total_so_far:.1f}")
        ax.axis("off")
    visual = FIG / "real-action-list-replay.png"
    fig.savefig(visual, dpi=140)
    plt.close(fig)
    return {"training": str(curves.relative_to(ROOT)), "replay": str(visual.relative_to(ROOT)),
            "replay_visual_max_observation_difference": max(errors),
            "replay_visual_return": total, "render_mode": "rgb_array",
            "selected_steps": [v[0] for v in frames]}


def main():
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    seed_all(543)
    policy = Policy()
    initial = copy.deepcopy(policy.state_dict())
    versions = {name: importlib.metadata.version(name) for name in
                ["gymnasium", "Box2D", "pygame-ce", "torch", "numpy"]}
    result = {"scope": "CPU small experiment: 2 policies x 40 updates x 5 complete episodes; no pretrained weights",
              "versions": versions, "python": sys.version, "device": "cpu", "threads": 2,
              "environment_config": dict(ENV_CONFIG), "numerics": numeric_examples(),
              "source_and_environment": source_and_environment_checks(policy)}
    result["actor_critic_one_update"] = actor_critic_example(initial)
    result["initial_evaluation"] = evaluate(policy, [2021, 2022, 2023, 2024, 2025], "sample", 909)
    branches = {}
    for name in ["immediate", "discounted"]:
        model, optimizer, env, summary = train_branch(initial, name)
        branches[name] = summary
        if name == "immediate":
            env.close()
        else:
            resume, exported, rows, test, _ = checkpoint_and_export(model, optimizer, env)
    result["training"] = branches
    result["checkpoint"] = resume
    result["action_list"] = exported
    result["figures"] = draw_figures(result["initial_evaluation"], branches, rows, test)
    result["checks"] = CHECKS
    result["elapsed_seconds"] = time.perf_counter() - start
    result["run_complete"] = True
    path = OUT / "checks.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"complete": True, "path": str(path.relative_to(ROOT)),
                      "checks": len(CHECKS), "elapsed_seconds": result["elapsed_seconds"],
                      "mean_test_return": exported["mean_return"]}), flush=True)


if __name__ == "__main__":
    main()
