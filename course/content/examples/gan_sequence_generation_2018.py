r"""Policy-gradient arithmetic for the 2018 sequence-generation lesson.

Run from the course project root:
    .\.venv\Scripts\python.exe content\examples\gan_sequence_generation_2018.py

The three-step tree has eight possible outputs, so its expectations can be
enumerated exactly. It makes the sampling estimator and its variance visible.
Requires NumPy; no training data or API calls.
"""

import itertools
import json
import numpy as np


def softmax(logits):
    a = np.asarray(logits, dtype=float)
    a = np.exp(a - a.max())
    return a / a.sum()


def two_answers():
    p = np.array([0.6, 0.4])
    reward = np.array([1.0, 3.0])
    expected = float(p @ reward)
    # Row a is the gradient of log p(a), with respect to both logits.
    score = np.eye(2) - p[None, :]
    raw = reward[:, None] * score
    centered = (reward - expected)[:, None] * score
    exact = (p[:, None] * raw).sum(axis=0)
    centered_exact = (p[:, None] * centered).sum(axis=0)
    variance = lambda values: (p[:, None] * (values - exact) ** 2).sum(axis=0)
    return {
        "probabilities": p.tolist(),
        "rewards": reward.tolist(),
        "expected_reward": expected,
        "exact_logit_gradient": exact.tolist(),
        "baseline_logit_gradient": centered_exact.tolist(),
        "raw_one_sample_variance": variance(raw).tolist(),
        "baseline_one_sample_variance": variance(centered).tolist(),
        "after_one_ascent_step_lr_0_1": softmax(np.log(p) + 0.1 * exact).tolist(),
    }


PATHS = list(itertools.product((0, 1), repeat=3))
# One successful answer among the four beginning with the same first token.
REWARDS = np.array([1.0, -1.0, -1.0, -1.0, -0.5, -0.5, -0.5, -0.5])


def tree_distribution(theta):
    """Seven scalar logits: root, two depth-1 nodes, four depth-2 nodes.

    At node s, sigmoid(theta[s]) is the probability of action 0.
    score[i, s] = d log P(path_i) / d theta[s].
    """
    p0 = 1.0 / (1.0 + np.exp(-np.asarray(theta, dtype=float)))
    prob = np.ones(8)
    score = np.zeros((8, 7))
    visited = []
    for i, path in enumerate(PATHS):
        node = 0
        nodes = []
        for action in path:
            nodes.append(node)
            prob[i] *= p0[node] if action == 0 else 1.0 - p0[node]
            score[i, node] = float(action == 0) - p0[node]
            node = 2 * node + 1 + action
        visited.append(nodes)
    return prob, score, visited


def value_of_prefix(prefix, prob):
    rows = [i for i, path in enumerate(PATHS) if path[:len(prefix)] == prefix]
    weights = prob[rows]
    return float(weights @ REWARDS[rows] / weights.sum())


def tree_estimators(theta):
    prob, score, visited = tree_distribution(theta)
    expected = float(prob @ REWARDS)
    # Baseline J is computed before sampling the full sequence.
    terminal = (REWARDS - expected)[:, None] * score
    prefix = np.zeros_like(score)
    for i, path in enumerate(PATHS):
        for t, node in enumerate(visited[i]):
            before = path[:t]
            after = path[:t + 1]
            # Q uses the chosen action; V/b uses only the state before it.
            q = value_of_prefix(after, prob)
            baseline = value_of_prefix(before, prob)
            prefix[i, node] = (q - baseline) * score[i, node]
    exact_gradient = (prob[:, None] * REWARDS[:, None] * score).sum(axis=0)
    return prob, expected, exact_gradient, terminal, prefix


def finite_difference(theta, epsilon=1e-6):
    out = np.zeros(7)
    for j in range(7):
        plus, minus = theta.copy(), theta.copy()
        plus[j] += epsilon
        minus[j] -= epsilon
        p_plus = tree_distribution(plus)[0]
        p_minus = tree_distribution(minus)[0]
        out[j] = (p_plus @ REWARDS - p_minus @ REWARDS) / (2 * epsilon)
    return out


def three_tokens():
    theta = np.zeros(7)
    p, expected, gradient, terminal, prefix = tree_estimators(theta)
    terminal_mean = (p[:, None] * terminal).sum(axis=0)
    prefix_mean = (p[:, None] * prefix).sum(axis=0)
    variance = lambda v: (p[:, None] * (v - gradient) ** 2).sum(axis=0)
    probe = np.array([0.3, -0.4, 0.7, 0.2, -0.6, 0.1, 0.5])
    probe_gradient = tree_estimators(probe)[2]
    probe_error = float(np.max(np.abs(probe_gradient - finite_difference(probe))))
    history = []
    for step in range(2001):
        p_now, j_now, grad_now, _, _ = tree_estimators(theta)
        if step in (0, 10, 100, 500, 2000):
            history.append({"step": step, "expected_reward": j_now,
                            "successful_path_probability": float(p_now[0])})
        if step < 2000:
            theta += 1.0 * grad_now
    return {
        "paths": [list(path) for path in PATHS],
        "initial_path_probabilities": p.tolist(),
        "terminal_rewards": REWARDS.tolist(),
        "initial_expected_reward": expected,
        "exact_gradient": gradient.tolist(),
        "terminal_estimator_mean": terminal_mean.tolist(),
        "prefix_estimator_mean": prefix_mean.tolist(),
        "first_token_terminal_sample_gradients": terminal[:, 0].tolist(),
        "first_token_prefix_sample_gradients": prefix[:, 0].tolist(),
        "terminal_variance": variance(terminal).tolist(),
        "prefix_variance": variance(prefix).tolist(),
        "finite_difference_max_error": probe_error,
        "training": history,
    }


def gumbel_example():
    pi = np.array([0.3, 0.7])
    u = np.array([0.2, 0.8])
    noise = -np.log(-np.log(u))
    perturbed = np.log(pi) + noise
    return {"pi": pi.tolist(), "uniform_noise": u.tolist(),
            "gumbel_noise": noise.tolist(),
            "tau_1": softmax(perturbed).tolist(),
            "tau_0_2": softmax(perturbed / 0.2).tolist(),
            "hard_selected_index": int(np.argmax(perturbed))}


def run():
    answer = two_answers()
    tree = three_tokens()
    result = {
        "two_answers": answer,
        "three_tokens": tree,
        "gumbel_softmax": gumbel_example(),
        "onehot_soft_L2_distance": float(np.linalg.norm(np.array([1., 0.]) - [0.9, 0.1])),
        "teacher_forced_three_token_nll": float(-np.log([0.5, 0.25, 0.8]).sum()),
        "rollout_extra_tokens_T20_K5": 5 * 20 * 19 // 2,
    }
    # The checks compare independently derived expectations and derivatives.
    assert np.allclose(answer["exact_logit_gradient"], [-0.48, 0.48])
    assert np.allclose(answer["baseline_logit_gradient"], [-0.48, 0.48])
    assert np.allclose(tree["exact_gradient"], tree["terminal_estimator_mean"])
    assert np.allclose(tree["exact_gradient"], tree["prefix_estimator_mean"])
    assert tree["finite_difference_max_error"] < 1e-8
    assert tree["training"][-1]["successful_path_probability"] > 0.99
    return result


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
