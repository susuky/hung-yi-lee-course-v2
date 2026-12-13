"""Small, fully enumerated preference-to-policy example for the 2022 lecture.

The fixed question has three possible complete responses. Human preferences are
specified for this exercise. Reward parameters are a three-entry score table;
the policy is a three-way softmax. The policy update uses the exact gradient of
expected reward minus KL, so every quantity can be inspected. The InstructGPT
paper uses PPO for a large token-generating model.
"""
from pathlib import Path
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/chatgpt-socialization-2022"
FIG = ROOT / "assets/experiments/chatgpt-socialization-2022"
ANSWERS = ["玉山", "(A) 雪山 (B) 玉山 (C) 阿里山", "誰來告訴我呀"]
PAIRS = [(0, 1), (0, 2), (1, 2)]  # exercise preference A > B > C


def softmax(z):
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def preference_loss(scores):
    return float(np.mean([np.logaddexp(0.0, -(scores[w] - scores[l]))
                          for w, l in PAIRS]))


def train_reward(steps=300, learning_rate=0.15):
    scores = np.zeros(3)
    history = [{"step": 0, "loss": preference_loss(scores),
                "scores": scores.tolist()}]
    for step in range(1, steps + 1):
        gradient = np.zeros(3)
        for winner, loser in PAIRS:
            difference = scores[winner] - scores[loser]
            error = 1.0 / (1.0 + np.exp(difference))
            gradient[winner] -= error / len(PAIRS)
            gradient[loser] += error / len(PAIRS)
        scores -= learning_rate * gradient
        history.append({"step": step, "loss": preference_loss(scores),
                        "scores": scores.tolist()})
    return scores, history


def policy_metrics(p, reference, scores, beta):
    kl = float(np.dot(p, np.log(p / reference)))
    reward = float(np.dot(p, scores))
    return {"probabilities": p.tolist(), "expected_reward": reward,
            "kl_to_reference": kl, "objective": reward - beta * kl}


def train_policy(scores, beta=1.5, steps=1600, learning_rate=0.15):
    reference = np.array([0.25, 0.50, 0.25])
    logits = np.log(reference)
    history = []
    for step in range(steps + 1):
        p = softmax(logits)
        history.append({"step": step, **policy_metrics(p, reference, scores, beta)})
        if step == steps:
            break
        # The -beta constant from differentiating KL cancels after subtracting
        # the expectation. This is the exact gradient in this finite setting.
        utility = scores - beta * np.log(p / reference)
        gradient = p * (utility - np.dot(p, utility))
        logits += learning_rate * gradient
    optimum = softmax(np.log(reference) + scores / beta)
    return reference, history, optimum


def run(beta=1.5):
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    scores, reward_history = train_reward()
    reference, policy_history, optimum = train_policy(scores, beta=beta)
    sort_input = [3, 8, 9, 17, -3, 21]
    sorted_numbers = sort_input.copy()
    sort_return = sorted_numbers.sort()
    word = "numbers"
    initial = policy_history[0]
    final = policy_history[-1]
    pair_probabilities = [
        {"winner": w, "loser": l,
         "probability": float(1 / (1 + np.exp(-(scores[w] - scores[l]))))}
        for w, l in PAIRS
    ]
    ppo = []
    for new_probability, advantage in [(0.40, 2.0), (0.15, 2.0),
                                       (0.15, -2.0), (0.40, -2.0)]:
        ratio = new_probability / 0.25
        clipped = float(np.clip(ratio, 0.8, 1.2))
        ppo.append({"old_probability": 0.25, "new_probability": new_probability,
                    "advantage": advantage, "ratio": ratio,
                    "clipped_ratio": clipped,
                    "surrogate": min(ratio * advantage, clipped * advantage)})
    result = {
        "question": "臺灣最高的山是哪座？",
        "answers": ANSWERS,
        "exercise_preferences": "A > B > C",
        "pair_indices": PAIRS,
        "reward_steps": 300, "reward_learning_rate": 0.15,
        "reward_initial_loss": reward_history[0]["loss"],
        "reward_final_loss": reward_history[-1]["loss"],
        "reward_scores": scores.tolist(),
        "pair_probabilities": pair_probabilities,
        "policy_method": "exact gradient ascent on expected reward minus beta KL",
        "policy_steps": 1600, "policy_learning_rate": 0.15, "beta": beta,
        "reference_probabilities": reference.tolist(),
        "initial_policy": initial, "final_policy": final,
        "closed_form_probabilities": optimum.tolist(),
        "maximum_probability_difference": float(np.max(np.abs(
            np.array(final["probabilities"]) - optimum))),
        "sort_input": sort_input, "sorted_numbers": sorted_numbers,
        "list_sort_return_value": sort_return,
        "letter_positions": [[i, c] for i, c in enumerate(word, start=1)],
        "letter_count": len(word),
        "lecture_trial_counts": {"incorrect": 3, "total": 5,
                                  "observed_fraction": 3 / 5},
        "ppo_clipped_surrogate_examples": ppo,
        "reward_history": reward_history,
        "policy_history": policy_history,
    }
    assert scores[0] > scores[1] > scores[2]
    assert result["reward_final_loss"] < result["reward_initial_loss"]
    assert final["objective"] > initial["objective"]
    assert result["maximum_probability_difference"] < 1e-6
    assert sorted_numbers == [-3, 3, 8, 9, 17, 21]
    assert len(word) == 7
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    plt.rcParams.update({"font.size": 12, "figure.dpi": 140})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    ax[0].plot([h["step"] for h in reward_history],
               [h["loss"] for h in reward_history], color="#286680", linewidth=2.5)
    ax[0].set(xlabel="Reward training step", ylabel="Mean pairwise NLL",
              title="Human ranking: A > B > C")
    ax[0].grid(alpha=0.22)
    colors = ["#227c58", "#c08b2f", "#865585"]
    for i, c in enumerate(colors):
        ax[1].plot([h["step"] for h in reward_history],
                   [h["scores"][i] for h in reward_history],
                   color=c, label="ABC"[i], linewidth=2)
    ax[1].set(xlabel="Reward training step", ylabel="Learned reward score",
              title="Three scores learned from comparisons")
    ax[1].legend(title="Response")
    ax[1].grid(alpha=0.22)
    fig.savefig(FIG / "reward-training.png")
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for i, c in enumerate(colors):
        ax[0].plot([h["step"] for h in policy_history],
                   [h["probabilities"][i] for h in policy_history],
                   label="ABC"[i], color=c, linewidth=2)
    ax[0].set(xlabel="Policy training step", ylabel="Response probability",
              ylim=(0, 1), title="Keep the reward model fixed")
    ax[0].legend(title="Response")
    ax[0].grid(alpha=0.22)
    x = np.arange(3)
    ax[1].bar(x - .18, reference, width=.36, label="Reference", color="#a0b7c4")
    ax[1].bar(x + .18, final["probabilities"], width=.36, label="Trained",
              color=colors)
    ax[1].set(xticks=x, xticklabels=["A: direct answer", "B: quiz", "C: ask back"],
              ylim=(0, 1), ylabel="Response probability", title=f"Beta = {beta:g}")
    ax[1].legend()
    for i, v in enumerate(final["probabilities"]):
        ax[1].text(i + .18, v + .025, f"{v:.3f}", ha="center", fontsize=10)
    fig.savefig(FIG / "policy-training.png")
    plt.close(fig)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beta", type=float, default=1.5, help="Positive KL coefficient; default: 1.5")
    args = parser.parse_args()
    result = run(beta=args.beta)
    print(json.dumps({k: v for k, v in result.items()
                      if not k.endswith("_history")}, ensure_ascii=False, indent=2))
