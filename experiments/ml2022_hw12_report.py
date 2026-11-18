"""2022 HW12 MuZero 報告算例：搜尋分布如何成為 policy 的學習目標。"""
from pathlib import Path
import json
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/ml2022-hw12-report"
FIG = ROOT / "assets/experiments/ml2022-hw12-report"

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    probabilities = np.array([0.8, 0.2], dtype=float)
    visits = np.array([1, 3], dtype=int)
    target = visits / visits.sum()
    gradient = probabilities - target
    learning_rate = 0.5
    logits = np.log(probabilities)
    updated_logits = logits - learning_rate * gradient
    exp_logits = np.exp(updated_logits)
    updated = exp_logits / exp_logits.sum()
    loss_before = float(-(target * np.log(probabilities)).sum())
    loss_after = float(-(target * np.log(updated)).sum())
    episode_rewards = [1.0, 0.0, 2.0]
    episode_discount = 0.9
    returns = []
    running = 0.0
    for reward in reversed(episode_rewards):
        running = reward + episode_discount * running
        returns.append(running)
    returns = np.array(returns[::-1])
    baseline = np.array([3.0, 1.0, 1.5])
    advantage = returns - baseline
    critic_mse = float(np.mean(advantage**2))
    gamma = 0.9
    rewards = [1.0, 2.0]
    leaf_value = 4.0
    backed_up = rewards[0] + gamma*rewards[1] + gamma**2*leaf_value
    result = {
        "scope": "Specified educational numbers: the visit counts are an input to this example.",
        "monte_carlo_baseline": {
            "episode_rewards": episode_rewards,
            "gamma": episode_discount,
            "returns": returns.tolist(),
            "baseline": baseline.tolist(),
            "advantages": advantage.tolist(),
            "critic_mse": critic_mse,
        },
        "policy_before": probabilities.tolist(),
        "search_visit_counts": visits.tolist(),
        "temperature": 1.0,
        "search_target": target.tolist(),
        "cross_entropy_before": loss_before,
        "gradient_wrt_logits": gradient.tolist(),
        "gradient_descent_learning_rate": learning_rate,
        "policy_after_one_step": updated.tolist(),
        "cross_entropy_after": loss_after,
        "backup": {"predicted_rewards":rewards,"gamma":gamma,"leaf_value":leaf_value,
                   "value_at_root":backed_up},
    }
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8,4.8))
    x=np.arange(2); width=0.24
    for offset, values, color, hatch, label in [
        (-width, probabilities, "#1d4ed8", "", "Network before"),
        (0, target, "#d97706", "//", "Search target"),
        (width, updated, "#15803d", "..", "After one gradient step"),
    ]:
        bars=ax.bar(x+offset,values,width,label=label,color=color,hatch=hatch)
        ax.bar_label(bars,labels=[f"{v:.3f}" for v in values],padding=3,fontsize=10)
    ax.set(xticks=x,xticklabels=["Action A","Action B"],ylabel="Probability",
           ylim=(0,1),title="Search visits [1, 3] become target probabilities [0.25, 0.75]")
    ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.08),ncol=3,fontsize=9)
    ax.grid(axis="y",alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIG/"search-policy-target.png",dpi=150)
    plt.close(fig)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__ == "__main__":
    main()
