"""Finite, reproducible examples for reasoning-efficiency.

Run from the project root:
    .venv/Scripts/python.exe experiments/reasoning_efficiency_examples.py

All candidate probabilities, lengths, and development curves below are declared
teaching examples. Source tables retain their original model/dataset conditions.
No language model is called. Public functions can be imported with new inputs;
main() reproduces the fixed examples and their independent checks.
"""
from __future__ import annotations
import itertools
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("experiments/output/reasoning-efficiency")
FIG = Path("assets/experiments/reasoning-efficiency")


def softmax(z):
    z = np.asarray(z, dtype=float)
    v = np.exp(z - z.max())
    return v / v.sum()


def exact_reward(lengths, correct, target, alpha):
    return np.asarray(correct, float) - alpha * np.abs(np.asarray(lengths) - target)


def max_reward(lengths, correct, target, alpha, delta=0.5):
    return np.asarray(correct, float) * np.clip(
        alpha * (target - np.asarray(lengths)) + delta, 0.0, 1.0)


def shortest_correct(probabilities, lengths, correct, k):
    """Probability of each selected correct category; ties share the category."""
    p = np.asarray(probabilities, float)
    lens = np.asarray(lengths, float)
    ok = np.asarray(correct, bool)
    if k < 1 or not np.isclose(p.sum(), 1) or np.any(p < 0):
        raise ValueError("Use k >= 1 and nonnegative probabilities summing to one.")
    dist = np.zeros(len(p))
    # Categories must have distinct lengths among correct candidates.
    if len(set(lens[ok])) != ok.sum():
        raise ValueError("Merge correct categories of equal length first.")
    cumulative = 0.0
    for i in sorted(np.flatnonzero(ok), key=lambda j: lens[j]):
        dist[i] = (1 - cumulative) ** k - (1 - cumulative - p[i]) ** k
        cumulative += p[i]
    keep = float(dist.sum())
    return {
        "k": k, "keep_probability": keep,
        "unconditional_selected_probabilities": dist,
        "conditional_selected_probabilities": dist / keep if keep else None,
        "mean_selected_length": float(dist @ lens / keep) if keep else None,
        "mean_generation_tokens_per_question": float(k * (p @ lens)),
        "generation_tokens_per_retained_example": float(k * (p @ lens) / keep)
        if keep else None,
    }


def arora_reward(lengths, correct, alpha=0.4, min_std=1.0):
    """Our explicit batch rule: population std; floor one token; no successes => 0."""
    lens = np.asarray(lengths, float)
    ok = np.asarray(correct, bool)
    if not ok.any():
        return np.zeros(len(lens)), {"mean": None, "std": None, "used_std": None}
    mean, std = float(lens[ok].mean()), float(lens[ok].std(ddof=0))
    used = max(std, min_std)
    z = np.clip((lens - mean) / used, -700, 700)
    reward = ok * (1 - alpha / (1 + np.exp(-z)))
    return reward, {"mean": mean, "std": std, "used_std": used}


def kimi_length_bonus(lengths, correct):
    lens = np.asarray(lengths, float)
    ok = np.asarray(correct, bool)
    if lens.max() == lens.min():
        return np.zeros(len(lens))
    relative = 0.5 - (lens - lens.min()) / (lens.max() - lens.min())
    return np.where(ok, relative, np.minimum(0, relative))


def policy_objective(logits, rewards, reference, beta):
    p = softmax(logits)
    log_ratio = np.log(p / reference)
    return float(p @ rewards - beta * (p @ log_ratio))


def policy_gradient(logits, rewards, reference, beta):
    p = softmax(logits)
    score = rewards - beta * (np.log(p / reference) + 1)
    return p * (score - p @ score)


def fit_policy(rewards, reference, beta=0.15, steps=8000, rate=0.5):
    """Ordinary gradient ascent on six logits; exact KL and full enumeration."""
    logits = np.log(reference).copy()
    optimum = softmax(np.log(reference) + rewards / beta)
    trace = []
    for step in range(steps + 1):
        if step % 1000 == 0:
            trace.append({"step": step, "probabilities": softmax(logits),
                          "objective": policy_objective(logits, rewards, reference, beta)})
        if step < steps:
            logits += rate * policy_gradient(logits, rewards, reference, beta)
    return {"steps": steps, "learning_rate": rate, "beta": beta,
            "probabilities": softmax(logits), "closed_form_probabilities": optimum,
            "objective": policy_objective(logits, rewards, reference, beta),
            "optimal_objective": float(beta * np.log(np.sum(reference * np.exp(rewards / beta)))),
            "trace": trace}


def allocate_budget(costs, values, budget):
    """One budget choice per question type; exact dynamic programming."""
    states = {0: (0.0, [])}
    for row in values:
        new = {}
        for used, (score, choices) in states.items():
            for j, cost in enumerate(costs):
                total = used + cost
                if total <= budget:
                    candidate = (score + row[j], choices + [j])
                    if total not in new or candidate[0] > new[total][0]:
                        new[total] = candidate
        states = new
    if not states:
        raise ValueError("Budget cannot cover the minimum option for every question.")
    used = max(states, key=lambda c: (states[c][0], -c))
    score, choices = states[used]
    return {"used_tokens": used, "indices": choices,
            "allocated_tokens": [costs[j] for j in choices],
            "per_question_success": [values[i][j] for i, j in enumerate(choices)],
            "expected_correct": score, "mean_accuracy": score / len(values)}


def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [plain(v) for v in x]
    return x


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    checks = []
    def check(name, condition):
        checks.append({"name": name, "passed": bool(condition)})
        if not condition:
            raise AssertionError(name)
    g = {}

    mixture = {
        "short": {"easy": [81, 90], "hard": [3, 10]},
        "long": {"easy": [19, 20], "hard": [40, 80]},
    }
    observed, balanced = {}, {}
    for mode, rows in mixture.items():
        observed[mode] = sum(v[0] for v in rows.values()) / sum(v[1] for v in rows.values())
        balanced[mode] = np.mean([a / n for a, n in rows.values()])
    g["question_mix"] = {"counts_correct_total": mixture, "pooled_accuracy": observed,
                         "equal_type_accuracy": balanced}
    check("pooled reversal", observed["long"] < observed["short"])
    check("both within-type improvements", all(
        mixture["long"][t][0] / mixture["long"][t][1] >
        mixture["short"][t][0] / mixture["short"][t][1] for t in ["easy", "hard"]))
    check("balanced improvement 12.5 pp", abs(balanced["long"] - balanced["short"] - .125) < 1e-12)

    rows = [("GSM8K", 95.8, 190.0, 3.1, 91.4, 39.8, 1.6),
            ("Date", 87.0, 172.5, 3.2, 89.7, 31.3, 1.4),
            ("Sports", 93.2, 189.4, 3.6, 97.3, 14.3, 1.0),
            ("Coin flip", 100.0, 135.3, 3.1, 100.0, 18.9, 1.6)]
    g["cod_source_arithmetic"] = [{
        "task": t, "model": "claude-3-5-sonnet-20240620",
        "cot": {"accuracy_percent": a, "output_tokens": n, "latency_seconds": s},
        "cod": {"accuracy_percent": b, "output_tokens": m, "latency_seconds": v},
        "accuracy_change_pp": b - a, "token_reduction_percent": 100 * (1 - m / n),
        "latency_reduction_percent": 100 * (1 - v / s)
    } for t, a, n, s, b, m, v in rows]
    check("CoD GSM8K 4.4 pp lower", abs(g["cod_source_arithmetic"][0]["accuracy_change_pp"] + 4.4) < 1e-12)
    check("CoD sports 4.1 pp higher", abs(g["cod_source_arithmetic"][2]["accuracy_change_pp"] - 4.1) < 1e-12)

    p, lengths, correct = [.2, .3, .5], [200, 800, 500], [1, 1, 0]
    selections = [shortest_correct(p, lengths, correct, k) for k in [1, 2, 4, 8]]
    for row in selections:
        k = row["k"]
        # Independent explicit enumeration of all 3**k candidate tuples.
        dist = np.zeros(3)
        generation_cost = 0.0
        for tup in itertools.product(range(3), repeat=k):
            mass = math.prod(p[j] for j in tup)
            generation_cost += mass * sum(lengths[j] for j in tup)
            valid = [j for j in tup if correct[j]]
            if valid:
                dist[min(valid, key=lambda j: lengths[j])] += mass
        check("selected distribution enumeration k=" + str(k),
              np.allclose(dist, row["unconditional_selected_probabilities"], atol=1e-12))
        check("all candidates counted k=" + str(k),
              abs(generation_cost - row["mean_generation_tokens_per_question"]) < 1e-7)
    easy, hard = 1 - .2 ** 4, 1 - .8 ** 4
    g["shortest_correct"] = {"category_names": ["short correct", "long correct", "wrong"],
        "probabilities": p, "lengths": lengths, "correct": correct, "rows": selections,
        "retention_with_equal_original_type_counts": {
            "k": 4, "easy_single_accuracy": .8, "hard_single_accuracy": .2,
            "easy_retained_probability": easy, "hard_retained_probability": hard,
            "easy_fraction_after_filter": easy / (easy + hard)}}
    check("K4 selected mean 422.144", abs(selections[2]["mean_selected_length"] - 422.144) < 1e-9)

    x, z, y = list("21*43="), list("84+063"), list("=804")
    stages = []
    for removed in [0, 1, 2, 6]:
        target = z[removed:] + y
        stages.append({"removed": removed, "input": x, "target": target,
            "sequence": x + target, "loss_mask": [0] * len(x) + [1] * len(target),
            "first_predicted_token": target[0], "first_prediction_context": x})
    q = math.exp(-4)
    offset = [(1 - q) * q ** j for j in range(6)] + [q ** 6]
    g["implicit_curriculum"] = {
        "stages": stages, "schedule_T": 100, "schedule_delta": 2,
        "schedule": [{"step": t, "removed": min(6, (2 * t) // 100)}
                     for t in [0, 49, 50, 99, 100, 150, 300]],
        "smoothing_lambda": 4, "offset_labels": ["0", "1", "2", "3", "4", "5", ">=6"],
        "offset_probabilities": offset, "probability_any_extra_removal": q,
        "expected_extra_removal_before_cap": q / (1 - q),
        "remove_two_context_for_plus": x,
        "mask_only_two_context_for_plus": x + z[:2],
        "explicit_illustrative_p_plus": {"removed": .2, "masked_only": .8},
        "first_plus_nll": {"removed": -math.log(.2), "masked_only": -math.log(.8)},
    }
    check("reversed multiplication output", 12 * 34 == int("".join(reversed(y[1:]))))
    check("removal distribution normalized", abs(sum(offset) - 1) < 1e-12)
    check("stage lengths", [len(a["target"]) for a in stages] == [10, 9, 8, 4])

    lens, ok = np.array([200, 600, 1000, 1800]), np.array([0, 1, 1, 1])
    ref_mean, ref_acc = float(lens.mean()), float(ok.mean())
    ar, stats = arora_reward(lens, ok)
    bonus = kimi_length_bonus(lens, ok)
    pruner = {str(weight): ref_mean / lens - 1 + weight * (ok - ref_acc)
              for weight in [2, 4]}
    g["relative_length_rewards"] = {
        "lengths": lens, "correct": ok, "reference_mean_length": ref_mean,
        "reference_accuracy": ref_acc, "pruner_lambda_rewards": pruner,
        "kimi_bonus": bonus, "kimi_weight": .4, "kimi_total_rewards": ok + .4 * bonus,
        "arora_alpha": .4, "arora_statistics": stats, "arora_rewards": ar,
        "edge_rules": {"arora_no_correct": arora_reward([200, 600], [0, 0])[0],
                      "arora_zero_std": arora_reward([600, 600], [1, 1])[0],
                      "kimi_equal_length_bonus": kimi_length_bonus([600, 600], [1, 0])},
        "pruner_equal_distribution_example": {
            "reference_lengths": [400, 1200], "probabilities": [.5, .5],
            "reference_mean": 800, "mean_length_reward": .5 * (800 / 400 - 1) + .5 * (800 / 1200 - 1)}}
    check("Kimi exact group bonuses", np.allclose(bonus, [0, .25, 0, -.5]))
    check("Arora correct rewards above .6", np.all(ar[ok.astype(bool)] > .6))
    check("Arora incorrect zero", ar[0] == 0)
    check("Kimi zero range", np.all(kimi_length_bonus([600, 600], [1, 0]) == 0))
    check("Pruner reference mean is not zero expectation",
          abs(g["relative_length_rewards"]["pruner_equal_distribution_example"]["mean_length_reward"] - 1/3) < 1e-12)

    lengths = np.array([200, 600, 1000, 1000, 1400, 2600])
    correct = np.array([1, 1, 0, 1, 1, 1])
    reference = np.array([.1, .15, .1, .3, .25, .1])
    alpha, beta = .001, .15
    policies = []
    for mode, fn in [("Exact", exact_reward), ("Max", max_reward)]:
        for target in [600, 1000, 1800]:
            rewards = fn(lengths, correct, target, alpha)
            fitted = fit_policy(rewards, reference, beta)
            fitted.update({"mode": mode, "target": target, "rewards": rewards,
                          "mean_length": float(fitted["probabilities"] @ lengths),
                          "accuracy": float(fitted["probabilities"] @ correct),
                          "over_budget_probability": float(fitted["probabilities"] @ (lengths > target))})
            policies.append(fitted)
            check(mode + str(target) + " objective gap",
                  0 <= fitted["optimal_objective"] - fitted["objective"] < .002)
            check(mode + str(target) + " probability distance",
                  np.max(np.abs(fitted["probabilities"] - fitted["closed_form_probabilities"])) < .01)
    rewards = exact_reward(lengths, correct, 1000, alpha)
    logits = np.array([.2, -.3, .1, .4, -.1, .2])
    eps = 1e-5
    fd = np.array([(policy_objective(logits + eps * np.eye(6)[i], rewards, reference, beta) -
                    policy_objective(logits - eps * np.eye(6)[i], rewards, reference, beta)) / (2 * eps)
                   for i in range(6)])
    grad = policy_gradient(logits, rewards, reference, beta)
    check("finite difference policy gradient", np.max(np.abs(fd - grad)) < 1e-9)
    g["lcpo_finite_policy"] = {"candidate_labels": list("ABCDEF"), "lengths": lengths,
        "correct": correct, "reference_probabilities": reference, "reference_accuracy": float(reference @ correct),
        "reference_mean_length": float(reference @ lengths), "example_alpha": alpha,
        "paper_exact_alpha": .0003, "beta": beta, "policies": policies,
        "gradient_check": {"logits": logits, "analytic": grad, "finite_difference": fd,
                           "max_error": float(np.max(np.abs(fd - grad)))}}

    lens = np.array([600, 1400])
    actual = np.array([200, 600, 1000, 1000, 1400, 1800, 2600, 3400])
    correct = np.array([1, 1, 1, 0, 1, 0, 1, 1])
    complete = actual <= 1000
    g["length_metrics"] = {
        "cancel_example": {"lengths": lens, "target": 1000,
            "signed_relative_bias": float((lens.mean() - 1000) / 1000),
            "mean_absolute_error": float(np.mean(np.abs(lens - 1000))),
            "mean_absolute_relative_error": float(np.mean(np.abs(lens - 1000)) / 1000),
            "over_budget_rate": float(np.mean(lens > 1000)), "maximum_length": int(lens.max())},
        "hard_cutoff_example": {"original_lengths": actual, "original_correct": correct,
            "cap": 1000, "answer_is_at_end_assumption": True,
            "complete": complete, "served_lengths": np.minimum(actual, 1000),
            "uncapped_accuracy": float(correct.mean()), "capped_accuracy_all_questions": float(np.mean(correct * complete)),
            "mean_served_tokens": float(np.minimum(actual, 1000).mean()),
            "complete_rate": float(complete.mean())},
        "context_budget": {"context_limit": 4096, "prompt": 3000, "answer_reserve": 256,
                           "reasoning_allowance": 4096 - 3000 - 256}}
    check("signed bias cancels", g["length_metrics"]["cancel_example"]["signed_relative_bias"] == 0)
    check("absolute relative error .4", g["length_metrics"]["cancel_example"]["mean_absolute_relative_error"] == .4)
    check("cutoff all-question denominator", g["length_metrics"]["hard_cutoff_example"]["capped_accuracy_all_questions"] == 3/8)

    costs = [200, 600, 1000]
    values = [[.90, .93, .94], [.45, .70, .78], [.10, .35, .65]]
    best = allocate_budget(costs, values, 1800)
    feasible = [(sum(values[i][j] for i, j in enumerate(c)), c)
                for c in itertools.product(range(3), repeat=3)
                if sum(costs[j] for j in c) <= 1800]
    uniform = [600, 600, 600]
    g["budget_allocation"] = {"cost_options": costs, "development_success_curves": values,
        "question_types": ["easy", "medium", "hard"], "budget": 1800, "optimal": best,
        "uniform": {"allocated_tokens": uniform, "used_tokens": sum(uniform),
                    "expected_correct": sum(v[1] for v in values), "mean_accuracy": sum(v[1] for v in values)/3}}
    check("DP matches 27-choice enumeration", abs(best["expected_correct"] - max(feasible)[0]) < 1e-12)
    check("optimal allocation 200/600/1000", best["allocated_tokens"] == [200, 600, 1000])
    check("expected gain .27", abs(best["expected_correct"] - sum(v[1] for v in values) - .27) < 1e-12)

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": .18, "figure.dpi": 150})
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    ks = [v["k"] for v in selections]
    ax[0].plot(ks, [v["mean_selected_length"] for v in selections], "o-", color="#2563a6")
    ax[0].set(xlabel="Candidates generated per question", ylabel="Tokens in selected correct example",
              title="Selected student target gets shorter", xticks=ks)
    ax[1].plot(ks, [v["generation_tokens_per_retained_example"] for v in selections], "o-", color="#d05a22")
    ax[1].set(xlabel="Candidates generated per question", ylabel="Generated tokens / retained example",
              title="Teacher generation cost grows", xticks=ks)
    for a in ax:
        a.set_ylim(bottom=0)
    fig.suptitle("Finite example: p(short correct, long correct, wrong) = (0.2, 0.3, 0.5)")
    fig.savefig(FIG / "shortest-correct-cost.png")
    plt.close(fig)

    xx = np.linspace(0, 2600, 261)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for a, mode, fn in zip(ax, ["Exact", "Max"], [exact_reward, max_reward]):
        a.plot(xx, fn(xx, np.ones_like(xx), 1000, .001), label="Correct", color="#2563a6", linewidth=2)
        a.plot(xx, fn(xx, np.zeros_like(xx), 1000, .001), label="Incorrect", color="#d05a22", linewidth=2)
        a.axvline(1000, color="#777", linestyle="--", linewidth=1)
        a.set(xlabel="Output length (tokens)", ylabel="Reward",
              title=mode + ": target = 1000, alpha = 0.001", ylim=(-1.75, 1.15))
        a.legend()
    fig.savefig(FIG / "length-rewards.png")
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    names, colors = ["Easy", "Medium", "Hard"], ["#2563a6", "#d05a22", "#39856a"]
    for name, color, row in zip(names, colors, values):
        ax[0].plot(costs, row, "o-", color=color, label=name)
    ax[0].set(xlabel="Assigned budget (tokens)", ylabel="Assumed success probability",
              title="Assumed success curves for this example", xticks=costs, ylim=(0, 1.03))
    ax[0].legend()
    positions = np.arange(3)
    ax[1].bar(positions - .18, uniform, width=.36, label="Uniform: E[correct] = 1.98", color="#8796aa")
    ax[1].bar(positions + .18, best["allocated_tokens"], width=.36, label="Adaptive: E[correct] = 2.25", color="#2563a6")
    ax[1].set(xticks=positions, xticklabels=names, ylabel="Assigned budget (tokens)",
              title="Same total budget: 1800 tokens", ylim=(0, 1200))
    ax[1].legend(loc="upper left")
    fig.savefig(FIG / "budget-allocation.png")
    plt.close(fig)

    result = plain({"lesson_id": "reasoning-efficiency", "groups": g, "checks": checks,
        "passed": all(v["passed"] for v in checks),
        "figures": [str(FIG / n) for n in
                    ["shortest-correct-cost.png", "length-rewards.png", "budget-allocation.png"]]})
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"groups": len(g), "checks": len(checks), "passed": result["passed"],
                      "result": str(OUT / "results.json"), "figures": result["figures"]}))


if __name__ == "__main__":
    main()
