"""Executable arithmetic and small program-repair examples for self-correction.
Run: .qa/torch-env/Scripts/python.exe experiments/self_correction_examples.py
The probability tables are constructed examples. The repair candidates are
explicit Python functions, evaluated on separate visible and held-out tests.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/self-correction"
FIG = ROOT / "assets/illustrations/self-correction"
CHECKS = []


def check(name, condition, evidence=None):
    if not bool(condition):
        raise AssertionError((name, evidence))
    CHECKS.append({"name": name, "passed": True, "evidence": evidence})


def transitions(before, after):
    counts = Counter(("C" if a else "W") + ("C" if b else "W")
                     for a, b in zip(before, after))
    n = len(before)
    correct, wrong = sum(before), n - sum(before)
    return {"n": n, "CC": counts["CC"], "CW": counts["CW"],
            "WC": counts["WC"], "WW": counts["WW"],
            "initial_accuracy": correct / n,
            "final_accuracy": sum(after) / n,
            "retention": counts["CC"] / correct if correct else None,
            "repair": counts["WC"] / wrong if wrong else None}


def correction_curve(a, c, r, rounds):
    values = [a]
    for _ in range(rounds):
        values.append(values[-1] * c + (1 - values[-1]) * r)
    return values


def majority_exact(distribution, samples, correct="A"):
    answer = 0.0
    mass = 0.0
    for draws in itertools.product(distribution, repeat=samples):
        weight = math.prod(distribution[x] for x in draws)
        counts = Counter(draws)
        top = max(counts.values())
        winners = [x for x, v in counts.items() if v == top]
        answer += weight * ((1 / len(winners)) if correct in winners else 0)
        mass += weight
    return {"accuracy": answer, "total_probability": mass,
            "tie_rule": "uniform among tied answers"}


def verifier_selection(p, candidates, votes, tpr, fpr):
    """Enumerate iid candidates and independent binary verifier verdicts.
    A candidate's score is its number of positive verdicts. Ties are uniform.
    """
    accuracy = total = 0.0
    for correct in itertools.product([False, True], repeat=candidates):
        prior = math.prod(p if x else 1 - p for x in correct)
        for yes in itertools.product(range(votes + 1), repeat=candidates):
            weight = prior
            for good, k in zip(correct, yes):
                rate = tpr if good else fpr
                weight *= math.comb(votes, k) * rate ** k * (1 - rate) ** (votes - k)
            best = max(yes)
            chosen = [i for i, k in enumerate(yes) if k == best]
            accuracy += weight * sum(correct[i] for i in chosen) / len(chosen)
            total += weight
    return {"accuracy": accuracy, "total_probability": total,
            "candidate_correctness": p, "candidates": candidates,
            "verifications_per_candidate": votes, "true_positive_rate": tpr,
            "false_positive_rate": fpr, "tie_rule": "uniform"}


def pass_at_k(n, correct, k):
    if not (0 <= correct <= n and 0 <= k <= n):
        raise ValueError("Need 0 <= correct <= n and 0 <= k <= n")
    return 1.0 if n - correct < k else 1 - math.comb(n - correct, k) / math.comb(n, k)


def run_program_repair():
    candidates = [
        ("sum_all", lambda values: sum(values), "sum(values)"),
        ("sum_absolute", lambda values: sum(abs(x) for x in values), "sum(abs(x) for x in values)"),
        ("clip_total", lambda values: max(0, sum(values)), "max(0, sum(values))"),
        ("sum_positive", lambda values: sum(x for x in values if x > 0),
         "sum(x for x in values if x > 0)")]
    visible_initial = [([1, 2, 3], 6)]
    visible_expanded = visible_initial + [([-2, 5, 1], 6)]
    heldout = [([-3, -1], 0), ([-10, 3, 4], 7), ([], 0),
               ([0, 5, -2], 5), ([2, 4], 6)]

    def evaluate(function, tests):
        return [{"input": xs, "expected": y, "actual": function(xs),
                 "passed": function(xs) == y} for xs, y in tests]

    def select(tests):
        scored = []
        for i, (name, function, expression) in enumerate(candidates):
            rows = evaluate(function, tests)
            scored.append({"name": name, "expression": expression, "passed": sum(x["passed"] for x in rows),
                           "rows": rows, "index": i})
        # Earlier candidate wins a tie. Held-out tests are not consulted here.
        choice = max(scored, key=lambda x: (x["passed"], -x["index"]))
        return choice, scored

    initial, first_table = select(visible_initial)
    revised, second_table = select(visible_expanded)
    first_eval = evaluate(candidates[initial["index"]][1], heldout)
    final_eval = evaluate(candidates[revised["index"]][1], heldout)
    return {"task": "Sum strictly positive entries; ignore zero and negative entries.",
            "initial_visible_tests": visible_initial, "expanded_visible_tests": visible_expanded,
            "initial_candidate_scores": first_table, "expanded_candidate_scores": second_table,
            "selected_initial": initial["name"], "selected_after_feedback": revised["name"],
            "heldout_initial": first_eval, "heldout_after_feedback": final_eval,
            "heldout_initial_passed": sum(x["passed"] for x in first_eval),
            "heldout_after_feedback_passed": sum(x["passed"] for x in final_eval)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    results = {"setup": {"kind": "constructed examples; exact enumeration where possible",
                        "trained_llm": False, "probability_log_base": "natural"}}
    before = [True] * 80 + [False] * 20
    after = [True] * 68 + [False] * 12 + [True] * 8 + [False] * 12
    all_metrics = transitions(before, after)
    # This is an explicit teaching table of a checker, not a learned classifier.
    flags = {0, 1, 68, *range(80, 92)}
    selective = [after[i] if i in flags else before[i] for i in range(100)]
    gate_metrics = transitions(before, selective)
    rows = [{"id": i, "initial_correct": before[i], "proposed_revision_correct": after[i],
             "checker_requests_revision": i in flags, "final_correct": selective[i]} for i in range(100)]
    results["transition_table"] = {
        "revise_all": all_metrics, "revise_flagged": gate_metrics,
        "checker": {"flagged": len(flags), "initially_wrong_flagged": 12,
                    "initially_correct_flagged": 3, "recall_among_errors": 12 / 20,
                    "false_positive_rate": 3 / 80, "repair_on_flagged_errors": 8 / 12,
                    "harm_on_flagged_correct": 1 / 3},
        "retention_threshold_when_a_0_8_r_0_4": 1 - (1 - 0.8) * 0.4 / 0.8}
    (OUT / "constructed-cohort.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    check("four_cell_counts", [all_metrics[k] for k in ["CC", "CW", "WC", "WW"]] == [68, 12, 8, 12])
    check("global_accuracy_76", math.isclose(all_metrics["final_accuracy"], 0.76))
    check("selective_accuracy_87", math.isclose(gate_metrics["final_accuracy"], 0.87))
    check("selective_counts", [gate_metrics[k] for k in ["CC", "CW", "WC", "WW"]] == [79, 1, 8, 12])
    check("flagged_fifteen", len(flags) == 15)
    check("total_probability_identity", all(math.isclose(m["initial_accuracy"] * m["retention"] +
          (1 - m["initial_accuracy"]) * m["repair"], m["final_accuracy"])
          for m in [all_metrics, gate_metrics]))
    # The site's existing lab default is a=.70, c=.95, r=.40.
    results["existing_lab"] = {"default": {"a": 0.70, "c": 0.95, "r": 0.40,
                                           "after": 0.70 * 0.95 + 0.30 * 0.40},
                               "harm_button": {"a": 0.90, "c": 0.80, "r": 0.30,
                                               "after": 0.90 * 0.80 + 0.10 * 0.30},
                               "perfect_button": {"a": 1, "c": 0.95, "r": 0.40, "after": 0.95}}
    check("lab_default_78_5", math.isclose(results["existing_lab"]["default"]["after"], 0.785))
    check("lab_harm_75", math.isclose(results["existing_lab"]["harm_button"]["after"], 0.75))

    repair, harm, cost = 0.6, 0.1, 0.02
    threshold = (harm + cost) / (repair + harm)
    decisions = [{"error_probability": e, "expected_gain_before_cost": e * repair - (1 - e) * harm,
                  "net_utility_gain": e * repair - (1 - e) * harm - cost,
                  "revise": e > threshold} for e in [0.05, 0.25, 0.75]]
    results["decision_rule"] = {"repair": repair, "harm": harm, "cost_in_correctness_utility": cost,
                                "error_probability_threshold": threshold, "examples": decisions}
    check("gate_expected_gain", np.allclose([x["net_utility_gain"] for x in decisions], [-0.085, 0.055, 0.405]))
    check("gate_threshold", math.isclose(threshold, 6 / 35))
    curve = correction_curve(0.8, 0.85, 0.4, 8)
    equilibrium = 0.4 / (1 - 0.85 + 0.4)
    results["repeated_correction"] = {"initial": 0.8, "constant_retention": 0.85,
                                     "constant_repair": 0.4, "rounds_0_to_8": curve,
                                     "fixed_point": equilibrium}
    check("second_round_74_2", math.isclose(curve[2], 0.742))
    check("fixed_point_8_over_11", math.isclose(equilibrium, 8 / 11))

    strong = verifier_selection(0.7, 2, 1, 0.9, 0.2)
    weak = verifier_selection(0.7, 2, 1, 0.6, 0.4)
    vote = majority_exact({"A": 0.7, "B": 0.3}, 3)
    sequential = correction_curve(0.7, 0.95, 0.4, 2)[-1]
    results["budget_three"] = {
        "cost_definition": {"one_solution_or_revision": 1.0, "one_verification": 0.5,
                            "equal_model_size_assumed": True},
        "iid_binary_answers": {"A_correct": 0.7, "B_wrong": 0.3},
        "three_solution_majority": {"cost": 3, **vote},
        "two_solutions_strong_verifier": {"cost": 2 * (1 + 0.5), **strong},
        "two_solutions_weak_verifier": {"cost": 2 * (1 + 0.5), **weak},
        "initial_plus_two_revisions": {"cost": 3, "retention_each_round": 0.95,
                                       "repair_each_round": 0.4, "accuracy": sequential},
        "oracle_coverage_two_solutions": 1 - (1 - 0.7) ** 2}
    check("majority_78_4", math.isclose(vote["accuracy"], 0.784))
    check("strong_verifier_84_7", math.isclose(strong["accuracy"], 0.847))
    check("weak_verifier_74_2", math.isclose(weak["accuracy"], 0.742))
    check("sequential_83_175", math.isclose(sequential, 0.83175))
    check("verifier_enumeration_normalized", all(math.isclose(x["total_probability"], 1)
                                               for x in [strong, weak, vote]))
    scattered = majority_exact({"A": 0.4, "B": 0.35, "C": 0.25}, 3)
    concentrated = majority_exact({"A": 0.4, "B": 0.6}, 3)
    results["wrong_answer_distribution"] = {"same_initial_accuracy": 0.4,
                                           "scattered_errors": scattered,
                                           "concentrated_errors": concentrated}
    check("scattered_42_2", math.isclose(scattered["accuracy"], 0.422))
    check("concentrated_35_2", math.isclose(concentrated["accuracy"], 0.352))
    answers, eos_probability = ["A", "B", "B"], [0.95, 0.4, 0.4]
    weighted = defaultdict(float)
    for answer, score in zip(answers, eos_probability):
        weighted[answer] += score
    results["verification_weighted_vote"] = {"answers": answers, "p_eos": eos_probability,
                                            "score_by_answer": dict(weighted),
                                            "ordinary_winner": Counter(answers).most_common(1)[0][0],
                                            "weighted_winner": max(weighted, key=weighted.get)}
    check("weighted_vote_can_reverse_majority", results["verification_weighted_vote"]["weighted_winner"] == "A")

    programs = run_program_repair()
    results["program_repair"] = programs
    check("visible_test_changes_selected_candidate",
          programs["selected_initial"] == "sum_all" and programs["selected_after_feedback"] == "sum_positive")
    check("heldout_program_tests", [programs["heldout_initial_passed"],
                                    programs["heldout_after_feedback_passed"]] == [2, 5])

    xor_table = {(a, b): a ^ b for a, b in itertools.product([0, 1], repeat=2)}
    def solve_parity(bits):
        state = bits[0]
        states = []
        for bit in bits[1:]:
            state = xor_table[(state, bit)]
            states.append(state)
        return states
    parity_rows = [{"input": list(bits), "states": solve_parity(bits),
                    "answer": sum(bits) % 2} for bits in itertools.product([0, 1], repeat=6)]
    results["parity"] = {"lookup_rows_for_six_bits": 64, "stage_specific_local_rows": 4 * 5,
                         "shared_xor_unique_rows": 4,
                         "table": [{"left": a, "right": b, "xor": v} for (a, b), v in xor_table.items()],
                         "examples": [x for x in parity_rows if x["input"] in
                                      [[0, 0, 1, 0, 0, 0], [1, 1, 0, 1, 1, 1]]]}
    (OUT / "parity-six-bits.json").write_text(json.dumps(parity_rows, indent=2), encoding="utf-8")
    check("all_64_parity_inputs", all(x["states"][-1] == x["answer"] for x in parity_rows))
    check("shared_rule_all_1024_ten_bit_inputs", all(solve_parity(bits)[-1] == sum(bits) % 2
                                                   for bits in itertools.product([0, 1], repeat=10)))
    old_mix, new_mix, repair_rates = [0.8, 0.2], [0.2, 0.8], [0.9, 0.2]
    results["changing_error_distribution"] = {
        "error_types": ["arithmetic", "unit_conversion"],
        "old_error_mixture": old_mix, "new_error_mixture": new_mix,
        "repair_probability_by_error_type": repair_rates,
        "repair_old": sum(w * r for w, r in zip(old_mix, repair_rates)),
        "repair_new": sum(w * r for w, r in zip(new_mix, repair_rates))}
    check("repair_distribution_shift", np.allclose([results["changing_error_distribution"]["repair_old"],
                                                    results["changing_error_distribution"]["repair_new"]], [0.76, 0.34]))
    base, post_rl = [0.6, 0.6, 0.1, 0.1], [0.9, 0.9, 0.005, 0.005]
    ks = [1, 2, 8, 32, 128, 256]
    coverage = [{"k": k, "base": sum(1 - (1 - p) ** k for p in base) / 4,
                 "post_rl": sum(1 - (1 - p) ** k for p in post_rl) / 4} for k in ks]
    finite = pass_at_k(10, 2, 3)
    results["pass_at_k"] = {
        "base_question_success_probabilities": base, "post_rl_question_success_probabilities": post_rl,
        "iid_draws_within_each_question": True, "coverage": coverage,
        "finite_sample_estimator": {"n": 10, "correct": 2, "k": 3, "value": finite,
                                    "plug_in_iid_estimate": 1 - (1 - 2 / 10) ** 3},
        "uniform_guess_ten_answers_k_32": 1 - 0.9 ** 32,
        "valid_reasoning_probability_0_02_k_32": 1 - 0.98 ** 32}
    check("post_rl_pass_one_higher", coverage[0]["post_rl"] > coverage[0]["base"])
    check("base_pass_32_higher", coverage[3]["base"] > coverage[3]["post_rl"])
    check("finite_pass_k_8_over_15", math.isclose(finite, 8 / 15))
    check("finite_pass_k_enumerated", math.isclose(finite,
          sum(bool({0, 1}.intersection(c)) for c in itertools.combinations(range(10), 3)) / math.comb(10, 3)))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.8, 4.4), constrained_layout=True)
    ax.plot(range(len(curve)), np.array(curve) * 100, marker="o", color="#a44139")
    ax.axhline(100 * equilibrium, linestyle="--", color="#697c8d", label="fixed point 72.73%")
    ax.set(xlabel="Revision rounds", ylabel="Accuracy (%)", ylim=(70, 82),
           title="Repeated revision with constant c=0.85 and r=0.40")
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)
    revision_figure = FIG / "revision-rounds.webp"
    fig.savefig(revision_figure, dpi=160, format="webp")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.8, 4.4), constrained_layout=True)
    chart_ks = np.arange(1, 257)
    for probs, name, color in [(base, "base", "#386b8f"), (post_rl, "post-RL example", "#b66932")]:
        ys = np.mean([1 - (1 - p) ** chart_ks for p in probs], axis=0)
        ax.plot(chart_ks, ys, label=name, color=color, linewidth=2.2)
    ax.set(xlabel="Independent attempts per question (k)", ylabel="At least one success",
           title="Higher pass@1, lower coverage at larger k", xscale="log", ylim=(0.3, 1.02))
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)
    coverage_figure = FIG / "pass-at-k.webp"
    fig.savefig(coverage_figure, dpi=160, format="webp")
    plt.close(fig)
    results["figures"] = [p.relative_to(ROOT).as_posix() for p in [revision_figure, coverage_figure]]
    results["checks"] = CHECKS
    results["passed"] = len(CHECKS)
    results["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2,
                                                allow_nan=False), encoding="utf-8")
    print(json.dumps({"passed": len(CHECKS), "output": str(OUT / "results.json"),
                      "all_revision": all_metrics["final_accuracy"],
                      "selective_revision": gate_metrics["final_accuracy"],
                      "budget_accuracy": [vote["accuracy"], strong["accuracy"], weak["accuracy"], sequential],
                      "pass_at_k": coverage}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
