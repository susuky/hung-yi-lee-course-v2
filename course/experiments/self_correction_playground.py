"""Editable self-correction and four-state sequence-sampling examples.
Run from the project root:
.qa/torch-env/Scripts/python.exe -m experiments.self_correction_playground
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from experiments.self_correction_examples import (
    correction_curve, transitions, verifier_selection, pass_at_k
)

def main():
    before = [True] * 80 + [False] * 20
    proposed = [True] * 68 + [False] * 12 + [True] * 8 + [False] * 12
    flags = {0, 1, 68, *range(80, 92)}
    selected = [proposed[i] if i in flags else before[i] for i in range(100)]
    initial_accuracy, retention, repair = 0.8, 0.85, 0.4
    candidate_accuracy, tpr, fpr = 0.7, 0.9, 0.2
    joint = np.array([0.45, 0.05, 0.25, 0.25], dtype=float)
    joint /= joint.sum()
    alpha = 2.0

    power = joint ** alpha
    power /= power.sum()
    table = joint.reshape(2, 2)
    prefix = table.sum(axis=1)
    conditional = table / prefix[:, None]
    tempered_prefix = prefix ** alpha
    tempered_prefix /= tempered_prefix.sum()
    tempered_conditional = conditional ** alpha
    tempered_conditional /= tempered_conditional.sum(axis=1, keepdims=True)
    token_temperature = (tempered_prefix[:, None] * tempered_conditional).reshape(-1)

    count = len(joint)
    proposal = np.full((count, count), 1 / count)
    transition = np.zeros_like(proposal)
    acceptance = np.zeros_like(proposal)
    for i in range(count):
        for j in range(count):
            acceptance[i, j] = min(
                1.0, joint[j] ** alpha * proposal[j, i]
                / (joint[i] ** alpha * proposal[i, j]))
            if i != j:
                transition[i, j] = proposal[i, j] * acceptance[i, j]
        transition[i, i] = 1 - transition[i].sum()
    after = power @ transition
    flux = power[:, None] * transition
    checks = {
        "transition_rows_sum_to_one": bool(np.allclose(transition.sum(axis=1), 1)),
        "power_is_stationary": bool(np.allclose(after, power)),
        "detailed_balance": bool(np.allclose(flux, flux.T)),
        "both_sampling_distributions_normalized": bool(
            np.isclose(power.sum(), 1) and np.isclose(token_temperature.sum(), 1)),
    }
    if not all(checks.values()):
        raise AssertionError(checks)
    result = {
        "selected_correction": transitions(before, selected),
        "repeated_correction": correction_curve(initial_accuracy, retention, repair, 8),
        "two_candidate_verifier": verifier_selection(candidate_accuracy, 2, 1, tpr, fpr),
        "finite_pass_at_k": {"n": 10, "correct": 2, "k": 3, "value": pass_at_k(10, 2, 3)},
        "power_sampling": {
            "sequence_labels": ["A0", "A1", "B0", "B1"],
            "base_joint": joint.tolist(), "alpha": alpha,
            "global_power": power.tolist(), "token_temperature": token_temperature.tolist(),
            "prefix_A_global": float(power[:2].sum()),
            "prefix_A_token_temperature": float(token_temperature[:2].sum()),
            "proposal": proposal.tolist(), "acceptance": acceptance.tolist(),
            "transition": transition.tolist(), "stationary_after_one_step": after.tolist(),
            "stationary_max_error": float(np.abs(after - power).max()),
            "detailed_balance_max_error": float(np.abs(flux - flux.T).max()),
        },
        "checks": checks,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    output = Path(__file__).resolve().parents[1] / "experiments/output/self-correction/playground.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
