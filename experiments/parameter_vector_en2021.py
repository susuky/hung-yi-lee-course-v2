"""Reproduce the English-2021 parameter-order and date-window examples.

Run from the project root:
    python experiments/parameter_vector_en2021.py
The 2->3->1 network is the existing neural-network-modeling worked example.
"""
from datetime import date
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/parameter-vector-en2021"

def initial_state():
    return (
        np.array([[1., -1.], [.5, 1.], [-1., 2.]]),
        np.array([0., -.5, -3.]),
        np.array([2., -1., 1.]),
        .5,
    )

def evaluate(state, x=np.array([1., 2.]), target=1.):
    W, b, c, beta = state
    r = W @ x + b
    a = 1. / (1. + np.exp(-r))
    prediction = float(c @ a + beta)
    error = prediction - target
    delta = error * c * a * (1. - a)
    gradients = (np.outer(delta, x), delta, error * a, error)
    values = {
        "input": x.tolist(), "target": target,
        "preactivation": r.tolist(), "activation": a.tolist(),
        "prediction": prediction, "error": error,
        "loss": float(.5 * error ** 2),
    }
    return values, gradients

def pack(state, order="C"):
    W, b, c, beta = state
    return np.concatenate((W.ravel(order=order), b, c, [beta]))

def unpack(theta, order="C"):
    return theta[:6].reshape((3, 2), order=order), theta[6:9], theta[9:12], float(theta[12])

def parameter_names(order="C"):
    names = np.array([["W11", "W12"], ["W21", "W22"], ["W31", "W32"]])
    return names.ravel(order=order).tolist() + ["b1", "b2", "b3", "c1", "c2", "c3", "beta"]

def readable(state):
    W, b, c, beta = state
    return {"W": W.tolist(), "b": b.tolist(), "c": c.tolist(), "beta": float(beta)}

def experiment():
    state = initial_state()
    before, gradients = evaluate(state)
    eta = .1
    cases = {}
    for order in ["C", "F"]:
        theta = pack(state, order)
        gradient = pack(gradients, order)
        updated = unpack(theta - eta * gradient, order)
        after, _ = evaluate(updated)
        cases[order] = {
            "names": parameter_names(order),
            "theta": theta.tolist(), "gradient": gradient.tolist(),
            "updated": readable(updated), "after": after,
        }
    # Deliberate mismatch: parameter slots use rows, gradient slots use columns.
    wrong = unpack(pack(state, "C") - eta * pack(gradients, "F"), "C")
    wrong_after, _ = evaluate(wrong)
    permutation = [parameter_names("C").index(name) for name in parameter_names("F")]
    scalar_rows = []
    for i, name in enumerate(parameter_names("C")):
        scalar_rows.append({
            "name": name, "initial": float(pack(state)[i]),
            "gradient": float(pack(gradients)[i]),
            "updated": float(pack(unpack(
                np.array(cases["C"]["theta"]) - eta * np.array(cases["C"]["gradient"])
            ))[i]),
        })
    count_days = (date(2020, 12, 31) - date(2017, 1, 1)).days + 1
    return {
        "purpose": "One existing 13-parameter network, two consistent flatten orders, one deliberate mismatch.",
        "learning_rate": eta, "before": before, "initial_state": readable(state),
        "analytic_gradients": readable(gradients),
        "orders": cases, "F_from_C_zero_based_indices": permutation,
        "same_update_max_abs_difference": float(np.max(np.abs(
            pack(unpack(np.array(cases["C"]["theta"]) - eta * np.array(cases["C"]["gradient"]), "C")) -
            pack(unpack(np.array(cases["F"]["theta"]) - eta * np.array(cases["F"]["gradient"]), "F"))
        ))),
        "mismatched": {"updated": readable(wrong), "after": wrong_after},
        "scalar_updates_in_C_order": scalar_rows,
        "calendar_example": {
            "assumption": "One observation per calendar day; both lag inputs and targets remain inside this inclusive interval.",
            "start": "2017-01-01", "end": "2020-12-31",
            "days_inclusive": count_days,
            "supervised_rows": {str(lag): count_days - lag for lag in [1, 7, 28, 56]},
        },
        "lecture_batch_examples": [
            {"N": 10000, "B": 10, "updates_per_epoch": 1000},
            {"N": 1000, "B": 100, "updates_per_epoch": 10},
        ],
    }

def main():
    result = experiment()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "initial_loss": result["before"]["loss"],
        "row_order_loss": result["orders"]["C"]["after"]["loss"],
        "column_order_loss": result["orders"]["F"]["after"]["loss"],
        "mismatched_loss": result["mismatched"]["after"]["loss"],
        "same_update_max_abs_difference": result["same_update_max_abs_difference"],
        "calendar_example": result["calendar_example"],
    }, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
