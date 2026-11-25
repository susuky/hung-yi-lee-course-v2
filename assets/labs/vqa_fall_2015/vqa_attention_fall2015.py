"""Ask, Attend and Answer (2015 v1): explicit spatial-attention calculations.

Q = V.T @ WQ.  First-hop word attention takes the maximum over words at
each spatial location.  The second-hop key shares WE with the first-hop
value; WE2 supplies the second-hop value.  All vectors in the equations
are columns, while S and V store one location/word per row.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import numpy as np


ARRAYS = ("S", "V", "WQ", "WA", "WE", "WE2", "WP", "BP")
TRAINABLE = ("V", "WQ", "WA", "WE", "WE2", "WP", "BP")


def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


def softmax_pullback(p, incoming):
    return p * (incoming - p @ incoming)


def forward(config, first="word", hops=2):
    S, V, WQ, WA, WE, WE2, WP, BP = [
        np.asarray(config[k], dtype=float) for k in ARRAYS
    ]
    Q = V.T @ WQ
    A, E = S @ WA, S @ WE
    word_scores = V @ A.T
    word_winner = np.argmax(word_scores, axis=0)
    ordered = np.sort(word_scores, axis=0)
    word_gap = ordered[-1] - ordered[-2] if len(V) > 1 else None
    scores1 = A @ Q if first == "sentence" else word_scores.max(axis=0)
    alpha1 = softmax(scores1)
    read1 = E.T @ alpha1
    O1 = Q + read1
    E2, scores2, alpha2, read2, O2 = None, None, None, None, None
    O = O1
    if hops == 2:
        E2 = S @ WE2
        scores2 = E @ O1
        alpha2 = softmax(scores2)
        read2 = E2.T @ alpha2
        O2 = O1 + read2
        O = O2
    logits = WP @ O + BP
    probability = softmax(logits)
    target = int(config["target"])
    loss = float(np.max(logits) + np.log(np.exp(logits - np.max(logits)).sum()) - logits[target])
    return dict(first=first, hops=hops, Q=Q, A=A, E=E,
                word_scores=word_scores, word_winner_zero_based=word_winner,
                word_max_gap=word_gap, scores1=scores1, alpha1=alpha1,
                read1=read1, O1=O1, E2=E2, scores2=scores2,
                alpha2=alpha2, read2=read2, O2=O2, final_state=O,
                logits=logits, probability=probability, target=target,
                prediction_zero_based=int(np.argmax(probability)), loss=loss)


def backward(config, f):
    S, V, WQ, WA, WE, WE2, WP, BP = [
        np.asarray(config[k], dtype=float) for k in ARRAYS
    ]
    g = {k: np.zeros_like(np.asarray(config[k], dtype=float)) for k in ARRAYS}
    gz = f["probability"].copy()
    gz[f["target"]] -= 1
    g["WP"] = np.outer(gz, f["final_state"])
    g["BP"] = gz
    gO = WP.T @ gz
    gO1 = gO.copy()
    gE_key = np.zeros_like(f["E"])
    intermediate = {"logits": gz, "final_state": gO}
    if f["hops"] == 2:
        gE2 = np.outer(f["alpha2"], gO)
        ga2 = f["E2"] @ gO
        gc2 = softmax_pullback(f["alpha2"], ga2)
        gE_key = np.outer(gc2, f["O1"])
        gO1 += f["E"].T @ gc2
        g["WE2"] = S.T @ gE2
        g["S"] += gE2 @ WE2.T
        intermediate.update(alpha2=ga2, scores2=gc2, E2=gE2,
                            E_as_second_key=gE_key)
    gQ = gO1.copy()
    gE_value = np.outer(f["alpha1"], gO1)
    gE = gE_value + gE_key
    ga1 = f["E"] @ gO1
    gc1 = softmax_pullback(f["alpha1"], ga1)
    if f["first"] == "sentence":
        gA = np.outer(gc1, f["Q"])
        gQ += f["A"].T @ gc1
    else:
        gwords = np.zeros_like(f["word_scores"])
        gwords[f["word_winner_zero_based"], np.arange(len(S))] = gc1
        gA = gwords.T @ V
        g["V"] += gwords @ f["A"]
        intermediate["word_scores"] = gwords
    g["WA"] = S.T @ gA
    g["WE"] = S.T @ gE
    g["S"] += gA @ WA.T + gE @ WE.T
    g["V"] += np.outer(WQ, gQ)
    g["WQ"] = V @ gQ
    intermediate.update(O1=gO1, Q=gQ, A=gA, E=gE,
                        E_as_first_value=gE_value, alpha1=ga1, scores1=gc1,
                        WE_first_value=S.T @ gE_value,
                        WE_second_key=S.T @ gE_key)
    return {"parameters_and_inputs": g, "intermediate": intermediate}


def step(config, first, hops):
    before = forward(config, first, hops)
    gradient = backward(config, before)
    after_config = deepcopy(config)
    for k in TRAINABLE:
        after_config[k] = np.asarray(config[k], float) - config["eta"] * gradient["parameters_and_inputs"][k]
    after = forward(after_config, first, hops)
    return dict(input=deepcopy(config), before=before, gradients=gradient,
                updated=after_config, after=after,
                update_rule="one simultaneous SGD step; S held fixed; all other arrays updated",
                word_tie_rule="smallest word index among exact maxima; the supplied examples have unique word maxima")


def source_arithmetic():
    rows = [[".2", ".3", "0", ".1", ".5", ".8"],
            ["0", ".7", "0", ".4", "0", ".3"],
            [".1", ".3", ".5", ".1", ".9", ".6"],
            [".3", ".8", "0", ".4", ".2", ".1"],
            [".6", ".3", ".4", ".8", "0", "0"]]
    exact = [[Fraction(v) for v in row] for row in rows]
    sums = [sum(col) for col in zip(*exact)]
    means = [s / len(rows) for s in sums]
    sizes = [20, 64, 64, 2]
    keras = [(a + 1) * b for a, b in zip(sizes[:-1], sizes[1:])]
    names = ["what brand", "are", "is the", "is there", "what sport", "does", "which", "what type", "what are", "what color", "do", "what time", "who", "is this", "what is", "what kind", "why", "where", "how many", "what does", "what animal", "others"]
    bow = ["37.11", "72.73", "70.64", "84.63", "80.98", "75.83", "40.93", "38.43", "37.59", "50.54", "74.88", "17.5", "20.4", "73.09", "32.85", "37.61", "17.64", "27.3", "38.82", "26.76", "50.36", "52.44"]
    two = ["34.91", "73.39", "71.56", "83.84", "81.85", "74.49", "40.46", "37.06", "39.54", "52.23", "74.26", "19.1", "22.69", "74.88", "34.78", "40.87", "20.99", "29.81", "38.62", "24.7", "55.36", "54.28"]
    differences = [Fraction(b) - Fraction(a) for a, b in zip(bow, two)]
    return {
        "lecture_five_vectors": {"tokens": ["Is", "this", "person", "dancing", "?"],
            "vectors": rows, "printed_output": [".3", ".4", ".5", ".7", ".3", ".5"],
            "sum_exact": [str(s) for s in sums], "mean_exact": [str(s) for s in means],
            "sum": [float(s) for s in sums], "mean": [float(s) for s in means],
            "source_pages": [20, 24]},
        "keras_example": {"sizes": sizes, "per_layer_parameters": keras, "total_parameters": sum(keras), "source_page": 42},
        "attention_question_table": {"source_page": 9, "names": names,
            "img_bow": [float(x) for x in bow], "two_hop": [float(x) for x in two],
            "difference_pp_exact": [str(x) for x in differences],
            "difference_pp": [float(x) for x in differences],
            "improved_types": sum(x > 0 for x in differences),
            "decreased_types": sum(x < 0 for x in differences)},
        "absolute_position": {"images": 4, "questions_per_image": 4,
            "gold_yes": [[int(i == q) for q in range(4)] for i in range(4)],
            "always_no_correct": 12, "pairs": 16, "always_no_accuracy": .75,
            "position_aware_correct": 16, "position_aware_accuracy": 1.0},
    }


def run(config):
    return plain({"version": "2015-11-17 arXiv v1, equations 1-12",
                  "cases": {"sentence_one_hop": step(config, "sentence", 1),
                            "word_one_hop": step(config, "word", 1),
                            "word_two_hop": step(config, "word", 2)},
                  "source_arithmetic": source_arithmetic()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    out = run(config)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, case in out["cases"].items():
        print(name, "loss", case["before"]["loss"], "->", case["after"]["loss"],
              "prediction", case["before"]["prediction_zero_based"], "->", case["after"]["prediction_zero_based"])


if __name__ == "__main__":
    main()
