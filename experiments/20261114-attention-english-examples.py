"""Numerical companions to the English 2021 self-attention lectures.
Run from the course project root: python experiments/20261114-attention-english-examples.py
All examples are deterministic constructions; no training data or packages are needed.
"""
import json
import math
from pathlib import Path


def softmax(xs):
    shifted = [math.exp(x - max(xs)) for x in xs]
    total = sum(shifted)
    return [x / total for x in shifted]


def weighted(weights, values):
    return sum(w * v for w, v in zip(weights, values))


def variants(scores, values):
    relu = [max(0.0, x) for x in scores]
    total = sum(relu)
    normalized_relu = [x / total for x in relu] if total > 0 else None
    weights = {
        "softmax": softmax(scores),
        "relu": relu,
        "normalized_relu": normalized_relu,
    }
    return {
        "scores": scores,
        "values": values,
        "weights": weights,
        "outputs": {k: weighted(w, values) if w is not None else None
                    for k, w in weights.items()},
        "weight_sums": {k: sum(w) if w is not None else None
                        for k, w in weights.items()},
    }


def attention_scalar_values(queries, keys, values):
    scale = math.sqrt(len(queries[0]))
    scores = [[sum(a * b for a, b in zip(q, k)) / scale
               for k in keys] for q in queries]
    weights = [softmax(row) for row in scores]
    return {"scores": scores, "weights": weights,
            "outputs": [weighted(row, values) for row in weights]}


def uniform_graph(allowed, values):
    weights = [[float(x) / sum(row) for x in row] for row in allowed]
    return {"allowed": allowed, "weights": weights,
            "values": values, "outputs": [weighted(row, values) for row in weights]}


def self_attention_1d(values):
    return attention_scalar_values([[v] for v in values], [[v] for v in values], values)


def main():
    scores, values = [2.0, 0.0, -1.0], [2.0, 8.0, -4.0]
    root2 = math.sqrt(2.0)
    direction = attention_scalar_values(
        [[1.0, 0.0], [0.0, 1.0]],
        [[0.0, root2], [2.0 * root2, 0.0]],
        [10.0, 20.0],
    )
    symmetric_scores = [[1.0, 0.0], [0.0, 2.0]]
    symmetric_weights = [softmax(row) for row in symmetric_scores]
    count_examples = []
    for n in [2, 4, 8]:
        a = self_attention_1d([3.0] * n)
        count_examples.append({"n": n, "one_query_weights": a["weights"][0],
                               "one_output": a["outputs"][0],
                               "mean": sum(a["outputs"]) / n, "sum": sum(a["outputs"])})
    duplicates = {}
    for name, vals in [
        ("original", [1.0, 3.0]),
        ("duplicate_every_item", [1.0, 3.0, 1.0, 3.0]),
        ("duplicate_only_three", [1.0, 3.0, 3.0]),
    ]:
        a = self_attention_1d(vals)
        a["input"] = vals
        a["mean"] = sum(a["outputs"]) / len(vals)
        a["sum"] = sum(a["outputs"])
        duplicates[name] = a
    length = []
    for n in [4, 8]:
        d, dk, dv, dout = 4, 2, 3, 4
        qkv_params = d * (2 * dk + dv)
        out_params = dv * dout
        projection_multiplies = n * qkv_params
        score_multiplies = n * n * dk
        mixture_multiplies = n * n * dv
        output_multiplies = n * out_params
        length.append({
            "n": n, "d": d, "dk": dk, "dv": dv, "dout": dout,
            "qkv_parameters": qkv_params, "output_parameters": out_params,
            "all_parameters": qkv_params + out_params,
            "qkv_elements": n * (2 * dk + dv), "score_elements": n * n,
            "score_fp32_bytes": 4 * n * n,
            "projection_multiplications": projection_multiplies,
            "score_multiplications": score_multiplies,
            "mixture_multiplications": mixture_multiplies,
            "output_multiplications": output_multiplies,
            "total_multiplications": (projection_multiplies + score_multiplies +
                                      mixture_multiplies + output_multiplies),
        })
    forward = [[True, False, False], [True, True, False], [False, True, True]]
    reverse = [list(col) for col in zip(*forward)]
    result = {
        "definition": "Rows are queries, columns are keys; a positive edge j -> i lets i read j.",
        "weight_variants": {
            "original": variants(scores, values),
            "all_scores_plus_3": variants([s + 3 for s in scores], values),
            "all_pairs_duplicated": variants(scores + scores, values + values),
            "negative_scores": variants([-1.0, -2.0, -3.0], values),
        },
        "direction": direction,
        "symmetric_logits": {"scores": symmetric_scores, "weights": symmetric_weights},
        "length_and_parameters": length,
        "same_value_counting": count_examples,
        "duplicate_sets": duplicates,
        "directed_graph": {
            "forward": uniform_graph(forward, [2.0, 4.0, 8.0]),
            "reverse": uniform_graph(reverse, [2.0, 4.0, 8.0]),
        },
    }
    output = Path("experiments/output/20261114-attention-english/results.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
