"""用標準 Python 重現講義中的 attention、RoPE 與 KV 計算。
執行：.venv\\Scripts\\python.exe experiments\\attention_lab.py
"""
from __future__ import annotations
import json
import math
from pathlib import Path

def softmax(scores):
    maximum = max(scores)
    exp_values = [math.exp(x - maximum) for x in scores]
    total = sum(exp_values)
    return [x / total for x in exp_values]

def weighted_sum(weights, values):
    return [sum(w * v[j] for w, v in zip(weights, values)) for j in range(len(values[0]))]

def streaming_attention(scores, values, block_size):
    maximum, denominator = -math.inf, 0.0
    numerator = [0.0] * len(values[0])
    trace = []
    for start in range(0, len(scores), block_size):
        stop = min(start + block_size, len(scores))
        new_maximum = max(maximum, max(scores[start:stop]))
        scale = math.exp(maximum - new_maximum)
        weights = [math.exp(x - new_maximum) for x in scores[start:stop]]
        denominator = denominator * scale + sum(weights)
        part = weighted_sum(weights, values[start:stop])
        numerator = [old * scale + new for old, new in zip(numerator, part)]
        maximum = new_maximum
        trace.append({"start": start, "stop": stop, "m": maximum,
                      "l": denominator, "u": numerator[:]})
    return [x / denominator for x in numerator], trace

def rotate(vector, angle):
    x, y = vector
    c, s = math.cos(angle), math.sin(angle)
    return [c*x-s*y, s*x+c*y]

def dot(a, b):
    return sum(x*y for x, y in zip(a, b))

def main():
    query = [1.0, 0.0]
    keys = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    values = [[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]]
    weights = softmax([dot(query, key) / math.sqrt(2) for key in keys])
    scores, scalar_values = [1.0, 2.0, 3.0, 4.0], [[2.0], [0.0], [4.0], [1.0]]
    reference = weighted_sum(softmax(scores), scalar_values)
    chunks = {}
    for size in [1, 2, 4]:
        result, trace = streaming_attention(scores, scalar_values, size)
        error = max(abs(a-b) for a,b in zip(result, reference))
        if error > 1e-12:
            raise AssertionError(f"streaming size {size}: {error}")
        chunks[str(size)] = {"output": result, "max_error": error, "trace": trace}
    # 大logit檢查數值穩定性；正負值檢查累積向量方向。
    extreme_scores = [1000.0, 999.0, -1000.0, 998.0]
    extreme_values = [[2.0, -3.0], [-4.0, 2.0], [100.0, 100.0], [1.0, 5.0]]
    expected = weighted_sum(softmax(extreme_scores), extreme_values)
    got, _ = streaming_attention(extreme_scores, extreme_values, 2)
    extreme_error = max(abs(a-b) for a,b in zip(expected, got))
    if extreme_error > 1e-12:
        raise AssertionError(f"large-logit example: {extreme_error}")
    q, k, theta = [0.7, -0.4], [1.2, 0.3], 0.31
    before = dot(rotate(q, 3*theta), rotate(k, 8*theta))
    after = dot(rotate(q, 103*theta), rotate(k, 108*theta))
    if abs(before-after) > 1e-12:
        raise AssertionError("RoPE common-shift identity failed")
    report = {
        "attention": {"weights": weights, "output": weighted_sum(weights, values),
                      "changed_value_output": weighted_sum(weights, [[4,0],[0,2],[1,1]])},
        "streaming_softmax": {"scores": scores, "values": scalar_values,
                             "reference": reference, "chunks": chunks, "large_logits_error": extreme_error},
        "rope": {"q": q, "k": k, "theta": theta, "before": before, "after_shift_100": after,
                 "absolute_difference": abs(before-after)},
        "kv_cache": {"layers": 32, "kv_heads": 8, "head_dim": 128, "bytes_per_number": 2,
                     "tokens": 8192, "batch": 1, "bytes": 2*32*8*128*2*8192,
                     "gib": (2*32*8*128*2*8192)/(1024**3)}
    }
    target = Path(__file__).resolve().parents[1] / "data" / "experiments.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
if __name__ == "__main__":
    main()
