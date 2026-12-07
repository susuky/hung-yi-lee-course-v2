# %% 1. 用實際 KV heads 算容量
import numpy as np
import json
from collections import Counter
results = {}
layers, query_heads, kv_heads, head_dim, bytes_per_value = 80, 64, 8, 128, 2
per_token = 2 * layers * kv_heads * head_dim * bytes_per_value
rows = [
    {"tokens": length, "bytes": per_token * length,
     "GB": per_token * length / 10**9, "GiB": per_token * length / 2**30}
    for length in (1000, 4096, 32000, 32768)
]
results["kv"] = {"per_token_bytes": per_token, "per_token_KiB": per_token / 1024,
                 "query_to_kv_ratio": query_heads / kv_heads, "rows": rows}
print(json.dumps(results["kv"], indent=2))


# %% 2. 交換三維旋轉的先後順序
def rx(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)

def ry(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)

def r2(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])

v = np.array([0., 0., 1.])
first_y = rx(np.pi/2) @ ry(np.pi/2) @ v
first_x = ry(np.pi/2) @ rx(np.pi/2) @ v
a, b = 0.37, 1.14
relative_error = np.max(np.abs(r2(a).T @ r2(b) - r2(b-a)))
results["rotation"] = {"first_y_then_x": first_y.tolist(), "first_x_then_y": first_x.tolist(),
                       "two_dimensional_relative_identity_max_error": float(relative_error)}
print(json.dumps(results["rotation"], indent=2))


# %% 3. 保留舊 K/V，計算新 query 的 ALiBi 權重
def softmax(values):
    e = np.exp(values - np.max(values))
    return e / e.sum()

alibi = []
for query_position in (2, 3):
    positions = np.arange(query_position + 1)
    logits = np.ones_like(positions, dtype=float) - np.log(2) * (query_position - positions)
    weights = softmax(logits)
    values = 10 * (positions + 1)
    alibi.append({"query_position": query_position, "weights": weights.tolist(),
                  "values": values.tolist(), "output": float(weights @ values)})
results["alibi"] = alibi
print(json.dumps(alibi, indent=2))


# %% 4. 追蹤一整條賦值鏈，再做詞頻聚合
statements = [("A", 7), ("B", "A"), ("D", 9), ("C", "B")]
state = {}
for name, value in statements:
    state[name] = state[value] if isinstance(value, str) else value
all_sevens = [name for name, value in state.items() if value == 7]
counts = Counter("red blue red green blue red".split())
results["tracking_and_aggregation"] = {
    "resolved_values": state, "variables_pointing_to_7": all_sevens,
    "word_counts": dict(counts), "frequency_order": counts.most_common()
}
print(json.dumps(results["tracking_and_aggregation"], indent=2))


# %% 5. 改變過關線，讀取有效長度
lengths = np.array([4096, 8192, 16384, 32768])
scores = np.array([96., 93., 88., 82.])
effective = {}
for threshold in (90., 85.):
    passing = lengths[scores >= threshold]
    effective[str(threshold)] = int(passing.max()) if len(passing) else None
results["effective_length"] = {"tested_lengths": lengths.tolist(), "scores": scores.tolist(),
                              "longest_passing_length": effective}
print(json.dumps(results["effective_length"], indent=2))


# %% 6. 對齊兩種 guidance 係數寫法
positive = np.array([2., 1.])
reference = np.array([1., 2.])
guidance = []
for strength in (0., 1., 2.):
    left = (1 + strength) * positive - strength * reference
    right = reference + (1 + strength) * (positive - reference)
    guidance.append({"lambda": strength, "g": 1 + strength,
                     "logits": left.tolist(), "probabilities": softmax(left).tolist(),
                     "two_formulas_max_error": float(np.max(np.abs(left-right)))})
results["guidance"] = guidance
print(json.dumps(guidance, indent=2))


if __name__ == "__main__":
    print(json.dumps(results, ensure_ascii=False, indent=2))
