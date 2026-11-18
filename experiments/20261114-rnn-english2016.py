# %% functions
from pathlib import Path
import json
import math

ROOT = Path.cwd()
if ROOT.name in {"notebooks", "experiments"}:
    ROOT = ROOT.parent
OUT = ROOT / "experiments" / "output" / "20261114-rnn-english2016"
OUT.mkdir(parents=True, exist_ok=True)
results = {}

def sigmoid(value):
    return 1.0 / (1.0 + math.exp(-value))

def linear_rnn(inputs, initial=None, valid=None):
    h = list(initial) if initial is not None else [0.0, 0.0]
    flags = list(valid) if valid is not None else [True] * len(inputs)
    rows = []
    for index, (x, use_step) in enumerate(zip(inputs, flags), 1):
        before = h[:]
        total = sum(x) + sum(before)
        proposed = [total, total]
        if use_step:
            h = proposed
        y = [sum(h), sum(h)]
        rows.append({"t": index, "x": list(x), "valid": use_step,
                     "h_before": before, "proposed_h": proposed,
                     "h": h[:], "y": y})
    return rows

def scalar_pass(inputs, alpha=0.5, backward=False):
    state = 0.0
    output = [0.0] * len(inputs)
    indices = range(len(inputs) - 1, -1, -1) if backward else range(len(inputs))
    for index in indices:
        state = inputs[index] + alpha * state
        output[index] = state
    return output

def manual_lstm(inputs, hard_gates=False):
    state = 0.0
    rows = []
    for t, (number, write, read) in enumerate(inputs, 1):
        if hard_gates:
            i = float(write == 1)
            f = float(write != -1)
            o = float(read == 1)
        else:
            i = sigmoid(100 * write - 10)
            f = sigmoid(100 * write + 10)
            o = sigmoid(100 * read - 10)
        before = state
        state = f * state + i * number
        rows.append({"t": t, "x": [number, write, read],
                     "i": i, "f": f, "o": o,
                     "c_before": before, "c": state, "h": o * state})
    return rows

def show(title, value):
    print(title)
    print(json.dumps(value, ensure_ascii=False, indent=2))

print("共用函式已載入；所有狀態更新均由下方 cells 實際計算。")


# %% shared-parameters
d, H, K = 3, 2, 4
parts = {"W_x": H*d, "W_h": H*H, "b_h": H,
         "W_y": K*H, "b_y": K}
parameters = sum(parts.values())
sequence_rows = [
    {"T": T, "parameters": parameters, "all_h_elements": T*H,
     "linear_multiplications": T*(H*d + H*H + K*H)}
    for T in [3, 30]
]
second_layer = H*H + H*H + H
results["shared_parameters"] = {
    "d": d, "H": H, "K": K, "parts": parts,
    "sequence_rows": sequence_rows,
    "second_hidden_layer_added_parameters": second_layer,
    "two_layer_total": parameters + second_layer,
}
show("權重與當次計算量", results["shared_parameters"])


# %% boundaries
inputs = [[1, 1], [1, 1], [2, 2]]
full = linear_rnn(inputs)
first_chunk = linear_rnn(inputs[:2])
carried_chunk = linear_rnn(inputs[2:], initial=first_chunk[-1]["h"])
reset_chunk = linear_rnn(inputs[2:])
padded = inputs + [[0, 0], [0, 0]]
unmasked = linear_rnn(padded)
masked = linear_rnn(padded, valid=[True, True, True, False, False])
new_sentence_reset = linear_rnn([[1, 1]])
new_sentence_carry = linear_rnn([[1, 1]], initial=full[-1]["h"])
results["boundaries"] = {
    "inputs": inputs, "full": full, "first_chunk": first_chunk,
    "carried_chunk": carried_chunk, "reset_chunk": reset_chunk,
    "unmasked_padding": unmasked, "masked_padding": masked,
    "new_sentence_reset": new_sentence_reset,
    "new_sentence_carry": new_sentence_carry,
}
show("每種接法的 hidden state", {
    "full": [r["h"] for r in full],
    "chunk_carry_final": carried_chunk[-1]["h"],
    "chunk_reset_final": reset_chunk[-1]["h"],
    "unmasked_padding": [r["h"] for r in unmasked],
    "masked_padding": [r["h"] for r in masked],
    "new_sentence_reset": new_sentence_reset[-1]["h"],
    "new_sentence_carry": new_sentence_carry[-1]["h"],
})


# %% feedback
hidden_candidates = [[2.0, 1.0], [1.0, 2.0]]
feedback_rows = []
for h in hidden_candidates:
    y = sum(h)
    feedback_rows.append({"previous_h": h, "previous_y": y,
                          "elman_next_h": h[:],
                          "jordan_next_h": [y, y]})
results["feedback"] = {
    "rows": feedback_rows,
    "recurrent_weight_counts_H4_K2": {"Elman": 4*4, "Jordan": 4*2},
}
show("兩種回傳路徑", results["feedback"])


# %% bidirectional
inputs = [1.0, 2.0, 3.0]
changed = [1.0, 2.0, 9.0]
forward = scalar_pass(inputs)
backward = scalar_pass(inputs, backward=True)
changed_forward = scalar_pass(changed)
changed_backward = scalar_pass(changed, backward=True)
pairs = [[f, b] for f, b in zip(forward, backward)]
changed_pairs = [[f, b] for f, b in zip(changed_forward, changed_backward)]
results["bidirectional"] = {
    "inputs": inputs, "forward": forward, "backward_aligned": backward,
    "pairs": pairs, "readout_weights": [1, -1],
    "readout": [f-b for f, b in pairs],
    "changed_inputs": changed, "changed_pairs": changed_pairs,
    "changed_readout": [f-b for f, b in changed_pairs],
}
show("雙向狀態及輸出", results["bidirectional"])


# %% exact-gates
course_inputs = [
    [1, 0, 0], [3, 1, 0], [2, 0, 0],
    [4, 1, 0], [2, 0, 0], [1, 0, 1],
    [3, -1, 0], [6, 1, 0], [1, 0, 1],
]
exact = manual_lstm(course_inputs)
rounded = manual_lstm(course_inputs, hard_gates=True)
sigmoid_values = {str(z): sigmoid(z) for z in [-90, -10, 0, 10, 90]}
results["exact_gates"] = {
    "sigmoid": sigmoid_values,
    "exact": exact, "hard_gate_approximation": rounded,
    "max_c_difference": max(abs(a["c"]-b["c"]) for a,b in zip(exact,rounded)),
}
show("sigmoid 值", sigmoid_values)
print("t | x | c_exact | h_exact | c_0/1 | h_0/1")
for a,b in zip(exact, rounded):
    print(f'{a["t"]} | {a["x"]} | {a["c"]:.9f} | {a["h"]:.9f} | {b["c"]:.0f} | {b["h"]:.0f}')
print("最大 cell state 差異", results["exact_gates"]["max_c_difference"])


# %% soft-gates
previous, candidate = 2.0, 0.8
i, f, o = 0.25, 0.9, 0.1
c = f*previous + i*candidate
h = o*math.tanh(c)
retention = [
    {"f": keep, "steps": steps, "remaining_fraction": keep**steps}
    for keep, steps in [(0.9,10),(0.9,100),(0.99,100),(0.999,100)]
]
independent = {"previous": 2.0, "candidate": 0.5, "i": 0.8, "f": 0.9}
independent["new_c"] = independent["f"]*independent["previous"] + independent["i"]*independent["candidate"]
results["soft_gates"] = {
    "example": {"previous": previous, "candidate": candidate,
                "i": i, "f": f, "o": o, "c": c, "h": h},
    "retention_no_new_input": retention,
    "independent_gates": independent,
}
show("連續閘門的數字", results["soft_gates"])


# %% vector-state
previous = [2.0, -1.0]
candidate = [0.5, 0.4]
i, f, o = [0.8, 0.25], [0.9, 0.5], [0.1, 0.9]
c = [ff*old + ii*new for ff,old,ii,new in zip(f,previous,i,candidate)]
h = [oo*math.tanh(value) for oo,value in zip(o,c)]
closed_output = [0.0, 0.0]
h_closed = [oo*math.tanh(value) for oo,value in zip(closed_output,c)]
results["vector_state"] = {
    "previous": previous, "candidate": candidate,
    "i": i, "f": f, "o": o, "c": c, "h": h,
    "closed_output_c": c[:], "closed_output_h": h_closed,
}
show("逐元素更新", results["vector_state"])


# %% parameter-counts
d, H = 10, 20
per_transform = H*d + H*H + H
counts = {"SimpleRNN": per_transform, "LSTM": 4*per_transform, "GRU": 3*per_transform}
two_bias_counts = {name: groups*H*(d+H+2)
                   for name,groups in [("SimpleRNN",1),("LSTM",4),("GRU",3)]}
results["parameter_counts"] = {
    "d": d, "H": H, "one_bias_per_transform": counts,
    "GRU_fraction_of_LSTM": counts["GRU"]/counts["LSTM"],
    "GRU_reduction_relative_to_LSTM": (counts["LSTM"]-counts["GRU"])/counts["LSTM"],
    "LSTM_increase_relative_to_GRU": (counts["LSTM"]-counts["GRU"])/counts["GRU"],
    "two_bias_vectors_per_transform": two_bias_counts,
}
show("參數量與比較分母", results["parameter_counts"])
(OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("完整輸入與結果已寫入", (OUT / "results.json").relative_to(ROOT).as_posix())

