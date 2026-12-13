"""HW3 的可改參數小實驗。Python 3 + NumPy；所有運算都在 CPU。
讀法、例子與推導：content/lessons/fast-inference-workshop.json。
直接執行：python experiments/fast_inference_deepening.py
"""
from pathlib import Path
import json, math
import numpy as np

def normalized(x):
    x = np.asarray(x, dtype=float)
    return x / x.sum()

def softmax(x, temperature=1.0):
    z = np.asarray(x, dtype=float) / temperature
    return normalized(np.exp(z - z.max()))

def sampling_parts(target, draft):
    p, q = np.asarray(target, float), np.asarray(draft, float)
    accepted_mass = np.minimum(p, q)
    leftover = np.maximum(p - q, 0)
    rejection = leftover.sum()
    residual = leftover / rejection if rejection > 0 else np.zeros_like(p)
    return {
        "accepted_mass": accepted_mass.tolist(),
        "alpha": float(accepted_mass.sum()),
        "rejection_probability": float(rejection),
        "residual": residual.tolist(),
        "reconstructed_target": (accepted_mass + rejection * residual).tolist(),
        "total_variation": float(np.abs(p - q).sum() / 2),
    }

def sample_speculative_one(target, draft, samples=100000, seed=20261118):
    p, q = np.asarray(target, float), np.asarray(draft, float)
    rng = np.random.default_rng(seed)
    candidates = rng.choice(len(q), samples, p=q)
    accepted = rng.random(samples) < np.minimum(1, p[candidates] / q[candidates])
    output = candidates.copy()
    rejected = ~accepted
    if rejected.any():
        residual = normalized(np.maximum(p - q, 0))
        output[rejected] = rng.choice(len(q), int(rejected.sum()), p=residual)
    return {"frequencies": (np.bincount(output, minlength=len(p)) / samples).tolist(),
            "measured_acceptance": float(accepted.mean()), "samples": samples, "seed": seed}

def online_softmax(scores, values, block_size=2):
    s, v = np.asarray(scores, float), np.asarray(values, float)
    m, l, numerator = -np.inf, 0.0, 0.0
    history = []
    for start in range(0, len(s), block_size):
        block = s[start:start + block_size]
        new_m = max(m, block.max())
        old_scale = math.exp(m - new_m)
        weights = np.exp(block - new_m)
        l = old_scale * l + weights.sum()
        numerator = old_scale * numerator + weights @ v[start:start + block_size]
        m = new_m
        history.append({"start": start, "max": float(m), "sum_exp": float(l),
                        "numerator": float(numerator), "output": float(numerator / l)})
    return float(numerator / l), history

def tiled_attention(q, k, v, block_rows=2, block_cols=2, scale=1.0):
    q, k, v = map(lambda x: np.asarray(x, float), (q, k, v))
    n, d = q.shape
    out = np.zeros((n, d))
    logsumexp = np.zeros(n)
    for a in range(0, n, block_rows):
        qi = q[a:a + block_rows]
        m = np.full(len(qi), -np.inf)
        l = np.zeros(len(qi))
        accum = np.zeros_like(qi)
        for b in range(0, len(k), block_cols):
            scores = scale * qi @ k[b:b + block_cols].T
            m_new = np.maximum(m, scores.max(axis=1))
            old_scale = np.exp(m - m_new)
            weights = np.exp(scores - m_new[:, None])
            l = old_scale * l + weights.sum(axis=1)
            accum = old_scale[:, None] * accum + weights @ v[b:b + block_cols]
            m = m_new
        out[a:a + len(qi)] = accum / l[:, None]
        logsumexp[a:a + len(qi)] = m + np.log(l)
    return out, logsumexp

def recompute_backward(q, k, v, out, logsumexp, grad_out, block_rows=2, block_cols=2, scale=1.0):
    dq, dk, dv = np.zeros_like(q), np.zeros_like(k), np.zeros_like(v)
    row_dot = (grad_out * out).sum(axis=1)
    for a in range(0, len(q), block_rows):
        ar = slice(a, a + block_rows)
        for b in range(0, len(k), block_cols):
            br = slice(b, b + block_cols)
            scores = scale * q[ar] @ k[br].T
            prob = np.exp(scores - logsumexp[ar, None])
            dp = grad_out[ar] @ v[br].T
            ds = prob * (dp - row_dot[ar, None])
            dq[ar] += scale * ds @ k[br]
            dk[br] += scale * ds.T @ q[ar]
            dv[br] += prob.T @ grad_out[ar]
    return dq, dk, dv

def dense_attention(q, k, v, scale=1.0):
    s = scale * q @ k.T
    weights = np.exp(s - s.max(axis=1, keepdims=True))
    return (weights / weights.sum(axis=1, keepdims=True)) @ v

def gradient_example():
    q = np.array([[1.,0.],[0.,1.],[1.,1.]])
    k = np.array([[1.,0.],[0.,1.],[-1.,1.]])
    v = np.array([[1.,2.],[3.,0.],[-1.,1.]])
    g = np.array([[1.,-1.],[.5,2.],[-2.,1.]])
    scale = 1 / math.sqrt(2)
    out, lse = tiled_attention(q, k, v, scale=scale)
    grads = recompute_backward(q, k, v, out, lse, g, scale=scale)
    finite = []
    eps = 1e-6
    for x in [q, k, v]:
        grad = np.empty_like(x)
        for idx in np.ndindex(x.shape):
            orig = x[idx]
            x[idx] = orig + eps
            plus = float((dense_attention(q, k, v, scale) * g).sum())
            x[idx] = orig - eps
            minus = float((dense_attention(q, k, v, scale) * g).sum())
            x[idx] = orig
            grad[idx] = (plus - minus) / (2 * eps)
        finite.append(grad)
    return {"scale": scale, "q": q.tolist(), "k": k.tolist(), "v": v.tolist(),
            "grad_out": g.tolist(), "output": out.tolist(),
            "max_forward_error": float(np.max(np.abs(out - dense_attention(q, k, v, scale)))),
            "dq": grads[0].tolist(), "dk": grads[1].tolist(), "dv": grads[2].tolist(),
            "max_gradient_errors": [float(np.max(np.abs(a-b))) for a,b in zip(grads,finite)]}

def io_counts(n=1024, d=64, m_floats=64000):
    bc = max(1, m_floats // (4*d))
    br = max(1, min(bc, d))
    tc = math.ceil(n / bc)
    standard = {"read": 3*n*d + 2*n*n, "write": 2*n*n + n*d}
    flash = {"read": 2*n*d + tc*(2*n*d+2*n), "write": (tc+1)*(n*d+2*n)}
    # 逐塊計數，最後一塊按實際長度。
    loop_read, loop_write = 0, n*d + 2*n
    for j in range(0,n,bc):
        cols = min(bc,n-j)
        loop_read += 2*cols*d
        for i in range(0,n,br):
            rows = min(br,n-i)
            loop_read += 2*rows*d + 2*rows
            loop_write += rows*d + 2*rows
    for counts in [standard, flash]:
        counts["total"] = counts["read"] + counts["write"]
        counts["bytes_fp32"] = 4 * counts["total"]
    return {"n":n,"d":d,"m_floats":m_floats,"bc":bc,"br":br,"tc":tc,
            "standard":standard,"flash":flash,
            "loop_count":{"read":loop_read,"write":loop_write}}

def expected_speed(alpha, gamma, draft_cost=0.1, verify_cost=1.0):
    emitted = sum(alpha**i for i in range(gamma+1))
    return {"expected_emitted": emitted, "relative_round_time": verify_cost+gamma*draft_cost,
            "speedup": emitted/(verify_cost+gamma*draft_cost)}

def trim_new_tokens(block, remaining, eos):
    kept = []
    for token in block[:remaining]:
        kept.append(token)
        if token == eos:
            break
    return kept

def shared_prefix_blocks(first, second, block_size=16):
    common = 0
    for a,b in zip(first,second):
        if a != b:
            break
        common += 1
    return {"shared_tokens":common, "full_blocks":common//block_size,
            "tokens_in_full_blocks":common//block_size*block_size}

def hadamard_example():
    h = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float) / 2
    q = np.array([[8.,0.,0.,0.]])
    k = np.array([[1.,2.,3.,4.]])
    return {"q":q.tolist(),"k":k.tolist(),"rotation":h.tolist(),
            "q_rotated":(q@h).tolist(),"k_rotated":(k@h).tolist(),
            "before_dot":float((q@k.T).item()),"after_dot":float(((q@h)@(k@h).T).item()),
            "max_abs_before":float(np.abs(q).max()),"max_abs_after":float(np.abs(q@h).max())}

def results():
    target, draft = [.4,.35,.25], [.95,.025,.025]
    scores, values = np.log([1,2,3,4]), [10,20,30,40]
    output, history = online_softmax(scores, values)
    doc = list(range(80))
    # 範例 benchmark 數字：方便檢查同一 token 預算的 speedup。
    baseline, accelerated = [.80,.83,.81,.79,.82], [.57,.56,.59,.58,.57]
    bt, at = float(np.median(baseline)), float(np.median(accelerated))
    return {"sampling":sampling_parts(target,draft),
            "sampling_simulation":sample_speculative_one(target,draft),
            "temperature_2":softmax(np.log([.8,.2]),2).tolist(),
            "online_softmax":{"scores":scores.tolist(),"values":values,"output":output,"history":history,
                              "dense_output":float(softmax(scores) @ values)},
            "backward":gradient_example(),
            "io_cases":[io_counts(),io_counts(1024,64,16000),io_counts(5,2,16)],
            "gamma_example":expected_speed(.8,4,.1,1.3),
            "budget_example":trim_new_tokens([41,99,42,43,44],3,99),
            "prefix_cases":{"same":shared_prefix_blocks(doc+[81,82],doc+[81,82]),
                            "before":shared_prefix_blocks(doc+[81,82],[999]+doc+[81,82]),
                            "after":shared_prefix_blocks(doc+[81,82],doc+[999,81,82])},
            "hadamard":hadamard_example(),
            "timing_arithmetic":{"source":"illustrative values, not GPU measurements",
                                 "baseline_seconds":baseline,"accelerated_seconds":accelerated,
                                 "tokens_per_run":64,"baseline_median":bt,"accelerated_median":at,
                                 "baseline_tokens_per_second":64/bt,"accelerated_tokens_per_second":64/at,
                                 "speedup":bt/at},
            "kv_example":{"layers":28,"kv_heads":8,"head_dim":128,"dtype_bytes":2,"block_tokens":16,
                          "bytes_per_token":28*8*128*2*2,"bytes_per_block":16*28*8*128*2*2,
                          "blocks":256,"total_mib":256*16*28*8*128*2*2/(1024**2)}}

if __name__ == "__main__":
    report = results()
    path = Path(__file__).resolve().parent/"output"/"fast-inference-deepening"/"results.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
