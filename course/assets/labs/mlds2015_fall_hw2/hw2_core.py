"""Manual NumPy RNN for the 2015 Fall HW2 teaching lab.

Rows are samples; W[input, output]. All arrays use float64.
The lab uses frame cross-entropy and explicitly named reductions.
"""
from pathlib import Path
import json
import numpy as np

PARAMETER_ORDER = ("Wx", "Wh", "bh", "Wo", "bo")

def arrays(p):
    return {k: np.asarray(v, dtype=np.float64) for k, v in p.items()}

def jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x

def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    shifted = z - np.max(z, axis=-1, keepdims=True)
    expz = np.exp(shifted)
    return expz / expz.sum(axis=-1, keepdims=True)

def log_softmax(z):
    z = np.asarray(z, dtype=np.float64)
    shifted = z - np.max(z, axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))

def activation_value(a, activation):
    if activation == "tanh":
        return np.tanh(a)
    if activation == "sigmoid":
        positive = a >= 0
        out = np.empty_like(a)
        out[positive] = 1 / (1 + np.exp(-a[positive]))
        ex = np.exp(a[~positive])
        out[~positive] = ex / (1 + ex)
        return out
    raise ValueError("activation must be tanh or sigmoid")

def elman_forward(X, p, h0=None, mask=None, activation="tanh"):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 2:
        X = X[None, :, :]
    B, T, _ = X.shape
    p = arrays(p)
    H = p["Wh"].shape[0]
    initial = np.zeros((B, H)) if h0 is None else np.broadcast_to(
        np.asarray(h0, dtype=np.float64), (B, H)).copy()
    mask = np.ones((B, T)) if mask is None else np.asarray(mask, dtype=np.float64).reshape(B, T)
    hidden = np.empty((B, T, H))
    preactivation = np.empty_like(hidden)
    candidate = np.empty_like(hidden)
    previous = initial.copy()
    for t in range(T):
        preactivation[:, t] = X[:, t] @ p["Wx"] + previous @ p["Wh"] + p["bh"]
        candidate[:, t] = activation_value(preactivation[:, t], activation)
        hidden[:, t] = mask[:, t, None] * candidate[:, t] + (1-mask[:, t, None]) * previous
        previous = hidden[:, t]
    return dict(X=X, h0=initial, mask=mask, preactivation=preactivation,
                candidate=candidate, hidden=hidden, activation=activation)

def elman_backward(cache, p, direct, truncate=None):
    p = arrays(p)
    X, h = cache["X"], cache["hidden"]
    B, T, H = h.shape
    direct = np.asarray(direct, dtype=np.float64)
    future = np.zeros_like(h)
    total = np.zeros_like(h)
    delta = np.zeros_like(h)
    dx = np.zeros_like(X)
    grad = {k: np.zeros_like(p[k]) for k in ("Wx", "Wh", "bh")}
    per_time = {k: np.zeros((T,) + p[k].shape) for k in grad}
    dh_next = np.zeros((B, H))
    for t in range(T-1, -1, -1):
        future[:, t] = dh_next
        total[:, t] = direct[:, t] + dh_next
        f = cache["candidate"][:, t]
        slope = 1-f*f if cache["activation"] == "tanh" else f*(1-f)
        m = cache["mask"][:, t, None]
        delta[:, t] = total[:, t] * m * slope
        previous = cache["h0"] if t == 0 else h[:, t-1]
        per_time["Wx"][t] = X[:, t].T @ delta[:, t]
        per_time["Wh"][t] = previous.T @ delta[:, t]
        per_time["bh"][t] = delta[:, t].sum(axis=0)
        dx[:, t] = delta[:, t] @ p["Wx"].T
        dh_next = delta[:, t] @ p["Wh"].T + (1-m) * total[:, t]
        if truncate is not None and t > 0 and t % truncate == 0:
            dh_next = np.zeros_like(dh_next)
    for k in grad:
        grad[k] = per_time[k].sum(axis=0)
    return dict(gradients=grad, per_time=per_time, input_gradient=dx,
                initial_gradient=dh_next, direct=direct, future=future,
                total=total, delta=delta)

def frame_weights(mask, reduction):
    mask = np.asarray(mask, dtype=np.float64)
    if reduction == "frames":
        return mask / mask.sum()
    if reduction == "utterances":
        return mask / mask.sum(axis=1, keepdims=True) / mask.shape[0]
    if reduction == "sum":
        return mask.copy()
    raise ValueError("reduction must be frames, utterances, or sum")

def rnn_forward(X, p, h0=None, mask=None, activation="tanh"):
    p = arrays(p)
    cache = elman_forward(X, p, h0, mask, activation)
    cache["logits"] = cache["hidden"] @ p["Wo"] + p["bo"]
    cache["probabilities"] = softmax(cache["logits"])
    cache["predictions"] = np.argmax(cache["probabilities"], axis=-1)
    return cache

def rnn_loss_backward(X, y, p, h0=None, mask=None, activation="tanh",
                      reduction="frames", l2=0.0, truncate=None):
    p = arrays(p)
    cache = rnn_forward(X, p, h0, mask, activation)
    B, T, C = cache["probabilities"].shape
    y = np.asarray(y, dtype=np.int64).reshape(B, T)
    valid_y = np.where(cache["mask"] > 0, y, 0)
    logp = log_softmax(cache["logits"])
    per_frame_loss = -np.take_along_axis(logp, valid_y[..., None], -1)[..., 0]
    weights = frame_weights(cache["mask"], reduction)
    ce = float(np.sum(weights * per_frame_loss))
    reg = float(l2/2 * sum(np.sum(p[k]**2) for k in ("Wx", "Wh", "Wo")))
    dz = cache["probabilities"].copy()
    dz[np.arange(B)[:, None], np.arange(T)[None, :], valid_y] -= 1
    dz *= weights[..., None]
    recurrent = elman_backward(cache, p, dz @ p["Wo"].T, truncate)
    per_time = recurrent["per_time"]
    per_time["Wo"] = np.einsum("bth,btc->thc", cache["hidden"], dz)
    per_time["bo"] = dz.sum(axis=0)
    grad = {**recurrent["gradients"], "Wo": per_time["Wo"].sum(axis=0),
            "bo": per_time["bo"].sum(axis=0)}
    data_grad = {k: v.copy() for k, v in grad.items()}
    for k in ("Wx", "Wh", "Wo"):
        grad[k] += l2*p[k]
    return dict(**cache, target=y, weights=weights, per_frame_loss=per_frame_loss,
                cross_entropy=ce, regularization=reg, objective=ce+reg,
                output_gradient=dz, gradients=grad, data_gradients=data_grad,
                per_time=per_time, input_gradient=recurrent["input_gradient"],
                initial_gradient=recurrent["initial_gradient"],
                hidden_direct=recurrent["direct"], hidden_future=recurrent["future"],
                hidden_total=recurrent["total"], hidden_delta=recurrent["delta"])

def bidirectional_loss_backward(X, y, forward, backward, output, reduction="frames"):
    X = np.asarray(X, dtype=np.float64)
    f = elman_forward(X, forward)
    b_reverse = elman_forward(X[::-1], backward)
    b = b_reverse["hidden"][:, ::-1]
    joined = np.concatenate([f["hidden"], b], axis=-1)
    output = arrays(output)
    logits = joined @ output["Wo"] + output["bo"]
    prob = softmax(logits)
    y = np.asarray(y, dtype=np.int64)
    w = frame_weights(np.ones((1, len(y))), reduction)
    loss = float(np.sum(-log_softmax(logits)[0, np.arange(len(y)), y] * w[0]))
    dz = prob.copy()
    dz[0, np.arange(len(y)), y] -= 1
    dz *= w[..., None]
    dh = dz @ output["Wo"].T
    H = f["hidden"].shape[-1]
    df = elman_backward(f, forward, dh[..., :H])
    db = elman_backward(b_reverse, backward, dh[..., H:][:, ::-1])
    return dict(forward=f, backward_reversed=b_reverse, backward_aligned=b,
                joined=joined, logits=logits, probabilities=prob, loss=loss,
                forward_gradients=df["gradients"], backward_gradients=db["gradients"],
                output_gradients={"Wo":joined[0].T @ dz[0],"bo":dz.sum(axis=(0,1))},
                input_gradient=df["input_gradient"]+db["input_gradient"][:, ::-1],
                forward_backward=df, reverse_backward=db)

def flatten(p, order=PARAMETER_ORDER):
    return np.concatenate([np.asarray(p[k]).ravel() for k in order])

def unflatten(flat, template, order=PARAMETER_ORDER):
    p = {}
    n = 0
    for k in order:
        a = np.asarray(template[k])
        p[k] = np.asarray(flat[n:n+a.size], dtype=np.float64).reshape(a.shape).copy()
        n += a.size
    return p

def clip_gradients(grad, threshold, mode="global"):
    norm = float(np.linalg.norm(flatten(grad)))
    if mode == "global":
        scale = min(1.0, threshold / norm) if norm > 0 else 1.0
        clipped = {k: v * scale for k, v in grad.items()}
    elif mode == "elementwise":
        scale = None
        clipped = {k: np.clip(v, -threshold, threshold) for k, v in grad.items()}
    else:
        raise ValueError("mode must be global or elementwise")
    return dict(gradients=clipped, norm=norm, scale=scale)

def sgd_update(p, grad, learning_rate):
    return {k: np.asarray(p[k])-learning_rate*np.asarray(grad[k]) for k in p}

def rmsprop_update(p, grad, accumulator, learning_rate, rho=0.9, epsilon=1e-8):
    acc = {k: rho*np.asarray(accumulator[k])+(1-rho)*np.asarray(grad[k])**2 for k in p}
    displacement = {k: learning_rate*np.asarray(grad[k])/(np.sqrt(acc[k])+epsilon) for k in p}
    new = {k: np.asarray(p[k])-displacement[k] for k in p}
    return new, acc, displacement

def pack_sequences(sequences, pad_value=0.0):
    lengths = np.asarray([len(x) for x in sequences], dtype=np.int64)
    B, T = len(sequences), int(lengths.max())
    D = np.asarray(sequences[0]).shape[1]
    X = np.full((B, T, D), pad_value, dtype=np.float64)
    mask = np.zeros((B, T))
    for i, seq in enumerate(sequences):
        X[i, :len(seq)] = seq
        mask[i, :len(seq)] = 1
    return X, mask, lengths

def read_phone_map(text):
    rows = []
    for line in text.splitlines():
        if line.strip():
            phone, idx, character = line.split()
            rows.append(dict(phone=phone,index=int(idx),character=character))
    return sorted(rows, key=lambda r:r["index"])

def parse_feature_text(text):
    utterances = {}
    dimensions = None
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split()
        key = parts[0]
        utterance, frame = key.rsplit("_", 1)
        row = np.asarray([float(v) for v in parts[1:]], dtype=np.float64)
        if dimensions is None:
            dimensions = len(row)
        if len(row) != dimensions:
            raise ValueError("feature dimensions differ")
        utterances.setdefault(utterance, []).append((int(frame), key, row))
    result = []
    for uid in sorted(utterances):
        rows = sorted(utterances[uid], key=lambda r:r[0])
        ids = [r[1] for r in rows]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate frame id")
        result.append(dict(id=uid, frame_ids=ids, frame_numbers=[r[0] for r in rows],
                           X=np.stack([r[2] for r in rows])))
    return result

def align_label_text(utterances, text, phone_to_index):
    labels = {}
    for line in text.splitlines():
        if line.strip():
            key, phone = (s.strip() for s in line.split(","))
            labels[key] = phone
    return [dict(**u, phones=[labels[k] for k in u["frame_ids"]],
                 y=np.asarray([phone_to_index[labels[k]] for k in u["frame_ids"]], dtype=np.int64))
            for u in utterances]

def trim_phones(phones, silence="sil"):
    collapsed = []
    for p in phones:
        if not collapsed or p != collapsed[-1]:
            collapsed.append(p)
    start, end = 0, len(collapsed)
    while start < end and collapsed[start] == silence:
        start += 1
    while end > start and collapsed[end-1] == silence:
        end -= 1
    return dict(collapsed=collapsed, trimmed=collapsed[start:end])

def majority_filter(labels, radius=2, min_votes=3):
    labels = list(labels)
    result = []
    windows = []
    for t, old in enumerate(labels):
        window = [labels[min(max(t+j,0),len(labels)-1)] for j in range(-radius,radius+1)]
        values, counts = np.unique(window, return_counts=True)
        largest = int(counts.max())
        tied = [int(v) for v,c in zip(values, counts) if c == largest]
        winner = old if old in tied else min(tied)
        value = winner if largest >= min_votes else old
        result.append(value)
        windows.append(dict(index=t,window=window,counts={str(int(v)):int(c) for v,c in zip(values,counts)},
                            old=old,new=value))
    return dict(labels=result, windows=windows)

def edit_distance(reference, hypothesis):
    ref, hyp = list(reference), list(hypothesis)
    dp = np.zeros((len(ref)+1,len(hyp)+1),dtype=np.int64)
    dp[:,0] = np.arange(len(ref)+1)
    dp[0,:] = np.arange(len(hyp)+1)
    for i in range(1,len(ref)+1):
        for j in range(1,len(hyp)+1):
            dp[i,j] = min(dp[i-1,j-1]+int(ref[i-1]!=hyp[j-1]),
                          dp[i-1,j]+1,dp[i,j-1]+1)
    ops = []
    i, j = len(ref),len(hyp)
    while i or j:
        if i and j and dp[i,j] == dp[i-1,j-1]+int(ref[i-1]!=hyp[j-1]):
            ops.append(dict(operation="match" if ref[i-1]==hyp[j-1] else "substitute",
                            reference_index=i-1,hypothesis_index=j-1,reference=ref[i-1],hypothesis=hyp[j-1]))
            i-=1;j-=1
        elif i and dp[i,j] == dp[i-1,j]+1:
            ops.append(dict(operation="delete",reference_index=i-1,hypothesis_index=None,reference=ref[i-1],hypothesis=None))
            i-=1
        else:
            ops.append(dict(operation="insert",reference_index=None,hypothesis_index=j-1,reference=None,hypothesis=hyp[j-1]))
            j-=1
    ops.reverse()
    return dict(reference=ref,hypothesis=hyp,table=dp,distance=int(dp[-1,-1]),alignment=ops,
                substitutions=sum(o["operation"]=="substitute" for o in ops),
                deletions=sum(o["operation"]=="delete" for o in ops),
                insertions=sum(o["operation"]=="insert" for o in ops))

def sequence_metrics(references, hypotheses):
    rows = [edit_distance(r,h) for r,h in zip(references,hypotheses)]
    distances = np.asarray([r["distance"] for r in rows])
    lengths = np.asarray([len(r) for r in references])
    return dict(rows=rows,mean_edit_distance=float(distances.mean()),
                total_edits=int(distances.sum()),reference_phones=int(lengths.sum()),
                pooled_edit_rate=float(distances.sum()/max(1,lengths.sum())),
                mean_utterance_edit_rate=float(np.mean(distances/np.maximum(1,lengths))),
                exact_sentences=int(np.sum(distances==0)),sentences=len(rows))

def export_submission(utterance_ids, phone_sequences, phone_to_character):
    rows = ["id,phone_sequence"]
    for uid, seq in zip(utterance_ids, phone_sequences):
        chars = "".join(phone_to_character[p] for p in seq)
        rows.append(uid+","+chars)
    return "\n".join(rows)+"\n"

def count_parameters(D,H,C):
    counts = dict(Wx=D*H,Wh=H*H,bh=H,Wo=H*C,bo=C)
    return dict(shapes={"Wx":[D,H],"Wh":[H,H],"bh":[H],"Wo":[H,C],"bo":[C]},
                counts=counts,total=sum(counts.values()))
