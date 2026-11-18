"""Numerical companions to the 2021 Transformer illustrated lessons.

Run from the project root:
  .qa/torch-env/Scripts/python.exe experiments/math_transformer_seq2seq.py

Each token occupies one row. A Linear weight has shape [out, in]:
row projections are X @ W.T. All model arithmetic uses float64 on CPU.
The source-tree probabilities come from seq2seq_v9.pdf p.53; unspecified
AA/BA third-step branches are completed with 0.5/0.5 for enumeration.
Other small numbers below are explicitly constructed teaching examples.
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
torch.manual_seed(20211110)
np.set_printoptions(precision=10, suppress=True)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/math-transformer-seq2seq"
OUT.mkdir(parents=True, exist_ok=True)
results = {}

def softmax(x, axis=-1):
    x = np.asarray(x, dtype=float)
    z = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return z / z.sum(axis=axis, keepdims=True)

def close(actual, expected, atol=1e-12):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=atol)

# 1. Residual + per-token LayerNorm. The hand calculation first uses eps=0.
x = np.array([1., 2., 3., 4.])
mu, variance = x.mean(), x.var()
normalized = (x - mu) / np.sqrt(variance)
epsilon = 1e-5
normalized_eps = (x - mu) / np.sqrt(variance + epsilon)
gamma, beta = np.array([1., 2., 1., .5]), np.array([0., 1., -1., 0.])
ln = nn.LayerNorm(4, eps=epsilon)
with torch.no_grad():
    ln.weight.copy_(torch.tensor(gamma))
    ln.bias.copy_(torch.tensor(beta))
    torch_ln = ln(torch.tensor(x)).numpy()
close(torch_ln, normalized_eps * gamma + beta)
close(mu, 2.5)
close(variance, 1.25)
results["layer_norm"] = dict(
    input=x.tolist(), mean=mu, variance=variance,
    no_epsilon=normalized.tolist(), epsilon=epsilon,
    with_epsilon=normalized_eps.tolist(), gamma=gamma.tolist(),
    beta=beta.tolist(), affine_output=torch_ln.tolist())

# 2. The same pointwise FFN at every position; no other token enters this FFN.
X = np.array([[1., -1.], [2., 0.]])
W1 = np.array([[1., 1.], [1., -1.], [-1., 0.]])  # [3, 2]
b1 = np.array([0., 0., 1.])
W2 = np.array([[1., 0., 1.], [0., 1., -1.]])     # [2, 3]
b2 = np.array([.5, -.5])
hidden = np.maximum(X @ W1.T + b1, 0.)
ffn = hidden @ W2.T + b2
close(hidden, [[0., 2., 0.], [2., 2., 0.]])
close(ffn, [[.5, 1.5], [2.5, 1.5]])
results["pointwise_ffn"] = dict(
    X=X.tolist(), W1=W1.tolist(), b1=b1.tolist(),
    W2=W2.tolist(), b2=b2.tolist(), hidden=hidden.tolist(),
    output=ffn.tolist(), residual=(X + ffn).tolist())

# 3. With all finite logits zero, masking alone determines the average.
scores = np.zeros((3, 3))
causal = np.triu(np.ones((3, 3), dtype=bool), k=1)
causal_weights = softmax(np.where(causal, -np.inf, scores))
unmasked_weights = softmax(scores)
values = np.array([[1.], [2.], [4.]])
changed_values = np.array([[1.], [2.], [40.]])
causal_output = causal_weights @ values
changed_causal = causal_weights @ changed_values
close(causal_output[:, 0], [1., 1.5, 7/3])
close(changed_causal[:2], causal_output[:2])
results["causal_mask"] = dict(
    blocked=causal.tolist(), weights=causal_weights.tolist(),
    values=values[:, 0].tolist(), output=causal_output[:, 0].tolist(),
    changed_values=changed_values[:, 0].tolist(),
    changed_output=changed_causal[:, 0].tolist(),
    unmasked_output=(unmasked_weights @ values)[:, 0].tolist(),
    unmasked_changed=(unmasked_weights @ changed_values)[:, 0].tolist())

# 4. T=2 target queries attend to S=3 source keys and values.
q0 = math.sqrt(2) * math.log(2)
Q = np.array([[q0, 0.], [-q0, 0.]])
K = np.array([[0., 0.], [1., 0.], [2., 0.]])
V = np.array([[1., 0.], [0., 1.], [2., 2.]])
cross_scores = Q @ K.T / math.sqrt(2)
cross_weights = softmax(cross_scores)
cross_output = cross_weights @ V
close(cross_weights, [[1/7, 2/7, 4/7], [4/7, 2/7, 1/7]])
close(cross_output, [[9/7, 10/7], [6/7, 4/7]])
results["cross_attention"] = dict(
    Q=Q.tolist(), K=K.tolist(), V=V.tolist(),
    scores=cross_scores.tolist(), weights=cross_weights.tolist(),
    output=cross_output.tolist(), score_shape=list(cross_scores.shape))

# 5. Teacher forcing is a right shift; EOS contributes to the objective.
target_probability = np.array([.7, .8, .6, .9, .95])
nll = -np.log(target_probability)
results["teacher_forcing"] = dict(
    decoder_input=["BOS", "機", "器", "學", "習"],
    labels=["機", "器", "學", "習", "EOS"],
    target_probability=target_probability.tolist(),
    token_nll=nll.tolist(), summed_loss=float(nll.sum()),
    mean_loss=float(nll.mean()), sequence_probability=float(target_probability.prod()))

# 6. Padding is excluded from both numerator and denominator.
# Sentence A has 2 valid labels; sentence B has 3. Arbitrary padding logits
# remain finite; ignore_index performs selection rather than 0 * log(0).
logits = torch.tensor([
    [[math.log(.8), math.log(.2)], [math.log(.3), math.log(.7)], [20., -20.]],
    [[math.log(.6), math.log(.4)], [math.log(.1), math.log(.9)],
     [math.log(.55), math.log(.45)]]], requires_grad=True)
labels = torch.tensor([[0, 1, -100], [0, 1, 0]])
valid = labels != -100
losses = F.cross_entropy(logits.reshape(-1, 2), labels.flatten(),
                        ignore_index=-100, reduction="none").reshape(2, 3)
loss = losses.sum() / valid.sum()
loss.backward()
p = logits.detach().softmax(-1)
expected_grad = p.clone()
for b, t in itertools.product(range(2), range(3)):
    if valid[b, t]:
        expected_grad[b, t, labels[b, t]] -= 1
    else:
        expected_grad[b, t] = 0
expected_grad /= valid.sum()
close(logits.grad.numpy(), expected_grad.numpy())
per_sentence = losses.sum(1) / valid.sum(1)
results["masked_loss"] = dict(
    labels=labels.tolist(), n_valid=int(valid.sum()),
    token_nll=losses.detach().tolist(),
    global_token_mean=float(loss.detach()),
    sentence_means=per_sentence.detach().tolist(),
    equal_sentence_mean=float(per_sentence.mean().detach()),
    output_gradient=logits.grad.tolist())

# 7. A conditionally independent NAT toy mixes two internally consistent modes.
# Given this one X and fixed length=2, ground truth assigns AB/CD half each.
at_joint = {"AB": .5, "AD": 0., "CB": 0., "CD": .5}
first_symbols = sorted({s[0] for s in at_joint})
second_symbols = sorted({s[1] for s in at_joint})
first_marginal = {a: sum(p for s, p in at_joint.items() if s[0] == a)
                  for a in first_symbols}
second_marginal = {b: sum(p for s, p in at_joint.items() if s[1] == b)
                   for b in second_symbols}
nat_joint = {a+b: first_marginal[a] * second_marginal[b]
             for a in first_symbols for b in second_symbols}
valid_sequences = {s for s, p in at_joint.items() if p > 0}
at_valid_mass = sum(at_joint[s] for s in valid_sequences)
nat_valid_mass = sum(nat_joint[s] for s in valid_sequences)
close(sum(nat_joint.values()), 1.)
close(nat_valid_mass, .5)
results["nat_multimodality"] = dict(
    fixed_source=True, fixed_length=2, at_joint=at_joint, nat_joint=nat_joint,
    first_marginal=first_marginal, second_marginal=second_marginal,
    at_valid_mass=at_valid_mass, nat_valid_mass=nat_valid_mass,
    at_nll_for_AB=-math.log(at_joint["AB"]), nat_nll_for_AB=-math.log(nat_joint["AB"]))

# 8. Exact lecture tree (three emitted symbols; EOS is outside this toy).
def branch(prefix):
    if prefix == "": return {"A": .6, "B": .4}
    if prefix == "A": return {"A": .4, "B": .6}
    if prefix == "B": return {"A": .1, "B": .9}
    if prefix == "AB": return {"A": .4, "B": .6}
    if prefix == "BB": return {"A": .1, "B": .9}
    return {"A": .5, "B": .5}  # completion of unlabeled AA/BA subtrees

def beam(width):
    active, trace = [("", 0.)], []
    for _ in range(3):
        candidates = [(s + t, lp + math.log(p))
                      for s, lp in active for t, p in branch(s).items()]
        candidates.sort(key=lambda a: (-a[1], a[0]))
        active = candidates[:width]
        trace.append(dict(candidates=[(s, math.exp(lp)) for s, lp in candidates],
                          kept=[(s, math.exp(lp)) for s, lp in active]))
    return active, trace

greedy, greedy_trace = beam(1)
best2, trace2 = beam(2)
exhaustive, all_trace = beam(8)
close(math.exp(greedy[0][1]), .216)
close(math.exp(best2[0][1]), .324)
assert greedy[0][0] == "ABB" and best2[0][0] == exhaustive[0][0] == "BBB"
close(sum(math.exp(lp) for _, lp in exhaustive), 1.)
results["beam_search"] = dict(
    greedy={"sequence": greedy[0][0], "probability": math.exp(greedy[0][1])},
    beam2={"sequence": best2[0][0], "probability": math.exp(best2[0][1])},
    beam2_trace=trace2, exhaustive=[(s, math.exp(lp)) for s, lp in exhaustive],
    unlabeled_branch_completion="AA/BA: A=0.5, B=0.5")

# 9. EOS and the scoring rule can change rankings. Length counts EOS here.
# These two completed paths can coexist in a proper tree: p(A)=.6,
# p(EOS|A)=.4, p(B|A)=.5, p(EOS|AB)=.6.
paths = {"A EOS": [.6, .4], "A B EOS": [.6, .5, .6]}
scored = {}
for text, probabilities in paths.items():
    logp = sum(math.log(p) for p in probabilities)
    scored[text] = dict(probability=math.prod(probabilities),
                       log_probability=logp, length=len(probabilities),
                       log_probability_per_token=logp/len(probabilities))
assert scored["A EOS"]["probability"] > scored["A B EOS"]["probability"]
assert (scored["A EOS"]["log_probability_per_token"]
        < scored["A B EOS"]["log_probability_per_token"])
results["eos_and_length_score"] = scored

# 10. Temperature, top-k and nucleus selection all produce normalized laws.
base = np.array([.6, .3, .1])
temperature = {str(t): softmax(np.log(base)/t).tolist() for t in [.5, 1., 2.]}
topk = base.copy()
topk[2] = 0
topk /= topk.sum()
p_cut = .8
order = np.argsort(-base, kind="stable")
n_keep = int(np.searchsorted(np.cumsum(base[order]), p_cut, side="left")) + 1
nucleus = np.zeros_like(base)
nucleus[order[:n_keep]] = base[order[:n_keep]]
nucleus /= nucleus.sum()
close(topk, [2/3, 1/3, 0.])
close(nucleus, topk)
results["sampling"] = dict(base=base.tolist(), temperature=temperature,
                          top_k_2=topk.tolist(), top_p=p_cut,
                          nucleus=nucleus.tolist())

# 11. Pointer-generator Eq.9: add attention mass at every matching position.
source = ["A", "Z", "A"]
attention = np.array([.2, .5, .3])
vocab = {"A": .1, "B": .6, "C": .3}
p_gen = .4
copy = {w: sum(float(a) for token, a in zip(source, attention) if token == w)
        for w in sorted(set(source) | set(vocab))}
mixture = {w: p_gen * vocab.get(w, 0.) + (1-p_gen) * copy[w] for w in copy}
close(mixture["A"], .34)
close(mixture["Z"], .3)
close(sum(mixture.values()), 1.)
results["copy_mixture"] = dict(source=source, attention=attention.tolist(),
                              p_gen=p_gen, vocab=vocab, copy=copy, final=mixture)

# 12. Reading an alignment matrix: rows are output times, columns source time.
# These are diagnostics of two constructed matrices, not a named training loss.
good = np.array([[.8, .2, 0.], [.1, .8, .1], [0., .2, .8]])
repeat = np.array([[.8, .2, 0.], [.8, .2, 0.], [.8, .2, 0.]])
indices = np.arange(1, 4)
results["alignment"] = {
    name: dict(weights=A.tolist(), expected_source_position=(A @ indices).tolist(),
               source_total_attention=A.sum(axis=0).tolist())
    for name, A in [("progressing", good), ("repeating", repeat)]}

# 13. Exposure-bias example: the full joint includes both possible prefixes.
# Correct first symbol has probability .8; the desired continuation has
# probability .9 after a correct prefix and .2 after an incorrect prefix.
results["exposure_bias"] = dict(
    first_correct=.8, next_correct_given_correct=.9,
    next_correct_given_wrong=.2, next_correct_marginal=.8*.9 + .2*.2,
    whole_two_token_correct=.8*.9,
    teacher_forcing_next_nll=-math.log(.9),
    own_prefix_expected_next_nll=.8*(-math.log(.9)) + .2*(-math.log(.2)),
    teacher_probability=.75,
    scheduled_wrong_prefix_probability=(1-.75)*.2)

# 14. A reward may be discrete while its expectation depends smoothly on theta.
theta = torch.tensor(math.log(4), requires_grad=True)
prob_A = theta.sigmoid()
reward_A, reward_B = 1., 0.
expected_reward = prob_A*reward_A + (1-prob_A)*reward_B
expected_reward.backward()
pA = float(prob_A.detach())
score_function_expected = pA*reward_A*(1-pA) + (1-pA)*reward_B*(-pA)
close(theta.grad.item(), .16)
close(theta.grad.item(), score_function_expected)
results["sequence_reward"] = dict(
    theta=float(theta.detach()), pA=pA, expected_reward=float(expected_reward.detach()),
    derivative=float(theta.grad), expected_score_function=score_function_expected)

# 15. An actual two-layer encoder and two-layer decoder.
# CPU float64, two heads, no dropout. Random initial weights are fixed by seed.
class TinySeq2Seq(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(12, 4)
        encoder_layer = nn.TransformerEncoderLayer(d_model=4, nhead=2,
            dim_feedforward=8, dropout=0., batch_first=True, norm_first=False)
        encoder = nn.TransformerEncoder(encoder_layer, 2, norm=nn.LayerNorm(4),
                                        enable_nested_tensor=False)
        self.core = nn.Transformer(d_model=4, nhead=2, num_encoder_layers=2,
            num_decoder_layers=2, dim_feedforward=8, dropout=0.,
            batch_first=True, norm_first=False, custom_encoder=encoder)
        self.output = nn.Linear(4, 12)
        positions = torch.arange(16).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, 4, 2) * (-math.log(10000)/4))
        pe = torch.zeros(16, 4)
        pe[:, 0::2] = torch.sin(positions * frequencies)
        pe[:, 1::2] = torch.cos(positions * frequencies)
        self.register_buffer("position", pe)

    def embed(self, ids):
        return self.embedding(ids)*math.sqrt(4) + self.position[:ids.shape[1]]

    def forward(self, src, tgt, src_pad=None):
        if src_pad is None:
            src_pad = src.eq(0)
        T = tgt.shape[1]
        future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        hidden = self.core(self.embed(src), self.embed(tgt), tgt_mask=future,
                           src_key_padding_mask=src_pad, memory_key_padding_mask=src_pad)
        return self.output(hidden)

model = TinySeq2Seq()
model.eval()
src = torch.tensor([[7, 8, 9, 0]])
decoder_in = torch.tensor([[1, 2, 3, 4, 5]])  # BOS, 機, 器, 學, 習
target = torch.tensor([[2, 3, 4, 5, 6]])      # 機, 器, 學, 習, EOS
src_pad = src.eq(0)
with torch.no_grad():
    full = model(src, decoder_in)
    prefix = torch.stack([model(src, decoder_in[:, :t+1])[0, -1]
                          for t in range(decoder_in.shape[1])], dim=0)
    parallel_error = float((full[0]-prefix).abs().max())
    future_changed = decoder_in.clone()
    future_changed[0, 3:] = torch.tensor([10, 11])
    changed = model(src, future_changed)
    past_error = float((full[:, :3]-changed[:, :3]).abs().max())
    src_changed = src.clone()
    src_changed[0, -1] = 11
    masked_changed = model(src_changed, decoder_in, src_pad)
    padding_error = float((full-masked_changed).abs().max())
    all_visible = torch.zeros_like(src_pad)
    unmasked_a = model(src, decoder_in, all_visible)
    unmasked_b = model(src_changed, decoder_in, all_visible)
    unmasked_difference = float((unmasked_a-unmasked_b).abs().max())
    memory = model.core.encoder(model.embed(src), src_key_padding_mask=src_pad)
    padded_query_norm = float(memory[0, -1].norm())
close(parallel_error, 0., atol=2e-12)
close(past_error, 0., atol=2e-12)
close(padding_error, 0., atol=2e-12)
assert unmasked_difference > 1e-6 and padded_query_norm > .1

initial_loss = float(F.cross_entropy(full.reshape(-1, 12), target.flatten()))
optimizer = torch.optim.SGD(model.parameters(), lr=.08)
history = []
for step in range(120):
    optimizer.zero_grad(set_to_none=True)
    output = model(src, decoder_in)
    training_loss = F.cross_entropy(output.reshape(-1, 12), target.flatten())
    training_loss.backward()
    optimizer.step()
    if step in (0, 19, 59, 119):
        history.append(dict(step_before_update=step, loss=float(training_loss.detach())))
with torch.no_grad():
    final = model(src, decoder_in)
    final_loss = float(F.cross_entropy(final.reshape(-1, 12), target.flatten()))
    generated = [1]
    for _ in range(8):
        scores_now = model(src, torch.tensor([generated]))[0, -1]
        token = int(scores_now.argmax())
        generated.append(token)
        if token == 6:
            break
assert final_loss < initial_loss
assert generated == [1] + target[0].tolist()
results["tiny_model"] = dict(
    seed=20211110, torch_version=torch.__version__, dtype="float64", cpu_threads=2,
    source_ids=src.tolist(), decoder_input=decoder_in.tolist(), labels=target.tolist(),
    encoder_layers=2, decoder_layers=2, d_model=4, heads=2, ffn_hidden=8, dropout=0.,
    output_shape=list(full.shape), initial_logits=full.tolist(),
    teacher_parallel_vs_prefix_max_error=parallel_error,
    future_input_change_past_max_error=past_error,
    source_padding_masked_max_error=padding_error,
    source_padding_unmasked_max_difference=unmasked_difference,
    padded_source_query_output_norm=padded_query_norm,
    initial_mean_loss=initial_loss, history=history, final_mean_loss=final_loss,
    greedy_after_training_ids=generated,
    training_scope="120 SGD updates on one fixed source-target pair")

result_path = OUT / "results.json"
result_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
print(json.dumps({"groups": len(results), "output": str(result_path.relative_to(ROOT)),
                  "tiny_model": results["tiny_model"] | {"initial_logits": "see results.json"}},
                 ensure_ascii=False, indent=2))
