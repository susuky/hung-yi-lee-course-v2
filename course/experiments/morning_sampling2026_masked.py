"""Two-token masked generation: Bayes algebra, exact finite chains, real MLP training."""
import itertools
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn

OUT = Path("experiments/output/morning-sampling2026")
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
SEED = 20261111
torch.manual_seed(SEED)
P0 = 0.7
N_SAMPLES = 20000
MASK = 2
states = list(itertools.product(range(3), repeat=2))
state_index = {s: i for i, s in enumerate(states)}
clean_states = [(0, 0), (0, 1), (1, 0), (1, 1)]
target = np.array([P0, 0.0, 0.0, 1.0 - P0])
patterns = [(1, 1), (1, 0), (0, 1)]
inputs, targets, masked, weights = [], [], [], []
for token, mass in ((0, P0), (1, 1.0 - P0)):
    for mask in patterns:
        inputs.append([MASK if m else token for m in mask])
        targets.append([token, token])
        masked.append(mask)
        weights.append(mass / len(patterns))
x_train = torch.tensor(inputs, dtype=torch.long)
y_train = torch.tensor(targets, dtype=torch.long)
mask_train = torch.tensor(masked, dtype=torch.float64)
example_weights = torch.tensor(weights)
onehot = torch.nn.functional.one_hot(x_train, num_classes=3).flatten(1).to(torch.float64)
model = nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 4))
optimizer = torch.optim.Adam(model.parameters(), lr=0.03)


def population_loss():
    logits = model(onehot).reshape(-1, 2, 2)
    ce = torch.nn.functional.cross_entropy(logits.reshape(-1, 2), y_train.flatten(), reduction="none").reshape(-1, 2)
    per_example = (ce * mask_train).sum(1) / mask_train.sum(1)
    return torch.dot(example_weights, per_example)


history = [{"step": 0, "loss": float(population_loss().detach())}]
for step in range(1, 2001):
    optimizer.zero_grad()
    loss = population_loss()
    loss.backward()
    optimizer.step()
    if step in (1, 5, 10) or step % 50 == 0:
        history.append({"step": step, "loss": float(population_loss().detach())})
torch.save(model.state_dict(), OUT / "masked_mlp.pt")


def learned_probability(state):
    v = torch.tensor([state], dtype=torch.long)
    v = torch.nn.functional.one_hot(v, num_classes=3).flatten(1).to(torch.float64)
    with torch.no_grad():
        return model(v).reshape(2, 2).softmax(-1).numpy()


def exact_probability(state):
    visible = [s for s in state if s != MASK]
    if not visible:
        return np.array([[P0, 1-P0], [P0, 1-P0]], dtype=float)
    if len(visible) == 1 or visible[0] == visible[1]:
        v = visible[0]
        return np.array([[1.0-v, float(v)], [1.0-v, float(v)]])
    # Fully visible 01/10 are absorbing in this sampler; this row is never queried.
    return np.full((2, 2), np.nan)


def kernel(probabilities, t):
    """One reverse iteration: each masked position reveals with probability 1/t."""
    transition = np.zeros((9, 9))
    reveal = 1.0 / t
    for i, state in enumerate(states):
        choices = []
        for position, token in enumerate(state):
            if token == MASK:
                p = probabilities[state][position]
                choices.append([(0, reveal*p[0]), (1, reveal*p[1]), (MASK, 1-reveal)])
            else:
                choices.append([(token, 1.0)])
        for (a, pa), (b, pb) in itertools.product(*choices):
            transition[i, state_index[(a, b)]] += pa * pb
    assert np.allclose(transition.sum(1), 1.0)
    return transition


def finite_chain(probabilities, n_steps):
    distribution = np.zeros(9)
    distribution[state_index[(MASK, MASK)]] = 1.0
    trace = [{"t": n_steps, "probabilities": distribution.tolist()}]
    for t in range(n_steps, 0, -1):
        distribution = distribution @ kernel(probabilities, t)
        if n_steps <= 5:
            trace.append({"t": t-1, "probabilities": distribution.tolist()})
    clean = np.array([distribution[state_index[s]] for s in clean_states])
    assert np.isclose(clean.sum(), 1.0)
    return {"steps": n_steps, "clean_probabilities": clean.tolist(),
            "valid_probability": float(clean[0] + clean[3]),
            "total_variation_to_data": float(0.5*np.abs(clean-target).sum()), "trace": trace}


def simulate_chain(probabilities, n_steps, seed):
    rng = np.random.default_rng(seed)
    x = np.full((N_SAMPLES, 2), MASK, dtype=int)
    for t in range(n_steps, 0, -1):
        old = x.copy()
        for state in states:
            select = np.all(old == state, axis=1)
            if not np.any(select) or MASK not in state:
                continue
            count = int(select.sum())
            for pos, token in enumerate(state):
                if token == MASK:
                    reveal = rng.random(count) < 1.0/t
                    draw = (rng.random(count) >= probabilities[state][pos, 0]).astype(int)
                    x[select, pos] = np.where(reveal, draw, MASK)
    return summarize_samples(x)


def summarize_samples(x):
    counts = [int(np.all(x == s, axis=1).sum()) for s in clean_states]
    return {"samples": len(x), "counts": counts, "probabilities": (np.array(counts)/len(x)).tolist(),
            "first_20": x[:20].tolist()}


def refill_distribution(probabilities, policy):
    initial_probs = probabilities[(MASK, MASK)]
    out = np.zeros(4)
    for a, b in clean_states:
        initial_mass = initial_probs[0, a] * initial_probs[1, b]
        if policy == "independent":
            out[clean_states.index((a, b))] += initial_mass
            continue
        keep = 0
        if policy == "confidence":
            keep = 0 if initial_probs[0, a] >= initial_probs[1, b] else 1
        replace = 1-keep
        observed = [a, b]
        observed[replace] = MASK
        conditional = probabilities[tuple(observed)][replace]
        for draw in (0, 1):
            result = [a, b]
            result[replace] = draw
            out[clean_states.index(tuple(result))] += initial_mass * conditional[draw]
    return {"policy": policy, "probabilities": out.tolist(),
            "valid_probability": float(out[0]+out[3]),
            "total_variation_to_data": float(0.5*np.abs(out-target).sum())}


def simulate_refill(probabilities, policy, seed):
    rng = np.random.default_rng(seed)
    initial_probs = probabilities[(MASK, MASK)]
    x = (rng.random((N_SAMPLES, 2)) >= initial_probs[:, 0]).astype(int)
    if policy != "independent":
        keep = np.zeros(N_SAMPLES, dtype=int)
        if policy == "confidence":
            keep = (initial_probs[1, x[:, 1]] > initial_probs[0, x[:, 0]]).astype(int)
        old = x.copy()
        for keep_pos in (0, 1):
            replace = 1-keep_pos
            for token in (0, 1):
                chosen = (keep == keep_pos) & (old[:, keep_pos] == token)
                obs = [MASK, MASK]
                obs[keep_pos] = token
                p0 = probabilities[tuple(obs)][replace, 0]
                x[chosen, replace] = (rng.random(int(chosen.sum())) >= p0).astype(int)
    return summarize_samples(x)


exact = {s: exact_probability(s) for s in states}
learned = {s: learned_probability(s) for s in states}
exact_rows, learned_rows = [], []
for n in (1, 2, 3, 5, 10, 20, 50):
    row = finite_chain(exact, n)
    expected = np.array([P0-P0*(1-P0)/n, P0*(1-P0)/n, P0*(1-P0)/n, 1-P0-P0*(1-P0)/n])
    assert np.allclose(row["clean_probabilities"], expected, atol=1e-13)
    row["analytic_valid_probability"] = 1-2*P0*(1-P0)/n
    if n in (1, 5, 20):
        row["monte_carlo"] = simulate_chain(exact, n, SEED+100+n)
    exact_rows.append(row)
    row_learned = finite_chain(learned, n)
    if n in (1, 5, 20):
        row_learned["monte_carlo"] = simulate_chain(learned, n, SEED+100+n)
    learned_rows.append(row_learned)

refill_exact = []
refill_learned = []
for i, policy in enumerate(("independent", "fixed_first", "confidence")):
    a = refill_distribution(exact, policy)
    a["monte_carlo"] = simulate_refill(exact, policy, SEED+200+i)
    refill_exact.append(a)
    b = refill_distribution(learned, policy)
    b["monte_carlo"] = simulate_refill(learned, policy, SEED+200+i)
    refill_learned.append(b)
assert np.allclose(refill_exact[1]["probabilities"], target)
assert np.allclose(refill_exact[2]["probabilities"], [.91, 0, 0, .09])

# Absorbing q: A,B,MASK. Start from known A, observe x2=MASK.
q1 = np.array([[.8,0,.2],[0,.8,.2],[0,0,1.]])
q2 = np.array([[.5,0,.5],[0,.5,.5],[0,0,1.]])
joint_prev_mask = q1[0] * q2[:, 2]
posterior = joint_prev_mask / joint_prev_mask.sum()
r = posterior[0]
logits = torch.tensor([math.log(.7), math.log(.3)], requires_grad=True)
pi = logits.softmax(-1)
p_reverse = torch.cat([r*pi, torch.tensor([1-r])])
q = torch.tensor(posterior)
positive = q > 0
kl = (q[positive] * (q[positive].log() - p_reverse[positive].log())).sum()
kl.backward()
grad = logits.grad.detach().numpy()
assert np.isclose(float(kl.detach()), -r*math.log(.7))
assert np.allclose(grad, r*(np.array([.7,.3])-np.array([1.,0.])))

result = {
    "settings": {"torch": torch.__version__, "numpy": np.__version__, "dtype": "float64", "device": "cpu",
                 "seed": SEED, "data": {"00": .7, "11": .3}, "state_order": [list(s) for s in states],
                 "clean_state_order": ["00","01","10","11"], "MASK": MASK,
                 "architecture": "onehot(2 positions x 3 states)->Linear(6,16)->Tanh->Linear(16,4)->2x2 logits",
                 "parameter_count": sum(p.numel() for p in model.parameters()),
                 "optimizer": "Adam", "learning_rate": .03, "steps": 2000,
                 "batch": "all six weighted data/mask combinations, exact population gradient",
                 "loss": "per-example average CE over masked positions; weighted by P(data)/3",
                 "nonempty_mask_patterns": patterns, "samples_per_procedure": N_SAMPLES},
    "training": {"population_optimum": -(P0*math.log(P0)+(1-P0)*math.log(1-P0))/3,
                 "history": history, "final_parameters": {k:v.detach().tolist() for k,v in model.state_dict().items()},
                 "masked_conditionals": {str(s): learned[s].tolist() for s in states if MASK in s}},
    "absorbing_KL": {"Q1": q1.tolist(), "Q2": q2.tolist(), "joint_x1_x2MASK_given_x0A": joint_prev_mask.tolist(),
                     "posterior_x1": posterior.tolist(), "prediction_x0": pi.detach().tolist(),
                     "predicted_reverse": p_reverse.detach().tolist(), "KL": float(kl.detach()),
                     "conditional_CE_weight": r, "mask_probability": float(joint_prev_mask.sum()),
                     "expected_CE_weight": float(joint_prev_mask.sum()*r),
                     "logit_gradient": grad.tolist(),
                     "expected_logit_gradient": (joint_prev_mask.sum()*grad).tolist()},
    "finite_chain_exact": exact_rows, "finite_chain_learned": learned_rows,
    "refill_exact": refill_exact, "refill_learned": refill_learned,
}
(OUT/"masked.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({
    "result": str(OUT/"masked.json"), "parameters": result["settings"]["parameter_count"],
    "loss_initial": history[0]["loss"], "loss_final": history[-1]["loss"],
    "loss_optimum": result["training"]["population_optimum"],
    "conditional_MM": learned[(2,2)].tolist(), "absorbing_KL": result["absorbing_KL"],
    "finite_exact": [{k:r[k] for k in ("steps","valid_probability","clean_probabilities")} for r in exact_rows],
    "refill_learned": [{k:r[k] for k in ("policy","probabilities","valid_probability","total_variation_to_data")} for r in refill_learned],
}, ensure_ascii=False, indent=2))
