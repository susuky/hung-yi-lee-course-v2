"""Train a two-step binary diffusion model with fixed q and four reverse logits."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=20261111)
parser.add_argument("--steps", type=int, default=4000)
parser.add_argument("--exact-steps", type=int, default=800)
parser.add_argument("--batch-size", type=int, default=256)
args = parser.parse_args()
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(args.seed)
OUT = Path("experiments/output/morning-elbo2026")
OUT.mkdir(parents=True, exist_ok=True)
Q1 = torch.tensor([[0.9, 0.1], [0.1, 0.9]])
Q2 = torch.full((2, 2), 0.5)
PDATA = torch.tensor([0.75, 0.25])
paths = torch.tensor(list(itertools.product([0, 1], repeat=3)))
x0, x1, x2 = paths.T
logq = Q1[x0, x1].log() + Q2[x1, x2].log()
q_joint = PDATA[x0] * logq.exp()


def reverse_log_joint(logits, a, b, c):
    # logits[0,b] = logit p(x0=1|x1=b).
    # logits[1,c] = logit p(x1=1|x2=c).
    l1 = F.logsigmoid(torch.where(a == 1, logits[0, b], -logits[0, b]))
    l2 = F.logsigmoid(torch.where(b == 1, logits[1, c], -logits[1, c]))
    return -np.log(2.0) + l1 + l2


def exact_loss(logits):
    return -(q_joint * (reverse_log_joint(logits, x0, x1, x2) - logq)).sum()


@torch.no_grad()
def evaluate(logits):
    logp_joint = reverse_log_joint(logits, x0, x1, x2)
    model_p = torch.stack([logp_joint[x0 == v].exp().sum() for v in [0, 1]])
    loss = -(q_joint * (logp_joint - logq)).sum()
    nll = -(PDATA * model_p.log()).sum()
    posterior_kl = (q_joint * (logq - logp_joint + model_p[x0].log())).sum()
    assert abs(float(loss - nll - posterior_kl)) < 1e-12
    assert abs(float(model_p.sum()) - 1.0) < 1e-12
    return dict(negative_elbo=float(loss), exact_nll=float(nll),
                posterior_kl=float(posterior_kl), model_p_x0=model_p.tolist(),
                logits=logits.tolist(), reverse_probability_one=logits.sigmoid().tolist())


def draw_forward(batch_size, generator):
    a = (torch.randint(4, (batch_size,), generator=generator) == 3).long()
    b = a ^ (torch.rand(batch_size, generator=generator) < 0.1).long()
    c = b ^ (torch.rand(batch_size, generator=generator) < 0.5).long()
    lq = Q1[a, b].log() + Q2[b, c].log()
    return a, b, c, lq


@torch.no_grad()
def generate(logits, count, seed):
    generator = torch.Generator().manual_seed(seed)
    c = (torch.rand(count, generator=generator) < 0.5).long()
    p1 = logits[1, c].sigmoid()
    b = (torch.rand(count, generator=generator) < p1).long()
    p0 = logits[0, b].sigmoid()
    a = (torch.rand(count, generator=generator) < p0).long()
    counts = torch.bincount(a, minlength=2)
    return dict(seed=seed, count=count, counts_x0=counts.tolist(),
                fractions_x0=(counts / count).tolist(),
                paths_x2_x1_x0=torch.stack([c[:12], b[:12], a[:12]], dim=1).tolist())


initial_logits = torch.zeros((2, 2), requires_grad=True)
initial_gradient = torch.autograd.grad(exact_loss(initial_logits), initial_logits)[0]
hand_gradient = torch.tensor([[0.325, -0.075], [0.1, 0.1]])
assert torch.max(torch.abs(initial_gradient - hand_gradient)) < 1e-12
one_step = evaluate(initial_logits.detach() - initial_gradient)
analytic_prob = torch.tensor([[1 / 28, 0.75], [0.3, 0.3]])
analytic_logits = torch.logit(analytic_prob)
analytic = evaluate(analytic_logits)
assert abs(analytic["model_p_x0"][1] - 0.25) < 1e-12
assert abs(analytic["posterior_kl"]) < 1e-12

histories = {}
models = {}
for mode, steps, rate in [("exact", args.exact_steps, 1.0),
                          ("sampled", args.steps, 0.25)]:
    logits = torch.zeros((2, 2), requires_grad=True)
    optimizer = torch.optim.SGD([logits], lr=rate)
    generator = torch.Generator().manual_seed(args.seed)
    logs = [{"step": 0, **evaluate(logits)}]
    requested = {1, 2, 5, 10, 20, 50, 100, 200, 400, 800, 1200, 2000, 3000, 4000, steps}
    first_sampled_gradient = None
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        if mode == "exact":
            loss = exact_loss(logits)
        else:
            a, b, c, lq = draw_forward(args.batch_size, generator)
            loss = -(reverse_log_joint(logits, a, b, c) - lq).mean()
        loss.backward()
        if mode == "sampled" and step == 1:
            first_sampled_gradient = logits.grad.tolist()
        optimizer.step()
        if step in requested:
            logs.append({"step": step, **evaluate(logits)})
    histories[mode] = dict(learning_rate=rate, steps=steps, history=logs,
                           first_sampled_gradient=first_sampled_gradient)
    models[mode] = dict(final=evaluate(logits),
                       samples=generate(logits, 20000, args.seed + (1 if mode == "exact" else 2)))

path_rows = []
for row, mass, conditional in zip(paths.tolist(), q_joint.tolist(), logq.exp().tolist()):
    path_rows.append(dict(path_x0_x1_x2=row, forward_conditional=conditional,
                          data_and_path_mass=mass))
result = dict(
    config=vars(args), torch_version=torch.__version__, numpy_version=np.__version__,
    device="cpu", dtype="float64", threads=1, state_labels=[0, 1],
    data=[0, 0, 0, 1], forward_first_flip=0.1, forward_second_flip=0.5,
    prior_x2=[0.5, 0.5],
    logit_rows=["p(x0=1|x1=0), p(x0=1|x1=1)",
                "p(x1=1|x2=0), p(x1=1|x2=1)"],
    data_and_forward_paths=path_rows,
    initial=evaluate(initial_logits), initial_gradient=initial_gradient.tolist(),
    hand_gradient=hand_gradient.tolist(), exact_first_step_lr1=one_step,
    analytic_optimum=analytic, training=histories, trained_models=models)
(OUT / "binary-training.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
print(json.dumps({"initial": result["initial"], "initial_gradient": result["initial_gradient"],
                  "one_step": one_step, "analytic": analytic, "trained": models,
                  "output": str(OUT / "binary-training.json")},
                 ensure_ascii=False, indent=2))
