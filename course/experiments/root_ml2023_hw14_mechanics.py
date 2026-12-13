"""Small, executed examples for the actual 2023 HW14 bookkeeping and reductions."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from root_ml2023_hw14_train import official_namespace, ROOT, TODO

def run(output):
    torch.set_num_threads(2)
    ns = official_namespace()
    cumulative, latest_only = [], []
    for latest, rows in [(False, cumulative), (True, latest_only)]:
        model = nn.Linear(5, 1, bias=False)
        with torch.no_grad(): model.weight.fill_(1.)
        guard = ns["mas"](model, None, "cpu")
        previous = []
        for task in range(5):
            x = torch.zeros(1, 5); x[0, task] = 2 ** -.5
            loader = DataLoader(TensorDataset(x, torch.zeros(1, dtype=torch.long)), batch_size=1)
            previous.append(guard._precision_matrices)
            guard = ns["mas"](model, loader, "cpu", prev_guards=previous[-1:] if latest else previous)
            rows.append(guard._precision_matrices["weight"].tolist()[0])
    scalar = nn.Linear(1, 1)
    with torch.no_grad():
        scalar.weight.fill_(1.); scalar.bias.fill_(1.)
    x = torch.tensor([[-.5], [.5]])
    grads = [float(torch.autograd.grad(scalar(z[None]).square().sum(), scalar.weight)[0])
             for z in x]
    batch_gradient = float(torch.autograd.grad(scalar(x).square().mean(), scalar.weight)[0])
    whole = nn.Identity()
    logits = torch.zeros(10000, 10); logits[:, 1] = 1
    logits[:6500, 0] = 2; logits[8192:8592, 0] = 2
    labels = torch.zeros(10000, dtype=torch.long)
    loader = DataLoader(TensorDataset(logits, labels), batch_size=8192)
    full_accuracy = ns["evaluate"](whole, loader, "cpu")
    batch_sizes = [len(y) for _, y in loader]
    batch_accuracies = [float((z.argmax(1) == y).float().mean()) for z, y in loader]
    ns["sample_spherical"] = lambda npoints, ndim: torch.tensor([[1., -1.], [0., 0.]])
    projector = nn.Linear(2, 2, bias=False)
    with torch.no_grad(): projector.weight.copy_(torch.eye(2))
    small = DataLoader(TensorDataset(torch.tensor([[1., 2.]]), torch.zeros(1, dtype=torch.long)), batch_size=1)
    scp = ns["scp"](projector, small, L=2, device="cpu")
    slice_gradients = []
    for direction in [torch.tensor([1., 0.]), torch.tensor([-1., 0.])]:
        s = projector(torch.tensor([[1., 2.]])).mean(0) @ direction
        slice_gradients.append(torch.autograd.grad(s, projector.weight)[0])
    average_of_squares = torch.stack([g.square() for g in slice_gradients]).mean(0)

    # SI update is called before backward/step, so it records the previous step.
    one = nn.Linear(1, 2, bias=False)
    with torch.no_grad(): one.weight.copy_(torch.tensor([[.2], [-.2]]))
    guard = ns["si"](one, None, .1, "cpu")
    optimizer = torch.optim.SGD(one.parameters(), lr=.1)
    one.zero_grad()
    trajectory = []
    for step, label in enumerate([1, 0, 1], 1):
        loss = nn.functional.cross_entropy(one(torch.ones(1, 1)), torch.tensor([label]))
        total = loss + guard.penalty(one)
        before = one.weight.detach().clone()
        guard.update(one)
        recorded_w = guard.W["weight"].clone()
        optimizer.zero_grad()
        total.backward()
        gradient = one.weight.grad.detach().clone()
        optimizer.step()
        actual = -gradient * (one.weight.detach() - before)
        trajectory.append(dict(step=step, weight_before=before.flatten().tolist(),
                               gradient=gradient.flatten().tolist(),
                               weight_after=one.weight.detach().flatten().tolist(),
                               contribution_of_this_update=actual.flatten().tolist(),
                               recorded_W_before_update=recorded_w.flatten().tolist()))
    after_task = ns["si"](one, small, .1, "cpu")
    parameter_count = sum(p.numel() for p in ns["Model"]().parameters())
    report = dict(
        parameter_count=parameter_count, float32_parameter_bytes=4*parameter_count,
        original_train_batches=(60000+127)//128, original_test_batch_sizes=batch_sizes,
        original_updates_per_method=((60000+127)//128)*10*5,
        subset_train_batches=(1000+127)//128, subset_updates_per_method=((1000+127)//128)*10*5,
        original_guard_recurrence=cumulative, last_guard_only_recurrence=latest_only,
        mas_gradient_reduction=dict(inputs=[-.5,.5], weights=1., bias=1.,
          output=[.5,1.5], individual_parameter_gradients=grads,
          mean_absolute_per_sample=float(np.mean(np.abs(grads))),
          absolute_mean_batch_gradient=abs(batch_gradient)),
        original_evaluate_demo=dict(correct_by_batch=[6500,400], batch_sizes=batch_sizes,
          original_full_accuracy=full_accuracy, individual_batch_accuracies=batch_accuracies,
          unweighted_mean_of_batch_accuracies=float(np.mean(batch_accuracies))),
        metric_scope_demo=dict(old_accuracy=90., newly_added_task_accuracy=20.,
          original_one_task_mean=90., new_two_task_mean=(90.+20.)/2),
        scp_opposite_projections=dict(vectors=[[1,0],[-1,0]], batch_mean_output=[1,2],
          original_square_after_mean=scp._precision_matrices["weight"].tolist(),
          comparison_mean_of_squares=average_of_squares.tolist()),
        si_three_step_trace=trajectory,
        si_final_omega=after_task._n_omega["weight"].flatten().tolist(),
        mas_todo=TODO)
    output = Path(output); output.mkdir(exist_ok=True, parents=True)
    (output / "mechanics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/output/root-ml2023-hw14/default")
    args = parser.parse_args()
    run(ROOT / args.output)
