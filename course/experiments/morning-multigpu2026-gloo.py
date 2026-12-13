r"""Two real CPU/Gloo ranks: gradient averaging, accumulation, and sharded Adam.
Run from the project root:
  .qa\torch-env\Scripts\python.exe experiments\morning-multigpu2026-gloo.py
"""
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
import json
import tempfile
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments/output/morning-multigpu2026"
DTYPE = torch.float64
CASES = [
    "full_batch",
    "accumulate_scaled",
    "accumulate_unscaled",
    "unequal_rank_mean",
    "unequal_window_weighted",
    "unequal_window_divided_again",
]

def fresh_model():
    model = torch.nn.Linear(1, 1, bias=False, dtype=DTYPE)
    with torch.no_grad():
        model.weight.zero_()
    return model

def reference_step(values):
    x = torch.tensor(values, dtype=DTYPE).reshape(-1, 1)
    model = fresh_model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loss = (0.5 * (model(x) - 2 * x).square()).mean()
    loss.backward()
    gradient = model.weight.grad.item()
    opt.step()
    return {
        "inputs": values, "loss": loss.item(),
        "gradient": gradient, "weight_after": model.weight.item()
    }

def run_ddp_case(rank, world, name):
    unequal = name.startswith("unequal")
    local_values = ([1.0, 2.0] if rank == 0 else
                    ([3.0, 4.0, 5.0] if unequal else [3.0, 4.0]))
    global_values = [1.0, 2.0, 3.0, 4.0, 5.0] if unequal else [1.0, 2.0, 3.0, 4.0]
    if name.startswith("accumulate"):
        chunks = [[v] for v in local_values]
    elif name.startswith("unequal_window"):
        chunks = [[local_values[0]], local_values[1:]]
    else:
        chunks = [local_values]
    count = torch.tensor(float(len(local_values)), dtype=DTYPE)
    dist.all_reduce(count, op=dist.ReduceOp.SUM)
    total_count = count.item()

    # all_reduce is a sum; DDP's default reducer additionally averages by world.
    local_mean_gradient = -2.0 * sum(v * v for v in local_values) / len(local_values)
    reduced = torch.tensor(local_mean_gradient, dtype=DTYPE)
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)

    model = DDP(fresh_model())
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    opt.zero_grad(set_to_none=True)
    snapshots = []
    for index, values in enumerate(chunks):
        # no_sync must cover forward as well as backward.
        context = model.no_sync() if index + 1 < len(chunks) else nullcontext()
        with context:
            x = torch.tensor(values, dtype=DTYPE).reshape(-1, 1)
            individual_losses = 0.5 * (model(x) - 2 * x).square()
            if name.startswith("unequal_window"):
                # Denominator includes every valid item in the full window.
                loss = individual_losses.sum() * world / total_count
                if name == "unequal_window_divided_again":
                    loss = loss / len(chunks)
            else:
                loss = individual_losses.mean()
                if name == "accumulate_scaled":
                    loss = loss / len(chunks)
            loss.backward()
        snapshots.append({
            "microbatch": index + 1, "inputs": values,
            "scaled_loss": loss.item(),
            "gradient_after_backward": model.module.weight.grad.item(),
            "synchronized": index + 1 == len(chunks)
        })
    gradient = model.module.weight.grad.item()
    opt.step()
    record = {
        "rank": rank, "inputs": local_values,
        "local_count": len(local_values), "window_global_count": total_count,
        "local_mean_gradient": local_mean_gradient,
        "all_reduce_sum_of_local_means": reduced.item(),
        "average_of_local_means": reduced.item() / world,
        "snapshots": snapshots, "ddp_gradient": gradient,
        "weight_after": model.module.weight.item(),
    }
    records = [None] * world
    dist.all_gather_object(records, record)
    reference = reference_step(global_values)
    expected_gradient = {
        "full_batch": -15.0,
        "accumulate_scaled": -15.0,
        "accumulate_unscaled": -30.0,
        "unequal_rank_mean": -115.0 / 6.0,
        "unequal_window_weighted": -22.0,
        "unequal_window_divided_again": -11.0,
    }[name]
    torch.testing.assert_close(
        torch.tensor(gradient, dtype=DTYPE),
        torch.tensor(expected_gradient, dtype=DTYPE), atol=1e-12, rtol=1e-12
    )
    return {
        "name": name, "ranks": records,
        "single_process_global_mean": reference,
        "matches_global_mean": abs(gradient - reference["gradient"]) < 1e-12,
        "gradient_error_from_global_mean": gradient - reference["gradient"],
    }

GRADIENTS = [
    [[1., 2., 3., 4.], [3., 4., 5., 6.]],
    [[-2., 1., 4., 2.], [2., -3., 0., 6.]],
    [[1., -2., 3., -4.], [-3., 2., -1., 2.]],
]

def sharded_adam(rank, world):
    initial = torch.tensor([1., 2., 3., 4.], dtype=DTYPE)
    shard = torch.nn.Parameter(initial.chunk(world)[rank].clone())
    opt = torch.optim.Adam([shard], lr=0.05, betas=(0.9, 0.99), eps=1e-8)
    reference = torch.nn.Parameter(initial.clone())
    full_opt = torch.optim.Adam([reference], lr=0.05, betas=(0.9, 0.99), eps=1e-8)
    steps = []
    for step, local_grads in enumerate(GRADIENTS, start=1):
        gradient = torch.tensor(local_grads[rank], dtype=DTYPE)
        dist.all_reduce(gradient, op=dist.ReduceOp.SUM)
        gradient /= world
        opt.zero_grad(set_to_none=True)
        shard.grad = gradient.chunk(world)[rank].clone()
        opt.step()
        pieces = [torch.empty_like(shard) for _ in range(world)]
        dist.all_gather(pieces, shard.detach())
        reconstructed = torch.cat(pieces)

        full_opt.zero_grad(set_to_none=True)
        full_opt.param_groups[0]["params"][0].grad = torch.tensor(
            local_grads, dtype=DTYPE
        ).mean(dim=0)
        full_opt.step()
        torch.testing.assert_close(reconstructed, reference, atol=1e-12, rtol=1e-12)
        steps.append({
            "step": step, "average_gradient": gradient.tolist(),
            "reconstructed_weights": reconstructed.tolist(),
            "reference_weights": reference.detach().tolist(),
            "max_abs_error": (reconstructed - reference.detach()).abs().max().item(),
            "owned_weights": shard.detach().tolist(),
            "exp_avg": opt.state[shard]["exp_avg"].tolist(),
            "exp_avg_sq": opt.state[shard]["exp_avg_sq"].tolist(),
        })
    record = {
        "rank": rank, "owned_parameter_indices": list(range(2 * rank, 2 * rank + 2)),
        "moment_elements": opt.state[shard]["exp_avg"].numel(),
        "second_moment_elements": opt.state[shard]["exp_avg_sq"].numel(),
        "steps": steps,
    }
    all_records = [None] * world
    dist.all_gather_object(all_records, record)
    return {
        "method": "manual optimizer sharding with real Gloo all_reduce and all_gather",
        "optimizer": "Adam, float64, lr=0.05, betas=(0.9,0.99), eps=1e-8",
        "initial_weights": initial.tolist(),
        "local_gradients_by_step_and_rank": GRADIENTS,
        "ranks": all_records,
        "full_reference_moment_elements": full_opt.state[reference]["exp_avg"].numel(),
        "full_reference_second_moment_elements": full_opt.state[reference]["exp_avg_sq"].numel(),
    }

def worker(rank, world, rendezvous_uri, output_path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous_uri,
        rank=rank, world_size=world, timeout=timedelta(seconds=60)
    )
    cases = [run_ddp_case(rank, world, name) for name in CASES]
    sharded = sharded_adam(rank, world)
    if rank == 0:
        report = {
            "torch_version": torch.__version__, "backend": dist.get_backend(),
            "world_size": world, "device": "cpu", "dtype": "float64",
            "loss_definition": "mean of 0.5 * (w*x - 2*x)^2",
            "ddp_cases": cases, "sharded_adam": sharded,
        }
        Path(output_path).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    dist.barrier()
    dist.destroy_process_group()

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    output_path = OUT / "gloo-results.json"
    # This host accepts FileStore in its ASCII system-temporary path.
    with tempfile.TemporaryDirectory(prefix="morning-multigpu-gloo-") as temp:
        rendezvous_uri = (Path(temp) / "store").resolve().as_uri()
        mp.spawn(worker, args=(2, rendezvous_uri, str(output_path)), nprocs=2, join=True)
    result = json.loads(output_path.read_text(encoding="utf-8"))
    print(json.dumps({
        "saved": str(output_path.relative_to(ROOT)),
        "backend": result["backend"], "world_size": result["world_size"],
        "gradients": {c["name"]: c["ranks"][0]["ddp_gradient"] for c in result["ddp_cases"]},
        "sharded_adam_max_error": max(
            s["max_abs_error"] for r in result["sharded_adam"]["ranks"] for s in r["steps"]
        ),
    }, ensure_ascii=False))

if __name__ == "__main__":
    main()
