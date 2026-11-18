"""Reproduce the lecture SDPA comparison with explicit tensors and device timing."""
from pathlib import Path
from argparse import ArgumentParser
from datetime import datetime, timezone
from statistics import median
import json
import time
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://colab.research.google.com/drive/1KoeKKIXSXI9b-pYg0kun3-uLQkP6p_hC?usp=sharing"

def attention(q, k, v, backend):
    with sdpa_kernel(backend):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)

def measure(call, device, warmup, repeats):
    for _ in range(warmup):
        call()
    synchronize(device)
    samples = []
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        call()
        synchronize(device)
        samples.append((time.perf_counter() - start) * 1000)
    return {"median_ms": median(samples), "min_ms": min(samples),
            "max_ms": max(samples), "samples_ms": samples}

def profile_operators(call):
    # CPU dispatcher events reveal which SDPA operator was selected.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        output = call()
    return sorted({e.key for e in prof.key_averages() if "attention" in e.key})

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    parser.add_argument("--lengths", default="32,64,128")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument("--output", default="experiments/output/fast-inference-workshop/flash-benchmark-corrected.json")
    args = parser.parse_args()
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(device_name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Choose cpu or cuda for this comparison.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this PyTorch runtime has no available CUDA device.")
    dtype_name = ("float16" if device.type == "cuda" else "float32") if args.dtype == "auto" else args.dtype
    dtype = getattr(torch, dtype_name)
    if device.type == "cuda" and dtype == torch.float32:
        raise ValueError("Use float16 or bfloat16 for this CUDA FlashAttention comparison.")
    lengths = [int(value) for value in args.lengths.split(",")]
    if min(lengths + [args.batch, args.heads, args.head_dim, args.repeats, args.threads]) <= 0:
        raise ValueError("Shapes, repeats, and threads must be positive.")
    if args.warmup < 0:
        raise ValueError("warmup must be nonnegative.")
    torch.set_num_threads(args.threads)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    tolerance = {
        torch.float32: {"atol": 1e-5, "rtol": 1e-4},
        torch.float16: {"atol": 1e-2, "rtol": 1e-2},
        torch.bfloat16: {"atol": 4e-2, "rtol": 4e-2},
    }[dtype]
    result = {
        "source_url": SOURCE,
        "source_snapshot": "sources/code/ml2026-flash-lecture.ipynb",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "dtype": str(dtype),
        "shape_settings": {"batch": args.batch, "heads": args.heads, "head_dim": args.head_dim},
        "is_causal": True,
        "seed": args.seed,
        "cpu_threads": args.threads,
        "timing": "perf_counter; CUDA is synchronized before and after every timed call",
        "warmup": args.warmup,
        "repeats": args.repeats,
        "numeric_tolerance": tolerance,
        "results": [],
    }
    with torch.inference_mode():
        for length in lengths:
            shape = (args.batch, args.heads, length, args.head_dim)
            q, k, v = [torch.randn(shape, device=device, dtype=dtype, generator=generator) for _ in range(3)]
            print(f"L={length}; q={q.device}/{q.dtype}; k={k.device}/{k.dtype}; v={v.device}/{v.dtype}")
            naive = lambda: attention(q, k, v, SDPBackend.MATH)
            flash = lambda: attention(q, k, v, SDPBackend.FLASH_ATTENTION)
            expected, actual = naive(), flash()
            torch.testing.assert_close(actual, expected, **tolerance)
            row = {
                "length": length, "shape": list(shape),
                "input_devices": [str(x.device) for x in (q, k, v)],
                "output_devices": [str(expected.device), str(actual.device)],
                "max_absolute_error": (expected.float() - actual.float()).abs().max().item(),
                "numeric_check_passed": True,
                "math": measure(naive, device, args.warmup, args.repeats),
                "flash_backend": measure(flash, device, args.warmup, args.repeats),
            }
            row["median_speedup"] = row["math"]["median_ms"] / row["flash_backend"]["median_ms"]
            row["math_operators"] = profile_operators(naive)
            row["flash_operators"] = profile_operators(flash)
            result["results"].append(row)
    result["passed"] = True
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("Saved:", output)

if __name__ == "__main__":
    main()
