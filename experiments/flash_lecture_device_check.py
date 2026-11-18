"""Inspect the lecture notebook tensors and profile its original attention functions."""
from pathlib import Path
import json
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "sources/code/ml2026-flash-lecture.ipynb"
notebook = json.loads(path.read_text(encoding="utf-8"))
sources = ["".join(c.get("source", [])) for c in notebook["cells"]]
assert len(sources) == 16
assert "set_default_device" not in "\n".join(sources)
assert "set_default_tensor_type" not in "\n".join(sources)
env = {"torch": torch, "F": F, "sdpa_kernel": sdpa_kernel, "SDPBackend": SDPBackend}
exec(compile(sources[4], "official-flash-lecture-cell4", "exec"), env)
exec(compile(sources[6], "official-flash-lecture-cell6", "exec"), env)
q, k, v = (env[name] for name in ("q", "k", "v"))
assert q.device.type == k.device.type == v.device.type == "cpu"
assert q.dtype == k.dtype == v.dtype == torch.float32
records = {}
for name in ("run_naive_attention", "run_flash_attention"):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        output = env[name](q, k, v)
    operators = sorted({event.key for event in prof.key_averages() if "attention" in event.key})
    records[name] = {"input_device": str(q.device), "dtype": str(q.dtype),
                     "output_device": str(output.device), "shape": list(output.shape),
                     "attention_operators": operators}
result = {
    "source_url": "https://colab.research.google.com/drive/1KoeKKIXSXI9b-pYg0kun3-uLQkP6p_hC?usp=sharing",
    "source_path": str(path.relative_to(ROOT)),
    "source_read": "all 16 cells",
    "torch_version": torch.__version__,
    "local_cuda_available": torch.cuda.is_available(),
    "source_initialization": "No set_default_device or set_default_tensor_type call in notebook",
    "source_tensor_creation_cells": [6, 10],
    "source_tensor_creation": "torch.randn(B,H,L,D), without device or dtype",
    "source_benchmark_cell": 8,
    "source_benchmark_timing": "CUDA start/end events around calls with CPU inputs; warmup=1, repeats=3, elapsed_time/repeats",
    "profile": records,
    "numerical_max_absolute_error": (env["out_naive"] - env["out_flash"]).abs().max().item(),
    "passed": True
}
out = ROOT / "experiments/output/fast-inference-workshop/flash-lecture-device-check.json"
out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
