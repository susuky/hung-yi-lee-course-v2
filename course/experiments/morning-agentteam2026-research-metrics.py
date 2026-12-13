"""Authored arithmetic example following autoresearch evaluate_bpb's aggregation.
Probabilities and ASCII target strings are chosen for this lesson; no model fit.
"""
import json
import math
from pathlib import Path

targets = [
    {"token": "ab", "probability": 0.25, "byte_length": 2},
    {"token": "c", "probability": 0.125, "byte_length": 1},
    {"token": "<BOS>", "probability": 0.01, "byte_length": 0},
]
ordinary = [x for x in targets if x["byte_length"] > 0]
total_nats = sum(-math.log(x["probability"]) for x in ordinary)
total_bytes = sum(x["byte_length"] for x in ordinary)
bpb = total_nats / (math.log(2) * total_bytes)
joined_probability = 0.25 * 0.125
joined_bpb = -math.log(joined_probability) / (math.log(2) * 3)
result = {
    "source": "Authored ASCII probability example; matches the aggregation in saved prepare.py lines 343–365",
    "targets": targets,
    "included_targets": len(ordinary),
    "total_nats": total_nats,
    "total_bits": total_nats / math.log(2),
    "total_bytes": total_bytes,
    "bpb": bpb,
    "average_bits_per_token": (total_nats / math.log(2)) / len(ordinary),
    "joined_probability": joined_probability,
    "joined_bpb": joined_bpb,
}
out = Path("experiments/output/morning-agentteam2026-research/metrics-example.json")
out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False))
