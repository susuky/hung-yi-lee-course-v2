"""Editable examples, run from the project root with:
.qa/torch-env/Scripts/python.exe -m experiments.contrastive_decoding_playground
"""
import json
import numpy as np
from experiments.contrastive_decoding_examples import guided, jsd

p = np.array([50, 30, 19, 1], dtype=float)
q = np.array([80, 5, 14.9999, 0.0001], dtype=float)
p /= p.sum()
q /= q.sum()
strengths = [0.0, 0.2, 1.0]
cutoff = 0.1
mature = np.array([0.60, 0.25, 0.15])
early = {
    8: np.array([0.20, 0.60, 0.20]),
    16: np.array([0.50, 0.30, 0.20]),
    24: np.array([0.55, 0.27, 0.18]),
}
divergences = {layer: jsd(mature, prob) for layer, prob in early.items()}
chosen = max(divergences, key=divergences.get)
prompt_length, output_length, negative_length = 64, 32, 3
triggers = [5, 11, 23]
prefix_positions = sum(prompt_length + position - 1 for position in triggers)
suffix_positions = len(triggers) * negative_length
print(json.dumps({
    "inputs": {"p": p.tolist(), "q": q.tolist(), "cutoff": cutoff},
    "guidance": {strength: guided(p, q, strength, cutoff=cutoff)
                 for strength in strengths},
    "jsd_p_q_nats": jsd(p, q),
    "dola": {"jsd_nats": divergences, "chosen_layer": chosen,
             "adjusted": guided(mature, early[chosen], 1,
                                cutoff=cutoff, original_cd=True)},
    "token_positions": {
        "main": prompt_length + output_length - 1,
        "triggered_prefix_recomputations": prefix_positions,
        "full_negative_recomputations": prefix_positions + suffix_positions,
        "mti_extra_suffix": suffix_positions,
    },
}, indent=2, allow_nan=False))
