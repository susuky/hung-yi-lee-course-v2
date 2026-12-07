"""Notebook entry points for the 2015 RBM lesson.
The numerical implementation is rbm2015_examples.py; each run uses a separate directory.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import rbm2015_examples as core

DEFAULT_CONFIG = {
    "weight_scale": 1.0, "likelihood_eta": 0.1,
    "mixing_scales": [0.0, 1.0, 2.0, 4.0], "mixing_steps": [0, 1, 2, 5, 10, 50],
    "sample_eta": 0.05, "sample_updates": 6, "sample_seed": 23,
    "mean_field_iterations": 12, "dbn_eta": 0.2, "dbn_updates": 20,
    "autoencoder_eta": 0.1, "denoising_keep": 0.75,
    "contractive_lambda": 0.1, "margin_gamma": 1.0
}

def calculate(config):
    c = dict(config)
    groups = {
        "score_features": core.score_features(),
        "rbm_exact": core.exact_example(c["weight_scale"]),
        "likelihood_gradient": core.likelihood_gradient(c["likelihood_eta"], c["weight_scale"]),
        "gibbs_kernel": core.gibbs_kernel(c["mixing_scales"], c["mixing_steps"]),
        "sampled_learning": core.sampled_learning(c["sample_eta"], c["sample_updates"], c["sample_seed"]),
        "gaussian_poisson": core.gaussian_poisson(),
        "dbm_mean_field": core.dbm_mean_field(c["mean_field_iterations"]),
        "dbn_bound": core.dbn_bound(c["dbn_eta"], c["dbn_updates"]),
        "tied_autoencoder": core.tied_autoencoder(c["autoencoder_eta"]),
        "denoising_contractive": core.denoising_contractive(c["denoising_keep"], c["contractive_lambda"]),
        "margin_bound": core.margin_bound(c["margin_gamma"]),
        "layer_dimensions": core.layer_dimensions(),
        "text_similarity": core.text_similarity(),
    }
    return core.plain({"convention": "Positive score S, p=exp(S)/Z; W is hidden-by-visible",
                       "config": c, "groups": groups})

def save_run(result, output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "config.json").write_text(json.dumps(result["config"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out

def state_labels(values):
    return ["".join(str(int(v)) for v in row) for row in values]

def parameter_names(hidden, visible):
    return [f"W[{h},{v}]" for h in range(hidden) for v in range(visible)] + \
           [f"b[{h}]" for h in range(hidden)] + [f"c[{v}]" for v in range(visible)]

def table(output_dir, name, data, columns=None, index=None):
    frame = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data, columns=columns, index=index)
    path = Path(output_dir) / (name + ".csv")
    frame.to_csv(path, index=index is not None, float_format="%.12g")
    return frame

def sampling_table(group):
    rows = []
    for method, records in group["methods"].items():
        for record in records:
            for kind in ["hidden", "visible"]:
                probabilities = np.asarray(record[kind + "_prob"])
                uniforms = np.asarray(record["uniform_" + kind])
                samples = np.asarray(record["sampled_" + kind])
                for particle, unit in np.ndindex(probabilities.shape):
                    rows.append({"method": method, "update": record["update"], "particle": particle,
                                 "unit_kind": kind, "unit": unit, "probability": probabilities[particle, unit],
                                 "uniform": uniforms[particle, unit], "sample": int(samples[particle, unit])})
    return pd.DataFrame(rows)

def sampled_parameter_table(group):
    rows = []
    names = parameter_names(2, 4)
    for method, records in group["methods"].items():
        for record in records:
            for j, name in enumerate(names):
                rows.append({"method": method, "update": record["update"], "parameter": name,
                             "before": record["before"][j], "gradient": record["gradient"][j],
                             "after": record["after"][j]})
    return pd.DataFrame(rows)
