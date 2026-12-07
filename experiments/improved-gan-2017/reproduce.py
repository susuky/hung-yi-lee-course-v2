"""Recompute lecture examples and evaluate the supplied trained models."""
from pathlib import Path
import argparse, json, subprocess, sys
import numpy as np
import torch
import mechanics
import image_objectives
import plots
from train import MLP, CENTERS, gradient_norms

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

def evaluate_models():
    data = np.load(OUT / "fixed-study.npz")
    real, fake, interp = [torch.from_numpy(data[k]) for k in ["real","fake","interpolates"]]
    axis = data["axis"]
    xx, yy = np.meshgrid(axis, axis)
    grid = torch.from_numpy(np.c_[xx.ravel(), yy.ravel()].astype(np.float32))
    fixed = {}
    for name in ["clip_001", "clip_01", "gp_10"]:
        d = MLP()
        d.load_state_dict(torch.load(OUT / (name + "-critic.pt"), map_location="cpu", weights_only=True))
        d.eval()
        with torch.no_grad():
            gap = float(d(real).mean() - d(fake).mean())
            surface = d(grid).reshape(121,121).numpy()
        norms = gradient_norms(d, interp).numpy()
        fixed[name] = {
            "gap":gap, "gradient_norm_mean":float(norms.mean()),
            "gradient_norm_quantiles_0_10_50_90_100":np.quantile(norms,[0,.1,.5,.9,1]).tolist(),
            "max_surface_difference_from_saved":float(np.max(np.abs(surface-data[name+"_surface"]))),
            "max_norm_difference_from_saved":float(np.max(np.abs(norms-data[name+"_norms"]))),
        }
    joint = np.load(OUT / "joint-study.npz")
    states = torch.load(OUT / "joint-models.pt", map_location="cpu", weights_only=True)
    g = MLP(nout=2)
    g.load_state_dict(states["generator"])
    g.eval()
    z = torch.from_numpy(joint["z"])
    with torch.no_grad():
        samples = g(z)
        distances = torch.linalg.vector_norm(samples.double()[:,None,:]-CENTERS.double()[None,:,:], dim=2)
        closest, indices = distances.min(dim=1)
        within = closest < (.02/1.414*3)
    last_key = max((k for k in joint.files if k.startswith("samples_")),key=lambda k:int(k[8:]))
    return {
        "fixed":fixed,
        "joint":{
            "samples":len(z), "nearest_mode_counts":torch.bincount(indices,minlength=8).tolist(),
            "fraction_within_3sigma":float(within.float().mean()),
            "median_nearest_distance":float(torch.quantile(closest, .5)),
            "mode_coverage_within_3sigma":int(torch.unique(indices[within]).numel()),
            "max_sample_difference_from_saved":float(np.max(np.abs(samples.numpy()-joint[last_key]))),
        },
    }

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--train",action="store_true",help="Repeat all 18,000 fixed-critic and 30,000 joint optimizer updates.")
    args=parser.parse_args()
    if args.train:
        subprocess.run([sys.executable,str(ROOT/"train.py")],check=True,cwd=ROOT)
    mathematical=mechanics.run_all()
    (OUT/"mechanics-results.json").write_text(json.dumps(mathematical,ensure_ascii=False,indent=2),encoding="utf-8")
    objectives=image_objectives.run()
    (OUT/"image-objective-results.json").write_text(json.dumps(objectives,indent=2),encoding="utf-8")
    plots.render()
    evaluations=evaluate_models()
    result={
        "mathematics_groups":list(mathematical),
        "gradient_penalty_example":mathematical["gradients"]["input_gradient"],
        "saddle_one_step":mathematical["saddle"]["bilinear_one_step"],
        "transport_W1":mathematical["transport"]["W1"],
        "paired_first_step":objectives["paired"][0],
        "cycle_first_step":objectives["cycle"][0],
        "trained_model_evaluation":evaluations,
    }
    (OUT/"reproduced-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
