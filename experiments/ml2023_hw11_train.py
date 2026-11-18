"""2023 HW11: original CNN, fixed images, three checkpoint feature reports."""
from pathlib import Path
from copy import deepcopy
import ast
import json
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import sklearn
from sklearn.manifold import TSNE, trustworthiness
from threadpoolctl import threadpool_limits
import domain_adaptation_workshop as core

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "sources/code/ml2023-hw11-drive-data-recovery.ipynb"
MANIFEST = ROOT / "sources/data/ml2023-hw11/manifest.json"
DEFAULT = {"seed": 2023, "epochs": 12, "stages": [1, 6, 12], "lambda": 0.1,
           "batch_size": 32, "threads": 4, "perplexity": 30.0, "tsne_seed": 5,
           "max_iter": 750, "neighbors": 10}

def official_classes():
    nb = json.loads(SOURCE.read_text(encoding="utf-8"))
    tree = ast.parse("".join(nb["cells"][11]["source"]))
    body = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    ns = {"nn": nn}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SOURCE)+":cell11", "exec"), ns)
    return [ns[n.name] for n in body]

OriginalF, Classifier, Domain = official_classes()

class Feature(OriginalF):
    def forward(self, x):
        return self.conv(x).flatten(1)

def models_from(states=None):
    models = [Feature(), Classifier(), Domain()]
    if states is not None:
        for m, s in zip(models, states):
            m.load_state_dict(s)
    return models

def load_data():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rows = {s: [r for r in manifest["rows"] if r["split"] == s]
            for s in ["train", "valid", "target"]}
    x = {s: torch.stack([core.image_tensor(r) for r in rows[s]]) for s in rows}
    y = {s: torch.tensor([r["label"] for r in rows[s]]) for s in ["train", "valid"]}
    return rows, x, y

@torch.no_grad()
def features(model, x, batch_size=128):
    model.eval()
    return torch.cat([model(batch).cpu() for batch in x.split(batch_size)]).numpy()

def nearest_indices(x, k):
    x = np.asarray(x, dtype=np.float64)
    norms = np.einsum("ij,ij->i", x, x)
    with threadpool_limits(limits=4):
        d = np.maximum(norms[:, None]+norms[None, :]-2*x@x.T, 0.0)
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, axis=1, kind="stable")[:, :k]

def neighbor_report(source, target, source_labels, k):
    src_neighbors = nearest_indices(source, k)
    class_purity = float((source_labels[src_neighbors] == source_labels[:, None]).mean())
    both = np.concatenate([source, target])
    domain = np.r_[np.ones(len(source), dtype=int), np.zeros(len(target), dtype=int)]
    near = nearest_indices(both, k)
    cross = (domain[near] != domain[:, None]).mean(axis=1)
    counts = np.bincount(source_labels, minlength=10)
    class_chance = float(sum(n*(n-1) for n in counts)/(len(source)*(len(source)-1)))
    domain_chance = 2*len(source)*len(target)/(len(both)*(len(both)-1))
    return {"k": k, "source_class_purity": class_purity,
            "cross_domain_fraction": float(cross.mean()),
            "source_cross_domain": float(cross[:len(source)].mean()),
            "target_cross_domain": float(cross[len(source):].mean()),
            "class_random_neighbor_expectation": class_chance,
            "domain_random_neighbor_expectation": domain_chance}

def tsne(x, cfg, seed=None, perplexity=None, labels=None):
    with threadpool_limits(limits=cfg["threads"]):
        model = TSNE(n_components=2, init="random",
                     random_state=cfg["tsne_seed"] if seed is None else seed,
                     perplexity=cfg["perplexity"] if perplexity is None else perplexity,
                     learning_rate="auto", max_iter=cfg["max_iter"], n_jobs=cfg["threads"])
        coords = model.fit_transform(x, labels)
    return coords, {"kl": float(model.kl_divergence_), "iterations": int(model.n_iter_),
                    "learning_rate": float(model.learning_rate_)}

def normalized_for_display(coords):
    # This matches the official report hint. Metrics use raw coordinates.
    return (coords-coords.min(axis=0))/(coords.max(axis=0)-coords.min(axis=0))

def snapshot(models, x, y, cfg, name, epoch, out):
    fs = features(models[0], x["train"])
    ft = features(models[0], x["target"])
    fv = features(models[0], x["valid"])
    target_logits = core.classify(models, x["target"])
    path = out/f"{name}-epoch-{epoch:03d}.npz"
    np.savez(path, source_features=fs, target_features=ft, valid_features=fv,
             source_labels=y["train"].numpy(), valid_labels=y["valid"].numpy(),
             target_predictions=target_logits.argmax(1).numpy())
    checkpoint = out/f"{name}-epoch-{epoch:03d}.pt"
    torch.save({"models": [m.state_dict() for m in models], "completed_epochs": epoch,
                "source": SOURCE.relative_to(ROOT).as_posix()}, checkpoint)
    metrics = {"completed_epochs": epoch, "features_file": path.relative_to(ROOT).as_posix(),
               "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
               "train": core.evaluate_source(models, x["train"], y["train"]),
               "valid": core.evaluate_source(models, x["valid"], y["valid"]),
               "target": core.target_summary(models, x["target"]),
               "domain": core.domain_summary(models, x["train"], x["target"]),
               "original_space": neighbor_report(fs, ft, y["train"].numpy(), cfg["neighbors"])}
    return metrics

def train(cfg, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    rows, x, y = load_data()
    initial_models = models_from()
    initial = [deepcopy(m.state_dict()) for m in initial_models]
    rng = torch.Generator().manual_seed(cfg["seed"]+1)
    plans = [(torch.randperm(len(x["train"]), generator=rng),
              torch.randperm(len(x["target"]), generator=rng))
             for _ in range(cfg["epochs"])]
    result = {"config": dict(cfg),
              "environment": {"torch": torch.__version__, "sklearn": sklearn.__version__,
                              "numpy": np.__version__, "device": "cpu"},
              "data": {"manifest": MANIFEST.relative_to(ROOT).as_posix(),
                       "counts": {s: len(v) for s,v in rows.items()},
                       "ids": {s: [r["id"] for r in v] for s,v in rows.items()},
                       "augmentation": False, "source_canny": [170,300],
                       "source_target_batching": "same counts, independently shuffled once per epoch"},
              "model_parameters": dict(zip(["F","C","D"],
                                           [sum(p.numel() for p in m.parameters()) for m in initial_models])),
              "arms": {}}
    began = time.perf_counter()
    for name, lamb in [("mixed_zero", 0.0), ("dann", cfg["lambda"])]:
        models = models_from(initial)
        opts = core.optimizers_of(models)
        history, snaps = [], []
        for epoch, (sperm, tperm) in enumerate(plans, 1):
            steps = []
            bs = cfg["batch_size"]
            for start in range(0, len(sperm), bs):
                si, ti = sperm[start:start+bs], tperm[start:start+bs]
                steps.append(core.adaptation_step(models, opts, x["train"][si], y["train"][si],
                                                  x["target"][ti], lamb=lamb, balanced=False))
            n = sum(s["source_count"] for s in steps)
            history.append({"epoch": epoch, "updates": len(steps),
                            "class_ce": sum(s["class_ce"]*s["source_count"] for s in steps)/n,
                            "domain_bce_before": sum(s["domain_before"]*s["source_count"] for s in steps)/n,
                            "train_batch_accuracy": sum(s["source_hits"] for s in steps)/n})
            if epoch in cfg["stages"]:
                snap = snapshot(models, x, y, cfg, name, epoch, out)
                snaps.append(snap)
                print(json.dumps({"arm": name, "epoch": epoch, "train": snap["train"],
                                  "valid": snap["valid"], "geometry": snap["original_space"]}), flush=True)
        result["arms"][name] = {"lambda": lamb, "history": history, "snapshots": snaps}
    result["elapsed_training_seconds"] = time.perf_counter()-began
    (out/"training.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result

def embed_reports(result, out):
    out = Path(out)
    cfg = result["config"]
    for name, arm in result["arms"].items():
        for snap in arm["snapshots"]:
            arrays = dict(np.load(ROOT/snap["features_file"]))
            fs, ft = arrays["source_features"], arrays["target_features"]
            labels = arrays["source_labels"]
            source_map, source_info = tsne(fs, cfg)
            joint = np.concatenate([fs, ft])
            joint_map, joint_info = tsne(joint, cfg)
            arrays.update(source_map=source_map, joint_map=joint_map)
            np.savez(ROOT/snap["features_file"], **arrays)
            snap["tsne"] = {"source": source_info, "joint": joint_info,
                            "source_trustworthiness": float(trustworthiness(fs, source_map, n_neighbors=cfg["neighbors"])),
                            "joint_trustworthiness": float(trustworthiness(joint, joint_map, n_neighbors=cfg["neighbors"])),
                            "joint_2d_neighbors": neighbor_report(joint_map[:len(fs)], joint_map[len(fs):], labels, cfg["neighbors"])}
            print(json.dumps({"embedded": name, "epoch": snap["completed_epochs"], "tsne": snap["tsne"]}), flush=True)
    final = result["arms"]["dann"]["snapshots"][-1]
    arrays = dict(np.load(ROOT/final["features_file"]))
    fs = arrays["source_features"]
    rows = []
    for tag, seed, perp in [("original", cfg["tsne_seed"], cfg["perplexity"]),
                             ("other_seed", cfg["tsne_seed"]+17, cfg["perplexity"]),
                             ("other_perplexity", cfg["tsne_seed"], max(5.0,cfg["perplexity"]/2))]:
        if tag == "original":
            coords, info = arrays["source_map"], final["tsne"]["source"]
        else:
            coords, info = tsne(fs, cfg, seed=seed, perplexity=perp)
        arrays["sensitivity_"+tag] = coords
        rows.append({"name": tag, "seed": seed, "perplexity": perp, **info,
                     "trustworthiness": float(trustworthiness(fs, coords, n_neighbors=cfg["neighbors"]))})
    shuffled_labels = arrays["source_labels"][::-1]
    replay, _ = tsne(fs, cfg, labels=shuffled_labels)
    result["label_input_replay_max_abs"] = float(np.abs(replay-arrays["source_map"]).max())
    result["sensitivity"] = rows
    np.savez(ROOT/final["features_file"], **arrays)
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="experiments/output/ml2023-hw11/default")
    parser.add_argument("--variant", action="store_true")
    args = parser.parse_args()
    cfg = dict(DEFAULT)
    if args.variant:
        cfg.update(seed=2027, epochs=8, stages=[1,4,8], **{"lambda":0.05},
                   perplexity=20.0, tsne_seed=13, neighbors=7)
    result = train(cfg, ROOT/args.out)
    embed_reports(result, ROOT/args.out)
