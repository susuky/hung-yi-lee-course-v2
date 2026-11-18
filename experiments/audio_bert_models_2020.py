"""Audio BERT parameter sharing and attention analysis: executable teaching lab."""
from __future__ import annotations
import copy
import itertools
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/audio-bert-models-2020"
FIG = ROOT / "assets/diagrams/audio-bert-models-2020"
SEED = 20261114
DEPTH = 3
PRETRAIN_STEPS = 1200
PROBE_STEPS = 250
D_MODEL = 16
HEADS = 2
FF = 32
T = 24
SPAN = 3

def seed(s=SEED):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.set_num_threads(2)

def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def entropy(p, axis=-1):
    p = np.asarray(p, dtype=np.float64)
    v = np.zeros_like(p)
    m = p > 0
    v[m] = p[m] * np.log(p[m])
    return -v.sum(axis=axis)

def metrics(a):
    a = np.asarray(a, dtype=np.float64)
    n = a.shape[-1]
    distance = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    return {
        "G": entropy(a).mean(axis=(-1, 0)).tolist(),
        "V": (-entropy(a.mean(axis=-2))).mean(axis=0).tolist(),
        "D": (-(a * distance).sum(axis=(-2, -1)) / n**2).mean(axis=0).tolist(),
        "W": a.max(axis=-1).mean(axis=(-1, 0)).tolist(),
    }

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL)
        self.project = nn.Linear(D_MODEL, D_MODEL)
        self.norm1 = nn.LayerNorm(D_MODEL)
        self.ff1 = nn.Linear(D_MODEL, FF)
        self.ff2 = nn.Linear(FF, D_MODEL)
        self.norm2 = nn.LayerNorm(D_MODEL)

    def forward(self, x, gate=None, radius=None):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-1, -2) / math.sqrt(d // HEADS)).softmax(-1)
        if radius is not None:
            idx = torch.arange(n, device=x.device)
            a = a * ((idx[:, None] - idx[None, :]).abs() <= radius)
        context = a @ v
        if gate is not None:
            context = context * gate[None, :, None, None]
        context = context.transpose(1, 2).reshape(b, n, d)
        z = self.norm1(x + self.project(context))
        return self.norm2(z + self.ff2(F.gelu(self.ff1(z)))), a

class Model(nn.Module):
    def __init__(self, shared=True, depth=DEPTH):
        super().__init__()
        self.shared, self.depth = shared, depth
        self.input = nn.Linear(8, D_MODEL)
        block = Block()
        self.blocks = nn.ModuleList([block] if shared else [copy.deepcopy(block) for _ in range(depth)])
        self.output = nn.Linear(D_MODEL, 8)
        p = torch.arange(T, dtype=torch.float32)[:, None]
        f = torch.exp(torch.arange(0, D_MODEL, 2, dtype=torch.float32) * (-math.log(10000) / D_MODEL))
        pos = torch.zeros(T, D_MODEL)
        pos[:, 0::2], pos[:, 1::2] = torch.sin(p * f), torch.cos(p * f)
        self.register_buffer("position", pos)

    def forward(self, x, gates=None, radius=None):
        h = self.input(x) + self.position[:x.shape[1]]
        states, attentions = [], []
        for d in range(self.depth):
            block = self.blocks[0 if self.shared else d]
            h, a = block(h, None if gates is None else gates[d], radius)
            states.append(h)
            attentions.append(a)
        return self.output(h), torch.stack(states, 1), torch.stack(attentions, 1)

def paired_models():
    seed()
    shared = Model(True)
    untied = Model(False)
    untied.input.load_state_dict(shared.input.state_dict())
    untied.output.load_state_dict(shared.output.state_dict())
    for block in untied.blocks:
        block.load_state_dict(shared.blocks[0].state_dict())
    return {"shared": shared, "untied": untied}

def make_data():
    rng = np.random.default_rng(SEED)
    strings = np.array([s for s in itertools.product(range(5), repeat=6)
                        if all(s[k] != s[k+1] for k in range(5))], dtype=np.int64)
    rng.shuffle(strings)
    data, cursor = {}, 0
    for split, size in [("train", 240), ("dev", 60), ("test", 96)]:
        content = np.repeat(strings[cursor:cursor+size], 4, axis=1)
        speaker = np.arange(size, dtype=np.int64) % 3
        clean = np.zeros((size, T, 8), dtype=np.float32)
        clean[:, :, :5] = np.eye(5, dtype=np.float32)[content]
        clean[:, :, 5:] = .8 * np.eye(3, dtype=np.float32)[speaker, None, :] * (content != 0)[..., None]
        x = clean + rng.normal(0, .65, clean.shape).astype(np.float32)
        mask = mask_plan(rng, size)
        data[split] = {"x": x, "clean": clean, "content": content, "speaker": speaker,
                       "strings": strings[cursor:cursor+size], "mask": mask}
        cursor += size
    return data

def mask_plan(rng, n):
    mask = np.zeros((n, T), dtype=bool)
    for j in range(2):
        starts = rng.integers(0, T-SPAN+1, n)
        mask[np.arange(n)[:, None], starts[:, None] + np.arange(SPAN)[None, :]] = True
    return mask

def tensor_data(data):
    return {split: {k: torch.as_tensor(v) for k, v in items.items()} for split, items in data.items()}

def masked_loss(model, x, mask):
    corrupted = x.clone()
    corrupted[mask] = 0
    prediction, states, attention = model(corrupted)
    return F.l1_loss(prediction[mask], x[mask])

def sharing_check(models, data):
    shared, untied = models["shared"], models["untied"]
    x = data["train"]["x"][:8]
    mask = data["train"]["mask"][:8]
    gradients = {}
    losses = {}
    outputs = {}
    for name, model in models.items():
        model.zero_grad(set_to_none=True)
        loss = masked_loss(model, x, mask)
        loss.backward()
        losses[name] = float(loss.detach())
        gradients.update({name + "__" + k: p.grad.detach().numpy().copy()
                          for k, p in model.named_parameters()})
        with torch.no_grad():
            outputs[name] = model(x)[0].numpy()
    differences = []
    for k, p in shared.blocks[0].named_parameters():
        summed = sum(dict(b.named_parameters())[k].grad for b in untied.blocks)
        differences.append(float((p.grad - summed).abs().max()))
    np.savez(OUT / "initial-sharing-gradients.npz", **gradients, **outputs)
    torch.save({name: model.state_dict() for name, model in models.items()}, OUT / "initial-weights.pt")
    return {
        "initial_loss": losses,
        "initial_unmasked_max_difference": float(np.max(np.abs(outputs["shared"] - outputs["untied"]))),
        "shared_gradient_vs_sum_max_difference": max(differences),
        "scalar": {"x": 2, "w": .5, "target": 1, "output": .5, "loss": .125,
                   "untied_gradients": [-.5, -.5], "shared_gradient": -1.0},
        "block_parameters": sum(p.numel() for p in shared.blocks[0].parameters()),
        "fixed_parameters": sum(p.numel() for p in shared.input.parameters()) + sum(p.numel() for p in shared.output.parameters()),
        "parameters": {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()},
        "depth_parameter_table": [{"depth": d, "shared": 280+2224, "untied": 280+2224*d}
                                  for d in [1, 3, 6]],
        "linear_attention_macs_at_24_frames": {
            "per_block": 67584, "three_blocks": 202752,
            "input_and_output": 6144, "total": 208896,
            "excluded": "bias additions, layer normalization, softmax and GELU",
        },
    }

def train_encoders(models, td, steps=PRETRAIN_STEPS):
    rng = np.random.default_rng(SEED+1)
    schedule = rng.integers(0, len(td["train"]["x"]), (steps, 32))
    masks = np.stack([mask_plan(rng, 32) for _ in range(steps)])
    np.savez(OUT / "training-plan.npz", indices=schedule, masks=masks)
    histories, final = {}, {}
    for name, model in models.items():
        start = time.perf_counter()
        opt = torch.optim.Adam(model.parameters(), lr=.002)
        history = []
        def record(step, train_loss=None):
            with torch.no_grad():
                dev = float(masked_loss(model, td["dev"]["x"], td["dev"]["mask"]))
                test = float(masked_loss(model, td["test"]["x"], td["test"]["mask"]))
            row = {"step": step, "dev_mae": dev, "test_mae": test}
            if train_loss is not None: row["batch_mae"] = train_loss
            history.append(row)
        record(0)
        for step in range(1, steps+1):
            model.train()
            x = td["train"]["x"][schedule[step-1]]
            mask = torch.as_tensor(masks[step-1])
            opt.zero_grad(set_to_none=True)
            loss = masked_loss(model, x, mask)
            loss.backward()
            opt.step()
            if step % 100 == 0 or step == steps:
                model.eval()
                record(step, float(loss.detach()))
            if step % 300 == 0:
                print(name, step, history[-1], flush=True)
        model.eval()
        histories[name] = history
        final[name] = {**history[-1], "seconds": time.perf_counter()-start}
        torch.save({"state_dict": model.state_dict(), "shared": model.shared,
                    "depth": model.depth, "steps": steps}, OUT / f"{name}-weights.pt")
    return histories, final

def make_features(models, td):
    features = {"raw": {s: td[s]["x"] for s in td}}
    attention, reconstruction = {}, {}
    for name, model in models.items():
        with torch.no_grad():
            for split in td:
                pred, states, a = model(td[split]["x"])
                reconstruction[name+"_"+split] = pred.numpy()
                for d in range(DEPTH):
                    features.setdefault(f"{name}-layer{d+1}", {})[split] = states[:, d].detach()
                if split == "test":
                    attention[name] = a.numpy()
                    np.savez(OUT / f"{name}-test-forward.npz",
                             prediction=pred.numpy(), states=states.numpy(), attention=a.numpy())
    np.savez(OUT / "reconstruction.npz", **reconstruction)
    return features, attention

def task_xy(features, td, task, split):
    x = features[split]
    if task == "content":
        return x.reshape(-1, x.shape[-1]), td[split]["content"].reshape(-1), 5
    if task == "speaker-frame":
        return x.reshape(-1, x.shape[-1]), td[split]["speaker"].repeat_interleave(T), 3
    return x.mean(dim=1), td[split]["speaker"], 3

def train_probes(features, td, steps=PROBE_STEPS):
    trained, rows, arrays = {}, [], {}
    for fname, fs in features.items():
        for task in ["content", "speaker-frame", "speaker-utterance"]:
            torch.manual_seed(SEED+31)
            x, y, classes = task_xy(fs, td, task, "train")
            probe = nn.Linear(x.shape[-1], classes)
            opt = torch.optim.Adam(probe.parameters(), lr=.03)
            generator = torch.Generator().manual_seed(SEED+32)
            for step in range(steps):
                if len(x) > 512:
                    ids = torch.randint(len(x), (512,), generator=generator)
                    xb, yb = x[ids], y[ids]
                else:
                    xb, yb = x, y
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(probe(xb), yb)
                loss.backward()
                opt.step()
            probe.eval()
            key = fname+"__"+task
            trained[key] = probe
            row = {"feature": fname, "task": task, "parameters": sum(p.numel() for p in probe.parameters())}
            for split in td:
                xs, ys, _ = task_xy(fs, td, task, split)
                with torch.no_grad():
                    logits = probe(xs)
                    predicted = logits.argmax(-1)
                    row[split] = {"accuracy": float((predicted == ys).float().mean()),
                                  "cross_entropy": float(F.cross_entropy(logits, ys))}
                    arrays[key+"__"+split+"__logits"] = logits.numpy()
                    arrays[key+"__"+split+"__predicted"] = predicted.numpy()
                    if split == "test":
                        confusion = np.zeros((classes, classes), dtype=int)
                        np.add.at(confusion, (ys.numpy(), predicted.numpy()), 1)
                        row[split]["confusion"] = confusion.tolist()
            rows.append(row)
    torch.save({k: p.state_dict() for k, p in trained.items()}, OUT / "probe-weights.pt")
    np.savez(OUT / "probe-predictions.npz", **arrays)
    return trained, rows

def phoneme_relations(a, labels, nclasses):
    onehot = np.eye(nclasses, dtype=np.float64)[labels]
    n, length = labels.shape
    joint = np.einsum("bqm,blhqk,bkn->lhmn", onehot, a, onehot) / (n*length)
    freq = onehot.mean(axis=1)
    uniform = np.einsum("bm,bn->mn", freq, freq) / n
    normalized = (joint - uniform) / uniform
    return joint, uniform, normalized, normalized.mean(axis=-2)

def task_scores(states, pred, td, probes):
    fs = {"test": states[:, -1]}
    scores, arrays = {}, {}
    for task in ["content", "speaker-frame", "speaker-utterance"]:
        x, y, _ = task_xy(fs, td, task, "test")
        with torch.no_grad():
            logits = probes[f"untied-layer{DEPTH}__"+task](x)
            chosen = logits.argmax(-1)
        scores[task] = float((chosen == y).float().mean())
        arrays[task] = chosen.numpy()
    return scores, arrays

def attention_lab(models, td, attention, probes):
    learned = {}
    for name, a in attention.items():
        joint, uniform, normalized, concentration = phoneme_relations(a, td["test"]["content"].numpy(), 5)
        learned[name] = {"metrics": metrics(a), "joint": joint.tolist(),
                         "uniform": uniform.tolist(), "normalized": normalized.tolist(),
                         "concentration": concentration.tolist(),
                         "joint_sum_per_head": joint.sum((-2,-1)).tolist()}
    model = models["untied"]
    ranks = {}
    for key in ["G", "V", "D", "W"]:
        v = np.asarray(learned["untied"]["metrics"][key]).reshape(-1)
        order = np.argsort(v if key == "W" else -v, kind="stable")
        ranks[key] = order.tolist()
    ablations, predictions = {}, {}
    x, mask = td["test"]["x"], td["test"]["mask"]
    for key, order in ranks.items():
        rows = []
        for count in range(DEPTH*HEADS+1):
            gates = torch.ones(DEPTH, HEADS)
            gates.reshape(-1)[order[:count]] = 0
            with torch.no_grad():
                pred, states, a = model(x, gates=gates)
                corrupted = x.clone()
                corrupted[mask] = 0
                masked_pred, _, _ = model(corrupted, gates=gates)
                mae = float(F.l1_loss(masked_pred[mask], x[mask]))
                scores, arr = task_scores(states, pred, td, probes)
            rows.append({"removed": count, "masked_mae": mae, **scores})
            for task, value in arr.items():
                predictions[key+f"__{count}__"+task] = value
        ablations[key] = rows
    spans = []
    for radius in [0, 1, 2, 4, 8, T-1]:
        with torch.no_grad():
            pred, states, a = model(x, radius=radius)
            corrupted = x.clone(); corrupted[mask] = 0
            masked_pred, _, _ = model(corrupted, radius=radius)
            scores, arr = task_scores(states, pred, td, probes)
            spans.append({"radius": radius, "mean_retained_row_mass": float(a.sum(-1).mean()),
                          "masked_mae": float(F.l1_loss(masked_pred[mask], x[mask])), **scores})
        for task, value in arr.items():
            predictions[f"span{radius}__"+task] = value
    np.savez(OUT / "ablation-predictions.npz", **predictions)
    return {"learned": learned, "ranking": ranks, "head_ablation": ablations,
            "span_ablation": spans, "head_operation": "zero context before output projection; bias/residual unchanged",
            "span_operation": "zero attention outside radius after softmax; no renormalization"}

def boundary_demo():
    labels = np.repeat([0, 1, 0], 4)
    blocks = np.repeat(np.arange(3), 4)
    a = (blocks[:,None] == blocks[None,:]).astype(float) / 4
    mfcc_like = np.eye(2)[labels]
    def kgm_and_score(v, alpha, beta=1.2):
        distance = np.linalg.norm(v[:,None,:] - v[None,:,:], axis=-1)
        k = np.exp(-distance/alpha)
        eps = beta*k.mean(axis=1)
        keep = np.zeros_like(k)
        n=len(k)
        for i in range(n):
            for j in range(n):
                lo,hi = sorted((i,j))
                keep[i,j] = int(np.all(k[i,lo:hi+1] > eps[i]))
        score=np.array([sum(keep[t-d,t+d] for d in range(-min(t,n-1-t),min(t,n-1-t)+1))
                        for t in range(n)])
        return k,eps,keep,score
    ak,ae,af,ascore = kgm_and_score(a,.3)
    rk,re,rf,rscore = kgm_and_score(mfcc_like,.5)
    upsampled=np.repeat(np.repeat(a,3,axis=0),3,axis=1)/3
    truth=np.array([.100,.120,.300,.500])
    predicted=np.array([.105,.310,.490,.800,.900])
    tolerance=.020
    windows=[]
    for i,t in enumerate(truth):
        left=max(t-tolerance, (truth[i-1]+t)/2 if i else -np.inf)
        right=min(t+tolerance, (truth[i+1]+t)/2 if i+1<len(truth) else np.inf)
        windows.append([left,right])
    naive=[np.flatnonzero(np.abs(predicted-t)<=tolerance+1e-12).tolist() for t in truth]
    strict=[np.flatnonzero((predicted>=l)&(predicted<r)).tolist() for l,r in windows]
    centers=[]
    i=0
    while i<len(ascore):
        j=i
        while j+1<len(ascore) and ascore[j+1]==ascore[i]: j+=1
        if i>0 and j+1<len(ascore) and ascore[i]<ascore[i-1] and ascore[j]<ascore[j+1]:
            centers.append((i+j)/2)
        i=j+1
    return {"attention":a.tolist(),"labels":labels.tolist(),"raw_features":mfcc_like.tolist(),
            "attention_kgm":ak.tolist(),"attention_threshold":ae.tolist(),
            "attention_contiguous":af.tolist(),"attention_score":ascore.tolist(),
            "raw_kgm":rk.tolist(),"raw_threshold":re.tolist(),
            "raw_contiguous":rf.tolist(),"raw_score":rscore.tolist(),
            "internal_minimum_plateau_centers_frames":centers,
            "frame_centers_ms":(np.arange(12)*10).tolist(),
            "boundary_ms":[c*10 for c in centers],"alpha_attention":.3,"alpha_raw":.5,"beta":1.2,
            "upsampled_rowsums":upsampled.sum(-1).tolist(),
            "hit_count":{"truth_seconds":truth.tolist(),"predicted_seconds":predicted.tolist(),
                         "tolerance_seconds":tolerance,"nonoverlap_windows":windows,
                         "naive_matches":naive,"strict_matches":strict,
                         "naive_hit_count":sum(bool(x) for x in naive),
                         "strict_hit_count":sum(bool(x) for x in strict),
                         "strict_precision":sum(bool(x) for x in strict)/len(predicted),"strict_recall":sum(bool(x) for x in strict)/len(truth)}}

def hand_lab():
    identity=np.eye(4)
    uniform=np.full((4,4),.25)
    vertical=np.zeros((4,4));vertical[:,1]=1
    blocked=np.kron(np.eye(2),np.ones((2,2))*.5)
    names={"identity":identity,"uniform":uniform,"vertical":vertical,"two-block":blocked}
    rows={name:{"matrix":a.tolist(),**{k:float(v[0][0]) for k,v in metrics(a[None,None,None]).items()}}
          for name,a in names.items()}
    labels=np.array([[0,0,0,0,0,0,1,2]])
    a=np.tile(np.array([.1]*6+[.2,.2]),(8,1))[None,None,None]
    joint,uniform,normalized,c=phoneme_relations(a,labels,3)
    focus=np.array([.21]+[(1-.21)/7]*7)
    neglect=np.array([.1]*6+[.2,.2])
    conditioned=np.eye(3)*3-1
    return {"metric_examples":rows,"neglect":{
        "attention":a[0,0,0].tolist(),"joint":joint[0,0].tolist(),
        "uniform":uniform.tolist(),"normalized":normalized[0,0].tolist(),
        "concentration":c[0,0].tolist(),
        "extra_T_joint_sum":float(joint.sum()/8),
        "max_weight_neglect":float(neglect.max()),"max_weight_diffuse":float(focus.max()),
        "entropy_neglect":float(entropy(neglect)),"entropy_diffuse":float(entropy(focus)),
        "conditional_identity_relation":conditioned.tolist(),
        "conditional_identity_concentration":conditioned.mean(0).tolist(),
    },"boundary":boundary_demo(),
      "factorization":{"bert":30000*768,"first":30000*128,"second":128*768,
                       "sum":30000*128+128*768}}

def set_style():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "savefig.dpi":150})
    FIG.mkdir(parents=True,exist_ok=True)

def savefig(fig,name):
    fig.savefig(FIG/name,bbox_inches="tight",facecolor="white")
    plt.close(fig)

def make_plots(result, attention):
    set_style()
    sharing=result["sharing"]
    fig,ax=plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    table=sharing["depth_parameter_table"];x=np.arange(3)
    ax[0].bar(x-.18,[r["shared"] for r in table],.36,label="Shared block")
    ax[0].bar(x+.18,[r["untied"] for r in table],.36,label="Independent blocks")
    ax[0].set(xticks=x,xticklabels=[r["depth"] for r in table],xlabel="Block applications",ylabel="Trainable parameters")
    ax[0].legend(frameon=False)
    ax[1].bar(["w1 path","w2 path","shared w"],[-.5,-.5,-1],color=["#6f8fae","#6f8fae","#cc693f"])
    ax[1].set(ylabel="Gradient",title="Two uses contribute to one parameter")
    ax[1].axhline(0,color="black",linewidth=.7)
    fig.suptitle("One stored block, repeated computation")
    savefig(fig,"01-sharing.png")

    rows=result["hand"]["metric_examples"]
    fig,axs=plt.subplots(1,4,figsize=(12,4.2),layout="constrained")
    for ax,(name,row) in zip(axs,rows.items()):
        im=ax.imshow(row["matrix"],vmin=0,vmax=1,cmap="Blues")
        ax.set(title=name,xticks=range(4),yticks=range(4))
        ax.set_xlabel(f"Key\nG={row['G']:.3f}  V={row['V']:.3f}\nD={row['D']:.4f}",fontsize=10)
    axs[0].set_ylabel("Query")
    fig.colorbar(im,ax=axs,shrink=.7,label="Attention probability")
    savefig(fig,"02-metrics.png")

    b=result["hand"]["boundary"]
    fig,axs=plt.subplots(2,3,figsize=(11,6.7),layout="constrained")
    for ax,key,title in [(axs[0,0],"attention_kgm","Attention-row KGM"),
                         (axs[0,1],"raw_kgm","Raw-content KGM"),
                         (axs[1,0],"attention_contiguous","Contiguous region\nfrom attention"),
                         (axs[1,1],"raw_contiguous","Contiguous region\nfrom raw features")]:
        im=ax.imshow(b[key],vmin=0,vmax=1,cmap="Blues")
        ax.set(title=title,xlabel="Frame",ylabel="Frame")
    fig.colorbar(im,ax=axs[:,:2],shrink=.7,label="Kernel / retained indicator")
    axs[0,2].plot(range(12),b["attention_score"],"o-",label="Attention")
    axs[0,2].plot(range(12),b["raw_score"],"x--",label="Raw")
    for pos in b["internal_minimum_plateau_centers_frames"]:
        axs[0,2].axvline(pos,color="#ce663b",linestyle=":",linewidth=2)
    axs[0,2].set(title="Antidiagonal score",xlabel="Frame center",ylabel="S(t)")
    axs[0,2].set_ylim(0,3.4)
    axs[0,2].legend(frameon=False,loc="lower center",ncol=2)
    hit=b["hit_count"]
    axs[1,2].scatter(np.array(hit["truth_seconds"])*1000,[1]*4,marker="|",s=250,label="True")
    axs[1,2].scatter(np.array(hit["predicted_seconds"])*1000,[0]*5,marker="x",s=60,label="Predicted")
    for i,(l,r) in enumerate(hit["nonoverlap_windows"][:2]):
        axs[1,2].hlines(.65,l*1000,r*1000,color=["#3e729d","#b16f39"][i],linewidth=5)
    axs[1,2].axvline(110,color="gray",linestyle=":",linewidth=1)
    axs[1,2].set(xlim=(70,150),ylim=(-.3,1.3),yticks=[0,1],yticklabels=["Predicted","True"],
                 xlabel="Time (ms)",title="105 ms: near two boundaries")
    axs[1,2].text(.02,.03,"Other hits: 310 and 490 ms; misses: 800 and 900 ms",fontsize=7,transform=axs[1,2].transAxes)
    savefig(fig,"03-boundaries.png")

    n=result["hand"]["neglect"]
    fig,axs=plt.subplots(1,4,figsize=(13,3.5),layout="constrained")
    for ax,key,title in zip(axs[:3],["joint","uniform","normalized"],["Attention joint P'","Uniform-attention baseline","Relative preference P"]):
        arr=np.array(n[key]);vmax=.6 if key=="normalized" else .6
        im=ax.imshow(arr,cmap="RdBu_r" if key=="normalized" else "Blues",
                     vmin=-.6 if key=="normalized" else 0,vmax=vmax)
        for i in range(3):
            for j in range(3):ax.text(j,i,f"{arr[i,j]:.3f}",ha="center",va="center",color="white" if abs(arr[i,j])>.4 else "black")
        ax.set(title=title,xticks=range(3),xticklabels=["sil","A","B"],yticks=range(3),yticklabels=["sil","A","B"],xlabel="Key class")
    axs[0].set_ylabel("Query class")
    axs[3].bar(["sil","A","B"],n["concentration"],color=["#5f92bb","#cc7348","#cc7348"])
    axs[3].axhline(0,color="black",linewidth=.7)
    axs[3].set(title="Query-averaged preference",ylabel="Concentration C")
    savefig(fig,"04-relations.png")

    fig,axs=plt.subplots(1,2,figsize=(11,3.8),layout="constrained")
    for name,history in result["training_history"].items():
        for ax,split in zip(axs,["dev","test"]):
            ax.plot([r["step"] for r in history],[r[split+"_mae"] for r in history],marker=".",label=name)
            ax.set(xlabel="Adam updates",ylabel="Masked-position MAE",title=split.capitalize()+" (fixed masks)")
            ax.legend(frameon=False)
    savefig(fig,"05-pretraining.png")

    fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    for ax,task in zip(axs,["content","speaker-frame","speaker-utterance"]):
        raw=next(r["test"]["accuracy"] for r in result["probes"] if r["feature"]=="raw" and r["task"]==task)
        ax.axhline(raw,color="gray",linestyle=":",label="Raw feature")
        for name in ["shared","untied"]:
            vals=[next(r["test"]["accuracy"] for r in result["probes"]
                       if r["feature"]==f"{name}-layer{d}" and r["task"]==task) for d in range(1,DEPTH+1)]
            ax.plot(range(1,DEPTH+1),vals,"o-",label=name)
        ax.set(title=task,xlabel="Layer / application",ylabel="Test accuracy",xticks=range(1,DEPTH+1),ylim=(0,1.05))
    axs[-1].legend(frameon=False,loc="lower right")
    savefig(fig,"06-probes.png")

    fig,axs=plt.subplots(2,3,figsize=(10,6),layout="constrained")
    a=attention["untied"][0]
    for d in range(DEPTH):
        for h in range(HEADS):
            im=axs[h,d].imshow(a[d,h],vmin=0,vmax=float(a.max()),cmap="magma")
            axs[h,d].set(title=f"Layer {d+1}, head {h+1}",xlabel="Key frame",ylabel="Query frame")
    fig.colorbar(im,ax=axs,shrink=.85,label="Attention probability")
    savefig(fig,"07-learned-attention.png")

    fig,axs=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    for key,rows in result["attention"]["head_ablation"].items():
        if key=="W" and result["attention"]["ranking"]["G"]==result["attention"]["ranking"]["W"]: continue
        label="G / W (same order)" if key=="G" and result["attention"]["ranking"]["G"]==result["attention"]["ranking"]["W"] else key
        for ax,task in zip(axs,["content","speaker-utterance","masked_mae"]):
            ax.plot([r["removed"] for r in rows],[r[task] for r in rows],"o-",label=label)
            ax.set(title=task,xlabel="Cumulative head outputs set to zero",ylabel="MAE" if task=="masked_mae" else "Test accuracy",xticks=range(DEPTH*HEADS+1))
    axs[-1].legend(frameon=False,title="Ranking")
    savefig(fig,"08-head-ablation.png")

    rows=result["attention"]["span_ablation"]
    fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    x=np.arange(len(rows))
    for task in ["content","speaker-utterance"]:
        axs[0].plot(x,[r[task] for r in rows],"o-",label=task)
    axs[0].legend(frameon=False)
    axs[0].set(ylabel="Test accuracy",title="Frozen final-layer probes")
    axs[1].plot(x,[r["mean_retained_row_mass"] for r in rows],"o-",color="#9d5c3e")
    axs[1].set(ylabel="Mean attention row sum",title="No renormalization")
    axs[2].plot(x,[r["masked_mae"] for r in rows],"o-",color="#547c9f")
    axs[2].set(ylabel="Masked-position MAE",title="Reconstruction")
    for ax in axs:ax.set(xticks=x,xticklabels=[r["radius"] for r in rows],xlabel="Kept distance radius (frames)")
    savefig(fig,"09-span-ablation.png")

def run(steps=PRETRAIN_STEPS, probe_steps=PROBE_STEPS):
    start=time.perf_counter()
    OUT.mkdir(parents=True,exist_ok=True)
    seed()
    data=make_data()
    np.savez(OUT/"data.npz",**{s+"__"+k:v for s,items in data.items() for k,v in items.items()})
    td=tensor_data(data)
    models=paired_models()
    sharing=sharing_check(models,td)
    history,final=train_encoders(models,td,steps)
    features,attention=make_features(models,td)
    probes,probe_rows=train_probes(features,td,probe_steps)
    al=attention_lab(models,td,attention,probes)
    result={"configuration":{"seed":SEED,"torch_threads":2,"depth":DEPTH,"hidden":D_MODEL,
                 "heads":HEADS,"ff_hidden":FF,"frames":T,"input_dimensions":8,
                 "pretrain_steps":steps,"pretrain_batch":32,"pretrain_lr":.002,
                 "probe_steps":probe_steps,"probe_lr":.03,"noise_sd":.65,
                 "segment_frames":4,"segments":6,"mask_spans":2,"mask_span_frames":SPAN,
                 "mask_objective":"mean absolute error over all selected positions and 8 components",
                 "data":"controlled 8D acoustic-style features; five content classes, three identity conditions",
                 "model":"postnorm Transformer, GELU, no dropout, fixed sinusoidal position"},
            "data":{"split_counts":{s:len(items["x"]) for s,items in data.items()},
                 "speaker_counts":{s:np.bincount(items["speaker"]).tolist() for s,items in data.items()},
                 "content_string_overlap":{s:len(set(map(tuple,data["train"]["strings"])) & set(map(tuple,data[s]["strings"])))
                                           for s in ["dev","test"]},
                 "mean_selected_frames":{s:float(items["mask"].sum(1).mean()) for s,items in data.items()}},
            "sharing":sharing,"training_history":history,"final_pretraining":final,
            "probes":probe_rows,"attention":al,"hand":hand_lab(),
            "elapsed_seconds":time.perf_counter()-start}
    write_json(OUT/"results.json",result)
    make_plots(result,attention)
    print(json.dumps({"parameters":sharing["parameters"],"final_pretraining":final,
                      "probe_count":len(probe_rows),"figures":9,"seconds":time.perf_counter()-start},indent=2),flush=True)
    return result

if __name__=="__main__":
    run()
