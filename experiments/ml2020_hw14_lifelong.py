"""2020 HW14: original six-Linear model, SVHN -> MNIST -> USPS.
Small follow-along run with fixed data, initialization and minibatches.
Run from project root:
  python experiments/ml2020_hw14_lifelong.py --steps 300
Dependencies: torch, numpy, scipy, matplotlib.
The classwise subset, per-example EWC/MAS and historical task anchors are
explicit teaching choices; see the companion lesson for the original notebook.
"""
from pathlib import Path
import argparse, bz2, gzip, json, time, urllib.request
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.io import loadmat

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        widths = [3072, 1024, 512, 256, 128, 128, 10]
        layers = []
        for i, (a, b) in enumerate(zip(widths, widths[1:])):
            layers.append(nn.Linear(a, b))
            if i < 5:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x.reshape(len(x), -1))

def fetch(path, url):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(url, timeout=180) as r, path.open("wb") as f:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
    return path

def data_for_run(root, train_cap, val_cap, seed):
    base = root / "ml2020-hw14"
    svhn = fetch(base/"train_32x32.mat",
                 "https://ufldl.stanford.edu/housenumbers/train_32x32.mat")
    usps = fetch(base/"usps.bz2",
                 "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.bz2")
    image_name, label_name = "train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"
    mi = fetch(root/"mnist"/image_name,
               "https://ossci-datasets.s3.amazonaws.com/mnist/"+image_name)
    ml = fetch(root/"mnist"/label_name,
               "https://ossci-datasets.s3.amazonaws.com/mnist/"+label_name)
    mat = loadmat(svhn)
    a = np.transpose(mat["X"], (3, 2, 0, 1))
    y = mat["y"].reshape(-1).astype(np.int64) % 10
    with gzip.open(mi, "rb") as f:
        b = np.frombuffer(f.read(), np.uint8, offset=16).copy().reshape(-1,1,28,28)
    with gzip.open(ml, "rb") as f:
        by = np.frombuffer(f.read(), np.uint8, offset=8).copy().astype(np.int64)
    lines = [line.split() for line in bz2.open(usps, "rt")]
    cy = np.array([int(line[0])-1 for line in lines], np.int64)
    c = np.array([[float(v.split(":")[1]) for v in line[1:]] for line in lines])
    c = ((c+1)/2*255).astype(np.uint8).reshape(-1,1,16,16)
    tasks = []
    for task_id, (name, images, labels, pad) in enumerate([
        ("SVHN", a, y, 0), ("MNIST", b, by, 2), ("USPS", c, cy, 8)
    ]):
        rng = np.random.default_rng(seed+task_id)
        tr, va = [], []
        for label in range(10):
            ids = rng.permutation(np.flatnonzero(labels == label))
            n_val = max(1, int(len(ids)*.1))
            va.extend(ids[:min(n_val, val_cap)])
            tr.extend(ids[n_val:n_val+train_cap])
        def tensors(ids):
            x = torch.tensor(images[ids].copy(), dtype=torch.float32)/255
            if pad:
                x = F.pad(x, (pad,pad,pad,pad))
            if x.shape[1] == 1:
                x = x.repeat(1,3,1,1)
            return x.mul(2).sub(1), torch.tensor(labels[ids])
        tasks.append({"name":name, "train":tensors(tr), "val":tensors(va),
                      "train_ids":[int(i) for i in tr], "val_ids":[int(i) for i in va]})
    return tasks

def importance(model, x, mode, projections=20, batch_size=32, seed=0, directions=None):
    """EWC: predicted-class squared score gradients, averaged per example.
    MAS: absolute gradient of squared raw-output norm, averaged per example.
    SCP: squared gradient of random projections of each batch's mean output;
    average over projections, then average batches weighted by sample count.
    """
    params = list(model.parameters())
    values = [torch.zeros_like(p) for p in params]
    model.eval()
    if mode in ("ewc", "mas"):
        for sample in x:
            z = model(sample[None])
            if mode == "ewc":
                scalar = F.cross_entropy(z, z.detach().argmax(1))
            else:
                scalar = z.square().sum()
            grads = torch.autograd.grad(scalar, params)
            for value, grad in zip(values, grads):
                value.add_(grad.square() if mode == "ewc" else grad.abs(),
                           alpha=1/len(x))
    elif mode == "scp":
        gen = torch.Generator().manual_seed(seed)
        for batch in x.split(batch_size):
            mean = model(batch).mean(0)
            if directions is None:
                xi = torch.randn(projections, len(mean), generator=gen)
                xi = F.normalize(xi, dim=1)
            else:
                xi = directions
            for l, direction in enumerate(xi):
                rho = (mean*direction).sum()
                grads = torch.autograd.grad(rho, params, retain_graph=l+1<len(xi))
                for value, grad in zip(values, grads):
                    value.add_(grad.square(), alpha=len(batch)/len(x)/len(xi))
    else:
        raise ValueError(mode)
    return [v.detach() for v in values]

def penalty(model, memories):
    # Each old task keeps the parameter snapshot taken at its own boundary.
    result = next(model.parameters()).new_zeros(())
    for anchor, weights in memories:
        for p, old, weight in zip(model.parameters(), anchor, weights):
            result = result + (weight*(p-old).square()).sum()
    return result

@torch.no_grad()
def accuracy(model, pair):
    model.eval()
    correct = 0
    for x,y in zip(pair[0].split(128), pair[1].split(128)):
        correct += int((model(x).argmax(1)==y).sum())
    return correct/len(pair[1])

def concept_checks():
    # Same mean output, two orthogonal projection directions: exact Gamma=1/2.
    linear = nn.Linear(1,2,bias=False)
    x = torch.tensor([[-1.],[3.]])
    gamma = importance(linear,x,"scp",batch_size=2,directions=torch.eye(2))
    assert torch.allclose(gamma[0], torch.full((2,1),.5))
    # Recomputing without retained parameter .grad gives the same value.
    again = importance(linear,x,"scp",batch_size=2,directions=torch.eye(2))
    assert torch.equal(gamma[0], again[0])
    # Absolute values and averaging do not commute.
    gradients = torch.tensor([-1.,1.])
    assert gradients.mean().abs()==0 and gradients.abs().mean()==1
    return {"scp_two_directions_gamma":gamma[0].flatten().tolist(),
            "abs_of_mean":0., "mean_of_abs":1.}

def run(args):
    start = time.time()
    torch.set_num_threads(2)
    checks = concept_checks()
    tasks = data_for_run(Path(args.data_root), args.train_per_class, args.val_per_class,args.seed)
    torch.manual_seed(args.seed)
    initial = Model().state_dict()
    logs, final_matrices, importance_stats = [], {}, {}
    lambdas = {"basic":0., "ewc":args.ewc_lambda, "mas":args.mas_lambda, "scp":args.scp_lambda}
    for mode in args.methods.split(","):
        torch.manual_seed(args.seed)
        model = Model()
        model.load_state_dict(initial)
        memories, matrix = [], []
        for task_id, task in enumerate(tasks):
            optimizer = torch.optim.Adam(model.parameters(), lr=.0005)
            tx, ty = task["train"]
            gen = torch.Generator().manual_seed(args.seed+100+task_id)
            order, pos = torch.randperm(len(tx),generator=gen), 0
            for step in range(1,args.steps+1):
                if pos >= len(order):
                    order, pos = torch.randperm(len(tx),generator=gen), 0
                ids = order[pos:pos+args.batch_size]
                pos += len(ids)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                ce = F.cross_entropy(model(tx[ids]),ty[ids])
                reg = penalty(model,memories)
                loss = ce + lambdas[mode]*reg
                loss.backward()
                optimizer.step()
                if step % args.eval_every == 0 or step == args.steps:
                    seen = [accuracy(model,t["val"]) for t in tasks[:task_id+1]]
                    item = {"method":mode,"train_task":task["name"],"task_id":task_id,
                            "step":step,"global_step":task_id*args.steps+step,
                            "ce":float(ce.detach()),"weighted_penalty":float(lambdas[mode]*reg.detach()),
                            "accuracy":dict(zip([t["name"] for t in tasks],seen))}
                    logs.append(item)
                    print(json.dumps(item),flush=True)
            matrix.append([accuracy(model,t["val"]) for t in tasks])
            if mode != "basic" and task_id < len(tasks)-1:
                indices = torch.cat([torch.where(ty==c)[0][:args.importance_per_class] for c in range(10)])
                imp = importance(model,tx[indices],mode,args.projections,args.batch_size,args.seed+task_id)
                memories.append(([p.detach().clone() for p in model.parameters()],imp))
                importance_stats.setdefault(mode,[]).append({
                    "task":task["name"], "samples":len(indices),
                    "mean":sum(float(v.sum()) for v in imp)/sum(v.numel() for v in imp),
                    "max":max(float(v.max()) for v in imp)})
        final_matrices[mode]=matrix
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    result={"config":vars(args),"parameter_count":sum(p.numel() for p in Model().parameters()),
            "task_order":[t["name"] for t in tasks],"data":[{"name":t["name"],"train":len(t["train"][1]),"validation":len(t["val"][1]),"train_ids":t["train_ids"],"validation_ids":t["val_ids"]} for t in tasks],
            "protocol":"Class-stratified capped train/validation subsets; raw original model; fixed initialization and batch order; per-example predicted-label EWC/MAS; batch-mean SCP; separate task-boundary anchors; Adam reset per task.",
            "checks":checks,"importance_stats":importance_stats,"final_matrices":final_matrices,
            "history":logs,"elapsed_seconds":time.time()-start}
    (out/"results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(3,1,figsize=(10,9),sharex=True)
    for ax,task in zip(axs,tasks):
        for mode in final_matrices:
            rows=[r for r in logs if r["method"]==mode and task["name"] in r["accuracy"]]
            ax.plot([r["global_step"] for r in rows],[r["accuracy"][task["name"]] for r in rows],label=mode)
        for boundary in [args.steps,args.steps*2]:
            ax.axvline(boundary,color="gray",linestyle="--",linewidth=.8)
        ax.set_ylabel(task["name"]+" accuracy")
        ax.set_ylim(0,1);ax.grid(alpha=.2)
    axs[0].legend(ncol=4);axs[-1].set_xlabel("Optimizer updates")
    fig.tight_layout();fig.savefig(out/"curves.png",dpi=150);plt.close(fig)
    print(json.dumps({"output":str(out),"elapsed_seconds":result["elapsed_seconds"],"final_matrices":final_matrices}),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",default="sources/data")
    p.add_argument("--output",default="experiments/ml2020-hw14-lifelong")
    p.add_argument("--steps",type=int,default=300)
    p.add_argument("--eval-every",type=int,default=50)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--train-per-class",type=int,default=100)
    p.add_argument("--val-per-class",type=int,default=30)
    p.add_argument("--importance-per-class",type=int,default=3)
    p.add_argument("--projections",type=int,default=20)
    p.add_argument("--seed",type=int,default=202014)
    p.add_argument("--methods",default="basic,ewc,mas,scp")
    p.add_argument("--ewc-lambda",type=float,default=20)
    p.add_argument("--mas-lambda",type=float,default=.1)
    p.add_argument("--scp-lambda",type=float,default=10)
    run(p.parse_args())
