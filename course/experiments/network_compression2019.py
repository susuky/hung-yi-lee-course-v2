"""2019 compression lecture: controlled MNIST CNN/DS-CNN experiments.

Run --prepare once, then --phase base --seed {17,29,43}.
The data and ordered minibatches are shared across architecture comparisons.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/network-compression-2019"
DATA_SOURCE = ROOT / "sources/data/keras-mnist-2017/mnist.npz"
SEEDS = [17, 29, 43]
WIDTHS = [4, 8, 16]
EPOCHS = 16
BATCH = 128
LR = .001


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = np.load(DATA_SOURCE)
    rng = np.random.default_rng(2019)
    ids = []
    vids = []
    for label in range(10):
        pool = rng.permutation(np.flatnonzero(raw["y_train"] == label))
        ids.extend(pool[:1200])
        vids.extend(pool[1200:1400])
    ids = np.array(ids, dtype=np.int64)
    vids = np.array(vids, dtype=np.int64)
    ids = ids[rng.permutation(len(ids))]
    vids = vids[rng.permutation(len(vids))]
    np.savez_compressed(
        OUT / "inputs.npz",
        train_source_ids=ids, val_source_ids=vids,
        train_x=raw["x_train"][ids], train_y=raw["y_train"][ids].astype(np.int64),
        val_x=raw["x_train"][vids], val_y=raw["y_train"][vids].astype(np.int64),
        test_x=raw["x_test"], test_y=raw["y_test"].astype(np.int64),
    )
    protocol = {
        "lesson_id": "network-compression-2019",
        "dataset": "MNIST, original 28x28 grayscale; source is the previously acquired Keras MNIST archive",
        "source": str(DATA_SOURCE.relative_to(ROOT)).replace("\\", "/"),
        "split_seed": 2019, "train_per_class": 1200, "val_per_class": 200,
        "train_n": 12000, "val_n": 2000, "test_n": 10000,
        "input": "uint8 / 255 -> float32, NCHW; no augmentation",
        "seeds": SEEDS, "widths": WIDTHS, "epochs": EPOCHS,
        "batch_size": BATCH, "batches_per_epoch": math.ceil(12000/BATCH),
        "last_batch_size": 12000 % BATCH,
        "optimizer": {"name": "Adam", "lr": LR, "betas": [.9,.999], "eps": 1e-8,
                      "weight_decay": 0, "amsgrad": False, "foreach": False, "fused": False},
        "loss": "mean cross entropy over each minibatch, logits supplied directly",
        "initialization": "NumPy default_rng(seed), per-conv normal(0,sqrt(2/fan_in)); linear normal(0,sqrt(1/fan_in)); all biases zero",
        "orders": "NumPy default_rng(seed+10000), independently reshuffled each epoch; identical saved tape across compared architectures",
        "selection": "minimum validation mean cross entropy among epoch 0 and every completed epoch; strict < keeps earliest exact tie",
        "architecture": {
            "standard": "Conv3x3(1,c,pad1),ReLU,AvgPool2; Conv3x3(c,2c,pad1),ReLU,AvgPool2; Conv3x3(2c,4c,pad1),ReLU,AvgPool2; flatten(4c*3*3),Linear(10)",
            "depthwise": "Same first stage; each later stage is depthwise3x3(pad1),ReLU,pointwise1x1,ReLU,AvgPool2; same flatten/linear classifier",
            "scope": "Small teaching CNNs based on the lecture's separable convolutions; no BN. Original MobileNet v1 has BN after each convolution, 28 counted layers and global average pooling.",
            "shapes": ["1x28x28","cx14x14","2cx7x7","4cx3x3","10"],
        },
        "dtype": "float32", "device": "CPU", "threads": 1,
        "torch": torch.__version__, "numpy": np.__version__,
        "preserved": [
            "exact source IDs and uint8 data", "every epoch permutation",
            "each update loss and gradient norm", "all epoch weights and train/validation metrics",
            "first update of every epoch: before/after weights, full gradient, before/after Adam moments, indices and logits",
            "first audit batch's first 8 examples: all layer activations",
            "selected/final complete train/validation/test logits", "last Adam moments",
        ],
        "homework_relation": "2019 HW8 original task uses 48x48 FER images; this runnable MNIST study follows its width-versus-accuracy comparison questions and does not report a Kaggle HW8 score",
    }
    protocol["architectures"] = [
        {"kind": kind, "width": width, **complexity(kind,width)}
        for kind in ["standard","depthwise"] for width in WIDTHS]
    write_json(OUT / "protocol.json", protocol)
    print(json.dumps({"prepared":True, "architectures":protocol["architectures"]}), flush=True)


def load_data(folder=OUT):
    f = np.load(Path(folder) / "inputs.npz")
    data = {}
    for split in ["train","val","test"]:
        data[split+"_x"] = torch.from_numpy(f[split+"_x"].astype(np.float32)[:,None] / np.float32(255))
        data[split+"_y"] = torch.from_numpy(f[split+"_y"].astype(np.int64))
    return data


def make_orders(seed, n, epochs=EPOCHS):
    rng = np.random.default_rng(seed+10000)
    return np.stack([rng.permutation(n) for _ in range(epochs)]).astype(np.int64)


def complexity(kind,c):
    if kind == "standard":
        parameters = 90*c*c + 376*c + 10
        macs = 28*28*9*c + 14*14*18*c*c + 7*7*72*c*c + 360*c
    else:
        parameters = 10*c*c + 406*c + 10
        macs = 28*28*9*c + 14*14*(9*c+2*c*c) + 7*7*(18*c+8*c*c) + 360*c
    return {"parameters":int(parameters), "float32_payload_bytes":int(4*parameters),
            "conv_linear_macs":int(macs), "mac_scope":"convolution and linear multiply-accumulates; bias, ReLU and pooling excluded"}


class SmallCNN(nn.Module):
    def __init__(self, kind, width, seed=0):
        super().__init__()
        self.kind = kind
        self.width = int(width)
        c = self.width
        shapes = {"w1":(c,1,3,3), "b1":(c,)}
        if kind == "standard":
            shapes.update({"w2":(2*c,c,3,3), "b2":(2*c,),
                           "w3":(4*c,2*c,3,3), "b3":(4*c,)})
        else:
            shapes.update({"dw2":(c,1,3,3), "db2":(c,),
                           "pw2":(2*c,c,1,1), "pb2":(2*c,),
                           "dw3":(2*c,1,3,3), "db3":(2*c,),
                           "pw3":(4*c,2*c,1,1), "pb3":(4*c,)})
        shapes.update({"wf":(10,36*c), "bf":(10,)})
        rng = np.random.default_rng(seed)
        tensors = {}
        for name, shape in shapes.items():
            if len(shape) == 1:
                value = np.zeros(shape, dtype=np.float32)
            else:
                fan = int(np.prod(shape[1:]))
                value = rng.normal(0, math.sqrt((1 if name=="wf" else 2)/fan), shape).astype(np.float32)
            tensors[name] = nn.Parameter(torch.from_numpy(value))
        self.p = nn.ParameterDict(tensors)

    def forward(self, x, trace=False, channel_keep=None):
        p = self.p
        t = {}
        t["z1"] = F.conv2d(x,p["w1"],p["b1"],padding=1)
        h = F.relu(t["z1"])
        if channel_keep is not None: h = h * channel_keep[0][None,:,None,None]
        t["h1"] = h = F.avg_pool2d(h,2)
        for stage in [2,3]:
            if self.kind == "standard":
                t["z"+str(stage)] = F.conv2d(h,p["w"+str(stage)],p["b"+str(stage)],padding=1)
                h = F.relu(t["z"+str(stage)])
            else:
                t["d"+str(stage)] = F.conv2d(h,p["dw"+str(stage)],p["db"+str(stage)],padding=1,groups=h.shape[1])
                h = F.relu(t["d"+str(stage)])
                t["z"+str(stage)] = F.conv2d(h,p["pw"+str(stage)],p["pb"+str(stage)])
                h = F.relu(t["z"+str(stage)])
            if channel_keep is not None: h = h * channel_keep[stage-1][None,:,None,None]
            t["h"+str(stage)] = h = F.avg_pool2d(h,2)
        t["flat"] = h.flatten(1)
        t["logits"] = F.linear(t["flat"],p["wf"],p["bf"])
        return (t["logits"],t) if trace else t["logits"]


def layout(model):
    start = 0
    answer = []
    for name,p in model.named_parameters():
        answer.append({"name":name, "shape":list(p.shape), "start":start, "end":start+p.numel()})
        start += p.numel()
    return answer


def flat(model, what="parameters", optim=None):
    out = []
    for p in model.parameters():
        if what == "parameters": q=p.detach()
        elif what == "gradient": q=p.grad.detach()
        else: q=optim.state.get(p,{}).get(what,torch.zeros_like(p))
        out.append(q.reshape(-1).cpu().numpy().copy())
    return np.concatenate(out)


def assign(model, vector):
    with torch.no_grad():
        pos = 0
        for p in model.parameters():
            size = p.numel()
            p.copy_(torch.from_numpy(np.asarray(vector[pos:pos+size],dtype=np.float32).reshape(tuple(p.shape))))
            pos += size


@torch.no_grad()
def predict(model,x,batch=256):
    return torch.cat([model(x[k:k+batch]) for k in range(0,len(x),batch)]).cpu().numpy()


def measure(logits,labels):
    z = np.asarray(logits,dtype=np.float64)
    labels = np.asarray(labels)
    a = z-z.max(1,keepdims=True)
    lp = a-np.log(np.exp(a).sum(1,keepdims=True))
    return {"ce":float(-lp[np.arange(len(z)),labels].mean()),
            "accuracy":float((z.argmax(1)==labels).mean()),
            "correct":int((z.argmax(1)==labels).sum()),"n":len(z)}


def run_model(model, name, seed, data, orders, folder=OUT, initial=None, mask=None,
              teacher_logits=None, temperature=1., hard_weight=1., lr=LR, extra=None):
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    if initial is not None: assign(model,initial)
    mask_t = None
    if mask is not None:
        mask_t = []
        pos = 0
        with torch.no_grad():
            for p in model.parameters():
                a = torch.from_numpy(np.asarray(mask[pos:pos+p.numel()],dtype=np.float32).reshape(tuple(p.shape)))
                p.mul_(a);mask_t.append(a);pos+=p.numel()
    metadata = {"name":name,"kind":model.kind,"width":model.width,"seed":seed,
                "epochs":len(orders),"batch_size":BATCH,"lr":lr,"temperature":temperature,
                "hard_weight":hard_weight,"layout":layout(model),
                "mask":mask is not None,**complexity(model.kind,model.width),
                "extra":extra or {}}
    initial = flat(model)
    metadata["actual_parameter_count"] = len(initial)
    if len(initial) != metadata["parameters"]: raise ValueError("Architecture count does not match its layers.")
    optim = torch.optim.Adam(model.parameters(),lr=lr,betas=(.9,.999),eps=1e-8,weight_decay=0,
                             amsgrad=False,foreach=False,fused=False)
    checkpoints=[initial.copy()]
    metrics=[]
    losses=[];norms=[];hard_losses=[];soft_losses=[]
    audits={k:[] for k in ["step","indices","before","after","gradient","m_before","v_before","m_after","v_after","logits_before","logits_after","loss"]}
    traces={}
    x,y = data["train_x"],data["train_y"]
    tq = torch.from_numpy(teacher_logits) if teacher_logits is not None else None
    start=time.perf_counter()
    for epoch in range(len(orders)+1):
        train_logits=predict(model,x)
        val_logits=predict(model,data["val_x"])
        metrics.append({"epoch":epoch,"updates":len(losses),
                        "train":measure(train_logits,y.numpy()),"val":measure(val_logits,data["val_y"].numpy())})
        if epoch==len(orders): break
        for begin in range(0,len(x),BATCH):
            ids = orders[epoch,begin:begin+BATCH]
            xb,yb=x[ids],y[ids]
            is_audit=begin==0
            if is_audit:
                audits["step"].append(len(losses))
                audits["indices"].append(ids.copy())
                audits["before"].append(flat(model))
                audits["m_before"].append(flat(model,"exp_avg",optim))
                audits["v_before"].append(flat(model,"exp_avg_sq",optim))
            optim.zero_grad(set_to_none=True)
            logits=model(xb)
            hard=F.cross_entropy(logits,yb,reduction="mean")
            soft=torch.zeros((),dtype=logits.dtype)
            loss=hard
            if tq is not None:
                target=F.softmax(tq[ids]/temperature,dim=-1)
                soft=-(target*F.log_softmax(logits/temperature,dim=-1)).sum(-1).mean()
                loss=hard_weight*hard+(1-hard_weight)*(temperature**2)*soft
            loss.backward()
            if mask_t is not None:
                for p,m in zip(model.parameters(),mask_t): p.grad.mul_(m)
            grad=flat(model,"gradient")
            losses.append(float(loss.detach()))
            hard_losses.append(float(hard.detach()))
            soft_losses.append(float(soft.detach()))
            norms.append(float(np.linalg.norm(grad.astype(np.float64))))
            if is_audit:
                audits["gradient"].append(grad)
                audits["logits_before"].append(logits.detach().cpu().numpy().copy())
                audits["loss"].append(float(loss.detach()))
                if epoch==0:
                    with torch.no_grad():
                        _,t=model(xb[:8],trace=True)
                    traces={key:value.cpu().numpy() for key,value in t.items()}
            optim.step()
            if mask_t is not None:
                with torch.no_grad():
                    for p,m in zip(model.parameters(),mask_t): p.mul_(m)
            if is_audit:
                audits["after"].append(flat(model))
                audits["m_after"].append(flat(model,"exp_avg",optim))
                audits["v_after"].append(flat(model,"exp_avg_sq",optim))
                with torch.no_grad(): audits["logits_after"].append(model(xb).cpu().numpy())
        checkpoints.append(flat(model))
        print(json.dumps({"name":name,"epoch":epoch+1,"updates":len(losses),
                          "last_batch_ce":hard_losses[-1],"elapsed":round(time.perf_counter()-start,2)}),flush=True)
    selected=0
    for i in range(1,len(metrics)):
        if metrics[i]["val"]["ce"] < metrics[selected]["val"]["ce"]: selected=i
    predictions={}
    final=checkpoints[-1]
    for tag,vec in [("final",final),("selected",checkpoints[selected])]:
        assign(model,vec)
        for split in ["train","val","test"]:
            predictions[tag+"_"+split]=predict(model,data[split+"_x"])
    assign(model,final)
    arrays={"initial":initial,"epoch_weights":np.stack(checkpoints),"orders":orders,
            "step_loss":np.asarray(losses),"step_hard_ce":np.asarray(hard_losses),
            "step_soft_ce":np.asarray(soft_losses),"step_gradient_norm":np.asarray(norms),
            "selected":checkpoints[selected],"final":final,
            "final_adam_m":flat(model,"exp_avg",optim),"final_adam_v":flat(model,"exp_avg_sq",optim)}
    if mask is not None: arrays["mask"]=np.asarray(mask,dtype=np.float32)
    if teacher_logits is not None: arrays["teacher_train_logits"]=teacher_logits
    arrays.update({"audit_"+k:np.stack(v) for k,v in audits.items()})
    arrays.update({"first_trace_"+k:v for k,v in traces.items()})
    arrays.update({k+"_logits":v for k,v in predictions.items()})
    np.savez_compressed(folder/(name+".npz"),**arrays)
    metadata.update({"selected_epoch":selected,"updates":len(losses),"history":metrics,
                     "selected_metrics":{split:measure(predictions["selected_"+split],data[split+"_y"].numpy()) for split in ["train","val","test"]},
                     "final_metrics":{split:measure(predictions["final_"+split],data[split+"_y"].numpy()) for split in ["train","val","test"]},
                     "elapsed_seconds":time.perf_counter()-start,
                     "file":str((folder/(name+".npz")).relative_to(ROOT)).replace("\\","/")})
    write_json(folder/(name+".json"),metadata)
    print(json.dumps({"DONE":name,"selected_epoch":selected,"selected_test":metadata["selected_metrics"]["test"],
                      "seconds":metadata["elapsed_seconds"]}),flush=True)
    return metadata


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--prepare",action="store_true")
    ap.add_argument("--phase",choices=["base"],default="base")
    ap.add_argument("--seed",type=int,default=17)
    args=ap.parse_args()
    if args.prepare:
        prepare()
        return
    data=load_data()
    orders=make_orders(args.seed,len(data["train_x"]))
    results=[]
    for kind in ["standard","depthwise"]:
        for width in WIDTHS:
            name=f"{kind}-c{width}-s{args.seed}"
            m=SmallCNN(kind,width,args.seed)
            results.append(run_model(m,name,args.seed,data,orders))
            write_json(OUT/f"base-seed{args.seed}.json",results)
    print("BASE_COMPLETE",args.seed,len(results),sum(r["updates"] for r in results),flush=True)


if __name__=="__main__":
    main()
