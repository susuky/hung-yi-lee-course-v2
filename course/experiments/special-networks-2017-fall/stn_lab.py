"""Label-supervised affine STN on a fixed, distorted MNIST subset.

Both variants start with identical classifier weights and see identical minibatches.
The affine grid maps output coordinates back into the input; align_corners=False.
"""
from pathlib import Path
import argparse, json, time, copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(2)

def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def warp(images, theta):
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    return F.grid_sample(images, grid, mode="bilinear",
                         padding_mode="zeros", align_corners=False)

def prepare_data(source=None):
    target = ROOT / "data/stn-mnist.npz"
    if target.exists():
        return target
    source = Path(source) if source else ROOT.parents[1] / "sources/data/keras-mnist-2017/mnist.npz"
    raw = np.load(source)
    rng = np.random.default_rng(20261121)
    ids = rng.permutation(len(raw["y_train"]))
    selected = {"train": ids[:12000], "dev": ids[12000:14000],
                "test": rng.permutation(len(raw["y_test"]))[:2000]}
    result = {}
    for split, ix in selected.items():
        upstream = "test" if split == "test" else "train"
        images = torch.from_numpy(raw["x_" + upstream][ix].copy()).float()[:,None] / 255
        images = F.pad(images, (6,6,6,6))
        n = len(ix)
        angle = rng.uniform(-np.pi/4, np.pi/4, n).astype("float32")
        scale = rng.uniform(1.0, 1.6, n).astype("float32")
        shift = rng.uniform(-.35, .35, (n,2)).astype("float32")
        theta = np.zeros((n,2,3),np.float32)
        theta[:,0,0] = scale * np.cos(angle)
        theta[:,0,1] = -scale * np.sin(angle)
        theta[:,1,0] = scale * np.sin(angle)
        theta[:,1,1] = scale * np.cos(angle)
        theta[:,:,2] = shift
        batches = [warp(images[i:i+128], torch.from_numpy(theta[i:i+128])).numpy()
                   for i in range(0,n,128)]
        result[split+"_image"] = np.concatenate(batches)
        result[split+"_label"] = raw["y_"+upstream][ix].astype(np.int64)
        result[split+"_original_index"] = ix
        result[split+"_source_image"] = raw["x_"+upstream][ix]
        result[split+"_theta"] = theta
    target.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(target,**result)
    write_json(ROOT/"data/stn-mnist-source.json", {
        "source_file":str(source),"dataset":"MNIST via the existing Keras mnist.npz",
        "original_train":60000,"original_test":10000,"split_seed":20261121,
        "counts":{k:len(v) for k,v in selected.items()},
        "train_and_dev_original_indices_disjoint":not bool(set(selected["train"])&set(selected["dev"])),
        "preprocessing":"uint8/255, pad six zeros on each side:28x28->40x40",
        "observed_image":"Warp(base, theta); theta maps normalized output (x,y,1) to normalized source coordinates",
        "theta":"[[a*cos(phi),-a*sin(phi),tx],[a*sin(phi),a*cos(phi),ty]]",
        "angle_degrees":[-45,45],"backward_scale":[1,1.6],"translation_range":[-.35,.35],
        "sampler":"bilinear, zeros padding, align_corners=False",
        "fixed_distortions":True,
        "supervision":"digit class only; theta is retained for analysis, never included in training loss"
    })
    return target

class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1,8,5),nn.ReLU(),nn.MaxPool2d(2),
                                  nn.Conv2d(8,16,5),nn.ReLU(),nn.MaxPool2d(2))
        self.fc = nn.Sequential(nn.Linear(16*7*7,64),nn.ReLU(),nn.Linear(64,10))
    def forward(self,x):
        return self.fc(self.conv(x).flatten(1))

class Localizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1,8,7),nn.ReLU(),nn.MaxPool2d(2),
                                  nn.Conv2d(8,10,5),nn.ReLU(),nn.MaxPool2d(2))
        self.fc = nn.Sequential(nn.Linear(10*6*6,32),nn.ReLU(),nn.Linear(32,6))
        nn.init.zeros_(self.fc[-1].weight)
        with torch.no_grad():
            self.fc[-1].bias.copy_(torch.tensor([1.,0.,0.,0.,1.,0.]))
    def forward(self,x):
        return self.fc(self.conv(x).flatten(1)).reshape(-1,2,3)

class DigitModel(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.classifier=Classifier()
        self.localizer=Localizer() if mode=="stn" else None
    def forward(self,x,details=False,theta=None):
        if theta is None:
            theta = self.localizer(x) if self.localizer is not None else torch.eye(2,3).expand(len(x),-1,-1)
        aligned=warp(x,theta) if self.localizer is not None else x
        logits=self.classifier(aligned)
        return (logits,theta,aligned) if details else logits

def evaluate(model,images,labels,theta_override=None):
    logits=[];thetas=[]
    model.eval()
    with torch.no_grad():
        for i in range(0,len(labels),128):
            theta=None if theta_override is None else theta_override[i:i+128]
            z,t,_=model(images[i:i+128],True,theta)
            logits.append(z.numpy());thetas.append(t.numpy())
    z=np.concatenate(logits);t=np.concatenate(thetas)
    logp=z.astype(np.float64)-z.max(-1,keepdims=True)
    logp-=np.log(np.exp(logp).sum(-1,keepdims=True))
    pred=z.argmax(-1);y=labels.numpy()
    metrics={"ce":float(-logp[np.arange(len(y)),y].mean()),
             "correct":int((pred==y).sum()),"n":len(y),
             "accuracy":float((pred==y).mean())}
    return metrics,z,t

def load_selected(folder):
    report=json.loads((Path(folder)/"report.json").read_text(encoding="utf-8"))
    model=DigitModel(report["mode"])
    model.load_state_dict(torch.load(Path(folder)/"selected.pt",map_location="cpu",weights_only=True))
    model.eval()
    return model,report

def train_one(mode,seed,steps=1000):
    folder=ROOT/f"results/stn/{mode}-seed{seed}"
    if (folder/"report.json").exists():
        return json.loads((folder/"report.json").read_text(encoding="utf-8"))
    folder.mkdir(parents=True,exist_ok=True)
    data=np.load(prepare_data())
    splits={s:(torch.from_numpy(data[s+"_image"]),torch.from_numpy(data[s+"_label"]))
            for s in ["train","dev","test"]}
    torch.manual_seed(seed)
    model=DigitModel(mode)
    groups=[{"params":model.classifier.parameters(),"lr":.001}]
    if model.localizer is not None:
        groups.append({"params":model.localizer.parameters(),"lr":.0003})
    optimizer=torch.optim.Adam(groups)
    rng=np.random.default_rng(seed+1000)
    batches=rng.integers(0,len(splits["train"][1]),(steps,64))
    history=[];losses=[];best=float("inf");best_step=0;first={}
    initial_classifier={k:v.detach().clone() for k,v in model.classifier.state_dict().items()}
    torch.save(initial_classifier,folder/"initial-classifier.pt")
    started=time.perf_counter()
    def checkpoint(step):
        nonlocal best,best_step
        dv,_,_=evaluate(model,*splits["dev"])
        row={"step":step,"dev":dv}
        if losses:row["last100_train_minibatch_ce"]=float(np.mean(losses[-100:]))
        history.append(row)
        if dv["ce"] < best:
            best=dv["ce"];best_step=step
            torch.save(model.state_dict(),folder/"selected.pt")
        print(json.dumps({"mode":mode,"seed":seed,**row}),flush=True)
    checkpoint(0)
    for step,ix in enumerate(batches,1):
        model.train();optimizer.zero_grad(set_to_none=True)
        x,y=splits["train"];logits,theta,aligned=model(x[ix],True)
        loss=F.cross_entropy(logits,y[ix]);loss.backward()
        if step==1:
            first={"batch":ix,"logits_before":logits.detach().numpy(),
                   "theta_before":theta.detach().numpy(),"loss_before":np.array(loss.item())}
            for name,p in model.named_parameters():
                first["before__"+name]=p.detach().numpy().copy()
                first["gradient__"+name]=p.grad.detach().numpy().copy()
        optimizer.step()
        if step==1:
            with torch.no_grad():
                first["loss_after"]=np.array(F.cross_entropy(model(x[ix]),y[ix]).item())
            for name,p in model.named_parameters():first["after__"+name]=p.detach().numpy().copy()
        losses.append(loss.item())
        if step%100==0 or step==steps:checkpoint(step)
    torch.save(model.state_dict(),folder/"final.pt")
    model.load_state_dict(torch.load(folder/"selected.pt",weights_only=True,map_location="cpu"))
    arrays={"batch_indices":batches,"step_losses":np.asarray(losses)}
    metrics={}
    for split in splits:
        met,z,t=evaluate(model,*splits[split])
        metrics[split]=met;arrays[split+"_logits"]=z;arrays[split+"_theta"]=t
    controls={}
    if mode=="stn":
        x,y=splits["test"]
        ident=torch.eye(2,3).expand(len(y),-1,-1)
        controls["identity_theta"],arrays["identity_logits"],_=evaluate(model,x,y,ident)
        order=np.random.default_rng(997+seed).permutation(len(y))
        shuffled=torch.from_numpy(arrays["test_theta"][order])
        controls["shuffled_theta"],arrays["shuffled_logits"],_=evaluate(model,x,y,shuffled)
        arrays["shuffled_order"]=order
        original=np.concatenate([data["test_theta"],np.broadcast_to(np.array([0,0,1],np.float32),(len(y),1,3))],1)
        aligned=np.concatenate([arrays["test_theta"],np.broadcast_to(np.array([0,0,1],np.float32),(len(y),1,3))],1)
        arrays["composed_theta"]=(original@aligned)[:,:2]
        controls["mean_affine_composition_squared_error"]=float(np.mean((arrays["composed_theta"]-np.eye(2,3))**2))
    np.savez_compressed(folder/"predictions.npz",**arrays)
    np.savez_compressed(folder/"first-step.npz",**first)
    report={"mode":mode,"seed":seed,"steps":steps,"batch_size":64,
            "selected_step":best_step,"selection":"minimum development cross-entropy among step0 and every100/final",
            "optimizer":"Adam, default betas(.9,.999),eps1e-8","classifier_learning_rate":.001,
            "localizer_learning_rate":.0003 if mode=="stn" else None,
            "gradient_clipping":None,
            "parameter_count":sum(p.numel() for p in model.parameters()),
            "classifier_parameter_count":sum(p.numel() for p in model.classifier.parameters()),
            "localizer_parameter_count":sum(p.numel() for p in model.localizer.parameters()) if mode=="stn" else 0,
            "metrics":metrics,"controls":controls,"history":history,
            "seconds":time.perf_counter()-started,"torch":torch.__version__,
            "training_labels":"digits only","test_not_used_for_selection":True,
            "first_step_loss":[float(first["loss_before"]),float(first["loss_after"])]}
    write_json(folder/"report.json",report)
    print("FINISHED",json.dumps({k:report[k] for k in ["mode","seed","selected_step","metrics","controls","seconds"]}),flush=True)
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--prepare-only",action="store_true")
    p.add_argument("--source")
    p.add_argument("--seeds",default="17,31")
    p.add_argument("--steps",type=int,default=1000)
    a=p.parse_args()
    print("DATA",prepare_data(a.source),flush=True)
    if a.prepare_only:return
    runs=[]
    for seed in map(int,a.seeds.split(",")):
        for mode in ["baseline","stn"]:runs.append(train_one(mode,seed,a.steps))
    write_json(ROOT/"results/stn-summary.json",{"runs":runs})
if __name__=="__main__":main()
