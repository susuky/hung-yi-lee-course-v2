"""Models and measured costs for the ML2023 HW13 lesson."""
from __future__ import annotations
import ast, copy, io, json, statistics, time
from pathlib import Path
from typing import Any, Callable, List, Optional, Type, Union
import numpy as np
import torch
from torch import nn, Tensor
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "sources/notes/ml2023-hw13-data-acquisition-20261112.json"

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def save_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def teacher_model():
    path = ROOT / "sources/code/ml2023-hw13-torchvision-v0.10.0-resnet.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {"conv3x3", "conv1x1", "BasicBlock", "Bottleneck", "ResNet"}
    scope = dict(globals())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    model = scope["ResNet"](scope["BasicBlock"], [2,2,2,2], num_classes=11)
    state = torch.load(ROOT / "sources/data/ml2023-hw13/resnet18_teacher.ckpt",
                       map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)

def archived_student():
    path = ROOT / "sources/notebooks/ml2023-hw13-archived.ipynb"
    nb = read_json(path)
    source = "".join(nb["cells"][17]["source"])
    tree = ast.parse(source)
    scope = {"torch": torch, "nn": nn, "__name__": "hw13_archived_student"}
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
             and n.name in {"dwpw_conv", "StudentNet", "get_student_model"}]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path) + ":cell17", "exec"), scope)
    return scope["get_student_model"]()

class VideoStarter(nn.Module):
    """Transcribed from IV8jgKf9ToE 16:40/17:05, not the unavailable main Colab."""
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3,4,3), nn.BatchNorm2d(4), nn.ReLU(),
            nn.Conv2d(4,16,3), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2,2,0),
            nn.Conv2d(16,64,3), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2,2,0),
            nn.Conv2d(64,84,3), nn.BatchNorm2d(84), nn.ReLU(), nn.MaxPool2d(2,2,0),
            nn.AdaptiveAvgPool2d((1,1)))
        self.fc = nn.Sequential(nn.Linear(84,11))
    def forward(self,x):
        return self.fc(self.cnn(x).flatten(1))

def official_lenet():
    path = ROOT / "sources/notebooks/ml2023-hw13-pruning-official.ipynb"
    nb = read_json(path)
    scope = {"torch":torch, "nn":nn, "F":torch.nn.functional, "__name__":"hw13_q3"}
    tree = ast.parse("".join(nb["cells"][1]["source"]))
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LeNet"]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path)+":cell1", "exec"), scope)
    return scope["LeNet"]()

def parameter_count(model):
    return sum(p.numel() for p in model.parameters())

def cost(model, side=224):
    model.eval()
    layers=[]; handles=[]
    def hook(name, layer):
        def record(module, inp, out):
            if isinstance(module, nn.Conv2d):
                macs = out[0].numel() * (module.in_channels // module.groups) * np.prod(module.kernel_size)
            else:
                macs = out[0].numel() * module.in_features
            layers.append({"name":name, "type":type(module).__name__,
                           "output_shape":list(out.shape),
                           "parameters":sum(p.numel() for p in module.parameters(recurse=False)),
                           "macs":int(macs)})
        return record
    for name,m in model.named_modules():
        if isinstance(m,(nn.Conv2d,nn.Linear)):
            handles.append(m.register_forward_hook(hook(name,m)))
    with torch.inference_mode(): model(torch.zeros(1,3,side,side))
    for h in handles: h.remove()
    state=model.state_dict(); buf=io.BytesIO(); torch.save(state,buf)
    return {"parameters":parameter_count(model),
            "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
            "parameter_bytes":sum(p.numel()*p.element_size() for p in model.parameters()),
            "state_tensor_bytes":sum(v.numel()*v.element_size() for v in state.values()),
            "torch_save_bytes":buf.getbuffer().nbytes,
            "conv_linear_macs":sum(r["macs"] for r in layers), "layers":layers}

def latency(model, x, warmup=3, repeats=12):
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup): model(x)
        samples=[]
        for _ in range(repeats):
            start=time.perf_counter(); model(x)
            samples.append((time.perf_counter()-start)*1000)
    return {"batch":len(x),"threads":torch.get_num_threads(),"warmup":warmup,
            "repeats":repeats,"samples_ms":samples,"median_ms":statistics.median(samples),
            "p90_ms":float(np.percentile(samples,90))}

def transform_image(path, side=224, resize_short=256):
    """PIL bilinear resize (shorter edge), center crop, float RGB, ImageNet normalization."""
    im=Image.open(path).convert("RGB"); w,h=im.size
    if w <= h: new=(resize_short,int(resize_short*h/w))
    else: new=(int(resize_short*w/h),resize_short)
    im=im.resize(new,Image.Resampling.BILINEAR)
    left=round((im.width-side)/2); top=round((im.height-side)/2)
    im=im.crop((left,top,left+side,top+side))
    a=np.asarray(im,dtype=np.float32).copy()/255.0
    x=torch.from_numpy(a).permute(2,0,1)
    return (x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]

def load_data(side=224, resize_short=256):
    info=read_json(MANIFEST); result={}
    for split in ("training","validation","evaluation"):
        rows=[r for r in info["images"] if r["split"]==split]
        result[split]={"x":torch.stack([transform_image(ROOT/r["path"],side,resize_short) for r in rows]),
                       "y":torch.tensor([r["label"] if r["label"] is not None else -1 for r in rows]),
                       "rows":rows}
    return result

class ChannelGate(nn.Module):
    def __init__(self, channels, keep):
        super().__init__()
        gate=torch.zeros(1,channels,1,1);gate[:,keep]=1
        self.register_buffer("gate",gate)
    def forward(self,x): return x*self.gate

def sliced_bn(old, keep):
    new=nn.BatchNorm2d(len(keep),eps=old.eps,momentum=old.momentum,
                       affine=old.affine,track_running_stats=old.track_running_stats)
    with torch.no_grad():
        if old.affine:
            new.weight.copy_(old.weight[keep]);new.bias.copy_(old.bias[keep])
        if old.track_running_stats:
            new.running_mean.copy_(old.running_mean[keep]);new.running_var.copy_(old.running_var[keep])
            new.num_batches_tracked.copy_(old.num_batches_tracked)
    return new

def slim_channels(model, location="late", keep_fraction=.5):
    """Return a gated full-shape reference and the matching physically smaller dense network."""
    gated=copy.deepcopy(model).eval(); slim=copy.deepcopy(model).eval()
    if location=="late":
        old=model.cnn[7][3]; channels=old.out_channels
        keep=torch.topk(old.weight.detach().abs().flatten(1).sum(1),
                        max(1,round(channels*keep_fraction))).indices.sort().values
        new=nn.Conv2d(old.in_channels,len(keep),1,bias=old.bias is not None)
        with torch.no_grad():
            new.weight.copy_(old.weight[keep])
            if old.bias is not None:new.bias.copy_(old.bias[keep])
        slim.cnn[7][3]=new;slim.cnn[7][4]=sliced_bn(model.cnn[7][4],keep)
        oldfc=model.fc[0];newfc=nn.Linear(len(keep),oldfc.out_features,bias=oldfc.bias is not None)
        with torch.no_grad():
            newfc.weight.copy_(oldfc.weight[:,keep])
            if oldfc.bias is not None:newfc.bias.copy_(oldfc.bias)
        slim.fc[0]=newfc
        gated.cnn[7].add_module("channel_gate",ChannelGate(channels,keep))
    else:
        oldpw=model.cnn[4][3];channels=oldpw.in_channels
        keep=torch.topk(oldpw.weight.detach().abs().sum((0,2,3)),
                        max(1,round(channels*keep_fraction))).indices.sort().values
        oldstem=model.cnn[0]
        newstem=nn.Conv2d(3,len(keep),oldstem.kernel_size,oldstem.stride,oldstem.padding,bias=False)
        with torch.no_grad():newstem.weight.copy_(oldstem.weight[keep])
        slim.cnn[0]=newstem;slim.cnn[1]=sliced_bn(model.cnn[1],keep)
        olddw=model.cnn[4][0]
        newdw=nn.Conv2d(len(keep),len(keep),olddw.kernel_size,olddw.stride,olddw.padding,
                        groups=len(keep),bias=olddw.bias is not None)
        with torch.no_grad():
            newdw.weight.copy_(olddw.weight[keep])
            if olddw.bias is not None:newdw.bias.copy_(olddw.bias[keep])
        slim.cnn[4][0]=newdw;slim.cnn[4][1]=sliced_bn(model.cnn[4][1],keep)
        newpw=nn.Conv2d(len(keep),oldpw.out_channels,1,bias=oldpw.bias is not None)
        with torch.no_grad():
            newpw.weight.copy_(oldpw.weight[:,keep])
            if oldpw.bias is not None:newpw.bias.copy_(oldpw.bias)
        slim.cnn[4][3]=newpw
        gated.cnn[4][2]=nn.Sequential(nn.ReLU(),ChannelGate(channels,keep))
    return gated.eval(),slim.eval(),keep.tolist()
