"""Reproduce thtang's 2017 homework generator on CPU.

Architecture and checkpoint source:
https://github.com/thtang/ADLxMLDS2017/tree/master/hw4
The layer names, channels, biases, BatchNorm and output scaling follow generate.py.
The two checkpoints are downloaded public student submissions, not this lesson's training.
"""
from pathlib import Path
import argparse, json, re
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
HAIR = ["aqua","black","blonde","blue","brown","gray","green","orange","pink","purple","red","white"]
EYES = ["aqua","black","blue","brown","gray","green","orange","pink","purple","red","yellow"]
# These orders were read from the original hair_encoder.pkl / eyes_encoder.pkl.
# Explicit lists keep inference independent of the old NumPy pickle encoding.

class HistoricalGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        dims = [123,512,256,128,64,3]
        for i in range(1,6):
            setattr(self, f"deconv{i}", nn.ConvTranspose2d(
                dims[i-1], dims[i], 4, 1 if i==1 else 2, 0 if i==1 else 1))
            if i<5:
                setattr(self, f"deconv{i}_bn", nn.BatchNorm2d(dims[i]))

    def forward(self, noise, condition):
        x = torch.cat((noise, condition), dim=1)
        for i in range(1,5):
            x = F.leaky_relu(getattr(self,f"deconv{i}_bn")(
                getattr(self,f"deconv{i}")(x)), negative_slope=0.2)
        return torch.tanh(self.deconv5(x))/2.0+0.5

def condition_vector(hair, eyes):
    y=torch.zeros(23,dtype=torch.float32)
    y[HAIR.index(hair)]=1
    y[12+EYES.index(eyes)]=1
    return y.reshape(23,1,1)

def parse_complete_condition(text):
    h=re.findall(r"\b("+"|".join(HAIR)+r") hair\b",text.lower())
    e=re.findall(r"\b("+"|".join(EYES)+r") eyes\b",text.lower())
    if len(set(h))!=1 or len(set(e))!=1:
        raise ValueError("Provide one hair color and one eye color, e.g. blue hair red eyes")
    return h[0],e[0]

def resolve_condition(text):
    """Follow original generate.py: fill an omitted attribute with its modal partner."""
    h=re.findall(r"\b([a-z]+)\s+hair\b",text.lower())
    e=re.findall(r"\b([a-z]+)\s+eyes\b",text.lower())
    if len(h)>1 or len(e)>1 or not (h or e):
        raise ValueError("Provide at most one hair color and one eye color; include at least one")
    if h and h[0] not in HAIR:raise ValueError("Unknown hair color: "+h[0])
    if e and e[0] not in EYES:raise ValueError("Unknown eye color: "+e[0])
    frequency=json.loads((ROOT/"reference_assets/original-color-frequency.json").read_text(encoding="utf-8"))
    if not h:
        counts=frequency["hair_given_eyes"][e[0]+" eyes"]
        h=[max(counts,key=counts.get).removesuffix(" hair")]
    if not e:
        counts=frequency["eyes_given_hair"][h[0]+" hair"]
        e=[max(counts,key=counts.get).removesuffix(" eyes")]
    return h[0],e[0]

def load_generator(checkpoint=100):
    path=ROOT/"reference_assets"/f"thtang-generator-{checkpoint}.pkl"
    net=HistoricalGenerator()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net.eval()

@torch.inference_mode()
def generate(texts, noise, checkpoint=100):
    model=load_generator(checkpoint)
    y=torch.stack([condition_vector(*resolve_condition(s)) for s in texts])
    z=noise.reshape(len(texts),100,1,1)
    return model(z,y).numpy().transpose(0,2,3,1)

def write_official_samples(text_path, out_dir, checkpoint=100, seed=20171214):
    import csv
    rows=list(csv.reader(Path(text_path).read_text(encoding="utf-8-sig").splitlines()))
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    rng=torch.Generator().manual_seed(seed)
    noise=torch.randn(5,100,1,1,generator=rng)
    records=[]
    for row in rows:
        if not row:continue
        text_id,text=row[0],row[1]
        arrays=generate([text]*5,noise,checkpoint)
        for j,array in enumerate(arrays,1):
            path=out/f"sample_{text_id}_{j}.jpg"
            Image.fromarray(np.clip(np.rint(array*255),0,255).astype("uint8")).save(path,quality=95)
            records.append({"id":text_id,"description":text,"sample":j,"path":path.name,"resolved_condition":list(resolve_condition(text))})
    return records

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("text_path")
    p.add_argument("--output",default=str(ROOT/"reference_outputs"/"samples"))
    p.add_argument("--checkpoint",type=int,choices=[100,200],default=100)
    p.add_argument("--seed",type=int,default=20171214)
    args=p.parse_args()
    torch.set_num_threads(4)
    files=write_official_samples(args.text_path,args.output,args.checkpoint,args.seed)
    print(json.dumps({"checkpoint":args.checkpoint,"images":len(files),"records":files},indent=2))
