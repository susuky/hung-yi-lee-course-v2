"""A4 bonus: unpaired anime A -> realistic face B with a compact CycleGAN.
The included smoke calculation uses synthetic tensors; train with local real datasets
to produce a domain-transfer checkpoint.
"""
from pathlib import Path
import argparse,itertools,json,random,time
import numpy as np
from PIL import Image,ImageOps
import torch
from torch import nn
ROOT=Path(__file__).resolve().parent

class ResidualBlock(nn.Module):
    def __init__(self,channels):
        super().__init__();self.net=nn.Sequential(
          nn.ReflectionPad2d(1),nn.Conv2d(channels,channels,3,bias=False),nn.InstanceNorm2d(channels),nn.ReLU(),
          nn.ReflectionPad2d(1),nn.Conv2d(channels,channels,3,bias=False),nn.InstanceNorm2d(channels))
    def forward(self,x):return x+self.net(x)

class Translator(nn.Module):
    def __init__(self,base=32,blocks=6):
        super().__init__()
        layers=[nn.ReflectionPad2d(3),nn.Conv2d(3,base,7,bias=False),nn.InstanceNorm2d(base),nn.ReLU()]
        channels=base
        for _ in range(2):
            layers += [nn.Conv2d(channels,2*channels,3,2,1,bias=False),nn.InstanceNorm2d(2*channels),nn.ReLU()]
            channels*=2
        layers += [ResidualBlock(channels) for _ in range(blocks)]
        for _ in range(2):
            layers += [nn.ConvTranspose2d(channels,channels//2,3,2,1,output_padding=1,bias=False),nn.InstanceNorm2d(channels//2),nn.ReLU()]
            channels//=2
        layers += [nn.ReflectionPad2d(3),nn.Conv2d(base,3,7),nn.Tanh()]
        self.net=nn.Sequential(*layers);self.apply(init)
    def forward(self,x):return self.net(x)

class PatchDiscriminator(nn.Module):
    def __init__(self,base=32):
        super().__init__()
        layers=[nn.Conv2d(3,base,4,2,1),nn.LeakyReLU(.2)]
        channels=base
        for stride in [2,2,1]:
            layers += [nn.Conv2d(channels,2*channels,4,stride,1,bias=False),nn.InstanceNorm2d(2*channels),nn.LeakyReLU(.2)]
            channels*=2
        layers.append(nn.Conv2d(channels,1,4,1,1))
        self.net=nn.Sequential(*layers);self.apply(init)
    def forward(self,x):return self.net(x)

def init(m):
    if isinstance(m,(nn.Conv2d,nn.ConvTranspose2d)):
        nn.init.normal_(m.weight,0,.02)
        if m.bias is not None:nn.init.zeros_(m.bias)

def freeze(net,value):
    for p in net.parameters():p.requires_grad_(not value)

class ImagePool:
    def __init__(self,size=50,seed=2017):self.size=size;self.items=[];self.rng=random.Random(seed)
    def query(self,batch):
        selected=[]
        for image in batch.detach():
            image=image[None].clone()
            if len(self.items)<self.size:self.items.append(image);selected.append(image)
            elif self.rng.random()>.5:
                idx=self.rng.randrange(self.size);old=self.items[idx].clone();self.items[idx]=image;selected.append(old)
            else:selected.append(image)
        return torch.cat(selected)

def update(g,f,da,db,go,do,a,b,pool_a,pool_b,cycle_weight=10.,identity_ratio=.5):
    freeze(da,True);freeze(db,True);go.zero_grad(set_to_none=True)
    fake_b=g(a);fake_a=f(b)
    rec_a=f(fake_b);rec_b=g(fake_a)
    adv_b=(db(fake_b)-1).square().mean();adv_a=(da(fake_a)-1).square().mean()
    cyc_a=(rec_a-a).abs().mean();cyc_b=(rec_b-b).abs().mean()
    identity_b=(g(b)-b).abs().mean();identity_a=(f(a)-a).abs().mean()
    total=adv_a+adv_b+cycle_weight*(cyc_a+cyc_b)+cycle_weight*identity_ratio*(identity_a+identity_b)
    total.backward();g_grad=float(torch.sqrt(sum(p.grad.square().sum() for p in g.parameters() if p.grad is not None)))
    f_grad=float(torch.sqrt(sum(p.grad.square().sum() for p in f.parameters() if p.grad is not None)))
    go.step()
    freeze(da,False);freeze(db,False);do.zero_grad(set_to_none=True)
    cached_a=pool_a.query(fake_a);cached_b=pool_b.query(fake_b)
    dla=.5*((da(a)-1).square().mean()+da(cached_a).square().mean())
    dlb=.5*((db(b)-1).square().mean()+db(cached_b).square().mean())
    (dla+dlb).backward();do.step()
    vals={"g_total":total,"g_adv_a":adv_a,"g_adv_b":adv_b,"cycle_a":cyc_a,"cycle_b":cyc_b,
          "identity_a":identity_a,"identity_b":identity_b,"d_a":dla,"d_b":dlb}
    result={k:float(v.detach()) for k,v in vals.items()}
    result.update({"g_gradient_norm":g_grad,"f_gradient_norm":f_grad,"patch_shape":list(db(fake_b.detach()).shape)})
    return result

def load_image(path,size,rng=None):
    image=Image.open(path).convert("RGB")
    if rng is None:image=ImageOps.fit(image,(size,size),method=Image.Resampling.BICUBIC)
    else:
        image=ImageOps.fit(image,(size+14,size+14),method=Image.Resampling.BICUBIC)
        x,y=rng.randrange(15),rng.randrange(15);image=image.crop((x,y,x+size,y+size))
        if rng.random()<.5:image=ImageOps.mirror(image)
    arr=np.asarray(image,dtype=np.float32).transpose(2,0,1)/127.5-1
    return torch.from_numpy(arr.copy())[None]

def run_smoke(out=None):
    torch.set_num_threads(2);torch.manual_seed(20171231)
    g,f=Translator(8,1),Translator(8,1);da,db=PatchDiscriminator(8),PatchDiscriminator(8)
    go=torch.optim.Adam(itertools.chain(g.parameters(),f.parameters()),lr=.0002,betas=(.5,.999))
    do=torch.optim.Adam(itertools.chain(da.parameters(),db.parameters()),lr=.0002,betas=(.5,.999))
    # Synthetic gradients and shapes, reproducible without the full image datasets.
    a=torch.linspace(-1,1,3*64*64).reshape(1,3,64,64)
    b=torch.flip(a,[2])
    before=g.net[1].weight.detach().clone()
    result=update(g,f,da,db,go,do,a,b,ImagePool(50,1),ImagePool(50,2))
    result.update({"mode":"synthetic one-batch backward and optimizer calculation",
      "input_shape":[1,3,64,64],"base":8,"residual_blocks":1,"lambda_cycle":10,"identity_ratio":.5,
      "generator_first_weight_change_norm":float((g.net[1].weight.detach()-before).norm()),
      "g_parameters":sum(p.numel() for p in g.parameters()),"d_parameters":sum(p.numel() for p in da.parameters())})
    out=Path(out) if out else ROOT/"outputs/bonus-mechanics.json";out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

def train(anime,real,out,epochs=200,size=128,base=32,blocks=6,device="cpu",max_steps=None):
    torch.set_num_threads(2);torch.manual_seed(20171231);rng=random.Random(20171231)
    aa=sorted(p for p in Path(anime).rglob("*") if p.suffix.lower() in {".jpg",".png",".jpeg"})
    bb=sorted(p for p in Path(real).rglob("*") if p.suffix.lower() in {".jpg",".png",".jpeg"})
    if not aa or not bb:raise ValueError("Put anime images in trainA and realistic face images in trainB")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    g,f=Translator(base,blocks).to(device),Translator(base,blocks).to(device)
    da,db=PatchDiscriminator(base).to(device),PatchDiscriminator(base).to(device)
    go=torch.optim.Adam(itertools.chain(g.parameters(),f.parameters()),lr=.0002,betas=(.5,.999))
    do=torch.optim.Adam(itertools.chain(da.parameters(),db.parameters()),lr=.0002,betas=(.5,.999))
    pools=ImagePool(50,1),ImagePool(50,2);history=[];step=0;start=time.perf_counter()
    for epoch in range(epochs):
        lr=.0002 if epoch<epochs//2 else .0002*(epochs-epoch)/max(1,epochs-epochs//2)
        for opt in [go,do]:
            for group in opt.param_groups:group["lr"]=lr
        for _ in range(max(len(aa),len(bb))):
            a=load_image(rng.choice(aa),size,rng).to(device);b=load_image(rng.choice(bb),size,rng).to(device)
            result=update(g,f,da,db,go,do,a,b,*pools);step+=1
            if step==1 or step%100==0:
                history.append({"step":step,"epoch":epoch+1,"lr":lr,**result})
                print(json.dumps(history[-1]),flush=True)
            if max_steps and step>=max_steps:break
        torch.save({"g_anime_to_real":g.state_dict(),"f_real_to_anime":f.state_dict(),"base":base,
          "blocks":blocks,"size":size,"steps":step,"epoch":epoch+1},out/"cycle.pt")
        (out/"history.json").write_text(json.dumps({"anime_images":len(aa),"real_images":len(bb),
          "elapsed_seconds":time.perf_counter()-start,"history":history},indent=2),encoding="utf-8")
        if max_steps and step>=max_steps:break
    return history

def translate(checkpoint,input_image,output):
    torch.set_num_threads(2);state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    g=Translator(state["base"],state["blocks"]);g.load_state_dict(state["g_anime_to_real"]);g.eval()
    with torch.no_grad():image=g(load_image(input_image,state["size"]))[0]
    arr=((image.clamp(-1,1)+1)*127.5).round().byte().permute(1,2,0).numpy()
    Image.fromarray(arr).save(output)

if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("smoke")
    t=sub.add_parser("train");t.add_argument("--anime",required=True);t.add_argument("--real",required=True)
    t.add_argument("--out",default=str(ROOT/"bonus"));t.add_argument("--epochs",type=int,default=200)
    t.add_argument("--size",type=int,default=128);t.add_argument("--base",type=int,default=32)
    t.add_argument("--blocks",type=int,default=6);t.add_argument("--device",default="cpu");t.add_argument("--max-steps",type=int)
    q=sub.add_parser("translate");q.add_argument("checkpoint");q.add_argument("input_image");q.add_argument("output")
    a=vars(p.parse_args());mode=a.pop("mode")
    if mode=="smoke":print(json.dumps(run_smoke(),indent=2))
    elif mode=="train":train(**a)
    else:translate(**a)
