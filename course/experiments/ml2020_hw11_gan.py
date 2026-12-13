"""2020 HW11 GAN: source architecture, controlled training and reproducible figures."""
from __future__ import annotations
import argparse,copy,json,math,random,time,platform
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/ml2020-hw11-gan"
FIG=ROOT/"assets/experiments/ml2020-hw11-gan"

import torch.nn as nn
import torch.nn.functional as F

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        m.weight.data.normal_(0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)

class Generator(nn.Module):
    """
    input (N, in_dim)
    output (N, 3, 64, 64)
    """
    def __init__(self, in_dim, dim=64):
        super(Generator, self).__init__()
        def dconv_bn_relu(in_dim, out_dim):
            return nn.Sequential(
                nn.ConvTranspose2d(in_dim, out_dim, 5, 2,
                                   padding=2, output_padding=1, bias=False),
                nn.BatchNorm2d(out_dim),
                nn.ReLU())
        self.l1 = nn.Sequential(
            nn.Linear(in_dim, dim * 8 * 4 * 4, bias=False),
            nn.BatchNorm1d(dim * 8 * 4 * 4),
            nn.ReLU())
        self.l2_5 = nn.Sequential(
            dconv_bn_relu(dim * 8, dim * 4),
            dconv_bn_relu(dim * 4, dim * 2),
            dconv_bn_relu(dim * 2, dim),
            nn.ConvTranspose2d(dim, 3, 5, 2, padding=2, output_padding=1),
            nn.Tanh())
        self.apply(weights_init)
    def forward(self, x):
        y = self.l1(x)
        y = y.view(y.size(0), -1, 4, 4)
        y = self.l2_5(y)
        return y

class Discriminator(nn.Module):
    """
    input (N, 3, 64, 64)
    output (N, )
    """
    def __init__(self, in_dim, dim=64):
        super(Discriminator, self).__init__()
        def conv_bn_lrelu(in_dim, out_dim):
            return nn.Sequential(
                nn.Conv2d(in_dim, out_dim, 5, 2, 2),
                nn.BatchNorm2d(out_dim),
                nn.LeakyReLU(0.2))
        self.ls = nn.Sequential(
            nn.Conv2d(in_dim, dim, 5, 2, 2), nn.LeakyReLU(0.2),
            conv_bn_lrelu(dim, dim * 2),
            conv_bn_lrelu(dim * 2, dim * 4),
            conv_bn_lrelu(dim * 4, dim * 8),
            nn.Conv2d(dim * 8, 1, 4),
            nn.Sigmoid())
        self.apply(weights_init)        
    def forward(self, x):
        y = self.ls(x)
        y = y.view(-1)
        return y


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

def save_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def load_faces(face_dir, limit=None):
    paths=sorted(Path(face_dir).glob("*.jpg"))
    if limit: paths=paths[:limit]
    images=[np.asarray(Image.open(p).convert("RGB").resize((64,64),Image.Resampling.BILINEAR),dtype=np.float32)/127.5-1 for p in paths]
    return torch.from_numpy(np.stack(images)).permute(0,3,1,2).contiguous(),paths

def grid(images, path, cols=4, tile=128):
    data=images.detach().cpu().clamp(-1,1)
    data=((data+1)*127.5).round().to(torch.uint8).permute(0,2,3,1).numpy()
    rows=math.ceil(len(data)/cols); gap=4
    canvas=Image.new("RGB",(cols*tile+(cols+1)*gap,rows*tile+(rows+1)*gap),"white")
    for i,a in enumerate(data):
        im=Image.fromarray(a).resize((tile,tile),Image.Resampling.NEAREST)
        canvas.paste(im,(gap+(i%cols)*(tile+gap),gap+(i//cols)*(tile+gap)))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);canvas.save(path)
    return canvas

@torch.no_grad()
def generate(model,z):
    was=model.training;model.eval()
    result=model(z)
    model.train(was)
    return result

def make_models(width=16):
    g=Generator(100,width)
    d=Discriminator(3,width)
    d.ls[-1]=nn.Identity()  # BCEWithLogitsLoss or least-squares: both consume raw scores.
    return g,d

def loss_d(real,fake,mode):
    if mode=="bce":
        return .5*(F.binary_cross_entropy_with_logits(real,torch.ones_like(real))+
                   F.binary_cross_entropy_with_logits(fake,torch.zeros_like(fake)))
    if mode=="lsgan": return .5*((real-1).square().mean()+fake.square().mean())
    raise ValueError(mode)

def loss_g(fake,mode):
    if mode=="bce": return F.binary_cross_entropy_with_logits(fake,torch.ones_like(fake))
    if mode=="lsgan": return (fake-1).square().mean()
    raise ValueError(mode)

def update(g,d,opt_g,opt_d,real,z_d,z_g,mode):
    # G stays in train mode: its BatchNorm buffers update on both forward passes.
    with torch.no_grad(): fake=g(z_d)
    opt_d.zero_grad(set_to_none=True)
    ld=loss_d(d(real),d(fake),mode)
    ld.backward();opt_d.step()
    # D is part of the differentiable path; only its parameter gradients are disabled.
    for p in d.parameters():p.requires_grad_(False)
    opt_g.zero_grad(set_to_none=True)
    lg=loss_g(d(g(z_g)),mode)
    lg.backward();opt_g.step()
    for p in d.parameters():p.requires_grad_(True)
    return float(ld.detach()),float(lg.detach())

def diversity(images):
    x=(images.detach().cpu().flatten(1)+1)/2
    pairs=torch.pdist(x,p=2).square()/x.shape[1]
    return {"mean_pairwise_pixel_mse":float(pairs.mean()),
            "min_pairwise_pixel_mse":float(pairs.min()),
            "mean_pixel_std":float(x.std(dim=0).mean())}

def source_probe():
    seed_all(2020);g=Generator(100,64).eval();d=Discriminator(3,64).eval()
    shapes=[]
    hooks=[]
    for name,layer in g.named_modules():
        if isinstance(layer,(nn.Linear,nn.ConvTranspose2d)):
            hooks.append(layer.register_forward_hook(lambda m,a,b,n=name:shapes.append({"layer":n,"input":list(a[0].shape),"output":list(b.shape)})))
    with torch.no_grad():fake=g(torch.randn(2,100));pred=d(fake)
    for h in hooks:h.remove()
    sg,sd=make_models(32)
    result={"full_g_parameters":sum(p.numel() for p in g.parameters()),
            "full_d_parameters":sum(p.numel() for p in d.parameters()),
            "full_output":list(fake.shape),"full_d_output":list(pred.shape),
            "generator_shapes":shapes,
            "demo_width":32,"demo_g_parameters":sum(p.numel() for p in sg.parameters()),
            "demo_d_parameters":sum(p.numel() for p in sd.parameters()),
            "original_batch":64,"original_images_preserved_readme":71314,
            "batches_per_original_epoch":math.ceil(71314/64),"last_original_batch":71314%64}
    assert result["full_g_parameters"]==5142083
    assert result["full_d_parameters"]==4316545
    logits=torch.tensor([-3.,0.,2.],requires_grad=True);targets=torch.tensor([0.,1.,1.])
    bce=F.binary_cross_entropy(torch.sigmoid(logits),targets)
    stable=F.binary_cross_entropy_with_logits(logits,targets)
    assert torch.allclose(bce,stable,atol=1e-7)
    result["bce_equivalence"]={"sigmoid_bce":float(bce.detach()),"with_logits":float(stable.detach())}
    score=torch.tensor([-2.,0.,2.],requires_grad=True)
    ns=F.softplus(-score)
    nsgrad=torch.autograd.grad(ns.sum(),score)[0]
    mm=-F.softplus(score)
    mmgrad=torch.autograd.grad(mm.sum(),score)[0]
    result["generator_objectives"]={"logits":score.tolist(),"non_saturating_loss":ns.tolist(),
          "non_saturating_gradient":nsgrad.tolist(),"minimax_loss":mm.tolist(),"minimax_gradient":mmgrad.tolist()}
    r=torch.tensor([.8,.6]);f=torch.tensor([.2,.4])
    result["scalar_examples"]={"bce_d":float(.5*(F.binary_cross_entropy(r,torch.ones_like(r))+F.binary_cross_entropy(f,torch.zeros_like(f)))),
          "bce_g":float(F.binary_cross_entropy(f,torch.ones_like(f))),
          "lsgan_d":float(.5*((r-1).square().mean()+f.square().mean())),
          "lsgan_g":float((f-1).square().mean()),
          "wgan_d":float(f.mean()-r.mean()),"wgan_g":float(-f.mean())}
    w=torch.tensor([3.,4.],requires_grad=True)
    interp=torch.tensor([[1.,2.],[2.,3.]],requires_grad=True)
    output=interp@w
    grad=torch.autograd.grad(output,interp,torch.ones_like(output),create_graph=True)[0]
    penalty=(grad.norm(2,dim=1)-1).square().mean()
    penalty_grad=torch.autograd.grad(10*penalty,w)[0]
    result["gradient_penalty"]={"input_gradient":grad.tolist(),"norms":grad.norm(2,dim=1).tolist(),
          "penalty":float(penalty.detach()),"lambda10_penalty":float(10*penalty.detach()),"weight_gradient":penalty_grad.tolist()}
    assert penalty.item()==16 and torch.equal(penalty_grad,torch.tensor([48.,64.]))
    from torch.nn.utils.parametrizations import spectral_norm
    layer=nn.Linear(2,1,bias=False)
    with torch.no_grad():layer.weight.copy_(torch.tensor([[3.,4.]]))
    layer=spectral_norm(layer)
    result["spectral_normalization"]={"original_weight":[3.,4.],"normalized_weight":layer.weight.detach().tolist(),"largest_singular_value":float(torch.linalg.matrix_norm(layer.weight.detach(),ord=2))}
    save_json(OUT/"source-and-math.json",result)
    return result

def train_pair(face_dir,steps=2048,width=32,batch=16,device="cpu",modes=("bce","lsgan")):
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    images,paths=load_faces(face_dir)
    grid(images[:16],FIG/"training-faces.webp")
    z_fixed=torch.randn(16,100,generator=torch.Generator().manual_seed(12345)).to(device)
    np.save(OUT/"fixed-z.npy",z_fixed.cpu().numpy())
    results={}
    snapshot_steps=sorted(set([0,steps//4,steps//2,steps]))
    for mode in modes:
        seed_all(2020);g,d=make_models(width);g.to(device);d.to(device);g.train();d.train()
        og=torch.optim.Adam(g.parameters(),lr=1e-4,betas=(.5,.999))
        od=torch.optim.Adam(d.parameters(),lr=1e-4,betas=(.5,.999))
        generator=torch.Generator().manual_seed(777)
        history=[];snapshots=[];started=time.perf_counter()
        initial=generate(g,z_fixed);grid(initial,FIG/f"{mode}-step-0000.webp")
        snapshots.append({"step":0,**diversity(initial)})
        for step in range(1,steps+1):
            indices=torch.randint(len(images),(batch,),generator=generator)
            real=images[indices].to(device)
            zd=torch.randn(batch,100,generator=generator).to(device)
            zg=torch.randn(batch,100,generator=generator).to(device)
            ld,lg=update(g,d,og,od,real,zd,zg,mode)
            history.append({"step":step,"d":ld,"g":lg})
            if step in snapshot_steps:
                samples=generate(g,z_fixed)
                grid(samples,FIG/f"{mode}-step-{step:04d}.webp")
                snapshots.append({"step":step,**diversity(samples)})
                print(json.dumps({"mode":mode,"step":step,"d_loss":ld,"g_loss":lg,"seconds":round(time.perf_counter()-started,2)}),flush=True)
        cfg={"mode":mode,"width":width,"z_dim":100,"batch_size":batch,"steps":steps,
             "optimizer":"Adam","learning_rate":1e-4,"betas":[.5,.999],"seed":2020,
             "sample_rng_seed":777,"fixed_z_seed":12345,"image_count":len(paths),
             "data_source":"2022 official HW6 Crypko archive; existing 384-image teaching sample",
             "sampling":"uniform with replacement; one D and one G update per step",
             "device":device,"threads":torch.get_num_threads()}
        ckpt={"config":cfg,"generator":g.state_dict(),"discriminator":d.state_dict(),
              "optimizer_g":og.state_dict(),"optimizer_d":od.state_dict(),"fixed_z":z_fixed.cpu()}
        torch.save(ckpt,OUT/f"{mode}.pt")
        newg=Generator(100,width).to(device)
        loaded=torch.load(OUT/f"{mode}.pt",map_location=device,weights_only=True)
        newg.load_state_dict(loaded["generator"])
        expected=generate(g,z_fixed)
        restored=generate(newg,loaded["fixed_z"].to(device))
        exact=torch.equal(expected,restored)
        assert exact
        grid(restored,OUT/f"{mode}-report.png")
        repeated=generate(newg,loaded["fixed_z"][:1].repeat(16,1).to(device))
        grid(repeated,FIG/f"{mode}-repeated-input.webp")
        result={"config":cfg,"seconds":round(time.perf_counter()-started,3),"history":history,
                "snapshots":snapshots,"checkpoint_pixel_tensor_equal":exact,
                "repeated_input_diversity":diversity(repeated)}
        save_json(OUT/f"{mode}-run.json",result);results[mode]=result
    fig,axes=plt.subplots(1,len(modes),figsize=(6*len(modes),4.3),constrained_layout=True)
    axes=np.atleast_1d(axes)
    for ax,mode in zip(axes,modes):
        h=results[mode]["history"]
        ax.plot([x["step"] for x in h],[x["d"] for x in h],label="D loss",alpha=.85)
        ax.plot([x["step"] for x in h],[x["g"] for x in h],label="G loss",alpha=.85)
        ax.set(title=mode.upper(),xlabel="One D update + one G update",ylabel="Loss");ax.legend()
    fig.savefig(FIG/"training-losses.webp",dpi=150);plt.close(fig)
    summary={k:{q:v for q,v in x.items() if q!="history"} for k,x in results.items()}
    summary["versions"]={"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__}
    save_json(OUT/"training-summary.json",summary)
    return summary

def infer(checkpoint,out_image,z_file=None):
    ckpt=torch.load(checkpoint,map_location="cpu",weights_only=True)
    g=Generator(100,ckpt["config"]["width"])
    g.load_state_dict(ckpt["generator"])
    z=torch.from_numpy(np.load(z_file)).float() if z_file else ckpt["fixed_z"]
    samples=generate(g,z)
    grid(samples,out_image)
    return samples

def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("probe");p.add_argument("--threads",type=int,default=4)
    p=sub.add_parser("train");p.add_argument("--faces",default=str(ROOT/"datasets/gan-workshop/faces"));p.add_argument("--steps",type=int,default=2048);p.add_argument("--width",type=int,default=32);p.add_argument("--batch",type=int,default=16);p.add_argument("--device",default="cpu");p.add_argument("--threads",type=int,default=4);p.add_argument("--mode",choices=["both","bce","lsgan"],default="both");p.add_argument("--checkpoint")
    p=sub.add_parser("infer");p.add_argument("checkpoint");p.add_argument("out_image");p.add_argument("--z-file")
    args=parser.parse_args();torch.set_num_threads(getattr(args,"threads",4))
    if args.command=="probe":print(json.dumps(source_probe(),ensure_ascii=False,indent=2))
    elif args.command=="train":
        modes=("bce","lsgan") if args.mode=="both" else (args.mode,)
        train_pair(args.faces,args.steps,args.width,args.batch,args.device,modes)
        if args.checkpoint:
            if len(modes)!=1:parser.error("--checkpoint requires --mode bce or lsgan")
            saved=torch.load(OUT/f"{modes[0]}.pt",map_location="cpu",weights_only=True)
            slim={k:saved[k] for k in ["config","generator","fixed_z"]}
            target=Path(args.checkpoint);target.parent.mkdir(parents=True,exist_ok=True)
            torch.save(slim,target)
    elif args.command=="infer":infer(args.checkpoint,args.out_image,args.z_file)
if __name__=="__main__":main()
