"""Train small continuous-token causal models on real sklearn digits, CPU only.
The frozen VQ encoder supplies its PRE-quantization features. Both models use
the same initial backbone, split, class condition and train-only normalization.
The point head regresses a final vector. The flow head regresses r - epsilon
given ((1-t)*epsilon+t*r, t, context), with t uniform on [0,1].
"""
from pathlib import Path
import argparse, copy, importlib.util, json, platform, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_digits

ROOT=Path(__file__).resolve().parents[1]
L,D,WIDTH=16,8,64
DEFAULT_OUT=ROOT/"experiments/output/morning-continuous2026"

def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")

def load_codec():
    path=ROOT/"experiments/morning-visualtokens2026.py"
    spec=importlib.util.spec_from_file_location("continuous_codec_source",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    codec=module.SmallVQ()
    checkpoint=torch.load(ROOT/"experiments/output/morning-visualtokens2026/model.pt",
                          map_location="cpu",weights_only=False)
    codec.load_state_dict(checkpoint["state_dict"])
    codec.eval().requires_grad_(False)
    return codec

class Block(nn.Module):
    def __init__(self,width=WIDTH,heads=4):
        super().__init__()
        self.heads=heads
        self.norm1=nn.LayerNorm(width);self.qkv=nn.Linear(width,3*width)
        self.proj=nn.Linear(width,width);self.norm2=nn.LayerNorm(width)
        self.mlp=nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width))
    def forward(self,x,past=None,use_cache=False):
        b,length,width=x.shape
        q,k,v=self.qkv(self.norm1(x)).reshape(b,length,3,self.heads,width//self.heads).permute(2,0,3,1,4).unbind(0)
        if past is not None:
            k=torch.cat((past[0],k),2);v=torch.cat((past[1],v),2)
        # The cached path has one new query, and all stored keys are visible.
        y=F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=past is None)
        x=x+self.proj(y.transpose(1,2).reshape(b,length,width))
        x=x+self.mlp(self.norm2(x))
        return x,(k,v) if use_cache else None

class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(D,WIDTH)
        self.bos=nn.Parameter(torch.randn(1,1,WIDTH)*.02)
        self.position=nn.Parameter(torch.randn(L,WIDTH)*.02)
        self.condition=nn.Embedding(10,WIDTH)
        self.blocks=nn.ModuleList([Block(),Block()])
        self.norm=nn.LayerNorm(WIDTH)
    def forward(self,prefix,labels,cache=None,use_cache=False):
        x=self.input(prefix)
        if cache is None:
            x=torch.cat((self.bos.expand(len(prefix),-1,-1),x),1);offset=0
        else:
            offset=cache[0][0].shape[2]
        x=x+self.position[offset:offset+x.shape[1]]+self.condition(labels)[:,None]
        new_cache=[]
        for i,block in enumerate(self.blocks):
            x,kv=block(x,None if cache is None else cache[i],use_cache)
            new_cache.append(kv)
        return self.norm(x),new_cache if use_cache else None

class ContinuousModel(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.backbone=Backbone()
        input_width=WIDTH if kind=="point" else WIDTH+D+1
        self.head=nn.Sequential(nn.Linear(input_width,128),nn.SiLU(),
                                nn.Linear(128,128),nn.SiLU(),nn.Linear(128,D))
    def contexts(self,target,labels):
        return self.backbone(target[:,:-1],labels)[0]
    def velocity(self,x,t,h):
        return self.head(torch.cat((x,t,h),-1))
    def loss(self,target,labels,noise=None,t=None):
        h=self.contexts(target,labels)
        if self.kind=="point":
            prediction=self.head(h);truth=target
        else:
            xt=(1-t)*noise+t*target
            prediction=self.velocity(xt,t,h);truth=target-noise
        return F.mse_loss(prediction,truth)

@torch.no_grad()
def evaluate(model,target,labels,noise=None,t=None):
    model.eval()
    h=model.contexts(target,labels)
    if model.kind=="point":
        return float(F.mse_loss(model.head(h),target))
    losses=[F.mse_loss(model.velocity((1-t[j])*noise[j]+t[j]*target,t[j],h),target-noise[j])
            for j in range(noise.shape[0])]
    return float(torch.stack(losses).mean())

def fixed_flow_draws(n,seed,repeats=4):
    rng=torch.Generator().manual_seed(seed)
    return (torch.randn(repeats,n,L,D,generator=rng),
            torch.rand(repeats,n,L,1,generator=rng))

def train(kind,target,labels,val_target,val_labels,val_noise,val_t,out,epochs):
    torch.manual_seed(2026)
    model=ContinuousModel(kind)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    loader=DataLoader(TensorDataset(target,labels),batch_size=64,shuffle=True,
                      generator=torch.Generator().manual_seed(2026))
    rng=torch.Generator().manual_seed(3026)
    best=evaluate(model,val_target,val_labels,val_noise,val_t)
    best_state=copy.deepcopy(model.state_dict());best_epoch=0
    history=[{"epoch":0,"validation_mse":best}]
    started=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train();total=0.;count=0
        for z,y in loader:
            noise=torch.randn(z.shape,generator=rng) if kind=="flow" else None
            t=torch.rand(len(z),L,1,generator=rng) if kind=="flow" else None
            optimizer.zero_grad();loss=model.loss(z,y,noise,t)
            loss.backward();optimizer.step()
            total+=float(loss.detach())*z.numel();count+=z.numel()
        current=evaluate(model,val_target,val_labels,val_noise,val_t)
        history.append({"epoch":epoch,"train_mse_during_updates":total/count,"validation_mse":current})
        if current<best:
            best=current;best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
        if epoch in {1,20,40,epochs}:print(json.dumps({"kind":kind,**history[-1]}),flush=True)
    elapsed=time.perf_counter()-started
    model.load_state_dict(best_state);model.eval()
    selection={"kind":kind,"objective":"normalized endpoint MSE" if kind=="point" else "normalized velocity MSE",
               "selected_epoch":best_epoch,"validation_mse":best,"elapsed_training_seconds":elapsed,
               "backbone_parameters":sum(p.numel()for p in model.backbone.parameters()),
               "head_parameters":sum(p.numel()for p in model.head.parameters()),
               "parameters":sum(p.numel()for p in model.parameters())}
    save(out/f"{kind}-history.json",history);save(out/f"{kind}-selection.json",selection)
    torch.save({"state_dict":best_state,"kind":kind},out/f"{kind}-model.pt")
    return model,selection

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--epochs",type=int,default=80)
    parser.add_argument("--output",type=Path,default=DEFAULT_OUT)
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(2026)
    digits=load_digits();images=torch.tensor(digits.images/16,dtype=torch.float32)[:,None]
    labels=torch.tensor(digits.target,dtype=torch.long)
    split=json.loads((ROOT/"experiments/output/morning-visualtokens2026/split.json").read_text(encoding="utf-8"))
    codec=load_codec()
    with torch.no_grad():
        quantized_reconstruction,ze,zq,ids,distances=codec(images)
        continuous_reconstruction=codec.decoder(ze)
    raw=ze.permute(0,2,3,1).reshape(len(images),L,D)
    train_index=split["train"];val_index=split["validation"];test_index=split["test"]
    mean=raw[train_index].mean((0,1));std=raw[train_index].std((0,1),unbiased=False)
    normalized=(raw-mean)/std
    val_noise,val_t=fixed_flow_draws(len(val_index),4026)
    test_noise,test_t=fixed_flow_draws(len(test_index),5026)
    normalization={"fit_split":"train only","examples":len(train_index),"positions_per_example":L,
                   "axes":"one mean and population std per channel, over training images and positions",
                   "mean":mean.tolist(),"std":std.tolist(),
                   "normalized_train_mean":normalized[train_index].mean((0,1)).tolist(),
                   "normalized_train_std":normalized[train_index].std((0,1),unbiased=False).tolist()}
    config={"codec":"experiments/output/morning-visualtokens2026/model.pt",
            "target":"encoder pre-quantization ze, frozen VQ-trained codec",
            "seed":2026,"epochs":args.epochs,"batch_size":64,"width":WIDTH,"heads":4,"layers":2,
            "token_dimension":D,"sequence_length":L,"condition":"digit class 0–9",
            "head":"point: 64→128→128→8; flow: (8+1+64)→128→128→8; SiLU",
            "time_distribution":"Uniform(0,1), independent per token",
            "optimizer":"AdamW","learning_rate":.002,"weight_decay":.01,
            "selection":"Each model minimizes its own fixed validation objective; both selections precede test.",
            "flow_validation_noise_repeats":4,"threads":2,
            "versions":{"python":platform.python_version(),"torch":str(torch.__version__),"numpy":np.__version__}}
    save(out/"config.json",config);save(out/"split.json",split);save(out/"normalization.json",normalization)
    np.savez(out/"features.npz",raw=raw.numpy(),normalized=normalized.numpy(),images=images.numpy(),
             labels=labels.numpy(),quantized=zq.permute(0,2,3,1).reshape(len(images),L,D).numpy(),
             reconstruction_ze=continuous_reconstruction.numpy(),reconstruction_zq=quantized_reconstruction.numpy())
    np.savez(out/"fixed-flow-draws.npz",validation_noise=val_noise.numpy(),validation_t=val_t.numpy(),
             test_noise=test_noise.numpy(),test_t=test_t.numpy())
    models={};selections={}
    for kind in ["point","flow"]:
        models[kind],selections[kind]=train(kind,normalized[train_index],labels[train_index],
                                          normalized[val_index],labels[val_index],val_noise,val_t,out,args.epochs)
    tests={kind:evaluate(model,normalized[test_index],labels[test_index],test_noise,test_t)
           for kind,model in models.items()}
    baseline={}
    for name,reconstruction in [("ze",continuous_reconstruction),("zq",quantized_reconstruction)]:
        baseline[name]={"test_pixel_mse":float(F.mse_loss(reconstruction[test_index],images[test_index])),
                        "dataset_index_1615_pixel_mse":float(F.mse_loss(reconstruction[1615],images[1615]))}
    results={"config":config,"normalization":normalization,"selection":selections,
             "test_objective_mse":tests,"same_decoder_reconstruction":baseline}
    save(out/"training-results.json",results)
    print(json.dumps({"selection":selections,"test_objective_mse":tests,"same_decoder_reconstruction":baseline}),flush=True)

if __name__=="__main__":
    main()
