"""Small MNIST capsule experiment accompanying the 2017 lecture."""
from pathlib import Path
import argparse,copy,json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
SEEDS=[20171116,20171117,20171118]

def squash(s):
    r2=(s*s).sum(-1,keepdim=True)
    return s*(r2/(1+r2))/torch.sqrt(r2.clamp_min(1e-20))

def route(votes,iterations=3,static_logits=None,detach_intermediate=False,trace=False):
    b=votes.new_zeros(votes.shape[:-1]) if static_logits is None else static_logits.unsqueeze(0).expand(votes.shape[0],-1,-1)
    history=[]
    for step in range(iterations):
        c=b.softmax(dim=-1)
        u=votes.detach() if detach_intermediate and step<iterations-1 else votes
        s=(c.unsqueeze(-1)*u).sum(dim=1)
        v=squash(s)
        if trace:history.append({"b":b,"c":c,"s":s,"v":v})
        if step<iterations-1:b=b+(u*v.unsqueeze(1)).sum(-1)
    return (v,history) if trace else v

class MiniCaps(nn.Module):
    def __init__(self,mode="dynamic"):
        super().__init__();self.mode=mode
        self.conv1=nn.Conv2d(1,32,3)
        self.primary=nn.Conv2d(32,32,3,stride=2)
        self.W=nn.Parameter(torch.randn(288,10,8,4)*0.1)
        if mode=="static":self.routing_logits=nn.Parameter(torch.zeros(288,10))
        self.decoder=nn.Sequential(nn.Linear(80,128),nn.ReLU(),nn.Linear(128,256),nn.Sigmoid())
    def encode(self,x,trace=False):
        h=F.relu(self.conv1(x))
        # Each spatial location has 8 capsule types, each with 4 coordinates.
        p=self.primary(h).permute(0,2,3,1).reshape(len(x),288,4)
        u=squash(p)
        votes=torch.einsum("bid,ijod->bijo",u,self.W)
        return route(votes,3 if self.mode=="dynamic" else 1,
                     getattr(self,"routing_logits",None),trace=trace)
    def decode(self,v,y):
        mask=F.one_hot(y,10).to(v.dtype)
        return self.decoder((v*mask.unsqueeze(-1)).flatten(1)).reshape(-1,1,16,16)
    def forward(self,x,y=None):
        v=self.encode(x);lengths=torch.linalg.vector_norm(v,dim=-1)
        if y is None:y=lengths.argmax(-1)
        return lengths,self.decode(v,y),v

def loss_parts(lengths,recon,x,y):
    target=F.one_hot(y,10).to(lengths.dtype)
    margin=(target*F.relu(0.9-lengths).square()+0.5*(1-target)*F.relu(lengths-0.1).square()).sum(1)
    sse=(recon-x).flatten(1).square().sum(1)
    return margin,sse

def load_data(path=None):
    path=Path(path or ROOT/"data/mnist-10k.npz")
    with np.load(path) as d:
        xt=torch.from_numpy(d["x_train"].copy()).float().unsqueeze(1)/255
        xe=torch.from_numpy(d["x_test"].copy()).float().unsqueeze(1)/255
        yt=torch.from_numpy(d["y_train"].astype(np.int64))
        ye=torch.from_numpy(d["y_test"].astype(np.int64))
    xt=F.interpolate(xt,size=(16,16),mode="bilinear",align_corners=False)
    xe=F.interpolate(xe,size=(16,16),mode="bilinear",align_corners=False)
    split=np.random.default_rng(20171026).permutation(len(xt))
    return xt[split[:8000]],yt[split[:8000]],xt[split[8000:]],yt[split[8000:]],xe,ye,split

@torch.no_grad()
def evaluate(model,x,y,batch=128,save_arrays=False):
    model.eval();correct=0;margin_total=0.;sse_total=0.;preds=[];lens=[]
    for start in range(0,len(x),batch):
        xx,yy=x[start:start+batch],y[start:start+batch]
        length,recon,_=model(xx,yy)
        margin,sse=loss_parts(length,recon,xx,yy)
        pred=length.argmax(1)
        correct+=int((pred==yy).sum());margin_total+=float(margin.sum());sse_total+=float(sse.sum())
        if save_arrays:preds.append(pred.numpy());lens.append(length.numpy())
    result={"n":len(x),"correct":correct,"accuracy":correct/len(x),"margin":margin_total/len(x),"reconstruction_sse_true_mask":sse_total/len(x)}
    return (result,np.concatenate(preds),np.concatenate(lens)) if save_arrays else result

def train_all(data_path=None,epochs=20,threads=2):
    torch.set_num_threads(threads)
    data=load_data(data_path);x,y,xd,yd,xt,yt,split=data
    out=ROOT/"results";out.mkdir(parents=True,exist_ok=True)
    weights=ROOT/"weights";weights.mkdir(exist_ok=True)
    np.savez_compressed(out/"split.npz",indices=split)
    config={"seeds":SEEDS,"split_seed":20171026,"train_n":len(x),"dev_n":len(xd),"test_n":len(xt),
            "epochs":epochs,"batch_size":128,"updates_per_epoch":63,"optimizer":"Adam","learning_rate":0.001,
            "reconstruction_coefficient":0.0005,"image_resize":"28x28 to16x16, bilinear align_corners=False","augmentation":False,
            "routing_gradient":"full unroll; no detach","modes":["uniform","static","dynamic"],
            "checkpoint_selection":"fixed final epoch; no test-based selection","torch":torch.__version__}
    (out/"config.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
    completed=[]
    for seed in SEEDS:
        modes=[("uniform",True),("static",True),("dynamic",True)]
        if seed==SEEDS[0]:modes.append(("dynamic",False))
        initial_reference=None
        for mode,reconstruction in modes:
            torch.manual_seed(seed);model=MiniCaps(mode)
            shared={k:v.detach().clone() for k,v in model.state_dict().items() if k!="routing_logits"}
            if initial_reference is None:initial_reference=shared
            else:assert all(torch.equal(v,initial_reference[k]) for k,v in shared.items())
            tag=f"{mode}-seed{seed}"+("" if reconstruction else "-no-reconstruction")
            t0=time.perf_counter();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
            generator=torch.Generator().manual_seed(seed+1000);history=[]
            initial=evaluate(model,xd,yd)
            for epoch in range(epochs):
                model.train();order=torch.randperm(len(x),generator=generator)
                total=0.;correct=0;mg=0.;ss=0.
                for start in range(0,len(x),128):
                    idx=order[start:start+128];xx,yy=x[idx],y[idx]
                    optimizer.zero_grad();length,recon,_=model(xx,yy)
                    margin,sse=loss_parts(length,recon,xx,yy)
                    loss=(margin+(.0005*sse if reconstruction else 0)).mean()
                    loss.backward();optimizer.step()
                    total+=float(loss.detach())*len(idx);mg+=float(margin.detach().sum());ss+=float(sse.detach().sum())
                    correct+=int((length.argmax(1)==yy).sum())
                dev=evaluate(model,xd,yd)
                row={"epoch":epoch+1,"updates":(epoch+1)*63,"training_loss":total/len(x),"training_margin":mg/len(x),
                     "training_sse":ss/len(x),"training_accuracy":correct/len(x),"dev":dev,"seconds":time.perf_counter()-t0}
                history.append(row)
                (out/(tag+"-history.json")).write_text(json.dumps(history,indent=2)+"\n",encoding="utf-8")
                print(json.dumps({"run":tag,"epoch":epoch+1,"train_accuracy":row["training_accuracy"],"dev_accuracy":dev["accuracy"],"seconds":round(row["seconds"],2)}),flush=True)
            final_dev,dp,dl=evaluate(model,xd,yd,save_arrays=True)
            final_test,tp,tl=evaluate(model,xt,yt,save_arrays=True)
            torch.save({"mode":mode,"seed":seed,"reconstruction":reconstruction,"state_dict":model.state_dict()},weights/(tag+".pt"))
            np.savez_compressed(out/(tag+"-predictions.npz"),dev_prediction=dp,dev_lengths=dl,test_prediction=tp,test_lengths=tl)
            summary={"tag":tag,"mode":mode,"seed":seed,"reconstruction":reconstruction,"epochs":epochs,"updates":epochs*63,
                     "parameters":sum(p.numel() for p in model.parameters()),"initial_dev":initial,
                     "dev":final_dev,"test":final_test,"seconds":time.perf_counter()-t0}
            completed.append(summary);(out/"runs.json").write_text(json.dumps(completed,indent=2)+"\n",encoding="utf-8")
            print(json.dumps({"finished":summary}),flush=True)
    return completed

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--data");ap.add_argument("--epochs",type=int,default=20);ap.add_argument("--threads",type=int,default=2)
    args=ap.parse_args();train_all(args.data,args.epochs,args.threads)
