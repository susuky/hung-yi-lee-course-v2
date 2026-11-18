"""2020 HW7: exact TA student, physical channel transfer, saved short fine-tuning.
Run on CPU with one thread. Data protocol lives beside all results.
"""
from pathlib import Path
import json,math,time,copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/hw7-compression-2020"

class StudentNet(nn.Module):
    """Same state names and operations as original Architecture Colab cell 4."""
    def __init__(self,base=16,width_mult=1.0):
        super().__init__()
        self.width_mult=float(width_mult)
        b=[base*m for m in (1,2,4,8,16,16,16,16)]
        for i in range(3,7):b[i]=int(b[i]*width_mult)
        self.bandwidth=b
        layers=[nn.Sequential(nn.Conv2d(3,b[0],3,1,1),nn.BatchNorm2d(b[0]),nn.ReLU6(),nn.MaxPool2d(2,2))]
        for i in range(1,8):
            ops=[nn.Conv2d(b[i-1],b[i-1],3,1,1,groups=b[i-1]),nn.BatchNorm2d(b[i-1]),nn.ReLU6(),nn.Conv2d(b[i-1],b[i],1)]
            if i<=3:ops.append(nn.MaxPool2d(2,2))
            layers.append(nn.Sequential(*ops))
        layers.append(nn.AdaptiveAvgPool2d((1,1)))
        self.cnn=nn.Sequential(*layers)
        self.fc=nn.Sequential(nn.Linear(b[7],11))
    def forward(self,x):return self.fc(self.cnn(x).flatten(1))

def original_model():
    m=StudentNet()
    m.load_state_dict(torch.load(ROOT/"sources/data/ml2020-hw7/student-original.bin",map_location="cpu",weights_only=True))
    return m

def state_arrays(model):return {k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}
def save_state(path,model):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**state_arrays(model))
def load_state(model,path):
    with np.load(path) as z:model.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in z.files})
    return model

def prune(old,width,absolute=False):
    """The TA's per-layer signed-gamma ranking, written by explicit block names."""
    new=StudentNet(width_mult=width)
    src=old.state_dict();dst=new.state_dict()
    index={}
    for i in range(1,8):
        gamma=src[f"cnn.{i}.1.weight"]
        if absolute:gamma=gamma.abs()
        index[i]=torch.argsort(gamma,descending=True)[:new.cnn[i][1].num_features]
    # selected_idx[0] in the original function is unused: block 0 follows index[1].
    for k,v in src.items():
        if k.startswith("cnn.0."):
            dst[k]=v[index[1]].clone() if v.ndim else v.clone()
        elif k.startswith("cnn."):
            i=int(k.split(".")[1]);pos=int(k.split(".")[2])
            if pos in (0,1):
                dst[k]=v[index[i]].clone() if v.ndim else v.clone()
            elif pos==3:
                rows=index[i+1] if i<7 else torch.arange(v.shape[0])
                dst[k]=v[rows][:,index[i]].clone() if k.endswith("weight") else v[rows].clone()
        else:dst[k]=v.clone()
    new.load_state_dict(dst)
    return new,{f"index_{i}":v.cpu().numpy() for i,v in index.items()}

def cost(model,size=256):
    rows=[];hooks=[]
    names={id(m):n for n,m in model.named_modules()}
    def hook(m,x,y):
        if isinstance(m,nn.Conv2d):mac=int(y.shape[-2]*y.shape[-1]*m.out_channels*(m.in_channels//m.groups)*m.kernel_size[0]*m.kernel_size[1])
        else:mac=int(m.in_features*m.out_features)
        rows.append({"name":names[id(m)],"input_shape":list(x[0].shape[1:]),"output_shape":list(y.shape[1:]),"weights":int(m.weight.numel()),"biases":int(m.bias.numel()) if m.bias is not None else 0,"mac":mac,"groups":int(m.groups) if isinstance(m,nn.Conv2d) else None})
    for m in model.modules():
        if isinstance(m,(nn.Conv2d,nn.Linear)):hooks.append(m.register_forward_hook(hook))
    was=model.training;model.eval()
    with torch.no_grad():model(torch.zeros(1,3,size,size))
    for h in hooks:h.remove()
    model.train(was)
    return {"parameters":sum(p.numel() for p in model.parameters()),"state_elements":sum(v.numel() for v in model.state_dict().values()),"mac":sum(r["mac"] for r in rows),"layers":rows,"bandwidth":model.bandwidth,"input_size":size,"mac_convention":"One multiply-accumulate counted once; convolution/linear weights only. Bias, BN, ReLU, pooling and memory traffic are separate."}

def data():
    p=json.loads((OUT/"protocol.json").read_text(encoding="utf-8"))
    z=np.load(OUT/"data.npz")
    return p,np.load(ROOT/p["train_array"],mmap_mode="r"),np.load(ROOT/p["validation_array"],mmap_mode="r"),{k:z[k].copy() for k in z.files}
def tensor_x(a,idx):return torch.from_numpy(np.array(a[idx],copy=True)).float().div_(255)
def metrics(logits,y):
    z=np.asarray(logits,dtype=np.float64);e=z-z.max(1,keepdims=True)
    return {"count":len(y),"accuracy":float(np.mean(z.argmax(1)==y)),"ce":float(np.mean(np.log(np.exp(e).sum(1))-e[np.arange(len(y)),y]))}
def predict(model,a,idx=None,batch=16):
    if idx is None:idx=np.arange(len(a))
    model.eval();result=[]
    with torch.no_grad():
        for k in range(0,len(idx),batch):result.append(model(tensor_x(a,idx[k:k+batch])).cpu().numpy())
    return np.concatenate(result)

def objective(logits,y,teacher=None,temperature=20.0,alpha=.5):
    hard=F.cross_entropy(logits,y)
    if teacher is None:return hard,hard,torch.zeros((),dtype=hard.dtype)
    soft=F.kl_div(F.log_softmax(logits/temperature,dim=1),F.softmax(teacher/temperature,dim=1),reduction="batchmean")*temperature**2
    return (1-alpha)*hard+alpha*soft,hard,soft

def fit(model,directory,seed,epochs,orders,teacher_logits=None,lr=.001):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    protocol,tx,vx,z=data();y=z["train_y"];dev=z["dev_index"];test=z["test_index"]
    opt=torch.optim.AdamW(model.parameters(),lr=lr,betas=(.9,.999),eps=1e-8,weight_decay=.01,foreach=False)
    named=dict(model.named_parameters());history=[];step_rows=[];best=-1.0;best_epoch=0;best_state=None
    def checkpoint(epoch):
        nonlocal best,best_epoch,best_state
        logits=predict(model,vx,dev);m=metrics(logits,z["validation_y"][dev])
        save_state(directory/f"epoch-{epoch:02d}.npz",model)
        np.savez_compressed(directory/f"dev-{epoch:02d}.npz",logits=logits,indices=dev,y=z["validation_y"][dev])
        history.append({"epoch":epoch,**m})
        if m["accuracy"]>best:
            best=m["accuracy"];best_epoch=epoch;best_state=state_arrays(model)
    checkpoint(0)
    first={}
    start=time.perf_counter()
    for ep in range(epochs):
        model.train()
        for start_i in range(0,len(y),32):
            ids=orders[ep,start_i:start_i+32]
            if not step_rows:first.update({"before::"+k:v for k,v in state_arrays(model).items()})
            opt.zero_grad(set_to_none=True)
            x=tensor_x(tx,ids);target=torch.from_numpy(y[ids])
            teacher=None if teacher_logits is None else torch.from_numpy(teacher_logits[ids])
            logits=model(x);loss,hard,soft=objective(logits,target,teacher)
            loss.backward()
            norm=math.sqrt(sum(float(p.grad.detach().double().square().sum()) for p in model.parameters()))
            if not step_rows:
                first.update({"gradient::"+k:p.grad.detach().cpu().numpy().copy() for k,p in named.items()})
                first.update({"postforward::"+k:v for k,v in state_arrays(model).items()})
                first.update({"batch_indices":ids.copy(),"logits":logits.detach().numpy(),"loss_components":np.array([loss.item(),hard.item(),soft.item()]),"gradient_norm":np.array(norm)})
                if teacher is not None:first["teacher_logits"]=teacher.numpy()
            opt.step()
            if not step_rows:
                first.update({"after::"+k:v for k,v in state_arrays(model).items()})
                for k,p in named.items():
                    st=opt.state[p]
                    first["adam_m::"+k]=st["exp_avg"].numpy().copy();first["adam_v::"+k]=st["exp_avg_sq"].numpy().copy()
            step_rows.append([ep,start_i,len(ids),loss.item(),hard.item(),soft.item(),norm])
        checkpoint(ep+1)
    np.savez_compressed(directory/"first-update.npz",**first)
    np.savez_compressed(directory/"training.npz",orders=orders,steps=np.asarray(step_rows))
    final_moments={}
    for k,p in named.items():
        st=opt.state[p];final_moments["m::"+k]=st["exp_avg"].numpy().copy();final_moments["v::"+k]=st["exp_avg_sq"].numpy().copy()
    np.savez_compressed(directory/"final-adam.npz",**final_moments)
    save_state(directory/"final.npz",model)
    final_state=state_arrays(model)
    final_logits=predict(model,vx,test)
    model.load_state_dict({k:torch.from_numpy(v) for k,v in best_state.items()})
    save_state(directory/"selected.npz",model)
    selected_logits=predict(model,vx,test)
    np.savez_compressed(directory/"heldout.npz",final_logits=final_logits,selected_logits=selected_logits,y=z["validation_y"][test],indices=test)
    result={"seed":seed,"width":model.width_mult,"epochs":epochs,"updates":len(step_rows),"seconds":time.perf_counter()-start,"objective":"CE" if teacher_logits is None else ".5 CE + .5 * 20^2 * batchmean KL(teacher || student)","optimizer":{"name":"AdamW","lr":lr,"betas":[.9,.999],"eps":1e-8,"weight_decay":.01,"foreach":False},"history":history,"selected_epoch":best_epoch,"selection":"strictly greatest dev accuracy, including epoch0; earliest tie","selected_heldout":metrics(selected_logits,z["validation_y"][test]),"final_heldout":metrics(final_logits,z["validation_y"][test]),"cost":cost(model),"directory":str(directory.relative_to(ROOT)).replace("\\","/")}
    (directory/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    model.load_state_dict({k:torch.from_numpy(v) for k,v in final_state.items()})
    return result

def run_main(seeds=(17,29,43)):
    all_results=[];start=time.perf_counter()
    for seed in seeds:
        for rate in (.95,.90):
            current=original_model()
            for stage in range(1,6):
                width=rate**stage;current,indices=prune(current,width)
                folder=OUT/"pruning"/f"rate-{rate:.2f}-seed-{seed}"/f"stage-{stage}"
                folder.mkdir(parents=True,exist_ok=True)
                np.savez(folder/"indices.npz",**indices)
                rng=np.random.default_rng(seed+1000*stage)
                orders=np.stack([rng.permutation(550) for _ in range(2)])
                result=fit(current,folder,seed,2,orders)
                result.update({"route":"iterative_pruning","rate":rate,"stage":stage,"continues_from":"previous stage final epoch (the original Colab continuation rule)","gamma_ranking":"signed descending"})
                (folder/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
                all_results.append(result)
                (OUT/(f"pruning-results-seed{seeds[0]}.json" if len(seeds)==1 else "pruning-results.json")).write_text(json.dumps({"runs":all_results,"updates":sum(r["updates"] for r in all_results),"seconds":time.perf_counter()-start},ensure_ascii=False,indent=2),encoding="utf-8")
                print(json.dumps({"seed":seed,"rate":rate,"stage":stage,"width":width,"parameters":result["cost"]["parameters"],"selected_epoch":result["selected_epoch"],"dev":max(h["accuracy"] for h in result["history"]),"heldout":result["selected_heldout"],"seconds":result["seconds"]}),flush=True)
    return all_results
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--seed",type=int)
    args=parser.parse_args();run_main((args.seed,) if args.seed is not None else (17,29,43))
