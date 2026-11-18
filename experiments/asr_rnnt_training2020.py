"""DLHLP2020 ASR6: RNN-T forward/backward, gradients and a trained small transducer."""
from pathlib import Path
from itertools import product
import json, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torchaudio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/asr-rnnt-training2020"
FIG=ROOT/"assets/diagrams/asr-rnnt-training2020"
OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
SEED=20201114
TOKENS=["<blank>","k","a","t","i","u"]
SYLLABLES=["ka","ti","ku"]
PROTOTYPES=np.array([[-1.,0.],[1.,0.],[0.,1.]])
HIDDEN=8
torch.set_num_threads(2)

def save(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def forward_backward(prob,target):
    p=np.asarray(prob,dtype=np.float64);T,U=p.shape[0],len(target)
    a=np.zeros((T+1,U+1));a[0,0]=1.
    for t in range(T):
        for u in range(U+1):
            a[t+1,u]+=a[t,u]*p[t,u,0]
            if u<U:a[t,u+1]+=a[t,u]*p[t,u,target[u]]
    b=np.zeros_like(a);b[T,U]=1.
    for t in reversed(range(T)):
        for u in reversed(range(U+1)):
            b[t,u]=p[t,u,0]*b[t+1,u]
            if u<U:b[t,u]+=p[t,u,target[u]]*b[t,u+1]
    z=a[T,U]
    visit=a[:T]*b[:T]/z
    edge=np.zeros_like(p)
    edge[:,:,0]=a[:T]*p[:,:,0]*b[1:]/z
    for u,k in enumerate(target):edge[:,u,k]=a[:T,u]*p[:,u,k]*b[:T,u+1]/z
    grad=visit[:,:,None]*p-edge
    return {"probability":float(z),"loss":float(-np.log(z)),"alpha":a.tolist(),
            "beta":b.tolist(),"node_posterior":visit.tolist(),"edge_posterior":edge.tolist(),
            "logit_gradient":grad.tolist()}

def enumerate_paths(prob,target):
    p=np.asarray(prob);T,U=p.shape[0],len(target);rows=[]
    def walk(t,u,tokens,edges,score):
        if t==T:
            if u==U:rows.append({"tokens":tokens,"edges":edges,"probability":float(score)})
            return
        walk(t+1,u,tokens+[0],edges+[[t,u,0]],score*p[t,u,0])
        if u<U:
            k=target[u];walk(t,u+1,tokens+[k],edges+[[t,u,k]],score*p[t,u,k])
    walk(0,0,[],[],1.)
    return rows

def log_forward(logp,target):
    """Differentiable single-utterance forward DP; final transition is blank."""
    T=logp.shape[0];U=len(target);previous=None
    for t in range(T):
        row=[]
        for u in range(U+1):
            if t==0 and u==0:value=logp.new_zeros(())
            elif t==0:value=row[u-1]+logp[t,u-1,target[u-1]]
            elif u==0:value=previous[u]+logp[t-1,u,0]
            else:
                value=torch.logaddexp(previous[u]+logp[t-1,u,0],
                                      row[u-1]+logp[t,u-1,target[u-1]])
            row.append(value)
        previous=row
    return previous[U]+logp[T-1,U,0]

def arithmetic(step_size=.25):
    p=np.array([[[.4,.5,.1],[.3,.2,.5],[.7,.2,.1]],
                [[.3,.6,.1],[.4,.1,.5],[.8,.1,.1]],
                [[.2,.7,.1],[.2,.2,.6],[.9,.05,.05]]])
    target=[1,2];fb=forward_backward(p,target);paths=enumerate_paths(p,target)
    logits=torch.tensor(np.log(p),dtype=torch.float64,requires_grad=True)
    loss=-log_forward(logits.log_softmax(-1),target)
    loss.backward()
    analytic=np.array(fb["logit_gradient"]);autograd=logits.grad.detach().numpy()
    eps=1e-6;finite=np.zeros_like(p)
    base=np.log(p)
    for idx in np.ndindex(p.shape):
        plus=base.copy();minus=base.copy();plus[idx]+=eps;minus[idx]-=eps
        def value(x):
            x=x-x.max(axis=-1,keepdims=True);q=np.exp(x);q/=q.sum(axis=-1,keepdims=True)
            return forward_backward(q,target)["loss"]
        finite[idx]=(value(plus)-value(minus))/(2*eps)
    q=torch.softmax(logits.detach()-step_size*logits.grad,-1).numpy()
    updated=forward_backward(q,target)
    native_logits=torch.tensor(np.log(p),dtype=torch.float32).unsqueeze(0).requires_grad_()
    native=torchaudio.functional.rnnt_loss(native_logits,torch.tensor([target],dtype=torch.int32),
        torch.tensor([3],dtype=torch.int32),torch.tensor([2],dtype=torch.int32),blank=0,reduction="sum")
    native.backward()
    f=torch.tensor([[.2,-.1,0],[-.3,.4,.1],[.1,.2,-.2]],dtype=torch.float64,requires_grad=True)
    g=torch.tensor([[0,.1,-.1],[.3,-.2,.2],[-.2,.3,.1]],dtype=torch.float64,requires_grad=True)
    combined=f[:,None,:]+g[None,:,:];combined.retain_grad()
    shared_loss=-log_forward(combined.log_softmax(-1),target);shared_loss.backward()
    long_p=torch.tensor([.001,.499,.5],dtype=torch.float64).repeat(200,3,1)
    long_log=float(log_forward(long_p.log(),target))
    long_direct=math.comb(201,2)*(.001**200)*.499*.5
    long_formula=math.log(math.comb(201,2))+200*math.log(.001)+math.log(.499)+math.log(.5)
    a=np.array(fb["alpha"]);b=np.array(fb["beta"])
    diagonal=[float(sum(a[t,u]*b[t,u] for t in range(3) for u in range(3) if t+u==n)) for n in range(5)]
    r={"prob":p.tolist(),"target":target,**fb,"paths":paths,"path_sum":sum(x["probability"] for x in paths),
       "diag_mass":diagonal,"posterior_blank_total":float(np.array(fb["edge_posterior"])[:,:,0].sum()),
       "posterior_label_total":float(np.array(fb["edge_posterior"])[:,:,1:].sum()),
       "autograd_gradient":autograd.tolist(),"finite_difference":finite.tolist(),
       "max_autograd_error":float(np.max(abs(analytic-autograd))),
       "max_finite_difference_error":float(np.max(abs(analytic-finite))),
       "native_loss":float(native.detach()),"native_gradient":native_logits.grad[0].tolist(),
       "max_native_gradient_error":float(np.max(abs(analytic-native_logits.grad[0].numpy()))),
       "update":{"learning_rate":step_size,"prob":q.tolist(),"probability":updated["probability"],"loss":updated["loss"]},
       "edge_example":{"t_zero_based":1,"u":1,"label":"B","alpha":a[1,1],"beta_successor":b[1,2],
            "d_probability_d_edge":float(a[1,1]*b[1,2]),"d_nll_d_edge":float(-a[1,1]*b[1,2]/fb["probability"])},
       "shared_additive":{"f":f.detach().tolist(),"g":g.detach().tolist(),"loss":float(shared_loss.detach()),
            "joint_gradient":combined.grad.tolist(),"f_gradient":f.grad.tolist(),"g_gradient":g.grad.tolist(),
            "f_sum_error":float((f.grad-combined.grad.sum(1)).abs().max()),
            "g_sum_error":float((g.grad-combined.grad.sum(0)).abs().max())},
       "underflow":{"frames":200,"tokens":2,"alignments":math.comb(201,2),"direct_float64":long_direct,
            "log_dp":long_log,"log_closed_form":long_formula}}
    save("arithmetic.json",r)
    return r

def decode_counterexample():
    """Finite distribution with at most one nonblank output; after it, blank is certain."""
    first=np.array([.4,.2,.3,.1]);second=np.array([.01,.44,.05,.5])
    names=["","A","B","C"];rows=[{"path":"blank blank","text":"","probability":float(first[0]*second[0])}]
    for k in range(1,4):
        rows.extend([{"path":names[k]+" blank blank","text":names[k],"probability":float(first[k])},
                     {"path":"blank "+names[k]+" blank","text":names[k],"probability":float(first[0]*second[k])}])
    mass={name:sum(r["probability"] for r in rows if r["text"]==name) for name in names}
    maximum={name:max(r["probability"] for r in rows if r["text"]==name) for name in names}
    beams={}
    for width in [1,2,3,4]:
        first_states=sorted(zip(names,first),key=lambda x:x[1],reverse=True)[:width]
        sums={}
        for prefix,score in first_states:
            if prefix:sums[prefix]=sums.get(prefix,0.)+float(score)
            else:
                for k,name in enumerate(names):sums[name]=sums.get(name,0.)+float(score*second[k])
        final=sorted(sums.items(),key=lambda x:x[1],reverse=True)[:width]
        beams[str(width)]={"after_frame1":[[x,float(v)] for x,v in first_states],"after_frame2":final,"text":final[0][0]}
    r={"distribution_frame0":first.tolist(),"distribution_frame1_empty":second.tolist(),"paths":rows,
       "text_mass":mass,"best_path_per_text":maximum,"greedy":{"path":"blank C blank","text":"C","probability":.2},
       "best_path":max(rows,key=lambda r:r["probability"]),"best_text":max(mass,key=mass.get),
       "beam_sum_after_frame":beams,"total_mass":sum(mass.values())}
    save("decoding.json",r);return r

def prepare_data():
    rng=np.random.default_rng(SEED);splits={}
    char_id={x:i for i,x in enumerate(TOKENS)}
    for split,lengths,repeats in [("train",[1,2],10),("dev",[1,2],3),("long_test",[3],2)]:
        records=[]
        for n in lengths:
            for events in product(range(3),repeat=n):
                target="".join(SYLLABLES[e] for e in events)
                for repeat in range(repeats):
                    x=PROTOTYPES[list(events)]+rng.normal(0,.08,(n,2))
                    records.append({"id":split+"-"+str(len(records)).zfill(3),"events":list(events),
                                    "target":target,"tokens":[char_id[c] for c in target],"x":x.tolist()})
        splits[split]=records
    all_train=np.concatenate([r["x"] for r in splits["train"]])
    mean=all_train.mean(0);scale=all_train.std(0)
    arrays={}
    for split,records in splits.items():
        max_t=max(len(r["x"]) for r in records);max_u=max(len(r["tokens"]) for r in records)
        x=np.zeros((len(records),max_t,2),np.float32);y=np.zeros((len(records),max_u),np.int32)
        xl=[];yl=[]
        for i,r in enumerate(records):
            xx=(np.array(r["x"])-mean)/scale
            x[i,:len(xx)]=xx;y[i,:len(r["tokens"])]=r["tokens"]
            xl.append(len(xx));yl.append(len(r["tokens"]))
        arrays[split]=(torch.tensor(x),torch.tensor(y,dtype=torch.int32),
                      torch.tensor(xl,dtype=torch.int32),torch.tensor(yl,dtype=torch.int32))
    np.savez(OUT/"fixed-data.npz",**{split+"_"+name:t.numpy() for split,v in arrays.items()
                    for name,t in zip(["x","y","xlen","ylen"],v)},mean=mean,scale=scale)
    metadata={"seed":SEED,"prototypes":PROTOTYPES.tolist(),"syllables":SYLLABLES,"tokens":TOKENS,
              "noise_std":.08,"normalization_mean":mean.tolist(),"normalization_scale":scale.tolist(),
              "normalization_source":"valid train frames only","splits":splits}
    save("dataset.json",metadata);return arrays,metadata

class TinyTransducer(nn.Module):
    def __init__(self,hidden=HIDDEN):
        super().__init__();self.encoder=nn.GRU(2,hidden,batch_first=True)
        self.predictor=nn.GRU(len(TOKENS)-1,hidden,batch_first=True)
        self.acoustic_head=nn.Linear(hidden,len(TOKENS));self.text_head=nn.Linear(hidden,len(TOKENS))
    def forward(self,x,targets):
        h,_=self.encoder(x)
        bos=torch.zeros((targets.shape[0],1),dtype=targets.dtype,device=targets.device)
        sequence=torch.cat([bos,targets],dim=1)
        onehot=F.one_hot(sequence.long(),len(TOKENS))[:,:,1:].float()
        g,_=self.predictor(onehot)
        return self.acoustic_head(h)[:,:,None,:]+self.text_head(g)[:,None,:,:]

def native_loss(model,batch,reduction="mean"):
    x,y,xl,yl=batch
    return torchaudio.functional.rnnt_loss(model(x,y).contiguous(),y.contiguous(),xl,yl,
            blank=0,reduction=reduction,fused_log_softmax=True)

@torch.no_grad()
def greedy(model,x,max_symbols_per_frame=12):
    h,_=model.encoder(x.unsqueeze(0))
    ah=model.acoustic_head(h)[0]
    g,state=model.predictor(torch.zeros(1,1,len(TOKENS)-1))
    prefix=[];path=[];scores=[];times=[];capped=False
    for t in range(len(x)):
        for n in range(max_symbols_per_frame):
            p=(ah[t]+model.text_head(g[0,-1])).softmax(-1)
            k=int(p.argmax());path.append(k);scores.append(p.tolist());times.append(t)
            if k==0:break
            prefix.append(k);one=F.one_hot(torch.tensor([[k]]),len(TOKENS))[:,:,1:].float()
            g,state=model.predictor(one,state)
        else:
            capped=True;break
    return {"tokens":prefix,"text":"".join(TOKENS[k] for k in prefix),"path":path,"frame_indices":times,
            "distributions":scores,"cap_reached":capped}

def edit_distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1):nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1]

@torch.no_grad()
def evaluate(model,batch,records):
    model.eval();losses=native_loss(model,batch,"none").tolist();rows=[]
    for i,r in enumerate(records):
        d=greedy(model,batch[0][i,:int(batch[2][i])])
        d.update(id=r["id"],target=r["target"],reference_tokens=r["tokens"],nll=losses[i],
                 edits=edit_distance(r["tokens"],d["tokens"]))
        rows.append(d)
    return {"utterances":len(rows),"exact":sum(r["tokens"]==r["reference_tokens"] for r in rows),
            "token_edits":sum(r["edits"] for r in rows),"reference_tokens":sum(len(r["reference_tokens"]) for r in rows),
            "cap_count":sum(r["cap_reached"] for r in rows),"mean_nll":float(np.mean(losses)),"rows":rows}

def train(steps=600,learning_rate=.01,batch_size=16,hidden=HIDDEN):
    arrays,metadata=prepare_data()
    torch.manual_seed(SEED);model=TinyTransducer(hidden)
    torch.save({"model_state_dict":model.state_dict(),"hidden":hidden,"tokens":TOKENS},OUT/"initial-model.pt")
    counts={name:sum(p.numel() for p in module.parameters()) for name,module in model.named_children()}
    opt=torch.optim.Adam(model.parameters(),lr=learning_rate)
    rng=np.random.default_rng(SEED+1);history=[];initial_gradient=None;t0=time.monotonic()
    for step in range(steps+1):
        if step%50==0 or step==steps:
            with torch.no_grad():
                model.eval()
                tr=float(native_loss(model,arrays["train"]));dv=float(native_loss(model,arrays["dev"]))
            history.append({"step":step,"train_mean_nll":tr,"dev_mean_nll":dv})
            print("RNNT_TRAIN",json.dumps(history[-1]),flush=True)
        if step==steps:break
        model.train();indices=rng.choice(len(metadata["splits"]["train"]),batch_size,replace=False)
        batch=tuple(v[indices] for v in arrays["train"]);opt.zero_grad(set_to_none=True)
        loss=native_loss(model,batch);loss.backward()
        if step==0:
            initial_gradient={"indices":indices.tolist(),"loss":float(loss.detach()),
              "module_gradient_norms":{name:float(torch.sqrt(sum((p.grad**2).sum() for p in mod.parameters()))) for name,mod in model.named_children()},
              "gradients":{name:p.grad.detach().tolist() for name,p in model.named_parameters()}}
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        opt.step()
    evaluation={s:evaluate(model,arrays[s],metadata["splits"][s]) for s in arrays}
    config={"seed":SEED,"steps":steps,"learning_rate":learning_rate,"batch_size":batch_size,
            "optimizer":"Adam","gradient_clip_norm":5.,"hidden":hidden,"loss_reduction":"mean of unnormalized sequence negative log likelihood",
            "parameter_groups":counts,"parameter_count":sum(counts.values()),"device":"cpu","greedy_max_symbols_per_frame":12,
            "torch":torch.__version__,"torchaudio":torchaudio.__version__}
    torch.save({"model_state_dict":model.state_dict(),"config":config,
                "train_mean":torch.tensor(metadata["normalization_mean"]),
                "train_scale":torch.tensor(metadata["normalization_scale"])},OUT/"trained-model.pt")
    # A fixed two-event dev item with different syllables: ka + ku.
    idx=next(i for i,r in enumerate(metadata["splits"]["dev"]) if r["events"]==[0,2])
    batch=arrays["dev"];T=int(batch[2][idx]);U=int(batch[3][idx]);target=batch[1][idx,:U].long().tolist()
    with torch.no_grad():logits=model(batch[0][idx:idx+1,:T],batch[1][idx:idx+1,:U])[0]
    p=logits.softmax(-1).numpy();fb=forward_backward(p,target)
    trace={"id":metadata["splits"]["dev"][idx]["id"],"events":[0,2],"target":"kaku","input":batch[0][idx,:T].tolist(),
       "target_tokens":target,"logits":logits.tolist(),"prob":p.tolist(),**fb,"greedy":evaluation["dev"]["rows"][idx]}
    save("trained-trace.json",trace);np.savez(OUT/"trained-trace.npz",logits=logits.numpy(),prob=p)
    report={"config":config,"history":history,"initial_gradient":initial_gradient,"evaluation":evaluation,
            "trace":"trained-trace.json","elapsed_seconds":time.monotonic()-t0}
    save("training.json",report);save("config.json",config)
    return report

def write_figure(name,fig):
    fig.savefig(FIG/(name+".png"),dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    with Image.open(FIG/(name+".png")) as im:
        im.save(FIG/(name+".webp"),"WEBP",quality=92)
        return {"path":(FIG/(name+".webp")).relative_to(ROOT).as_posix(),"width":im.width,"height":im.height}


def make_figures(a,dec,training):
    figs=[]
    alpha=np.array(a["alpha"])[:3];beta=np.array(a["beta"])[:3]
    fig,axes=plt.subplots(1,2,figsize=(12,4.2))
    for ax,m,title in zip(axes,[alpha,beta],["Forward: mass reaching the node","Backward: mass completing AB"]):
        im=ax.imshow(m,cmap="Blues",vmin=0,vmax=1)
        for t,u in np.ndindex(m.shape):ax.text(u,t,f"{m[t,u]:.4f}",ha="center",va="center",color=("white" if m[t,u]>.65 else "black"),fontsize=12)
        ax.set_xticks(range(3),["u=0","u=1: A","u=2: AB"]);ax.set_yticks(range(3),["t=1","t=2","t=3"])
        ax.set_title(title);fig.colorbar(im,ax=ax,fraction=.05)
    fig.suptitle("Three frames, target AB; final blank: 0.44 × 0.9 = 0.396",fontsize=15)
    fig.tight_layout();figs.append(write_figure("01-forward-and-backward",fig))
    p=np.array(a["prob"])[1,1];xi=np.array(a["edge_posterior"])[1,1]
    visit=np.array(a["node_posterior"])[1,1];grad=np.array(a["logit_gradient"])[1,1]
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    x=np.arange(3)
    axes[0].bar(x,p,color="#497f9c");axes[0].set_title("Joint probabilities at (t=2,u=1)")
    axes[1].bar(x-.18,visit*p,.36,label="node posterior × p",color="#497f9c")
    axes[1].bar(x+.18,xi,.36,label="edge posterior",color="#d58b46");axes[1].legend(fontsize=9)
    axes[1].set_title(f"Node posterior = {visit:.6f}")
    axes[2].bar(x,grad,color=["#497f9c","#497f9c","#d58b46"]);axes[2].axhline(0,color=".4",lw=1)
    axes[2].set_title("Logit gradient: scaled p − edge");axes[2].set_ylim(-.095,.08)
    for ax in axes:ax.set_xticks(x,["blank","A","B"])
    for j in range(3):axes[2].text(j,grad[j]+(.004 if grad[j]>=0 else -.01),f"{grad[j]:.6f}",ha="center",fontsize=10)
    fig.tight_layout();figs.append(write_figure("02-node-and-edge-responsibility",fig))
    paths=sorted(a["paths"],key=lambda r:r["probability"],reverse=True)
    fig,axes=plt.subplots(1,2,figsize=(12,4.3))
    labels=["".join("φAB"[k] for k in r["tokens"]) for r in paths];values=[r["probability"] for r in paths]
    axes[0].barh(labels[::-1],values[::-1],color="#497f9c")
    axes[0].set_xlabel("Path probability");axes[0].set_title("Six paths sum to 0.396");axes[0].set_xlim(0,.145)
    for i,v in enumerate(values[::-1]):axes[0].text(v+.001,i,f"{v:.5f}",va="center",fontsize=10)
    post=np.array(a["node_posterior"]);im=axes[1].imshow(post,cmap="YlGnBu",vmin=0,vmax=1)
    for t,u in np.ndindex(post.shape):axes[1].text(u,t,f"{post[t,u]:.4f}",ha="center",va="center",color=("white" if post[t,u]>.7 else "black"))
    axes[1].set_xticks(range(3),["u=0","u=1","u=2"]);axes[1].set_yticks(range(3),["t=1","t=2","t=3"])
    axes[1].set_title("Node visit probability; all nine cells sum to 5")
    fig.colorbar(im,ax=axes[1],fraction=.05);fig.tight_layout()
    figs.append(write_figure("03-six-paths-and-visits",fig))
    names=["","A","B","C"];shown=["empty","A","B","C"]
    mass=[dec["text_mass"][n] for n in names];best=[dec["best_path_per_text"][n] for n in names]
    fig,axes=plt.subplots(1,2,figsize=(12,4.3));x=np.arange(4)
    axes[0].bar(x-.18,mass,.36,label="sum of paths",color="#497f9c")
    axes[0].bar(x+.18,best,.36,label="best path",color="#d58b46");axes[0].legend()
    axes[0].set_xticks(x,shown);axes[0].set_title("Best text A; best single path B")
    axes[1].bar(x-.18,dec["distribution_frame0"],.36,label="t=1, empty prefix",color="#497f9c")
    axes[1].bar(x+.18,dec["distribution_frame1_empty"],.36,label="t=2, empty prefix",color="#d58b46")
    axes[1].set_xticks(x,["blank","A","B","C"]);axes[1].legend(fontsize=9)
    axes[1].set_title("Greedy chooses blank, then C")
    fig.tight_layout();figs.append(write_figure("04-three-decoding-answers",fig))
    hist=training["history"];ev=training["evaluation"]
    fig,axes=plt.subplots(1,2,figsize=(12,4.2))
    for key,label in [("train_mean_nll","Train"),("dev_mean_nll","Dev")]:
        axes[0].plot([h["step"] for h in hist],[h[key] for h in hist],label=label)
    axes[0].set_xlabel("Adam update");axes[0].set_ylabel("Mean sequence NLL");axes[0].legend();axes[0].set_title("Learn by summing all alignments")
    labels=["train","dev","long_test"];accuracies=[ev[k]["exact"]/ev[k]["utterances"] for k in labels]
    axes[1].bar(labels,accuracies,color=["#497f9c","#559c97","#d58b46"]);axes[1].set_ylim(0,1.15);axes[1].set_ylabel("Exact-sequence fraction")
    for i,k in enumerate(labels):axes[1].text(i,accuracies[i]+.03,f'{ev[k]["exact"]}/{ev[k]["utterances"]}',ha="center")
    axes[1].set_title("Known event lengths 1–2; longer test length 3")
    fig.tight_layout();figs.append(write_figure("05-small-transducer-training",fig))
    data=json.loads((OUT/"dataset.json").read_text(encoding="utf-8"))
    fig,ax=plt.subplots(figsize=(7,5))
    colors=["#497f9c","#d58b46","#559c97"]
    for event in range(3):
        pts=np.array([x for r in data["splits"]["train"] for x,e in zip(r["x"],r["events"]) if e==event])
        ax.scatter(pts[:,0],pts[:,1],s=18,alpha=.4,color=colors[event],label=f"input event → {SYLLABLES[event]}")
    ax.set_xlabel("Input feature 1 (before normalization)");ax.set_ylabel("Input feature 2")
    ax.set_title("One input event emits two letters");ax.legend();fig.tight_layout()
    figs.append(write_figure("06-noisy-events-to-letters",fig))
    trace=json.loads((OUT/"trained-trace.json").read_text(encoding="utf-8"))
    fig,axes=plt.subplots(1,3,figsize=(14,5))
    aa=np.array(trace["alpha"])[:-1].T;bb=np.array(trace["beta"])[:-1].T
    gg=np.array(trace["node_posterior"]).T
    for ax,m,title,cmap in zip(axes,[np.log10(aa),np.log10(bb),gg],["log10 forward","log10 backward","Node posterior given kaku"],["viridis","viridis","YlGnBu"]):
        im=ax.imshow(m,origin="lower",aspect="auto",cmap=cmap)
        ax.set_xticks([0,1],["t=1","t=2"]);ax.set_yticks(range(5),["empty","k","ka","kak","kaku"])
        ax.set_title(title);ax.set_xlabel("Acoustic position");fig.colorbar(im,ax=ax,fraction=.05)
    fig.suptitle(f'Trained model, {trace["id"]}: target kaku; greedy {trace["greedy"]["text"]}',fontsize=14)
    fig.tight_layout();figs.append(write_figure("07-trained-forward-backward",fig))
    shared=a["shared_additive"];norms=training["initial_gradient"]["module_gradient_norms"]
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,key,title,ylabels in [(axes[0],"f_gradient","Acoustic-score gradients: sum over u",["t=1","t=2","t=3"]),
                                 (axes[1],"g_gradient","Text-score gradients: sum over t",["u=0","u=1","u=2"])]:
        m=np.array(shared[key]);lim=np.abs(m).max();im=ax.imshow(m,cmap="coolwarm",vmin=-lim,vmax=lim)
        ax.set_xticks(range(3),["blank","A","B"]);ax.set_yticks(range(3),ylabels);ax.set_title(title,fontsize=11)
        for i,j in np.ndindex(m.shape):ax.text(j,i,f"{m[i,j]:.3f}",ha="center",va="center",fontsize=10,color=("white" if abs(m[i,j])>.75*lim else "black"))
        fig.colorbar(im,ax=ax,fraction=.05)
    axes[2].barh(list(norms),list(norms.values()),color="#497f9c");axes[2].set_xlabel("Gradient L2 norm")
    axes[2].set_title("Actual training: first batch",fontsize=11)
    fig.tight_layout();figs.append(write_figure("08-gradients-reach-both-networks",fig))
    save("figures.json",figs);return figs

def bundle_results(arithmetic_result,decoding_result,training_result,figures):
    result={"arithmetic":arithmetic_result,"decoding":decoding_result,"training":training_result,
            "figures":figures,"files":{"dataset":"dataset.json","fixed_data":"fixed-data.npz",
            "initial_weights":"initial-model.pt","trained_weights":"trained-model.pt","trace":"trained-trace.json"}}
    save("results.json",result);return result

if __name__=="__main__":
    a=arithmetic();d=decode_counterexample();t=train()
    figs=make_figures(a,d,t);bundle_results(a,d,t,figs)
    print(json.dumps({"steps":t["config"]["steps"],"parameters":t["config"]["parameter_count"],"figures":figs},ensure_ascii=False))
