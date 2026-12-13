"""Tacotron 2020: small, executable text-to-acoustic-feature mechanisms.
Run from the project root with .qa/torch-env/Scripts/python.exe.
Synthetic 8-band targets make every training pair reproducible.
"""
# %% Setup
from pathlib import Path
from itertools import product
import json, math, time, argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
torch.set_num_threads(1)
ROOT=Path(".");OUT=ROOT/"experiments/output/tts-tacotron-2020";FIG=ROOT/"assets/diagrams/tts-tacotron-2020"
OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
COLORS=["#176b8c","#d07128","#35836a","#8b5b9c"]
def save_json(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def savefig(fig,name):
    fig.savefig(FIG/(name+".png"),dpi=155,bbox_inches="tight");plt.close(fig)

# %% CBHG: a forward pass with all dimensions visible
class SmallCBHG(nn.Module):
    def __init__(self):
        super().__init__()
        self.bank=nn.ModuleList([nn.Conv1d(4,2,k) for k in (1,2,3)])
        self.proj1=nn.Conv1d(6,4,3,padding=1)
        self.proj2=nn.Conv1d(4,4,3,padding=1)
        self.highway=nn.Linear(4,4);self.gate=nn.Linear(4,4)
        self.rnn=nn.GRU(4,3,batch_first=True,bidirectional=True)
    def forward(self,x,trace=False):
        z=x.transpose(1,2)
        bank=torch.cat([F.relu(c(F.pad(z,((c.kernel_size[0]-1)//2,c.kernel_size[0]//2)))) for c in self.bank],1)
        pooled=F.max_pool1d(F.pad(bank,(0,1),value=float("-inf")),2,stride=1)
        residual=(self.proj2(F.relu(self.proj1(pooled)))+z).transpose(1,2)
        gate=torch.sigmoid(self.gate(residual))
        highway=gate*F.relu(self.highway(residual))+(1-gate)*residual
        y,_=self.rnn(highway)
        if trace:return y,dict(input=x,bank=bank.transpose(1,2),pool=pooled.transpose(1,2),residual=residual,gate=gate,highway=highway,output=y)
        return y
def cbhg_demo():
    torch.manual_seed(2026111401);model=SmallCBHG().double()
    x=torch.tensor([[[.1*i,.2*(-1)**i,.05*(i-3),.4] for i in range(7)]],dtype=torch.float64,requires_grad=True)
    y,tr=model(x,True);jac=torch.autograd.grad(y[0,3,0],x)[0]
    counts={k:sum(p.numel() for p in m.parameters()) for k,m in model.named_children()}
    arr={k:v.detach().numpy() for k,v in tr.items()};arr["input_gradient_for_output_t3"]=jac.numpy()
    np.savez(OUT/"cbhg-arrays.npz",**arr);torch.save(model.state_dict(),OUT/"cbhg-weights.pt")
    return {"shapes":{k:list(v.shape) for k,v in arr.items()},"parameter_groups":counts,
            "parameters":sum(counts.values()),"future_input_gradient_l1":float(jac[0,4:].abs().sum()),
            "max_pool_example":{"input":[1.,3.,2.,0.],"width":2,"stride":1,"right_pad":"negative infinity","output":[3.,3.,2.,0.]},
            "normalization":"This dimension probe omits the batch-normalization layers of the original CBHG."}

# %% Dropout, scheduled sampling and teacher-forcing gradients
def local_mechanisms():
    x=np.array([2.,4.]); masks=np.array(list(product([0.,1.],repeat=2)))
    z=masks*x/.5; nonlinear=np.maximum(z@np.array([1.,-.25])-.5,0)
    ss=np.stack([x,[1.,3.]])
    routes={}
    for tf in [True,False]:
        a=torch.tensor(.7,dtype=torch.float64,requires_grad=True)
        d=torch.tensor(.4,dtype=torch.float64,requires_grad=True)
        c=torch.tensor(1.2,dtype=torch.float64,requires_grad=True)
        b=torch.tensor(.1,dtype=torch.float64,requires_grad=True)
        h1=torch.tanh(b); y1=c*h1; prev=torch.tensor(.5,dtype=torch.float64) if tf else y1
        h2=torch.tanh(a*prev+d*h1+b);y2=c*h2;loss=(y2-.8)**2
        gy,gh,ga,gd,gc,gb=torch.autograd.grad(loss,[y1,h1,a,d,c,b],allow_unused=True)
        routes["teacher_forcing" if tf else "free_running"]={"h1":float(h1.detach()),"y1":float(y1.detach()),"h2":float(h2.detach()),"y2":float(y2.detach()),"loss2":float(loss.detach()),"dL2_dy1":None if gy is None else float(gy),"dL2_dh1":float(gh),"parameter_gradients":{"a":float(ga),"d":float(gd),"c":float(gc),"b":float(gb)}}
    return {"frame_clock":{"sample_rate":24000,"hop_samples":300,"window_samples":1200,"n_fft":2048,"linear_bins":1025,"mel_bins":80,"frame_hops_per_second":80},
            "reduction":{"frames":17,"r":3,"steps":6,"last_group_valid_frames":2,"teacher_input_frame_numbers":["GO",3,6,9,12,15]},
            "dropout":{"input":x.tolist(),"keep_probability":.5,"masked_inputs":z.tolist(),"mean_input":z.mean(0).tolist(),"nonlinear_outputs":nonlinear.tolist(),"mean_nonlinear_output":float(nonlinear.mean()),"nonlinear_at_mean_input":float(max(x@np.array([1.,-.25])-.5,0)),"scheduled_sampling_inputs":ss.tolist(),"scheduled_sampling_mean":ss.mean(0).tolist()},
            "feedback":routes}

# %% Reproducible paired synthetic data
VOCAB=["<pad>","A","B","C","D"]; BANDS=8
DURATIONS=np.array([0,2,3,4,2])
PROTOTYPES=np.array([[0]*8]+[(.08+.85*np.exp(-.5*((np.arange(8)-m)/.85)**2)+.12*np.exp(-.5*((np.arange(8)-(7-m))/.65)**2)).tolist() for m in [1.,2.8,4.5,6.]],dtype=np.float32)
def make_example(tokens):
    feats=[]; align=[]
    for j,tok in enumerate(tokens):
        dur=int(DURATIONS[tok])
        for f in range(dur):
            phase=(f+.5)/dur
            row=PROTOTYPES[tok]*(.82+.18*np.sin(np.pi*phase))
            if j and f==0:row=.88*row+.12*PROTOTYPES[tokens[j-1]]
            feats.append(row);align.append(j)
    return {"tokens":list(tokens),"features":np.asarray(feats,dtype=np.float32),"alignment":np.array(align),"text":"".join(VOCAB[x] for x in tokens)}
def make_data():
    rng=np.random.default_rng(2026111402)
    pool=[p for length in range(2,6) for p in product(range(1,5),repeat=length)]
    rng.shuffle(pool)
    long_pool=list(product(range(1,5),repeat=6));rng.shuffle(long_pool)
    return {"train":[make_example(p) for p in pool[:256]],
            "test":[make_example(p) for p in pool[256:320]],
            "long":[make_example(p) for p in long_pool[:48]]}
def batch(rows):
    b=len(rows);n=max(len(r["tokens"]) for r in rows);t=max(len(r["features"]) for r in rows)
    tok=torch.zeros(b,n,dtype=torch.long);y=torch.zeros(b,t,BANDS);lens=[];tlens=[];align=torch.full((b,t),-1,dtype=torch.long)
    for i,r in enumerate(rows):
        ln=len(r["tokens"]);lt=len(r["features"]);tok[i,:ln]=torch.tensor(r["tokens"])
        y[i,:lt]=torch.from_numpy(r["features"]);align[i,:lt]=torch.from_numpy(r["alignment"]);lens.append(ln);tlens.append(lt)
    return tok,torch.tensor(lens),y,torch.tensor(tlens),align

# %% Tiny Tacotron-style model: learned attention, regression and a stop head
class TinyTTS(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(5,12,padding_idx=0)
        self.conv=nn.Conv1d(12,12,3,padding=1)
        self.encoder=nn.GRU(12,12,batch_first=True,bidirectional=True)
        self.prenet1=nn.Linear(8,16);self.prenet2=nn.Linear(16,12)
        self.att_rnn=nn.GRUCell(12+24,24)
        self.memory_key=nn.Linear(24,16,bias=False);self.query=nn.Linear(24,16,bias=False)
        self.location=nn.Conv1d(1,4,3,padding=1,bias=False);self.location_key=nn.Linear(4,16,bias=False)
        self.energy=nn.Linear(16,1,bias=False)
        self.decoder=nn.GRUCell(24+24,24)
        self.frame=nn.Linear(24+24,8);self.stop=nn.Linear(24+24,1)
        self.postnet=nn.Sequential(nn.Conv1d(8,16,3,padding=1),nn.Tanh(),nn.Conv1d(16,8,3,padding=1))
    def encode(self,tokens,lengths):
        e=self.embedding(tokens);c=torch.tanh(self.conv(e.transpose(1,2))).transpose(1,2)
        p=pack_padded_sequence(c,lengths.cpu(),batch_first=True,enforce_sorted=False)
        h,_=self.encoder(p);h,_=pad_packed_sequence(h,batch_first=True,total_length=tokens.shape[1])
        return h
    def forward(self,tokens,lengths,targets=None,max_steps=45,dropout=True):
        mem=self.encode(tokens,lengths);keys=self.memory_key(mem);b,n,_=mem.shape
        h=mem.new_zeros(b,24);dec=h.clone();ctx=mem.new_zeros(b,24)
        cumulative=mem.new_zeros(b,n);prev=mem.new_zeros(b,8)
        mask=torch.arange(n)[None,:]>=lengths[:,None];frames=[];stops=[];weights=[]
        steps=targets.shape[1] if targets is not None else max_steps
        for t in range(steps):
            if targets is not None and t:prev=targets[:,t-1]
            p=F.dropout(F.relu(self.prenet1(prev)),p=.5,training=dropout)
            p=F.dropout(F.relu(self.prenet2(p)),p=.5,training=dropout)
            h=self.att_rnn(torch.cat([p,ctx],1),h)
            loc=self.location(cumulative[:,None,:]).transpose(1,2)
            e=self.energy(torch.tanh(keys+self.query(h)[:,None,:]+self.location_key(loc))).squeeze(-1)
            w=torch.softmax(e.masked_fill(mask,-1e9),-1)
            ctx=torch.bmm(w[:,None,:],mem).squeeze(1);cumulative=cumulative+w
            dec=self.decoder(torch.cat([h,ctx],1),dec);joint=torch.cat([dec,ctx],1)
            prev=self.frame(joint);frames.append(prev);stops.append(self.stop(joint).squeeze(1));weights.append(w)
        raw=torch.stack(frames,1);post=raw+self.postnet(raw.transpose(1,2)).transpose(1,2)
        return raw,post,torch.stack(stops,1),torch.stack(weights,1)

def losses(outputs,y,lengths):
    raw,post,stop,_=outputs
    valid=torch.arange(y.shape[1])[None,:]<lengths[:,None]
    acoustic=(((raw-y)**2+(post-y)**2)*valid[:,:,None]).sum()/(valid.sum()*BANDS)
    stop_target=(torch.arange(y.shape[1])[None,:]>=lengths[:,None]-1).float()
    end=F.binary_cross_entropy_with_logits(stop,stop_target)
    return acoustic+.2*end,acoustic,end

# %% Fixed training schedule and final evaluation
def evaluate(model,rows,seed,teacher=False,dropout=True):
    torch.manual_seed(seed);tok,lens,y,tlens,truth=batch(rows)
    with torch.no_grad():raw,post,stop,att=model(tok,lens,targets=y if teacher else None,max_steps=45,dropout=dropout)
    t=y.shape[1];valid=torch.arange(t)[None,:]<tlens[:,None]
    pre=float((((raw[:,:t]-y)**2)*valid[:,:,None]).sum()/(valid.sum()*BANDS))
    mse=float((((post[:,:t]-y)**2)*valid[:,:,None]).sum()/(valid.sum()*BANDS))
    hit=(torch.sigmoid(stop)>.5);predlen=[]
    for row in hit:
        ix=torch.where(row)[0];predlen.append(int(ix[0])+1 if len(ix) else row.numel())
    # The noncausal postnet is applied again to the sequence ending at the first stop.
    # The decoder remains causal, so these raw prefixes equal an early-stopping run.
    stopped_post=torch.full_like(raw,float("nan"));overlap_sq=0.;overlap_frames=0
    with torch.no_grad():
        for i,length in enumerate(predlen):
            rr=raw[i:i+1,:length]
            pp=rr+model.postnet(rr.transpose(1,2)).transpose(1,2)
            stopped_post[i,:length]=pp[0]
            shared=min(length,int(tlens[i]));overlap_sq+=float(((pp[0,:shared]-y[i,:shared])**2).sum());overlap_frames+=shared
    missing=sum(max(0,int(g)-p) for p,g in zip(predlen,tlens))
    extra=sum(max(0,p-int(g)) for p,g in zip(predlen,tlens))
    exact=sum(p==int(g) for p,g in zip(predlen,tlens))
    aligncorrect=((att[:,:t].argmax(-1)==truth)&valid).sum().item()
    rec={"examples":len(rows),"frames":int(valid.sum()),"fixed_reference_length_raw_mse":pre,
         "fixed_reference_length_post_mse":mse,"stop_exact_count":exact,"stop_length_mae":float(np.mean(np.abs(np.array(predlen)-tlens.numpy()))),
         "attention_argmax_accuracy":aligncorrect/int(valid.sum()),"stopped_post_mse_on_overlap":overlap_sq/(overlap_frames*BANDS),"stopped_overlap_frames":overlap_frames,"missing_frames":missing,"extra_frames":extra,"predicted_lengths":predlen,"reference_lengths":tlens.tolist(),
         "per_example_fixed_reference_length_mse":[float(((post[i,:ll]-y[i,:ll])**2).mean()) for i,ll in enumerate(tlens)]}
    return rec,{"raw":raw.numpy(),"post":post.numpy(),"stopped_post":stopped_post.numpy(),"stop_prob":torch.sigmoid(stop).numpy(),"attention":att.numpy(),"target":y.numpy(),"tokens":tok.numpy(),"token_lengths":lens.numpy(),"feature_lengths":tlens.numpy()}

def train_model(steps=1600):
    torch.manual_seed(2026111403);data=make_data();model=TinyTTS();opt=torch.optim.Adam(model.parameters(),lr=.003)
    rng=np.random.default_rng(2026111404);trace=[];started=time.perf_counter()
    for step in range(1,steps+1):
        rows=[data["train"][i] for i in rng.choice(len(data["train"]),32,replace=False)]
        tok,lens,y,tlens,_=batch(rows);outputs=model(tok,lens,targets=y,dropout=True)
        loss,acoustic,end=losses(outputs,y,tlens);opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if step==1 or step%100==0 or step==steps:
            trace.append({"step":step,"total":float(loss.detach()),"acoustic":float(acoustic.detach()),"stop_bce":float(end.detach())})
    model.eval();torch.save(model.state_dict(),OUT/"tiny-tts-weights.pt")
    groups={name:sum(p.numel() for p in mod.parameters()) for name,mod in model.named_children()}
    report={"steps":steps,"training_seconds":time.perf_counter()-started,"parameters":sum(groups.values()),"parameter_groups":groups,"trace":trace,"data":{"train":256,"test":64,"long":48,"train_token_lengths":[2,5],"long_token_length":6,"train_test_text_overlap":0},"evaluation":{}}
    for split in ["train","test","long"]:
        for mode,teacher,drop in [("teacher",True,True),("free_dropout",False,True),("free_no_dropout",False,False)]:
            rec,arr=evaluate(model,data[split],2026111410,teacher,drop)
            report["evaluation"][split+"_"+mode]=rec
            if split=="test":np.savez(OUT/(mode+"-test.npz"),**arr)
    report["dropout_repeats"]=[]
    for seed in range(2026111420,2026111425):
        rec,_=evaluate(model,data["test"],seed,False,True)
        report["dropout_repeats"].append({"seed":seed,**{k:rec[k] for k in ["fixed_reference_length_post_mse","stop_exact_count","stop_length_mae","attention_argmax_accuracy"]}})
    save_json("data.json",{k:[{"text":r["text"],"tokens":r["tokens"],"features":r["features"].tolist(),"alignment":r["alignment"].tolist()} for r in rows] for k,rows in data.items()})
    # A fixed index, declared before inspecting outputs.
    report["illustration_test_index"]=5
    save_json("training.json",report)
    return report

# %% A small feature-distribution mismatch with the same regression target
def mismatch_demo():
    rng=np.random.default_rng(2026111405);x=rng.normal(size=(400,2));xt=rng.normal(size=(200,2))
    transform=np.array([[.7,.15],[0.,.5]]);offset=np.array([.2,-.1])
    pred=x@transform+offset;predt=xt@transform+offset
    target=x@np.array([1.2,-.8])+.3;targett=xt@np.array([1.2,-.8])+.3
    design=lambda a:np.c_[a,np.ones(len(a))]
    ws={k:np.linalg.lstsq(design(z),target,rcond=None)[0] for k,z in [("original",x),("predicted",pred)]}
    table={train:{test:float(np.mean((design(z)@w-targett)**2)) for test,z in [("original",xt),("predicted",predt)]} for train,w in ws.items()}
    np.savez(OUT/"mismatch-data.npz",train_original=x,train_predicted=pred,train_target=target,test_original=xt,test_predicted=predt,test_target=targett)
    return {"weights":{k:v.tolist() for k,v in ws.items()},"mse":table,"transform":transform.tolist(),"offset":offset.tolist(),"target_weights":[1.2,-.8,.3],"parameters_per_regressor":3}

# %% Figures from stored outputs
def make_figures(results):
    c=results["cbhg"];m=results["mechanisms"];t=results["training"]
    arr=np.load(OUT/"cbhg-arrays.npz")
    fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    for ax,key in zip(axes,["input","bank","output"]):
        im=ax.imshow(arr[key][0].T,aspect="auto",cmap="coolwarm");ax.set(title=key+" "+str(tuple(arr[key].shape)),xlabel="Text position",ylabel="Feature");fig.colorbar(im,ax=ax,shrink=.7)
    fig.suptitle("CBHG dimension probe: all seven text positions are preserved");fig.tight_layout();savefig(fig,"01-cbhg")
    dd=m["dropout"];fig,axes=plt.subplots(1,2,figsize=(10,4))
    z=np.array(dd["masked_inputs"]);axes[0].bar(np.arange(4)-.16,z[:,0],width=.32,label="feature 1");axes[0].bar(np.arange(4)+.16,z[:,1],width=.32,label="feature 2");axes[0].set(xticks=range(4),xticklabels=["00","01","10","11"],xlabel="Keep mask",ylabel="Scaled input");axes[0].legend()
    axes[1].bar(["dropout average","network at mean"],[dd["mean_nonlinear_output"],dd["nonlinear_at_mean_input"]],color=COLORS[:2]);axes[1].set(ylabel="ReLU output",title="Nonlinearity changes the result");fig.tight_layout();savefig(fig,"02-dropout")
    fig,ax=plt.subplots(figsize=(7,4));routes=m["feedback"]
    vals=[[0 if r["dL2_dy1"] is None else r["dL2_dy1"],r["dL2_dh1"]] for r in routes.values()]
    for i,(name,v) in enumerate(zip(routes,vals)):ax.bar(np.arange(2)+(i-.5)*.32,v,width=.32,label=name,color=COLORS[i])
    ax.set(xticks=[0,1],xticklabels=["gradient to previous prediction","gradient to recurrent state"],ylabel="Derivative of step-2 loss");ax.axhline(0,color="#666",lw=.7);ax.legend();fig.tight_layout();savefig(fig,"03-feedback-gradients")
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for key in ["acoustic","stop_bce"]:axes[0].plot([r["step"] for r in t["trace"]],[r[key] for r in t["trace"]],label=key)
    axes[0].set(yscale="log",xlabel="Adam update",ylabel="Training minibatch loss");axes[0].legend()
    modes=["teacher","free_dropout","free_no_dropout"];v=[t["evaluation"]["test_"+k]["fixed_reference_length_post_mse"] for k in modes]
    axes[1].bar(["teacher + dropout","free + dropout","free, no dropout"],v,color=COLORS[:3]);axes[1].tick_params(axis="x",labelrotation=15);axes[1].set(ylabel="MSE on reference frame span",title="64 unseen test strings");fig.tight_layout();savefig(fig,"04-training")
    idx=t["illustration_test_index"];datasets={k:np.load(OUT/(k+"-test.npz")) for k in modes}
    base=datasets["free_dropout"];length=int(base["feature_lengths"][idx]);n=int(base["token_lengths"][idx]);text="".join(VOCAB[x] for x in base["tokens"][idx,:n])
    fig,axes=plt.subplots(4,1,figsize=(11,8),sharex=True,layout="constrained")
    tensors=[base["target"][idx,:length]]+[datasets[k]["stopped_post"][idx,:length] for k in modes]
    for ax,label,a in zip(axes,["target"]+modes,tensors):
        im=ax.imshow(a.T,aspect="auto",origin="lower",vmin=0,vmax=1.1,cmap="magma")
        ax.set_ylabel(label+"\nFeature band",rotation=0,labelpad=63)
    axes[-1].set_xlabel("Frame (index from 0)");fig.suptitle(f"Fixed test index {idx}: {text}; postnet applied after first stop")
    fig.colorbar(im,ax=axes,label="Synthetic feature energy",shrink=.88,pad=.02)
    savefig(fig,"05-features")
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True,layout="constrained")
    for ax,k in zip(axes,modes):
        a=datasets[k]["attention"][idx,:length,:n];im=ax.imshow(a.T,aspect="auto",origin="lower",vmin=0,vmax=1,cmap="Blues");ax.set(title=k,xlabel="Decoder frame",yticks=range(n),yticklabels=list(text))
    axes[0].set_ylabel("Text position");fig.colorbar(im,ax=axes,label="Attention weight",shrink=.85,pad=.02);savefig(fig,"06-attention")
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for i,k in enumerate(modes[1:]):
        a=datasets[k]["stop_prob"][idx];axes[0].plot(np.arange(1,len(a)+1),a,label=k,color=COLORS[i])
    axes[0].axhline(.5,color="#666",ls=":");axes[0].axvline(length,color="black",ls="--",label="reference end");axes[0].set(xlabel="Generated frame (from 1)",ylabel="Stop probability",ylim=(0,1.03));axes[0].legend()
    rec=t["evaluation"]["test_free_dropout"];axes[1].scatter(rec["reference_lengths"],rec["predicted_lengths"],alpha=.5,color=COLORS[0]);lo=0;hi=max(rec["predicted_lengths"]+rec["reference_lengths"])+1;axes[1].plot([lo,hi],[lo,hi],color="#555",ls="--");axes[1].set(xlabel="Reference length",ylabel="First stop > 0.5",title="64 test strings, one fixed dropout draw");fig.tight_layout();savefig(fig,"07-stopping")
    mm=results["mismatch"]["mse"];keys=["original","predicted"];mat=np.array([[mm[a][b] for b in keys] for a in keys])
    fig,ax=plt.subplots(figsize=(6,4));im=ax.imshow(mat,cmap="YlOrBr",vmin=0)
    for i,j in product(range(2),repeat=2):ax.text(j,i,f"{mat[i,j]:.6f}",ha="center",va="center",color="white" if mat[i,j]>mat.max()/2 else "black")
    ax.set(xticks=[0,1],xticklabels=keys,yticks=[0,1],yticklabels=keys,xlabel="Test features",ylabel="Training features",title="Same targets, two feature distributions");fig.colorbar(im,ax=ax,label="MSE");fig.tight_layout();savefig(fig,"08-feature-mismatch")
    return [p.as_posix() for p in sorted(FIG.glob("*.png"))]

# %% Run
def run(steps=1600):
    result={"lesson":"tts-tacotron-2020","cbhg":cbhg_demo(),"mechanisms":local_mechanisms(),
            "training":train_model(steps),"mismatch":mismatch_demo()}
    result["plots"]=make_figures(result);save_json("results.json",result)
    print(json.dumps({"parameters":result["training"]["parameters"],"steps":steps,"training_seconds":result["training"]["training_seconds"],"test":{k:v for k,v in result["training"]["evaluation"].items() if k.startswith("test_")},"plots":len(result["plots"])},ensure_ascii=False),flush=True)
    return result
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--steps",type=int,default=1600)
    run(parser.parse_args().steps)
