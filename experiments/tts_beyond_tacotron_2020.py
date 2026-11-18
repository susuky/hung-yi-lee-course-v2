"""Duration expansion, style tokens and ASR feedback from DLHLP 2020 TTS.
All training uses generated eight-band targets, fixed seeds and CPU.
"""
# %% Setup
from pathlib import Path
from itertools import product
import json, math, time, argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
torch.set_num_threads(1)
OUT=Path("experiments/output/tts-beyond-tacotron-2020")
FIG=Path("assets/diagrams/tts-beyond-tacotron-2020")
OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
COLORS=["#176b8c","#d07128","#35836a","#8b5b9c"]
def jsave(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def figsave(fig,name):
    fig.savefig(FIG/(name+".png"),dpi=155,bbox_inches="tight");plt.close(fig)

# %% Guided attention, focus rate and rounded lengths
def alignment_examples():
    n,t,g=3,6,.2
    W=1-np.exp(-((np.arange(1,t+1)[:,None]/t-np.arange(1,n+1)[None,:]/n)**2)/(2*g*g))
    labels=np.array([0,0,1,1,1,2]);good=np.full((t,n),.1);good[np.arange(t),labels]=.8
    stuck=np.tile([.99,.005,.005],(t,1));uniform=np.full((t,n),1/n)
    E=torch.zeros(t,n,dtype=torch.float64,requires_grad=True);wt=torch.from_numpy(W)
    loss=(torch.softmax(E,-1)*wt).mean();grad=torch.autograd.grad(loss,E)[0]
    after=torch.softmax(E-8*grad,-1).detach().numpy()
    reports={}
    for name,A in [("good",good),("stuck",stuck),("uniform",uniform),("one_gradient_step",after)]:
        reports[name]={"focus_rate":float(A.max(1).mean()),"guided_loss":float((A*W).mean()),
                       "argmax_durations":np.bincount(A.argmax(1),minlength=n).tolist()}
    # Half-up rounding is declared here, because integer expansion depends on the convention.
    d=np.array([2,3,1]);scales={}
    for alpha in [.5,1.,1.3]:
        scaled=np.floor(alpha*d+.5).astype(int)
        scales[str(alpha)]={"durations":scaled.tolist(),"length":int(scaled.sum()),
                            "frame_token_indices":np.repeat(np.arange(3),scaled).tolist()}
    duration=torch.tensor([2.,3.,1.],requires_grad=True)
    emb=torch.tensor([[1.,0.],[0.,1.],[1.,1.]],requires_grad=True)
    expanded=torch.repeat_interleave(emb,torch.round(duration).long(),dim=0)
    mel_loss=(expanded**2).sum()
    ge,gd=torch.autograd.grad(mel_loss,[emb,duration],allow_unused=True)
    log_prediction=torch.tensor([.5,.9,.2],requires_grad=True)
    dl=((log_prediction-torch.log(torch.tensor([2.,3.,1.])))**2).mean()
    dgrad=torch.autograd.grad(dl,log_prediction)[0]
    np.savez(OUT/"alignment.npz",penalty=W,good=good,stuck=stuck,uniform=uniform,after=after,energy_gradient=grad.numpy())
    return {"N":n,"T":t,"g":g,"index_convention":"n=1..N, t=1..T; arrays are T x N",
            "guided_loss_normalization":"mean over all T*N cells","reports":reports,
            "energy_step_learning_rate":8,"base_durations":d.tolist(),"speed_scales":scales,
            "rounding":"floor(alpha*d + 0.5); no minimum-duration clamp in this hand example",
            "gradient_routes":{"mel_loss":float(mel_loss.detach()),"embedding_gradient":ge.tolist(),
              "duration_gradient_through_integer_repeat":None if gd is None else gd.tolist(),
              "duration_log_mse":float(dl.detach()),"duration_log_prediction_gradient":dgrad.tolist()}}

# %% Synthetic text, local-context durations and style-conditioned features
VOCAB=["<pad>","A","B","C","D"];BANDS=8
PROTO=np.array([[0]*8]+[(.08+.85*np.exp(-.5*((np.arange(8)-m)/.85)**2)).tolist() for m in [1.,2.8,4.5,6.]],dtype=np.float32)
def make_row(tokens,style):
    tokens=list(tokens);prev=[0]+tokens[:-1]
    durations=[2+(a+b)%3 for a,b in zip(tokens,prev)]
    feats=[];phases=[];owner=[]
    for j,(tok,dur) in enumerate(zip(tokens,durations)):
        for f in range(dur):
            phase=(f+.5)/dur
            y=PROTO[tok]*(.82+.18*np.sin(np.pi*phase))*(1+.18*style[0])
            y=y+.08*style[1]*np.linspace(-1,1,BANDS)
            feats.append(y);phases.append(phase);owner.append(j)
    return {"tokens":tokens,"prev":prev,"durations":durations,"style":list(style),
      "features":np.asarray(feats,dtype=np.float32),"phase":np.asarray(phases,dtype=np.float32),
      "owner":np.asarray(owner),"text":"".join(VOCAB[k] for k in tokens)}
def make_data():
    rng=np.random.default_rng(2026111501)
    pool=[p for length in range(2,6) for p in product(range(1,5),repeat=length)];rng.shuffle(pool)
    train=[make_row(p,rng.uniform(-.7,.7,2)) for p in pool[:256]]
    test=[make_row(p,rng.uniform(-.7,.7,2)) for p in pool[256:320]]
    return {"train":train,"test":test}
def collate(rows):
    cur=[];prev=[];dur=[];phase=[];owner=[];styles=[];target=[]
    offset=0
    for r in rows:
        cur.extend(r["tokens"]);prev.extend(r["prev"]);dur.extend(r["durations"])
        phase.extend(r["phase"]);owner.extend(r["owner"]+offset)
        styles.extend([r["style"]]*len(r["phase"]));target.extend(r["features"])
        offset+=len(r["tokens"])
    return (torch.tensor(cur),torch.tensor(prev),torch.tensor(dur,dtype=torch.float32),
            torch.tensor(np.asarray(phase,dtype=np.float32))[:,None],torch.tensor(np.asarray(owner)),
            torch.tensor(np.asarray(styles,dtype=np.float32)),torch.tensor(np.asarray(target,dtype=np.float32)))

# %% A trained duration predictor and a parallel feature decoder
class TinyDurationTTS(nn.Module):
    def __init__(self):
        super().__init__();self.current=nn.Embedding(5,8,padding_idx=0);self.previous=nn.Embedding(5,4,padding_idx=0)
        self.duration=nn.Sequential(nn.Linear(12,16),nn.Tanh(),nn.Linear(16,1))
        self.decoder=nn.Sequential(nn.Linear(11,24),nn.Tanh(),nn.Linear(24,8))
    def token_features(self,cur,prev):
        h=self.current(cur);ld=self.duration(torch.cat([h,self.previous(prev)],-1)).squeeze(-1);return h,ld
    def forward(self,cur,prev,phase,owner,style):
        h,ld=self.token_features(cur,prev)
        y=self.decoder(torch.cat([h[owner],phase,style],-1));return y,ld
    def synthesize(self,tokens,style,alpha=1.):
        cur=torch.tensor(tokens);prev=torch.tensor([0]+list(tokens[:-1]));h,ld=self.token_features(cur,prev)
        # This toy uses a one-frame minimum. Zero-duration punctuation is outside its vocabulary.
        durations=torch.floor(alpha*torch.exp(ld)+.5).long().clamp_min(1)
        owner=torch.repeat_interleave(torch.arange(len(tokens)),durations)
        phases=torch.cat([(torch.arange(int(d))+.5)/int(d) for d in durations])[:,None]
        st=torch.tensor(style,dtype=torch.float32)[None,:].expand(len(owner),-1)
        y=self.decoder(torch.cat([h[owner],phases,st],-1));return y,durations,ld
def evaluate_duration(model,rows):
    duration_abs=[];correct=0;tokens=0;total_sq=0.;total_values=0;sentence_ok=0;records=[]
    with torch.no_grad():
        for r in rows:
            y,d,ld=model.synthesize(r["tokens"],r["style"])
            truth=np.array(r["durations"]);dp=d.numpy();exact=np.array_equal(dp,truth)
            correct+=int((dp==truth).sum());tokens+=len(truth);sentence_ok+=int(exact)
            duration_abs.extend(abs(dp-truth));shared=min(len(y),len(r["features"]))
            sq=float(((y[:shared]-torch.from_numpy(r["features"][:shared]))**2).sum())
            total_sq+=sq;total_values+=shared*BANDS
            records.append({"text":r["text"],"reference_duration":truth.tolist(),"predicted_duration":dp.tolist(),
              "log_duration":ld.tolist(),"reference_length":len(r["features"]),"predicted_length":len(y),
              "overlap_mse":sq/(shared*BANDS),"missing_frames":max(0,len(r["features"])-len(y)),
              "extra_frames":max(0,len(y)-len(r["features"]))})
    return {"examples":len(rows),"phonemes":tokens,"duration_exact_tokens":correct,"all_durations_exact_sentences":sentence_ok,
            "duration_mae":float(np.mean(duration_abs)),"feature_mse_on_overlap":total_sq/total_values,
            "missing_frames":sum(r["missing_frames"] for r in records),"extra_frames":sum(r["extra_frames"] for r in records),
            "records":records}
def train_duration(steps=1200):
    torch.manual_seed(2026111502);model=TinyDurationTTS();data=make_data();rng=np.random.default_rng(2026111503)
    opt=torch.optim.Adam(model.parameters(),lr=.008);trace=[];started=time.perf_counter()
    for step in range(1,steps+1):
        rows=[data["train"][i] for i in rng.choice(256,32,replace=False)]
        cur,prev,dur,phase,owner,style,y=collate(rows)
        pred,ld=model(cur,prev,phase,owner,style)
        mel=F.mse_loss(pred,y);d_loss=F.mse_loss(ld,torch.log(dur));loss=mel+d_loss
        opt.zero_grad();loss.backward();opt.step()
        if step==1 or step%100==0 or step==steps:
            trace.append({"step":step,"feature_mse":float(mel.detach()),"log_duration_mse":float(d_loss.detach())})
    model.eval();torch.save(model.state_dict(),OUT/"duration-weights.pt")
    groups={k:sum(p.numel() for p in v.parameters()) for k,v in model.named_children()}
    reports={k:evaluate_duration(model,v) for k,v in data.items()}
    idx=5;r=data["test"][idx];demo={}
    with torch.no_grad():
        for alpha in [.5,1.,1.3]:
            y,d,ld=model.synthesize(r["tokens"],r["style"],alpha)
            demo[str(alpha)]={"features":y.tolist(),"duration":d.tolist(),"length":len(y)}
    train_contexts={(p,t) for r in data["train"] for p,t in zip(r["prev"],r["tokens"])}
    test_contexts={(p,t) for r in data["test"] for p,t in zip(r["prev"],r["tokens"])}
    jsave("duration-data.json",{k:[{a:(v.tolist() if isinstance(v,np.ndarray) else v) for a,v in r.items()} for r in rows] for k,rows in data.items()})
    result={"steps":steps,"seconds":time.perf_counter()-started,"parameters":sum(groups.values()),"parameter_groups":groups,
      "trace":trace,"evaluation":reports,"train_test_text_overlap":0,"unseen_test_local_contexts":len(test_contexts-train_contexts),
      "illustration_test_index":idx,"illustration_text":r["text"],"illustration_style":r["style"],
      "illustration_target":r["features"].tolist(),"illustration_reference_duration":r["durations"],"speed_demo":demo,
      "architecture_note":"Explicit within-phoneme phase, two continuous style coordinates and a local previous-token feature; this is a small duration-expansion model."}
    jsave("duration-training.json",result);return result

# %% A learned style dictionary with no named style labels
class TinyGST(nn.Module):
    def __init__(self):
        super().__init__();self.tokens=nn.Parameter(torch.randn(4,2)*.2)
        self.query=nn.Linear(2,6,bias=False);self.key=nn.Linear(2,6,bias=False);self.energy=nn.Linear(6,1,bias=False)
    def forward(self,reference):
        values=torch.tanh(self.tokens);e=self.energy(torch.tanh(self.query(reference)[:,None,:]+self.key(values)[None,:,:])).squeeze(-1)
        w=torch.softmax(e,-1);return w@values,w,values
def train_gst(steps=1600):
    torch.manual_seed(2026111504);model=TinyGST();rng=np.random.default_rng(2026111505)
    train=torch.tensor(rng.uniform(-.6,.6,(512,2)),dtype=torch.float32)
    test=torch.tensor(rng.uniform(-.6,.6,(128,2)),dtype=torch.float32)
    opt=torch.optim.Adam(model.parameters(),lr=.02);trace=[]
    for step in range(1,steps+1):
        pred,_,_=model(train);loss=F.mse_loss(pred,train);opt.zero_grad();loss.backward();opt.step()
        if step==1 or step%100==0 or step==steps:trace.append({"step":step,"mse":float(loss.detach())})
    refs=torch.tensor([[.5,0],[0,.5],[-.5,0],[0,-.5],[.25,-.25]])
    with torch.no_grad():
        pred,w,tokens=model(refs);tp,tw,_=model(test);trp,_,_=model(train)
        perm=torch.tensor([2,0,3,1]);permuted=w[:,perm]@tokens[perm]
    torch.save(model.state_dict(),OUT/"gst-weights.pt")
    np.savez(OUT/"gst-arrays.npz",train=train.numpy(),test=test.numpy(),test_pred=tp.numpy(),
             test_weights=tw.numpy(),reference=refs.numpy(),prediction=pred.numpy(),weights=w.numpy(),tokens=tokens.numpy())
    hand_tokens=np.array([[-1,0],[0,1],[1,0],[0,-1.]])
    hand_weights=np.array([.2,.1,.3,.4])
    result={"steps":steps,"parameters":sum(p.numel() for p in model.parameters()),"trace":trace,
       "train_mse":float(F.mse_loss(trp,train)),"test_mse":float(F.mse_loss(tp,test)),
       "tokens":tokens.tolist(),"probe_reference":refs.tolist(),"probe_prediction":pred.tolist(),"probe_weights":w.tolist(),
       "permutation_max_abs_difference":float((permuted-pred).abs().max()),
       "hand_tokens":hand_tokens.tolist(),"hand_weights":hand_weights.tolist(),"hand_style":(hand_weights@hand_tokens).tolist(),
       "data":"Two supplied continuous reference statistics; 512 train / 128 independent test references, uniform in [-0.6,0.6]^2."}
    jsave("gst-training.json",result);return result

# %% Paired reconstruction and crossed-reference ASR feedback
def content_feedback():
    content=torch.tensor([-1.,1.,-1.,1.],dtype=torch.float64);style=torch.tensor([-.5,-.5,.5,.5],dtype=torch.float64)
    target=(content>0).long();alpha=nn.Parameter(torch.tensor(0.,dtype=torch.float64))
    asr=nn.Linear(2,2,bias=False).double()
    with torch.no_grad():asr.weight.copy_(torch.tensor([[-1.,0.],[1.,0.]],dtype=torch.float64))
    asr.weight.requires_grad_(False)
    def generated(reference):
        return torch.stack([alpha*content+(1-alpha)*reference,style],1)
    def record(step):
        z=generated(-content);loss=F.cross_entropy(asr(z),target)
        return {"step":step,"alpha":float(alpha.detach()),"asr_ce":float(loss.detach()),
                "content_mse":float(((z[:,0]-content)**2).mean().detach()),
                "recognized_correct":int((asr(z).argmax(-1)==target).sum())}
    paired=generated(content);paired_mse=((paired[:,0]-content)**2).mean()
    paired_grad=torch.autograd.grad(paired_mse,alpha)[0]
    crossed=generated(-content);loss=F.cross_entropy(asr(crossed),target)
    first_grad=torch.autograd.grad(loss,alpha)[0]
    detached=generated(-content).detach().requires_grad_(True)
    detached_loss=F.cross_entropy(asr(detached),target)
    broken_grad=torch.autograd.grad(detached_loss,alpha,allow_unused=True)[0]
    opt=torch.optim.SGD([alpha],lr=.1);trace=[record(0)]
    for step in range(1,21):
        loss=F.cross_entropy(asr(generated(-content)),target);opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():alpha.clamp_(0,1)
        trace.append(record(step))
    return {"trainable_parameters":1,"fixed_asr_weights":asr.weight.tolist(),
      "paired_content_mse_at_all_alpha":0.,"paired_alpha_gradient":float(paired_grad),
      "crossed_alpha_gradient_at_zero":float(first_grad),"detached_generator_gradient":None if broken_grad is None else float(broken_grad),
      "learning_rate":.1,"constraint":"project alpha into [0,1] after each SGD step",
      "trace":trace,"asr_parameter_gradient":None if asr.weight.grad is None else asr.weight.grad.tolist()}

# %% Attention consistency in row-normalized notation
def attention_cycle():
    owners=np.array([0,0,1,1,1,2]);S=np.eye(3)[owners] # T x N, each output frame attends to text.
    R=np.array([(owners==n)/(owners==n).sum() for n in range(3)]) # N x T, each character attends to its frames.
    wrong=R[[1,0,2]];uniform=np.ones_like(R)/6
    results={}
    arrays={"tts":S,"asr":R,"wrong_asr":wrong,"uniform_asr":uniform}
    for name,a in [("aligned",R),("swapped",wrong),("uniform",uniform)]:
        C=a@S;arrays[name+"_cycle"]=C
        results[name]={"cycle":C.tolist(),"squared_frobenius_loss":float(((np.eye(3)-C)**2).sum())}
    np.savez(OUT/"cycle.npz",**arrays)
    return {"notation":"S=TTS T x N, R=ASR N x T, cycle=R@S. Paper uses column attention, so its product is the transpose.",
            "frames":6,"characters":3,"examples":results}

# %% Figures
def make_figures(r):
    a=np.load(OUT/"alignment.npz");fig,axes=plt.subplots(1,3,figsize=(11,3.5))
    for ax,key in zip(axes,["penalty","uniform","after"]):
        im=ax.imshow(a[key].T,aspect="auto",origin="lower",cmap="Blues");ax.set(title=key,xlabel="Frame (index from 0)",ylabel="Text position");fig.colorbar(im,ax=ax,shrink=.7)
    fig.suptitle("Guided attention: one energy update lowers the diagonal penalty");fig.tight_layout();figsave(fig,"01-guided-attention")
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,key in zip(axes,["good","stuck"]):
        ax.imshow(a[key].T,aspect="auto",origin="lower",vmin=0,vmax=1,cmap="Blues")
        rep=r["alignment"]["reports"][key]
        ax.set(title=f"{key}: focus={rep['focus_rate']:.2f}, durations={rep['argmax_durations']}",xlabel="Frame",ylabel="Text position")
    fig.tight_layout();figsave(fig,"02-focus-counterexample")
    fig,axes=plt.subplots(3,1,figsize=(10,4))
    for ax,(scale,x) in zip(axes,r["alignment"]["speed_scales"].items()):
        row=np.array(x["frame_token_indices"])[None,:];ax.imshow(row,aspect="auto",vmin=0,vmax=2,cmap="viridis")
        ax.set(yticks=[],title=f"alpha={scale}: durations {x['durations']}, total {x['length']} frames",xticks=range(row.shape[1]))
    fig.tight_layout();figsave(fig,"03-length-regulator")
    d=r["duration"];fig,axes=plt.subplots(1,2,figsize=(10,4))
    for key in ["feature_mse","log_duration_mse"]:axes[0].plot([x["step"] for x in d["trace"]],[x[key] for x in d["trace"]],label=key)
    axes[0].set(yscale="log",xlabel="Adam update",ylabel="Training minibatch loss");axes[0].legend()
    rec=d["evaluation"]["test"];truth=[v for x in rec["records"] for v in x["reference_duration"]];pred=[v for x in rec["records"] for v in x["predicted_duration"]]
    axes[1].scatter(truth,pred,alpha=.15);axes[1].plot([1.5,4.5],[1.5,4.5],ls="--",color="#666");axes[1].set(xlabel="Reference duration",ylabel="Rounded predicted duration",title=f"{rec['duration_exact_tokens']}/{rec['phonemes']} test tokens exact")
    fig.tight_layout();figsave(fig,"04-duration-training")
    fig,axes=plt.subplots(4,1,figsize=(10,7))
    images=[np.array(d["illustration_target"])]+[np.array(x["features"]) for x in d["speed_demo"].values()]
    labels=["reference"]+[f"alpha={alpha}" for alpha in d["speed_demo"]]
    for ax,y,label in zip(axes,images,labels):
        ax.imshow(y.T,origin="lower",aspect="auto",vmin=-.1,vmax=1.1,cmap="magma");ax.set_ylabel(label,rotation=0,labelpad=35)
    axes[-1].set_xlabel("Frame (each panel has its own length)")
    fig.suptitle(f"Fixed test index {d['illustration_test_index']}: {d['illustration_text']}");fig.tight_layout();figsave(fig,"05-speed-features")
    gst=r["gst"];fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    pts=np.array(gst["tokens"]);refs=np.array(gst["probe_reference"]);pr=np.array(gst["probe_prediction"])
    axes[0].scatter(pts[:,0],pts[:,1],marker="s",s=90,label="learned tokens");axes[0].scatter(refs[:,0],refs[:,1],marker="x",s=70,label="reference")
    axes[0].scatter(pr[:,0],pr[:,1],facecolors="none",edgecolors=COLORS[1],s=90,label="weighted sum")
    for i,(x,y) in enumerate(pts):
        if i not in [1,2]:axes[0].text(x+.03,y,str(i))
    axes[0].annotate("1, 2",xy=pts[[1,2]].mean(0),xytext=(.1,.84),arrowprops={"arrowstyle":"->","color":"#444"})
    axes[0].set(xlim=(-1.1,1.1),ylim=(-1.1,1.1),aspect="equal",xlabel="Statistic 1",ylabel="Statistic 2");axes[0].legend(loc="lower center",fontsize=8)
    axes[1].imshow(gst["probe_weights"],vmin=0,vmax=1,cmap="Blues",aspect="auto");axes[1].set(xlabel="Style token",ylabel="Reference probe",xticks=range(4),yticks=range(5),title="Weights learned without named styles")
    fig.tight_layout();figsave(fig,"06-style-tokens")
    fb=r["feedback"];tr=fb["trace"];fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot([x["step"] for x in tr],[x["alpha"] for x in tr],color=COLORS[0]);axes[0].set(xlabel="Projected SGD update",ylabel="Weight on supplied text",ylim=(-.05,1.05))
    for key in ["asr_ce","content_mse"]:axes[1].plot([x["step"] for x in tr],[x[key] for x in tr],label=key)
    axes[1].set(xlabel="Projected SGD update",ylabel="Loss on crossed references");axes[1].legend();fig.tight_layout();figsave(fig,"07-content-feedback")
    fig,axes=plt.subplots(1,3,figsize=(10,3.5))
    for ax,(name,x) in zip(axes,r["cycle"]["examples"].items()):
        C=np.array(x["cycle"]);ax.imshow(C,vmin=0,vmax=1,cmap="Blues")
        for i,j in product(range(3),repeat=2):ax.text(j,i,f"{C[i,j]:.2f}",ha="center",va="center",color="white" if C[i,j]>.5 else "black")
        ax.set(title=f"{name}: loss={x['squared_frobenius_loss']:.3f}",xlabel="TTS text position",ylabel="ASR character",xticks=range(3),yticks=range(3))
    fig.tight_layout();figsave(fig,"08-attention-cycle")
    return [p.as_posix() for p in sorted(FIG.glob("*.png"))]

# %% Run
def run(duration_steps=1200,gst_steps=1600):
    r={"lesson":"tts-beyond-tacotron-2020","alignment":alignment_examples(),
       "duration":train_duration(duration_steps),"gst":train_gst(gst_steps),
       "feedback":content_feedback(),"cycle":attention_cycle()}
    r["plots"]=make_figures(r);jsave("results.json",r)
    print(json.dumps({"duration_parameters":r["duration"]["parameters"],"duration_seconds":r["duration"]["seconds"],
      "test":{k:v for k,v in r["duration"]["evaluation"]["test"].items() if k!="records"},
      "gst_parameters":r["gst"]["parameters"],"gst_test_mse":r["gst"]["test_mse"],
      "asr_first_gradient":r["feedback"]["crossed_alpha_gradient_at_zero"],"plots":len(r["plots"])},ensure_ascii=False),flush=True)
    return r
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--duration-steps",type=int,default=1200);parser.add_argument("--gst-steps",type=int,default=1600)
    args=parser.parse_args();run(args.duration_steps,args.gst_steps)
