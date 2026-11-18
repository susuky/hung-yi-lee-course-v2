"""Lecture 3: CTC paths, a trained causal encoder, RNN-T and MoChA.
Run from the project root with .qa/torch-env/Scripts/python.exe.
All plotted numbers are computed here. Synthetic pulses carry whole-string labels.
"""
from pathlib import Path
from collections import defaultdict
from itertools import product
import json
import math
import time
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/asr-ctc-transducers-2020"
FIG = ROOT / "assets/diagrams/asr-ctc-transducers-2020"
TOKENS = ["blank", "A", "B"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 120})

def plain(value):
    if isinstance(value, (np.ndarray, torch.Tensor)):
        return value.detach().cpu().tolist() if isinstance(value, torch.Tensor) else value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value

def save_json(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(plain(value), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def savefig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def collapse(path):
    """Merge adjacent repeats BEFORE deleting blank=0."""
    merged = [int(v) for i, v in enumerate(path) if i == 0 or v != path[i-1]]
    return tuple(v for v in merged if v != 0)

def label(seq):
    return "".join(TOKENS[int(x)] for x in seq) or "(empty)"

def path_label(seq):
    return " ".join("-" if x == 0 else TOKENS[x] for x in seq)

def enumerate_ctc(prob):
    masses = defaultdict(float)
    paths = []
    for path in product(range(prob.shape[1]), repeat=len(prob)):
        mass = math.prod(prob[t, c] for t, c in enumerate(path))
        target = collapse(path)
        masses[target] += mass
        paths.append({"path": path, "target": target, "probability": mass})
    return dict(masses), paths

def forward_ctc(prob, target):
    extended = [0]
    for y in target:
        extended += [int(y), 0]
    alpha = np.zeros((len(prob), len(extended)), dtype=np.float64)
    alpha[0, 0] = prob[0, 0]
    if len(extended) > 1:
        alpha[0, 1] = prob[0, extended[1]]
    for t in range(1, len(prob)):
        for s, token in enumerate(extended):
            incoming = alpha[t-1, s]
            if s:
                incoming += alpha[t-1, s-1]
            if s >= 2 and token != 0 and token != extended[s-2]:
                incoming += alpha[t-1, s-2]
            alpha[t, s] = incoming * prob[t, token]
    total = alpha[-1, -1] + (alpha[-1, -2] if len(extended) > 1 else 0)
    return total, alpha, extended

def prefix_beam(prob, width):
    beams = {(): (1.0, 0.0)}
    history = []
    for frame in prob:
        new = defaultdict(lambda: [0.0, 0.0])
        for pref, (pb, pn) in beams.items():
            new[pref][0] += (pb + pn) * float(frame[0])
            for c in range(1, len(frame)):
                mass = float(frame[c])
                if pref and c == pref[-1]:
                    new[pref][1] += pn * mass
                    new[pref + (c,)][1] += pb * mass
                else:
                    new[pref + (c,)][1] += (pb + pn) * mass
        ranking = sorted(new.items(), key=lambda x: (-sum(x[1]), x[0]))[:width]
        beams = {p: tuple(v) for p, v in ranking}
        history.append([{"prefix": label(p), "p_blank": v[0], "p_nonblank": v[1],
                         "probability": sum(v)} for p, v in ranking])
    return next(iter(beams)), history

def ctc_hand_example():
    prob = np.array([[.1, .6, .3], [.5, .2, .3], [.2, .3, .5], [.4, .1, .5]])
    masses, paths = enumerate_ctc(prob)
    target = (1, 2)
    valid = [r for r in paths if r["target"] == target]
    total, alpha, extended = forward_ctc(prob, target)
    occupancy = np.zeros_like(prob)
    for row in valid:
        for t, c in enumerate(row["path"]):
            occupancy[t, c] += row["probability"] / total
    logits = torch.tensor(np.log(prob), dtype=torch.float64, requires_grad=True)
    loss = nn.CTCLoss(blank=0, reduction="sum")(
        logits.log_softmax(-1).unsqueeze(1), torch.tensor(target),
        torch.tensor([4]), torch.tensor([2]))
    loss.backward()
    step = .25
    new_prob = (logits.detach() - step * logits.grad).softmax(-1).numpy()
    new_total, _, _ = forward_ctc(new_prob, target)
    result = {
        "probabilities": prob, "target": target, "all_path_count": len(paths),
        "valid_paths": valid, "target_probability": total, "nll": -math.log(total),
        "forward_alpha": alpha, "extended_target": extended,
        "posterior_occupancy": occupancy, "gradient_p_minus_gamma": prob - occupancy,
        "torch_ctc_loss": loss.item(), "torch_logit_gradient": logits.grad,
        "gradient_max_difference": np.max(np.abs(logits.grad.numpy() - (prob - occupancy))),
        "path_count_by_target": {label(t): sum(r["target"] == t for r in paths)
                                 for t in [(1,2), (1,1), (1,2,1), (1,2,2,1)]},
        "one_logit_step": {"learning_rate": step, "new_probabilities": new_prob,
                           "target_probability": new_total, "nll": -math.log(new_total)},
        "all_transcript_masses": [{"target": label(k), "probability": v}
                                 for k,v in sorted(masses.items(), key=lambda x: -x[1])],
        "original_slide_55": {"path": ["好","棒","blank","棒"], "correct_collapse": "好棒棒",
                              "valid_alternative": ["好","棒","棒","blank"]}
    }
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.2, 6.4), gridspec_kw={"width_ratios":[1,1.3]})
    grid = np.array([r["path"] for r in valid])
    ax.imshow(grid, cmap=matplotlib.colors.ListedColormap(["#e6eaf0","#3995a0","#f4b866"]), vmin=0,vmax=2,aspect="auto")
    for i, row in enumerate(grid):
        for j,c in enumerate(row):
            ax.text(j,i, "-" if c==0 else TOKENS[c],ha="center",va="center",color="#172437")
    ax.set(xticks=range(4),xticklabels=["t1","t2","t3","t4"],yticks=range(len(valid)),
           yticklabels=range(1,len(valid)+1),title="Every path that collapses to AB")
    bx.barh(np.arange(len(valid)), [r["probability"] for r in valid],color="#247985")
    bx.set(yticks=range(len(valid)),yticklabels=[path_label(r["path"]) for r in valid],
           xlabel="Path probability",title=f"Sum = P(AB) = {total:.4f}")
    bx.invert_yaxis()
    ax.set_ylim(len(valid)-.5,-.5)
    fig.tight_layout()
    savefig(fig,"01-ctc-path-sum.png")
    return result

def greedy_counterexample():
    prob = np.array([[.4,.35,.25],[.4,.35,.25]])
    masses, paths = enumerate_ctc(prob)
    b1,h1=prefix_beam(prob,1)
    b2,h2=prefix_beam(prob,2)
    rows=sorted(masses.items(),key=lambda x:-x[1])
    fig,ax=plt.subplots(figsize=(7.8,4.0))
    bars=ax.bar([label(x[0]) for x in rows],[x[1] for x in rows],
                color=["#237d86" if x[0] == (1,) else "#abb8c8" for x in rows])
    ax.bar_label(bars,labels=[f"{x[1]:.4f}" for x in rows],padding=4)
    ax.set(ylabel="Sum over paths",ylim=(0,.49),title="The best framewise path is blank, blank; the best text is A")
    fig.tight_layout();savefig(fig,"02-greedy-versus-text.png")
    return {"probabilities":prob, "greedy_path":[0,0], "greedy_transcript":[],
            "transcript_masses":[{"target":label(k),"probability":v} for k,v in rows],
            "beam1":{"winner":label(b1),"history":h1},"beam2":{"winner":label(b2),"history":h2}}

def edit_distance(ref,hyp):
    row=list(range(len(hyp)+1))
    for i,a in enumerate(ref,1):
        new=[i]
        for j,b in enumerate(hyp,1):
            new.append(min(new[-1]+1,row[j]+1,row[j-1]+int(a!=b)))
        row=new
    return row[-1]

def strings(lengths):
    return [tuple(s) for length in lengths for s in product((1,2),repeat=length)]

def make_pulses(targets,repetitions,seed):
    rng=np.random.default_rng(seed); xs=[];ys=[]
    for seq in targets:
        for _ in range(repetitions):
            amplitude=float(rng.uniform(.8,1.2))
            pieces=[np.zeros((int(rng.integers(1,4)),2))]
            for token in seq:
                duration=int(rng.integers(3,7))
                pulse=np.sin(np.linspace(0,np.pi,duration+2)[1:-1])*amplitude
                sign=1 if token==1 else -1
                pieces.append(np.column_stack((sign*pulse,pulse)))
                pieces.append(np.zeros((int(rng.integers(1,3)),2)))
            x=np.concatenate(pieces,axis=0)
            x+=rng.normal(0,.045,size=x.shape)
            xs.append(x.astype(np.float32));ys.append(seq)
    return xs,ys

def padded_dataset(xs,ys,mean,std):
    n=len(xs); t=max(map(len,xs)); u=max(map(len,ys))
    data=np.zeros((n,t,2),np.float32)
    labels=np.zeros((n,u),np.int64)
    for i,(x,y) in enumerate(zip(xs,ys)):
        data[i,:len(x)]=(x-mean)/std
        labels[i,:len(y)]=y
    return {"x":data,"input_lengths":np.array(list(map(len,xs)),np.int64),
            "targets":labels,"target_lengths":np.array(list(map(len,ys)),np.int64)}

class TinyCTC(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.GRU(2,12,batch_first=True)
        self.readout=nn.Linear(12,3)
    def forward(self,x,hidden=None):
        encoded,state=self.encoder(x,hidden)
        return self.readout(encoded),state

def dataset_tensors(data):
    return {k:torch.from_numpy(v) for k,v in data.items()}

def evaluate(model,data,with_beam=False):
    tensors=dataset_tensors(data)
    model.eval()
    with torch.no_grad():
        logits,_=model(tensors["x"])
        probs=logits.softmax(-1).numpy()
        lp=logits.log_softmax(-1).transpose(0,1)
        loss=nn.CTCLoss(blank=0,reduction="mean")(
            lp,tensors["targets"],tensors["input_lengths"],tensors["target_lengths"]).item()
    predictions=[];exact=errors=total=0;beam_exact=beam_errors=0
    for i in range(len(probs)):
        t=int(data["input_lengths"][i]); u=int(data["target_lengths"][i])
        target=tuple(map(int,data["targets"][i,:u]))
        path=tuple(map(int,probs[i,:t].argmax(-1))); hyp=collapse(path)
        err=edit_distance(target,hyp);exact+=int(hyp==target);errors+=err;total+=u
        row={"index":i,"target":label(target),"greedy":label(hyp),
             "errors":err,"frames":t,"greedy_path":path}
        if with_beam:
            beam,_=prefix_beam(probs[i,:t],5)
            be=edit_distance(target,beam);beam_exact+=int(beam==target);beam_errors+=be
            row.update(beam5=label(beam),beam5_errors=be)
        predictions.append(row)
    result={"samples":len(probs),"exact":exact,"token_errors":errors,"target_tokens":total,
            "cer":errors/total,"length_normalized_nll":loss,"predictions":predictions}
    if with_beam:result.update(beam5_exact=beam_exact,beam5_token_errors=beam_errors,beam5_cer=beam_errors/total)
    return result,probs

def train_ctc():
    torch.set_num_threads(1);torch.manual_seed(20261114)
    train_x,train_y=make_pulses(strings([1,2,3]),12,1101)
    val_x,val_y=make_pulses(strings([1,2,3]),4,1102)
    test_x,test_y=make_pulses(strings([4,5]),2,1103)
    concatenated=np.concatenate(train_x)
    mean=concatenated.mean(0);std=concatenated.std(0)
    datasets={name:padded_dataset(x,y,mean,std) for name,x,y in
              [("train",train_x,train_y),("validation",val_x,val_y),("long_test",test_x,test_y)]}
    OUT.mkdir(parents=True,exist_ok=True)
    for name,data in datasets.items():np.savez(OUT/f"{name}-data.npz",**data)
    model=TinyCTC();opt=torch.optim.Adam(model.parameters(),lr=.01)
    loss_fn=nn.CTCLoss(blank=0,reduction="mean")
    tensors=dataset_tensors(datasets["train"])
    rng=np.random.default_rng(1104);checkpoints=[];start=time.perf_counter()
    for step in range(701):
        if step % 100==0:
            tr,_=evaluate(model,datasets["train"])
            va,_=evaluate(model,datasets["validation"])
            checkpoints.append({"step":step,"train_nll":tr["length_normalized_nll"],
                                "validation_nll":va["length_normalized_nll"],
                                "train_exact":tr["exact"],"validation_exact":va["exact"]})
            print("CTC",step,round(tr["length_normalized_nll"],6),tr["exact"],va["exact"],flush=True)
        if step==700:break
        model.train()
        ids=torch.tensor(rng.integers(0,len(train_x),size=32))
        logits,_=model(tensors["x"][ids])
        loss=loss_fn(logits.log_softmax(-1).transpose(0,1),tensors["targets"][ids],
                     tensors["input_lengths"][ids],tensors["target_lengths"][ids])
        opt.zero_grad();loss.backward();opt.step()
    elapsed=time.perf_counter()-start
    evaluations={};allprob={}
    for name,data in datasets.items():
        evaluations[name],allprob[name]=evaluate(model,data,with_beam=True)
        np.save(OUT/f"{name}-probabilities.npy",allprob[name])
    torch.save(model.state_dict(),OUT/"tiny-ctc-weights.pt")
    # AABB is fixed before inspecting any result; it contains an adjacent repeat of each symbol.
    chosen=next(i for i,y in enumerate(test_y) if y==(1,1,2,2))
    d=datasets["long_test"]; t=int(d["input_lengths"][chosen])
    x=torch.from_numpy(d["x"][chosen:chosen+1,:t])
    with torch.no_grad():
        full,_=model(x); state=None;chunks=[]
        for a in range(0,t,3):
            out,state=model(x[:,a:a+3],state);chunks.append(out)
        stream=torch.cat(chunks,dim=1)
    streaming_diff=float((full-stream).abs().max())
    result={"dataset":"Synthetic noisy pulses; whole transcript labels only",
            "training_strings":["A","B","AA","AB","BA","BB","AAA","AAB","ABA","ABB","BAA","BAB","BBA","BBB"],
            "feature_definition":["signed sine pulse","unsigned sine pulse"],
            "data_seeds":{"train":1101,"validation":1102,"long_test":1103,"minibatches":1104},
            "model_seed":20261114,"feature_mean":mean,"feature_std":std,
            "parameters":sum(p.numel() for p in model.parameters()),"hidden_size":12,
            "optimizer":"Adam","learning_rate":.01,"updates":700,"batch_size":32,
            "loss":"PyTorch CTCLoss reduction=mean: each utterance NLL divided by target length, then batch mean",
            "elapsed_seconds":elapsed,"checkpoints":checkpoints,"evaluation":evaluations,
            "fixed_AABB_example":{"index":chosen,"raw_features":test_x[chosen],
                                 "normalized_features":x[0],"probabilities":allprob["long_test"][chosen,:t],
                                 "prediction":evaluations["long_test"]["predictions"][chosen]},
            "streaming":{"chunk_frames":3,"carried_hidden_state":True,
                         "logit_max_abs_difference":streaming_diff}}
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4))
    steps=[c["step"] for c in checkpoints]
    for key,name,col in [("train","Training","#267f88"),("validation","Validation","#ce8643")]:
        ax.plot(steps,[c[key+"_nll"] for c in checkpoints],"-o",label=name,color=col)
        denom=len(train_x) if key=="train" else len(val_x)
        bx.plot(steps,[c[key+"_exact"]/denom for c in checkpoints],"-o",label=name,color=col)
    ax.set(xlabel="Adam updates",ylabel="CTC NLL / target length",title="Whole-transcript training")
    bx.set(xlabel="Adam updates",ylabel="Exact transcript fraction",ylim=(-.02,1.05),title="Same-length new waveforms")
    ax.legend();bx.legend();fig.tight_layout();savefig(fig,"03-tiny-ctc-training.png")
    fig,(ax,bx)=plt.subplots(2,1,figsize=(10.8,5.2),sharex=True,layout="constrained",gridspec_kw={"height_ratios":[1,1.4]})
    ax.plot(test_x[chosen][:,0],color="#2a7886",label="signed pulse")
    ax.plot(test_x[chosen][:,1],color="#d98f3d",alpha=.7,label="unsigned pulse")
    ax.set(ylabel="Input",title="Unseen string AABB — model output: "+evaluations["long_test"]["predictions"][chosen]["greedy"])
    ax.legend(ncol=2,loc="upper right")
    im=bx.imshow(allprob["long_test"][chosen,:t].T,aspect="auto",vmin=0,vmax=1,cmap="Blues")
    bx.set(yticks=range(3),yticklabels=TOKENS,xlabel="Encoder frame",ylabel="CTC probability")
    fig.colorbar(im,ax=[ax,bx],pad=.01);savefig(fig,"04-ctc-learned-alignment.png")
    return result

def rnnt_example():
    prob=np.array([[[.2,.6,.2],[.3,.1,.6],[.8,.1,.1]],
                   [[.1,.7,.2],[.2,.1,.7],[.9,.05,.05]]])
    target=(1,2); T=2;U=2
    alpha=np.zeros((T+1,U+1));alpha[0,0]=1
    for t in range(T):
        for u in range(U+1):
            alpha[t+1,u]+=alpha[t,u]*prob[t,u,0]
            if u<U:alpha[t,u+1]+=alpha[t,u]*prob[t,u,target[u]]
    paths=[]
    def visit(t,u,mass,events):
        if t==T:
            if u==U:paths.append({"events":events,"probability":mass})
            return
        visit(t+1,u,mass*prob[t,u,0],events+["blank"])
        if u<U:visit(t,u+1,mass*prob[t,u,target[u]],events+[TOKENS[target[u]]])
    visit(0,0,1.,[])
    fig,ax=plt.subplots(figsize=(8.5,5.4))
    for t in range(T+1):
        for u in range(U+1):
            ax.scatter(u,-t,s=1150,color="#e9f2f3",edgecolor="#2a7e88",zorder=3)
            ax.text(u,-t,f"{alpha[t,u]:.4f}",ha="center",va="center",zorder=4)
            if t<T:
                ax.annotate("",(u,-t-1+.15),(u,-t-.15),arrowprops={"arrowstyle":"->","color":"#748797","lw":1.6})
                ax.text(u+.08,-t-.5,f"blank {prob[t,u,0]:g}",fontsize=9,color="#46576b")
                if u<U:
                    ax.annotate("",(u+1-.16,-t),(u+.16,-t),arrowprops={"arrowstyle":"->","color":"#ca873e","lw":1.8})
                    ax.text(u+.5,-t+.13,f"{TOKENS[target[u]]} {prob[t,u,target[u]]:g}",ha="center",fontsize=9)
    ax.set(xlim=(-.4,2.7),ylim=(-2.5,.6),xticks=range(3),xticklabels=["u=0","u=1: A","u=2: AB"],
           yticks=[0,-1,-2],yticklabels=["t=0","t=1","t=2: finished"],title=f"RNN-T: P(AB) = {alpha[-1,-1]:.4f}")
    for spine in ax.spines.values():spine.set_visible(False)
    fig.tight_layout();savefig(fig,"05-rnnt-lattice.png")
    # An RNA state changes when blank moves, although the nonblank prefix is identical.
    def rna_state(alignment):
        h=0.;history=[]
        for t,token in enumerate(alignment):
            h=math.tanh(.6*h + [.1,.2,.3][t] + {0:-.2,1:.7,2:-.5}[token])
            history.append(h)
        return history
    # The RNN-T predictor runs only over nonblank symbols.
    def predictor(seq):
        h=0.
        for token in seq:
            if token:h=math.tanh(.6*h+{1:.7,2:-.5}[token])
        return h
    alignments=[(1,0,0),(0,1,0)]
    return {"conditional_probabilities":prob,"target":target,"alpha":alpha,"paths":paths,
            "target_probability":alpha[-1,-1],"path_sum":sum(p["probability"] for p in paths),
            "state_demo":{"description":"Fixed scalar recurrences illustrate state identity; these are not trained RNA/RNN-T networks.",
                          "alignments":alignments,"RNA_state_histories":[rna_state(a) for a in alignments],
                          "RNNT_predictor_states":[predictor(a) for a in alignments]}}

def mocha_expectation(logits, window=2):
    """Fixed chunk energies; last selection probability is 1 for this finite example."""
    p=torch.cat((logits.sigmoid(),torch.ones((2,1),dtype=logits.dtype)),dim=1)
    chunk=torch.tensor([[1.,2.,4.,1.],[2.,1.,3.,2.]],dtype=logits.dtype)
    prev=torch.tensor([1.,0.,0.,0.],dtype=logits.dtype)
    alphas=[];betas=[]
    for i in range(2):
        q=prev[0]; vals=[p[i,0]*q]
        for j in range(1,4):
            q=(1-p[i,j-1])*q+prev[j];vals.append(p[i,j]*q)
        alpha=torch.stack(vals)
        beta=[]
        for j in range(4):
            terms=[]
            for k in range(j,min(j+window,4)):
                terms.append(alpha[k]*chunk[i,j]/chunk[i,max(0,k-window+1):k+1].sum())
            beta.append(torch.stack(terms).sum())
        prev=alpha;alphas.append(alpha);betas.append(torch.stack(beta))
    alpha=torch.stack(alphas);beta=torch.stack(betas)
    context=beta@torch.tensor([1.,2.,4.,8.],dtype=logits.dtype)
    return p,alpha,beta,context

def mocha_example():
    initial=torch.tensor([[.2,.6,.25],[.1,.2,.6]],dtype=torch.float64)
    logits=torch.logit(initial).requires_grad_(True)
    p,alpha,beta,context=mocha_expectation(logits)
    target=torch.tensor([3.5,5.],dtype=torch.float64)
    loss=.5*((context-target)**2).sum();loss.backward()
    lr=.1;next_logits=logits.detach()-lr*logits.grad
    np_,na,nb,nc=mocha_expectation(next_logits);next_loss=.5*((nc-target)**2).sum()
    hard=[];start=0;weights=np.array([[1.,2.,4.,1.],[2.,1.,3.,2.]])
    for i in range(2):
        endpoint=next(j for j in range(start,4) if p[i,j].item()>=.5)
        window=list(range(max(0,endpoint-1),endpoint+1))
        w=weights[i,window]/weights[i,window].sum()
        hard.append({"endpoint_zero_based":endpoint,"window_zero_based":window,
                     "attention":w,"context":float(w@np.array([1,2,4,8])[window])})
        start=endpoint
    fig,axs=plt.subplots(1,2,figsize=(9.5,3.9))
    for ax,mat,title in zip(axs,[alpha.detach().numpy(),beta.detach().numpy()],
                            ["Boundary probability alpha","Expected chunk weights beta"]):
        im=ax.imshow(mat,vmin=0,vmax=.6,cmap="YlGnBu",aspect="auto")
        for i in range(2):
            for j in range(4):ax.text(j,i,f"{mat[i,j]:.4f}",ha="center",va="center",color="white" if mat[i,j]>.4 else "#172437")
        ax.set(xticks=range(4),xticklabels=["h1","h2","h3","h4"],yticks=[0,1],yticklabels=["output 1","output 2"],title=title)
    fig.tight_layout();savefig(fig,"06-mocha-expected-attention.png")
    fig,ax=plt.subplots(figsize=(8,3.8))
    bars=ax.bar(["e11","e12","e13","e21","e22","e23"],logits.grad.detach().numpy().ravel(),color="#287f89")
    ax.axhline(0,color="#8895a5",lw=.8)
    ax.bar_label(bars,fmt="%.4f",padding=3)
    ax.set(ylabel="dL / d(selection logit)",title=f"One SGD step: context loss {loss.item():.6f} to {next_loss.item():.6f}")
    fig.tight_layout();savefig(fig,"07-mocha-gradient-step.png")
    return {"window":2,"memory":[1,2,4,8],"chunk_unnormalized_weights":weights,
            "initial_selection_probabilities":p,"alpha":alpha,"beta":beta,"context":context,
            "hard_decoding":hard,"target_contexts":target,"loss":loss.item(),
            "trainable_selection_logits":logits,"gradient":logits.grad,"learning_rate":lr,
            "new_selection_probabilities":np_,"new_alpha":na,"new_beta":nb,
            "new_context":nc,"new_loss":next_loss.item(),
            "finite_example_boundary":"p at the final memory position is fixed to 1; all boundary mass is retained."}

def main():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    mechanisms={"ctc":ctc_hand_example(),"greedy":greedy_counterexample(),
                "rnnt":rnnt_example(),"mocha":mocha_example()}
    save_json("mechanism-results.json",mechanisms)
    training=train_ctc()
    save_json("training-results.json",training)
    print(json.dumps({"mechanisms":"mechanism-results.json","parameters":training["parameters"],
                      "train_exact":training["evaluation"]["train"]["exact"],
                      "validation_exact":training["evaluation"]["validation"]["exact"],
                      "long_test_exact":training["evaluation"]["long_test"]["exact"],
                      "long_test_errors":training["evaluation"]["long_test"]["token_errors"],
                      "long_test_tokens":training["evaluation"]["long_test"]["target_tokens"],
                      "streaming":training["streaming"],"plots":7},ensure_ascii=False),flush=True)

if __name__=="__main__":
    main()
