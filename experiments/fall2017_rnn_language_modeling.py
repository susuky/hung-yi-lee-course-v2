"""Fall 2017 RNN lesson: exact counts, manual BPTT and a paired memory experiment."""
from __future__ import annotations
import argparse, copy, json, math, platform
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/fall2017-rnn-language-modeling"

def serial(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {str(k): serial(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [serial(v) for v in x]
    return x

def softmax(z):
    z = z - np.max(z, axis=-1, keepdims=True)
    a = np.exp(z)
    return a / a.sum(axis=-1, keepdims=True)

def parameters():
    return {
        "U": np.array([[.2,-.1,.4],[0.,.3,-.2]], dtype=float),
        "W": np.array([[.5,.1],[-.2,.4]], dtype=float),
        "V": np.array([[.3,-.1],[-.4,.2],[.1,.5]], dtype=float),
        "b": np.array([.01,-.02], dtype=float),
        "c": np.array([.02,0.,-.01], dtype=float),
    }

def forward(p, xs=(0,1,2), ys=(1,2,0), mask=None):
    if mask is None: mask = np.ones(len(xs))
    hs, probs, losses = [np.zeros(p["W"].shape[0])], [], []
    for t, (x,y) in enumerate(zip(xs,ys)):
        h = np.tanh(p["W"] @ hs[-1] + p["U"][:,x] + p["b"])
        prob = softmax(p["V"] @ h + p["c"])
        hs.append(h); probs.append(prob)
        losses.append(float(mask[t]) * -float(np.log(prob[y])))
    return float(sum(losses)), np.stack(hs), np.stack(probs), np.array(losses)

def bptt(p, xs=(0,1,2), ys=(1,2,0), mask=None):
    if mask is None: mask=np.ones(len(xs))
    loss, hs, probs, losses = forward(p,xs,ys,mask)
    grads = {k:np.zeros_like(v) for k,v in p.items()}
    delta_next = np.zeros(p["W"].shape[0])
    contributions=[]
    for t in range(len(xs)-1,-1,-1):
        e=probs[t].copy(); e[ys[t]]-=1; e*=mask[t]
        local=p["V"].T@e
        future=p["W"].T@delta_next
        delta=(local+future)*(1-hs[t+1]**2)
        pieces={
            "U":np.zeros_like(p["U"]),
            "W":np.outer(delta,hs[t]),
            "V":np.outer(e,hs[t+1]),
            "b":delta.copy(),
            "c":e.copy(),
        }
        pieces["U"][:,xs[t]]=delta
        for k in grads: grads[k]+=pieces[k]
        contributions.append({
            "t":t+1,"input_index":xs[t],"target_index":ys[t],
            "h_prev":hs[t],"h":hs[t+1],"p":probs[t],"loss":losses[t],
            "output_error":e,"local_hidden_gradient":local,
            "future_hidden_gradient":future,"preactivation_delta":delta,
            "parameter_contributions":pieces,
        })
        delta_next=delta
    contributions.reverse()
    return {"loss":loss,"h":hs,"p":probs,"losses":losses,
            "gradients":grads,"steps":contributions,
            "h0_gradient":p["W"].T@delta_next}

def finite_difference(p, mask=None, eps=1e-6):
    analytic=bptt(p,mask=mask)["gradients"]
    numeric={}; errors={}
    for key in p:
        numeric[key]=np.zeros_like(p[key])
        for idx in np.ndindex(p[key].shape):
            old=p[key][idx]
            p[key][idx]=old+eps; plus=forward(p,mask=mask)[0]
            p[key][idx]=old-eps; minus=forward(p,mask=mask)[0]
            p[key][idx]=old
            numeric[key][idx]=(plus-minus)/(2*eps)
        errors[key]=float(np.max(np.abs(numeric[key]-analytic[key])))
    return {"epsilon":eps,"numeric":numeric,"max_abs_error_by_parameter":errors,
            "max_abs_error":max(errors.values())}

def exact_counts():
    corpus=[["我","是","學生"]]*3+[["我","是","誰"]]+[["你","是","誰"]]*3+[["你","是","老師"]]
    bigrams=Counter(); trigrams=Counter(); unigrams=Counter(); contexts=Counter()
    for sent in corpus:
        for i in range(1,len(sent)): bigrams[tuple(sent[i-1:i+1])]+=1; unigrams[sent[i-1]]+=1
        for i in range(2,len(sent)): trigrams[tuple(sent[i-2:i+1])]+=1; contexts[tuple(sent[i-2:i])]+=1
    vocab=["the","dog","cat","ran","jumped","<EOS>"]
    alpha=.1
    dog_probs={w:((1 if w=="ran" else 0)+alpha)/(1+alpha*len(vocab)) for w in vocab}
    return {"corpus":corpus,
            "bigram_P_who_given_is":bigrams[("是","誰")]/unigrams["是"],
            "trigram_P_who_given_I_is":trigrams[("我","是","誰")]/contexts[("我","是")],
            "trigram_P_who_given_you_is":trigrams[("你","是","誰")]/contexts[("你","是")],
            "dog_cat_corpus":[["the","dog","ran"],["the","cat","jumped"]],
            "vocabulary":vocab,"alpha":alpha,"dog_unsmoothed_jump":0.,
            "dog_smoothed_distribution":dog_probs,"normalization":sum(dog_probs.values())}

def gradient_examples():
    steps=np.arange(51)
    scalar={str(w):(w**steps).tolist() for w in (.5,1.,1.1)}
    grow=np.array([[.8,.8],[.8,.8]])
    nilpotent=np.array([[0.,2.],[0.,0.]])
    start=np.array([1.,1.])/np.sqrt(2)
    g=np.array([3.,4.]); threshold=2.
    clipped=g*min(1.,threshold/np.linalg.norm(g))
    return {"steps":steps,"scalar_zero_state_tanh":scalar,
            "all_entries_below_one":{"W":grow,"eigenvalues":np.linalg.eigvalsh(grow),
                "norm_W_power_10_v":np.linalg.norm(np.linalg.matrix_power(grow,10)@start)},
            "one_entry_above_one":{"W":nilpotent,"W_squared":nilpotent@nilpotent},
            "clipping":{"gradient":g,"norm_before":np.linalg.norm(g),"threshold":threshold,
                "clipped":clipped,"norm_after":np.linalg.norm(clipped)},
            "irnn":{"W":np.eye(2),"positive_initial":[1.,2.],"positive_after_10":[1.,2.],
                "positive_d_sum_final_d_initial":[1.,1.],
                "mixed_initial":[-1.,2.],"mixed_after_10":[0.,2.],
                "mixed_d_sum_final_d_initial":[0.,1.]},
            "condition":"Scalar examples use h0=0 and zero inputs/bias, so tanh derivative is exactly 1. IRNN uses zero inputs/bias and avoids the ReLU boundary at its initial state."}

def decode_original_example():
    tokens=["<START>","just","sent","email","to","bob","about","fishing","this","weekend","<END>"]
    tags=["O","O","O","O","O","B-contact_name","O","B-subject","I-subject","I-subject","send_email"]
    slots={}; active=None
    for token,tag in zip(tokens[:-1],tags[:-1]):
        if tag=="O": active=None
        elif tag.startswith("B-"):
            active=tag[2:]; slots[active]=[token]
        elif tag.startswith("I-"):
            name=tag[2:]
            if active!=name: raise ValueError("IOB continuation without a matching beginning")
            slots[name].append(token)
    return {"tokens":tokens,"tags":tags,
            "decoded":{"intent":tags[-1],"arguments":{k:" ".join(v) for k,v in slots.items()}}}

def make_data(seed=1234):
    rng=np.random.default_rng(seed)
    def patterns(n,lo,hi):
        seen=set(); out=[]
        while len(out)<n:
            length=int(rng.integers(lo,hi+1))
            v=tuple(int(x) for x in rng.integers(0,2,size=length))
            if v not in seen: seen.add(v);out.append(v)
        return out
    standard=patterns(1152,4,16)
    # Every filler context appears once with France and once with Japan.
    # Split by the filler tuple before creating those two country variants.
    splits={"train":standard[:768],"validation":standard[768:896],"test":standard[896:],
            "long_test":patterns(128,24,40)}
    vocab=["<PAD>","<BOS>","France","Japan","x","y","<ASK>"]
    encoded={}
    for name,contexts in splits.items():
        records=[]
        for context in contexts:
            for country in (0,1):
                seq=[1,2+country]+[4+v for v in context]+[6]
                records.append({"input":seq,"target":country,"gap":len(context)})
        encoded[name]=records
    return {"seed":seed,"vocabulary":vocab,"answer_vocabulary":["French","Japanese"],
            "splits":encoded,"split_rule":"Disjoint filler tuples; both country variants stay in the same split."}

def train_memory(output_dir=None,epochs=30):
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pack_padded_sequence
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data=make_data()
    def batch(records):
        lengths=torch.tensor([len(r["input"]) for r in records],dtype=torch.long)
        x=torch.zeros(len(records),int(lengths.max()),dtype=torch.long)
        for i,r in enumerate(records): x[i,:len(r["input"])]=torch.tensor(r["input"])
        y=torch.tensor([r["target"] for r in records],dtype=torch.long)
        return x,lengths,y
    class MemoryRNN(nn.Module):
        def __init__(self):
            super().__init__(); self.emb=nn.Embedding(7,8,padding_idx=0); self.rnn=nn.RNN(8,32,batch_first=True);self.head=nn.Linear(32,2)
        def forward(self,x,lengths):
            packed=pack_padded_sequence(self.emb(x),lengths.cpu(),batch_first=True,enforce_sorted=False)
            _,h=self.rnn(packed);return self.head(h[-1])
    class IdentityRNN(MemoryRNN):
        def __init__(self):
            super().__init__()
            self.rnn=nn.RNN(8,32,nonlinearity="relu",batch_first=True)
            with torch.no_grad():
                nn.init.eye_(self.rnn.weight_hh_l0)
                nn.init.normal_(self.rnn.weight_ih_l0,mean=0.,std=.001)
                self.rnn.bias_hh_l0.zero_();self.rnn.bias_ih_l0.zero_()
                nn.init.normal_(self.head.weight,mean=0.,std=.001);self.head.bias.zero_()
    class GatedRNN(MemoryRNN):
        def __init__(self):
            super().__init__()
            self.rnn=nn.GRU(8,32,batch_first=True)
    class FixedWindow(nn.Module):
        def __init__(self):
            super().__init__();self.emb=nn.Embedding(7,8,padding_idx=0);self.hidden=nn.Linear(16,32);self.head=nn.Linear(32,2)
        def forward(self,x,lengths):
            rows=torch.arange(len(x),device=x.device)
            last=torch.stack([x[rows,lengths-2],x[rows,lengths-1]],dim=1)
            return self.head(torch.tanh(self.hidden(self.emb(last).reshape(len(x),16))))
    def evaluate(model,records):
        model.eval();loss=0.;correct=0;preds=[];probs=[];sample_losses=[];target_margins=[]
        with torch.no_grad():
            for offset in range(0,len(records),256):
                x,lengths,y=batch(records[offset:offset+256]);logits=model(x,lengths)
                rows=torch.arange(len(y))
                margin=logits[rows,y].double()-logits[rows,1-y].double()
                nll=nn.functional.softplus(-margin)
                loss+=float(nll.sum());sample_losses+=nll.tolist();target_margins+=margin.tolist()
                pred=logits.argmax(-1);correct+=int((pred==y).sum())
                preds+=pred.tolist();probs+=torch.softmax(logits,-1).tolist()
        per_gap={}
        for i,r in enumerate(records):
            entry=per_gap.setdefault(str(r["gap"]),{"n":0,"correct":0,"nll":0.})
            entry["n"]+=1;entry["correct"]+=int(preds[i]==r["target"])
            entry["nll"]+=sample_losses[i]
        for entry in per_gap.values():
            entry["accuracy"]=entry["correct"]/entry["n"];entry["nll"]/=entry["n"]
        pairs=sum(preds[i]==records[i]["target"] and preds[i+1]==records[i+1]["target"] for i in range(0,len(records),2))
        nll=loss/len(records)
        return {"n":len(records),"accuracy":correct/len(records),"answer_nll":nll,
                "answer_perplexity":math.exp(nll),"both_country_variants_correct":pairs/(len(records)/2),
                "per_gap":per_gap,"first_eight_probabilities":probs[:8],
                "target_logit_margin":{"min":min(target_margins),"max":max(target_margins)}}
    reports={}
    for name,cls in (("fixed_window_2",FixedWindow),("rnn_tanh",MemoryRNN),("irnn_relu_identity",IdentityRNN),("gru",GatedRNN)):
        torch.manual_seed(19)
        model=cls();opt=torch.optim.Adam(model.parameters(),lr=.005)
        rng=np.random.default_rng(19);history=[];best_nll=math.inf;best_epoch=None;best_state=None
        train=data["splits"]["train"]
        for epoch in range(1,epochs+1):
            model.train();order=rng.permutation(len(train));loss_sum=0.;n=0
            for offset in range(0,len(train),128):
                records=[train[int(i)] for i in order[offset:offset+128]]
                x,lengths,y=batch(records);opt.zero_grad()
                logits=model(x,lengths);loss=nn.functional.cross_entropy(logits,y)
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                loss_sum+=float(loss.detach())*len(records);n+=len(records)
            valid=evaluate(model,data["splits"]["validation"])
            if valid["answer_nll"]<best_nll:
                best_nll=valid["answer_nll"];best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
            history.append({"epoch":epoch,"train_answer_nll":loss_sum/n,
                            "validation_answer_nll":valid["answer_nll"],"validation_accuracy":valid["accuracy"]})
        final_state=copy.deepcopy(model.state_dict())
        final_evaluations={split:evaluate(model,recs) for split,recs in data["splits"].items()}
        model.load_state_dict(best_state)
        selected_evaluations={split:evaluate(model,recs) for split,recs in data["splits"].items()}
        reports[name]={"parameter_count":sum(p.numel() for p in model.parameters()),
                        "history":history,"evaluations":final_evaluations,
                        "selected_epoch":best_epoch,"selected_validation_nll":best_nll,
                        "selected_evaluations":selected_evaluations}
        if output_dir is not None:
            torch.save(final_state,Path(output_dir)/(name+".pt"))
            torch.save(best_state,Path(output_dir)/(name+"-best-validation.pt"))
    result={"task":"Predict French/Japanese after BOS, country marker, x/y fillers and ASK; loss is applied at that answer position only.",
            "environment":{"python":platform.python_version(),"numpy":np.__version__,"torch":torch.__version__},
            "evaluation_nll":"Binary softplus of float64 target-minus-other logit differences; model forward uses float32.",
            "seed":19,"epochs":epochs,"optimizer":"Adam","learning_rate":.005,"batch_size":128,"global_gradient_clip":1.,
            "training_gaps":[4,16],"long_test_gaps":[24,40],
            "counts":{name:len(recs) for name,recs in data["splits"].items()},
            "split_rule":data["split_rule"],"models":reports,
            "baseline_reason":"Every last-two-token context occurs with each of the two targets equally often. A deterministic two-token model has exactly 50% accuracy on every complete split.",
            "selection":"All models train for 30 epochs. Report final-epoch evaluations and the checkpoint with minimum validation answer NLL. The initial two-model run is retained. IRNN/GRU were added after observing the final-epoch result; best-validation capture was added after reading the tanh validation collapse at epoch 13. Seeds, data and training updates stayed unchanged.",
            "architecture_notes":{"fixed_window_2":"Embedding 7x8, two-token concatenation, 16-to-32 tanh layer, 32-to-2 head.","rnn_tanh":"Embedding 7x8, single-layer tanh RNN hidden 32, default Torch initialization, 32-to-2 head.","irnn_relu_identity":"Same dimensions, ReLU RNN; recurrent weight I, recurrent biases zero; input projection and head weights Normal(0,.001), head bias zero; embedding keeps Torch initialization.","gru":"Embedding 7x8, single-layer GRU hidden 32 with default Torch initialization, 32-to-2 head."}}
    if output_dir is not None:
        (Path(output_dir)/"memory_data.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    return result

def run_core():
    p=parameters()
    all_losses=bptt(p); last_only=bptt(p,mask=[0,0,1])
    separate=[bptt(p,mask=[int(t==i) for t in range(3)]) for i in range(3)]
    sum_errors={key:float(np.max(np.abs(sum((r["gradients"][key] for r in separate),np.zeros_like(p[key]))-all_losses["gradients"][key]))) for key in p}
    fd=finite_difference(copy.deepcopy(p));fd_last=finite_difference(copy.deepcopy(p),mask=[0,0,1])
    if fd["max_abs_error"]>1e-8 or fd_last["max_abs_error"]>1e-8: raise AssertionError("Manual BPTT gradient mismatch")
    if max(sum_errors.values())>1e-12: raise AssertionError("Per-loss contributions do not sum")
    return {"parameters":p,"inputs":[0,1,2],"targets":[1,2,0],"counts":exact_counts(),
            "all_time_losses":all_losses,"last_loss_only":last_only,"separate_loss_gradients":[r["gradients"] for r in separate],
            "per_loss_sum_max_error":sum_errors,"central_difference":fd,
            "last_loss_central_difference":fd_last,"gradient_examples":gradient_examples(),
            "original_nlu_example":decode_original_example()}

def plots(core,memory,out):
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    fig,axs=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    steps=core["gradient_examples"]["steps"]
    for w,values in core["gradient_examples"]["scalar_zero_state_tanh"].items():
        axs[0].semilogy(steps,values,label=f"W = {w}")
    axs[0].set(xlabel="Recurrent steps",ylabel="Absolute gradient",title="Tanh at a zero state");axs[0].legend()
    pieces=np.stack([r["parameter_contributions"]["W"].reshape(-1) for r in core["all_time_losses"]["steps"]])
    x=np.arange(4);width=.2
    for t in range(3):axs[1].bar(x+(t-1.5)*width,pieces[t],width,label=f"Use at t={t+1}")
    axs[1].bar(x+1.5*width,pieces.sum(0),width,label="Sum",color="#202020")
    axs[1].set_xticks(x,["W11","W12","W21","W22"])
    axs[1].set(ylabel="Gradient contribution",title="One W, three uses");axs[1].legend()
    fig.savefig(out/"bptt_and_distance.png",dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    for name,info in memory["models"].items():
        label={"fixed_window_2":"2-token window","rnn_tanh":"Tanh RNN","irnn_relu_identity":"IRNN","gru":"GRU"}[name]
        history=info["history"]
        axs[0].plot([h["epoch"] for h in history],[h["validation_answer_nll"] for h in history],label=label)
        ev=info["evaluations"]
        xs=sorted(set(ev["test"]["per_gap"])|set(ev["long_test"]["per_gap"]),key=int)
        vals=[]
        for gap in xs:
            group=ev["test"]["per_gap"] if gap in ev["test"]["per_gap"] else ev["long_test"]["per_gap"]
            vals.append(group[gap]["accuracy"])
        axs[1].plot([int(g) for g in xs],vals,"o-",label=label,markersize=3)
    axs[0].set(xlabel="Epoch",ylabel="Answer-position NLL",title="Validation on unseen filler sequences")
    axs[1].axvspan(4,16,color="#b7d9c9",alpha=.3,label="Training gap range")
    axs[1].set(xlabel="Filler tokens between country and ASK",ylabel="Answer accuracy",ylim=(-.03,1.05),title="Final epoch: held-out and longer gaps")
    for ax in axs:ax.legend()
    fig.savefig(out/"memory_experiment.png",dpi=150);plt.close(fig)

def run(output_dir=OUT):
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    core=run_core();memory=train_memory(output_dir)
    result={"core":core,"memory":memory}
    (output_dir/"summary.json").write_text(json.dumps(serial(result),ensure_ascii=False,indent=2),encoding="utf-8")
    plots(core,memory,output_dir)
    print(json.dumps({"output":str(output_dir),"finite_difference_max":core["central_difference"]["max_abs_error"],
       "last_loss_difference_max":core["last_loss_central_difference"]["max_abs_error"],
       "models":{k:{s:{a:v["evaluations"][s][a] for a in ("accuracy","answer_nll","answer_perplexity","both_country_variants_correct")} for s in ("test","long_test")} for k,v in memory["models"].items()}},ensure_ascii=False))
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output-dir",type=Path,default=OUT)
    run(parser.parse_args().output_dir)
