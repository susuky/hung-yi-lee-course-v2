"""QA2: released bAbI task 2, a small recurrent memory reader.
Run: .qa/torch-env/Scripts/python.exe experiments/qa_advanced2020.py
The three routes use fixed update counts; development scores are monitored,
not used to select a checkpoint. No supporting-fact labels enter the loss.
"""
from __future__ import annotations
import argparse,copy,json,math,re,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/question-answering-advanced-2020"
FIG=ROOT/"assets/diagrams/question-answering-advanced-2020"
RAW=ROOT/"sources/data/qa2-babi"
SEED=20261115
DEFAULT_STEPS=1200
D=32; MAX_MEMORY=50; BATCH=32
def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
def tokens(s): return re.findall(r"[a-z]+",s.lower())
def read_stories(split):
    rows=[];memory=[];episode=-1
    for raw in (RAW/f"qa2_two-supporting-facts_{split}.txt").read_text(encoding="utf-8").splitlines():
        ns,text=raw.split(" ",1); n=int(ns)
        if n==1: memory=[];episode+=1
        if "\t" in text:
            q,a,ss=text.split("\t")
            rows.append(dict(id=f"{split}-{len(rows):04d}",episode=f"{split}-{episode:03d}",
                             question=q.strip(),answer=a,story=copy.deepcopy(memory),
                             supporting_ids=[int(v) for v in ss.split()]))
        else: memory.append(dict(line_id=n,text=text,tokens=tokens(text)))
    return rows
def prepare_data():
    train_all=read_stories("train");test=read_stories("test")
    episodes=sorted({r["episode"] for r in train_all})
    rng=np.random.default_rng(SEED)
    shuffled=np.array(episodes)[rng.permutation(len(episodes))]
    dev_episodes=set(shuffled[:20]);train=[r for r in train_all if r["episode"] not in dev_episodes]
    dev=[r for r in train_all if r["episode"] in dev_episodes]
    words=set()
    for r in train:
        words.update(tokens(r["question"]))
        for s in r["story"]: words.update(s["tokens"])
    vocab=["<pad>","<unk>"]+sorted(words)
    answers=sorted({r["answer"] for r in train})
    assert all(r["answer"] in answers for r in dev+test)
    ids={w:i for i,w in enumerate(vocab)}
    L=max(len(s["tokens"]) for r in train for s in r["story"])
    Q=max(len(tokens(r["question"])) for r in train)
    rows={"train":train,"dev":dev,"test":test};arrays={};stats={}
    for name,rr in rows.items():
        mem=np.zeros((len(rr),MAX_MEMORY,L),dtype=np.int64)
        q=np.zeros((len(rr),Q),dtype=np.int64)
        age=np.zeros((len(rr),MAX_MEMORY),dtype=np.int64)
        line=np.full((len(rr),MAX_MEMORY),-1,dtype=np.int64)
        support=np.zeros((len(rr),MAX_MEMORY),dtype=bool)
        y=np.zeros(len(rr),dtype=np.int64)
        missed=0;truncated=0;unk=0
        for i,r in enumerate(rr):
            kept=r["story"][-MAX_MEMORY:];n=len(kept);truncated+=len(r["story"])>MAX_MEMORY
            for j,s in enumerate(kept):
                tt=s["tokens"];assert len(tt)<=L
                ti=[ids.get(w,1) for w in tt];unk+=sum(k==1 for k in ti)
                mem[i,j,:len(ti)]=ti;age[i,j]=n-j;line[i,j]=s["line_id"]
                support[i,j]=s["line_id"] in r["supporting_ids"]
            qt=tokens(r["question"]);assert len(qt)<=Q
            q[i,:len(qt)]=[ids.get(w,1) for w in qt]
            y[i]=answers.index(r["answer"])
            missed+=not set(r["supporting_ids"]).issubset({s["line_id"] for s in kept})
        for key,a in dict(memory=mem,question=q,age=age,line_ids=line,support=support,y=y).items():
            arrays[f"{name}_{key}"]=a
        stats[name]=dict(questions=len(rr),episodes=len({r["episode"] for r in rr}),
                         answer_counts=dict(Counter(r["answer"] for r in rr)),
                         truncated_stories=int(truncated),missing_any_support=int(missed),
                         unknown_story_tokens=int(unk),memory_min=int((age>0).sum(1).min()),
                         memory_max=int((age>0).sum(1).max()))
    np.savez_compressed(OUT/"data.npz",**arrays)
    write_json(OUT/"dataset.json",dict(vocabulary=vocab,answers=answers,
               max_word_length=L,max_question_length=Q,max_memory=MAX_MEMORY,
               dev_episodes=sorted(dev_episodes),statistics=stats,rows=rows,
               provenance="Released tasks_1-20_v1-2/en, English 1k task 2. Split complete original training episodes 180/20. Original test episodes unchanged."))
    return arrays,dict(vocabulary=vocab,answers=answers,max_word_length=L,max_question_length=Q,statistics=stats)
def positional_table(max_len,d):
    """PE from MemN2N section 4.1 (unnumbered position-encoding formula), actual non-padding sentence length J; 1-based k,j."""
    table=torch.zeros(max_len+1,max_len,d)
    k=torch.arange(1,d+1,dtype=torch.float32)/d
    for J in range(1,max_len+1):
        j=torch.arange(1,J+1,dtype=torch.float32)[:,None]/J
        table[J,:J]=(1-j)-k[None,:]*(1-2*j)
    return table
class MemoryReader(nn.Module):
    def __init__(self,V,L,Q,C,hops=3,d=D):
        super().__init__();self.hops=hops;self.d=d
        self.A=nn.Embedding(V,d,padding_idx=0);self.C=nn.Embedding(V,d,padding_idx=0)
        self.B=nn.Embedding(V,d,padding_idx=0)
        self.TA=nn.Embedding(MAX_MEMORY+1,d,padding_idx=0)
        self.TC=nn.Embedding(MAX_MEMORY+1,d,padding_idx=0)
        self.H=nn.Linear(d,d,bias=False)
        self.W=nn.Linear(d,C)
        self.register_buffer("pe",positional_table(max(L,Q),d))
        for e in [self.A,self.C,self.B,self.TA,self.TC]:
            nn.init.normal_(e.weight,std=.1)
            with torch.no_grad(): e.weight[0].zero_()
        with torch.no_grad(): self.H.weight.copy_(torch.eye(d))
        nn.init.normal_(self.W.weight,std=.1);nn.init.zeros_(self.W.bias)
    def encode(self,ids,emb):
        lengths=(ids!=0).sum(-1)
        return (emb(ids)*self.pe[lengths,:ids.shape[-1]]).sum(-2)
    def forward(self,memory,question,age,hops=None,return_trace=False):
        m=self.encode(memory,self.A)+self.TA(age)
        c=self.encode(memory,self.C)+self.TC(age)
        u=self.encode(question,self.B);us=[u];att=[];outputs=[]
        for _ in range(self.hops if hops is None else hops):
            e=torch.einsum("bmd,bd->bm",m,u).masked_fill(age==0,-1e9)
            p=torch.softmax(e,dim=-1);o=torch.einsum("bm,bmd->bd",p,c)
            u=self.H(u)+o
            att.append(p);outputs.append(o);us.append(u)
        logits=self.W(u)
        if return_trace:
            return logits,dict(attention=torch.stack(att,1),states=torch.stack(us,1),
                               reads=torch.stack(outputs,1),keys=m,values=c)
        return logits
class QuestionOnly(nn.Module):
    def __init__(self,V,L,Q,C,d=D):
        super().__init__();self.B=nn.Embedding(V,d,padding_idx=0);self.W=nn.Linear(d,C)
        self.register_buffer("pe",positional_table(max(L,Q),d))
        nn.init.normal_(self.B.weight,std=.1)
        with torch.no_grad():self.B.weight[0].zero_()
        nn.init.normal_(self.W.weight,std=.1);nn.init.zeros_(self.W.bias)
    def forward(self,memory,question,age,**unused):
        lengths=(question!=0).sum(-1)
        u=(self.B(question)*self.pe[lengths,:question.shape[-1]]).sum(-2)
        return self.W(u)
def tensors(arrays,name):
    return [torch.from_numpy(arrays[f"{name}_{k}"]) for k in ["memory","question","age","y"]]
@torch.no_grad()
def evaluate(model,ts,hops=None,with_trace=False):
    model.eval();logits=[];traces={}
    for start in range(0,len(ts[-1]),128):
        xx=[t[start:start+128] for t in ts[:3]]
        if with_trace:
            z,t=model(*xx,hops=hops,return_trace=True)
            for k,a in t.items():traces.setdefault(k,[]).append(a.cpu().numpy())
        else:z=model(*xx,hops=hops)
        logits.append(z)
    z=torch.cat(logits);y=ts[-1]
    metrics=dict(loss=float(F.cross_entropy(z,y)),correct=int((z.argmax(-1)==y).sum()),
                 total=len(y),accuracy=float((z.argmax(-1)==y).float().mean()))
    return metrics,z.numpy(),{k:np.concatenate(v) for k,v in traces.items()}
def train_route(model,name,initial,batches,sets,steps):
    model.load_state_dict(copy.deepcopy(initial));model.train()
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    hist=[];start=time.perf_counter()
    def checkpoint(step,last_loss):
        train=evaluate(model,sets["train"])[0];dev=evaluate(model,sets["dev"])[0]
        hist.append(dict(step=step,batch_loss=last_loss,train=train,dev=dev))
        print(name,step,json.dumps(dict(train=train,dev=dev)),flush=True)
    checkpoint(0,None)
    for step in range(1,steps+1):
        ii=torch.from_numpy(batches[step-1])
        model.train();opt.zero_grad(set_to_none=True)
        z=model(*[t[ii] for t in sets["train"][:3]])
        loss=F.cross_entropy(z,sets["train"][-1][ii]);loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),10.0)
        opt.step()
        if step%100==0 or step==steps:checkpoint(step,float(loss.detach()))
    seconds=time.perf_counter()-start
    model.eval();torch.save(model.state_dict(),OUT/f"{name}-final.pt")
    metrics={};output={}
    for split,ts in sets.items():
        m,z,t=evaluate(model,ts,with_trace=isinstance(model,MemoryReader))
        metrics[split]=m;output[f"{split}_logits"]=z;output[f"{split}_predictions"]=z.argmax(-1)
        if split=="test":
            for k,v in t.items():output[f"test_{k}"]=v
    np.savez_compressed(OUT/f"{name}-outputs.npz",**output)
    return dict(parameters=sum(p.numel() for p in model.parameters()),seconds=seconds,
                updates=steps,history=hist,metrics=metrics)
def select_cases(results,arrays,dataset):
    out={name:np.load(OUT/f"{name}-outputs.npz") for name in ["one-hop","three-hop","question-only"]}
    y=arrays["test_y"];one=out["one-hop"]["test_predictions"];three=out["three-hop"]["test_predictions"]
    lengths=(arrays["test_age"]>0).sum(1)
    def choose(mask):
        indices=np.flatnonzero(mask)
        return None if not len(indices) else int(sorted(indices,key=lambda i:(lengths[i],i))[0])
    chosen={"three_correct_one_wrong":choose((three==y)&(one!=y)),
            "one_correct_three_wrong":choose((one==y)&(three!=y)),
            "both_correct":choose((one==y)&(three==y)),
            "both_wrong":choose((one!=y)&(three!=y))}
    records={}
    for name,i in chosen.items():
        if i is None:continue
        row=dataset["rows"]["test"][i];n=int(lengths[i])
        records[name]=dict(index=i,selection="minimum number of retained facts, then lowest zero-based test index within the named outcome group",
            row=row,retained_line_ids=arrays["test_line_ids"][i,:n].tolist(),
            predictions={k:dataset["answers"][int(out[k]["test_predictions"][i])] for k in out},
            one_hop_attention=out["one-hop"]["test_attention"][i,:,:n].tolist(),
            three_hop_attention=out["three-hop"]["test_attention"][i,:,:n].tolist(),
            three_hop_states=out["three-hop"]["test_states"][i].tolist())
    write_json(OUT/"cases.json",records)
    return records
def fixed_followups(model,sets,arrays,results):
    all_rows=[];values={}
    for hops in [1,2,3,4,5]:
        metrics,z,t=evaluate(model,sets["test"],hops=hops,with_trace=True)
        all_rows.append(dict(hops=hops,**metrics));values[f"hops{hops}_logits"]=z
        values[f"hops{hops}_attention"]=t["attention"]
    # Keep the fixed trained checkpoint; only replace story contents with another test story.
    # Original answer labels stay: this measures dependence on the supplied context.
    perm=np.roll(np.arange(len(sets["test"][-1])),5)
    shifted=[sets["test"][0][perm],sets["test"][1],sets["test"][2][perm],sets["test"][3]]
    changed,z,_=evaluate(model,shifted)
    values["shifted_context_logits"]=z;values["shifted_context_permutation"]=perm
    np.savez_compressed(OUT/"followup-outputs.npz",**values)
    follow=dict(inference_hops=all_rows,shifted_context=changed,
        shifted_context_rule="Test question and original label are fixed; context and age are replaced by same question-position in the previous five-question test episode, cyclically. This input corruption is evaluated against original labels.")
    write_json(OUT/"followup.json",follow)
    return follow
def case_readouts():
    cases=json.load(open(OUT/"cases.json",encoding="utf-8"))
    config=json.load(open(OUT/"config.json",encoding="utf-8"))
    state=torch.load(OUT/"three-hop-final.pt",weights_only=True)
    rows={}
    for key,c in cases.items():
        h=torch.tensor(c["three_hop_states"],dtype=torch.float32)
        logits=F.linear(h,state["W.weight"],state["W.bias"])
        prob=torch.softmax(logits,dim=-1)
        rows[key]=dict(index=c["index"],hops=list(range(len(h))),logits=logits.tolist(),
            probabilities=prob.tolist(),predictions=[config["answers"][i] for i in logits.argmax(-1).tolist()])
    write_json(OUT/"case-readouts.json",rows)
    return rows
def make_figures(results=None):
    if results is None:results=json.load(open(OUT/"results.json",encoding="utf-8"))
    FIG.mkdir(parents=True,exist_ok=True)
    colors={"question-only":"#6b7280","one-hop":"#d97706","three-hop":"#1d4ed8"}
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    fig,axs=plt.subplots(1,2,figsize=(11.8,4.2),constrained_layout=True)
    for name,r in results["routes"].items():
        h=r["history"]
        axs[0].plot([x["step"] for x in h],[x["train"]["loss"] for x in h],label=name,color=colors[name])
        axs[1].plot([x["step"] for x in h],[x["dev"]["accuracy"] for x in h],label=name,color=colors[name])
    axs[0].set(xlabel="Actual optimizer updates",ylabel="Training cross entropy",title="900 training questions")
    axs[1].set(xlabel="Actual optimizer updates",ylabel="Development accuracy",ylim=(0,1.02),title="100 development questions")
    axs[1].legend();fig.savefig(FIG/"01-training.png",dpi=140);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11.8,4.2),constrained_layout=True)
    names=list(results["routes"]);xx=np.arange(3)
    for k,split in enumerate(["train","dev","test"]):
        yy=[results["routes"][n]["metrics"][split]["accuracy"] for n in names]
        axs[0].bar(xx+(k-1)*.24,yy,width=.24,label=split)
    axs[0].set(xticks=xx,xticklabels=names,ylim=(0,1.08),ylabel="Accuracy",title="Fixed final checkpoints");axs[0].legend()
    f=results["followup"]["inference_hops"]
    axs[1].plot([x["hops"] for x in f],[x["accuracy"] for x in f],"o-",color="#1d4ed8")
    for x in f:axs[1].annotate(f'{x["accuracy"]:.3f}',(x["hops"],x["accuracy"]),xytext=(0,8),textcoords="offset points",ha="center")
    axs[1].axvline(3,color="#64748b",ls="--",label="Training used 3 hops")
    axs[1].set(xticks=range(1,6),ylim=(0,1.05),xlabel="Hops at inference",ylabel="Test accuracy",title="Same three-hop checkpoint, 1,000 test questions");axs[1].legend(loc="lower right")
    fig.savefig(FIG/"02-results-and-hops.png",dpi=140);plt.close(fig)
    cases=json.load(open(OUT/"cases.json",encoding="utf-8"))
    key="three_correct_one_wrong" if "three_correct_one_wrong" in cases else "both_correct"
    c=cases[key];a=np.array(c["three_hop_attention"]);ids=c["retained_line_ids"];facts={s["line_id"]:s["text"] for s in c["row"]["story"]}
    labels=[f'{i}: {facts[i]}' for i in ids]
    fig,ax=plt.subplots(figsize=(11.8,max(3.8,.34*len(ids)+1.6)),constrained_layout=True)
    im=ax.imshow(a.T,aspect="auto",cmap="Blues",vmin=0,vmax=1)
    ax.set(xticks=range(a.shape[0]),xticklabels=[f"Read {k+1}" for k in range(a.shape[0])],
           yticks=range(len(ids)),yticklabels=labels,
           title=f'Test index {c["index"]}: {c["row"]["question"]}\nGold={c["row"]["answer"]}; one-hop={c["predictions"]["one-hop"]}; three-hop={c["predictions"]["three-hop"]}')
    for j in range(len(ids)):
        for i in range(a.shape[0]):
            ax.text(i,j,f"{a[i,j]:.3f}",ha="center",va="center",color="white" if a[i,j]>.55 else "#111827")
    fig.colorbar(im,ax=ax,label="Attention weight");fig.savefig(FIG/"03-memory-reads.png",dpi=140);plt.close(fig)
    readouts=case_readouts()
    failure="one_correct_three_wrong" if "one_correct_three_wrong" in cases else "both_wrong"
    if failure in cases:
        c=cases[failure];a=np.array(c["three_hop_attention"])
        ids=c["retained_line_ids"];facts={z["line_id"]:z["text"] for z in c["row"]["story"]}
        probs=np.array(readouts[failure]["probabilities"])[1:].T
        fig,axs=plt.subplots(1,2,figsize=(11.8,4.5),constrained_layout=True)
        im=axs[0].imshow(a.T,aspect="auto",cmap="Blues",vmin=0,vmax=1)
        axs[0].set(xticks=range(3),xticklabels=["read 1","read 2","read 3"],
            yticks=range(len(ids)),yticklabels=[f"{i}: {facts[i]}" for i in ids],
            title=f'Test index {c["index"]}: three-hop attention')
        im=axs[1].imshow(probs,aspect="auto",cmap="Blues",vmin=0,vmax=1)
        axs[1].set(xticks=range(3),xticklabels=["after 1","after 2","after 3"],
            yticks=range(6),yticklabels=results["config"]["answers"],
            title=f'Fixed answer head; gold = {c["row"]["answer"]}')
        for ax,data in [(axs[0],a.T),(axs[1],probs)]:
            for i in range(data.shape[0]):
                for j in range(data.shape[1]):
                    ax.text(j,i,f"{data[i,j]:.3f}",ha="center",va="center",
                        color="white" if data[i,j]>.55 else "#111827",fontsize=9)
        fig.colorbar(im,ax=list(axs),label="Probability")
        fig.savefig(FIG/"10-memory-failure.png",dpi=140);plt.close(fig)
def run(steps=DEFAULT_STEPS):
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(SEED);np.random.seed(SEED)
    arrays,meta=prepare_data();sets={s:tensors(arrays,s) for s in ["train","dev","test"]}
    V=len(meta["vocabulary"]);L=meta["max_word_length"];Q=meta["max_question_length"];C=len(meta["answers"])
    base=MemoryReader(V,L,Q,C,hops=3);initial=copy.deepcopy(base.state_dict())
    torch.save(initial,OUT/"memory-initial.pt")
    qonly=QuestionOnly(V,L,Q,C)
    with torch.no_grad():
        qonly.B.weight.copy_(base.B.weight);qonly.W.load_state_dict(base.W.state_dict())
    qinit=copy.deepcopy(qonly.state_dict());torch.save(qinit,OUT/"question-only-initial.pt")
    batches=np.random.default_rng(SEED+1).integers(0,len(sets["train"][-1]),size=(steps,BATCH),dtype=np.int64)
    np.save(OUT/"training-batches.npy",batches)
    cfg=dict(seed=SEED,dimension=D,max_memory=MAX_MEMORY,batch_size=BATCH,updates=steps,
             optimizer="Adam",learning_rate=.003,global_gradient_norm_clip=10,
             memory_tying="A,C,B,TA,TC,H,W shared across hops; question B separate; u_next=H u+sum p_i c_i",
             initialization="A/C/B/TA/TC/W normal std .1; PAD and classifier bias zero; H identity",
             position_encoding="MemN2N section 4.1 unnumbered position-encoding formula using actual sentence/query token length",
             training_loss="Mean six-class answer cross entropy; no support-fact supervision",
             checkpoint_rule="Fixed final update; train/dev monitored every 100; test evaluated only after training",
             implementation_differences="Small 32d recurrent memory reader; separate B and classifier W; Adam, fixed updates, no linear-start warmup or temporal-noise training. Released data v1-2, paper experiments v1.1.",
             versions=dict(torch=torch.__version__,numpy=np.__version__),**meta)
    write_json(OUT/"config.json",cfg)
    routes={}
    for name,hops in [("one-hop",1),("three-hop",3)]:
        model=MemoryReader(V,L,Q,C,hops=hops)
        routes[name]=train_route(model,name,initial,batches,sets,steps)
        if hops==3:trained_three=model
    routes["question-only"]=train_route(qonly,"question-only",qinit,batches,sets,steps)
    follow=fixed_followups(trained_three,sets,arrays,routes)
    dataset=json.load(open(OUT/"dataset.json",encoding="utf-8"));cases=select_cases(routes,arrays,dataset)
    results=dict(config=cfg,routes=routes,followup=follow,cases={k:v["index"] for k,v in cases.items()})
    write_json(OUT/"results.json",results);make_figures(results)
    print(json.dumps(dict(parameters={k:v["parameters"] for k,v in routes.items()},metrics={k:v["metrics"] for k,v in routes.items()},followup=follow,cases=results["cases"]),ensure_ascii=False),flush=True)
    return results
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--steps",type=int,default=DEFAULT_STEPS);ap.add_argument("--plot-only",action="store_true")
    a=ap.parse_args()
    if a.plot_only:make_figures()
    else:run(a.steps)
