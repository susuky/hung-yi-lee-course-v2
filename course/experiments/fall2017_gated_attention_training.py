"""Actual attention encoder-decoder training on a fixed synthetic reversal task.
Run from the repository: .qa/torch-env/Scripts/python.exe experiments/fall2017_gated_attention_training.py
Lecture convention: GRU reset before recurrent matrix; z retains old state.
The task, data, parameters, and training schedule here are our teaching experiment.
"""
from __future__ import annotations
import argparse, collections, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/fall2017-gated-attention"
PAD,BOS,EOS,VOCAB=0,1,2,11
SEED=20261121
torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)
def save_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def make_data():
    rng=random.Random(SEED); used=set()
    def get(n,length):
        rows=[]
        while len(rows)<n:
            x=tuple(rng.randrange(8) for _ in range(length))
            if x not in used: used.add(x);rows.append({"source":list(x),"target":list(reversed(x))})
        return rows
    data={name:[] for name in ["train","validation","test","long_test"]}
    for length in range(3,8):
        for name,n in [("train",200),("validation",40),("test",40)]:
            data[name].extend(get(n,length))
    for length in [8,9,10]:data["long_test"].extend(get(60,length))
    for rows in data.values():rng.shuffle(rows)
    return data
def batch(rows):
    lengths=torch.tensor([len(r["source"]) for r in rows])
    maxlen=int(lengths.max());src=torch.full((len(rows),maxlen),PAD,dtype=torch.long)
    target=torch.full((len(rows),maxlen+1),PAD,dtype=torch.long)
    for i,r in enumerate(rows):
        n=len(r["source"]);src[i,:n]=torch.tensor(r["source"])+3
        target[i,:n]=torch.tensor(r["target"])+3;target[i,n]=EOS
    return src,lengths,target
class LectureGRU(nn.Module):
    def __init__(self,input_size,hidden_size):
        super().__init__();self.hidden_size=hidden_size
        self.x=nn.Linear(input_size,3*hidden_size,bias=True)
        self.h=nn.Linear(hidden_size,3*hidden_size,bias=False)
    def forward(self,x,old):
        a_z,a_r,a_g=self.x(x).chunk(3,dim=-1)
        h_z,h_r,_=self.h(old).chunk(3,dim=-1)
        z=torch.sigmoid(a_z+h_z);r=torch.sigmoid(a_r+h_r)
        candidate=torch.tanh(a_g+F.linear(r*old,self.h.weight[2*self.hidden_size:]))
        return z*old+(1-z)*candidate
class AttentionReverser(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(VOCAB,16,padding_idx=PAD)
        self.forward_encoder=LectureGRU(16,32);self.backward_encoder=LectureGRU(16,32)
        self.decoder=LectureGRU(80,64)
        self.key=nn.Linear(64,48,bias=False);self.query=nn.Linear(64,48,bias=False)
        self.energy=nn.Linear(48,1,bias=True)
        self.initial=nn.Parameter(torch.zeros(64))
        self.output=nn.Linear(128,VOCAB)
    def encode(self,src,lengths):
        e=self.embedding(src);b,t,_=e.shape
        h=e.new_zeros(b,32);fw=[]
        for j in range(t):
            nxt=self.forward_encoder(e[:,j],h)
            h=torch.where((j<lengths)[:,None],nxt,h);fw.append(h)
        h=e.new_zeros(b,32);bw=[None]*t
        for j in range(t-1,-1,-1):
            nxt=self.backward_encoder(e[:,j],h)
            h=torch.where((j<lengths)[:,None],nxt,h);bw[j]=h
        states=torch.cat((torch.stack(fw,1),torch.stack(bw,1)),dim=-1)
        valid=torch.arange(t)[None,:]<lengths[:,None]
        return states,self.key(states),valid
    def step(self,previous,h,states,keys,valid):
        energies=self.energy(torch.tanh(keys+self.query(h)[:,None,:])).squeeze(-1)
        alpha=torch.softmax(energies.masked_fill(~valid,-torch.inf),dim=-1)
        context=torch.bmm(alpha[:,None,:],states).squeeze(1)
        nxt=self.decoder(torch.cat((self.embedding(previous),context),dim=-1),h)
        logits=self.output(torch.cat((nxt,context),dim=-1))
        return logits,nxt,alpha
    def teacher(self,src,lengths,target):
        states,keys,valid=self.encode(src,lengths);b=src.size(0)
        h=self.initial[None,:].expand(b,-1)
        previous=torch.full((b,),BOS,dtype=torch.long);logits=[]
        for j in range(target.size(1)):
            logit,h,_=self.step(previous,h,states,keys,valid);logits.append(logit)
            previous=target[:,j]
        return torch.stack(logits,1)
    @torch.no_grad()
    def greedy(self,src,lengths,max_steps):
        states,keys,valid=self.encode(src,lengths);b=src.size(0)
        h=self.initial[None,:].expand(b,-1);previous=torch.full((b,),BOS,dtype=torch.long)
        done=torch.zeros(b,dtype=torch.bool);seq=[[] for _ in range(b)];att=[[] for _ in range(b)]
        logprob=[0. for _ in range(b)]
        for _ in range(max_steps):
            logits,h,alpha=self.step(previous,h,states,keys,valid)
            lp=F.log_softmax(logits,dim=-1);previous=logits.argmax(-1)
            for i in range(b):
                if not done[i]:
                    token=int(previous[i]);seq[i].append(token)
                    logprob[i]+=float(lp[i,token]);att[i].append(alpha[i].tolist())
                    if token==EOS:done[i]=True
            if done.all():break
        return seq,logprob,att
    @torch.no_grad()
    def beam_one(self,src,lengths,width,max_steps):
        states,keys,valid=self.encode(src,lengths)
        active=[([],0.,self.initial[None,:].clone())];completed=[]
        for _ in range(max_steps):
            candidates=[]
            for sequence,score,h in active:
                previous=torch.tensor([sequence[-1] if sequence else BOS])
                logits,nxt,_=self.step(previous,h,states,keys,valid)
                lp=F.log_softmax(logits[0],dim=-1)
                vals,ids=torch.topk(lp,min(width,VOCAB))
                for value,token in zip(vals.tolist(),ids.tolist()):
                    row=(sequence+[token],score+value,nxt.clone())
                    if token==EOS:completed.append(row)
                    else:candidates.append(row)
            candidates.sort(key=lambda z:(-z[1],z[0]));active=candidates[:width]
            completed.sort(key=lambda z:(-z[1],z[0]));completed=completed[:width]
            if not active:break
            # Every future log probability is <= 0, so this is an admissible raw-score bound.
            if completed and completed[0][1]>=active[0][1]:break
        choices=completed+active
        choices.sort(key=lambda z:(-z[1],z[0]))
        return choices[0][0],choices[0][1]
def gold_tokens(row):return [d+3 for d in row["target"]]+[EOS]
def decode(seq):
    return [("EOS" if t==EOS else "PAD" if t==PAD else "BOS" if t==BOS else t-3) for t in seq]
@torch.no_grad()
def evaluate(model,rows,with_beam=False):
    model.eval();loss_sum=0.;n=0;correct=0;tokens_correct=0;token_total=0;cases=[]
    for start in range(0,len(rows),64):
        block=rows[start:start+64];src,lengths,target=batch(block)
        logits=model.teacher(src,lengths,target)
        loss_sum+=float(F.cross_entropy(logits.reshape(-1,VOCAB),target.reshape(-1),ignore_index=PAD,reduction="sum"))
        n+=int((target!=PAD).sum())
        pred,logp,att=model.greedy(src,lengths,max_steps=int(lengths.max())+3)
        for i,row in enumerate(block):
            gold=gold_tokens(row);hit=pred[i]==gold;correct+=int(hit)
            tokens_correct+=sum(a==b for a,b in zip(pred[i],gold));token_total+=len(gold)
            case=dict(source=row["source"],gold=decode(gold),greedy=decode(pred[i]),greedy_tokens=pred[i],
                      greedy_log_probability=logp[i],greedy_exact=hit,attention=att[i])
            if with_beam:
                bx,bl,_=batch([row]);bs,bp=model.beam_one(bx,bl,4,int(bl[0])+3)
                case.update(beam4=decode(bs),beam4_tokens=bs,beam4_log_probability=bp,beam4_exact=bs==gold)
            cases.append(case)
    result=dict(examples=len(rows),target_tokens=n,nll_sum=loss_sum,nll_per_token=loss_sum/n,
                perplexity=math.exp(loss_sum/n),greedy_exact_count=correct,greedy_exact=correct/len(rows),
                greedy_aligned_token_accuracy=tokens_correct/token_total,cases=cases)
    if with_beam:
        bc=sum(x["beam4_exact"] for x in cases);result.update(beam4_exact_count=bc,beam4_exact=bc/len(rows))
    return result
def plot_training(history,final):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11})
    fig,ax=plt.subplots(1,2,figsize=(10.4,4.5));steps=[r["step"] for r in history]
    ax[0].semilogy(steps,[r["validation_nll"] for r in history],marker="o",ms=3)
    ax[0].set(xlabel="Optimizer updates",ylabel="Validation NLL / target token",title="Teacher-forced validation")
    ax[1].plot(steps,[r["validation_exact"] for r in history],marker="o",ms=3,color="#217a65")
    ax[1].set(xlabel="Optimizer updates",ylabel="Exact sequence fraction",ylim=(-.02,1.02),title="Free-running greedy validation")
    for a in ax:a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/"training-curves.png",dpi=150);plt.close(fig)
    tests=final["best"]["test"]["cases"]
    case=next(c for c in tests if len(c["source"])==7 and c["greedy_exact"])
    a=np.array(case["attention"])[:,:len(case["source"])]
    fig,ax=plt.subplots(figsize=(8,5.6));im=ax.imshow(a,vmin=0,vmax=1,cmap="Blues",aspect="auto")
    ax.set(xticks=range(len(case["source"])),xticklabels=case["source"],
           yticks=range(len(case["greedy"])),yticklabels=case["greedy"],
           xlabel="Source digits (left to right)",ylabel="Generated token",
           title="Learned attention while reversing a held-out sequence")
    fig.colorbar(im,ax=ax,label="Attention probability",fraction=.035);fig.tight_layout()
    fig.savefig(OUT/"trained-reversal-attention.png",dpi=150);plt.close(fig)
    save_json(OUT/"plotted-attention-case.json",case)
def train(steps=1200):
    OUT.mkdir(parents=True,exist_ok=True);data=make_data();save_json(OUT/"reversal-data.json",data)
    torch.manual_seed(SEED);model=AttentionReverser();optimizer=torch.optim.Adam(model.parameters(),lr=.003)
    generator=torch.Generator().manual_seed(SEED+1)
    history=[];best=math.inf;start=time.monotonic()
    config=dict(seed=SEED,dtype="float64",threads=2,updates=steps,batch_size=64,optimizer="Adam",
      learning_rate_schedule={"updates_1_to_700":.003,"updates_701_onward":.001},gradient_norm_clip=1.,
      embedding=16,encoder_hidden_each_direction=32,decoder_hidden=64,attention_hidden=48,
      gru_convention="z retains old h; reset is applied before the recurrent candidate matrix",
      train_lengths=[3,4,5,6,7],long_test_lengths=[8,9,10],selection="lowest validation NLL per target token",
      loss="sum negative log probabilities for all non-PAD targets including EOS / number of those targets",
      decoding="raw sum log probabilities including EOS; beam 4; max source length + 3",
      tokens={"PAD":0,"BOS":1,"EOS":2,"digit_0_to_7":"3 to 10"},
      parameter_count=sum(p.numel() for p in model.parameters()),
      split_sizes={k:len(v) for k,v in data.items()})
    save_json(OUT/"training-config.json",config)
    for step in range(1,steps+1):
        model.train()
        if step==701:
            for group in optimizer.param_groups:group["lr"]=.001
        ids=torch.randint(len(data["train"]),(64,),generator=generator).tolist()
        src,lengths,target=batch([data["train"][i] for i in ids])
        logits=model.teacher(src,lengths,target)
        loss=F.cross_entropy(logits.reshape(-1,VOCAB),target.reshape(-1),ignore_index=PAD,reduction="sum")/(target!=PAD).sum()
        optimizer.zero_grad();loss.backward();norm=float(nn.utils.clip_grad_norm_(model.parameters(),1.));optimizer.step()
        if step==1 or step%100==0:
            val=evaluate(model,data["validation"])
            row=dict(step=step,training_batch_nll=float(loss.detach()),preclip_gradient_norm=norm,
               validation_nll=val["nll_per_token"],validation_exact=val["greedy_exact"],
               elapsed_seconds=time.monotonic()-start)
            history.append(row);print(json.dumps(row),flush=True)
            if val["nll_per_token"]<best:
                best=val["nll_per_token"];torch.save(dict(state_dict=model.state_dict(),step=step,config=config),OUT/"reversal-best.pt")
            save_json(OUT/"training-history.json",history)
    torch.save(dict(state_dict=model.state_dict(),step=steps,config=config),OUT/"reversal-last.pt")
    final={}
    for which in ["best","last"]:
        saved=torch.load(OUT/("reversal-"+which+".pt"),map_location="cpu",weights_only=True)
        model.load_state_dict(saved["state_dict"]);results={"step":saved["step"]}
        for split,rows in data.items():
            results[split]=evaluate(model,rows,with_beam=split in ["validation","test","long_test"])
            print(json.dumps(dict(checkpoint=which,split=split,**{k:v for k,v in results[split].items() if k!="cases"})),flush=True)
        final[which]=results
    save_json(OUT/"training-results.json",final);plot_training(history,final)
    save_json(OUT/"training-run.json",dict(completed=True,elapsed_seconds=time.monotonic()-start,
      torch=torch.__version__,numpy=np.__version__,best_step=final["best"]["step"],last_step=steps,
      parameter_count=config["parameter_count"]))
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--steps",type=int,default=1200)
    args=parser.parse_args();train(args.steps)
