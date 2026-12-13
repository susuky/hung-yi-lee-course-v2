"""Transformer 2019 跟做：數字推導、遮罩、位置與反轉序列。"""
from pathlib import Path
import argparse, itertools, json, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/results/transformer-2019"
FIG=ROOT/"assets/experiments/transformer-2019"
PAD,BOS,EOS=0,1,2
VOCAB=11
torch.set_num_threads(2)

def softmax(a):
    e=np.exp(a-np.max(a,axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)

def positional(n,d):
    p=torch.arange(n,dtype=torch.float32)[:,None]
    w=torch.exp(torch.arange(0,d,2,dtype=torch.float32)*(-math.log(10000)/d))
    pe=torch.zeros(n,d)
    pe[:,0::2]=torch.sin(p*w)
    pe[:,1::2]=torch.cos(p*w)
    return pe

class Attention(nn.Module):
    def __init__(self,d=48,heads=4):
        super().__init__()
        self.heads,self.dk=heads,d//heads
        self.q,self.k,self.v,self.o=[nn.Linear(d,d) for _ in range(4)]
        self.last_weights=None
    def forward(self,query,key,value,blocked=None,key_padding=None):
        b,n,_=query.shape
        m=key.shape[1]
        def split(x,linear):
            return linear(x).view(b,-1,self.heads,self.dk).transpose(1,2)
        q,k,v=split(query,self.q),split(key,self.k),split(value,self.v)
        scores=q@k.transpose(-2,-1)/math.sqrt(self.dk)
        if blocked is not None: scores=scores.masked_fill(blocked[None,None],float("-inf"))
        if key_padding is not None: scores=scores.masked_fill(key_padding[:,None,None,:],float("-inf"))
        weights=scores.softmax(-1)
        self.last_weights=weights.detach()
        output=(weights@v).transpose(1,2).contiguous().view(b,n,-1)
        return self.o(output)

class EncoderBlock(nn.Module):
    def __init__(self,d=48):
        super().__init__()
        self.attn=Attention(d)
        self.ffn=nn.Sequential(nn.Linear(d,4*d),nn.ReLU(),nn.Linear(4*d,d))
        self.norm1,self.norm2=nn.LayerNorm(d),nn.LayerNorm(d)
    def forward(self,x,pad=None):
        x=self.norm1(x+self.attn(x,x,x,key_padding=pad))
        return self.norm2(x+self.ffn(x))

class DecoderBlock(nn.Module):
    def __init__(self,d=48):
        super().__init__()
        self.self_attn,self.cross_attn=Attention(d),Attention(d)
        self.ffn=nn.Sequential(nn.Linear(d,4*d),nn.ReLU(),nn.Linear(4*d,d))
        self.norm1,self.norm2,self.norm3=nn.LayerNorm(d),nn.LayerNorm(d),nn.LayerNorm(d)
    def forward(self,x,memory,blocked,src_pad=None,tgt_pad=None):
        x=self.norm1(x+self.self_attn(x,x,x,blocked,tgt_pad))
        x=self.norm2(x+self.cross_attn(x,memory,memory,key_padding=src_pad))
        return self.norm3(x+self.ffn(x))

class TinyTransformer(nn.Module):
    def __init__(self,use_position=True,d=48):
        super().__init__()
        self.use_position,self.d=use_position,d
        self.embedding=nn.Embedding(VOCAB,d,padding_idx=PAD)
        self.register_buffer("pe",positional(64,d))
        self.encoder=nn.ModuleList([EncoderBlock(d) for _ in range(2)])
        self.decoder=nn.ModuleList([DecoderBlock(d) for _ in range(2)])
        self.output=nn.Linear(d,VOCAB)
    def embed(self,tokens):
        x=self.embedding(tokens)*math.sqrt(self.d)
        return x+self.pe[:tokens.shape[1]] if self.use_position else x
    def encode(self,src):
        x=self.embed(src)
        for layer in self.encoder: x=layer(x,src.eq(PAD))
        return x
    def decode(self,tgt,memory,src_pad):
        x=self.embed(tgt)
        n=tgt.shape[1]
        blocked=torch.triu(torch.ones(n,n,dtype=torch.bool,device=tgt.device),diagonal=1)
        for layer in self.decoder: x=layer(x,memory,blocked,src_pad,tgt.eq(PAD))
        return self.output(x)
    def forward(self,src,tgt):
        return self.decode(tgt,self.encode(src),src.eq(PAD))
    @torch.no_grad()
    def generate(self,src,limit=5):
        self.eval()
        memory=self.encode(src)
        tokens=torch.full((len(src),1),BOS,dtype=torch.long,device=src.device)
        finished=torch.zeros(len(src),dtype=torch.bool,device=src.device)
        for _ in range(limit):
            nxt=self.decode(tokens,memory,src.eq(PAD))[:,-1].argmax(-1)
            nxt=torch.where(finished,torch.full_like(nxt,EOS),nxt)
            tokens=torch.cat((tokens,nxt[:,None]),dim=1)
            finished|=nxt.eq(EOS)
            if finished.all(): break
        return tokens[:,1:]

def make_data(seed=2026):
    all_x=torch.tensor(list(itertools.product(range(3,VOCAB),repeat=4)))
    order=torch.randperm(len(all_x),generator=torch.Generator().manual_seed(seed))
    all_x=all_x[order]
    all_y=torch.cat((all_x.flip(1),torch.full((len(all_x),1),EOS)),dim=1)
    return (all_x[:3072],all_y[:3072]),(all_x[3072:3584],all_y[3072:3584]),(all_x[3584:],all_y[3584:])

def teacher_input(y):
    return torch.cat((torch.full((len(y),1),BOS,dtype=torch.long),y[:,:-1]),dim=1)

@torch.no_grad()
def evaluate(model,data):
    model.eval()
    x,y=data
    logits=model(x,teacher_input(y))
    pred=model.generate(x)
    if pred.shape[1]<y.shape[1]: pred=F.pad(pred,(0,y.shape[1]-pred.shape[1]),value=EOS)
    return {"loss":F.cross_entropy(logits.flatten(0,1),y.flatten()).item(),
            "teacher_token_accuracy":logits.argmax(-1).eq(y).float().mean().item(),
            "greedy_token_accuracy":pred.eq(y).float().mean().item(),
            "greedy_sequence_accuracy":pred.eq(y).all(-1).float().mean().item()}

def train_model(use_position,steps=1200,seed=23):
    torch.manual_seed(seed)
    model=TinyTransformer(use_position)
    train,valid,test=make_data()
    optimizer=torch.optim.Adam(model.parameters(),lr=0.002)
    generator=torch.Generator().manual_seed(seed+100)
    records=[]
    start=time.perf_counter()
    for step in range(1,steps+1):
        model.train()
        idx=torch.randint(len(train[0]),(64,),generator=generator)
        x,y=train[0][idx],train[1][idx]
        logits=model(x,teacher_input(y))
        loss=F.cross_entropy(logits.flatten(0,1),y.flatten())
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1)
        optimizer.step()
        if step==1 or step%100==0 or step==steps:
            val=evaluate(model,valid)
            row={"step":step,"training_batch_loss":loss.item(),**val}
            records.append(row)
            print(json.dumps({"position":use_position,**row}),flush=True)
    result={"use_position":use_position,"steps":steps,"seed":seed,"elapsed_seconds":time.perf_counter()-start,
            "parameters":sum(p.numel() for p in model.parameters()),"validation":evaluate(model,valid),
            "test":evaluate(model,test),"curve":records}
    x,y=test
    pred=model.generate(x[:12])
    result["examples"]=[{"input":a.tolist(),"expected":b.tolist(),"predicted":c.tolist()} for a,b,c in zip(x[:12],y[:12],pred)]
    return model,result

def numeric_experiments():
    q=np.array([[1.,0.]])
    k=np.array([[1.,0.],[0.,1.],[1.,1.]])
    v=np.array([[1.,0.],[0.,2.],[3.,1.]])
    scores=q@k.T/math.sqrt(2)
    p=softmax(scores)
    rng=np.random.default_rng(17)
    x=rng.normal(size=(4,4))
    wq,wk,wv=[rng.normal(size=(4,4)) for _ in range(3)]
    def attend(z):
        qq,kk,vv=z@wq,z@wk,z@wv
        return softmax(qq@kk.T/2)@vv
    perm=np.array([2,0,3,1])
    plain=float(np.abs(attend(x[perm])-attend(x)[perm]).max())
    pe=positional(4,4).numpy()
    with_pos=float(np.abs(attend(x[perm]+pe)-attend(x+pe)[perm]).max())
    torch.manual_seed(7)
    attn=Attention(d=8,heads=2).double()
    a=torch.randn(1,4,8,dtype=torch.float64)
    causal=torch.triu(torch.ones(4,4,dtype=torch.bool),1)
    original=attn(a,a,a,blocked=causal)
    weights=attn.last_weights[0,0].numpy()
    changed=a.clone();changed[:,3]+=100
    altered=attn(changed,changed,changed,blocked=causal)
    causal_error=(original[:,:3]-altered[:,:3]).abs().max().item()
    padded=torch.tensor([[False,False,False,True]])
    pad_original=attn(a,a,a,key_padding=padded)
    pad_changed=attn(a,changed,changed,key_padding=padded)
    pad_error=(pad_original-pad_changed).abs().max().item()
    z=torch.tensor([1.,2.,3.,4.],dtype=torch.float64)
    ln=F.layer_norm(z,(4,),eps=1e-5)
    out={"query":q.tolist(),"keys":k.tolist(),"values":v.tolist(),"scaled_scores":scores.tolist(),
         "weights":p.tolist(),"attention_output":(p@v).tolist(),"permutation_max_error":plain,
         "fixed_position_permutation_max_difference":with_pos,"causal_prefix_max_error":causal_error,
         "padding_key_max_error":pad_error,"layer_norm":ln.tolist(),"causal_weights":weights.tolist()}
    fig,axs=plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    axs[0].bar(["key 1","key 2","key 3"],p[0],color=["#177e89","#d1495b","#177e89"])
    axs[0].set(title="One query: softmax weights",ylim=(0,1),ylabel="Weight")
    for i,weight in enumerate(p[0]): axs[0].text(i,weight+.03,f"{weight:.4f}",ha="center")
    im=axs[1].imshow(weights,vmin=0,vmax=1,cmap="Blues")
    axs[1].set(title="Causal attention (one head)",xlabel="Key position",ylabel="Query position",xticks=range(4),yticks=range(4))
    for i in range(4):
        for j in range(4): axs[1].text(j,i,f"{weights[i,j]:.2f}",ha="center",va="center")
    fig.colorbar(im,ax=axs[1]);fig.savefig(FIG/"attention-masks.png",dpi=160);plt.close(fig)
    return out

def main(steps=1200):
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    numeric=numeric_experiments()
    models=[];runs=[]
    for use_position in [True,False]:
        model,run=train_model(use_position,steps)
        models.append(model);runs.append(run)
        torch.save(model.state_dict(),OUT/("with-position.pt" if use_position else "without-position.pt"))
    sample=torch.tensor([[3,4,5,6]])
    models[0](sample,torch.tensor([[BOS,6,5,4,3]]))
    weights=models[0].decoder[-1].cross_attn.last_weights[0].mean(0).numpy()
    fig,ax=plt.subplots(figsize=(6,4),layout="constrained")
    im=ax.imshow(weights,cmap="Blues",vmin=0,vmax=1)
    ax.set(xticks=range(4),xticklabels=["3","4","5","6"],yticks=range(5),yticklabels=["BOS → 6","6 → 5","5 → 4","4 → 3","3 → EOS"],xlabel="Source token",ylabel="Decoder input → target",title="Learned cross-attention: mean of four heads")
    fig.colorbar(im,ax=ax);fig.savefig(FIG/"cross-attention.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    for run,color in zip(runs,["#177e89","#d1495b"]):
        c=run["curve"];label="With position" if run["use_position"] else "Without position"
        axs[0].plot([x["step"] for x in c],[x["loss"] for x in c],label=label,color=color)
        axs[1].plot([x["step"] for x in c],[x["greedy_sequence_accuracy"] for x in c],label=label,color=color)
    axs[0].set(xlabel="Training step",ylabel="Validation cross-entropy",title="Same data and initial seed")
    axs[1].set(xlabel="Training step",ylabel="Validation exact sequence accuracy",ylim=(0,1.02),title="Autoregressive generation")
    for ax in axs: ax.legend()
    fig.savefig(FIG/"position-ablation.png",dpi=160);plt.close(fig)
    result={"date":"2026-11-20","torch":torch.__version__,"device":"cpu","threads":2,
            "task":"reverse four symbols drawn from eight symbols, then EOS",
            "split":{"train":3072,"validation":512,"test":512,"disjoint_sequences":True},
            "numeric":numeric,"runs":runs,"cross_attention":weights.tolist()}
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"saved":str(OUT/"results.json"),"test":[r["test"] for r in runs]},ensure_ascii=False),flush=True)
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--steps",type=int,default=1200)
    main(parser.parse_args().steps)
