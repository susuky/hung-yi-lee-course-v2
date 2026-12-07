"""A class-factored recurrent language model for the original MSR training texts."""
from pathlib import Path
import argparse, csv, json, math, time
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, PackedSequence

class SentenceData:
    def __init__(self, data, split):
        data=Path(data)
        self.tokens=np.load(data/(split+"-tokens.npy"),mmap_mode="r")
        self.offsets=np.load(data/(split+"-offsets.npy"),mmap_mode="r")
        self.lengths=np.diff(self.offsets)-1
    def __len__(self):return len(self.lengths)
    def sentence(self,i):return self.tokens[self.offsets[i]:self.offsets[i+1]].astype(np.int64)
    def batch(self, indices):
        indices=np.asarray(indices)
        indices=indices[np.argsort(-self.lengths[indices],kind="stable")]
        lengths=self.lengths[indices]
        x=np.zeros((len(indices),int(lengths.max())),dtype=np.int64);y=np.zeros_like(x)
        for j,i in enumerate(indices):
            s=self.sentence(int(i));x[j,:len(s)-1]=s[:-1];y[j,:len(s)-1]=s[1:]
        return torch.from_numpy(x),torch.from_numpy(y),torch.as_tensor(lengths.copy(),dtype=torch.long),indices

class ClassRNNLM(nn.Module):
    def __init__(self,vocab_size,hidden=32,classes=64):
        super().__init__();self.vocab_size=vocab_size;self.hidden=hidden;self.classes=classes
        self.slots=math.ceil(vocab_size/classes)
        self.embedding=nn.Embedding(vocab_size,hidden,padding_idx=0)
        self.rnn=nn.RNN(hidden,hidden,nonlinearity="tanh",batch_first=True)
        self.classifier=nn.Linear(hidden,classes)
        self.word_weight=nn.Parameter(torch.empty(classes,self.slots,hidden))
        self.word_bias=nn.Parameter(torch.zeros(classes,self.slots))
        for p in self.parameters():nn.init.uniform_(p,-.05,.05)
        with torch.no_grad():self.embedding.weight[0].zero_()
    def forward(self,x,y,lengths,details=False):
        packed=pack_padded_sequence(self.embedding(x),lengths.cpu(),batch_first=True,enforce_sorted=True)
        hidden,_=self.rnn(packed)
        targets=pack_padded_sequence(y,lengths.cpu(),batch_first=True,enforce_sorted=True).data
        cls=targets.remainder(self.classes);slot=torch.div(targets,self.classes,rounding_mode="floor")
        c_logits=self.classifier(hidden.data)
        w_logits=torch.bmm(self.word_weight[cls],hidden.data.unsqueeze(-1)).squeeze(-1)+self.word_bias[cls]
        ids=torch.arange(self.slots)[None,:]*self.classes+cls[:,None]
        valid=(ids>=2)&(ids<self.vocab_size)
        w_logits=w_logits.masked_fill(~valid,-torch.inf)
        nll=nn.functional.cross_entropy(c_logits,cls,reduction="none")+nn.functional.cross_entropy(w_logits,slot,reduction="none")
        if details:
            return nll,{"hidden":hidden.data,"targets":targets,"classes":cls,"slots":slot,"class_logits":c_logits,"word_logits":w_logits,"batch_sizes":packed.batch_sizes}
        return nll
    def token_losses(self,x,y,lengths):
        nll,detail=self.forward(x,y,lengths,True)
        padded,_=pad_packed_sequence(PackedSequence(nll,detail["batch_sizes"]),batch_first=True)
        return padded

def evaluate(model,data,batch_size=256,indices=None):
    model.eval();order=np.arange(len(data)) if indices is None else np.asarray(indices)
    order=order[np.argsort(-data.lengths[order],kind="stable")]
    total=0.;n=0
    with torch.no_grad():
        for b in range(0,len(order),batch_size):
            x,y,lengths,_=data.batch(order[b:b+batch_size])
            loss=model(x,y,lengths);total+=float(loss.double().sum());n+=loss.numel()
    model.train()
    return {"nll_sum":total,"target_tokens":n,"mean_nll":total/n,"perplexity":math.exp(total/n)}

def ordered_indices(data,rng,batch_size,bucket_batches=32):
    order=rng.permutation(len(data));chunks=[]
    for start in range(0,len(order),batch_size*bucket_batches):
        block=order[start:start+batch_size*bucket_batches]
        chunks.append(block[np.argsort(-data.lengths[block],kind="stable")])
    return np.concatenate(chunks)

def train(data_dir,out,config):
    torch.set_num_threads(config["threads"]);torch.manual_seed(config["seed"])
    data_dir=Path(data_dir);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    vocab=json.loads((data_dir/"vocabulary.json").read_text(encoding="utf-8"))["tokens"]
    train_data=SentenceData(data_dir,"train");valid_data=SentenceData(data_dir,"validation")
    model=ClassRNNLM(len(vocab),config["hidden"],config["classes"])
    optimizer=torch.optim.SGD(model.parameters(),lr=config["learning_rate"],momentum=config["momentum"])
    initial={k:v.detach().clone() for k,v in model.state_dict().items()}
    torch.save({"state_dict":initial,"config":config,"vocab_size":len(vocab)},out/"initial.pt")
    parameter_count=sum(p.numel() for p in model.parameters())
    monitor_rng=np.random.default_rng(config["seed"]+1)
    monitor_indices=monitor_rng.choice(len(valid_data),min(config["monitor_sentences"],len(valid_data)),replace=False)
    np.save(out/"monitor-sentence-indices.npy",monitor_indices)
    t0=time.perf_counter();history=[];monitors=[];best_loss=math.inf;best_step=0;global_step=0
    monitor=evaluate(model,valid_data,config["batch_size"],monitor_indices)
    monitor.update({"step":0,"epoch":0,"elapsed_seconds":time.perf_counter()-t0});monitors.append(monitor)
    print(json.dumps({"event":"initial","parameter_count":parameter_count,"train_sentences":len(train_data),"validation_sentences":len(valid_data),"monitor":monitor}),flush=True)
    rng=np.random.default_rng(config["seed"])
    for epoch in range(1,config["epochs"]+1):
        order=ordered_indices(train_data,rng,config["batch_size"])
        if config["max_training_sentences"]:order=order[:config["max_training_sentences"]]
        np.save(out/("epoch-%02d-order.npy"%epoch),order)
        n_batches=math.ceil(len(order)/config["batch_size"]);cuts=set(int(math.ceil(n_batches*q/4)) for q in range(1,5))
        epoch_total=0.;epoch_tokens=0
        for b,start in enumerate(range(0,len(order),config["batch_size"]),1):
            x,y,lengths,indices=train_data.batch(order[start:start+config["batch_size"]])
            optimizer.zero_grad(set_to_none=True)
            nll,detail=model(x,y,lengths,True);loss=nll.mean();loss.backward()
            if global_step==0:
                first={"inputs":x.numpy(),"targets_padded":y.numpy(),"lengths":lengths.numpy(),"sentence_indices":indices,"token_losses":nll.detach().numpy()}
                first.update({k:v.detach().numpy() for k,v in detail.items()})
                for name,p in model.named_parameters():first["raw_gradient__"+name]=p.grad.detach().numpy().copy()
            norm=float(nn.utils.clip_grad_norm_(model.parameters(),config["clip_norm"]))
            if global_step==0:
                for name,p in model.named_parameters():first["used_gradient__"+name]=p.grad.detach().numpy().copy()
            optimizer.step();global_step+=1
            if global_step==1:
                for name,p in model.named_parameters():first["after__"+name]=p.detach().numpy().copy()
                np.savez_compressed(out/"first-update.npz",**first)
            amount=nll.numel();epoch_total+=float(nll.detach().double().sum());epoch_tokens+=amount
            history.append({"step":global_step,"epoch":epoch,"batch":b,"sentences":len(indices),"target_tokens":amount,"mean_nll":float(loss.detach()),"gradient_norm_before_clip":norm,"learning_rate":config["learning_rate"],"elapsed_seconds":time.perf_counter()-t0})
            if b%100==0:
                print(json.dumps({"event":"progress","epoch":epoch,"batch":b,"batches":n_batches,"step":global_step,"running_mean_nll":epoch_total/epoch_tokens,"seconds":time.perf_counter()-t0}),flush=True)
            if b in cuts:
                m=evaluate(model,valid_data,config["batch_size"],monitor_indices)
                m.update({"step":global_step,"epoch":epoch,"elapsed_seconds":time.perf_counter()-t0});monitors.append(m)
                state={"state_dict":model.state_dict(),"optimizer_state":optimizer.state_dict(),"config":config,"vocab_size":len(vocab),"step":global_step,"epoch":epoch,"monitor":m}
                torch.save(state,out/("checkpoint-%06d.pt"%global_step))
                if m["mean_nll"]<best_loss:
                    best_loss=m["mean_nll"];best_step=global_step;torch.save(state,out/"best.pt")
                print(json.dumps({"event":"monitor",**m,"best_step":best_step}),flush=True)
                (out/"progress.json").write_text(json.dumps({"config":config,"parameter_count":parameter_count,"history":history,"monitors":monitors,"best_step":best_step},indent=2),encoding="utf-8")
    torch.save({"state_dict":model.state_dict(),"optimizer_state":optimizer.state_dict(),"config":config,"vocab_size":len(vocab),"step":global_step},out/"last.pt")
    best=torch.load(out/"best.pt",map_location="cpu",weights_only=False);model.load_state_dict(best["state_dict"])
    full_validation=evaluate(model,valid_data,config["batch_size"])
    report={"config":config,"data_directory":data_dir.as_posix(),"vocab_size":len(vocab),"class_rule":"class(word)=word_id % classes; slot(word)=word_id // classes; output excludes PAD and BOS","parameter_count":parameter_count,"train_sentences_available":len(train_data),"validation_sentences":len(valid_data),"steps":global_step,"best_step":best_step,"selection":"minimum mean NLL on fixed validation-book sentence subset; full validation measured after selection","monitor_sentence_count":len(monitor_indices),"full_validation":full_validation,"history":history,"monitors":monitors,"elapsed_seconds":time.perf_counter()-t0}
    (out/"training-results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    with (out/"training-history.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
    print(json.dumps({"event":"completed","steps":global_step,"best_step":best_step,"full_validation":full_validation,"seconds":report["elapsed_seconds"]}),flush=True)
    return report
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--data",default=str(Path(__file__).parent/"data"));ap.add_argument("--out",default=str(Path(__file__).parent/"training"));ap.add_argument("--epochs",type=int,default=2);ap.add_argument("--batch-size",type=int,default=256);ap.add_argument("--hidden",type=int,default=32);ap.add_argument("--classes",type=int,default=64);ap.add_argument("--learning-rate",type=float,default=.15);ap.add_argument("--momentum",type=float,default=.9);ap.add_argument("--clip-norm",type=float,default=5.);ap.add_argument("--seed",type=int,default=2015);ap.add_argument("--threads",type=int,default=4);ap.add_argument("--monitor-sentences",type=int,default=8192);ap.add_argument("--max-training-sentences",type=int,default=0);a=ap.parse_args();cfg=vars(a).copy();d=cfg.pop("data");o=cfg.pop("out");train(d,o,cfg)
