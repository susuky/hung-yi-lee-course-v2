"""Re-runnable teaching experiment for ML2017 Fall HW4.

python sentiment_lab.py prepare --data PATH
python sentiment_lab.py train --model rnn-keep
python sentiment_lab.py train --model rnn-drop
python sentiment_lab.py train --model bow
python sentiment_lab.py extend --mode semi
python sentiment_lab.py extend --mode control
python sentiment_lab.py finish --data PATH
python sentiment_lab.py predict --checkpoint PATH --input testing_data.txt --output answer.csv

The experiment uses a small specified subset of the original Twitter data.
The original TA's Keras 2.0.8 settings are documented separately in the lesson.
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse,csv,json,re,time,copy,math
import numpy as np
import torch
from torch import nn
from scipy import sparse

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"training"
PATTERN=r"\w+(?:['’]\w+)*|[^\w\s]"
QUERIES=["today is a good day, but it is hot","today is hot, but it is a good day",
         "i feel icky , i need a hug",
         "thanks ! i love the color selectors , btw . that ' s a great way to search and list .",
         "this is good !","this is good ?","this is not good","this is good"]
CONFIG={"seed":17,"vocab_size":6000,"max_length":40,"embedding_dim":32,
        "hidden_dim":48,"dense_dim":32,"epochs":6,"batch_size":128,
        "learning_rate":0.001,"l2_dense":0.0001,"gradient_clip":5.0,
        "training_examples":20000,"validation_examples":4000,
        "heldout_examples":4000,"unlabeled_pool":20000,
        "pseudo_threshold":0.1,"semi_rounds":3,"steps_per_round":200,
        "evaluate_every":50,"cpu_threads":4,
        "token_pattern":PATTERN,"padding":"pre","truncation":"pre",
        "unseen_word_policy":"omit","padding_embedding":"trainable",
        "mask_zero":False,"rnn_gate_activation":"sigmoid (PyTorch LSTM)",
        "dropout":0.0,"best_checkpoint":"strictly highest validation accuracy; first tie retained"}
def write_json(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    def enc(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2,default=enc)+"\n",encoding="utf-8")
def read_json(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def tokens(text,punctuation=True):
    ts=re.findall(PATTERN,text.lower())
    return ts if punctuation else [t for t in ts if any(c.isalnum() for c in t)]
def read_labeled(path):
    texts=[];ys=[]
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        label,_,text=line.partition("+++$+++")
        ys.append(int(label.strip()));texts.append(text.strip())
    return texts,np.array(ys,dtype=np.int64)
def encode(texts,vocab,punctuation=True,maxlen=40):
    out=np.zeros((len(texts),maxlen),dtype=np.int64)
    lens=[];full=[]
    for i,s in enumerate(texts):
        ids=[vocab[t] for t in tokens(s,punctuation) if t in vocab]
        full.append(ids);lens.append(len(ids))
        ids=ids[-maxlen:]
        if ids:out[i,-len(ids):]=ids
    return out,np.array(lens,dtype=np.int64),full
def make_bow(full,vocab_size):
    indptr=[0];indices=[];data=[]
    for ids in full:
        c=Counter(ids)
        for k in sorted(c):indices.append(k);data.append(c[k])
        indptr.append(len(indices))
    return sparse.csr_matrix((np.array(data,dtype=np.float32),np.array(indices,dtype=np.int32),
                              np.array(indptr,dtype=np.int32)),shape=(len(full),vocab_size))
def prepare(data,labeled_path=None,unlabeled_path=None):
    OUT.mkdir(parents=True,exist_ok=True);data=Path(data)
    texts,y=read_labeled(Path(labeled_path) if labeled_path is not None else data/"training_label.txt")
    first={};labels=defaultdict(set)
    for i,s in enumerate(texts):
        first.setdefault(s,i);labels[s].add(int(y[i]))
    good=np.array([i for s,i in first.items() if len(labels[s])==1],dtype=np.int64)
    rng=np.random.default_rng(CONFIG["seed"]);order=rng.permutation(good)
    a=CONFIG["training_examples"];b=a+CONFIG["validation_examples"];c=b+CONFIG["heldout_examples"]
    split_ids={"train":order[:a],"valid":order[a:b],"test":order[b:c]}
    counts=Counter(t for i in split_ids["train"] for t in tokens(texts[i],True))
    ranked=sorted(counts,key=lambda t:-counts[t])[:CONFIG["vocab_size"]-1]
    vocab={t:i+1 for i,t in enumerate(ranked)}
    unlab=(Path(unlabeled_path) if unlabeled_path is not None else data/"training_nolabel.txt").read_text(encoding="utf-8").splitlines()
    unlab_ids=[];seen=set(first)
    for i in rng.permutation(len(unlab)):
        s=unlab[int(i)].strip()
        if s in seen:continue
        seen.add(s);unlab_ids.append(int(i))
        if len(unlab_ids)==CONFIG["unlabeled_pool"]:break
    raw={};arr={};statistics={}
    for name,ids in split_ids.items():
        ss=[texts[int(i)] for i in ids]
        raw[name]={"original_indices":ids.tolist(),"text":ss,"labels":y[ids].tolist()}
    raw["unlabeled"]={"original_indices":unlab_ids,"text":[unlab[i].strip() for i in unlab_ids]}
    raw["queries"]={"text":QUERIES}
    for name,d in raw.items():
        ss=d["text"]
        for mode,punct in [("keep",True),("drop",False)]:
            x,ln,full=encode(ss,vocab,punct,CONFIG["max_length"])
            arr[name+"_"+mode]=x;arr[name+"_"+mode+"_length"]=ln
            if mode=="keep":
                sparse.save_npz(OUT/(name+"-bow.npz"),make_bow(full,len(vocab)+1))
            statistics[name+"_"+mode]={"rows":len(ss),"empty":int(np.sum(ln==0)),
                "truncated":int(np.sum(ln>CONFIG["max_length"])),
                "mean_known_tokens":float(np.mean(ln)),"max_known_tokens":int(np.max(ln))}
        if "labels" in d:arr[name+"_y"]=np.array(d["labels"],dtype=np.float32)
    np.savez_compressed(OUT/"data.npz",**arr)
    np.savez_compressed(OUT/"split-indices.npz",**split_ids,unlabeled=np.array(unlab_ids,dtype=np.int64))
    orders=np.stack([np.random.default_rng(CONFIG["seed"]+100+ep).permutation(a)
                     for ep in range(CONFIG["epochs"])])
    np.savez_compressed(OUT/"epoch-orders.npz",orders=orders)
    write_json(OUT/"config.json",CONFIG);write_json(OUT/"vocabulary.json",vocab)
    write_json(OUT/"raw-subsets.json",raw)
    report={"original_labeled":len(texts),"original_unlabeled":len(unlab),
        "label_counts":{str(k):int(v) for k,v in Counter(y).items()},
        "unique_text":len(first),"duplicate_rows":len(texts)-len(first),
        "texts_with_conflicting_labels":sum(len(v)>1 for v in labels.values()),
        "eligible_unique_consistent_text":len(good),
        "selection":"First occurrence per identical text; discard conflicting-label groups, then seed17 permutation.",
        "split_counts":{k:len(v) for k,v in split_ids.items()},
        "unlabeled_selection":"Seed17 permutation after split permutation; omit all labeled texts and repeated unlabeled texts.",
        "vocabulary_fit":"training text only, punctuation retained; equal frequency follows first occurrence",
        "vocabulary_size_including_pad":len(vocab)+1,"statistics":statistics,
        "split_label_counts":{k:{str(int(t)):int(n) for t,n in Counter(y[v]).items()} for k,v in split_ids.items()},
        "source_data":str(data)}
    write_json(OUT/"data-report.json",report)
    print(json.dumps(report,ensure_ascii=False),flush=True)

class SentimentModel(nn.Module):
    def __init__(self,kind,cfg,vocab_size):
        super().__init__();self.kind=kind
        if kind=="bow":
            self.hidden=nn.Linear(vocab_size,cfg["dense_dim"])
        else:
            self.embedding=nn.Embedding(vocab_size,cfg["embedding_dim"])
            self.lstm=nn.LSTM(cfg["embedding_dim"],cfg["hidden_dim"],batch_first=True)
            self.hidden=nn.Linear(cfg["hidden_dim"],cfg["dense_dim"])
        self.output=nn.Linear(cfg["dense_dim"],1)
    def forward(self,x,return_details=False):
        if self.kind=="bow":
            h=x
        else:
            emb=self.embedding(x);seq,(hn,cn)=self.lstm(emb);h=seq[:,-1]
        pre=self.hidden(h);act=torch.relu(pre);z=self.output(act).squeeze(-1)
        if return_details:
            d={"sentence_representation":h,"hidden_preactivation":pre,"hidden_activation":act}
            if self.kind!="bow":d.update(embedding=emb,lstm_sequence=seq,last_cell=cn)
            return z,d
        return z
def settings():
    torch.set_num_threads(CONFIG["cpu_threads"])
    torch.manual_seed(CONFIG["seed"])
    return read_json(OUT/"config.json"),read_json(OUT/"vocabulary.json")
def load_data(kind):
    z=np.load(OUT/"data.npz");mode="drop" if kind=="rnn-drop" else "keep"
    d={}
    for s in ["train","valid","test","unlabeled","queries"]:
        d[s]=sparse.load_npz(OUT/(s+"-bow.npz")) if kind=="bow" else z[s+"_"+mode]
    return d,{s:z[s+"_y"] for s in ["train","valid","test"]}
def batch_tensor(x,ids=None):
    a=x if ids is None else x[ids]
    if sparse.issparse(a):return torch.from_numpy(a.toarray().astype(np.float32))
    return torch.from_numpy(np.asarray(a,dtype=np.int64))
@torch.no_grad()
def infer(model,x,batch_size=512):
    model.eval();zs=[]
    for a in range(0,x.shape[0],batch_size):
        zs.append(model(batch_tensor(x[a:a+batch_size])).cpu().numpy())
    logits=np.concatenate(zs).astype(np.float64)
    probs=np.exp(-np.logaddexp(0.,-logits))
    return {"logits":logits,"probabilities":probs,"prediction":(probs>=.5).astype(np.int64)}
def metrics(pred,y):
    z=pred["logits"];y=np.asarray(y)
    losses=np.logaddexp(0.,z)-y*z
    return {"n":len(y),"bce":float(losses.mean()),"accuracy":float(np.mean(pred["prediction"]==y)),
        "correct":int(np.sum(pred["prediction"]==y))}
def save_checkpoint(path,model,opt,step,cfg,kind,extra=None):
    torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"step":step,
        "config":cfg,"kind":kind,"vocab_size":len(read_json(OUT/"vocabulary.json"))+1,
        "extra":extra or {}},path)
def build_from(path):
    ck=torch.load(path,map_location="cpu",weights_only=False)
    model=SentimentModel(ck["kind"],ck["config"],ck["vocab_size"])
    model.load_state_dict(ck["model"])
    return model,ck
def one_update(model,opt,x,y,cfg,record=None):
    model.train();opt.zero_grad(set_to_none=True)
    logits,details=model(x,return_details=True)
    ce=torch.nn.functional.binary_cross_entropy_with_logits(logits,y)
    reg=cfg["l2_dense"]*torch.sum(model.hidden.weight**2);loss=ce+reg
    loss.backward()
    if record is not None:
        arrays={"input":x.detach().numpy(),"target":y.detach().numpy(),
            "logits":logits.detach().numpy(),**{k:v.detach().numpy() for k,v in details.items()}}
        for n,p in model.named_parameters():
            arrays["before__"+n]=p.detach().numpy().copy()
            arrays["raw_gradient__"+n]=p.grad.detach().numpy().copy()
    norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["gradient_clip"]))
    if record is not None:
        for n,p in model.named_parameters():arrays["gradient__"+n]=p.grad.detach().numpy().copy()
    opt.step()
    if record is not None:
        for n,p in model.named_parameters():arrays["after__"+n]=p.detach().numpy().copy()
        np.savez_compressed(record/"first-update.npz",**arrays)
        write_json(record/"first-update.json",{"loss":float(loss.detach()),"bce":float(ce.detach()),
            "regularization":float(reg.detach()),"gradient_norm_before_clip":norm,
            "clip_coefficient":min(1.,cfg["gradient_clip"]/(norm+1e-6)),
            "parameters":sum(p.numel() for p in model.parameters()),
            "parameter_shapes":{n:list(p.shape) for n,p in model.named_parameters()}})
    return float(loss.detach()),float(ce.detach()),norm
def evaluate_end(folder,kind,cfg,data,ys):
    results={}
    for name in ["best","last"]:
        m,ck=build_from(folder/(name+".pt"));entry={"step":ck["step"],"splits":{}}
        arrays={}
        for s in ["train","valid","test","unlabeled","queries"]:
            pred=infer(m,data[s])
            for k,v in pred.items():arrays[s+"_"+k]=v
            if s in ys:entry["splits"][s]=metrics(pred,ys[s])
        np.savez_compressed(folder/(name+"-predictions.npz"),**arrays)
        entry["queries"]=[{"text":q,"probability":float(p),"logit":float(z)}
            for q,p,z in zip(QUERIES,arrays["queries_probabilities"],arrays["queries_logits"])]
        results[name]=entry
    write_json(folder/"results.json",results)
    print(json.dumps({"model":kind,"results":results},ensure_ascii=False),flush=True)
def train(kind):
    cfg,vocab=settings();data,ys=load_data(kind)
    folder=OUT/kind;folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(cfg["seed"]);model=SentimentModel(kind,cfg,len(vocab)+1)
    opt=torch.optim.Adam(model.parameters(),lr=cfg["learning_rate"])
    save_checkpoint(folder/"initial.pt",model,opt,0,cfg,kind)
    base=metrics(infer(model,data["valid"]),ys["valid"]);best=base["accuracy"]
    save_checkpoint(folder/"best.pt",model,opt,0,cfg,kind)
    history=[{"step":0,"epoch":0,"valid":base,"train":metrics(infer(model,data["train"]),ys["train"])}]
    orders=np.load(OUT/"epoch-orders.npz")["orders"];step=0;trace=[]
    start=time.perf_counter()
    for ep,order in enumerate(orders,1):
        batchloss=[]
        for pos in range(0,len(order),cfg["batch_size"]):
            ids=order[pos:pos+cfg["batch_size"]];step+=1
            loss,ce,norm=one_update(model,opt,batch_tensor(data["train"],ids),
                torch.from_numpy(ys["train"][ids]),cfg,folder if step==1 else None)
            if step==1:save_checkpoint(folder/"step1.pt",model,opt,step,cfg,kind)
            batchloss.append(loss);trace.append([step,loss,ce,norm])
        va=metrics(infer(model,data["valid"]),ys["valid"])
        tr=metrics(infer(model,data["train"]),ys["train"])
        improved=va["accuracy"]>best
        if improved:best=va["accuracy"];save_checkpoint(folder/"best.pt",model,opt,step,cfg,kind)
        row={"step":step,"epoch":ep,"batch_mean_loss":float(np.mean(batchloss)),
             "train":tr,"valid":va,"best_saved":improved}
        history.append(row);write_json(folder/"history.json",history)
        print(json.dumps({"model":kind,**row}),flush=True)
    save_checkpoint(folder/"last.pt",model,opt,step,cfg,kind)
    np.savez_compressed(folder/"training-trace.npz",trace=np.array(trace))
    write_json(folder/"config.json",{**cfg,"model":kind,"training_seconds":time.perf_counter()-start})
    evaluate_end(folder,kind,cfg,data,ys)

def extend(mode):
    cfg,vocab=settings();kind="rnn-keep";data,ys=load_data(kind)
    folder=OUT/("rnn-"+mode);folder.mkdir(parents=True,exist_ok=True)
    model,ck=build_from(OUT/"rnn-keep"/"best.pt")
    opt=torch.optim.Adam(model.parameters(),lr=cfg["learning_rate"]);opt.load_state_dict(ck["optimizer"])
    save_checkpoint(folder/"initial.pt",model,opt,0,cfg,kind,{"parent_step":ck["step"],"mode":mode})
    initial_val=metrics(infer(model,data["valid"]),ys["valid"]);best=initial_val["accuracy"]
    save_checkpoint(folder/"best.pt",model,opt,0,cfg,kind,{"parent_step":ck["step"],"mode":mode})
    history=[{"step":0,"round":0,"valid":initial_val}];step=0;trace=[];orders=[];rounds=[]
    start=time.perf_counter()
    for rnd in range(cfg["semi_rounds"]):
        model,rc=build_from(folder/"best.pt")
        opt=torch.optim.Adam(model.parameters(),lr=cfg["learning_rate"]);opt.load_state_dict(rc["optimizer"])
        save_checkpoint(folder/f"round-{rnd+1}-teacher.pt",model,opt,rc["step"],cfg,kind,{"mode":mode})
        if mode=="semi":
            pred=infer(model,data["unlabeled"]);p=pred["probabilities"]
            chosen=np.flatnonzero((p>1-cfg["pseudo_threshold"])|(p<cfg["pseudo_threshold"]))
            pseudo=(p[chosen]>.5).astype(np.float32)
            x=np.concatenate([data["train"],data["unlabeled"][chosen]],axis=0)
            y=np.concatenate([ys["train"],pseudo],axis=0)
            np.savez_compressed(folder/f"round-{rnd+1}-pseudo.npz",
                probabilities=p,selected_indices=chosen,pseudo_labels=pseudo)
            rd={"round":rnd+1,"teacher_checkpoint_step":rc["step"],"selected":len(chosen),
                "negative":int(np.sum(pseudo==0)),"positive":int(np.sum(pseudo==1)),
                "training_population":len(y)}
        else:
            x=data["train"];y=ys["train"];rd={"round":rnd+1,"training_population":len(y)}
        rounds.append(rd);write_json(folder/"rounds.json",rounds)
        rng=np.random.default_rng(cfg["seed"]+1000+rnd)
        for k in range(cfg["steps_per_round"]):
            ids=rng.integers(0,len(y),size=cfg["batch_size"]);orders.append(ids)
            step+=1
            loss,ce,norm=one_update(model,opt,batch_tensor(x,ids),torch.from_numpy(y[ids]),cfg,
                                   folder if step==1 else None)
            if step==1:save_checkpoint(folder/"step1.pt",model,opt,step,cfg,kind,{"mode":mode})
            trace.append([step,loss,ce,norm])
            if step%cfg["evaluate_every"]==0:
                va=metrics(infer(model,data["valid"]),ys["valid"])
                improved=va["accuracy"]>best
                if improved:
                    best=va["accuracy"];save_checkpoint(folder/"best.pt",model,opt,step,cfg,kind,{"mode":mode})
                row={"step":step,"round":rnd+1,"valid":va,"best_saved":improved}
                history.append(row);write_json(folder/"history.json",history)
                print(json.dumps({"model":"rnn-"+mode,**row}),flush=True)
        save_checkpoint(folder/f"round-{rnd+1}-last.pt",model,opt,step,cfg,kind,{"mode":mode})
    save_checkpoint(folder/"last.pt",model,opt,step,cfg,kind,{"mode":mode})
    np.savez_compressed(folder/"training-trace.npz",trace=np.array(trace))
    np.savez_compressed(folder/"batch-indices.npz",indices=np.stack(orders))
    write_json(folder/"config.json",{**cfg,"mode":mode,"parent_checkpoint":"rnn-keep/best.pt",
        "parent_step":ck["step"],"training_seconds":time.perf_counter()-start,
        "round_start":"restore best validation checkpoint including Adam state"})
    evaluate_end(folder,kind,cfg,data,ys)

def predict(checkpoint,input_path,output_path):
    settings();model,ck=build_from(Path(checkpoint));vocab=read_json(OUT/"vocabulary.json")
    ids=[];texts=[]
    with Path(input_path).open(encoding="utf-8") as f:
        header=f.readline().strip()
        if header!="id,text":raise ValueError("Expected id,text header")
        for line in f:
            idx,_,text=line.rstrip("\r\n").partition(",")
            ids.append(idx);texts.append(text)
    start=time.perf_counter();allp=[];allz=[]
    for a in range(0,len(texts),2048):
        xx,_,full=encode(texts[a:a+2048],vocab,ck["kind"]!="rnn-drop",ck["config"]["max_length"])
        x=make_bow(full,len(vocab)+1) if ck["kind"]=="bow" else xx
        pr=infer(model,x);allp.extend(pr["probabilities"]);allz.extend(pr["logits"])
    probabilities=np.array(allp);logits=np.array(allz);labels=(probabilities>=.5).astype(int)
    output_path=Path(output_path);output_path.parent.mkdir(parents=True,exist_ok=True)
    with output_path.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(["id","label"]);w.writerows(zip(ids,labels))
    np.savez_compressed(output_path.with_suffix(".npz"),ids=np.array(ids),probabilities=probabilities,
                        logits=logits,labels=labels)
    report={"checkpoint":str(checkpoint),"input":str(input_path),"output":str(output_path),
        "rows":len(ids),"seconds":time.perf_counter()-start,"header":["id","label"],
        "ids_preserved":True,"positive":int(labels.sum()),"negative":int(len(labels)-labels.sum())}
    write_json(output_path.with_suffix(".json"),report);print(json.dumps(report),flush=True)
    return report

def finish(data_path):
    cfg,vocab=settings();names=["rnn-keep","rnn-drop","bow","rnn-semi","rnn-control"]
    rows=[]
    for name in names:
        r=read_json(OUT/name/"results.json")
        rows.append({"model":name,"best_step":r["best"]["step"],"last_step":r["last"]["step"],
            "best":r["best"]["splits"],"last":r["last"]["splits"],"queries":r["best"]["queries"]})
    candidates=[r for r in rows if r["model"]!="bow"]
    winner=max(candidates,key=lambda r:r["best"]["valid"]["accuracy"])
    report={"models":rows,"official_prediction_model":winner["model"],
        "selection_criterion":"highest validation accuracy among RNN candidates (original assignment requires RNN); first tie retained",
        "data_report":"data-report.json"}
    write_json(OUT/"summary.json",report)
    raw=read_json(OUT/"raw-subsets.json");diagnostics={}
    for name in names:
        model,ck=build_from(OUT/name/"best.pt")
        base=raw["test"]["text"][:256]
        reversed_text=[" ".join(reversed(tokens(s,True))) for s in base]
        variants={"original":base,"word_order_reversed":reversed_text,
            "punctuation_removed":[" ".join(tokens(s,False)) for s in base]}
        dd={}
        for key,ss in variants.items():
            x,_,full=encode(ss,vocab,ck["kind"]!="rnn-drop",cfg["max_length"])
            if ck["kind"]=="bow":x=make_bow(full,len(vocab)+1)
            pr=infer(model,x);dd[key]={**pr,"text":ss}
        diagnostics[name]=dd
    write_json(OUT/"diagnostics.json",diagnostics)
    predict(OUT/winner["model"]/"best.pt",Path(data_path)/"testing_data.txt",OUT/"official-predictions.csv")
    print(json.dumps({"summary":str(OUT/"summary.json"),"winner":winner["model"]}),flush=True)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("prepare");q.add_argument("--data",required=True)
    q=sub.add_parser("train");q.add_argument("--model",choices=["rnn-keep","rnn-drop","bow"],required=True)
    q=sub.add_parser("extend");q.add_argument("--mode",choices=["semi","control"],required=True)
    q=sub.add_parser("finish");q.add_argument("--data",required=True)
    q=sub.add_parser("predict");q.add_argument("--checkpoint",required=True);q.add_argument("--input",required=True);q.add_argument("--output",required=True)
    a=p.parse_args()
    if a.action=="prepare":prepare(a.data)
    elif a.action=="train":train(a.model)
    elif a.action=="extend":extend(a.mode)
    elif a.action=="finish":finish(a.data)
    elif a.action=="predict":predict(a.checkpoint,a.input,a.output)
if __name__=="__main__":main()
