"""MLDS 2018 HW2-1: reproducible three-route video caption experiment.
Run from the project root. The original TA scorer remains unmodified.
"""
from pathlib import Path
import os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import json,time,math,collections,importlib.util,subprocess,sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
OUT=Path("output/seq2seq-2018");OFF=Path("datasets/seq2seq-2018/official/MLDS_hw2_1_data")
ROUTES=("fixed_teacher","attention_teacher","attention_scheduled")

def write_json(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")

def save_weights(model,path):
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    torch.save(state,Path(path).with_suffix(".pt"))
    np.savez(Path(path).with_suffix(".npz"),**{k:v.numpy() for k,v in state.items()})

class Data:
    def __init__(self):
        self.meta=json.loads((OUT/"dataset.json").read_text(encoding="utf-8"))
        self.rows=self.meta["rows"];self.vocab=self.meta["vocab"];self.V=len(self.vocab)
        self.c=np.load(OUT/"captions.npz");self.targets=self.c["targets"];self.lengths=self.c["lengths"]
        self.offsets=self.c["offsets"];self.splits={k:self.c[k] for k in ("train","dev","test")}
        self.x=np.load(OUT/"features-20.npy",mmap_mode="r");norm=np.load(OUT/"normalization.npz")
        self.mean=norm["mean"];self.std=norm["std"]
        self.plan=np.load(OUT/"batch-plan.npz");self.config=json.loads((OUT/"training-plan.json").read_text(encoding="utf-8"))
        self.train_sentences={s.rstrip(".").lower().strip() for i in self.splits["train"] for s in self.rows[i]["references"]}
        self.train_sources={self.rows[i]["source_video"] for i in self.splits["train"]}
    def features(self,indices):
        a=(np.asarray(self.x[indices])-self.mean)/self.std
        return torch.from_numpy(a.astype(np.float32))
    def caption_batch(self,indices):
        a=self.targets[indices];n=int(self.lengths[indices].max());return torch.from_numpy(a[:,:n])

class Captioner(nn.Module):
    def __init__(self,vocab_size,attention=True):
        super().__init__();self.attention=attention;self.V=vocab_size
        self.projection=nn.Linear(4096,96)
        self.encoder=nn.GRU(96,96,batch_first=True)
        self.embedding=nn.Embedding(vocab_size,64,padding_idx=0)
        self.decoder=nn.GRUCell(160,96)
        self.output=nn.Linear(192,vocab_size-2)
        if attention:
            self.match_h=nn.Linear(96,96,bias=True)
            self.match_q=nn.Linear(96,96,bias=False)
            self.match_v=nn.Linear(96,1,bias=False)
    def encode(self,x):
        projected=torch.tanh(self.projection(x));enc,last=self.encoder(projected)
        return enc,last[0]
    def step(self,prev,q,enc,last):
        if self.attention:
            score=self.match_v(torch.tanh(self.match_h(enc)+self.match_q(q)[:,None,:])).squeeze(-1)
            alpha=torch.softmax(score,dim=-1);ctx=(alpha[:,:,None]*enc).sum(1)
        else:
            alpha=torch.zeros(enc.shape[:2],dtype=enc.dtype,device=enc.device);alpha[:,-1]=1
            ctx=last
        qnew=self.decoder(torch.cat([self.embedding(prev),ctx],dim=-1),q)
        logits=self.output(torch.cat([qnew,ctx],dim=-1))
        return logits,qnew,alpha,ctx
    def decode_targets(self,enc,last,target,epsilon=1.,coins=None,uniforms=None,return_trace=False):
        batch,steps=target.shape;q=last;prev=torch.full((batch,),1,dtype=torch.long);all_logits=[];alphas=[];states=[];inputs=[]
        for t in range(steps):
            logits,q,alpha,ctx=self.step(prev,q,enc,last);all_logits.append(logits)
            if return_trace:alphas.append(alpha);states.append(q);inputs.append(prev)
            if epsilon>=1.:
                prev=target[:,t]
            else:
                probs=torch.softmax(logits.detach(),-1);cdf=probs.cumsum(-1)
                sampled=(cdf<uniforms[t,:,None]).sum(-1).clamp(max=self.V-3)+2
                prev=torch.where(coins[t]<epsilon,target[:,t],sampled)
        logits=torch.stack(all_logits,dim=1)
        mapped=torch.where(target==0,-100,target-2)
        total=F.cross_entropy(logits.reshape(-1,self.V-2),mapped.reshape(-1),ignore_index=-100,reduction="sum")
        count=(target!=0).sum();loss=total/count
        trace={"logits":logits}
        if return_trace:trace.update(alpha=torch.stack(alphas,1),states=torch.stack(states,1),input_ids=torch.stack(inputs,1),encoder=enc,last=last)
        return loss,total,count,trace
    def forward(self,x,target,**kwargs):
        return self.decode_targets(*self.encode(x),target,**kwargs)

@torch.inference_mode()
def teacher_evaluate(model,data,split):
    model.eval();ids=data.splits[split];E=[];L=[]
    for k in range(0,len(ids),32):
        enc,last=model.encode(data.features(ids[k:k+32]));E.append(enc);L.append(last)
    enc=torch.cat(E);last=torch.cat(L);local=[];captions=[]
    for j,i in enumerate(ids):
        cs=list(range(data.offsets[i],data.offsets[i+1]));captions.extend(cs);local.extend([j]*len(cs))
    total=0.;tokens=0
    for k in range(0,len(captions),64):
        loc=torch.tensor(local[k:k+64]);target=data.caption_batch(np.asarray(captions[k:k+64]));_,s,n,_=model.decode_targets(enc[loc],last[loc],target)
        total+=float(s);tokens+=int(n)
    return {"ce":total/tokens,"nll_sum":total,"tokens":tokens,"captions":len(captions),"clips":len(ids)}

def make_initial(data):
    torch.manual_seed(17);base=Captioner(data.V,True);common=base.state_dict()
    for route in ROUTES:
        folder=OUT/route;folder.mkdir(exist_ok=True)
        m=Captioner(data.V,route!="fixed_teacher");m.load_state_dict({k:v for k,v in common.items() if k in m.state_dict()});save_weights(m,folder/"initial")
    write_json(OUT/"parameter-counts.json",{r:sum(p.numel() for p in restore(r,data,"initial").parameters()) for r in ROUTES})

def restore(route,data,which="best",folder=None):
    p=Path(folder) if folder is not None else OUT/route
    m=Captioner(data.V,route!="fixed_teacher");m.load_state_dict(torch.load(p/(which+".pt"),map_location="cpu",weights_only=True));m.eval();return m

def train_route(route,data,updates=2400,folder=None,initial="initial",epsilon_floor=.75,learning_rate=.001,plan_start=0):
    dest=Path(folder) if folder else OUT/route;dest.mkdir(parents=True,exist_ok=True)
    model=restore(route,data,initial);optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate)
    history=[];best=math.inf;best_step=None;started=time.time()
    for step in range(updates+1):
        if step==0 or step%200==0 or step==updates:
            dev=teacher_evaluate(model,data,"dev");row={"step":step,"dev":dev,"elapsed_seconds":time.time()-started}
            if step:row.update(batch_ce=float(loss.detach()),gradient_norm=float(gn),epsilon=eps)
            history.append(row)
            if dev["ce"]<best:
                best=dev["ce"];best_step=step;save_weights(model,dest/"best")
            write_json(dest/"history.json",history)
            print("TRAIN",route,json.dumps(row),flush=True)
        if step==updates:break
        k=plan_start+step;vid=data.plan["video_indices"][k];caps=data.plan["caption_indices"][k]
        target=data.caption_batch(caps);eps=1.
        if route=="attention_scheduled":eps=1.-(1.-epsilon_floor)*max(0.,min(1.,(step+1-800)/1600.))
        coins=torch.from_numpy(data.plan["teacher_coins"][k]);uniforms=torch.from_numpy(data.plan["categorical_uniforms"][k])
        model.train();optimizer.zero_grad(set_to_none=True)
        loss,_,_,trace=model(data.features(vid),target,epsilon=eps,coins=coins,uniforms=uniforms,return_trace=step==0)
        loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if step==0:
            np.savez(dest/"first-forward.npz",**{k:v.detach().numpy() for k,v in trace.items()},target=target.numpy(),video_indices=vid,caption_indices=caps)
            np.savez(dest/"first-gradient-after-clip.npz",**{k:p.grad.detach().numpy() for k,p in model.named_parameters()})
            write_json(dest/"first-gradient.json",{"ce":float(loss.detach()),"norm_before_clip":float(gn),"clip":1.,"target_tokens":int((target!=0).sum()),"parameters":sum(p.numel() for p in model.parameters())})
        optimizer.step()
    save_weights(model,dest/"last")
    summary={"route":route,"updates":updates,"best_step":best_step,"best_dev_ce":best,"elapsed_seconds":time.time()-started,"initial":initial,"learning_rate":learning_rate,"epsilon_floor":epsilon_floor}
    write_json(dest/"training-summary.json",summary);return summary

spec=importlib.util.spec_from_file_location("official_mlds2018_bleu",OFF/"bleu_eval.py");TA=importlib.util.module_from_spec(spec);spec.loader.exec_module(TA)

def score_caption(sentence,references):
    refs=[s.rstrip(".") for s in references];words=sentence.strip().lower().split();cnt=collections.Counter(words)
    refcnt=[collections.Counter(s.strip().lower().split()) for s in refs]
    matched=sum(min(n,max(r.get(w,0) for r in refcnt)) for w,n in cnt.items())
    lengths=[len(s.strip().split()) for s in refs];nearest=min(lengths,key=lambda n:abs(n-len(words)))
    score=TA.BLEU(sentence,refs,True) if words else 0.
    return {"bleu1":float(score),"matched":matched,"candidate_length":len(words),"reference_length":nearest}

@torch.inference_mode()
def greedy(model,data,split,keep_trace=False):
    model.eval();ids=data.splits[split];pred=[];traces={}
    for offset in range(0,len(ids),16):
        ix=ids[offset:offset+16];enc,last=model.encode(data.features(ix));q=last;prev=torch.full((len(ix),),1,dtype=torch.long);done=torch.zeros(len(ix),dtype=torch.bool)
        sequences=[[] for _ in ix];logps=[[] for _ in ix];att=[[] for _ in ix];states=[[] for _ in ix]
        for step in range(24):
            logits,q,alpha,ctx=model.step(prev,q,enc,last);lp=torch.log_softmax(logits,-1);chosen=lp.argmax(-1)+2
            for j in range(len(ix)):
                if not done[j]:
                    token=int(chosen[j]);sequences[j].append(token);logps[j].append(float(lp[j,token-2]));att[j].append(alpha[j].numpy().tolist());states[j].append(q[j].numpy().tolist())
            done|=chosen==2;prev=chosen
            if bool(done.all()):break
        for j,i in enumerate(ix):
            sentence=" ".join(data.vocab[v] for v in sequences[j] if v!=2)
            row={"index":int(i),"id":data.rows[i]["id"],"source_video":data.rows[i]["source_video"],"source_seen_in_train":data.rows[i]["source_video"] in data.train_sources,"caption":sentence,"tokens":sequences[j],"ended":bool(sequences[j] and sequences[j][-1]==2),"token_logprobs":logps[j],"log_probability":sum(logps[j]),"attention":att[j],"training_sentence_match":sentence in data.train_sentences}
            row.update(score_caption(sentence,data.rows[i]["references"]));pred.append(row)
            if keep_trace and offset==0 and j<4:traces[str(int(i))]={"encoder":enc[j].numpy(),"last":last[j].numpy(),"states":np.asarray(states[j]),"alpha":np.asarray(att[j])}
    return pred,traces

def summarize(pred):
    C=sum(r["candidate_length"] for r in pred);R=sum(r["reference_length"] for r in pred);M=sum(r["matched"] for r in pred)
    bp=math.exp(min(0.,1.-R/C)) if C else 0.
    return {"clips":len(pred),"ta_bleu1":sum(r["bleu1"] for r in pred)/len(pred),"corpus_bleu1":M/C*bp if C else 0.,"matched":M,"candidate_tokens":C,"effective_reference_tokens":R,"corpus_bp":bp,"mean_length":C/len(pred),"eos_rate":sum(r["ended"] for r in pred)/len(pred),"empty_captions":sum(r["candidate_length"]==0 for r in pred),"unique_sentences":len({r["caption"] for r in pred}),"training_sentence_matches":sum(r["training_sentence_match"] for r in pred),"mean_log_probability":sum(r["log_probability"] for r in pred)/len(pred)}

@torch.inference_mode()
def beam_one(model,data,index,width=4,alpha=0.):
    enc,last=model.encode(data.features([index]));beam=[{"tokens":[],"q":last,"logp":0.,"ended":False}];expanded=0
    def rank(h):return h["logp"]/(((5+max(1,len(h["tokens"])))/6)**alpha)
    for step in range(24):
        cand=[]
        for h in beam:
            if h["ended"]:cand.append(h);continue
            prev=torch.tensor([h["tokens"][-1] if h["tokens"] else 1]);logits,q,_,_=model.step(prev,h["q"],enc,last)
            lp=torch.log_softmax(logits[0],-1);scores,indices=torch.topk(lp,width);expanded+=len(lp)
            for score,idx in zip(scores.tolist(),indices.tolist()):
                token=idx+2;cand.append({"tokens":h["tokens"]+[token],"q":q,"logp":h["logp"]+score,"ended":token==2})
        beam=sorted(cand,key=lambda h:(-rank(h),h["tokens"]))[:width]
        if all(h["ended"] for h in beam):break
    finished=[h for h in beam if h["ended"]];winner=max(finished or beam,key=rank)
    sentence=" ".join(data.vocab[v] for v in winner["tokens"] if v!=2)
    row={"index":int(index),"id":data.rows[index]["id"],"caption":sentence,"tokens":winner["tokens"],"ended":winner["ended"],"log_probability":winner["logp"],"ranking_score":rank(winner),"expanded_token_candidates":expanded,"width":width,"length_alpha":alpha,"training_sentence_match":sentence in data.train_sentences}
    row.update(score_caption(sentence,data.rows[index]["references"]));return row

def evaluate_all(data):
    all_metrics={}
    for route in ROUTES:
        model=restore(route,data);record={}
        for split in ("dev","test"):
            pred,traces=greedy(model,data,split,keep_trace=split=="test");metrics=summarize(pred);metrics["teacher"]=teacher_evaluate(model,data,split)
            write_json(OUT/route/(split+"-predictions.json"),pred)
            if traces:
                np.savez(OUT/route/"test-traces.npz",**{i+"__"+k:v for i,r in traces.items() for k,v in r.items()})
            record[split]=metrics
            if split=="test":
                for seen in (False,True):
                    group=[r for r in pred if r["source_seen_in_train"]==seen]
                    if group:metrics["source_seen" if seen else "source_new"]=summarize(group)
                txt=OUT/route/"test-captions.txt";txt.write_text("\n".join(r["id"]+","+r["caption"] for r in pred)+"\n",encoding="utf-8")
                if not metrics["empty_captions"]:
                    proc=subprocess.run([sys.executable,str((OFF/"bleu_eval.py").resolve()),str(txt.resolve())],cwd=OFF,capture_output=True,text=True)
                    metrics["official_cli"]={"exit_code":proc.returncode,"output":proc.stdout.strip(),"error":proc.stderr.strip()}
            print("EVAL",route,split,json.dumps(metrics),flush=True)
        all_metrics[route]=record;write_json(OUT/"metrics.json",all_metrics)
    model=restore("attention_teacher",data);beam_metrics=[]
    for alpha in (0.,.6):
        for width in (1,2,4):
            rows=[beam_one(model,data,int(i),width,alpha) for i in data.splits["test"]]
            name=f"beam-w{width}-a{alpha:.1f}";write_json(OUT/(name+".json"),rows)
            summary=summarize(rows);summary.update(width=width,length_alpha=alpha,expanded_token_candidates=sum(r["expanded_token_candidates"] for r in rows));beam_metrics.append(summary)
            print("BEAM",json.dumps(summary),flush=True)
    write_json(OUT/"beam-metrics.json",beam_metrics)
    generic=[]
    for i in data.splits["test"]:
        r={"index":int(i),"id":data.rows[i]["id"],"caption":"a man is doing something","ended":True,"training_sentence_match":"a man is doing something" in data.train_sentences,"log_probability":0.};r.update(score_caption(r["caption"],data.rows[i]["references"]));generic.append(r)
    write_json(OUT/"generic-predictions.json",generic);write_json(OUT/"generic-metrics.json",summarize(generic))
    return all_metrics

if __name__=="__main__":
    data=Data();make_initial(data);summaries=[]
    for route in ROUTES:summaries.append(train_route(route,data))
    write_json(OUT/"training-summary.json",summaries);evaluate_all(data);print("ALL_COMPLETE",flush=True)
