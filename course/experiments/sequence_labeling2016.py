"""Sequence labeling experiments for the illustrated lesson.
Run from the project root:
  .qa/torch-env/Scripts/python.exe experiments/sequence_labeling2016.py
Uses the saved UD English EWT r2.18 official splits. CPU, one thread.
"""
from pathlib import Path
from collections import Counter
import argparse, copy, itertools, json, math, random, time
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/results/sequence-labeling-2016"
FIG=ROOT/"assets/experiments/sequence-labeling-2016"
DATA=ROOT/"sources/data/ud-english-ewt-r2.18"
torch.set_num_threads(1)
BASE="20261114-eighteenth-sequence-labeling2016"

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def logsumexp(x,axis=None):
    x=np.asarray(x,dtype=float)
    m=np.max(x,axis=axis,keepdims=True)
    z=m+np.log(np.exp(x-m).sum(axis=axis,keepdims=True))
    return np.squeeze(z,axis=axis) if axis is not None else float(z.squeeze())

def path_score(e,a,s,z,y):
    return float(s[y[0]]+sum(e[t,j] for t,j in enumerate(y))+sum(a[i,j] for i,j in zip(y[:-1],y[1:]))+z[y[-1]])

def viterbi(e,a,s,z):
    delta=[s+e[0]]; back=[]
    for et in e[1:]:
        scores=delta[-1][:,None]+a
        back.append(scores.argmax(0))
        delta.append(et+scores.max(0))
    last=int((delta[-1]+z).argmax())
    path=[last]
    for b in reversed(back): path.append(int(b[path[-1]]))
    return path[::-1],float((delta[-1]+z)[last]),np.array(delta),np.array(back)

def forward_backward(e,a,s,z):
    al=[s+e[0]]
    for et in e[1:]: al.append(et+logsumexp(al[-1][:,None]+a,axis=0))
    be=[z]
    for et in e[:0:-1]: be.append(logsumexp(a+et[None,:]+be[-1][None,:],axis=1))
    al=np.array(al); be=np.array(be[::-1]); lz=logsumexp(al[-1]+z)
    marginal=np.exp(al+be-lz)
    pair=np.array([np.exp(al[t-1][:,None]+a+e[t][None,:]+be[t][None,:]-lz) for t in range(1,len(e))])
    return lz,marginal,pair,al,be

def toy_experiments():
    tags=["A","B","C"]; words=["x1","x2","x3"]
    e=np.array([[2,2.1,-2],[-2,-2,3],[2.3,2.7,-2]],float)
    a=np.array([[-.5,.7,.2],[.1,-1,1.4],[1.8,-1,-2]],float)
    s=np.array([.3,0,-.3]); z=np.array([.6,0,-.5])
    y,sc,delta,back=viterbi(e,a,s,z)
    lz,marg,pair,al,be=forward_backward(e,a,s,z)
    paths=[(list(p),path_score(e,a,s,z,p)) for p in itertools.product(range(3),repeat=3)]
    paths.sort(key=lambda q:q[1],reverse=True)
    enum_z=logsumexp([q[1] for q in paths])
    gold=[0,1,0]
    gold_e=np.zeros_like(e)
    for t,j in enumerate(gold):gold_e[t,j]+=1
    gold_a=np.zeros_like(a)
    for i,j in zip(gold[:-1],gold[1:]):gold_a[i,j]+=1
    grad_e=marg-gold_e;grad_a=pair.sum(0)-gold_a
    # Independent autograd computation of the same negative log likelihood.
    te=torch.tensor(e,requires_grad=True);ta=torch.tensor(a,requires_grad=True)
    ts=torch.tensor(s,requires_grad=True);tz=torch.tensor(z,requires_grad=True)
    alpha=ts+te[0]
    for et in te[1:]:alpha=et+torch.logsumexp(alpha[:,None]+ta,dim=0)
    gold_sc=ts[gold[0]]+tz[gold[-1]]+sum(te[t,j] for t,j in enumerate(gold))+sum(ta[i,j] for i,j in zip(gold[:-1],gold[1:]))
    nll=torch.logsumexp(alpha+tz,dim=0)-gold_sc
    nll.backward()
    max_grad_diff=max(float(np.max(np.abs(te.grad.numpy()-grad_e))),float(np.max(np.abs(ta.grad.numpy()-grad_a))))
    # One actual gradient step on emission, transition, start and end parameters.
    rate=.1
    ns=s-rate*ts.grad.numpy();nz=z-rate*tz.grad.numpy()
    ne=e-rate*grad_e;na=a-rate*grad_a
    nlz=forward_backward(ne,na,ns,nz)[0]
    before=math.exp(path_score(e,a,s,z,gold)-lz);after=math.exp(path_score(ne,na,ns,nz,gold)-nlz)
    cost=np.ones_like(e)/len(gold)
    for t,j in enumerate(gold):cost[t,j]=0
    aug,augscore,_,_=viterbi(e+cost,a,s,z)
    plain_error=sum(i!=j for i,j in zip(y,gold))/len(gold)
    hinge=augscore-path_score(e,a,s,z,gold)
    # An independent central finite-difference check on one entry.
    ep=e.copy();em=e.copy();ep[1,2]+=1e-5;em[1,2]-=1e-5
    fd=((forward_backward(ep,a,s,z)[0]-path_score(ep,a,s,z,gold))-(forward_backward(em,a,s,z)[0]-path_score(em,a,s,z,gold)))/2e-5
    # Lecture's 9/9/1 example, previous tag is observed.
    prev=torch.tensor([0,1,0]);word=torch.tensor([1,0,0]);truth=torch.tensor([0,0,1])
    counts=torch.tensor([9.,9.,1.])
    u=nn.Parameter(torch.zeros(2,2));v=nn.Parameter(torch.zeros(2,2))
    opt=torch.optim.Adam([u,v],lr=.08)
    trace=[]
    for step in range(400):
        opt.zero_grad();logits=u[prev]+v[word]
        loss=(nn.functional.cross_entropy(logits,truth,reduction="none")*counts).sum()/counts.sum()+.002*(u.square().sum()+v.square().sum())
        loss.backward();opt.step()
        if step in [0,9,49,99,199,399]:trace.append({"step":step+1,"loss":float(loss.detach())})
    probs=torch.softmax(u[prev]+v[word],dim=-1).detach().numpy()
    # MAP versus token marginals: rows are first position, columns second.
    joint=np.array([[.35,.34],[.01,.30]])
    # BIO constraints apply during both training normalization and decoding.
    bio_tags=["O","B-X","I-X"]
    bio_e=np.array([[0.,1.,3.],[0.,.5,2.],[2.,0.,1.]])
    bio_a=np.zeros((3,3));bio_s=np.zeros(3);bio_z=np.zeros(3)
    bio_a[0,2]=-np.inf;bio_s[2]=-np.inf
    by,bscore,_,_=viterbi(bio_e,bio_a,bio_s,bio_z)
    blz,bm,_,_,_=forward_backward(bio_e,bio_a,bio_s,bio_z)
    r={
      "tags":tags,"words":words,"emissions":e.tolist(),"transitions":a.tolist(),"start":s.tolist(),"end":z.tolist(),
      "local_path":[tags[i] for i in e.argmax(1)],"viterbi_path":[tags[i] for i in y],"viterbi_score":sc,
      "delta":delta.tolist(),"backpointers":back.tolist(),"log_partition":lz,"partition":math.exp(lz),
      "enumeration_log_partition":enum_z,"enumeration_best_path":[tags[i] for i in paths[0][0]],
      "marginals":marg.tolist(),"pair_marginals":pair.tolist(),"forward":al.tolist(),"backward":be.tolist(),
      "all_paths":[{"tags":[tags[i] for i in p],"score":q,"probability":math.exp(q-lz)} for p,q in paths],
      "gradient":{"gold":[tags[i] for i in gold],"nll":float(nll.detach()),"expected_emission_counts":marg.tolist(),"expected_transition_counts":pair.sum(0).tolist(),"nll_emission_gradient":grad_e.tolist(),"nll_transition_gradient":grad_a.tolist(),"autograd_max_difference":max_grad_diff,"finite_difference_e_1_2":fd,"analytic_e_1_2":float(grad_e[1,2]),"learning_rate":rate,"gold_probability_before":before,"gold_probability_after":after},
      "ssvm":{"loss_augmented_path":[tags[i] for i in aug],"augmented_score":augscore,"gold_score":path_score(e,a,s,z,gold),"hinge":hinge,"map_hamming_rate":plain_error},
      "lecture_counterexample":{"hmm_raw_V":.9*.5,"hmm_raw_D":.1*1,"hmm_conditional_D":.1/(.45+.1),"conditional_predictions":[["N","c","V"],["P","a","V"],["N","a","D"]],"trained_probabilities_V_D":probs.tolist(),"weights_previous":u.detach().numpy().tolist(),"weights_word":v.detach().numpy().tolist(),"trace":trace,"l2_coefficient":.002},
      "map_vs_marginal":{"joint":joint.tolist(),"map":"AA","map_probability":.35,"marginal_path":"AB","marginal_path_probability":.34,"first_marginal":joint.sum(1).tolist(),"second_marginal":joint.sum(0).tolist()},
      "bio":{"tags":bio_tags,"emissions":bio_e.tolist(),"unconstrained":[bio_tags[i] for i in bio_e.argmax(1)],"constrained":[bio_tags[i] for i in by],"score":bscore,"log_partition":blz,"marginals":bm.tolist()},
      "hmm_lecture_score":{"transition_product":.4*.8*.25*.95*.1,"emission_product_rounded":.2*.17*.63*.17,"joint_rounded":.4*.8*.25*.95*.1*.2*.17*.63*.17},
      "hybrid":{"posterior":[.6,.4],"prior":[.9,.1],"likelihood_ratios":[.6/.9,.4/.1]},
      "checks":{"viterbi_matches_enumeration":y==paths[0][0],"log_partition_difference":abs(lz-enum_z),"marginals_max_sum_error":float(np.abs(marg.sum(1)-1).max()),"gradient_max_difference":max_grad_diff,"hinge_at_least_hamming":hinge>=plain_error}
    }
    dump(OUT/"toy-results.json",r)
    return r

def read_conllu(path):
    records=[];words=[];tags=[];meta={}
    for line in path.read_text(encoding="utf-8").splitlines()+[""]:
        if not line:
            if words: records.append({"sent_id":meta.get("sent_id",""),"text":meta.get("text"," ".join(words)),"words":words,"tags":tags})
            words=[];tags=[];meta={}
        elif line.startswith("# "):
            if " = " in line[2:]:
                k,v=line[2:].split(" = ",1);meta[k]=v
        else:
            q=line.split("\t")
            if q[0].isdigit() and q[3]!="_":words.append(q[1]);tags.append(q[3])
    return records

def select_data():
    sizes={"train":1000,"dev":250,"test":250};splits={};report={}
    for k,n in sizes.items():
        allrows=read_conllu(DATA/f"en_ewt-ud-{k}.conllu")
        eligible=[d for d in allrows if 2<=len(d["words"])<=35]
        indices=np.random.default_rng({"train":71,"dev":72,"test":73}[k]).choice(len(eligible),n,replace=False)
        splits[k]=[eligible[int(i)] for i in sorted(indices)]
        report[k]={"official_sentences":len(allrows),"eligible_sentences":len(eligible),"selected_sentences":n,"selected_tokens":sum(len(d["words"]) for d in splits[k]),"selection_seed":{"train":71,"dev":72,"test":73}[k]}
    dump(OUT/"selected-sentences.json",{"dataset":"UD English EWT r2.18","selection":"2..35 syntactic words; independent fixed sample per official split","splits":splits,"counts":report})
    return splits,report

def token_features(words,known):
    low=[w.lower() for w in words]
    mapped=[w if w in known else "<unk>" for w in low]
    out=[]
    for t,w in enumerate(words):
        l=w.lower()
        fs=["bias","w="+mapped[t],"prev="+(mapped[t-1] if t else "<bos>"),"next="+(mapped[t+1] if t+1<len(words) else "<eos>")]
        fs += ["pre"+str(n)+"="+l[:n] for n in (1,2,3)]
        fs += ["suf"+str(n)+"="+l[-n:] for n in (1,2,3)]
        fs += ["title="+str(w.istitle()),"upper="+str(w.isupper()),"digit="+str(any(c.isdigit() for c in w)),"hyphen="+str("-" in w)]
        out.append(fs)
    return out

class ChainTagger(nn.Module):
    def __init__(self,nfeatures,nwords,ntags,neural=False):
        super().__init__();self.neural=neural
        self.transitions=nn.Parameter(torch.zeros(ntags,ntags))
        self.start=nn.Parameter(torch.zeros(ntags));self.end=nn.Parameter(torch.zeros(ntags))
        if neural:
            self.words=nn.Embedding(nwords,32,padding_idx=0)
            self.encoder=nn.LSTM(32,32,batch_first=True,bidirectional=True)
            self.head=nn.Linear(64,ntags)
        else:
            self.features=nn.Embedding(nfeatures,ntags,padding_idx=0)
            nn.init.zeros_(self.features.weight)
    def forward(self,feature_ids,word_ids,lengths):
        if self.neural:
            emb=self.words(word_ids)
            packed=pack_padded_sequence(emb,lengths.cpu(),batch_first=True,enforce_sorted=False)
            enc,_=self.encoder(packed)
            enc,_=pad_packed_sequence(enc,batch_first=True,total_length=word_ids.shape[1])
            return self.head(enc)
        return self.features(feature_ids).sum(2)

def batchify(rows,device="cpu"):
    b=len(rows);t=max(len(r["y"]) for r in rows);f=max(len(fs) for r in rows for fs in r["f"])
    fi=torch.zeros(b,t,f,dtype=torch.long);wi=torch.zeros(b,t,dtype=torch.long);ys=torch.zeros(b,t,dtype=torch.long)
    lengths=torch.tensor([len(r["y"]) for r in rows]);mask=torch.arange(t)[None,:]<lengths[:,None]
    for i,r in enumerate(rows):
        n=len(r["y"]);wi[i,:n]=torch.tensor(r["w"]);ys[i,:n]=torch.tensor(r["y"])
        for j,fs in enumerate(r["f"]):fi[i,j,:len(fs)]=torch.tensor(fs)
    return fi,wi,ys,lengths,mask

def torch_gold_score(e,model,y,lengths,mask):
    b,t,k=e.shape;ix=torch.arange(b)
    val=model.start[y[:,0]]+(e.gather(2,y[:,:,None]).squeeze(2)*mask).sum(1)+model.end[y[ix,lengths-1]]
    if t>1:val=val+(model.transitions[y[:,:-1],y[:,1:]]*mask[:,1:]).sum(1)
    return val

def torch_log_partition(e,model,mask):
    al=model.start+e[:,0]
    for t in range(1,e.shape[1]):
        nxt=e[:,t]+torch.logsumexp(al[:,:,None]+model.transitions[None,:,:],dim=1)
        al=torch.where(mask[:,t,None],nxt,al)
    return torch.logsumexp(al+model.end,dim=1)

def torch_best_score(e,model,mask):
    al=model.start+e[:,0]
    for t in range(1,e.shape[1]):
        nxt=e[:,t]+(al[:,:,None]+model.transitions[None,:,:]).max(dim=1).values
        al=torch.where(mask[:,t,None],nxt,al)
    return (al+model.end).max(dim=1).values

def model_loss(e,model,y,lengths,mask,objective):
    if objective=="independent":
        return (nn.functional.cross_entropy(e.transpose(1,2),y,reduction="none")*mask).sum()/mask.sum()
    gold=torch_gold_score(e,model,y,lengths,mask)
    if objective=="crf": losses=torch_log_partition(e,model,mask)-gold
    else:
        cost=torch.ones_like(e);cost.scatter_(2,y[:,:,None],0)
        losses=torch_best_score(e+cost,model,mask)-gold
    return losses.sum()/mask.sum()

def predict(model,rows,objective):
    model.eval();out=[]
    a=model.transitions.detach().numpy();s=model.start.detach().numpy();z=model.end.detach().numpy()
    with torch.no_grad():
        for off in range(0,len(rows),64):
            subset=rows[off:off+64];fi,wi,ys,ln,ma=batchify(subset);es=model(fi,wi,ln).numpy()
            for e,n in zip(es,ln.tolist()):
                out.append(e[:n].argmax(1).tolist() if objective=="independent" else viterbi(e[:n],a,s,z)[0])
    return out

def evaluate(pred,records,tag_ids,train_words):
    right=total=sent=ov=ovright=0
    for p,r in zip(pred,records):
        yy=[tag_ids[t] for t in r["tags"]]
        good=[a==b for a,b in zip(p,yy)]
        right+=sum(good);total+=len(yy);sent+=all(good)
        for word,g in zip(r["words"],good):
            if word.lower() not in train_words:ov+=1;ovright+=g
    return {"token_accuracy":right/total,"sentence_accuracy":sent/len(records),"oov_accuracy":ovright/ov if ov else None,"correct_tokens":right,"tokens":total,"correct_sentences":sent,"sentences":len(records),"oov_correct":ovright,"oov_tokens":ov}

def fit_hmm(train,tags,alpha):
    idx={t:i for i,t in enumerate(tags)};K=len(tags)
    wc=Counter(w.lower() for r in train for w in r["words"])
    vocab={w:i+1 for i,w in enumerate(sorted(w for w,c in wc.items() if c>=2))}
    V=len(vocab)+1;emit=np.full((K,V),alpha);trans=np.full((K,K+1),alpha);start=np.full(K,alpha)
    for r in train:
        yy=[idx[t] for t in r["tags"]];start[yy[0]]+=1
        for w,y in zip(r["words"],yy):emit[y,vocab.get(w.lower(),0)]+=1
        for a,b in zip(yy[:-1],yy[1:]):trans[a,b]+=1
        trans[yy[-1],K]+=1
    start/=start.sum();emit/=emit.sum(1,keepdims=True);trans/=trans.sum(1,keepdims=True)
    def infer(records):
        return [viterbi(np.log(emit[:,[vocab.get(w.lower(),0) for w in r["words"]]].T),np.log(trans[:,:K]),np.log(start),np.log(trans[:,K]))[0] for r in records]
    return infer,{"smoothing":alpha,"vocabulary_size":V,"start_row_sum":float(start.sum()),"transition_max_row_error":float(np.abs(trans.sum(1)-1).max()),"emission_max_row_error":float(np.abs(emit.sum(1)-1).max())}

def run_real_data():
    splits,counts=select_data();train=splits["train"]
    tags=sorted({t for r in train for t in r["tags"]});tid={t:i for i,t in enumerate(tags)}
    wc=Counter(w.lower() for r in train for w in r["words"]);known={w for w,c in wc.items() if c>=2};allwords=set(wc)
    vocab={"<pad>":0,"<unk>":1};vocab.update({w:i+2 for i,w in enumerate(sorted(known))})
    fmap={"<pad>":0}
    for r in train:
        for fs in token_features(r["words"],known):
            for f in fs:
                if f not in fmap:fmap[f]=len(fmap)
    encoded={}
    for key,records in splits.items():
        encoded[key]=[{"f":[[fmap[f] for f in fs if f in fmap] for fs in token_features(r["words"],known)],"w":[vocab.get(w.lower(),1) for w in r["words"]],"y":[tid[t] for t in r["tags"]]} for r in records]
    dump(OUT/"feature-vocabulary.json",{"tags":tags,"features":fmap,"words":vocab,"training_word_counts":dict(wc),"word_min_count":2})
    result={"dataset":"UD English EWT r2.18","counts":counts,"tags":tags,"tag_count":len(tags),"feature_count":len(fmap),"word_vocabulary_size":len(vocab),"features":"bias, word, previous word, next word, prefixes/suffixes 1..3, title/upper/digit/hyphen; vocabulary fitted on train","models":[]}
    predictions={}
    # Dictionary baseline.
    dic={}
    for r in train:
        for w,t in zip(r["words"],r["tags"]):dic.setdefault(w.lower(),Counter())[tid[t]]+=1
    default=Counter(t for r in encoded["train"] for t in r["y"]).most_common(1)[0][0]
    def dictpred(records):return [[dic[w.lower()].most_common(1)[0][0] if w.lower() in dic else default for w in r["words"]] for r in records]
    p=dictpred(splits["test"]);predictions["dictionary"]=p
    result["models"].append({"name":"dictionary","family":"word lookup","dev":evaluate(dictpred(splits["dev"]),splits["dev"],tid,allwords),"test":evaluate(p,splits["test"],tid,allwords),"selected_by":"training counts"})
    # Select HMM smoothing using dev; test is evaluated once.
    trials=[]
    for alpha in [.01,.1,1.]:
        infer,info=fit_hmm(train,tags,alpha);dev=evaluate(infer(splits["dev"]),splits["dev"],tid,allwords);trials.append((dev["token_accuracy"],alpha,dev,info))
    _,alpha,dev,info=max(trials,key=lambda q:q[0])
    infer,_=fit_hmm(train,tags,alpha);p=infer(splits["test"]);predictions["hmm"]=p
    result["models"].append({"name":"hmm","family":"generative word model","dev":dev,"test":evaluate(p,splits["test"],tid,allwords),"selected_by":"dev token accuracy over smoothing 0.01/0.1/1.0","settings":info,"smoothing_trials":[{"alpha":q[1],"dev":q[2]} for q in trials]})
    configs=[("linear-independent",False,"independent",10,.03),("linear-crf",False,"crf",10,.03),("linear-ssvm",False,"ssvm",10,.03),("bilstm-independent",True,"independent",12,.01),("bilstm-crf",True,"crf",12,.01)]
    for name,neural,objective,epochs,lr in configs:
        tick=time.time();torch.manual_seed(71)
        model=ChainTagger(len(fmap),len(vocab),len(tags),neural)
        opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=1e-5)
        best=-1.;beststate=None;history=[];bestepoch=0
        for epoch in range(1,epochs+1):
            model.train();order=np.random.default_rng(100+epoch).permutation(len(train));ls=0.;ntok=0
            for off in range(0,len(order),32):
                rows=[encoded["train"][int(i)] for i in order[off:off+32]]
                fi,wi,y,ln,mask=batchify(rows);opt.zero_grad();e=model(fi,wi,ln);loss=model_loss(e,model,y,ln,mask,objective);loss.backward()
                if neural:nn.utils.clip_grad_norm_(model.parameters(),5.)
                opt.step();ls+=float(loss.detach())*int(mask.sum());ntok+=int(mask.sum())
            dev=evaluate(predict(model,encoded["dev"],objective),splits["dev"],tid,allwords)
            history.append({"epoch":epoch,"train_loss_per_token":ls/ntok,"dev_token_accuracy":dev["token_accuracy"],"dev_sentence_accuracy":dev["sentence_accuracy"]})
            if dev["token_accuracy"]>best:best=dev["token_accuracy"];beststate=copy.deepcopy(model.state_dict());bestepoch=epoch
            print(name,epoch,round(ls/ntok,6),round(dev["token_accuracy"],6),flush=True)
        model.load_state_dict(beststate);p=predict(model,encoded["test"],objective);predictions[name]=p
        dev=evaluate(predict(model,encoded["dev"],objective),splits["dev"],tid,allwords)
        metric={"name":name,"family":"BiLSTM word embeddings" if neural else "shared linear features","objective":objective,"dev":dev,"test":evaluate(p,splits["test"],tid,allwords),"best_epoch":bestepoch,"epochs_run":epochs,"learning_rate":lr,"weight_decay":1e-5,"batch_size":32,"seed":71,"parameters":sum(p.numel() for p in model.parameters()),"history":history,"seconds":time.time()-tick,"selected_by":"highest dev token accuracy; earlier epoch wins ties"}
        result["models"].append(metric)
        torch.save({"state_dict":beststate,"tags":tags,"nfeatures":len(fmap),"nwords":len(vocab),"neural":neural,"objective":objective},OUT/(name+".pt"))
        dump(OUT/"real-data-results.json",result)
    dump(OUT/"real-data-results.json",result)
    dump(OUT/"test-predictions.json",{"tags":tags,"records":[{"sent_id":r["sent_id"],"words":r["words"],"gold":r["tags"],"predictions":{name:[tags[j] for j in pp[i]] for name,pp in predictions.items()}} for i,r in enumerate(splits["test"])]})
    return result

def make_figures(toy,real=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white","savefig.facecolor":"white"})
    def save(fig,name):
        fig.savefig(FIG/(name+".png"),dpi=160,bbox_inches="tight");fig.savefig(FIG/(name+".svg"),bbox_inches="tight");plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.1),gridspec_kw={"width_ratios":[1.05,1]})
    d=np.array(toy["delta"]);axs[0].imshow(d.T,cmap="Blues",vmin=-3,vmax=12)
    for t in range(3):
        for j in range(3):axs[0].text(t,j,f"{d[t,j]:.1f}",ha="center",va="center",color="white" if d[t,j]>7 else "#172735",fontsize=14)
    axs[0].set(xticks=range(3),xticklabels=toy["words"],yticks=range(3),yticklabels=toy["tags"],title="Viterbi: best prefix score")
    m=np.array(toy["marginals"]);axs[1].imshow(m.T,cmap="Greens",vmin=0,vmax=1)
    for t in range(3):
        for j in range(3):axs[1].text(t,j,f"{m[t,j]:.3f}",ha="center",va="center",fontsize=14,color="white" if m[t,j]>.65 else "#172735")
    axs[1].set(xticks=range(3),xticklabels=toy["words"],yticks=range(3),yticklabels=toy["tags"],title="Forward-backward: token marginals")
    fig.suptitle("Same scores; max keeps one prefix, sum keeps probability mass",fontsize=15);fig.tight_layout();save(fig,"trellis-and-marginals")
    fig,ax=plt.subplots(figsize=(10,4.6));top=toy["all_paths"][:9]
    ax.bar([" ".join(r["tags"]) for r in top],[r["probability"] for r in top],color=["#087e8b"]+["#80bdc3"]*8)
    ax.set(ylabel="Conditional probability",title=f"Top 9 of 27 paths; log Z = {toy['log_partition']:.4f}");ax.tick_params(axis="x",rotation=30);save(fig,"path-probabilities")
    fig,ax=plt.subplots(figsize=(8,4.2));arr=np.array(toy["lecture_counterexample"]["trained_probabilities_V_D"])
    x=np.arange(3);ax.bar(x-.18,arr[:,0],.36,label="V",color="#087e8b");ax.bar(x+.18,arr[:,1],.36,label="D",color="#d07b33");ax.set(xticks=x,xticklabels=["previous N, word c","previous P, word a","previous N, word a"],ylim=(0,1.07),ylabel="Conditional probability",title="Training the lecture's 9 / 9 / 1 example");ax.legend();save(fig,"lecture-counterexample")
    if real:
        names=[r["name"] for r in real["models"]];x=np.arange(len(names));fig,ax=plt.subplots(figsize=(11,5))
        for j,(key,label,color) in enumerate([("token_accuracy","Token","#087e8b"),("sentence_accuracy","Whole sentence","#d07b33"),("oov_accuracy","Unseen word","#9d769e")]):
            vals=[r["test"][key]*100 for r in real["models"]];ax.bar(x+(j-1)*.24,vals,.24,label=label,color=color)
        ax.set(xticks=x,xticklabels=names,ylim=(0,100),ylabel="Test accuracy (%)",title="UD English EWT r2.18 | 1000 train / 250 dev / 250 test sentences");ax.tick_params(axis="x",rotation=30);ax.legend(ncol=3,loc="upper left");save(fig,"ud-comparison")
        fig,ax=plt.subplots(figsize=(9,5))
        for r in real["models"]:
            if "history" in r:ax.plot([h["epoch"] for h in r["history"]],[100*h["dev_token_accuracy"] for h in r["history"]],marker=".",label=r["name"])
        ax.set(xlabel="Epoch",ylabel="Development token accuracy (%)",title="Epoch selected using the development split");ax.legend();save(fig,"dev-learning-curves")

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--toy-only",action="store_true");args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    tick=time.time();toy=toy_experiments();print("TOY",json.dumps(toy["checks"]),flush=True)
    real=None if args.toy_only else run_real_data()
    make_figures(toy,real)
    dump(OUT/("toy-run-info.json" if args.toy_only else "run-info.json"),{"script":"experiments/sequence_labeling2016.py","torch":torch.__version__,"numpy":np.__version__,"device":"cpu","threads":1,"elapsed_seconds":time.time()-tick,"toy_only":args.toy_only})
    print("DONE",round(time.time()-tick,2),flush=True)
if __name__=="__main__":main()
