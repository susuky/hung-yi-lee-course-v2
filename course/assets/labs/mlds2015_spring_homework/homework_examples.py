"""Numerical examples for the three Spring 2015 homework interfaces."""
from pathlib import Path
import itertools, math, json, collections, re
import numpy as np
HERE=Path(__file__).resolve().parent
def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):serial(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [serial(v) for v in x]
    return x
def softmax(z):
    e=np.exp(np.asarray(z,float)-np.max(z,axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)
def logsoftmax(z):
    a=np.asarray(z,float)-np.max(z,axis=-1,keepdims=True)
    return a-np.log(np.exp(a).sum(axis=-1,keepdims=True))
def frame_key(s):
    utterance,frame=s.rsplit("_",1)
    return utterance,int(frame)
def frame_alignment(d):
    lab=dict(d["labels"]);rows=[]
    for name,x in sorted(d["frames"],key=lambda r:frame_key(r[0])):
        rows.append({"id":name,"utterance":frame_key(name)[0],"frame":frame_key(name)[1],"x":x,"label":lab[name]})
    return {"inputs":d,"aligned_rows":rows,"order":[r["id"] for r in rows],"groups":{u:[r["id"] for r in rows if r["utterance"]==u] for u in dict.fromkeys(r["utterance"] for r in rows)}}
def training_statistics(d):
    x=np.asarray(d["train"],float);q=np.asarray(d["held_out"],float)
    mu=x.mean(0);var=((x-mu)**2).mean(0);std=np.sqrt(var);den=np.where(std==0,1,std)
    return {"inputs":d,"mean":mu,"population_variance":var,"standard_deviation":std,"denominator":den,"train_transformed":(x-mu)/den,"held_out_transformed":(q-mu)/den,"held_out_if_included_in_fit":(q-np.concatenate([x,q]).mean(0))/np.where(np.concatenate([x,q]).std(0)==0,1,np.concatenate([x,q]).std(0))}
def utterance_context(d):
    rows=[]
    for name,x in d["utterances"].items():
        x=np.asarray(x,float);r=d["radius"]
        for t in range(len(x)):
            idx=[int(np.clip(t+k,0,len(x)-1)) for k in range(-r,r+1)]
            rows.append({"utterance":name,"frame":t+1,"source_frames":[i+1 for i in idx],"vector":x[idx].reshape(-1)})
    return {"inputs":d,"rows":rows}
def dnn_pass(d,parameters=None):
    p={k:np.asarray(v,float) for k,v in (parameters or d["parameters"]).items()}
    x=np.asarray(d["x"],float);target=np.asarray(d["target"],int)
    z1=x@p["W1"].T+p["b1"];a=1/(1+np.exp(-z1));z2=a@p["W2"].T+p["b2"];lp=logsoftmax(z2);prob=np.exp(lp)
    loss=-lp[np.arange(len(x)),target];delta=prob.copy();delta[np.arange(len(x)),target]-=1
    sample=[]
    for i in range(len(x)):
        hdelta=(p["W2"].T@delta[i])*a[i]*(1-a[i])
        sample.append({"output_delta":delta[i],"hidden_delta":hdelta,"W1":np.outer(hdelta,x[i]),"b1":hdelta,"W2":np.outer(delta[i],a[i]),"b2":delta[i],"input_gradient":p["W1"].T@hdelta})
    grads={k:np.mean([s[k] for s in sample],axis=0) for k in p}
    return {"parameters":p,"hidden_logits":z1,"hidden":a,"output_logits":z2,"probabilities":prob,"example_losses":loss,"mean_loss":float(loss.mean()),"sample_gradients":sample,"gradients":grads}
def dnn_step(d):
    before=dnn_pass(d);updated={k:before["parameters"][k]-d["learning_rate"]*before["gradients"][k] for k in before["parameters"]}
    return {"inputs":d,"parameter_count":sum(np.asarray(x).size for x in d["parameters"].values()),"before":before,"updated_parameters":updated,"after":dnn_pass(d,updated)}
def read_maps():
    p=HERE/"data/phones"
    phone39=dict(line.split() for line in (p/"48_39.map").read_text(encoding="utf-8").splitlines() if line.strip())
    def read(name):return [{"phone":a,"index":int(b),"char":c} for a,b,c in [line.split() for line in (p/name).read_text(encoding="utf-8").splitlines() if line.strip()]]
    return phone39,read("48_idx_chr.map_a"),read("48_idx_chr.map_b")
def phone_marginal(d):
    m,a,b=read_maps();p={r["phone"]:float(d["probabilities"].get(r["phone"],0)) for r in a};pooled=collections.defaultdict(float)
    for k,v in p.items():pooled[m[k]]+=v
    max48=max(p,key=p.get);max39=max(pooled,key=pooled.get)
    return {"inputs":d,"mapping":m,"probability_48":p,"probability_39":dict(pooled),"argmax_48":max48,"mapped_argmax_48":m[max48],"argmax_marginal_39":max39,"probability_sum":sum(p.values())}
def joint_feature(x,y,k):
    x=np.asarray(x,float);emission=np.zeros((k,x.shape[1]));transition=np.zeros((k,k))
    for t,label in enumerate(y):emission[label]+=x[t]
    for a,b in zip(y,y[1:]):transition[a,b]+=1
    return np.concatenate([emission.ravel(),transition.ravel()]),emission,transition
def joint_feature_example(d):
    _,a,b=read_maps();idx={r["phone"]:r["index"] for r in a};x=np.asarray(d["x"],float);labels=[idx[s] for s in d["phones"]]
    f,e,t=joint_feature(x,labels,48)
    return {"inputs":d,"label_indices":labels,"emission":e,"transition":t,"flat":f,"dimension":len(f),"nonzero_indices":np.flatnonzero(f),"emission_sum":e.sum(0),"transition_total":t.sum()}
def map_versions(d):
    _,a,b=read_maps();byb={r["phone"]:r for r in b};perm=np.asarray([byb[r["phone"]]["index"] for r in a],int)
    x=np.asarray(d["x"],float);labels=[next(r["index"] for r in a if r["phone"]==s) for s in d["phones"]]
    fa,ea,ta=joint_feature(x,labels,48);fb,eb,tb=joint_feature(x,perm[labels],48)
    wa=np.arange(48*x.shape[1]+48*48,dtype=float).reshape(-1)/1000
    ew=wa[:48*x.shape[1]].reshape(48,-1);tw=wa[48*x.shape[1]:].reshape(48,48);new_e=np.zeros_like(ew);new_t=np.zeros_like(tw);new_e[perm]=ew;new_t[np.ix_(perm,perm)]=tw
    wb=np.r_[new_e.ravel(),new_t.ravel()]
    return {"inputs":d,"a_to_b":perm,"differences":[{"phone":r["phone"],"part_a":r,"part_b":byb[r["phone"]]} for r in a if r["index"]!=byb[r["phone"]]["index"]],"weights_a":wa,"weights_b":wb,"feature_a":fa,"feature_b":fb,"score_a":float(wa@fa),"score_b":float(wb@fb),"score_using_unconverted_weights":float(wa@fb)}
def choose(rows,tol=1e-12):
    best=rows[0]
    for row in rows[1:]:
        if row["score"]>best["score"]+tol or (abs(row["score"]-best["score"])<=tol and tuple(row["path"])<tuple(best["path"])):best=row
    return best
def enum_scores(emission,transition):
    e=np.asarray(emission,float);a=np.asarray(transition,float);rows=[]
    for y in itertools.product(range(e.shape[1]),repeat=len(e)):
        local=[e[t,s] for t,s in enumerate(y)];edges=[a[i,j] for i,j in zip(y,y[1:])]
        rows.append({"path":list(y),"node_scores":local,"edge_scores":edges,"score":float(sum(local)+sum(edges))})
    return rows
def viterbi(emission,transition):
    e=np.asarray(emission,float);a=np.asarray(transition,float);T,K=e.shape;dp=np.empty_like(e);back=np.full((T,K),-1,int);paths=[[None]*K for _ in range(T)];edges=[]
    for k in range(K):dp[0,k]=e[0,k];paths[0][k]=[k]
    for t in range(1,T):
        for k in range(K):
            rows=[]
            for j in range(K):
                r={"time":t,"previous":j,"current":k,"path":paths[t-1][j]+[k],"score":float(dp[t-1,j]+a[j,k]+e[t,k])}
                rows.append(r);edges.append(r)
            best=choose(rows);dp[t,k]=best["score"];back[t,k]=best["previous"];paths[t][k]=best["path"]
    winner=choose([{"path":paths[-1][k],"score":float(dp[-1,k])} for k in range(K)])
    return {"table":dp,"backpointers":back,"edges":edges,"best":winner}
def viterbi_example(d):
    rows=enum_scores(d["emission"],d["transition"])
    return {"inputs":d,"paths":rows,"enumeration_best":choose(rows),"dynamic_program":viterbi(d["emission"],d["transition"])}
def position_feature(y,T,K):
    e=np.zeros((T,K));a=np.zeros((K,K))
    for t,k in enumerate(y):e[t,k]=1
    for i,j in zip(y,y[1:]):a[i,j]+=1
    return np.r_[e.ravel(),a.ravel()]
def loss_augmented(d):
    e=np.asarray(d["emission"],float);a=np.asarray(d["transition"],float);gold=d["gold"];T,K=e.shape
    fgold=position_feature(gold,T,K);w=np.r_[e.ravel(),a.ravel()]
    costs=np.asarray([[float(k!=gold[t]) for k in range(K)] for t in range(T)])
    plain=viterbi(e,a)["best"];aug=viterbi(e+costs,a)["best"];fhat=position_feature(aug["path"],T,K);gradient=fhat-fgold
    goldscore=float(w@fgold);hinge=aug["score"]-goldscore;updated=w-d["learning_rate"]*gradient
    newe=updated[:T*K].reshape(T,K);newa=updated[T*K:].reshape(K,K)
    after_aug=viterbi(newe+costs,newa)["best"];after_gold=float(updated@fgold)
    return {"inputs":d,"weights":w,"gold_feature":fgold,"plain_best":plain,"hamming_addition":costs,"augmented_best":aug,"augmented_feature":fhat,"gold_score":goldscore,"hinge":hinge,"gradient":gradient,"updated_weights":updated,"after_augmented_best":after_aug,"after_gold_score":after_gold,"after_hinge":after_aug["score"]-after_gold}
def perceptron_trace(d):
    K=d["classes"];D=len(d["examples"][0]["x"][0]);w=np.zeros(K*D+K*K);average=np.zeros_like(w);events=[];step=0
    for epoch in range(1,d["epochs"]+1):
        for i,example in enumerate(d["examples"]):
            x=np.asarray(example["x"],float);e=x@w[:K*D].reshape(K,D).T;a=w[K*D:].reshape(K,K);pred=viterbi(e,a)["best"]["path"]
            fg,_,_=joint_feature(x,example["y"],K);fp,_,_=joint_feature(x,pred,K);delta=fg-fp;before=w.copy();w=w+d["learning_rate"]*delta;step+=1;average+=w
            events.append({"step":step,"epoch":epoch,"example":i,"gold":example["y"],"prediction":pred,"mistake":pred!=example["y"],"gold_feature":fg,"predicted_feature":fp,"delta":delta,"nonzero_weight_change":bool(np.any(delta!=0)),"before":before,"after":w.copy(),"running_average":average/step})
    avg=average/step
    def predictions(weights):
        return [viterbi(np.asarray(ex["x"])@weights[:K*D].reshape(K,D).T,weights[K*D:].reshape(K,K))["best"] for ex in d["examples"]]
    return {"inputs":d,"events":events,"weights":w,"averaged_weights":avg,"mistakes":sum(x["mistake"] for x in events),"nonzero_weight_changes":sum(x["nonzero_weight_change"] for x in events),"final_predictions":predictions(w),"averaged_predictions":predictions(avg)}
def phone_sequence(d):
    _,a,b=read_maps();m={r["phone"]:r["char"] for r in b};raw=[m[p] for p in d["phones"]];collapsed=[x for i,x in enumerate(raw) if i==0 or x!=raw[i-1]]
    trimmed=collapsed.copy();sil=m["sil"]
    if trimmed and trimmed[0]==sil:trimmed=trimmed[1:]
    if trimmed and trimmed[-1]==sil:trimmed=trimmed[:-1]
    return {"inputs":d,"map_b":m,"raw_characters":raw,"collapsed":collapsed,"trimmed":trimmed,"output":"".join(trimmed)}
def edit_distance(d):
    ref=d["reference"];hyp=d["prediction"];dp=np.zeros((len(ref)+1,len(hyp)+1),int);dp[:,0]=np.arange(len(ref)+1);dp[0]=np.arange(len(hyp)+1)
    for i in range(1,len(ref)+1):
        for j in range(1,len(hyp)+1):dp[i,j]=min(dp[i-1,j]+1,dp[i,j-1]+1,dp[i-1,j-1]+int(ref[i-1]!=hyp[j-1]))
    i,j=len(ref),len(hyp);operations=[]
    while i or j:
        if i and j and dp[i,j]==dp[i-1,j-1]+int(ref[i-1]!=hyp[j-1]):operations.append({"operation":"match" if ref[i-1]==hyp[j-1] else "substitute","reference":ref[i-1],"prediction":hyp[j-1]});i-=1;j-=1
        elif i and dp[i,j]==dp[i-1,j]+1:operations.append({"operation":"delete","reference":ref[i-1]});i-=1
        else:operations.append({"operation":"insert","prediction":hyp[j-1]});j-=1
    return {"inputs":d,"table":dp,"distance":int(dp[-1,-1]),"reference_length":len(ref),"phone_error_rate":float(dp[-1,-1]/len(ref)),"operations":operations[::-1]}
def five_option_bigram(d):
    counts=collections.Counter();row=collections.Counter();vocab=sorted(set(w for s in d["training"] for w in s)|{"</s>"});alpha=d["alpha"]
    for sent in d["training"]:
        words=["<s>"]+sent+["</s>"]
        for a,b in zip(words,words[1:]):counts[a,b]+=1;row[a]+=1
    results=[]
    for choice in d["choices"]:
        words=["<s>"]+d["prefix"]+[choice]+d["suffix"]+["</s>"];pairs=[]
        for a,b in zip(words,words[1:]):
            prob=(counts[a,b]+alpha)/(row[a]+alpha*len(vocab))
            pairs.append({"history":a,"word":b,"count":counts[a,b],"history_count":row[a],"probability":prob,"log_probability":math.log(prob)})
        idx=len(d["prefix"])
        results.append({"choice":choice,"prefix_only_probability":pairs[idx]["probability"],"full_log_probability":sum(x["log_probability"] for x in pairs),"terms":pairs})
    return {"inputs":d,"vocabulary":vocab,"counts":[{"history":a,"word":b,"count":n} for (a,b),n in sorted(counts.items())],"rows":dict(row),"candidates":results,"prefix_winner":max(results,key=lambda r:r["prefix_only_probability"])["choice"],"whole_sentence_winner":max(results,key=lambda r:r["full_log_probability"])["choice"]}
def class_softmax(d):
    cp=softmax(d["class_logits"]);within=[softmax(x) for x in d["within_logits"]];probs=[];target=d["target"];gc=cp.copy();gw=[np.zeros_like(x) for x in within];cstar=None
    for c,words in enumerate(d["classes"]):
        for j,word in enumerate(words):
            probs.append({"word":word,"class":c,"slot":j,"class_probability":cp[c],"within_probability":within[c][j],"probability":cp[c]*within[c][j]})
            if word==target:cstar=c;jstar=j
    gc[cstar]-=1;gw[cstar]=within[cstar].copy();gw[cstar][jstar]-=1
    return {"inputs":d,"class_probabilities":cp,"within_probabilities":within,"word_probabilities":probs,"sum":sum(x["probability"] for x in probs),"class_loss":-math.log(cp[cstar]),"within_loss":-math.log(within[cstar][jstar]),"loss":-math.log(cp[cstar]*within[cstar][jstar]),"class_gradient":gc,"within_gradients":gw}
def rnn_pass(d,parameters=None):
    p={k:np.asarray(v,float) for k,v in (parameters or d["parameters"]).items()};steps=[];prev=np.asarray(d["h0"],float)
    for word,target in zip(d["input_ids"],d["target_ids"]):
        a=p["U"][:,word]+p["W"]@prev+p["b"];h=np.tanh(a);z=p["V"]@h+p["c"];lp=logsoftmax(z);prob=np.exp(lp)
        steps.append({"input":word,"target":target,"previous_hidden":prev,"preactivation":a,"hidden":h,"logits":z,"probabilities":prob,"loss":float(-lp[target])});prev=h
    grads={k:np.zeros_like(v) for k,v in p.items()};next_delta=np.zeros_like(prev);back=[];T=len(steps)
    for t in reversed(range(T)):
        s=steps[t];dz=s["probabilities"].copy();dz[s["target"]]-=1;dz/=T;from_output=p["V"].T@dz;from_future=p["W"].T@next_delta;delta=(from_output+from_future)*(1-s["hidden"]**2)
        grads["V"]+=np.outer(dz,s["hidden"]);grads["c"]+=dz;grads["U"][:,s["input"]]+=delta;grads["W"]+=np.outer(delta,s["previous_hidden"]);grads["b"]+=delta
        back.append({"time":t,"output_delta":dz,"from_output":from_output,"from_future":from_future,"hidden_delta":delta});next_delta=delta
    return {"parameters":p,"steps":steps,"backward":back[::-1],"gradients":grads,"mean_loss":sum(s["loss"] for s in steps)/T,"perplexity":math.exp(sum(s["loss"] for s in steps)/T)}
def rnn_step(d):
    before=rnn_pass(d);updated={k:v-d["learning_rate"]*before["gradients"][k] for k,v in before["parameters"].items()}
    return {"inputs":d,"parameter_count":sum(v.size for v in before["parameters"].values()),"before":before,"updated_parameters":updated,"after":rnn_pass(d,updated)}
def perplexity_weighting(d):
    tokens=sum(r["tokens"] for r in d["documents"]);nll=sum(r["nll"] for r in d["documents"]);means=[r["nll"]/r["tokens"] for r in d["documents"]];ppls=[math.exp(m) for m in means]
    return {"inputs":d,"mean_nlls":means,"document_perplexities":ppls,"total_nll":nll,"total_tokens":tokens,"token_weighted_mean_nll":nll/tokens,"corpus_perplexity":math.exp(nll/tokens),"unweighted_document_perplexity_mean":sum(ppls)/len(ppls),"exp_unweighted_mean_nll":math.exp(sum(means)/len(means))}
def original_sample_score(root):
    base=Path(root)/"sources/data/ml2015-spring-hw3/original/MSR_Sentence_Completion_Challenge_V1/Data"
    lines=[s.split("\t") for s in (base/"sample.lm_output.txt").read_text(encoding="utf-8").splitlines()]
    gold=(base/"Holmes.lm_format.answers.txt").read_text(encoding="utf-8").splitlines();norm=lambda x:" ".join(x.split())
    predictions=[]
    for i in range(len(gold)):
        rows=lines[5*i:5*i+5];best=max(range(5),key=lambda j:float(rows[j][1]))
        predictions.append({"id":i+1,"option":"abcde"[best],"scores":[float(r[1]) for r in rows],"correct":norm(rows[best][0])==norm(gold[i])})
    return {"source":"Original MSR sample.lm_output.txt / Holmes.lm_format.answers.txt","predictions":predictions,"correct":sum(r["correct"] for r in predictions),"total":len(predictions),"development_correct":sum(r["correct"] for r in predictions[:520]),"test_correct":sum(r["correct"] for r in predictions[520:])}
def run(data,source_root=None):
    functions=[frame_alignment,training_statistics,utterance_context,dnn_step,phone_marginal,joint_feature_example,map_versions,viterbi_example,loss_augmented,perceptron_trace,phone_sequence,edit_distance,five_option_bigram,class_softmax,rnn_step,perplexity_weighting]
    result={f.__name__:f(data[f.__name__]) for f in functions}
    if source_root is not None:result["original_sample_score"]=original_sample_score(source_root)
    return serial(result)
