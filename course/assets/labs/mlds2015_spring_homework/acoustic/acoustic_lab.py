"""Frame acoustic models and linear sequence models for the2015 interfaces."""
from pathlib import Path
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","4")
import argparse,csv,json,time,math
import numpy as np
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from homework_examples import read_maps,frame_key,joint_feature,edit_distance

def read_ark(path):
    rows=[]
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        fields=line.split()
        if fields:rows.append((fields[0],np.asarray(fields[1:],float)))
    return sorted(rows,key=lambda r:frame_key(r[0]))
def read_labels(path):
    with Path(path).open(encoding="utf-8") as f:return {a:b for a,b in csv.reader(f) if a!="Id"}
def group_rows(rows,labels=None):
    _,a,b=read_maps();indices={r["phone"]:r["index"] for r in b};out=[]
    for name,x in rows:
        utt,t=frame_key(name)
        if not out or out[-1]["id"]!=utt:out.append({"id":utt,"speaker":utt.split("_")[0],"frame_ids":[],"x":[],"y":[]})
        out[-1]["frame_ids"].append(name);out[-1]["x"].append(x)
        if labels is not None:out[-1]["y"].append(indices[labels[name]])
    for r in out:r["x"]=np.asarray(r["x"]);r["y"]=np.asarray(r["y"],int)
    return out
def context(x,radius):
    return np.asarray([x[np.clip(np.arange(t-radius,t+radius+1),0,len(x)-1)].ravel() for t in range(len(x))])
def softmax(z):
    q=np.asarray(z)-np.max(z,axis=-1,keepdims=True);e=np.exp(q);return e/e.sum(-1,keepdims=True)
def sequence_chars(y):
    _,a,b=read_maps();by={r["index"]:r for r in b};chars=[by[int(k)]["char"] for k in y];s=[c for i,c in enumerate(chars) if i==0 or c!=chars[i-1]]
    silent=next(r["char"] for r in b if r["phone"]=="sil")
    if s and s[0]==silent:s=s[1:]
    if s and s[-1]==silent:s=s[:-1]
    return "".join(s)
def fast_viterbi(emission,transition,tol=1e-12):
    T,K=emission.shape;d=emission[0].copy();rank=np.arange(K);back=np.zeros((T,K),int)
    for t in range(1,T):
        z=d[:,None]+transition;mx=z.max(0);ties=np.abs(z-mx[None,:])<=tol
        prev=np.argmin(np.where(ties,rank[:,None],K+1),axis=0);back[t]=prev;d=z[prev,np.arange(K)]+emission[t]
        order=np.lexsort((np.arange(K),rank[prev]));rank=np.empty(K,int);rank[order]=np.arange(K)
    candidates=np.flatnonzero(np.abs(d-d.max())<=tol);last=candidates[np.argmin(rank[candidates])]
    path=[int(last)]
    for t in range(T-1,0,-1):path.append(int(back[t,path[-1]]))
    return np.asarray(path[::-1]),float(d[last])
def fixture(out,seed=2015,noise=.65,speakers=12,utterances_per_speaker=10):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(seed)
    phones=["sil","aa","ae","b","n","s","sh","iy"];projection=rng.normal(size=(3,69))*.45
    angles=np.arange(7)*2*np.pi/7;codes=np.r_[[[0,0,-1]],np.c_[np.cos(angles),np.sin(angles),np.ones(7)]]
    means=codes@projection
    patterns=[[0,1,3,1,4,0],[0,2,3,2,4,0],[0,7,6,7,4,0],[0,1,5,2,4,0],[0,2,5,1,4,0],[0,7,3,2,6,0]]
    split={f"spk{s:02d}":"train" if s<8 else "validation" if s<10 else "test" for s in range(speakers)}
    rows=[];records=[]
    for s in range(speakers):
        shift=rng.normal(0,.18,69)
        for u in range(utterances_per_speaker):
            pattern=patterns[int(rng.integers(len(patterns)))];durations=rng.integers(3,8,len(pattern));y=np.repeat(pattern,durations);x=means[y].copy()
            for t in range(len(y)):x[t]=.8*means[y[t]]+.1*means[y[max(0,t-1)]]+.1*means[y[min(len(y)-1,t+1)]]
            x+=shift+rng.normal(0,noise,x.shape);uid=f"spk{s:02d}_u{u:03d}"
            for t,(vec,lab) in enumerate(zip(x,y),1):rows.append((f"{uid}_{t}",vec,phones[int(lab)],split[f"spk{s:02d}"]))
            records.append({"id":uid,"speaker":f"spk{s:02d}","split":split[f"spk{s:02d}"],"phones":[phones[k] for k in pattern],"durations":durations.tolist(),"frames":len(y)})
    for part in ["train","test"]:
        use=[r for r in rows if (r[3]!="test")==(part=="train")]
        (out/(part+".ark")).write_text("\n".join(name+" "+" ".join(format(v,".12g") for v in x) for name,x,phone,sp in use)+"\n",encoding="utf-8")
        with (out/(part+".lab" if part=="train" else "test-reference.lab")).open("w",newline="",encoding="utf-8") as f:csv.writer(f).writerows((name,phone) for name,x,phone,sp in use)
    report={"origin":"Authored69-dimensional acoustic fixture with explicit prototypes, speaker shifts, durations and noise; not TIMIT observations.","seed":seed,"noise":noise,"speakers":split,"phone_inventory":phones,"projection":projection.tolist(),"prototype_codes":codes.tolist(),"prototype_means":means.tolist(),"patterns":[[phones[k] for k in p] for p in patterns],"utterances":records,"counts":{p:{"utterances":sum(r["split"]==p for r in records),"frames":sum(r["frames"] for r in records if r["split"]==p)} for p in ["train","validation","test"]}}
    (out/"fixture.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    return report
def load_fixture(path):
    p=Path(path);meta=json.loads((p/"fixture.json").read_text(encoding="utf-8"))
    labeled=group_rows(read_ark(p/"train.ark"),read_labels(p/"train.lab"));test=group_rows(read_ark(p/"test.ark"),read_labels(p/"test-reference.lab"))
    return {part:[r for r in labeled if meta["speakers"][r["speaker"]]==part] for part in ["train","validation"]}|{"test":test},meta
def predict_mlp(p,x):
    z=x@p["W1"].T+p["b1"];h=np.maximum(z,0);logits=h@p["W2"].T+p["b2"];prob=softmax(logits)
    return z,h,logits,prob
def evaluate_frames(p,x,y):
    prob=predict_mlp(p,x)[-1];return {"mean_nll":float(-np.log(prob[np.arange(len(y)),y]).mean()),"correct":int((prob.argmax(1)==y).sum()),"total":len(y),"accuracy":float((prob.argmax(1)==y).mean())}
def sequence_metrics(records,predictions):
    distances=[];correct=total=0
    for r,yp in zip(records,predictions):
        correct+=int((yp==r["y"]).sum());total+=len(yp);gold=sequence_chars(r["y"]);pred=sequence_chars(yp)
        distance=edit_distance({"reference":list(gold),"prediction":list(pred)})["distance"]
        distances.append({"id":r["id"],"gold":gold,"prediction":pred,"edit_distance":distance,"reference_symbols":len(gold),"exact":gold==pred})
    denom=sum(d["reference_symbols"] for d in distances)
    return {"frame_correct":correct,"frames":total,"frame_accuracy":correct/total,"utterance_exact":sum(d["exact"] for d in distances),"utterances":len(distances),"edit_distance":sum(d["edit_distance"] for d in distances),"reference_symbols":denom,"symbol_error_rate":sum(d["edit_distance"] for d in distances)/denom,"predictions":distances}
def train_mlp(data,out,cfg):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(cfg["seed"])
    expanded={s:[context(r["x"],cfg["radius"]) for r in records] for s,records in data.items()}
    X={s:np.concatenate(v) for s,v in expanded.items()};Y={s:np.concatenate([r["y"] for r in data[s]]) for s in data}
    mean=X["train"].mean(0);std=X["train"].std(0);std=np.where(std==0,1,std);X={s:(x-mean)/std for s,x in X.items()}
    D=X["train"].shape[1];H=cfg["hidden"];K=48
    p={"W1":rng.normal(0,math.sqrt(2/D),(H,D)),"b1":np.zeros(H),"W2":rng.normal(0,math.sqrt(2/H),(K,H)),"b2":np.zeros(K)}
    velocity={k:np.zeros_like(v) for k,v in p.items()};np.savez_compressed(out/"initial.npz",**p,mean=mean,std=std)
    history=[{"epoch":0,"train":evaluate_frames(p,X["train"],Y["train"]),"validation":evaluate_frames(p,X["validation"],Y["validation"])}];best=None;best_key=(-1,-math.inf);steps=[];t0=time.perf_counter()
    for epoch in range(1,cfg["epochs"]+1):
        order=rng.permutation(len(Y["train"]));np.save(out/f"epoch-{epoch:02d}-order.npy",order)
        for start in range(0,len(order),cfg["batch_size"]):
            ix=order[start:start+cfg["batch_size"]];x=X["train"][ix];y=Y["train"][ix];z,h,logits,prob=predict_mlp(p,x);delta=prob.copy();delta[np.arange(len(y)),y]-=1;delta/=len(y);dh=(delta@p["W2"])*(z>0)
            grad={"W1":dh.T@x+cfg["l2"]*p["W1"],"b1":dh.sum(0),"W2":delta.T@h+cfg["l2"]*p["W2"],"b2":delta.sum(0)}
            if not steps:first={"indices":ix,"inputs":x,"targets":y,"hidden_logits":z,"hidden":h,"logits":logits,"probabilities":prob,**{"gradient_"+k:v.copy() for k,v in grad.items()}}
            for k in p:velocity[k]=cfg["momentum"]*velocity[k]+grad[k];p[k]-=cfg["learning_rate"]*velocity[k]
            if not steps:np.savez_compressed(out/"first-update.npz",**first,**{"after_"+k:v for k,v in p.items()})
            steps.append({"step":len(steps)+1,"epoch":epoch,"batch_size":len(ix),"mean_nll_before":float(-np.log(prob[np.arange(len(y)),y]).mean()),"gradient_norm":float(math.sqrt(sum(np.sum(v*v) for v in grad.values())))})
        row={"epoch":epoch,"train":evaluate_frames(p,X["train"],Y["train"]),"validation":evaluate_frames(p,X["validation"],Y["validation"])};history.append(row)
        key=(row["validation"]["accuracy"],-row["validation"]["mean_nll"])
        if key>best_key:best_key=key;best={k:v.copy() for k,v in p.items()};best_epoch=epoch
    np.savez_compressed(out/"last.npz",**p,mean=mean,std=std);np.savez_compressed(out/"best.npz",**best,mean=mean,std=std)
    outputs={}
    for split,records in data.items():
        preds=[];probs=[]
        for x in expanded[split]:
            pp=predict_mlp(best,(x-mean)/std)[-1];preds.append(pp.argmax(1));probs.append(pp)
        outputs[split]=sequence_metrics(records,preds)
        np.savez_compressed(out/(split+"-predictions.npz"),**{f"probability_{i}":v for i,v in enumerate(probs)},**{f"labels_{i}":v for i,v in enumerate(preds)})
    result={"config":cfg,"parameter_count":sum(v.size for v in p.values()),"normalization_fit":"training speakers only","history":history,"steps":steps,"best_epoch":best_epoch,"best_selection":"maximum validation frame accuracy, then minimum validation mean NLL; first epoch wins exact tie","results":outputs,"seconds":time.perf_counter()-t0}
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result
def train_sequence(data,out,cfg):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(cfg["seed"]);K=48;D=data["train"][0]["x"].shape[1]
    allx=np.concatenate([r["x"] for r in data["train"]]);mean=allx.mean(0);std=np.where(allx.std(0)==0,1,allx.std(0));X={s:[(r["x"]-mean)/std for r in recs] for s,recs in data.items()}
    w=np.zeros(K*D+K*K);accum=np.zeros_like(w);step=0;history=[];events=[];best_key=(math.inf,-math.inf);best=None;t0=time.perf_counter()
    np.savez_compressed(out/"initial.npz",weights=w,mean=mean,std=std)
    def evaluate(weight,split):
        W=weight[:K*D].reshape(K,D);A=weight[K*D:].reshape(K,K);pred=[fast_viterbi(x@W.T,A)[0] for x in X[split]]
        return sequence_metrics(data[split],pred)
    history.append({"epoch":0,"train":evaluate(w,"train"),"validation":evaluate(w,"validation")})
    for epoch in range(1,cfg["epochs"]+1):
        order=rng.permutation(len(data["train"]));np.save(out/f"epoch-{epoch:02d}-order.npy",order)
        for i in order:
            x=X["train"][int(i)];y=data["train"][int(i)]["y"];W=w[:K*D].reshape(K,D);A=w[K*D:].reshape(K,K);score=x@W.T
            if cfg["method"]=="hinge":score=score+(np.arange(K)[None,:]!=y[:,None])
            pred,pred_score=fast_viterbi(score,A);fg,_,_=joint_feature(x,y,K);fp,_,_=joint_feature(x,pred,K);delta=fg-fp
            before=w.copy();rate=cfg["learning_rate"]/math.sqrt(1+step/1000)
            w=(1-rate*cfg["l2"])*w+rate*delta;step+=1;accum+=w
            if step==1:np.savez_compressed(out/"first-update.npz",x=x,y=y,prediction=pred,gold_feature=fg,predicted_feature=fp,delta=delta,before=before,after=w,emission=before[:K*D].reshape(K,D)@x.T,transition=before[K*D:].reshape(K,K))
            events.append({"step":step,"epoch":epoch,"utterance":data["train"][int(i)]["id"],"prediction":pred.tolist(),"gold":y.tolist(),"mistake":bool(np.any(pred!=y)),"nonzero_feature_change":bool(np.any(delta!=0)),"learning_rate":rate,"feature_delta_norm":float(np.linalg.norm(delta))})
        avg=accum/step;use=avg if cfg["method"]=="perceptron" else w
        row={"epoch":epoch,"train":evaluate(use,"train"),"validation":evaluate(use,"validation")};history.append(row);key=(row["validation"]["symbol_error_rate"],-row["validation"]["frame_accuracy"])
        np.savez_compressed(out/f"epoch-{epoch:02d}.npz",weights=w,averaged_weights=avg)
        if key<best_key:best_key=key;best=use.copy();best_epoch=epoch
    np.savez_compressed(out/"best.npz",weights=best,mean=mean,std=std);np.savez_compressed(out/"last.npz",weights=w,averaged_weights=accum/step,mean=mean,std=std)
    result={"config":cfg,"dimension":len(w),"best_epoch":best_epoch,"selection":"minimum validation collapsed-symbol error rate, then maximum frame accuracy; first epoch on exact tie","normalization_fit":"training speakers only","history":history,"events":events,"results":{s:evaluate(best,s) for s in data},"seconds":time.perf_counter()-t0}
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8");return result
def run(data_dir,out,seed=2015,noise=.65,epochs=30):
    data_dir=Path(data_dir);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    meta=fixture(data_dir,seed,noise);data,_=load_fixture(data_dir);runs=[]
    for name,H,r in [("frame-24",24,0),("context-24",24,1),("context-48",48,1)]:
        cfg={"hidden":H,"radius":r,"epochs":epochs,"batch_size":128,"learning_rate":.08,"momentum":.9,"l2":.001,"seed":seed}
        result=train_mlp(data,out/name,cfg);runs.append({"method":name,"kind":"MLP","directory":(out/name).as_posix(),"best_epoch":result["best_epoch"],"validation":{k:v for k,v in result["results"]["validation"].items() if k!="predictions"},"test":{k:v for k,v in result["results"]["test"].items() if k!="predictions"},"seconds":result["seconds"]});print(json.dumps(runs[-1]),flush=True)
    for method in ["perceptron","hinge"]:
        cfg={"method":method,"epochs":20,"learning_rate":.08 if method=="perceptron" else .02,"l2":0. if method=="perceptron" else .001,"seed":seed}
        result=train_sequence(data,out/method,cfg);runs.append({"method":method,"kind":"linear sequence","directory":(out/method).as_posix(),"best_epoch":result["best_epoch"],"validation":{k:v for k,v in result["results"]["validation"].items() if k!="predictions"},"test":{k:v for k,v in result["results"]["test"].items() if k!="predictions"},"seconds":result["seconds"]});print(json.dumps(runs[-1]),flush=True)
    report={"origin":meta["origin"],"data":meta["counts"],"speaker_split":meta["speakers"],"runs":runs,"mlp_selection":max([r for r in runs if r["kind"]=="MLP"],key=lambda r:r["validation"]["frame_accuracy"])["method"],"sequence_selection":min([r for r in runs if r["kind"]=="linear sequence"],key=lambda r:r["validation"]["symbol_error_rate"])["method"]}
    (out/"comparison.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8");return report
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--data",default=str(HERE/"data"));ap.add_argument("--out",default=str(HERE/"training"));ap.add_argument("--seed",type=int,default=2015);ap.add_argument("--noise",type=float,default=.65);ap.add_argument("--epochs",type=int,default=30);a=ap.parse_args();run(a.data,a.out,a.seed,a.noise,a.epochs)
