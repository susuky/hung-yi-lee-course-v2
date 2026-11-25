"""Fully recorded manual-NumPy RNN training for Fall 2015 Homework 2."""
from pathlib import Path
import argparse, copy, json, platform, time
import numpy as np
import hw2_core as c

LAB=Path(__file__).resolve().parent
ORDER=c.PARAMETER_ORDER

def default_config():
    return dict(seed=913,initial_seed=117,order_seed=271,hidden=8,epochs=60,batch_size=16,
                train_utterances=128,validation_utterances=48,test_utterances=64,
                learning_rates=[.003,.01],families=["frame","rnn_full","rnn_tbptt4"],
                rho=.9,epsilon=1e-8,clip_norm=5.,l2=0.,external_data=None,
                activation="tanh",selection=["validation_mean_edit_distance","validation_frame_cross_entropy","epoch"],
                origin="本講義新增的48維posteriorgram序列；各分段的第一幀帶線索，aa/ae段落其餘幀具有相同觀測分布。")

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(c.jsonable(value),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")

def make_specs(count,seed,prefix):
    rng=np.random.default_rng(seed)
    records=[]
    for i in range(count):
        n=int(rng.integers(3,7))
        phones=[]
        for j in range(n):
            choices=[x for x in ["aa","ae","b","d"] if not phones or x!=phones[-1]]
            phones.append(choices[int(rng.integers(len(choices)))])
        records.append(dict(id=f"{prefix}{i//8:03d}_u{i:03d}",phones=["sil"]+phones+["sil"],
                            durations=[int(rng.integers(1,3))]+rng.integers(2,6,size=n).tolist()+[int(rng.integers(1,3))]))
    return records

def render_specs(specs,seed,phone_map,mode="normal"):
    rng=np.random.default_rng(seed)
    p2i={r["phone"]:r["index"] for r in phone_map}
    active=[p2i[k] for k in ["aa","ae","b","d","sil"]]
    inactive=[i for i in range(len(phone_map)) if i not in active]
    sequences=[]
    for record in specs:
        rows=[];labels=[];segment_start=[]
        for phone,duration in zip(record["phones"],record["durations"]):
            if mode=="long" and phone!="sil":duration=duration*2+1
            for j in range(duration):
                prob=np.zeros(len(phone_map));prob[inactive]=.02/len(inactive)
                if phone in ["aa","ae"]:
                    other="ae" if phone=="aa" else "aa"
                    if j==0:
                        prob[p2i[phone]]=.56 if mode=="noisy" else .85
                        prob[p2i[other]]=.34 if mode=="noisy" else .05
                        for k in ["b","d","sil"]:prob[p2i[k]]=.08/3
                    else:
                        prob[p2i["aa"]]=prob[p2i["ae"]]=.46
                        for k in ["b","d","sil"]:prob[p2i[k]]=.06/3
                else:
                    prob[p2i[phone]]=.75 if mode=="noisy" else .9
                    remaining=.23 if mode=="noisy" else .08
                    for k in active:
                        if k!=p2i[phone]:prob[k]=remaining/4
                noise=.06 if mode=="noisy" else .015
                prob[active]=np.maximum(1e-6,prob[active]+rng.uniform(-noise,noise,size=len(active)))
                prob/=prob.sum()
                rows.append(prob);labels.append(p2i[phone]);segment_start.append(j==0)
        sequences.append(dict(id=record["id"],X=np.asarray(rows),y=np.asarray(labels,dtype=np.int64),
                              segment_start=np.asarray(segment_start,dtype=np.int8),
                              specification=record))
    return sequences

def corpus_from_text(feature_path,label_path,phone_map):
    parsed=c.parse_feature_text(Path(feature_path).read_text(encoding="utf-8"))
    if label_path is not None:
        p2i={r["phone"]:r["index"] for r in phone_map}
        parsed=c.align_label_text(parsed,Path(label_path).read_text(encoding="utf-8"),p2i)
    else:
        parsed=[dict(**u,y=np.full(len(u["X"]),-1,dtype=np.int64)) for u in parsed]
    return parsed

def packed(sequences):
    X,mask,lengths=c.pack_sequences([u["X"] for u in sequences])
    y=np.full(mask.shape,-1,dtype=np.int64)
    for i,u in enumerate(sequences):y[i,:len(u["y"])]=u["y"]
    return dict(X=X,y=y,mask=mask,lengths=lengths,ids=np.asarray([u["id"] for u in sequences]))

def prepare_data(output,config,phone_map):
    output=Path(output);d=output/"data";d.mkdir(parents=True,exist_ok=True)
    external=config.get("external_data")
    corpora={};specifications={}
    if external:
        for split,paths in external.items():
            corpora[split]=packed(corpus_from_text(paths["features"],paths.get("labels"),phone_map))
        origin={"kind":"external","paths":external}
    else:
        seed=config["seed"]
        specifications["train"]=make_specs(config["train_utterances"],seed+1,"tr")
        specifications["validation"]=make_specs(config["validation_utterances"],seed+2,"va")
        specifications["test"]=make_specs(config["test_utterances"],seed+3,"te")
        specifications["long"]=copy.deepcopy(specifications["test"])
        specifications["noisy"]=copy.deepcopy(specifications["test"])
        for si,split in enumerate(["train","validation","test","long","noisy"]):
            sequences=render_specs(specifications[split],seed+100+si,phone_map,split if split in ["long","noisy"] else "normal")
            feature_lines=[];label_lines=[]
            for seq in sequences:
                for t,(row,target) in enumerate(zip(seq["X"],seq["y"]),start=1):
                    frame_id=seq["id"]+"_"+str(t)
                    feature_lines.append(frame_id+" "+" ".join(format(v,".17g") for v in row))
                    label_lines.append(frame_id+","+phone_map[int(target)]["phone"])
            (d/(split+".post")).write_text("\n".join(feature_lines)+"\n",encoding="utf-8")
            (d/(split+".lab")).write_text("\n".join(label_lines)+"\n",encoding="utf-8")
            reread=corpus_from_text(d/(split+".post"),d/(split+".lab"),phone_map)
            for a,b in zip(sequences,reread):
                if a["id"]!=b["id"] or not np.array_equal(a["X"],b["X"]) or not np.array_equal(a["y"],b["y"]):
                    raise AssertionError("POST/LAB round trip differs")
            corpora[split]=packed(reread)
        origin={"kind":"authored","description":config["origin"],"specifications":"data/specifications.json",
                "paired_test_long_noisy":"Same sequence of phones; long changes non-silence durations, noisy changes posterior cue/noise strength."}
        write_json(d/"specifications.json",specifications)
    manifest={}
    for split,corpus in corpora.items():
        np.savez_compressed(d/(split+".npz"),**corpus)
        manifest[split]=dict(utterances=len(corpus["ids"]),frames=int(corpus["mask"].sum()),
                             max_length=int(corpus["lengths"].max()),min_length=int(corpus["lengths"].min()),
                             feature_dimension=corpus["X"].shape[-1],labeled=bool(np.all(corpus["y"][corpus["mask"]>0]>=0)),
                             path="data/"+split+".npz")
    write_json(d/"manifest.json",dict(origin=origin,splits=manifest,phone_map=phone_map,
                                      features="Frame ID then48 floating-point probabilities; .post is read by the same parser as a row-based .ark."))
    return corpora,manifest

def initialize(D,H,C,seed):
    rng=np.random.default_rng(seed)
    Wx=rng.normal(0,.2,size=(D,H))
    Q,R=np.linalg.qr(rng.normal(size=(H,H)))
    Q*=np.where(np.diag(R)>=0,1.,-1.)[None,:]
    return dict(Wx=Wx,Wh=.8*Q,bh=np.zeros(H),Wo=rng.normal(0,.2,size=(H,C)),bo=np.zeros(C))

def evaluate(corpus,p,phone_map,smoothing=None,activation="tanh"):
    f=c.rnn_forward(corpus["X"],p,mask=corpus["mask"],activation=activation)
    rows=[];references=[];hypotheses=[]
    total_ce=0.;correct=0;labeled=bool(np.all(corpus["y"][corpus["mask"]>0]>=0))
    logp=c.log_softmax(f["logits"])
    for i,(uid,length) in enumerate(zip(corpus["ids"],corpus["lengths"])):
        length=int(length)
        pred=f["predictions"][i,:length].tolist()
        if smoothing is not None:
            pred=c.majority_filter(pred,smoothing["radius"],smoothing["min_votes"])["labels"]
        predphones=[phone_map[k]["phone"] for k in pred]
        trimmed=c.trim_phones(predphones)["trimmed"]
        row=dict(id=str(uid),length=length,frame_prediction=pred,predicted_phones=predphones,
                 trimmed_prediction=trimmed,submission="".join(next(r["character"] for r in phone_map if r["phone"]==k) for k in trimmed))
        if labeled:
            gold=corpus["y"][i,:length]
            ref=c.trim_phones([phone_map[int(k)]["phone"] for k in gold])["trimmed"]
            ed=c.edit_distance(ref,trimmed)
            ce=float(-logp[i,np.arange(length),gold].sum())
            ncorrect=int(np.sum(f["predictions"][i,:length]==gold))
            row.update(gold_indices=gold.tolist(),trimmed_gold=ref,edit_distance=ed["distance"],
                       substitutions=ed["substitutions"],deletions=ed["deletions"],insertions=ed["insertions"],
                       frame_loss_sum=ce,frame_accuracy=ncorrect/length)
            references.append(ref);hypotheses.append(trimmed);total_ce+=ce;correct+=ncorrect
        rows.append(row)
    metrics=dict(utterances=len(rows),frames=int(corpus["mask"].sum()))
    if labeled:
        seq=c.sequence_metrics(references,hypotheses)
        metrics.update({k:v for k,v in seq.items() if k!="rows"})
        metrics.update(frame_cross_entropy=total_ce/metrics["frames"],frame_accuracy=correct/metrics["frames"])
    return dict(metrics=metrics,rows=rows,forward=f)

def key(metrics,epoch):
    return (metrics["mean_edit_distance"],metrics["frame_cross_entropy"],epoch)

def save_model(path,p,phone_map,family,epoch,activation="tanh"):
    metadata=dict(classes=[r["phone"] for r in phone_map],characters=[r["character"] for r in phone_map],
                  activation=activation,hidden_initialization="zero at every utterance",family=family,epoch=int(epoch))
    np.savez_compressed(path,**p,metadata=np.asarray(json.dumps(metadata,ensure_ascii=False)))

def save_stage(directory,stage,corpora,p,phone_map,activation="tanh"):
    out={}
    for split,corpus in corpora.items():
        q=evaluate(corpus,p,phone_map,activation=activation)
        np.savez_compressed(directory/(stage+"-"+split+".npz"),
                            probabilities=q["forward"]["probabilities"],logits=q["forward"]["logits"],
                            hidden=q["forward"]["hidden"],predictions=q["forward"]["predictions"],
                            mask=corpus["mask"],lengths=corpus["lengths"],ids=corpus["ids"])
        write_json(directory/(stage+"-"+split+".json"),dict(metrics=q["metrics"],utterances=q["rows"]))
        out[split]=q["metrics"]
    return out

def train_model(directory,config,family,eta,initial,corpora,phone_map,orders):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    p={k:v.copy() for k,v in initial.items()}
    if family=="frame":p["Wh"][:]=0
    start={k:v.copy() for k,v in p.items()}
    accumulator={k:np.zeros_like(v) for k,v in p.items()}
    epochs=config["epochs"];batch_size=config["batch_size"]
    train=corpora["train"];valid=corpora["validation"]
    initial_eval=evaluate(valid,p,phone_map,activation=config["activation"])["metrics"]
    initial_train=evaluate(train,p,phone_map,activation=config["activation"])["metrics"]
    best={k:v.copy() for k,v in p.items()};best_epoch=0;best_metrics=initial_eval
    history=[dict(epoch=0,updates=0,train=initial_train,validation=initial_eval,best_epoch_so_far=0)]
    checkpoint=[c.flatten(p)]
    trace={k:[] for k in ["before","after","raw_gradients","clipped_gradients","rms_before","rms_after","batch_indices","epoch","step","gradient_norm","clip_scale","objective"]}
    truncate=4 if family=="rnn_tbptt4" else None
    updates=0
    for epoch in range(1,epochs+1):
        order=orders[epoch-1]
        for first in range(0,len(order),batch_size):
            ids=order[first:first+batch_size]
            q=c.rnn_loss_backward(train["X"][ids],train["y"][ids],p,mask=train["mask"][ids],
                                  l2=config["l2"],truncate=truncate,activation=config["activation"])
            grad={k:v.copy() for k,v in q["gradients"].items()}
            if family=="frame":grad["Wh"][:]=0
            clipped=c.clip_gradients(grad,config["clip_norm"])
            new,new_acc,displacement=c.rmsprop_update(p,clipped["gradients"],accumulator,eta,config["rho"],config["epsilon"])
            trace["before"].append(c.flatten(p));trace["after"].append(c.flatten(new))
            trace["raw_gradients"].append(c.flatten(grad));trace["clipped_gradients"].append(c.flatten(clipped["gradients"]))
            trace["rms_before"].append(c.flatten(accumulator));trace["rms_after"].append(c.flatten(new_acc))
            padded_ids=np.full(batch_size,-1,dtype=np.int64);padded_ids[:len(ids)]=ids
            trace["batch_indices"].append(padded_ids)
            updates+=1
            trace["epoch"].append(epoch);trace["step"].append(updates)
            trace["gradient_norm"].append(clipped["norm"]);trace["clip_scale"].append(clipped["scale"])
            trace["objective"].append(q["objective"])
            if updates==1:
                np.savez_compressed(directory/"first-update.npz",X=train["X"][ids],y=train["y"][ids],mask=train["mask"][ids],
                                    batch_indices=ids,hidden=q["hidden"],preactivation=q["preactivation"],
                                    probabilities=q["probabilities"],output_gradient=q["output_gradient"],
                                    hidden_direct=q["hidden_direct"],hidden_future=q["hidden_future"],
                                    hidden_delta=q["hidden_delta"],input_gradient=q["input_gradient"],
                                    **{"per_time_"+k:v for k,v in q["per_time"].items()})
            p,accumulator=new,new_acc
        tr=evaluate(train,p,phone_map,activation=config["activation"])["metrics"];va=evaluate(valid,p,phone_map,activation=config["activation"])["metrics"]
        if key(va,epoch)<key(best_metrics,best_epoch):
            best={k:v.copy() for k,v in p.items()};best_epoch=epoch;best_metrics=va
        history.append(dict(epoch=epoch,updates=updates,train=tr,validation=va,best_epoch_so_far=best_epoch))
        checkpoint.append(c.flatten(p))
        if epoch%20==0 or epoch==epochs:
            print(json.dumps(dict(model=directory.name,epoch=epoch,train=tr["mean_edit_distance"],valid=va["mean_edit_distance"],best=best_epoch)),flush=True)
    np.savez_compressed(directory/"trace.npz",**{k:np.asarray(v) for k,v in trace.items()})
    np.savez_compressed(directory/"checkpoints.npz",epochs=np.arange(epochs+1),parameters=np.stack(checkpoint))
    write_json(directory/"history.json",history)
    for stage,params,epoch in [("initial",start,0),("best",best,best_epoch),("last",p,epochs)]:
        save_model(directory/(stage+".npz"),params,phone_map,family,epoch,config["activation"])
    stages=directory/"stages";stages.mkdir(exist_ok=True)
    stage_results={stage:save_stage(stages,stage,corpora,params,phone_map,config["activation"])
                   for stage,params in [("initial",start),("best",best),("last",p)]}
    probes=directory/"probes";probes.mkdir(exist_ok=True)
    probe_index=[]
    for split in [k for k in ["test","long","noisy"] if k in corpora]:
        corpus=corpora[split]
        if np.any(corpus["y"][corpus["mask"]>0] < 0):
            continue
        for i in range(min(2,len(corpus["ids"]))):
            n=int(corpus["lengths"][i])
            q=c.rnn_loss_backward(corpus["X"][i,:n],corpus["y"][i,:n],best,truncate=truncate,activation=config["activation"])
            if family=="frame":q["gradients"]["Wh"][:]=0
            name=split+"-"+str(i)
            payload={k:q[k] for k in ["X","target","hidden","preactivation","probabilities","logits","output_gradient","hidden_direct","hidden_future","hidden_delta","input_gradient","initial_gradient"]}
            payload.update({"gradient_"+k:v for k,v in q["gradients"].items()})
            np.savez_compressed(probes/(name+".npz"),**payload)
            probe_index.append(dict(split=split,index=i,id=str(corpus["ids"][i]),path="probes/"+name+".npz",loss=q["cross_entropy"]))
    active=sum(v.size for k,v in p.items() if family!="frame" or k!="Wh")
    result=dict(model=directory.name,family=family,learning_rate=eta,best_epoch=best_epoch,
                updates=updates,parameter_order=list(ORDER),parameter_shapes={k:list(v.shape) for k,v in p.items()},
                stored_coordinates=sum(v.size for v in p.values()),trainable_parameters=active,
                stages=stage_results,probes=probe_index,
                selection="Unrounded tuple(validation mean edit distance, validation frame CE, epoch); epoch0 is eligible.",
                truncated_bptt=truncate,freeze_recurrent_matrix=family=="frame")
    write_json(directory/"config.json",dict(**config,model_family=family,learning_rate=eta))
    write_json(directory/"results.json",result)
    print(json.dumps(dict(model=directory.name,best_epoch=best_epoch,test=stage_results["best"].get("test")),ensure_ascii=False),flush=True)
    return result

def run_training(output,config=None):
    config={**default_config(),**(config or {})}
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    phone_map=c.read_phone_map((LAB/"48_idx_chr.map").read_text(encoding="utf-8"))
    write_json(output/"config.json",config)
    corpora,manifest=prepare_data(output,config,phone_map)
    D=corpora["train"]["X"].shape[-1];H=config["hidden"];C=len(phone_map)
    initial=initialize(D,H,C,config["initial_seed"])
    np.savez_compressed(output/"shared-initial.npz",**initial)
    rng=np.random.default_rng(config["order_seed"])
    orders=np.stack([rng.permutation(len(corpora["train"]["ids"])) for _ in range(config["epochs"])])
    np.save(output/"epoch-orders.npy",orders)
    started=time.perf_counter();models=[]
    for family in config["families"]:
        for eta in config["learning_rates"]:
            name=family+"-lr"+format(eta,"g").replace(".","p")
            models.append(train_model(output/name,config,family,eta,initial,corpora,phone_map,orders))
    selected=[];postprocessing=[]
    for family in config["families"]:
        candidates=[m for m in models if m["family"]==family]
        chosen=min(enumerate(candidates),key=lambda iv:(key(iv[1]["stages"]["best"]["validation"],iv[1]["best_epoch"]),iv[0]))[1]
        selected.append(dict(family=family,model=chosen["model"],best_epoch=chosen["best_epoch"],learning_rate=chosen["learning_rate"],
                             validation=chosen["stages"]["best"]["validation"],evaluation=chosen["stages"]["best"]))
        with np.load(output/chosen["model"]/"best.npz",allow_pickle=False) as z:p={k:z[k] for k in ORDER}
        variants=[None,dict(radius=1,min_votes=2),dict(radius=2,min_votes=3)]
        scores=[evaluate(corpora["validation"],p,phone_map,v,config["activation"])["metrics"] for v in variants]
        win=min(range(len(variants)),key=lambda i:(scores[i]["mean_edit_distance"],i))
        evaluated={split:evaluate(corpus,p,phone_map,variants[win],config["activation"]) for split,corpus in corpora.items()}
        record=dict(family=family,model=chosen["model"],variants=variants,validation_scores=scores,selected_variant=win,
                    results={split:v["metrics"] for split,v in evaluated.items()})
        postprocessing.append(record)
        write_json(output/(family+"-postprocessing.json"),record)
        for split,v in evaluated.items():
            ids=[row["id"] for row in v["rows"]];seqs=[row["trimmed_prediction"] for row in v["rows"]]
            csv=c.export_submission(ids,seqs,{r["phone"]:r["character"] for r in phone_map})
            (output/(family+"-"+split+"-prediction.csv")).write_text(csv,encoding="utf-8")
            write_json(output/(family+"-"+split+"-predictions.json"),v["rows"])
    result=dict(status="completed",config=config,data=manifest,models=models,selected_models=selected,
                postprocessing=postprocessing,model_count=len(models),total_updates=sum(m["updates"] for m in models),
                elapsed_seconds=time.perf_counter()-started,python=platform.python_version(),numpy=np.__version__,
                original_assignment="https://www.kaggle.com/competitions/104-1-mlds-hw2",
                corpus_origin=config["origin"])
    write_json(output/"results.json",result)
    print(json.dumps(dict(status=result["status"],models=len(models),updates=result["total_updates"],seconds=result["elapsed_seconds"]),ensure_ascii=False),flush=True)
    return result

def predict(model_path,features_path,output_path,map_path=None,smoothing=None):
    with np.load(model_path,allow_pickle=False) as z:
        p={k:z[k] for k in ORDER};meta=json.loads(str(z["metadata"]))
    rows=c.parse_feature_text(Path(features_path).read_text(encoding="utf-8"))
    X,mask,lengths=c.pack_sequences([r["X"] for r in rows])
    f=c.rnn_forward(X,p,mask=mask,activation=meta["activation"])
    classes=meta["classes"];characters=meta["characters"]
    p2ch=dict(zip(classes,characters))
    sequences=[]
    for i,n in enumerate(lengths):
        labels=f["predictions"][i,:int(n)].tolist()
        if smoothing is not None:labels=c.majority_filter(labels,**smoothing)["labels"]
        sequences.append(c.trim_phones([classes[k] for k in labels])["trimmed"])
    out=Path(output_path);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(c.export_submission([r["id"] for r in rows],sequences,p2ch),encoding="utf-8")
    return dict(utterances=len(rows),output=str(out))

def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="command",required=True)
    train=sub.add_parser("train");train.add_argument("--output",type=Path,required=True);train.add_argument("--config",type=Path)
    pred=sub.add_parser("predict");pred.add_argument("--model",type=Path,required=True);pred.add_argument("--features",type=Path,required=True);pred.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="train":
        cfg=json.loads(args.config.read_text(encoding="utf-8")) if args.config else None
        run_training(args.output,cfg)
    else:
        print(json.dumps(predict(args.model,args.features,args.output),ensure_ascii=False))

if __name__=="__main__":main()
