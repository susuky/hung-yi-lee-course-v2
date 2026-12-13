"""Train both original-assignment methods and preserve their numerical paths."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
from pathlib import Path
import json,csv,time,platform
import numpy as np
from spam_model import (read_train,read_test,grouped_split,train_model,predict_values,
                        metrics,save_model,write_predictions,preprocess_apply,sigmoid)
from hw2_examples import plain
HERE=Path(__file__).resolve().parent
def dump(path,value):
    Path(path).write_text(json.dumps(plain(value),ensure_ascii=False,indent=2),encoding="utf-8")

def preserve_trace(dest,trace,model,Z,y,valX=None,valy=None):
    if model["method"]!="logistic":return
    first=trace["first"]
    arrays={"states":trace["states"],"gradients":trace["gradients"],"train_history":trace["history"],
            "first_logits":first["logits"],"first_probabilities":first["probabilities"],
            "first_residuals":first["residuals"],"first_per_sample_bce":first["per_sample_bce"],
            "first_weight_gradient":first["weight_gradient"],"first_bias_gradient":np.array(first["bias_gradient"])}
    np.savez_compressed(dest/"trace.npz",**arrays)
    dump(dest/"first-update.json",{k:v for k,v in first.items() if not isinstance(v,np.ndarray)})
    if valX is not None:
        V=preprocess_apply(valX,model)
        rows=[]
        for step in sorted(set([0,1,10,25,*range(50,len(trace["states"]),50),len(trace["states"])-1])):
            state=trace["states"][step];z=V@state[:-1]+state[-1]
            rows.append({"step":step,**metrics(valy,z)})
        dump(dest/"validation-history.json",rows)

def run(data_dir=None,output=None,steps=1500,seed=2016,validation_fraction=.2,learning_rate=.1):
    data_dir=Path(data_dir or HERE/"data");out=Path(output or HERE/"training")
    out.mkdir(parents=True,exist_ok=True)
    ids,X,y=read_train(data_dir/"spam_train.csv");test_ids,testX=read_test(data_dir/"spam_test.csv")
    tr,va,groups=grouped_split(X,y,validation_fraction,seed)
    with (out/"split.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["id","group","split","label"])
        train_set=set(tr.tolist())
        w.writerows((int(i),int(g),"train" if j in train_set else "validation",int(l))
                    for j,(i,g,l) in enumerate(zip(ids,groups,y)))
    conflicts=[]
    for g in np.unique(groups):
        members=np.flatnonzero(groups==g)
        if len(np.unique(y[members]))>1:
            conflicts.append({"group":int(g),"ids":ids[members].tolist(),"labels":y[members].tolist(),
                              "features":X[members[0]].tolist()})
    split_info={"seed":seed,"validation_fraction_by_group":validation_fraction,
                "group_rule":"Identical 57 numerical features; group majority class is used for stratification, ties assign 1.",
                "train_rows":len(tr),"validation_rows":len(va),
                "train_groups":len(np.unique(groups[tr])),"validation_groups":len(np.unique(groups[va])),
                "train_class_counts":np.bincount(y[tr],minlength=2),"validation_class_counts":np.bincount(y[va],minlength=2),
                "contradictory_groups":conflicts}
    dump(out/"split-summary.json",split_info)
    configs=[
      {"id":"logistic-standard-0.001","method":"logistic","transform":"standard","lam":.001},
      {"id":"logistic-log1p-0","method":"logistic","transform":"log1p","lam":0.},
      {"id":"logistic-log1p-0.001","method":"logistic","transform":"log1p","lam":.001},
      {"id":"logistic-log1p-0.01","method":"logistic","transform":"log1p","lam":.01},
      {"id":"gnb-log1p-0.01","method":"gnb","transform":"log1p","variance_floor":.01},
      {"id":"gnb-log1p-0.1","method":"gnb","transform":"log1p","variance_floor":.1},
      {"id":"gnb-log1p-1","method":"gnb","transform":"log1p","variance_floor":1.}]
    rows=[]
    for config in configs:
        cfg={**config,"steps":steps,"learning_rate":learning_rate}
        dest=out/config["id"];dest.mkdir(exist_ok=True);dump(dest/"config.json",cfg)
        start=time.perf_counter()
        model,trace=train_model(X[tr],y[tr],**{k:v for k,v in cfg.items() if k!="id"})
        training_seconds=time.perf_counter()-start
        save_model(dest/"model.npz",model)
        preserve_trace(dest,trace,model,preprocess_apply(X[tr],model),y[tr],X[va],y[va])
        vals={}
        for name,pos in [("train",tr),("validation",va)]:
            values=predict_values(model,X[pos])
            vals[name]=metrics(y[pos],values["logits"])
            np.savez_compressed(dest/(name+"-predictions.npz"),ids=ids[pos],labels=y[pos],
                                logits=values["logits"],probabilities=values["probabilities"])
        row={"id":config["id"],"config":cfg,"training_seconds":training_seconds,**vals}
        dump(dest/"results.json",row);rows.append(row)
        print(config["id"],"train",vals["train"]["accuracy"],"validation",vals["validation"]["accuracy"],
              "CE",vals["validation"]["mean_bce"],"seconds",training_seconds,flush=True)
    rank=lambda r:(-r["validation"]["accuracy"],r["validation"]["mean_bce"],r["id"])
    selected={}
    for method in ("logistic","gnb"):
        best=min([r for r in rows if r["config"]["method"]==method],key=rank)
        cfg=best["config"];dest=out/("final-"+method);dest.mkdir(exist_ok=True)
        start=time.perf_counter()
        model,trace=train_model(X,y,**{k:v for k,v in cfg.items() if k!="id"})
        train_seconds=time.perf_counter()-start
        save_model(dest/"model.npz",model);preserve_trace(dest,trace,model,preprocess_apply(X,model),y)
        start=time.perf_counter()
        values=predict_values(model,testX)
        write_predictions(dest/"prediction.csv",test_ids,values["probabilities"])
        inference_seconds=time.perf_counter()-start
        np.savez_compressed(dest/"test-predictions.npz",ids=test_ids,logits=values["logits"],probabilities=values["probabilities"])
        selected[method]={"selected_configuration":cfg,"validation":best["validation"],
                          "final_training_rows":len(y),"final_training_seconds":train_seconds,
                          "final_test_rows":len(test_ids),"final_inference_and_csv_seconds":inference_seconds,
                          "predicted_test_class_counts":np.bincount((values["probabilities"]>=.5).astype(int),minlength=2)}
        dump(dest/"results.json",selected[method])
    chosen=min(rows,key=rank)
    result={"data_source":"Original 4001 labeled training rows and 600 unlabeled assignment test rows",
            "split":split_info,"steps":steps,"threshold":.5,"selection_rule":"Final validation accuracy, then lower final validation BCE, then configuration ID",
            "no_epoch_selection":True,"models":rows,"selected":selected,
            "preferred_by_validation":chosen["id"],
            "majority_baseline_validation_accuracy":float(np.mean(y[va]==int(np.bincount(y[tr]).argmax()))),
            "runtime_environment":{"python":platform.python_version(),"numpy":np.__version__,"platform":platform.platform(),
                                   "openblas_threads":os.environ.get("OPENBLAS_NUM_THREADS"),"dtype":"float64"}}
    dump(out/"results.json",result)
    print("COMPLETE",json.dumps(plain({"split":split_info,"selected":selected,"preferred":chosen["id"]}),ensure_ascii=False),flush=True)
    return result

if __name__=="__main__":run()
