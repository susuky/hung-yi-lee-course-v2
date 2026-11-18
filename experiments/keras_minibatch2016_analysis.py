"""Read saved 2016 Keras models, inspect their representations, and fit only t-SNE layouts."""
from pathlib import Path
import os
for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]:os.environ.setdefault(key,"1")
import json
import numpy as np
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
import sklearn
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/keras-mini-batch-2016"
def save(p,v):
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def forward(x,weights):
    a=x;result=[]
    for i in range(len(weights)//2):
        a=a@weights[f"p{2*i}"]+weights[f"p{2*i+1}"]
        if i < len(weights)//2-1:a=np.maximum(a,0)
        result.append(a)
    return result
def all_parts(x,weights,batch=512):
    pieces=[forward(x[i:i+batch],weights) for i in range(0,len(x),batch)]
    return [np.concatenate([p[j] for p in pieces]) for j in range(len(pieces[0]))]
def neighbors(a,y,k=10):
    nn=NearestNeighbors(n_neighbors=k+1,n_jobs=1).fit(a)
    _,ii=nn.kneighbors(a)
    use=np.stack([row[row!=n][:k] for n,row in enumerate(ii)])
    match=(y[use]==y[:,None])
    return use,match.mean(1)
def main():
    results=json.loads((OUT/"results.json").read_text("utf-8"))
    groups={}
    for dataset,modes in [("mnist",["sorted","fixed_random","reshuffle"]),("reuters",["linear","hidden64"])]:
        for mode in modes:
            rr=[r for r in results if r["dataset"]==dataset and r["mode"]==mode]
            row={"n":len(rr),"params":rr[0]["params"],"selected_epochs":[r["selected_epoch"] for r in rr],
                 "seeds":[r["seed"] for r in rr],"updates_each":rr[0]["updates"]}
            for stop in ["final","selected"]:
                row[stop]={}
                for split in ["train","val","test"]:
                    row[stop][split]={}
                    for metric in ["ce","accuracy","macro_recall","macro_f1"]:
                        v=np.array([r[stop][split][metric] for r in rr])
                        row[stop][split][metric]={"values":v.tolist(),"mean":float(v.mean()),"sd":float(v.std(ddof=1))}
            groups[f"{dataset}-{mode}"]=row
    data=np.load(OUT/"mnist-data.npz")
    path=OUT/"mnist-reshuffle-seed17";weights=dict(np.load(path/"selected.npz"))
    val=all_parts(data["val_x"],weights);test=all_parts(data["test_x"],weights)
    units=np.argsort(-np.var(val[0].astype("float64"),axis=0),kind="stable")[:3]
    unit_records=[];unit_arrays={"first_kernel":weights["p0"],"first_bias":weights["p1"],"units":units,
                               "validation_variance":np.var(val[0].astype("float64"),axis=0)}
    for u in units:
        u=int(u);order=np.argsort(-test[0][:,u],kind="stable")[:8]
        w=weights["p0"][:,u];b=weights["p1"][u];box=(w>0).astype("float32")
        example=int(order[0]);x=data["test_x"][example]
        contribution=x*w
        z=float(np.dot(x,w)+b)
        rec={"unit":u,"validation_variance":float(np.var(val[0][:,u].astype("float64"))),
             "bias":float(b),"top_test_indices":order.tolist(),"top_labels":data["test_y"][order].tolist(),
             "top_activation":test[0][order,u].tolist(),"box_z":float(np.sum(w[w>0],dtype="float64")+b),
             "example_test_index":example,"example_positive_sum":float(contribution[w>0].sum(dtype="float64")),
             "example_negative_sum":float(contribution[w<0].sum(dtype="float64")),"example_z":z,
             "example_relu":max(z,0.)}
        unit_records.append(rec)
        unit_arrays.update({f"unit{u}_top_images":data["test_x"][order].reshape(-1,28,28),
                            f"unit{u}_top_labels":data["test_y"][order],
                            f"unit{u}_top_activation":test[0][order,u],
                            f"unit{u}_box":box.reshape(28,28),
                            f"unit{u}_example":x.reshape(28,28),
                            f"unit{u}_contribution":contribution.reshape(28,28)})
    np.savez_compressed(OUT/"first-layer-analysis.npz",**unit_arrays)
    rng=np.random.default_rng(20161028);ix=np.concatenate([
        rng.choice(np.flatnonzero(data["test_y"]==c),size=100,replace=False) for c in range(10)])
    rng.shuffle(ix);y=data["test_y"][ix]
    feats={"pixels":data["test_x"][ix],"h1":test[0][ix],"h2":test[1][ix],"h3":test[2][ix]}
    arrays={"indices":ix,"labels":y,**feats};neighbor_rows=[]
    for name,feat in feats.items():
        nn,match=neighbors(feat,y)
        arrays[f"{name}_neighbor_indices"]=nn;arrays[f"{name}_neighbor_match"]=match
        neighbor_rows.append({"layer":name,"mean_same_label_fraction":float(match.mean()),
                             "per_class":[float(match[y==c].mean()) for c in range(10)]})
    init=np.random.default_rng(2016).normal(0,1e-4,(len(y),2)).astype("float32")
    tsne_rows=[]
    for name,perplexity in [("h1",30),("h2",30),("h3",30),("h1",5),("h1",50)]:
        model=TSNE(n_components=2,perplexity=perplexity,init=init.copy(),learning_rate="auto",
                   max_iter=1000,random_state=2016,n_jobs=1,method="barnes_hut",angle=.5)
        xy=model.fit_transform(feats[name])
        key=f"{name}_p{perplexity}"
        arrays[key]=xy
        tsne_rows.append({"key":key,"layer":name,"perplexity":perplexity,
                          "kl":float(model.kl_divergence_),"n_iter":int(model.n_iter_),
                          "learning_rate":float(model.learning_rate_)})
        print(json.dumps({"tsne":tsne_rows[-1]}),flush=True)
    np.savez_compressed(OUT/"representations.npz",**arrays)
    order_analysis=[]
    for seed in [17,31,59]:
        row={"seed":seed,"modes":{}}
        for mode in ["sorted","fixed_random","reshuffle"]:
            p=OUT/f"mnist-{mode}-seed{seed}"
            first=dict(np.load(p/"first-step.npz"));orders=np.load(p/"orders.npz")["orders"]
            row["modes"][mode]={"first_batch_label_counts":np.bincount(first["y"],minlength=10).tolist(),
               "first_gradient_norm":float(np.sqrt(sum(np.square(first[f"g{i}"].astype("float64")).sum()
                                      for i in range(8)))),"epoch1_first20":orders[0,:20].tolist(),
               "epoch2_first20":orders[1,:20].tolist(),
               "same_order_every_epoch":bool(np.all(orders==orders[0]))}
        a=np.load(OUT/f"mnist-fixed_random-seed{seed}/first-step.npz")
        b=np.load(OUT/f"mnist-reshuffle-seed{seed}/first-step.npz")
        row["fixed_and_reshuffle_first_step_equal"]=all(np.array_equal(a[k],b[k]) for k in a.files)
        row["same_initial_all_modes"]=all(
           np.array_equal(np.load(OUT/f"mnist-sorted-seed{seed}/initial.npz")[f"p{i}"],
                          np.load(OUT/f"mnist-{m}-seed{seed}/initial.npz")[f"p{i}"])
           for m in ["fixed_random","reshuffle"] for i in range(8))
        order_analysis.append(row)
    rdata=np.load(OUT/"reuters-data.npz")
    description=json.loads((OUT/"reuters-description.json").read_text("utf-8"))
    wi=json.loads((ROOT/"sources/data/keras-reuters-2016/reuters_word_index.json").read_text("utf-8"))
    inv={int(v)+3:k for k,v in wi.items()};inv.update({0:"[PAD]",1:"[START]",2:"[OOV]",3:"[UNUSED]"})
    pred=np.load(OUT/"reuters-hidden64-seed17/selected-predictions.npz")["test_logits"]
    exp=np.exp(pred-pred.max(1,keepdims=True));prob=exp/exp.sum(1,keepdims=True)
    guess=pred.argmax(1);truth=rdata["test_y"]
    cases=[]
    for condition in [guess==truth,guess!=truth]:
        chosen=np.flatnonzero(condition)
        chosen=chosen[np.argsort(-prob[chosen].max(1),kind="stable")][:3]
        for i in chosen:
            cases.append({"test_index":int(i),"truth":int(truth[i]),"predicted":int(guess[i]),
               "truth_name":description["classes"][truth[i]],"predicted_name":description["classes"][guess[i]],
               "confidence":float(prob[i,guess[i]]),"active_words":[inv[j] for j in np.flatnonzero(rdata["test_x"][i]) if j>=4][:50]})
    counts=np.bincount(rdata["train_y"],minlength=46);major=int(counts.argmax())
    reuters={"train_class_counts":counts.tolist(),"majority_label":major,
             "majority_class":description["classes"][major],
             "majority_test_accuracy":float(np.mean(truth==major)),"majority_macro_recall":1/46,
             "active_features":{"train_mean":float(rdata["train_x"].sum(1).mean()),
                               "test_mean":float(rdata["test_x"].sum(1).mean())},
             "cases":cases,"binary_equal_after_word_permutation":bool(np.array_equal(*json.loads((OUT/"mechanisms.json").read_text("utf-8"))["bag_of_words"]["binary"][:2])),
             "last_batch":len(rdata["train_y"])%128}
    result={"groups":groups,"models":len(results),"updates":sum(r["updates"] for r in results),
            "first_layer":{"selection":"three largest activation variances on fixed validation images",
              "source_run":"mnist-reshuffle-seed17","stop":"selected","units":unit_records},
            "representations":{"source_run":"mnist-reshuffle-seed17","stop":"selected",
              "sample":"100 fixed test images per class, total 1000","sample_seed":20161028,
              "neighbors":neighbor_rows,"neighbor_metric":"Euclidean distance in original features; 10 neighbors, excluding self",
              "tsne_initialization":"same seed-2016-generated random 1000 by 2 array for all five layouts",
              "sklearn":sklearn.__version__,"tsne":tsne_rows},
            "order_analysis":order_analysis,"reuters":reuters}
    save(OUT/"analysis.json",result)
    print(json.dumps({"groups":{k:{"selected_test":v["selected"]["test"]} for k,v in groups.items()},
                      "units":unit_records,"neighbors":neighbor_rows,"reuters":reuters},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
