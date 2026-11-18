"""2016 Keras lesson: training order, learned features, and Reuters topic classification."""
from pathlib import Path
import os
os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse, json, math, time, platform, inspect
import numpy as np
import torch
import keras
torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/keras-mini-batch-2016"

def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def scalar(x):
    if hasattr(x, "detach"): return float(x.detach().cpu())
    return float(x)

def weights(model):
    return {f"p{i}": v.detach().cpu().numpy().copy() for i, v in enumerate([w.value for w in model.trainable_weights])}

def set_weights_dict(model, d):
    model.set_weights([np.asarray(d[f"p{i}"]) for i in range(len(model.trainable_weights))])

def logits(model, x, batch=512):
    with torch.no_grad():
        return np.concatenate([model(x[i:i+batch], training=False).detach().cpu().numpy()
                               for i in range(0, len(x), batch)])

def scores(z, y):
    zz = z.astype("float64")
    logp = zz - (zz.max(1, keepdims=True) + np.log(np.exp(zz-zz.max(1,keepdims=True)).sum(1,keepdims=True)))
    pred = zz.argmax(1); c = zz.shape[1]
    cm = np.bincount(y*c+pred, minlength=c*c).reshape(c,c)
    support = cm.sum(1); guessed = cm.sum(0); tp = cm.diagonal()
    recall = np.divide(tp, support, out=np.zeros(c,dtype=float),where=support>0)
    precision = np.divide(tp,guessed,out=np.zeros(c,dtype=float),where=guessed>0)
    f1 = np.divide(2*tp,support+guessed,out=np.zeros(c,dtype=float),where=(support+guessed)>0)
    return {"ce":float(-logp[np.arange(len(y)),y].mean()),"accuracy":float((pred==y).mean()),
            "macro_recall":float(recall.mean()),"macro_f1":float(f1.mean()),
            "per_class_recall":recall.tolist(),"per_class_precision":precision.tolist(),
            "confusion":cm.tolist(),"n":len(y)}

def build_model(dims, seed, lr):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    layers = [keras.Input(shape=(dims[0],))]
    for i, n in enumerate(dims[1:]):
        layers.append(keras.layers.Dense(n, activation="relu" if i < len(dims)-2 else None,
            kernel_initializer=keras.initializers.GlorotUniform(seed=seed+100*i),
            bias_initializer="zeros", name=f"dense_{i}"))
    model = keras.Sequential(layers, name="keras2016_classifier")
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=lr, momentum=0.0, nesterov=False),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"], jit_compile=False)
    return model

def forward_parts(model, x):
    values = {"input":x.copy()}
    with torch.no_grad():
        a = torch.tensor(x)
        for i, layer in enumerate(model.layers):
            z = a @ layer.kernel.value + layer.bias.value
            values[f"z{i}"] = z.detach().cpu().numpy().copy()
            a = torch.relu(z) if i < len(model.layers)-1 else z
            values[f"a{i}"] = a.detach().cpu().numpy().copy()
    return values

class Capture(keras.callbacks.Callback):
    def __init__(self, path, train_x, train_y, batch_size):
        super().__init__(); self.path=Path(path);self.x=train_x;self.y=train_y
        self.batch_size=batch_size;self.global_step=0;self.trace=[];self.order=None
    def on_train_batch_begin(self, batch, logs=None):
        if self.global_step==0:
            ix=self.order[batch*self.batch_size:(batch+1)*self.batch_size]
            self.first={"indices":ix.copy(),"y":self.y[ix].copy(),**forward_parts(self.model,self.x[ix])}
    def on_train_batch_end(self,batch,logs=None):
        grads=[v.value.grad.detach().cpu().numpy().copy() for v in self.model.trainable_weights]
        norms=[float(np.linalg.norm(g.astype("float64"))) for g in grads]
        self.trace.append([self.global_step+1,float(np.sqrt(np.square(norms).sum())),*norms])
        if self.global_step==0:
            self.first.update({f"g{i}":g for i,g in enumerate(grads)})
            self.first.update({f"after_p{i}":a for i,a in enumerate(self.model.get_weights())})
            np.savez_compressed(self.path/"first-step.npz",**self.first)
        self.global_step+=1

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    f=np.load(ROOT/"sources/data/keras-mnist-2017/mnist.npz")
    tx,ty=f["x_train"],f["y_train"].astype("int64")
    rng=np.random.default_rng(20161028);tr=[];va=[]
    for label in range(10):
        rows=rng.permutation(np.flatnonzero(ty==label));tr.extend(rows[:600]);va.extend(rows[600:700])
    tr=np.asarray(tr,dtype="int64");va=np.asarray(va,dtype="int64")
    rng.shuffle(tr);rng.shuffle(va)
    np.savez_compressed(OUT/"mnist-data.npz",
        train_x=tx[tr].reshape(-1,784).astype("float32")/255,
        train_y=ty[tr],val_x=tx[va].reshape(-1,784).astype("float32")/255,val_y=ty[va],
        test_x=f["x_test"].reshape(-1,784).astype("float32")/255,test_y=f["y_test"].astype("int64"),
        train_source_indices=tr,val_source_indices=va)
    # The official Keras source shuffles all original sequences using RandomState(113),
    # shifts actual word IDs by 3, prepends 1, replaces indices >=1000 with 2,
    # then takes an 80/20 split. Here those operations use the saved official dataset.
    from keras.src.datasets.npz_utils import load_npz
    raw=load_npz(ROOT/"sources/data/keras-reuters-2016/reuters.npz")
    perm=np.arange(len(raw["x"]));np.random.RandomState(113).shuffle(perm)
    sequences=[];features=np.zeros((len(perm),1000),dtype="float32")
    for i,k in enumerate(perm):
        s=np.asarray([1]+[int(w)+3 for w in raw["x"][k]],dtype="int64")
        s[s>=1000]=2;features[i,np.unique(s)]=1;sequences.append(s)
    labels=np.asarray(raw["y"],dtype="int64")[perm];split=int(len(labels)*.8)
    rng=np.random.default_rng(20161028);tr=[];va=[]
    for label in range(46):
        rows=rng.permutation(np.flatnonzero(labels[:split]==label))
        nv=min(len(rows)-1,max(1,int(round(len(rows)*.2))))
        va.extend(rows[:nv]);tr.extend(rows[nv:])
    tr=np.asarray(tr,dtype="int64");va=np.asarray(va,dtype="int64");rng.shuffle(tr);rng.shuffle(va)
    np.savez_compressed(OUT/"reuters-data.npz",train_x=features[tr],train_y=labels[tr],
        val_x=features[va],val_y=labels[va],test_x=features[split:],test_y=labels[split:],
        train_official_indices=tr,val_official_indices=va,
        official_train_source_indices=perm[:split],official_test_source_indices=perm[split:])
    from keras.src.datasets import reuters
    word_index=json.loads((ROOT/"sources/data/keras-reuters-2016/reuters_word_index.json").read_text("utf-8"))
    save_json(OUT/"reuters-description.json",{"official_train":split,"official_test":len(labels)-split,
        "experiment_train":len(tr),"experiment_val":len(va),"classes":reuters.get_label_names(),
        "vocabulary":1000,"reserved_ids":{"0":"padding","1":"start","2":"out-of-vocabulary","3":"unused"},
        "word_index_shift":3,"label_counts_train":np.bincount(labels[tr],minlength=46).tolist(),
        "label_counts_val":np.bincount(labels[va],minlength=46).tolist(),
        "label_counts_test":np.bincount(labels[split:],minlength=46).tolist(),
        "first_official_sequence":sequences[0].tolist(),"first_official_label":int(labels[0]),
        "first_active_words":[w for w,k in word_index.items() if k+3 in set(sequences[0])][:30]})
    protocol={"lesson_id":"keras-mini-batch-2016","keras":keras.__version__,"torch":torch.__version__,
        "numpy":np.__version__,"python":platform.python_version(),"device":"cpu","torch_threads":1,
        "seeds":[17,31,59],"data_seed":20161028,
        "mnist":{"dims":[784,64,64,64,10],"train":6000,"val":1000,"test":10000,
                 "epochs":15,"batch_size":100,"lr":.05,
                 "orders":["sorted","fixed_random","reshuffle"],"optimizer":"SGD, no momentum"},
        "reuters":{"dims":[[1000,46],[1000,64,46]],"train":len(tr),"val":len(va),"test":len(labels)-split,
                   "epochs":20,"batch_size":128,"lr":.1,"orders":["reshuffle"],"optimizer":"SGD, no momentum"},
        "selection":"minimum fixed-weight validation CE at an epoch end; strict improvement, earliest tie",
        "fit_input":"explicit saved order each epoch, model.fit(...shuffle=False, epochs=1)",
        "mean_loss":"SparseCategoricalCrossentropy(from_logits=True), default sum_over_batch_size",
        "reuters_source":"https://storage.googleapis.com/tensorflow/tf-keras-datasets/reuters.npz"}
    save_json(OUT/"protocol.json",protocol)
    print(json.dumps({"stage":"data_ready","mnist":[6000,1000,10000],"reuters":[len(tr),len(va),len(labels)-split]}),flush=True)
    return protocol

def run_one(dataset, mode, seed, dims, epochs, batch_size, lr, dest=None):
    base=OUT if dest is None else Path(dest)
    path=base/f"{dataset}-{mode}-seed{seed}";path.mkdir(parents=True,exist_ok=True)
    data=np.load(OUT/f"{dataset}-data.npz")
    x=data["train_x"];y=data["train_y"];n=len(y)
    model=build_model(dims,seed,lr)
    np.savez_compressed(path/"initial.npz",**weights(model))
    rng=np.random.default_rng(seed+10000)
    fixed=rng.permutation(n)
    orders=[]
    for e in range(epochs):
        if mode=="sorted":order=np.argsort(y,kind="stable")
        elif mode=="fixed_random":order=fixed.copy()
        else:order=fixed.copy() if e==0 else rng.permutation(n)
        orders.append(order)
    np.savez_compressed(path/"orders.npz",orders=np.stack(orders))
    cb=Capture(path,x,y,batch_size)
    history=[];best=float("inf");best_epoch=None;start=time.perf_counter()
    for e,order in enumerate(orders):
        cb.order=order
        h=model.fit(x[order],y[order],batch_size=batch_size,epochs=1,shuffle=False,
                    callbacks=[cb],verbose=0)
        row={"epoch":e+1,"updates":cb.global_step,"online_loss":h.history["loss"][0],
             "online_accuracy":h.history["accuracy"][0],"elapsed":time.perf_counter()-start}
        for split in ["train","val"]:
            row[split]=scores(logits(model,data[f"{split}_x"]),data[f"{split}_y"])
        np.savez_compressed(path/f"epoch-{e+1:02d}.npz",**weights(model))
        if row["val"]["ce"]<best:
            best=row["val"]["ce"];best_epoch=e+1
            np.savez_compressed(path/"selected.npz",**weights(model))
        history.append(row)
        save_json(path/"history.json",history)
        if (e+1)%5==0:
            print(json.dumps({"run":path.name,"epoch":e+1,"train":row["train"]["accuracy"],
                              "val":row["val"]["accuracy"],"seconds":round(row["elapsed"],1)}),flush=True)
    np.savez_compressed(path/"step-gradient-norms.npz",trace=np.asarray(cb.trace))
    np.savez_compressed(path/"final.npz",**weights(model))
    result={"dataset":dataset,"mode":mode,"seed":seed,"dims":dims,"params":model.count_params(),
            "epochs":epochs,"batch_size":batch_size,"updates":cb.global_step,"lr":lr,
            "selected_epoch":best_epoch,"seconds":time.perf_counter()-start,"path":path.relative_to(ROOT).as_posix()}
    for stop in ["final","selected"]:
        if stop=="selected":set_weights_dict(model,np.load(path/"selected.npz"))
        result[stop]={}
        pred={}
        for split in ["train","val","test"]:
            z=logits(model,data[f"{split}_x"]);pred[f"{split}_logits"]=z
            result[stop][split]=scores(z,data[f"{split}_y"])
        np.savez_compressed(path/f"{stop}-predictions.npz",**pred)
    model.save(path/"selected.keras")
    save_json(path/"result.json",result)
    print(json.dumps({"stage":"run_complete","run":path.name,"updates":cb.global_step,
        "final_test":result["final"]["test"]["accuracy"],"selected_test":result["selected"]["test"]["accuracy"]}),flush=True)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--prepare",action="store_true");ap.add_argument("--main",action="store_true")
    a=ap.parse_args()
    if a.prepare:prepare()
    if a.main:
        p=json.loads((OUT/"protocol.json").read_text("utf-8"));results=[]
        for seed in p["seeds"]:
            for mode in p["mnist"]["orders"]:
                q=p["mnist"];results.append(run_one("mnist",mode,seed,q["dims"],q["epochs"],q["batch_size"],q["lr"]))
                save_json(OUT/"results.json",results)
        for seed in p["seeds"]:
            q=p["reuters"]
            for name,dims in zip(["linear","hidden64"],q["dims"]):
                results.append(run_one("reuters",name,seed,dims,q["epochs"],q["batch_size"],q["lr"]))
                save_json(OUT/"results.json",results)
        print(json.dumps({"stage":"all_complete","models":len(results),"updates":sum(r["updates"] for r in results)}),flush=True)
if __name__=="__main__":main()
