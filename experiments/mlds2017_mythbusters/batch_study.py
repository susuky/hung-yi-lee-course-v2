"""2017 MLDS Mythbusters: paired batch-size experiments with two budgets."""
from pathlib import Path
import argparse, copy, itertools, json, math, time
import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parent
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
SEEDS=[2017,2018,2019]
BATCHES=[1,32,128]
EXAMPLE_BUDGET=18432
UPDATE_BUDGET=576
LEARNING_RATE=0.05
SOURCE_URL="https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"

def prepare_data(source):
    source=Path(source)
    original=np.load(source)
    rng=np.random.default_rng(2718)
    train=[];valid=[];test=[]
    for label in range(10):
        ids=np.flatnonzero(original["y_train"]==label)
        rng.shuffle(ids)
        train.extend(ids[:600]);valid.extend(ids[600:700])
        ids=np.flatnonzero(original["y_test"]==label)
        rng.shuffle(ids);test.extend(ids[:200])
    arrays={}
    for name,ids,original_split in [("train",train,"train"),("valid",valid,"train"),("test",test,"test")]:
        ids=np.array(ids,dtype=np.int64);rng.shuffle(ids)
        arrays["x_"+name]=original["x_"+original_split][ids]
        arrays["y_"+name]=original["y_"+original_split][ids]
        arrays["index_"+name]=ids
    (ROOT/"data").mkdir(exist_ok=True)
    np.savez_compressed(ROOT/"data/mnist-subset.npz",**arrays)
    provenance={"source_url":SOURCE_URL,"original_train":60000,"original_test":10000,
        "split_seed":2718,"train":6000,"valid":1000,"test":2000,
        "per_class":{"train":600,"valid":100,"test":200},
        "indices":"index_train/index_valid are original train rows; index_test is original test row.",
        "preprocessing":"uint8 / 255.0; flatten 28 x 28 to 784; no augmentation",
        "purpose":"New teaching experiment for the 2017 question, executed 2026-11-21."}
    (ROOT/"data/source.json").write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding="utf-8")
    return provenance

def load_data():
    d=np.load(ROOT/"data/mnist-subset.npz")
    return {name:(torch.from_numpy(d["x_"+name].reshape(-1,784).astype(np.float32)/255),
                  torch.from_numpy(d["y_"+name].astype(np.int64)))
            for name in ["train","valid","test"]}

def model():
    return nn.Sequential(nn.Linear(784,64),nn.ReLU(),nn.Linear(64,10))

def evaluate(net,pair):
    net.eval()
    total=0.;correct=0
    with torch.inference_mode():
        x,y=pair
        for begin in range(0,len(y),512):
            logits=net(x[begin:begin+512])
            total+=nn.functional.cross_entropy(logits,y[begin:begin+512],reduction="sum").item()
            correct+=(logits.argmax(1)==y[begin:begin+512]).sum().item()
    return {"loss":total/len(y),"accuracy":correct/len(y),"correct":correct,"count":len(y)}

def make_stream(n,count,seed):
    rng=np.random.default_rng(seed+10000)
    return np.concatenate([rng.permutation(n) for _ in range(math.ceil(count/n))])[:count]

def train_trajectory(seed,batch_size,data,example_budget=EXAMPLE_BUDGET,update_budget=UPDATE_BUDGET,save=True):
    torch.manual_seed(seed)
    net=model()
    optimizer=torch.optim.SGD(net.parameters(),lr=LEARNING_RATE)
    targets={"fixed_examples":example_budget//batch_size,"fixed_updates":update_budget}
    assert example_budget%batch_size==0
    max_steps=max(targets.values())
    sequence=make_stream(len(data["train"][1]),max_steps*batch_size,seed)
    observe=set(np.geomspace(1,max_steps,25).astype(int).tolist())|set(targets.values())|{0}
    elapsed=0.;trace=[];results=[]
    def record(step):
        row={"seed":seed,"batch_size":batch_size,"updates":step,"examples":step*batch_size,
             "training_seconds":elapsed,"train":evaluate(net,data["train"]),"valid":evaluate(net,data["valid"])}
        trace.append(row)
        for protocol,stop in targets.items():
            if step==stop:
                out=copy.deepcopy(row);out["protocol"]=protocol;out["test"]=evaluate(net,data["test"])
                out["checkpoint"]=f"outputs/seed-{seed}-batch-{batch_size}-step-{step}.pt" if save else None
                if save:
                    torch.save({"model_state":net.state_dict(),"seed":seed,"batch_size":batch_size,
                                "updates":step,"examples":step*batch_size,"learning_rate":LEARNING_RATE},
                               ROOT/out["checkpoint"])
                results.append(out)
        net.train()
    record(0)
    x,y=data["train"]
    for step in range(1,max_steps+1):
        started=time.perf_counter()
        ids=torch.from_numpy(sequence[(step-1)*batch_size:step*batch_size])
        optimizer.zero_grad(set_to_none=True)
        loss=nn.functional.cross_entropy(net(x[ids]),y[ids])
        loss.backward();optimizer.step()
        elapsed+=time.perf_counter()-started
        if step in observe:record(step)
    return results,trace

def gradient_examples():
    gradients=np.array([-2.,-8.,-18.,-32.])
    mean=float(gradients.mean());variance=float(gradients.var())
    rows=[]
    for b in [1,2,4]:
        with_replacement=np.array([gradients[list(ids)].mean() for ids in itertools.product(range(4),repeat=b)])
        without_replacement=np.array([gradients[list(ids)].mean() for ids in itertools.combinations(range(4),b)])
        rows.append({"batch_size":b,"with_replacement_variance":float(with_replacement.var()),
                     "with_replacement_formula":variance/b,"without_replacement_variance":float(without_replacement.var()),
                     "without_replacement_formula":variance/b*(4-b)/3})
    p=np.array([.75,.25]);q=np.array([.5,.5])
    return {"individual_gradients":gradients.tolist(),"full_mean":mean,"population_variance":variance,
        "rows":rows,"kl":{"p":p.tolist(),"q":q.tolist(),"p_to_q":float(np.sum(p*np.log(p/q))),
                         "q_to_p":float(np.sum(q*np.log(q/p)))}}

def aggregate(results):
    summary=[]
    for protocol in ["fixed_examples","fixed_updates"]:
        for b in BATCHES:
            rows=[r for r in results if r["protocol"]==protocol and r["batch_size"]==b]
            a=np.array([r["test"]["accuracy"] for r in rows])
            v=np.array([r["valid"]["accuracy"] for r in rows])
            summary.append({"protocol":protocol,"batch_size":b,"n":len(rows),
                "test_accuracy_mean":float(a.mean()),"test_accuracy_sd":float(a.std(ddof=1)) if len(a)>1 else 0.,
                "validation_accuracy_mean":float(v.mean()),
                "training_seconds_mean":float(np.mean([r["training_seconds"] for r in rows])),
                "updates":rows[0]["updates"],"examples":rows[0]["examples"]})
    return summary

def run_full():
    (ROOT/"outputs").mkdir(exist_ok=True)
    data=load_data();results=[];traces=[]
    start=time.perf_counter()
    for seed in SEEDS:
        for batch in BATCHES:
            rows,trace=train_trajectory(seed,batch,data)
            results.extend(rows);traces.extend(trace)
            print(json.dumps({"seed":seed,"batch":batch,
                "snapshots":[{"protocol":r["protocol"],"test_accuracy":r["test"]["accuracy"],
                              "train_loss":r["train"]["loss"],"seconds":r["training_seconds"]} for r in rows]}),flush=True)
    out={"experiment":"paired batch-size comparison","date":"2026-11-21",
        "torch":torch.__version__,"threads":2,"seeds":SEEDS,"batches":BATCHES,
        "network":"784 -> 64 ReLU -> 10 logits","parameters":sum(p.numel() for p in model().parameters()),
        "optimizer":{"name":"SGD","learning_rate":LEARNING_RATE,"momentum":0,"weight_decay":0,
                     "loss":"mean cross entropy","schedule":"constant"},
        "budgets":{"fixed_examples":EXAMPLE_BUDGET,"fixed_updates":UPDATE_BUDGET},
        "paired_controls":"Each seed has identical initial weights and identical shuffled sample stream across batches.",
        "selection":"All 18 predefined snapshots reported; no tuning, early stopping, best-seed or checkpoint selection.",
        "timing":"CPU training calls only, evaluation excluded; other workspace jobs can affect elapsed time.",
        "wall_seconds":time.perf_counter()-start,"results":results,"aggregate":aggregate(results),
        "gradient_examples":gradient_examples()}
    (ROOT/"outputs/results.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    (ROOT/"outputs/traces.json").write_text(json.dumps(traces,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"completed":len(results),"parameters":out["parameters"],"wall_seconds":out["wall_seconds"],
                      "aggregate":out["aggregate"]}),flush=True)
    return out

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare-data")
    parser.add_argument("--full",action="store_true")
    args=parser.parse_args()
    if args.prepare_data:print(json.dumps(prepare_data(args.prepare_data),ensure_ascii=False))
    if args.full:run_full()
