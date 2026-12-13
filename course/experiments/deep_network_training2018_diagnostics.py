"""Fixed-weight diagnostics for ForDeep; no optimizer steps."""
from pathlib import Path
import json, copy, math
import numpy as np
import torch
from torch.nn import functional as F
from deep_network_training2018 import OUT, DeepNetwork, load_data, restore, state, evaluate, metrics_from_logits, save_json
torch.set_num_threads(1)

@torch.no_grad()
def batch_mode(model,x,y,order,batch=64):
    model.train()
    pred=np.empty((len(x),10),np.float32)
    for start in range(0,len(x),batch):
        ids=order[start:start+batch].astype(np.int64)
        pred[ids]=model(x[ids]).numpy()
    return metrics_from_logits(pred,y.numpy()),pred

@torch.no_grad()
def population_calibrate(model,x):
    """Set each BN buffer from all training examples, preceding BN already calibrated."""
    model.eval();records=[];arrays={}
    def normalize(j,z):
        norm=model.norms[j]
        mean=z.double().mean(0);var=z.double().var(0,unbiased=False)
        arrays[f"z_{j:02}_mean"]=mean.numpy()
        arrays[f"z_{j:02}_variance"]=var.numpy()
        arrays[f"old_mean_{j:02}"]=norm.running_mean.numpy().copy()
        arrays[f"old_variance_{j:02}"]=norm.running_var.numpy().copy()
        records.append({"layer":j,"mean_rms_difference":float((mean-norm.running_mean).square().mean().sqrt()),
          "variance_ratio_median":float(torch.median(var/norm.running_var.double())),
          "running_variance_mean":float(norm.running_var.mean()),"population_variance_mean":float(var.mean())})
        norm.running_mean.copy_(mean.float());norm.running_var.copy_(var.float())
        return norm(z)
    if model.route=="relu_bn":
        a=x
        for j,layer in enumerate(model.layers):
            a=F.relu(normalize(j,layer(a)))
    else:
        a=F.relu(normalize(0,model.layers[0](x)))
        for j in range(1,model.depth,2):
            old=a
            a=F.relu(normalize(j,model.layers[j](a)))
            a=F.relu(old+normalize(j+1,model.layers[j+1](a)))
    arrays["calibration_train_logits"]=model.output(a).numpy()
    return records,arrays

def main():
    data,probe=load_data(OUT);runs=json.loads((OUT/"results.json").read_text())["runs"]
    dest=OUT/"fixed-weight-diagnostics";dest.mkdir(exist_ok=True)
    rows=[]
    for run in runs:
        route,seed=run["route"],run["seed"]
        model=DeepNetwork(route,seed)
        values=np.load(Path(run["folder"])/"selected.npz");restore(model,values)
        order=np.load(OUT/f"orders-s{seed}.npz")["orders"][-1]
        met,z=batch_mode(model,*data["train"],order)
        row={"route":route,"seed":seed,"selected_epoch":run["selected_epoch"],
          "original_eval_train":run["selected"]["train"],"fixed_weight_train_mode":met}
        arrays={"train_mode_logits":z,"order":order}
        restore(model,values)
        if len(model.norms):
            records,extra=population_calibrate(model,data["train"][0]);arrays.update(extra)
            row["layer_calibration"]=records;row["population_calibrated"]={}
            for split,(x,y) in data.items():
                mm,zz=evaluate(model,x,y,keep=True)
                row["population_calibrated"][split]=mm;arrays[f"calibrated_{split}_logits"]=zz
            np.savez_compressed(dest/f"{route}-s{seed}-calibrated.npz",**state(model))
        np.savez_compressed(dest/f"{route}-s{seed}.npz",**arrays)
        rows.append(row)
        print(json.dumps({"route":route,"seed":seed,"eval_train":run["selected"]["train"]["accuracy"],
            "train_mode":met["accuracy"],"calibrated":row.get("population_calibrated",{}).get("test",{})}),flush=True)
    save_json(dest/"results.json",{"method":"fixed selected weights, full-training shuffled train mode; BN recalibrated sequentially from all 6000 training examples using population variance; no optimizer or test fitting",
        "runs":rows,"training_updates":0})
if __name__=="__main__":main()
