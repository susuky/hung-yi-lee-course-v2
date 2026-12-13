"""Frozen-backbone early-exit heads for the compression lesson."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from network_compression2019 import (ROOT,OUT,SmallCNN,load_data,make_orders,assign,flat,
                                     predict,measure,write_json,BATCH,EPOCHS)

@torch.no_grad()
def features(model,x):
    a=[];b=[];z=[]
    for start in range(0,len(x),256):
        logit,t=model(x[start:start+256],trace=True)
        a.append(F.adaptive_avg_pool2d(t["h1"],(3,3)).flatten(1).cpu().numpy())
        b.append(F.adaptive_avg_pool2d(t["h2"],(3,3)).flatten(1).cpu().numpy())
        z.append(logit.cpu().numpy())
    return np.concatenate(a),np.concatenate(b),np.concatenate(z)

class ExitHeads(nn.Module):
    def __init__(self,seed):
        super().__init__()
        rng=np.random.default_rng(seed+300000)
        self.w1=nn.Parameter(torch.from_numpy(rng.normal(0,1/np.sqrt(144),(10,144)).astype(np.float32)))
        self.b1=nn.Parameter(torch.zeros(10))
        self.w2=nn.Parameter(torch.from_numpy(rng.normal(0,1/np.sqrt(288),(10,288)).astype(np.float32)))
        self.b2=nn.Parameter(torch.zeros(10))
    def forward(self,a,b):return F.linear(a,self.w1,self.b1),F.linear(b,self.w2,self.b2)

def probs(z):
    v=z.astype(np.float64);v-=v.max(1,keepdims=True)
    e=np.exp(v);return e/e.sum(1,keepdims=True)

def route(z1,z2,z3,y,threshold):
    confidence1=probs(z1).max(1);confidence2=probs(z2).max(1)
    exit_id=np.where(confidence1>=threshold,0,np.where(confidence2>=threshold,1,2))
    out=np.stack([z1,z2,z3],axis=1)[np.arange(len(y)),exit_id]
    # standard c16 layer costs plus every preceding exit head that was evaluated.
    stage=[28*28*9*16,14*14*18*16*16,7*7*72*16*16]
    head=[144*10,288*10,576*10]
    cost=np.array([stage[0]+head[0],sum(stage[:2])+sum(head[:2]),sum(stage)+sum(head)])
    return {**measure(out,y),"threshold":float(threshold),
            "exit_counts":np.bincount(exit_id,minlength=3).tolist(),
            "mean_conv_linear_macs":float(cost[exit_id].mean()),
            "exit_macs":cost.tolist()},exit_id,out

def run(seed):
    folder=OUT/"early-exit";folder.mkdir(exist_ok=True)
    data=load_data()
    saved=np.load(OUT/f"standard-c16-s{seed}.npz")
    backbone=SmallCNN("standard",16,seed);assign(backbone,saved["selected"])
    array={"backbone_selected":saved["selected"]}
    for split in ["train","val","test"]:
        a,b,z=features(backbone,data[split+"_x"])
        array[split+"_feature1"]=a;array[split+"_feature2"]=b;array[split+"_final_logits"]=z
    heads=ExitHeads(seed)
    optim=torch.optim.Adam(heads.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,
                           weight_decay=0,foreach=False,fused=False)
    orders=make_orders(seed,len(data["train_x"]))
    x1=torch.from_numpy(array["train_feature1"]);x2=torch.from_numpy(array["train_feature2"]);y=data["train_y"]
    initial=flat(heads);checkpoints=[initial];losses=[];history=[]
    audit={k:[] for k in ["step","indices","before","after","gradient","m_before","v_before","m_after","v_after"]}
    start=time.perf_counter()
    for epoch in range(EPOCHS+1):
        with torch.no_grad():
            val=heads(torch.from_numpy(array["val_feature1"]),torch.from_numpy(array["val_feature2"]))
        met=[measure(z.numpy(),data["val_y"].numpy()) for z in val]
        history.append({"epoch":epoch,"head1":met[0],"head2":met[1],"sum_val_ce":met[0]["ce"]+met[1]["ce"]})
        if epoch==EPOCHS:break
        for begin in range(0,len(y),BATCH):
            ids=orders[epoch,begin:begin+BATCH]
            if begin==0:
                for k,v in [("step",len(losses)),("indices",ids),("before",flat(heads)),
                            ("m_before",flat(heads,"exp_avg",optim)),("v_before",flat(heads,"exp_avg_sq",optim))]:audit[k].append(v)
            optim.zero_grad(set_to_none=True)
            a,b=heads(x1[ids],x2[ids])
            ce1=F.cross_entropy(a,y[ids]);ce2=F.cross_entropy(b,y[ids]);loss=ce1+ce2
            loss.backward()
            losses.append([float(ce1.detach()),float(ce2.detach())])
            if begin==0:audit["gradient"].append(flat(heads,"gradient"))
            optim.step()
            if begin==0:
                for k,v in [("after",flat(heads)),("m_after",flat(heads,"exp_avg",optim)),("v_after",flat(heads,"exp_avg_sq",optim))]:audit[k].append(v)
        checkpoints.append(flat(heads))
    selected=min(range(len(history)),key=lambda i:history[i]["sum_val_ce"])
    array.update({"initial":initial,"epoch_weights":np.stack(checkpoints),"selected":checkpoints[selected],
                  "final":checkpoints[-1],"orders":orders,"step_losses":np.array(losses),
                  "final_adam_m":flat(heads,"exp_avg",optim),"final_adam_v":flat(heads,"exp_avg_sq",optim)})
    array.update({"audit_"+k:np.stack(v) for k,v in audit.items()})
    assign(heads,checkpoints[selected])
    for split in ["train","val","test"]:
        with torch.no_grad(): z1,z2=heads(torch.from_numpy(array[split+"_feature1"]),torch.from_numpy(array[split+"_feature2"]))
        array[split+"_head1_logits"]=z1.numpy();array[split+"_head2_logits"]=z2.numpy()
    thresholds=[0.,.5,.6,.7,.75,.8,.85,.9,.92,.94,.95,.96,.97,.98,.99,.995,1.1]
    curves={}
    for split in ["val","test"]:
        zz=[array[split+"_"+k] for k in ["head1_logits","head2_logits","final_logits"]]
        curves[split]=[route(*zz,data[split+"_y"].numpy(),t)[0] for t in thresholds]
    final_val=measure(array["val_final_logits"],data["val_y"].numpy())["accuracy"]
    eligible=[i for i,r in enumerate(curves["val"]) if r["accuracy"]>=final_val-.005]
    selected_threshold=min(eligible,key=lambda i:(curves["val"][i]["mean_conv_linear_macs"],-curves["val"][i]["accuracy"],i))
    t=thresholds[selected_threshold]
    for split in ["val","test"]:
        _,ids,z=route(*[array[split+"_"+k] for k in ["head1_logits","head2_logits","final_logits"]],data[split+"_y"].numpy(),t)
        array[split+"_routed_exit"]=ids;array[split+"_routed_logits"]=z
    # Feed all samples through the last original classifier: frozen backbone has no change.
    metadata={"seed":seed,"backbone":f"standard-c16-s{seed} selected","frozen_backbone":True,
              "head_features":"adaptive average pool h1/h2 to 3x3, then flatten (144,288)",
              "head_parameter_count":len(initial),"head_layout":[{"name":n,"shape":list(p.shape),"count":p.numel()} for n,p in heads.named_parameters()],"epochs":EPOCHS,"updates":len(losses),
              "optimizer":"Adam lr .001, betas .9/.999, eps1e-8; independent heads trained by CE1+CE2",
              "checkpoint_selection":"minimum sum of the two head validation CEs among epochs0..16",
              "selected_epoch":selected,"history":history,"thresholds":thresholds,"curves":curves,
              "routing_rule":"head1 max probability >= threshold exits; otherwise head2; otherwise original final classifier",
              "threshold_selection":"minimum mean validation MAC among thresholds within 0.005 absolute accuracy of original final validation accuracy; then higher accuracy, then first threshold",
              "selected_threshold_index":selected_threshold,"selected_threshold":t,
              "selected_val":curves["val"][selected_threshold],"selected_test":curves["test"][selected_threshold],
              "original_final_metrics":{s:measure(array[s+"_final_logits"],data[s+"_y"].numpy()) for s in ["val","test"]},
              "cost_scope":"exact convolution/linear MACs including preceding early heads; pooling, ReLU, routing, memory and Python runtime excluded",
              "elapsed_seconds":time.perf_counter()-start}
    np.savez_compressed(folder/f"heads-s{seed}.npz",**array)
    write_json(folder/f"heads-s{seed}.json",metadata)
    print(json.dumps({"EARLY_EXIT_COMPLETE":seed,"updates":len(losses),"threshold":t,
                      "test":metadata["selected_test"]}),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);run(p.parse_args().seed)
