"""Follow-up experiments using already saved compression-2019 base models."""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch
from network_compression2019 import (ROOT,OUT,SmallCNN,load_data,make_orders,run_model,
                                     assign,flat,predict,layout,measure,write_json,EPOCHS)

def named(vector, layout_spec):
    return {r["name"].removeprefix("p."):np.asarray(vector[r["start"]:r["end"]]).reshape(r["shape"])
            for r in layout_spec}

def pack(model, values):
    return np.concatenate([np.asarray(values[n.removeprefix("p.")],np.float32).reshape(-1)
                           for n,_ in model.named_parameters()])

def channel_prune(teacher,seed,data,source,info):
    p=named(source["selected"],info["layout"])
    keeps=[np.sort(np.argsort(-np.abs(p["w"+str(i)]).sum((1,2,3)),kind="stable")[:p["w"+str(i)].shape[0]//2])
           for i in [1,2,3]]
    i,j,k=keeps
    values={"w1":p["w1"][i],"b1":p["b1"][i],
            "w2":p["w2"][j][:,i],"b2":p["b2"][j],
            "w3":p["w3"][k][:,j],"b3":p["b3"][k],
            "wf":p["wf"].reshape(10,64,3,3)[:,k].reshape(10,-1),"bf":p["bf"]}
    small=SmallCNN("standard",8,seed)
    initial=pack(small,values)
    assign(small,initial)
    masks=[torch.from_numpy(np.isin(np.arange(p["w"+str(s)].shape[0]),a).astype(np.float32))
           for s,a in zip([1,2,3],keeps)]
    comparison={}
    arrays={"keep1":i,"keep2":j,"keep3":k,"physical_initial":initial,
            "teacher_selected":source["selected"]}
    with torch.no_grad():
        for split in ["train","val","test"]:
            x=data[split+"_x"]
            z= np.concatenate([teacher(x[q:q+256],channel_keep=masks).cpu().numpy()
                               for q in range(0,len(x),256)])
            compact=predict(small,x)
            arrays["masked_"+split+"_logits"]=z
            arrays["compact_"+split+"_logits"]=compact
            comparison[split]={"max_logit_difference":float(np.max(np.abs(z-compact))),
                               "labels_equal":bool(np.array_equal(z.argmax(1),compact.argmax(1))),
                               "metrics":measure(compact,data[split+"_y"].numpy())}
    return small,initial,arrays,comparison

def run(seed):
    folder=OUT/"followups";folder.mkdir(exist_ok=True)
    data=load_data()
    orders=make_orders(seed,len(data["train_x"]))
    name=f"standard-c16-s{seed}"
    source=np.load(OUT/(name+".npz"))
    info=json.loads((OUT/(name+".json")).read_text(encoding="utf-8"))
    teacher=SmallCNN("standard",16,seed);assign(teacher,source["selected"])
    metadata={"seed":seed,"teacher":name,"teacher_selected_epoch":info["selected_epoch"],
              "selection":"teacher uses validation-selected checkpoint; follow-ups use their own minimum validation CE",
              "budget":"each follow-up gets 16 additional epochs; the pretrained teacher's 16 epochs are reported separately",
              "runs":[]}
    small,initial,arrays,comparison=channel_prune(teacher,seed,data,source,info)
    np.savez_compressed(folder/f"channel-pruning-s{seed}.npz",**arrays)
    metadata["channel_pruning"]={"ranking":"per-layer output-filter L1 norm on the saved selected teacher, before any channel removal; stable descending rank; retain half and restore index order",
                                "immediate_comparison":comparison,
                                "matching_scratch_baseline":f"standard-c8-s{seed}"}
    r=run_model(small,f"structured-half-s{seed}",seed,data,orders,folder=folder,initial=initial,
                extra={"parent":name,"operation":"physically remove half the output channels at each convolution and the corresponding next-layer inputs/classifier columns",
                       "comparison":f"standard-c8-s{seed}","initial_checkpoint":"teacher selected"})
    metadata["runs"].append(r);write_json(folder/f"seed{seed}.json",metadata)

    spec=info["layout"];vector=source["selected"]
    eligible=np.concatenate([np.arange(row["start"],row["end"]) for row in spec if len(row["shape"])>1])
    retain=math.ceil(.2*len(eligible))
    kept=eligible[np.argsort(-np.abs(vector[eligible]),kind="stable")[:retain]]
    mask=np.ones(len(vector),np.float32);mask[eligible]=0;mask[kept]=1
    new=SmallCNN("standard",16,seed+100000)
    choices=[("inherited",source["selected"],orders),
             ("reset-original",source["initial"],orders),
             ("reset-random",flat(new),orders),
             ("reset-original-new-order",source["initial"],make_orders(seed+50000,len(data["train_x"])))]
    arrays={"mask":mask,"eligible":eligible,"kept":kept,
            "teacher_selected":source["selected"],"original_initial":source["initial"],
            "new_random_initial":flat(new)}
    np.savez_compressed(folder/f"unstructured-mask-s{seed}.npz",**arrays)
    metadata["unstructured"]={"eligible_weights":len(eligible),"kept_weights":retain,
                             "retained_biases":len(vector)-len(eligible),
                             "active_parameter_slots":int(mask.sum()),
                             "mask_rule":"one global magnitude threshold on convolution/linear weights; all biases retained",
                             "iteration":"one-shot mask, fixed throughout retraining",
                             "random_reset_seed":seed+100000,"different_order_rng_seed":seed+60000}
    for label,initial,tape in choices:
        r=run_model(SmallCNN("standard",16,seed),f"unstructured-{label}-s{seed}",
                    seed,data,tape,folder=folder,initial=initial,mask=mask,
                    extra={"parent":name,"condition":label,"mask_file":f"unstructured-mask-s{seed}.npz",
                           "active_parameter_slots":int(mask.sum()),
                           "implementation":"dense float32 tensors with zeros; no sparse inference kernel",
                           "lottery_ticket_relation":"one-shot controlled comparison, rather than the paper's iterative magnitude pruning procedure"})
        metadata["runs"].append(r);write_json(folder/f"seed{seed}.json",metadata)
    teacher_logits=source["selected_train_logits"].copy()
    for temperature in [1.,4.]:
        r=run_model(SmallCNN("depthwise",4,seed),f"distill-T{int(temperature)}-s{seed}",
                    seed,data,orders,folder=folder,teacher_logits=teacher_logits,
                    temperature=temperature,hard_weight=.5,
                    extra={"parent":name,"hard_baseline":f"depthwise-c4-s{seed}",
                           "objective":"0.5*mean hard CE + 0.5*T^2*mean teacher-soft-target CE",
                           "teacher_fixed":True,"student_initialization":"same seed and shape as the hard-label baseline",
                           "batch_order":"same tape as the hard-label baseline"})
        metadata["runs"].append(r);write_json(folder/f"seed{seed}.json",metadata)
    print(json.dumps({"FOLLOWUPS_COMPLETE":seed,"runs":len(metadata["runs"]),
                      "updates":sum(r["updates"] for r in metadata["runs"])}),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True)
    run(p.parse_args().seed)
