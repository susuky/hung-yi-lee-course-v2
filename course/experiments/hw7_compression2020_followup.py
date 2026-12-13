"""Matched-parameter Q4 and compact original-weight fine-tuning, 2020 HW7."""
from pathlib import Path
import argparse,json,time
import numpy as np
import torch
from torch import nn
import hw7_compression2020 as h
torch.set_num_threads(1)

class Q4Net(nn.Module):
    def __init__(self,kind):
        super().__init__()
        config={"ordinary":[8,16,32,37],"depthwise":[23,46,92,89],"group":[10,20,40,64]}
        self.bandwidth=config[kind];self.kind=kind;self.width_mult=1.0
        layers=[];cin=3
        for i,cout in enumerate(self.bandwidth):
            if i==0 or kind=="ordinary":
                op=nn.Conv2d(cin,cout,3,padding=1)
            elif kind=="depthwise":
                op=nn.Sequential(nn.Conv2d(cin,cin,3,padding=1,groups=cin),nn.Conv2d(cin,cout,1))
            else:
                op=nn.Conv2d(cin,cout,3,padding=1,groups=2)
            layers.append(nn.Sequential(op,nn.BatchNorm2d(cout),nn.ReLU6(),nn.MaxPool2d(2)))
            cin=cout
        self.features=nn.Sequential(*layers)
        self.pool=nn.AdaptiveAvgPool2d((1,1))
        self.classifier=nn.Linear(cin,11)
    def forward(self,x):return self.classifier(self.pool(self.features(x)).flatten(1))

def prepare():
    protocol,tx,vx,z=h.data()
    teacher=h.original_model()
    logits=h.predict(teacher,tx)
    np.savez_compressed(h.OUT/"teacher-training-logits.npz",logits=logits,y=z["train_y"])
    costs={kind:h.cost(Q4Net(kind)) for kind in ("ordinary","depthwise","group")}
    spec={"q4":{"models":costs,"epochs":4,"updates_per_model":72,"seeds":[17,29,43],"initialization":"PyTorch default Conv2d/Linear initialization, torch.manual_seed(seed); fresh model for each architecture","block":"ordinary stem; three chosen convolution operators; each complete operator followed by BN, ReLU6, MaxPool2d; final GAP and 11-way linear; DW has no activation between DW and PW","group_count":2},"compact":{"width":.1,"parameters":17412,"initialization":"same physically pruned original student for CE and KD","epochs":4,"updates_per_model":72,"teacher":"the supplied 256779-parameter original student, used as the teacher for a new narrower student","original_report_Q2_teachers":"The two 11182155-parameter ResNet18 files are unavailable; their 80.09/88.41 values remain labeled source reports."},"pairing":"Each seed uses exactly the same four permutations for all five fits; 550 center-cropped training images, 220 dev, 550 held-out; batch32; AdamW .001.","orders_seed_offset":6000}
    (h.OUT/"followup-protocol.json").write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"teacher":h.metrics(logits,z["train_y"]),"q4_parameters":{k:v["parameters"] for k,v in costs.items()},"q4_mac":{k:v["mac"] for k,v in costs.items()}}),flush=True)

def run(seed):
    results=[];start=time.perf_counter()
    teacher=np.load(h.OUT/"teacher-training-logits.npz")["logits"]
    rng=np.random.default_rng(seed+6000)
    orders=np.stack([rng.permutation(550) for _ in range(4)])
    for route in ("compact-ce","compact-kd","q4-ordinary","q4-depthwise","q4-group"):
        torch.manual_seed(seed)
        if route.startswith("compact"):
            model,indices=h.prune(h.original_model(),.1)
            teacher_target=teacher if route=="compact-kd" else None
        else:
            model=Q4Net(route[3:]);indices={};teacher_target=None
        folder=h.OUT/"followup"/f"{route}-seed-{seed}"
        folder.mkdir(parents=True,exist_ok=True)
        if indices:np.savez(folder/"indices.npz",**indices)
        result=h.fit(model,folder,seed,4,orders,teacher_logits=teacher_target)
        result.update({"route":route,"group_count":2 if route=="q4-group" else None})
        (folder/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
        results.append(result)
        (h.OUT/f"followup-results-seed{seed}.json").write_text(json.dumps({"runs":results,"updates":sum(x["updates"] for x in results),"seconds":time.perf_counter()-start},ensure_ascii=False,indent=2),encoding="utf-8")
        print(json.dumps({"route":route,"seed":seed,"parameters":result["cost"]["parameters"],"selected_epoch":result["selected_epoch"],"dev_accuracy":max(x["accuracy"] for x in result["history"]),"heldout":result["selected_heldout"],"seconds":result["seconds"]}),flush=True)
    return results
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prepare",action="store_true");p.add_argument("--seed",type=int)
    a=p.parse_args()
    if a.prepare:prepare()
    elif a.seed is not None:run(a.seed)
