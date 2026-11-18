"""Q1: teacher-weight transfer versus a freshly initialized distilled student."""
import json,time
import numpy as np
import torch
import hw7_compression2020 as h
def run():
    teacher=np.load(h.OUT/"teacher-training-logits.npz")["logits"]
    results=[]
    for seed in [17,29,43]:
        torch.manual_seed(seed)
        model=h.StudentNet(width_mult=.1)
        rng=np.random.default_rng(seed+6000)
        orders=np.stack([rng.permutation(550) for _ in range(4)])
        folder=h.OUT/"q1-fresh-kd"/f"seed-{seed}"
        result=h.fit(model,folder,seed,4,orders,teacher_logits=teacher)
        result.update({"route":"fresh-kd","initialization":"fresh PyTorch default initialization; no transferred teacher weights","teacher":"the supplied original 256779-parameter StudentNet","comparison":"same 17412-parameter architecture as compact-ce and compact-kd; same four epoch orders"})
        (folder/"result.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        results.append(result)
        (h.OUT/"q1-fresh-kd-results.json").write_text(json.dumps({"runs":results,"updates":sum(r["updates"] for r in results)},indent=2),encoding="utf-8")
        print(json.dumps({"seed":seed,"selected_epoch":result["selected_epoch"],"heldout":result["selected_heldout"],"seconds":result["seconds"]}),flush=True)
if __name__=="__main__":run()
