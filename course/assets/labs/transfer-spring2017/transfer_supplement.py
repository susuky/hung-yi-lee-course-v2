"""Small, editable examples for the 2017 Transfer Learning recording.
The modular regression example illustrates the supervised PathNet mechanism.
The published tasks use classification/Atari; this example uses half squared error.
"""
from pathlib import Path
from copy import deepcopy
import json
import numpy as np

def forward(weights, path, x, head=1.0):
    h=float(x); cache=[]
    for layer, selected in zip(weights,path):
        pre=np.array(layer,dtype=float)*h
        out=np.maximum(pre,0.0)
        next_h=float(sum(out[j] for j in selected))
        cache.append({"input":h,"pre":pre.tolist(),"outputs":out.tolist(),
                      "selected":list(selected),"sum":next_h})
        h=next_h
    return float(head*h), cache

def modular_step(weights, path, frozen, x, y, head=1.0, eta=0.1):
    w=np.array(weights,dtype=float)
    pred,cache=forward(w,path,x,head)
    error=pred-y
    raw=np.zeros_like(w); grad_h=error*head
    for ell in range(len(path)-1,-1,-1):
        prev=cache[ell]["input"]; pre=cache[ell]["pre"]
        active=path[ell]
        for j in active:
            raw[ell,j]=grad_h*float(pre[j]>0)*prev
        grad_h=grad_h*sum(w[ell,j]*float(pre[j]>0) for j in active)
    head_grad=error*cache[-1]["sum"]
    applied=raw.copy()
    applied[np.array(frozen,dtype=bool)]=0.0
    new_w=w-eta*applied
    new_head=head-eta*head_grad
    after,after_cache=forward(new_w,path,x,new_head)
    return {"x":x,"target":y,"eta":eta,"head_before":head,"before":pred,
            "loss_before":0.5*error**2,"cache_before":cache,
            "raw_weight_gradient":raw.tolist(),"applied_weight_gradient":applied.tolist(),
            "head_gradient":head_grad,"weights_after":new_w.tolist(),"head_after":new_head,
            "after":after,"loss_after":0.5*(after-y)**2,"cache_after":after_cache}

def path_example():
    initial=np.array([[.2,.3,.4],[.4,.5,.6]],float)
    learned=np.array([[.5,.8,-.4],[1.2,.7,-.6]],float)
    frozen=np.array([[True,False,False],[True,False,False]])
    at_transfer=np.where(frozen,learned,initial)
    old_path=[[0],[0]]; new_path=[[0,1],[1]]
    step=modular_step(at_transfer,new_path,frozen,2.,2.,1.,.1)
    old_before,old_cache=forward(at_transfer,old_path,2.,1.)
    old_after,_=forward(step["weights_after"],old_path,2.,1.)
    population=[[[0,1],[1]],[[2],[2]]]
    fitness=[-.30,-.80] # A fixed regression fitness for a transparent tournament.
    selected=deepcopy(population[0])
    copied=deepcopy(selected)
    mutated=deepcopy(copied);mutated[0][1]=2
    return {"definition":"2 layers × 3 scalar ReLU modules; sum selected outputs; task-specific scalar readout; no biases",
            "initial":initial.tolist(),"source_learned":learned.tolist(),"frozen":frozen.tolist(),
            "after_reset":at_transfer.tolist(),"old_path":old_path,"new_path":new_path,
            "old_head":1.,"old_prediction_before":old_before,"old_prediction_after":old_after,
            "old_cache":old_cache,"step":step,
            "tournament":{"population":population,"fitness":fitness,"winner":0,"loser":1,
                         "copied_genotype":copied,"mutation":"Layer 1: module 2 → module 3 (1-based labels)",
                         "mutated_genotype":mutated,
                         "shared_weights_before":step["weights_after"],
                         "shared_weights_after":deepcopy(step["weights_after"]),
                         "note":"Copying/mutating a genotype changes selected indices; these operations do not copy module weights."}}

def dann_example():
    names=["MNIST → MNIST-M","Syn Numbers → SVHN","SVHN → MNIST","Syn Signs → GTSRB"]
    s=np.array([.5749,.8665,.5919,.7400]);sa=np.array([.6078,.8672,.6157,.7635])
    a=np.array([.8149,.9048,.7107,.8866]);t=np.array([.9891,.9244,.9951,.9987])
    rows=[]
    for i,name in enumerate(names):
        rows.append({"task":name,"source_only":float(s[i]),"sa":float(sa[i]),
                     "adapted":float(a[i]),"target_supervised":float(t[i]),
                     "gain_percentage_points":float(100*(a[i]-s[i])),
                     "gap_percentage_points":float(100*(t[i]-s[i])),
                     "gap_recovery_percent_from_displayed_values":float(100*(a[i]-s[i])/(t[i]-s[i])),
                     "sa_recovery_percent_from_displayed_values":float(100*(sa[i]-s[i])/(t[i]-s[i])),
                     "printed_adapted_recovery_percent":[57.9,66.1,29.3,56.7][i],
                     "printed_sa_recovery_percent":[7.9,1.3,5.9,9.1][i]})
    return {"source":"2017 official transfer.pdf p24 and TF.mp4 42:20",
            "rows":rows,"formula":"100*(adapted-source_only)/(target_supervised-source_only)",
            "third_column_note":"Displayed accuracies yield 29.4642857142857%; the original parenthesis is 29.3%. Keep both values with their origin."}

def hinge_example(margin=.3,eta=.1):
    f=np.array([.4,.2]); positive=np.array([1.,0.]);negative=np.array([0.,1.])
    trace=[]
    for _ in range(3):
        pos=float(f@positive);neg=float(f@negative);raw=margin-pos+neg
        grad=negative-positive if raw>1e-12 else np.zeros_like(f)
        trace.append({"f":f.tolist(),"positive_score":pos,"negative_score":neg,
                      "gap":pos-neg,"unhinged":raw,"loss":max(0.,raw),"gradient":grad.tolist()})
        f=f-eta*grad
    gaps=[-.2,0.,.2,.3,.4,.8]
    return {"margin":margin,"eta":eta,"positive_vector":positive.tolist(),"negative_vector":negative.tolist(),
            "trace":trace,"boundary":"At gap=margin the hinge is zero and has a subgradient interval; this implementation chooses zero.",
            "gap_table":[{"gap":g,"unhinged":margin-g,"hinge":max(0.,margin-g)} for g in gaps]}

def attributes_example():
    names=["Dog","Fish","Chimp"]
    codes=np.array([[1.,1.,1.],[0.,0.,1.],[1.,0.,0.]])
    prediction=np.array([.1,.2,.8]);d2=np.sum((codes-prediction)**2,axis=1)
    tail_codes=codes[:,2];tail_dist=(tail_codes-prediction[2])**2
    tied=np.flatnonzero(np.isclose(tail_dist,tail_dist.min())).tolist()
    return {"attribute_order":["furry","4 legs","tail"],"classes":names,"codes":codes.tolist(),
            "prediction":prediction.tolist(),"squared_distances":d2.tolist(),
            "chosen":names[int(np.argmin(d2))],
            "tail_only_codes":tail_codes.tolist(),"tail_only_squared_distances":tail_dist.tolist(),
            "tail_only_tied_classes":[names[i] for i in tied]}

def evaluate():
    return {"pathnet":path_example(),"dann":dann_example(),"hinge":hinge_example(),"attributes":attributes_example()}

if __name__=="__main__":
    root=Path(__file__).resolve().parent
    result=evaluate()
    (root/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"groups":list(result),"pathnet_prediction":result["pathnet"]["step"]["after"],
                      "pathnet_loss":result["pathnet"]["step"]["loss_after"],
                      "DANN_recovery":[r["gap_recovery_percent_from_displayed_values"] for r in result["dann"]["rows"]]},ensure_ascii=False))
