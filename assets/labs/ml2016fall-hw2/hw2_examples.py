"""Small, fully specified examples accompanying the original HW2."""
from pathlib import Path
import json
import numpy as np
from spam_model import (sigmoid,preprocess_fit,preprocess_apply,logistic_values,
                        fit_gnb,gnb_values,metrics,grouped_split)

def plain(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return {k:plain(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [plain(x) for x in v]
    return v

def evaluate():
    features={"word_occurrences":3,"total_words":20,"character_occurrences":4,"total_characters":80,
              "capital_runs":[3,2,5],"word_percentage":15.0,"character_percentage":5.0,
              "capital_average":10/3,"capital_longest":5,"capital_total":10}
    X=np.array([[0.,1.,5.],[2.,3.,5.],[4.,5.,5.]])
    V=np.array([[6.,7.,9.]])
    prep=preprocess_fit(X,"standard")
    w=np.array([.5,-.25,.1]);b=.2
    rX=np.array([4.,8.,5.]);rmu=np.array([2.,3.,5.]);rscale=np.array([2.,1.,1.])
    rw=w/rscale;rb=b-float(rmu@rw)
    scaling={"X_train":X,"X_validation":V,"preprocess":prep,"Z_train":preprocess_apply(X,prep),
             "Z_validation":preprocess_apply(V,prep),"raw_coefficient_example":
             {"x":rX,"mean":rmu,"scale":rscale,"standardized_w":w,"standardized_b":b,
              "raw_w":rw,"raw_b":rb,"z_standardized":float(((rX-rmu)/rscale)@w+b),
              "z_raw":float(rX@rw+rb)}}
    X=np.array([[1.,0.],[0.,2.],[1.,1.],[-1.,1.]])
    y=np.array([1,0,1,0]);w=np.array([.2,-.3]);b=.1;lam=.05;eta=.2
    old=logistic_values(X,y,w,b,lam)
    aug=np.column_stack([X,np.ones(len(y))]);r=old["probabilities"]*(1-old["probabilities"])
    H=aug.T@(r[:,None]*aug)/len(y)+np.diag([lam,lam,0.])
    wn=w-eta*old["weight_gradient"];bn=b-eta*old["bias_gradient"]
    logistic={"X":X,"y":y,"w":w,"b":b,"lam":lam,"eta":eta,"before":old,
              "hessian_order":["w0","w1","b"],"hessian":H,"updated_w":wn,"updated_b":bn,
              "after":logistic_values(X,y,wn,bn,lam)}
    z=np.array([-1000.,0.,1000.]);y=np.array([1,0,0])
    stable={"logits":z,"labels":y,"probabilities":sigmoid(z),
            "bce":np.logaddexp(0,z)-y*z,"logit_gradient":sigmoid(z)-y}
    X=np.array([[0.,0.],[2.,0.],[1.,3.],[2.,1.],[4.,3.]])
    y=np.array([0,0,0,1,1]);Q=np.array([[1.,1.],[2.,2.],[3.,1.]])
    params=fit_gnb(X,y,.25)
    gnb={"X":X,"y":y,"queries":Q,"variance_floor":.25,"fitted":params,"query_values":gnb_values(Q,params)}
    p=np.array([.1,.2,.35,.49,.5,.65,.8,.95]);y=np.array([0,1,0,0,1,0,1,1])
    z=np.log(p/(1-p))
    met={"probabilities":p,"labels":y,"threshold_results":[metrics(y,z,t) for t in [.3,.5,.7,.8]],
         "costs":{"false_positive":4,"false_negative":1,"optimal_posterior_threshold":4/5},
         "cost_at_half":4*metrics(y,z,.5)["fp"]+metrics(y,z,.5)["fn"],
         "cost_at_eight_tenths":4*metrics(y,z,.8)["fp"]+metrics(y,z,.8)["fn"]}
    X=np.array([[0.,0.],[0.,0.],[1.,0.],[2.,1.],[2.,1.],[3.,1.],[4.,0.],[5.,1.]])
    y=np.array([0,0,0,1,1,1,0,1])
    tr,va,g=grouped_split(X,y,1/3,11)
    split={"X":X,"y":y,"original_ids":np.arange(1,9),"fraction":1/3,"seed":11,
           "group":g,"train_positions":tr,"validation_positions":va,
           "train_ids":tr+1,"validation_ids":va+1,
           "train_groups":np.unique(g[tr]),"validation_groups":np.unique(g[va])}
    submission={"ids":[9,2,7],"probabilities":[.5,.2,.9],"threshold":.5,
                "header":["id","label"],"rows":[[9,1],[2,0],[7,1]]}
    return plain({"feature_definition":features,"scaling":scaling,"logistic":logistic,
                  "stable_bce":stable,"gaussian_nb":gnb,"metrics":met,
                  "group_split":split,"submission":submission})

if __name__=="__main__":
    out=Path(__file__).with_name("results.json")
    results=evaluate()
    out.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"groups":list(results),"output":str(out),
                      "logistic_before":results["logistic"]["before"]["objective"],
                      "logistic_after":results["logistic"]["after"]["objective"],
                      "nb_probabilities":results["gaussian_nb"]["query_values"]["probabilities"]},ensure_ascii=False))
