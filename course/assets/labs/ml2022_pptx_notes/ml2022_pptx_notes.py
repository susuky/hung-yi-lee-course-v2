"""Small, inspectable examples accompanying the ML2022 PPTX notes.

All examples use CPU float64. FPT here is a single causal-attention unit with
a trainable input adapter, not the full Transformer in the cited paper.
The reconstruction example explicitly averages over every supplied element.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
import torch

torch.set_default_dtype(torch.float64)

def attention_example(c):
    X=torch.tensor(c["X"],dtype=torch.float64); B=torch.tensor(c["B"],requires_grad=True)
    Wq=torch.tensor(c["Wq"]); Wk=torch.tensor(c["Wk"])
    Wv=torch.tensor(c["Wv"]); r=torch.tensor(c["readout"])
    target=float(c["target"]); lr=float(c["lr"])
    def forward(b):
        H=X@b; Q=H@Wq; K=H@Wk; V=H@Wv
        S=Q@K.T/math.sqrt(Q.shape[1])
        mask=torch.triu(torch.ones_like(S,dtype=torch.bool),diagonal=1)
        A=torch.softmax(S.masked_fill(mask,float("-inf")),dim=-1)
        y=(A@V)[-1]@r
        loss=(y-target)**2
        return H,Q,K,V,A,y,loss
    H,Q,K,V,A,y,loss=forward(B)
    loss.backward()
    grad=B.grad.detach().clone()
    B2=(B-lr*grad).detach()
    H2,Q2,K2,V2,A2,y2,loss2=forward(B2)
    def li(x):return x.detach().tolist()
    return {"input":c,"before":{"H":li(H),"Q":li(Q),"K":li(K),"V":li(V),
      "attention":li(A),"output":y.item(),"loss":loss.item()},
      "gradient_B":li(grad),"B_after":li(B2),
      "after":{"H":li(H2),"attention":li(A2),"output":y2.item(),"loss":loss2.item()},
      "frozen_weights":{"Wq":li(Wq),"Wk":li(Wk),"Wv":li(Wv),"readout":li(r)}}

def contrastive_example(c):
    z=np.asarray(c["z"],dtype=float)
    u=z/np.linalg.norm(z,axis=1,keepdims=True)
    logits=u@u.T/float(c["tau"]); n=len(z)
    partners=c["partners"]; rows=[]
    for i in range(n):
        ids=[k for k in range(n) if k!=i]
        q=logits[i,ids]; mx=float(max(q))
        logden=mx+math.log(float(np.exp(q-mx).sum()))
        j=partners[i]; ell=logden-float(logits[i,j])
        rows.append({"anchor":i,"positive":j,"denominator_indices":ids,
          "negative_indices":[k for k in ids if k!=j],
          "exponentials":[math.exp(float(logits[i,k])) for k in ids],
          "denominator":float(np.exp(q).sum()),"positive_probability":math.exp(-ell),
          "loss":ell})
    reconstruction=np.asarray(c["reconstruction"],dtype=float)
    target=np.asarray(c["reconstruction_target"],dtype=float)
    errors=np.abs(reconstruction-target)
    contrastive=float(np.mean([x["loss"] for x in rows]))
    l1=float(errors.mean())
    return {"input":c,"normalized_z":u.tolist(),"logits":logits.tolist(),
      "rows":rows,"contrastive_loss":contrastive,
      "reconstruction_absolute_errors":errors.tolist(),
      "reconstruction_mean_l1":l1,"equal_weight_sum":contrastive+l1}

def ranking_example(c):
    ranks=c["ranks"]; n=len(ranks)
    recalls={str(k):sum(r is not None and r<=k for r in ranks)/n for k in c["cutoffs"]}
    rr=[0. if r is None else 1./r for r in ranks]
    return {"input":c,"top_k_accuracy":recalls,"reciprocal_ranks":rr,"MRR":sum(rr)/n}

def rate_example(c):
    old=float(c["old_wer"]); new=float(c["new_wer"])
    return {"input":c,"wer_reduction_percentage_points":old-new,
      "relative_wer_reduction_percent":100*(old-new)/old,
      "accuracy_gain_percentage_points":float(c["new_accuracy"])-float(c["old_accuracy"])}

def run(c):
    return {"frozen_attention":attention_example(c["frozen_attention"]),
      "speech_contrastive":contrastive_example(c["speech_contrastive"]),
      "ranking":ranking_example(c["ranking"]),"rates":rate_example(c["rates"])}

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--input",type=Path,default=Path(__file__).parent/"data/input-default.json")
    a.add_argument("--output",type=Path,default=Path(__file__).parent/"data/output-default.json")
    opts=a.parse_args(); result=run(json.loads(opts.input.read_text(encoding="utf-8")))
    opts.output.parent.mkdir(parents=True,exist_ok=True)
    opts.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:{q:v for q,v in x.items() if isinstance(v,(int,float))} for k,x in result.items()},ensure_ascii=False))
if __name__=="__main__":main()
