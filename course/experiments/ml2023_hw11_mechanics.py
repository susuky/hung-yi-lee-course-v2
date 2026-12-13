"""Small executable calculations accompanying the 2023 feature report."""
from pathlib import Path
import json
import math
import numpy as np
import torch

def conditional_affinities(x, perplexity):
    x = np.asarray(x,dtype=float)
    d = ((x[:,None,:]-x[None,:,:])**2).sum(axis=2)
    n = len(x)
    conditional, betas, entropies = np.zeros((n,n)), [], []
    target = math.log(perplexity)
    for i in range(n):
        use = np.arange(n)!=i
        distances = d[i,use]
        lo, hi, beta = 0.0, math.inf, 1.0
        for iteration in range(100):
            logits = -beta*distances
            logits -= logits.max()
            weights = np.exp(logits)
            probs = weights/weights.sum()
            entropy = -np.sum(probs[probs>0]*np.log(probs[probs>0]))
            difference = entropy-target
            if abs(difference)<1e-12:
                break
            if difference>0:
                lo = beta
                beta = beta*2 if not math.isfinite(hi) else (beta+hi)/2
            else:
                hi = beta
                beta = (lo+beta)/2
        conditional[i,use] = probs
        betas.append(beta)
        entropies.append(entropy)
    joint = (conditional+conditional.T)/(2*n)
    return conditional,joint,betas,entropies

def student_q(y):
    d = ((y[:,None,:]-y[None,:,:])**2).sum(axis=2)
    weights = 1/(1+d)
    np.fill_diagonal(weights,0)
    return weights/weights.sum(),weights

def kl_value(p,q):
    keep=p>0
    return float(np.sum(p[keep]*np.log(p[keep]/q[keep])))

def tsne_math(perplexity=2.0, step_size=0.5):
    x=np.array([[0.],[1.],[3.],[10.]])
    y=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
    conditional,p,betas,entropies=conditional_affinities(x,perplexity)
    q,w=student_q(y)
    gradient=4*np.sum(((p-q)*w)[:,:,None]*(y[:,None,:]-y[None,:,:]),axis=1)
    yt=torch.tensor(y,dtype=torch.float64,requires_grad=True)
    wt=1/(1+((yt[:,None,:]-yt[None,:,:])**2).sum(2))
    wt=wt*(1-torch.eye(len(y),dtype=torch.float64))
    qt=wt/wt.sum()
    pt=torch.tensor(p,dtype=torch.float64)
    keep=pt>0
    loss=(pt[keep]*(pt[keep]/qt[keep]).log()).sum()
    loss.backward()
    moved=y-step_size*gradient
    qm,_=student_q(moved)
    rotate=np.array([[0.,-1.],[1.,0.]])
    qr,_=student_q(y@rotate+np.array([7.,-4.]))
    qscale,_=student_q(2*y)
    probes=[]
    for per in [1.5,2.0,2.8]:
        cp,jp,bs,hs=conditional_affinities(x,per)
        probes.append({"perplexity":per,"point0_probabilities":cp[0].tolist(),
                       "sigma0":math.sqrt(1/(2*bs[0]))})
    return {"x":x.tolist(),"y":y.tolist(),"perplexity":perplexity,
            "conditional":conditional.tolist(),"joint_p":p.tolist(),"joint_q":q.tolist(),
            "betas":betas,"sigmas":[math.sqrt(1/(2*b)) for b in betas],
            "per_row_perplexities":[math.exp(h) for h in entropies],
            "p_sum":float(p.sum()),"q_sum":float(q.sum()),"gradient":gradient.tolist(),
            "autograd_max_abs_error":float(np.abs(gradient-yt.grad.numpy()).max()),
            "step_size":step_size,"moved_y":moved.tolist(),"kl_before":kl_value(p,q),
            "kl_after":kl_value(p,qm),"rotation_translation_q_max_abs":float(np.abs(q-qr).max()),
            "uniform_scale_q_max_abs":float(np.abs(q-qscale).max()),"perplexity_probes":probes}

def display_normalization():
    y=np.array([[0.,0.],[10.,0.],[0.,1.]])
    z=(y-y.min(0))/(y.max(0)-y.min(0))
    def distances(a):
        return [float(np.linalg.norm(a[1]-a[0])),float(np.linalg.norm(a[2]-a[0]))]
    return {"original":y.tolist(),"normalized":z.tolist(),"distance_A_B_A_C_before":distances(y),
            "distance_A_B_A_C_after":distances(z),"original_ratio":10.0,"normalized_ratio":1.0}

def alignment_counterexample():
    source_features=np.array([-2.,-1.,1.,2.])
    target_features=source_features.copy()
    source_labels=np.array([0,0,1,1])
    target_labels=1-source_labels
    source_pred=(source_features>0).astype(int)
    target_pred=(target_features>0).astype(int)
    return {"source_features":source_features.tolist(),"target_features":target_features.tolist(),
            "source_labels":source_labels.tolist(),"target_labels":target_labels.tolist(),
            "source_predictions":source_pred.tolist(),"target_predictions":target_pred.tolist(),
            "source_accuracy":float((source_pred==source_labels).mean()),
            "target_accuracy":float((target_pred==target_labels).mean()),
            "best_balanced_domain_accuracy":0.5,
            "reason":"At each of the four feature values, one source and one target share exactly the same input."}

def memory_and_labels():
    n,dim=10000,512
    return {"report_source":5000,"report_target":5000,"total_points":n,"feature_dimension":dim,
            "float32_feature_bytes":n*dim*4,"float32_feature_mib":n*dim*4/2**20,
            "dense_float64_pairwise_bytes":n*n*8,"dense_float64_pairwise_mib":n*n*8/2**20,
            "ordered_nonself_pairs":n*(n-1),"source_class_chance_500":49/499,
            "domain_chance_1000":500/999,"original_checkpoint_indices":[10,100,199],
            "original_completed_epochs":[11,101,200]}

def run(perplexity=2.0,step_size=0.5):
    return {"tsne":tsne_math(perplexity,step_size),"normalization":display_normalization(),
            "alignment":alignment_counterexample(),"counts":memory_and_labels()}

if __name__=="__main__":
    result=run()
    out=Path(__file__).resolve().parents[1]/"experiments/output/ml2023-hw11/math.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False))
