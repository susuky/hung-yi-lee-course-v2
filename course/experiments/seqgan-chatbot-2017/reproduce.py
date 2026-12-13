"""Recompute saved experimental results from the provided weights and sequences.
No training is required. python reproduce.py
"""
from pathlib import Path
import json
import math
import numpy as np
import torch
from scipy.special import logsumexp
import train
import mechanics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
def run():
    train.configure_runtime()
    stored=json.loads((OUT/"training.json").read_text("utf-8"))
    calculated=mechanics.compute()
    stored_mechanics=json.loads((OUT/"mechanics.json").read_text("utf-8"))
    scalar_count=0
    max_mechanics_difference=0.
    def compare(a,b,path="mechanics"):
        nonlocal scalar_count,max_mechanics_difference
        if isinstance(a,dict):
            assert set(a)==set(b),path
            for key in a:compare(a[key],b[key],path+"."+key)
        elif isinstance(a,list):
            assert len(a)==len(b),path
            for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+f"[{i}]")
        elif isinstance(a,(int,float)):
            scalar_count+=1
            difference=abs(float(a)-float(b))
            max_mechanics_difference=max(max_mechanics_difference,difference)
            assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10),(path,a,b)
        else:assert a==b,path
    compare(calculated,stored_mechanics)
    data=np.load(OUT/"data.npz")
    saved=np.load(OUT/"generated.npz")
    arrays=np.load(OUT/"evaluation-arrays.npz")
    test=torch.from_numpy(data["test"]).long()
    oracle=train.load_generator(OUT/"weights/oracle.pt")
    # Recompute token cross entropy through NumPy logsumexp, independently of
    # Generator.token_logp and the evaluation helper.
    def independent_nll(model,seq):
        parts=[]
        with torch.no_grad():
            for start in range(0,len(seq),256):
                x=torch.as_tensor(np.asarray(seq[start:start+256]),dtype=torch.long)
                logits=model.logits(x).double().numpy()
                lp=logits-logsumexp(logits,axis=-1,keepdims=True)
                selected=np.take_along_axis(lp,x.numpy()[...,None],axis=-1)[...,0]
                parts.append(-selected.mean(1))
        return np.concatenate(parts)
    def freq(seq):
        uni=np.zeros(20);bi=np.zeros((20,20))
        vals,counts=np.unique(seq,return_counts=True);uni[vals]=counts
        pairs=np.column_stack([seq[:,:-1].ravel(),seq[:,1:].ravel()])
        vals,counts=np.unique(pairs,axis=0,return_counts=True)
        for (a,b),n in zip(vals,counts):bi[a,b]=n
        return uni/uni.sum(),bi.ravel()/bi.sum()
    def js(p,q):
        midpoint=(p+q)/2
        return .5*sum(float((a[a>0]*np.log(a[a>0]/midpoint[a>0])).sum()) for a in [p,q])
    true_uni,true_bi=freq(data["test"])
    records={}
    maximum_metric_difference=0.;array_entries=0;metric_count=0
    for name in ["pretrained","mle","whole","rollout","rollout_mle"]:
        g=train.load_generator(OUT/"weights"/(name+".pt"))
        rng=torch.Generator().manual_seed(2017999)
        regenerated=train.generate_in_batches(g,4096,rng).numpy()
        assert np.array_equal(regenerated,saved[name]),name+" generated samples"
        array_entries+=int(regenerated.size)
        oracle_nll=independent_nll(oracle,regenerated)
        real_nll=independent_nll(g,data["test"])
        uni,bi=freq(regenerated)
        for k,arr in [("oracle_nll",oracle_nll),("real_nll",real_nll),("unigram",uni),("bigram",bi)]:
            expected=arrays[name+"_"+k]
            assert np.allclose(arr,expected,rtol=2e-6,atol=2e-6),(name,k,float(np.max(abs(arr-expected))))
            array_entries+=int(arr.size)
        metrics=dict(oracle_nll_per_token=float(oracle_nll.mean()),
                     oracle_nll_standard_error=float(oracle_nll.std(ddof=1)/np.sqrt(len(oracle_nll))),
                     real_test_nll_per_token=float(real_nll.mean()),
                     unigram_js=js(true_uni,uni),bigram_js=js(true_bi,bi),
                     unigram_entropy=float(-(uni[uni>0]*np.log(uni[uni>0])).sum()),
                     unique_sequence_fraction=len(np.unique(regenerated,axis=0))/len(regenerated),
                     adjacent_repeat_fraction=float(np.mean(regenerated[:,1:]==regenerated[:,:-1])),
                     generated_count=len(regenerated))
        if name!="mle":
            ck=torch.load(OUT/"weights"/("discriminator-pretrained.pt" if name=="pretrained" else name+"-discriminator.pt"),weights_only=True,map_location="cpu")
            disc=train.new_discriminator(ck["config"]);disc.load_state_dict(ck["state"]);disc.eval()
            with torch.no_grad():
                r=disc(test[:1024]).double().numpy()
                f=disc(torch.tensor(regenerated[:1024])).double().numpy()
            metrics.update(d_real_accuracy=float(np.mean(r>=0)),d_fake_accuracy=float(np.mean(f<0)),
                           d_balanced_accuracy=float((np.sum(r>=0)+np.sum(f<0))/2048),
                           d_real_mean=float(np.mean(1/(1+np.exp(-r)))),
                           d_fake_mean=float(np.mean(1/(1+np.exp(-f)))))
        target=stored["pretrained"] if name=="pretrained" else stored["branches"][name]["final"]
        for key,val in metrics.items():
            error=abs(val-target[key]);maximum_metric_difference=max(maximum_metric_difference,error);metric_count+=1
            assert math.isclose(val,target[key],rel_tol=2e-6,abs_tol=2e-6),(name,key,val,target[key])
        records[name]=metrics
    # Inspect every preserved prefix and replay the published Monte Carlo example.
    g=train.load_generator(OUT/"weights/rollout.pt")
    ck=torch.load(OUT/"weights/rollout-discriminator.pt",weights_only=True,map_location="cpu")
    disc=train.new_discriminator(ck["config"]);disc.load_state_dict(ck["state"]);disc.eval()
    rng=torch.Generator().manual_seed(2017800)
    chosen=g.sample(1,rng)
    q=train.rollout_rewards(g,disc,chosen,rng,32)
    prefix=chosen[:,:3].repeat_interleave(8,0)
    completed=g.sample(8,rng,prefix=prefix)
    with torch.no_grad():scores=disc(completed).sigmoid()
    probe=stored["rollout_probe"]
    assert chosen.tolist()[0]==probe["sequence"]
    assert completed.tolist()==probe["completions"]
    assert np.allclose(q.numpy()[0],probe["q_estimates_32_rollouts"],atol=1e-7)
    assert np.allclose(scores.numpy(),probe["discriminator_scores"],atol=1e-7)
    assert torch.equal(completed[:,:3],prefix)
    # Last-token reward is exactly the terminal discriminator score.
    with torch.no_grad():terminal=disc(chosen).sigmoid()
    assert torch.equal(q[:,-1],terminal)
    result=dict(status="passed",mechanics_scalar_values=scalar_count,
                mechanics_maximum_difference=max_mechanics_difference,
                recomputed_model_metrics=metric_count,
                metric_maximum_difference=maximum_metric_difference,
                generated_and_evaluation_array_entries=array_entries,
                regenerated_prefix_example=True,last_token_equals_terminal_reward=True,
                metrics=records)
    (OUT/"reproduction.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="metrics"},indent=2))
    return result
if __name__=="__main__":
    run()
