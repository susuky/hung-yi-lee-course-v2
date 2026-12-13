"""Reproducible teaching examples for the KV Cache lecture (fDQaadKysSA).
Run: .qa/torch-env/Scripts/python.exe experiments/kv_cache_series_examples.py
All model weights and synthetic attention streams below are constructed examples.
"""
from pathlib import Path
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/kv-cache-series"
FIG = ROOT / "assets/diagrams/kv-cache-series"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
RESULT = {}

def softmax(x, axis=-1):
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)

def plain(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    raise TypeError(type(x).__name__)

K = np.array([[1.,0.],[0.,1.],[1.,1.]])
V = np.array([[1.,0.],[0.,2.],[2.,1.]])
Q = np.array([[math.sqrt(2),0.],[0.,math.sqrt(2)],[math.sqrt(2),0.]])
prefill = []
for i in range(3):
    s = K[:i+1] @ Q[i] / math.sqrt(2)
    a = softmax(s)
    prefill.append({"position":i+1,"scores":s,"weights":a,"output":a@V[:i+1]})
K4 = np.vstack([K,[2.,0.]])
V4 = np.vstack([V,[3.,1.]])
s4 = K4 @ Q[0] / math.sqrt(2)
a4 = softmax(s4)
RESULT["hand_attention"] = {"K":K,"V":V,"Q":Q,"prefill":prefill,
    "decode":{"q4":Q[0],"k4":K4[-1],"v4":V4[-1],
    "scores":s4,"weights":a4,"output":a4@V4}}

class TinyDecoder:
    """Two causal layers, GQA, RMSNorm and residual feed-forward blocks; float64."""
    def __init__(self, seed=2026):
        self.rng = np.random.default_rng(seed)
        self.dim, self.hq, self.hkv, self.dh = 8, 4, 2, 2
        self.embedding = self.weight(16,8)
        self.layers = []
        for _ in range(2):
            self.layers.append({k:self.weight(*shape) for k,shape in {
                "q":(8,8),"k":(8,4),"v":(8,4),"o":(8,8),
                "up":(8,16),"down":(16,8)}.items()})
        self.lm = self.weight(8,16)
    def weight(self,*shape):
        return self.rng.normal(0,.2,size=shape)
    def norm(self,x):
        return x / np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-5)
    def positions(self,start,count):
        pos = np.arange(start,start+count)[:,None]
        freq = np.exp(-np.arange(0,self.dim,2)*math.log(10000)/self.dim)
        out = np.zeros((count,self.dim))
        out[:,0::2] = np.sin(pos*freq)
        out[:,1::2] = np.cos(pos*freq)
        return out
    def forward(self,tokens,cache=None):
        start = 0 if cache is None else cache[0][0].shape[0]
        x = self.embedding[np.asarray(tokens)] + self.positions(start,len(tokens))
        newcache = []
        for li,w in enumerate(self.layers):
            n = self.norm(x)
            q = (n@w["q"]).reshape(-1,self.hq,self.dh)
            k = (n@w["k"]).reshape(-1,self.hkv,self.dh)
            v = (n@w["v"]).reshape(-1,self.hkv,self.dh)
            if cache is not None:
                k = np.concatenate([cache[li][0],k],axis=0)
                v = np.concatenate([cache[li][1],v],axis=0)
            group = np.arange(self.hq)//(self.hq//self.hkv)
            scores = np.einsum("shd,thd->hst",q,k[:,group,:])/math.sqrt(self.dh)
            visible = np.arange(k.shape[0])[None,:] <= np.arange(start,start+len(tokens))[:,None]
            scores = np.where(visible[None,:,:],scores,-np.inf)
            a = softmax(scores,axis=-1)
            out = np.einsum("hst,thd->shd",a,v[:,group,:]).reshape(-1,self.dim)
            x = x + out@w["o"]
            x = x + np.maximum(self.norm(x)@w["up"],0)@w["down"]
            newcache.append((k.copy(),v.copy()))
        return self.norm(x)@self.lm, newcache

model = TinyDecoder()
tokens = [1,4,2,7,9,3,5]
logits, cache = model.forward(tokens[:4])
comparisons = []
for length in [4,5,6,7]:
    full, _ = model.forward(tokens[:length])
    if length > 4:
        logits, cache = model.forward([tokens[length-1]],cache)
    error = float(np.max(np.abs(full[-1]-logits[-1])))
    assert error < 1e-12
    comparisons.append({"length":length,"max_abs_logit_difference":error,
                        "cached_last_logits":logits[-1]})
RESULT["decoder"] = {"seed":2026,"dtype":"float64","tokens":tokens,
    "layers":2,"model_dim":8,"query_heads":4,"kv_heads":2,"head_dim":2,
    "comparisons":comparisons,"qkv_positions_per_layer":{"full_recompute":22,"cached":7},
    "causal_pairs_per_head_per_layer":{"full_recompute":74,"cached":28},
    "last_cache_shapes":[[list(k.shape),list(v.shape)] for k,v in cache]}

a_tokens, b_tokens = [1,2,3,4,5,6], [1,2,3,4,7,6]
_, prefix_cache = model.forward(a_tokens[:4])
_, a_cache = model.forward(a_tokens[4:],prefix_cache)
b_reused, b_cache = model.forward(b_tokens[4:],prefix_cache)
b_full, _ = model.forward(b_tokens)
prefix_error = float(np.max(np.abs(b_reused-b_full[4:])))
assert prefix_error < 1e-12
RESULT["prefix"] = {"request_a":a_tokens,"request_b":b_tokens,"shared_prefix_length":4,
    "reused_suffix_max_abs_logit_difference":prefix_error,
    "last_equal_token_kv_differences_by_layer":[{
       "layer":i+1,"key":float(np.max(np.abs(a_cache[i][0][-1]-b_cache[i][0][-1]))),
       "value":float(np.max(np.abs(a_cache[i][1][-1]-b_cache[i][1][-1])))}
       for i in range(2)]}

# Four query heads share two KV heads; each query keeps its own attention weights.
group_k = np.array([K,[[0.,1.],[1.,0.],[1.,1.]]])
group_v = np.array([V,[[2.,0.],[0.,1.],[1.,3.]]])
gq = math.sqrt(2)*np.array([[1.,0.],[0.,1.],[1.,1.],[-1.,0.]])
gqa_heads = []
for h in range(4):
    g = h//2
    scores = group_k[g]@gq[h]/math.sqrt(2)
    alpha = softmax(scores)
    gqa_heads.append({"query_head":h+1,"kv_group":g+1,"scores":scores,
                     "weights":alpha,"output":alpha@group_v[g]})
RESULT["gqa"] = {"Q":gq,"K_by_group":group_k,"V_by_group":group_v,
                 "head_to_group":[1,1,2,2],"heads":gqa_heads}

def capacity(batch,layers,tokens,kv_heads,head_dim,element_bytes):
    return 2*batch*layers*tokens*kv_heads*head_dim*element_bytes
GIB = 2**30
RESULT["capacity"] = {
    "base_bytes_per_token":capacity(1,32,1,8,128,2),
    "base_8192_gib":capacity(1,32,8192,8,128,2)/GIB,
    "base_batch4_8192_gib":capacity(4,32,8192,8,128,2)/GIB,
    "head_variants_gib":{n:capacity(1,32,8192,h,128,2)/GIB
                         for n,h in [("MHA_32",32),("GQA_8",8),("MQA_1",1)]},
    "kv_budget_6gib_batch4_max_tokens":(6*GIB)//capacity(4,32,1,8,128,2),
    "variable_lengths":[4096,8192,16384],
    "packed_variable_gib":sum(capacity(1,32,t,8,128,2) for t in [4096,8192,16384])/GIB,
    "padded_variable_gib":capacity(3,32,16384,8,128,2)/GIB,
    "half_global_half_window_gib":(capacity(1,16,32768,8,128,2)+capacity(1,16,4096,8,128,2))/GIB,
    "all_global_32768_gib":capacity(1,32,32768,8,128,2)/GIB,
    "gemma2_27b":{
        "layers":46,"query_heads":32,"kv_heads":16,"head_dim":128,
        "teaching_mha_kib_per_token":capacity(1,46,1,32,128,2)/1024,
        "gqa_full_kib_per_token":capacity(1,46,1,16,128,2)/1024,
        "gqa_all_global_8192_gib":capacity(1,46,8192,16,128,2)/GIB,
        "gqa_23global_23local_gib":(capacity(1,23,8192,16,128,2)+capacity(1,23,4096,16,128,2))/GIB
    }
}

# Same MLA parameters, two execution orders: expand every old KV or absorb matrices.
C = np.array([[1.,0.],[0.,1.],[1.,1.]])
WK = np.array([[[2.,0.],[1.,1.]],[[0.,1.],[1.,-1.]]])
WV = np.array([[[1.,0.],[0.,2.]],[[1.,1.],[1.,-1.]]])
qC = np.array([[1.,2.],[-1.,1.]])
def rotate(x,position):
    angle = position*math.pi/2
    r = np.array([[math.cos(angle),-math.sin(angle)],
                  [math.sin(angle),math.cos(angle)]])
    return r@x
kR = np.array([rotate(np.array([1.,0.]),j) for j in range(3)])
qR = np.array([rotate(np.array([1.,0.]),3),rotate(np.array([0.,1.]),3)])
mla_heads = []
for h in range(2):
    kC, vv = C@WK[h].T, C@WV[h].T
    qprime = WK[h].T@qC[h]
    position_scores = kR@qR[h]
    scores = (kC@qC[h]+position_scores)/math.sqrt(2+2)
    absorbed_scores = (C@qprime+position_scores)/math.sqrt(2+2)
    alpha = softmax(scores)
    full_out = alpha@vv
    latent_weighted = alpha@C
    absorbed_out = WV[h]@latent_weighted
    assert np.allclose(scores,absorbed_scores,atol=1e-12,rtol=0)
    assert np.allclose(full_out,absorbed_out,atol=1e-12,rtol=0)
    mla_heads.append({"head":h+1,"q_content":qC[h],"W_key":WK[h],"W_value":WV[h],
        "query_in_latent_space":qprime,"content_scores":kC@qC[h],
        "position_scores":position_scores,"scaled_logits":scores,
        "weights":alpha,"weighted_latent":latent_weighted,
        "expanded_output":full_out,"absorbed_output":absorbed_out})
RESULT["mla"] = {"latent_rows":C,"rotated_key_rows":kR,"rotated_queries":qR,
    "head_details":mla_heads,"expanded_numbers_per_position":12,"absorbed_numbers_per_position":4,
    "capacity_example":{"layers":32,"tokens":8192,"heads":16,"head_dim":128,
        "cache_bytes":2,"rank":512,"position_dim":64,
        "expanded_gib":capacity(1,32,8192,16,128,2)/GIB,
        "latent_mib":32*8192*512*2/(2**20),
        "latent_plus_position_mib":32*8192*(512+64)*2/(2**20)},
    "nonlinear_counterexample":{"latents":[1,-1],"weights":[.5,.5],
        "relu_then_average":.5,"average_then_relu":0.0}}
RESULT["window"] = {"self_inclusive_width":3,"layers":4,"maximum_earlier_distance":8,
    "ring_slots":[{"position":i,"slot":i%4} for i in range(8)]}
RESULT["ppl"] = {"correct_token_probabilities":[.5,.25],
    "mean_nll":-float(np.log([.5,.25]).mean()),
    "perplexity":float(np.exp(-np.log([.5,.25]).mean()))}

# Online selection: inspect only the keys still retained and the new incoming key.
# Values are one-hot vectors, so each output coordinate is a position's attention.
def retain_stream(policy,budget):
    kept, scores, history = [], {}, []
    for t in range(1,13):
        kept.append(t)
        scores[t] = 0.
        target = 1 if t <= 2 else 2
        raw = np.array([math.log(9) if j==target else 0. for j in kept])
        alpha = softmax(raw)
        for j,a in zip(kept,alpha): scores[j] += float(a)
        if len(kept) > budget:
            if policy == "Recent":
                drop = kept[0]
            elif policy == "Sink+recent":
                drop = next(j for j in kept if j != 1)
            elif policy == "Heavy+recent":
                recent = set(kept[-2:])
                drop = min((j for j in kept if j not in recent),key=lambda j:(scores[j],j))
            else: raise ValueError(policy)
            kept.remove(drop)
            del scores[drop]
        history.append({"step":t,"target":target,"retained":kept.copy(),
                        "cumulative_scores":scores.copy()})
    return kept, history

probes = {"Recent detail":[9,10,11,12],
          "Repeated targets":[1,2,11,12],
          "New old target":[3,4,7,9]}
policies = ["Recent","Sink+recent","Heavy+recent"]
retention = []
for budget in [4,6,8,12]:
    for policy in policies:
        kept, history = retain_stream(policy,budget)
        measurements = {}
        for name,targets in probes.items():
            details = []
            for target in targets:
                full_raw = np.array([math.log(9) if j==target else 0. for j in range(1,13)])
                full_attention = softmax(full_raw)
                ids = np.array(kept)-1
                mass = float(full_attention[ids].sum())
                reduced_output = np.zeros(12)
                reduced_output[ids] = softmax(full_raw[ids])
                l1 = float(np.abs(full_attention-reduced_output).sum())
                assert abs(l1-2*(1-mass)) < 1e-12
                details.append({"target":target,"retained":target in kept,
                    "retained_full_attention_mass":mass,"output_l1_difference":l1,
                    "target_weight_full":float(full_attention[target-1]),
                    "target_weight_reduced":float(reduced_output[target-1])})
            measurements[name] = {"hits":sum(d["retained"] for d in details),
                "queries":len(targets),"target_retention_rate":sum(d["retained"] for d in details)/len(targets),
                "mean_output_l1_difference":float(np.mean([d["output_l1_difference"] for d in details])),
                "details":details}
        retention.append({"budget":budget,"policy":policy,"retained":kept,
                          "history":history,"probes":measurements})
RESULT["retention"] = {"length":12,"budgets":[4,6,8,12],
    "budget_definition":"Positions retained between steps; a new position is scored before eviction (up to budget+1 positions).",
    "probe_protocol":"Freeze the final cache; evaluate queries without appending new KV.",
    "protected_recent_for_heavy":2,"query_targets":[1,1]+[2]*10,
    "probe_sets":probes,"score_boost":9,"runs":retention,
    "metric":"Fraction of constructed probe targets whose KV positions remain; no language-model quality measurement."}
baseline = 4*(6000+1000)/1000
cold = (6000+1000)/1000
warm = (6000*.1+1000)/1000
RESULT["prefix_cost"] = {"requests":4,"prefix_tokens":6000,"unique_suffix_tokens":1000,
    "assumed_ordinary_units_per_1000":1.,"assumed_cached_read_units_per_1000":.1,
    "baseline_units":baseline,"cold_units":cold,"warm_units":warm,
    "cached_total_units":cold+3*warm,
    "reduction_percent":100*(1-(cold+3*warm)/baseline),
    "write_premium_case":{"assumed_write_units_per_1000":1.25,
        "cold_units":8.5,"total_units":13.3,"reduction_percent":52.5}}

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                     "axes.spines.right":False,"figure.facecolor":"white"})
fig,ax = plt.subplots(1,2,figsize=(12,4.6),dpi=140,layout="constrained")
ax[0].plot([1,2,3,4],[4,9,15,22],"o-",label="Recompute the whole prefix",color="#ad5043",lw=2)
ax[0].plot([1,2,3,4],[4,5,6,7],"o-",label="Reuse KV",color="#176c8a",lw=2)
for x,y in zip([1,2,3,4],[4,9,15,22]): ax[0].annotate(str(y),(x,y),xytext=(0,7),textcoords="offset points",ha="center")
for x,y in zip([1,2,3,4],[4,5,6,7]): ax[0].annotate(str(y),(x,y),xytext=(0,-16),textcoords="offset points",ha="center")
ax[0].set(title="4 input tokens, 4 next-token predictions",xlabel="Prediction number",ylabel="Cumulative Q/K/V positions per layer",xticks=[1,2,3,4],ylim=(0,25))
ax[0].legend(frameon=False,loc="upper left",fontsize=9)
vals=[4,1,.125]
bars=ax[1].bar(["MHA: 32 KV heads","GQA: 8","MQA: 1"],vals,color=["#ad5043","#176c8a","#67a0a0"],width=.6)
for b,v in zip(bars,vals): ax[1].text(b.get_x()+b.get_width()/2,v+.08,f"{v:g} GiB",ha="center")
ax[1].set(title="Same T=8192, L=32, d=128, 2 bytes",ylabel="KV memory for one sequence (GiB)",ylim=(0,4.7))
fig.savefig(FIG/"reuse-and-capacity.png")
plt.close(fig)

fig,ax = plt.subplots(1,2,figsize=(12,4.6),dpi=140,layout="constrained")
x=np.arange(3)
for h,color in [(0,"#176c8a"),(1,"#ad5043")]:
    vals=np.array(mla_heads[h]["weights"])
    b=ax[0].bar(x+(h-.5)*.32,vals,width=.3,label=f"Query head {h+1}",color=color)
    for bar,v in zip(b,vals):ax[0].text(bar.get_x()+bar.get_width()/2,v+.015,f"{v:.3f}",ha="center",fontsize=10)
ax[0].set(xticks=x,xticklabels=["c1","c2","c3"],ylim=(0,.9),ylabel="Attention weight",title="Shared cache; different head weights")
ax[0].legend(frameon=False)
out=np.array([h["expanded_output"] for h in mla_heads])
xx=np.arange(4)
ax[1].bar(xx-.16,out.flatten(),width=.3,color="#176c8a",label="Expand K/V first")
ax[1].bar(xx+.16,out.flatten(),width=.3,color="#e0ab50",label="Absorb key/value matrices")
for i,v in enumerate(out.flatten()):ax[1].text(i,v+.04,f"{v:.4f}",ha="center",fontsize=10)
ax[1].set(xticks=xx,xticklabels=["H1: out 1","H1: out 2","H2: out 1","H2: out 2"],
          ylabel="Output coordinate",title="Same MLA weights, same output",ylim=(0,2.4))
ax[1].legend(frameon=False,fontsize=9)
fig.savefig(FIG/"mla-absorption.png")
plt.close(fig)

runs4=[r for r in retention if r["budget"]==4]
matrix=np.array([[int(i in r["retained"]) for i in range(1,13)] for r in runs4])
hit=np.array([[r["probes"][n]["hits"] for n in probes] for r in runs4])
fig,ax=plt.subplots(1,2,figsize=(12,4.5),dpi=140,layout="constrained",gridspec_kw={"width_ratios":[1.7,1]})
ax[0].imshow(matrix,cmap=matplotlib.colors.ListedColormap(["#eef1f4","#176c8a"]),vmin=0,vmax=1,aspect="auto")
ax[0].set(xticks=np.arange(12),xticklabels=np.arange(1,13),yticks=np.arange(3),yticklabels=policies,
          xlabel="Original token position",title="After 12 updates, 4 positions retained")
for rr in range(3):
    for cc in range(12):
        if matrix[rr,cc]:ax[0].text(cc,rr,str(cc+1),ha="center",va="center",color="white")
ax[1].imshow(hit,cmap="Blues",vmin=0,vmax=4,aspect="auto")
ax[1].set(xticks=np.arange(3),xticklabels=["Recent\ndetail","Repeated\ntargets","New old\ntarget"],yticks=np.arange(3),yticklabels=policies,
          title="Probe target retention (out of 4)")
for rr in range(3):
    for cc in range(3):ax[1].text(cc,rr,f"{hit[rr,cc]}/4",ha="center",va="center",color="white" if hit[rr,cc]>=3 else "#1f2937")
fig.savefig(FIG/"retained-positions.png")
plt.close(fig)

(OUT/"results.json").write_text(json.dumps(RESULT,ensure_ascii=False,indent=2,default=plain)+"\n",encoding="utf-8")
print(json.dumps({k:v for k,v in RESULT.items() if k not in ["retention","decoder","gqa"]},
                 ensure_ascii=False,default=plain))
print("decoder max errors:",[x["max_abs_logit_difference"] for x in comparisons])
print("retention B=4:",[(r["policy"],r["retained"],{k:v["hits"] for k,v in r["probes"].items()}) for r in runs4])
print("figures:",[p.name for p in FIG.glob("*.png")])
