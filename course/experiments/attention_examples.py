"""Reproducible Self-attention examples. Run with the project's Python + NumPy."""
from pathlib import Path
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/attention"
OUT.mkdir(parents=True, exist_ok=True)
checks = []
examples = {}

def check(name, condition):
    if not bool(condition):
        raise AssertionError(name)
    checks.append(name)

def close(name, left, right, atol=1e-12):
    check(name, np.allclose(left, right, rtol=0, atol=atol))

def softmax(scores, mask=None, axis=-1):
    scores = np.asarray(scores, dtype=np.float64)
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    if np.any(np.all(np.isneginf(scores), axis=axis)):
        raise ValueError("Every query needs at least one allowed key.")
    shifted = scores - np.max(scores, axis=axis, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / exp_scores.sum(axis=axis, keepdims=True)

def attention(q, k, v, mask=None):
    scores = q @ k.T / math.sqrt(k.shape[-1])
    weights = softmax(scores, mask)
    return weights @ v, weights, scores

def plain_attention(q, k, v):
    """Independent scalar loops, for comparison with the matrix calculation."""
    out = []
    for query in q:
        scores = [sum(float(a)*float(b) for a,b in zip(query, key))
                  / math.sqrt(len(query)) for key in k]
        exps = [math.exp(s-max(scores)) for s in scores]
        weights = [e/sum(exps) for e in exps]
        out.append([sum(w*float(row[j]) for w,row in zip(weights,v))
                    for j in range(v.shape[1])])
    return np.array(out)

x = np.array([[1.,0.],[0.,1.],[1.,1.]])
wq = np.array([[1.,.5],[-.5,1.]])
wk = np.array([[.5,-1.],[1.,.5]])
wv = np.array([[2.,0.],[0.,1.]])
q, k, v = x@wq.T, x@wk.T, x@wv.T
o, a, scores = attention(q,k,v)
column_q, column_k, column_v = wq@x.T, wk@x.T, wv@x.T
column_scores = column_k.T@column_q/math.sqrt(2)
column_a = softmax(column_scores, axis=0)
column_o = column_v@column_a
close("row and column outputs agree after transpose",o,column_o.T)
close("row attention is transpose of column attention",a,column_a.T)
close("independent scalar calculation agrees",o,plain_attention(q,k,v))
examples["row_and_column"] = {
    "X":x,"Wq_out_in":wq,"Wk_out_in":wk,"Wv_out_in":wv,
    "Q":q,"K":k,"V":v,"scores":scores,"row_weights":a,
    "column_weights":column_a,"output":o,
    "max_error":np.max(np.abs(o-column_o.T))}

lab_q = np.array([[1.,0.]])
lab_k = np.array([[1.,0.],[0.,1.],[1.,1.]])
lab_v = np.array([[2.,0.],[0.,2.],[1.,1.]])
lab_o,lab_a,lab_s = attention(lab_q,lab_k,lab_v)
changed_v = lab_v.copy()
changed_v[0,0] = 4
changed_o,changed_a,_ = attention(lab_q,lab_k,changed_v)
close("changing only V leaves routing fixed",lab_a,changed_a)
close("V perturbation propagates with the attention weight",
      changed_o-lab_o,[[2*lab_a[0,0],0]])
examples["interactive_lab"] = {"query":lab_q,"keys":lab_k,"values":lab_v,
    "scores":lab_s,"weights":lab_a,"output":lab_o,
    "changed_first_value":[4,0],"changed_output":changed_o}

large = np.array([[1000.,1001.,1002.]])
stable = softmax(large)
close("softmax ignores common score shifts",stable,softmax(large-1000))
check("stable softmax is finite",np.isfinite(stable).all())
examples["stable_softmax"] = {"scores":large,"weights":stable}

allowed = np.array([[True,True,False]])
masked_o,masked_a,_ = attention(lab_q,lab_k,lab_v,allowed)
zero_score = softmax(np.where(allowed,lab_s,0))
post_without_renorm = lab_a*allowed
close("masked weights sum to one",masked_a.sum(axis=-1),[1])
close("forbidden key receives exactly zero",masked_a[:,2],[0])
check("zeroing raw score still gives forbidden key mass",zero_score[0,2]>0)
close("post-mask renormalization recovers the allowed softmax",
      post_without_renorm/post_without_renorm.sum(axis=-1,keepdims=True),masked_a)
examples["mask"] = {"allowed":allowed,"correct_weights":masked_a,
    "correct_output":masked_o,"zero_raw_score_weights":zero_score,
    "zero_after_softmax_without_renormalization":post_without_renorm,
    "unnormalized_sum":post_without_renorm.sum()}

tokens = ["I","saw-verb","a","saw-noun"]
word_x = np.array([[1.,0.],[0.,1.],[1.,1.],[0.,1.]])
base_o,base_a,_ = attention(word_x,word_x,word_x)
p = np.array([2,0,3,1])
permuted_o,permuted_a,_ = attention(word_x[p],word_x[p],word_x[p])
close("token permutation moves output rows",permuted_o,base_o[p])
close("token permutation moves both attention axes",permuted_a,base_a[p][:,p])
close("mean pooling is permutation invariant",permuted_o.mean(0),base_o.mean(0))
examples["permutation"] = {"permutation":p,"output":base_o,
    "permuted_output":permuted_o,"mean_pooled":base_o.mean(0)}

position = np.array([[0.,0.],[1.,0.],[0.,1.],[-1.,0.]])
positioned = word_x+position
pos_o,pos_a,_ = attention(positioned,positioned,positioned)
close("identical word queries have identical output without positions",base_o[1],base_o[3])
check("different positions separate the two saw outputs",
      np.max(np.abs(pos_o[1]-pos_o[3]))>0.1)
examples["same_word_positions"] = {"tokens":tokens,"word_vectors":word_x,
    "position_vectors":position,"unpositioned_weights":base_a,
    "unpositioned_outputs":base_o,"positioned_weights":pos_a,
    "positioned_outputs":pos_o}

# Each projection has [output, input] shape. Splitting output columns gives heads.
hx = np.array([[1.,0.,1.,0.],[0.,1.,0.,1.],[1.,1.,-1.,1.]])
h_wq = np.eye(4)
h_wk = np.array([[1.,0.,0.,0.],[0.,1.,0.,0.],
                 [0.,0.,0.,1.],[0.,0.,1.,0.]])
h_wv = np.diag([1.,2.,3.,4.])
h_wo = np.array([[1.,0.,1.,0.],[0.,1.,0.,1.],
                 [1.,0.,-1.,0.],[0.,1.,0.,-1.]])
hq,hk,hv = hx@h_wq.T,hx@h_wk.T,hx@h_wv.T
head_outputs,head_weights = [],[]
for head in range(2):
    sl = slice(2*head,2*head+2)
    head_o,head_a,_ = attention(hq[:,sl],hk[:,sl],hv[:,sl])
    head_outputs.append(head_o)
    head_weights.append(head_a)
concat = np.concatenate(head_outputs,axis=-1)
mha_o = concat@h_wo.T
qh,kh,vh = [z.reshape(3,2,2).transpose(1,0,2) for z in (hq,hk,hv)]
batched_a = softmax(qh@kh.transpose(0,2,1)/math.sqrt(2))
batched_heads = batched_a@vh
batched_o = batched_heads.transpose(1,0,2).reshape(3,4)@h_wo.T
close("separate heads equal reshape plus batched attention",mha_o,batched_o)
examples["multihead"] = {"input":hx,"Wq":h_wq,"Wk":h_wk,"Wv":h_wv,
    "Wo":h_wo,"head_weights":head_weights,"head_outputs":head_outputs,
    "concatenated":concat,"projected_output":mha_o,
    "batched_max_error":np.max(np.abs(mha_o-batched_o))}

# One-query training calculation: hold K,V fixed, update the query projection.
target = np.array([[0.,2.]])
d_o = lab_o-target
loss_before = .5*np.sum(d_o*d_o)
d_a = d_o@lab_v.T
d_s = lab_a*(d_a-np.sum(lab_a*d_a,axis=-1,keepdims=True))
d_q = d_s@lab_k/math.sqrt(2)
h = 1e-6
finite = np.zeros_like(lab_q)
for j in range(2):
    plus,minus = lab_q.copy(),lab_q.copy()
    plus[0,j] += h
    minus[0,j] -= h
    op=attention(plus,lab_k,lab_v)[0]
    om=attention(minus,lab_k,lab_v)[0]
    finite[0,j]=(.5*np.sum((op-target)**2)-.5*np.sum((om-target)**2))/(2*h)
close("analytic query gradient agrees with finite differences",d_q,finite,1e-9)
eta=.5
trained_q=lab_q-eta*d_q
trained_o,trained_a,_=attention(trained_q,lab_k,lab_v)
loss_after=.5*np.sum((trained_o-target)**2)
check("query gradient step lowers this example loss",loss_after<loss_before)
examples["gradient"] = {"target":target,"d_output":d_o,"d_weights":d_a,
    "d_scores":d_s,"d_query":d_q,"finite_difference":finite,
    "max_gradient_error":np.max(np.abs(d_q-finite)),"learning_rate":eta,
    "query_after":trained_q,"weights_after":trained_a,"output_after":trained_o,
    "loss_before":loss_before,"loss_after":loss_after}

sr,window,hop=16000,400,160
frame_counts={str(seconds):(seconds*sr-window)//hop+1 for seconds in (1,10)}
check("one second without padding gives 98 frames",frame_counts["1"]==98)
check("ten seconds without padding gives 998 frames",frame_counts["10"]==998)
n,radius=1000,50
local_pairs=sum(min(n-1,i+radius)-max(0,i-radius)+1 for i in range(n))
check("local pair count includes truncated boundaries",local_pairs==98450)
examples["speech_window"]={"sample_rate":sr,"window_samples":window,
    "hop_samples":hop,"no_padding_frame_counts":frame_counts,
    "illustrative_sequence_length":n,"radius":radius,"local_pairs":local_pairs,
    "dense_pairs":n*n,"local_fraction":local_pairs/(n*n)}

height=width=224
patch=16
pixels=height*width
patch_tokens=(height//patch)*(width//patch)
with_cls=patch_tokens+1
examples["image_patches"]={"image_shape":[height,width,3],"patch_shape":[patch,patch,3],
    "flattened_patch_width":patch*patch*3,"patch_tokens":patch_tokens,
    "tokens_with_cls":with_cls,"pixel_attention_pairs":pixels*pixels,
    "patch_with_cls_attention_pairs":with_cls*with_cls,
    "pixel_float32_score_GiB":pixels*pixels*4/(1024**3)}
check("224 square image gives 196 patches of 16 square pixels",patch_tokens==196)

neighborhood=np.array([[1.],[3.],[2.]])
offset_mask=np.eye(3,dtype=bool)
heads=softmax(np.zeros((3,3)),offset_mask)@neighborhood
kernel=np.array([[1.,-2.,1.]])
conv_like=kernel@heads
close("three offset heads implement the chosen three-tap filter",conv_like,[[-3]])
examples["convolution_construction"]={"neighborhood":neighborhood,
    "three_head_weights":offset_mask.astype(float),"head_values":heads,
    "output_projection":kernel,"output":conv_like,
    "single_head_identity_value_range":[1,3]}

graph_mask=np.array([[1,1,0],[1,1,1],[0,1,1]],dtype=bool)
graph_weights=softmax(np.zeros((3,3)),graph_mask)
graph_v=np.array([[1.],[2.],[9.]])
layer1=graph_weights@graph_v
layer2=graph_weights@layer1
changed_graph_v=np.array([[1.],[2.],[99.]])
changed_l1=graph_weights@changed_graph_v
changed_l2=graph_weights@changed_l1
close("one layer cannot carry node 3 to node 1",layer1[0],changed_l1[0])
close("two layers carry the two-hop contribution",changed_l2[0]-layer2[0],[15])
gp=np.array([2,0,1])
permuted_mask=graph_mask[gp][:,gp]
permuted_graph_a=softmax(np.zeros((3,3)),permuted_mask)
close("joint graph and feature relabeling preserves outputs",
      permuted_graph_a@graph_v[gp],layer1[gp])
examples["graph"]={"mask":graph_mask,"weights":graph_weights,"values":graph_v,
    "layer1":layer1,"layer2":layer2,"node3_changed_to":99,
    "changed_layer1":changed_l1,"changed_layer2":changed_l2,
    "two_hop_weights":graph_weights@graph_weights,"nonzero_edges_with_self":int(graph_mask.sum())}

d,heads_count=64,8
examples["cost_and_parameters"]={"model_width":d,"head_count":heads_count,
    "head_width":d//heads_count,"QKV_and_output_weights":4*d*d,
    "QKV_and_output_biases":4*d,"total_with_bias":4*d*d+4*d,
    "64_tokens_single_head_scores":64**2,"256_tokens_single_head_scores":256**2,
    "1024_tokens_single_head_scores":1024**2}

def jsonable(value):
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,np.generic): return value.item()
    if isinstance(value,dict): return {k:jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [jsonable(v) for v in value]
    return value

report={"experiment":"attention_examples","precision":"float64","example_groups":len(examples),
        "checks_passed":len(checks),"checks":checks,"examples":jsonable(examples)}
(OUT/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"groups":len(examples),"checks_passed":len(checks),
    "loss_before":loss_before,"loss_after":loss_after,
    "gradient_max_error":float(np.max(np.abs(d_q-finite))),
    "output":"experiments/output/attention/results.json"}))
