"""Arithmetic examples for the 2021 network compression decision lesson.
Run from the project root: .venv/Scripts/python.exe experiments/network_compression_decisions_2021.py
All examples are constructed teaching data; counts omit bias, activation and pooling arithmetic.
"""
import json, math
from pathlib import Path

def mv(w,x):
    return [sum(a*b for a,b in zip(row,x)) for row in w]
def softmax(z,t=1.0):
    a=[math.exp((v-max(z))/t) for v in z]
    return [v/sum(a) for v in a]
def ce(q,p):
    return -sum(a*math.log(b) for a,b in zip(q,p))
def cost(conv_params,fc_params):
    return {"parameters":conv_params+fc_params,"weight_bytes_fp32":4*(conv_params+fc_params),
            "macs":784*conv_params+fc_params}

w1=[[1,0,-1],[0,1,1],[1,1,0],[-1,0,2]]
w2=[[1,2,-1,3],[2,-1,1,1]]
x=[1,2,3]; keep=[0,2]
h=[max(0,a) for a in mv(w1,x)]
maskh=[a if i in keep else 0 for i,a in enumerate(h)]
small1=[w1[i] for i in keep]
small2=[[r[i] for i in keep] for r in w2]
smallh=[max(0,a) for a in mv(small1,x)]
out={"structured_pruning":{"x":x,"hidden":h,"original_output":mv(w2,h),
      "masked_output":mv(w2,maskh),"compact_output":mv(small2,smallh),
      "weights_before":20,"weights_after":10},
     "iterative_pruning":{"survival_after_5_rounds_10_percent":.9**5,
                          "removed_fraction":1-.9**5}}
wi=[-.1,1.,-1.];wf=[.4,-.9,-2.]
out["scores"]={"initial":wi,"final":wf,"large_final":[abs(w) for w in wf],
               "magnitude_increase":[abs(b)-abs(a) for a,b in zip(wi,wf)],
               "movement":[abs(b-a) for a,b in zip(wi,wf)]}
n=100000;nnz=10000;rows=1000
out["sparse_storage"]={"dense_fp32_bytes":4*n,
 "values_and_int32_column_indices_bytes":8*nnz,"int32_row_pointers_bytes":4*(rows+1),
 "csr_total_bytes":8*nnz+4*(rows+1),
 "break_even_nonzero_fraction":(4*n-4*(rows+1))/(8*n)}
q=[.7,.2,.1];p=[.6,.3,.1]
out["distillation"]={"teacher":q,"student":p,"cross_entropy":ce(q,p),
                    "gradient_logits_T1":[b-a for a,b in zip(q,p)],
                    "temperature_100":softmax([100,10,1],100)}
prob_a=[.9,.1];prob_b=[.6,.4]
avg=[(a+b)/2 for a,b in zip(prob_a,prob_b)]
geo=[math.sqrt(a*b) for a,b in zip(prob_a,prob_b)]
out["ensemble"]={"probability_average":avg,
 "softmax_of_mean_log_probabilities":[v/sum(geo) for v in geo]}
weights=[.5,1.3,4.3,-.1,.1,-.2,-1.2,.3,1.,3.,-.4,.1,-.5,-.1,-3.4,-5.]
# Assignment shown by the original slide's colors: blue, green, yellow, orange.
groups=[1,2,2,0,1,0,0,1,1,2,0,1,0,0,3,3]
centers=[-.4,.4,2.9,-4.2]
recon=[centers[i] for i in groups]
counts=[groups.count(i) for i in range(4)]
out["slide_codebook"]={"counts_yellow_blue_green_orange":counts,
 "means_from_colors":[sum(v for v,g in zip(weights,groups) if g==k)/counts[k] for k in range(4)],
 "slide_centers":centers,"original_bits":16*32,"index_bits":16*2,"center_bits":4*32,
 "encoded_bits_without_headers":16*2+4*32,
 "reconstruction_mse":sum((a-b)**2 for a,b in zip(weights,recon))/16}
# Prefix code for an independent 8/4/2/2 frequency example.
out["huffman"]={"frequencies":[8,4,2,2],"codes":["0","10","110","111"],
 "fixed_length_bits":32,"prefix_code_bits":8+4*2+2*3+2*3,
 "mean_bits_per_index":(8+4*2+2*3+2*3)/16}
shadow=.12;trace=[]
for i in range(5):
    before=shadow
    binary=1 if shadow>=0 else -1
    shadow=max(-1,min(1,shadow-.05))
    trace.append({"step":i+1,"shadow_before":round(before,4),"forward_weight":binary,
                  "shadow_after":round(shadow,4)})
out["binary_shadow_fixed_update"]=trace
out["convolution"]={"lecture":{"standard":3*3*2*4,"depthwise":3*3*2,"pointwise":2*4,
 "ratio":(3*3*2+2*4)/(3*3*2*4)},
 "larger":{"standard":3*3*32*64,"depthwise_pointwise":3*3*32+32*64,
 "ratio":(3*3*32+32*64)/(3*3*32*64)}}
out["low_rank"]={"M":64,"N":256,"threshold_K":64*256/(64+256),
 "original":64*256,"K32":32*(64+256),"K60":60*(64+256)}
baseline=cost(9*32*64,512*128)
dw=cost(9*32+32*64,512*128)
lr=cost(9*32*64,24*(512+128))
both=cost(9*32+32*64,24*(512+128))
out["budget_model"]={"description":"Conv 32→64, 3x3 same, output 28x28; ReLU; adaptive average pool 2x4; flatten 512; linear 512→128; no biases",
 "constraints":{"parameters":20000,"macs":2000000,"weight_bytes":100000},
 "baseline":baseline,"int8_baseline":{"parameters":baseline["parameters"],
 "weight_bytes":baseline["parameters"],"macs":baseline["macs"]},
 "depthwise_only":dw,"low_rank_K24_only":lr,"depthwise_and_low_rank_K24":both}
# Constructed validation samples; the second exit's predictions are independent observations.
samples=[
 (.99,1,1),(.98,1,1),(.96,1,1),(.94,1,1),
 (.92,0,1),(.90,1,1),(.88,1,1),(.85,1,1),
 (.80,0,1),(.75,0,0),(.65,0,1),(.55,0,0)]
results=[]
for threshold in [1.01,.95,.90,.85,0]:
    early=[s[0]>=threshold for s in samples]
    correct=sum(s[1] if e else s[2] for s,e in zip(samples,early))
    results.append({"threshold":threshold,"exit_early":sum(early),"correct":correct,
     "n":len(samples),"accuracy":correct/len(samples),
     "average_cost":sum(2 if e else 10 for e in early)/len(samples)})
out["early_exit"]={"samples_confidence_early_correct_deep_correct":samples,
 "cumulative_cost":{"early":2,"deep_after_early_check":10},"results":results}
out["width"]={"full_standard_params":9*32*64,"half_both_channels":9*16*32,
 "quarter_ratio":(9*16*32)/(9*32*64),
 "full_depthwise_params":9*32,"half_depthwise_params":9*16}
path=Path("experiments/output/network-compression-decisions-2021/results.json")
path.parent.mkdir(parents=True,exist_ok=True)
path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(out,ensure_ascii=False,indent=2))
