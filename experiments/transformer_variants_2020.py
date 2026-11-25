"""2020 Transformer variants: architecture changes that can be recomputed."""
from pathlib import Path
import json,math
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/results/transformer-variants-2020"
FIG=ROOT/"assets/experiments/transformer-variants-2020"
torch.set_num_threads(2)

def softmax(x):
    z=np.exp(x-np.max(x,axis=-1,keepdims=True))
    return z/z.sum(axis=-1,keepdims=True)

def sandwich_order(n,k):
    return "s"*k+"sf"*(n-k)+"f"*k

def parameter_counts():
    v,e,h,layers=30000,128,768,12
    full=v*h
    factorized=v*e+e*h
    torch.manual_seed(11)
    block=nn.Sequential(nn.Linear(16,32),nn.ReLU(),nn.Linear(32,16))
    shared=nn.ModuleList([block]*layers)
    separate=nn.ModuleList([nn.Sequential(nn.Linear(16,32),nn.ReLU(),nn.Linear(32,16)) for _ in range(layers)])
    x=torch.tensor([[1.0]*16])
    norms=[]
    with torch.no_grad():
        for layer in shared[:4]:
            x=x+0.1*layer(x)
            norms.append(x.norm().item())
    return {"vocab":v,"embedding":e,"hidden":h,"full_embedding":full,
            "factorized_embedding":factorized,"saved":full-factorized,
            "reduction_fraction":1-factorized/full,"ratio":full/factorized,
            "shared_12_calls_parameters":sum(p.numel() for p in shared.parameters()),
            "separate_12_layers_parameters":sum(p.numel() for p in separate.parameters()),
            "shared_repeated_output_norms":norms,
            "sandwich":[{"k":k,"order":sandwich_order(16,k),"s":sandwich_order(16,k).count("s"),"f":sandwich_order(16,k).count("f"),"matrix_parameters":16*4*1024**2+16*8*1024**2} for k in [0,1,6,15]]}

def order_example():
    x=np.array([[-1.,2.],[3.,-2.]])
    mix=np.array([[.8,.2],[.3,.7]])
    w=np.array([[1.,-.5],[.25,1.]])
    def s(z):return z+mix@z
    def f(z):return z+np.maximum(0,z@w)
    return {"x":x.tolist(),"s_then_f":f(s(x)).tolist(),"f_then_s":s(f(x)).tolist(),
            "max_difference":float(np.abs(f(s(x))-s(f(x))).max())}

def halting_trace():
    # Given probabilities expose only ACT's stopping/remainder bookkeeping.
    probabilities=np.array([[.6,.2,.1],[.5,.4,.2],[0.,.5,.3],[0.,0.,.5]])
    cumulative=np.zeros(3)
    updates=np.zeros(3,dtype=int)
    rows=[]
    for step,p in enumerate(probabilities,1):
        active=cumulative<.99
        newly=active & ((cumulative+p)>.99)
        weight=np.where(newly,1-cumulative,np.where(active,p,0))
        cumulative+=weight
        updates+=active
        rows.append({"step":step,"predicted_p":p.tolist(),"effective_weight":weight.tolist(),
                     "cumulative":cumulative.copy().tolist(),"updates":updates.copy().tolist()})
    return {"threshold":.99,"rows":rows,"final_updates":updates.tolist()}

def perfect_shuffle(x,inverse=False):
    n=len(x)
    if inverse:
        return np.concatenate((x[0::2],x[1::2]),axis=0)
    return np.stack((x[:n//2],x[n//2:]),axis=1).reshape(x.shape)

def routing_trace(n=8):
    dependencies=np.eye(n,dtype=bool)
    trace=[]
    for stage in range(int(math.log2(n))):
        mixed=dependencies.reshape(n//2,2,n).any(axis=1)
        dependencies=np.repeat(mixed,2,axis=0)
        trace.append(dependencies.astype(int).tolist())
        if stage+1<int(math.log2(n)):
            dependencies=perfect_shuffle(dependencies)
    return {"input":list(range(1,n+1)),"one_shuffle":perfect_shuffle(np.arange(1,n+1)).tolist(),
            "inverse_restores":perfect_shuffle(perfect_shuffle(np.arange(1,n+1)),True).tolist(),
            "dependency_matrices":trace,"reachable_per_output":[sum(row) for row in trace[-1]],
            "benes_switch_stages":2*int(math.log2(n))-1,
            "two_block_rse_switch_stages":2*(2*int(math.log2(n))-2)+1}

class ResidualSwitch(nn.Module):
    def __init__(self,m=4):
        super().__init__()
        self.z=nn.Linear(2*m,4*m,bias=False)
        self.norm=nn.LayerNorm(4*m,elementwise_affine=False)
        self.w=nn.Linear(4*m,2*m)
        self.s=nn.Parameter(torch.full((2*m,),math.log(.9/.1)))
        self.h=.25*math.sqrt(1-.9**2)
    def forward(self,x):
        c=self.w(torch.nn.functional.gelu(self.norm(self.z(x))))
        return self.s.sigmoid()*x+self.h*c

def residual_example():
    torch.manual_seed(19)
    module=ResidualSwitch()
    x=torch.arange(8,dtype=torch.float32).reshape(1,8)/10
    with torch.no_grad():y=module(x)
    return {"input_pair":x.reshape(2,4).tolist(),"output_pair":y.reshape(2,4).tolist(),
            "parameters":sum(p.numel() for p in module.parameters()),"residual_scale":.9,
            "branch_scale":module.h,"contains_swapHalf":False}

def bucket_example():
    # Bucket IDs are supplied, not generated: this exercise studies sorting/masking.
    q=np.array([[1.,.0],[.1,1.],[.9,.1],[-1.,0.],[.0,.9],[-.9,.1]])
    k=q/np.linalg.norm(q,axis=1,keepdims=True)
    v=np.arange(12,dtype=float).reshape(6,2)
    buckets=np.array([0,1,0,2,1,2])
    order=np.argsort(buckets,kind="stable")
    sorted_q,sorted_k,sorted_v=q[order],k[order],v[order]
    same=buckets[order,None]==buckets[order][None,:]
    old_positions=order
    causal=old_positions[None,:]<=old_positions[:,None]
    allowed=same&causal
    weights=softmax(np.where(allowed,sorted_q@sorted_k.T/math.sqrt(2),-np.inf))
    sorted_out=weights@sorted_v
    restored=np.empty_like(sorted_out);restored[order]=sorted_out
    full=softmax(np.where(np.arange(6)[None,:]<=np.arange(6)[:,None],q@k.T/math.sqrt(2),-np.inf))@v
    return {"given_bucket_ids":buckets.tolist(),"sort_indices_zero_based":order.tolist(),
            "sorted_original_positions":old_positions.tolist(),"allowed":allowed.astype(int).tolist(),
            "sorted_weights":weights.tolist(),"restored_output":restored.tolist(),"full_causal_output":full.tolist(),
            "max_output_difference":float(np.abs(restored-full).max()),
            "note":"Teaching example: given buckets, exact same-bucket attention, self allowed. Full Reformer also chunks, uses multiple rounds, masks self except when no other valid key, and combines repeated candidates."}

def reversible_example():
    torch.manual_seed(29)
    f=nn.Sequential(nn.Linear(4,7),nn.Tanh(),nn.Linear(7,4)).double()
    g=nn.Sequential(nn.Linear(4,6),nn.ReLU(),nn.Linear(6,4)).double()
    x1=torch.randn(2,4,dtype=torch.float64)
    x2=torch.randn(2,4,dtype=torch.float64)
    with torch.no_grad():
        y1=x1+f(x2);y2=x2+g(y1)
        recovered_x2=y2-g(y1)
        recovered_x1=y1-f(recovered_x2)
    scalar={"x1":2,"x2":3,"F":"2*x","G":"x+1"}
    scalar["y1"]=scalar["x1"]+2*scalar["x2"]
    scalar["y2"]=scalar["x2"]+scalar["y1"]+1
    scalar["recovered_x2"]=scalar["y2"]-(scalar["y1"]+1)
    scalar["recovered_x1"]=scalar["y1"]-2*scalar["recovered_x2"]
    return {"scalar":scalar,"x1_error":(x1-recovered_x1).abs().max().item(),"x2_error":(x2-recovered_x2).abs().max().item(),
            "streams_equal":bool(torch.equal(x1,x2))}

def complexity():
    rows=[]
    for n in [4,8000,8192,32768,65536]:
        rows.append({"n":n,"dense_pairs":n*n,"one_fp32_score_matrix_MiB":n*n*4/2**20,
                     "sqrt_n_candidates_pairs":n*math.sqrt(n),"fixed_64_candidates_pairs":n*min(n,64),
                     "sorting_n_log2n":n*math.log2(n)})
    return rows

def main(verbose=True):
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    result={"date":"2026-11-20","torch":torch.__version__,"parameters":parameter_counts(),
            "order":order_example(),"halting":halting_trace(),"routing":routing_trace(),
            "residual_switch":residual_example(),"buckets":bucket_example(),"reversible":reversible_example(),
            "complexity":complexity(),"softmax_70_10_10_10":softmax(np.array([70.,10.,10.,10.])).tolist(),
            "softmax_log7_0_0_0":softmax(np.array([math.log(7),0.,0.,0.])).tolist()}
    fig,axs=plt.subplots(1,3,figsize=(12,3.5),layout="constrained")
    for i,matrix in enumerate(result["routing"]["dependency_matrices"]):
        axs[i].imshow(matrix,cmap="Blues",vmin=0,vmax=1)
        axs[i].set(title=f"After switch stage {i+1}",xlabel="Original input",ylabel="Current output",xticks=range(8),yticks=range(8))
    fig.savefig(FIG/"shuffle-connectivity.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    b=result["buckets"];axs[0].imshow(b["allowed"],cmap="Blues",vmin=0,vmax=1)
    axs[0].set(xticks=range(6),xticklabels=b["sorted_original_positions"],yticks=range(6),yticklabels=b["sorted_original_positions"],xlabel="Original key index after sorting",ylabel="Original query index after sorting",title="Same bucket + original causal order")
    counts=result["complexity"][2:]
    axs[1].plot([r["n"] for r in counts],[r["dense_pairs"] for r in counts],marker="o",label="n squared")
    axs[1].plot([r["n"] for r in counts],[r["sqrt_n_candidates_pairs"] for r in counts],marker="o",label="n sqrt(n)")
    axs[1].plot([r["n"] for r in counts],[r["fixed_64_candidates_pairs"] for r in counts],marker="o",label="64 n")
    axs[1].set(xscale="log",yscale="log",xlabel="Sequence length",ylabel="Query-key pairs",title="Query-key pair counts")
    axs[1].legend();fig.savefig(FIG/"candidates-and-cost.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    c=result["parameters"]
    axs[0].bar(["V x H","V x E + E x H"],[c["full_embedding"]/1e6,c["factorized_embedding"]/1e6],color=["#d1495b","#177e89"])
    axs[0].set(ylabel="Millions of parameters",title="Embedding factorization")
    for i,n in enumerate([c["full_embedding"],c["factorized_embedding"]]):axs[0].text(i,n/1e6+.3,f"{n:,}",ha="center")
    trace=result["halting"]["rows"]
    for j in range(3):axs[1].plot([r["step"] for r in trace],[r["cumulative"][j] for r in trace],marker="o",label=f"Position {j+1}")
    axs[1].set(xlabel="Refinement step",ylabel="Accumulated halt probability",ylim=(0,1.1),title="Given probabilities: halt bookkeeping")
    axs[1].legend();fig.savefig(FIG/"parameters-and-halting.png",dpi=160);plt.close(fig)
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    if verbose: print(json.dumps(result,ensure_ascii=False,indent=2))
    return result

if __name__=="__main__":main()
