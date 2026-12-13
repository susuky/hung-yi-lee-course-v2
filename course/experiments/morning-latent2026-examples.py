r"""Small, inspectable MLA cache experiments. CPU only; no model download.
Run from the project root:
  .\.qa\torch-env\Scripts\python.exe experiments/morning-latent2026-examples.py
  .\.qa\torch-env\Scripts\python.exe experiments/morning-latent2026-examples.py --plots-only
The six inputs are fixed hidden vectors entering one attention layer.
"""
from pathlib import Path
import argparse
import json
import math
import platform
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/morning-latent2026"
FIG = ROOT / "assets/experiments/morning-latent2026"
DTYPE = torch.float64
EPS = 1e-6
THETA = math.pi / 4
HIDDEN = [[1,0,1,0],[0,1,1,0],[1,1,1,0],
          [1,-1,1,0],[.5,1,1,0],[-1,.5,1,0]]

def tensor(x):
    return torch.tensor(x, dtype=DTYPE)

def plain(x):
    if isinstance(x, torch.Tensor):
        return plain(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, dict):
        return {str(k): plain(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)):
        return [plain(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x

def rms(x):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + EPS)

def rotate(x, positions, theta=THETA):
    # x: [B,S,H,2]; one frequency shared by this one rotary pair.
    a = positions.to(dtype=DTYPE).view(1,-1,1) * theta
    co,si = torch.cos(a),torch.sin(a)
    return torch.stack((x[...,0]*co-x[...,1]*si,
                        x[...,0]*si+x[...,1]*co),dim=-1)

def maxdiff(a,b):
    return float((a-b).abs().max())

class TinyMLA:
    """Two execution orders with the same fixed parameter tensors."""
    def __init__(self, mode="absorbed", scale=None, max_len=8):
        self.mode = mode
        self.scale = .5 if scale is None else scale  # 1/sqrt(2+2)
        self.max_len = max_len
        self.length = 0
        self.WD = tensor([[1,0,0,0],[0,1,0,0]])
        self.WKR = tensor([[0,0,1,0],[0,0,0,1]])
        self.WQC = tensor([[[1,0,0,0],[0,1,1,0]],
                           [[0,1,0,0],[1,0,0,0]]])
        self.WQR = tensor([[[0,0,1,0],[0,0,0,1]],
                           [[0,0,0,-1],[0,0,1,0]]])
        self.WK = tensor([[[2,0],[1,1]],[[0,1],[1,-1]]])
        self.WV = tensor([[[1,0],[0,2]],[[1,1],[1,-1]]])
        self.WO = tensor([[1,0,.5,0],[0,1,0,.5],
                          [1,0,-1,0],[0,1,0,-1]])
        if mode == "expanded":
            self.k_cache = torch.zeros((1,max_len,2,4),dtype=DTYPE)
            self.v_cache = torch.zeros((1,max_len,2,2),dtype=DTYPE)
        else:
            self.c_cache = torch.zeros((1,max_len,2),dtype=DTYPE)
            self.pe_cache = torch.zeros((1,max_len,2),dtype=DTYPE)

    def memory(self):
        if self.mode == "expanded":
            caches = {"k_cache":self.k_cache,"v_cache":self.v_cache}
        else:
            caches = {"c_cache":self.c_cache,"pe_cache":self.pe_cache}
        return {
            "buffers": {name:{"shape":list(t.shape),"element_bytes":t.element_size(),
                             "allocated_bytes":t.untyped_storage().nbytes(),
                             "prefix_numel_bytes":t[:,:self.length].numel()*t.element_size(),
                             "prefix_view_storage_bytes":t[:,:self.length].untyped_storage().nbytes()}
                        for name,t in caches.items()},
            "length":self.length,
            "allocated_bytes":sum(t.untyped_storage().nbytes() for t in caches.values()),
            "filled_prefix_bytes":sum(t[:,:self.length].numel()*t.element_size() for t in caches.values())
        }

    @torch.inference_mode()
    def forward(self, x, start_pos=0, position_start=None, mask_start=None):
        B,S,_ = x.shape
        end_pos = start_pos + S
        first_position = start_pos if position_start is None else position_start
        positions = torch.arange(first_position,first_position+S)
        raw_c = x @ self.WD.T
        c = rms(raw_c)
        qC = torch.einsum("bsd,hkd->bshk",x,self.WQC)
        qR = rotate(torch.einsum("bsd,hrd->bshr",x,self.WQR),positions)
        kR = rotate((x@self.WKR.T).unsqueeze(2),positions).squeeze(2)
        qprime = torch.einsum("bshd,hdc->bshc",qC,self.WK)
        if self.mode == "expanded":
            kC = torch.einsum("bsc,hdc->bshd",c,self.WK)
            v = torch.einsum("bsc,hdc->bshd",c,self.WV)
            self.k_cache[:,start_pos:end_pos] = torch.cat(
                (kC,kR.unsqueeze(2).expand(-1,-1,2,-1)),dim=-1)
            self.v_cache[:,start_pos:end_pos] = v
            content_scores = torch.einsum(
                "bshd,bthd->bsht",qC,self.k_cache[:,:end_pos,:,:2])
            position_scores = torch.einsum(
                "bshr,bthr->bsht",qR,self.k_cache[:,:end_pos,:,2:])
        else:
            self.c_cache[:,start_pos:end_pos] = c
            self.pe_cache[:,start_pos:end_pos] = kR
            content_scores = torch.einsum(
                "bshc,btc->bsht",qprime,self.c_cache[:,:end_pos])
            position_scores = torch.einsum(
                "bshr,btr->bsht",qR,self.pe_cache[:,:end_pos])
        raw_scores = (content_scores+position_scores)*self.scale
        first_visible_row = start_pos if mask_start is None else mask_start
        query_ids = torch.arange(first_visible_row,first_visible_row+S)
        key_ids = torch.arange(end_pos)
        allowed = key_ids[None,:] <= query_ids[:,None]
        logits = raw_scores.masked_fill(~allowed[None,:,None,:],float("-inf"))
        weights = logits.softmax(-1)
        if self.mode == "expanded":
            heads = torch.einsum("bsht,bthd->bshd",weights,self.v_cache[:,:end_pos])
            weighted_c = None
            cache_prefix = {"k":self.k_cache[:,:end_pos].clone(),
                            "v":self.v_cache[:,:end_pos].clone()}
        else:
            weighted_c = torch.einsum("bsht,btc->bshc",weights,self.c_cache[:,:end_pos])
            heads = torch.einsum("bshc,hdc->bshd",weighted_c,self.WV)
            cache_prefix = {"c":self.c_cache[:,:end_pos].clone(),
                            "rotated_key":self.pe_cache[:,:end_pos].clone()}
        y = heads.flatten(2) @ self.WO.T
        self.length = end_pos
        trace = {"start_pos":start_pos,"end_pos":end_pos,
                 "position_ids":positions,"allowed":allowed,
                 "new_raw_c":raw_c,"new_c":c,"new_rotated_key":kR,
                 "q_content":qC,"q_rotated":qR,"q_in_latent":qprime,
                 "content_scores":content_scores,"position_scores":position_scores,
                 "raw_scaled_scores":raw_scores,"masked_logits":logits,
                 "weights":weights,"weighted_latent":weighted_c,
                 "head_outputs":heads,"output":y,"cache_prefix":cache_prefix,
                 "memory":self.memory()}
        return y,trace

def run_chunks(mode, sizes, rope_shift=0, reset_rope=False,
               bad_mask=False, scale=None):
    model = TinyMLA(mode,scale=scale)
    x = tensor(HIDDEN).unsqueeze(0)
    at,ys,traces = 0,[],[]
    for size in sizes:
        pos = 0 if reset_rope else at+rope_shift
        mask_start = 0 if bad_mask and at>0 else at
        y,t = model.forward(x[:,at:at+size],at,
                            position_start=pos,mask_start=mask_start)
        ys.append(y);traces.append(t);at += size
    return torch.cat(ys,dim=1),traces,model

def history_example():
    C=tensor([[1,0],[0,1],[1,1]])
    model=TinyMLA()
    qC=tensor([[1,2],[-1,1]])
    kR=rotate(tensor([[[[1,0]],[[1,0]],[[1,0]]]]),
              torch.arange(3),math.pi/2)[0,:,0]
    qR=rotate(tensor([[[[1,0],[0,1]]]]),torch.tensor([3]),math.pi/2)[0,0]
    rows=[]
    for h in range(2):
        k=C@model.WK[h].T;v=C@model.WV[h].T
        qp=model.WK[h].T@qC[h]
        contents=k@qC[h];pos=kR@qR[h]
        logits=(contents+pos)/2
        alpha=logits.softmax(0)
        expanded=alpha@v;absorbed=model.WV[h]@(alpha@C)
        rows.append({"head":h+1,"query_latent":qp,"content_scores":contents,
                     "position_scores":pos,"logits":logits,"weights":alpha,
                     "weighted_latent":alpha@C,"output":absorbed,
                     "expanded_max_difference":maxdiff(expanded,absorbed)})
    return {"description":"Three stored history positions 0,1,2; query at 3; query KV excluded.",
            "raw_c_is_already_the_cached_latent":True,"latent":C,"key_rope":kR,"heads":rows}

def additional_examples():
    # Full RoPE around an expanded key makes the latent query depend on key position.
    W=tensor([[2],[1]]);q=tensor([1,2]);c=tensor([1,2,-1])
    def R(j):
        a=j*math.pi/2
        return tensor([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
    rotated_q=R(3)@q
    coefficients=torch.stack([(W.T@R(j).T@rotated_q).squeeze() for j in range(3)])
    correct=coefficients*c
    fixed=(W.T@rotated_q).squeeze()
    wrong=fixed*c
    # Normalization has to stay before the cached latent's linear readout.
    raw=tensor([[1,0],[0,2]]);alpha=tensor([.25,.75])
    before=alpha@rms(raw)
    after=rms((alpha@raw).unsqueeze(0))[0]
    # Three independent linear KV coordinates cannot all fit a rank-2 linear map.
    M=torch.diag(tensor([3,2,1]))
    U,S,Vh=torch.linalg.svd(M,full_matrices=False)
    M2=(U[:,:2]*S[:2])@Vh[:2]
    hidden=tensor([[1,0,0],[0,0,1]])
    full_kv=hidden@M.T;approx_kv=hidden@M2.T
    query=tensor([1,0])
    scores=full_kv[:,:2]@query/math.sqrt(2)
    attn=scores.softmax(0)
    full_value=attn@full_kv[:,2]
    approx_value=attn@approx_kv[:,2]
    # Reproduce only the source's mask broadcasting operation, on small CPU tensors.
    try:
        source_mask=torch.full((2,2),float("-inf")).triu_(1)
        torch.zeros((1,2,2,5))+source_mask.unsqueeze(1)
        mask_error=None
    except RuntimeError as e:
        mask_error=str(e)
    return {
        "rope_absorption":{"W_key":W,"raw_query":q,"rotated_query":rotated_q,
                           "key_positions":[0,1,2],"query_position":3,"latents":c,
                           "per_key_latent_query":coefficients,"correct_scores":correct,
                           "single_fixed_latent_query":fixed,"wrong_scores":wrong},
        "normalization_order":{"raw_latents":raw,"weights":alpha,"normalized_latents":rms(raw),
                               "normalize_then_weight":before,"weight_then_normalize":after,
                               "max_difference":maxdiff(before,after),"epsilon":EPS},
        "rank_limit":{"joint_KV_map":M,"rank":int(torch.linalg.matrix_rank(M)),
                      "singular_values":S,"rank2_map":M2,
                      "rank2_factor_up":U[:,:2]*S[:2],"rank2_factor_down":Vh[:2],
                      "frobenius_error":float(torch.linalg.matrix_norm(M-M2)),
                      "hidden":hidden,"full_KV":full_kv,"rank2_KV":approx_kv,
                      "query":query,"attention_weights":attn,
                      "full_output":full_value,"rank2_output":approx_value},
        "source_square_mask_operation":{"source_mask_shape":[2,2],"scores_shape":[1,2,2,5],
                                        "operation_error":mask_error,
                                        "scope":"CPU execution of the mask addition only; official model not loaded."}
    }

def capacity_examples():
    H,r,k,p,v,L,T,E=128,512,128,64,128,61,8192,2
    ordinary=16*(128+128)
    return {
        "intro":{"layers":32,"tokens":8192,"heads":16,"content_key_dim":128,
                 "value_dim":128,"latent_dim":512,"rope_dim":64,"element_bytes":2,
                 "ordinary_MHA_bytes":32*8192*ordinary*2,
                 "expanded_MLA_bytes":32*8192*16*(128+64+128)*2,
                 "latent_only_bytes":32*8192*512*2,
                 "latent_plus_rope_bytes":32*8192*(512+64)*2},
        "config_671B":{"heads":H,"latent_dim":r,"content_key_dim":k,"rope_dim":p,
                       "value_dim":v,"layers":L,"tokens":T,"cache_element_bytes":E,
                       "weight_dtype_in_config":"fp8",
                       "generate_default_dtype":"bfloat16",
                       "expanded_numbers_per_token_layer":H*(k+p+v),
                       "compact_numbers_per_token_layer":r+p,
                       "expanded_bytes_one_sequence":L*T*H*(k+p+v)*E,
                       "compact_bytes_one_sequence":L*T*(r+p)*E,
                       "compact_MiB_one_sequence":L*T*(r+p)*E/(2**20),
                       "cache_number_ratio":H*(k+p+v)/(r+p),
                       "max_batch_default":8,"max_seq_default":16384,
                       "compact_bytes_default_allocation_all_layers":8*16384*L*(r+p)*E,
                       "allocation_is_arithmetic_not_a_large_model_run":True},
        "history_MACs_per_token_layer":{
            "expanded":H*(k+p+v),
            "absorbed":H*(2*r+p),
            "definition":"Q dot K plus weighted V/latent per cached position, excluding softmax and projections.",
            "expanded_for_8192":T*H*(k+p+v),
            "absorbed_for_8192":T*H*(2*r+p),
            "both_current_projection_MACs":H*r*(k+v),
            "current_projection_scope":"Expanded new K/V versus absorbed query and final value projection; same k=v.",
            "runtime_is_not_measured":True}
    }

def execute():
    torch.set_num_threads(2)
    x=tensor(HIDDEN).unsqueeze(0)
    full_e,te,me=run_chunks("expanded",[6])
    full_a,ta,ma=run_chunks("absorbed",[6])
    stream_e,tse,_=run_chunks("expanded",[1]*6)
    stream_a,tsa,_=run_chunks("absorbed",[1]*6)
    chunk_e,tce,_=run_chunks("expanded",[3,2,1])
    chunk_a,tca,_=run_chunks("absorbed",[3,2,1])
    shifted,ts,_=run_chunks("absorbed",[3,2,1],rope_shift=7)
    bad_rope,tbr,_=run_chunks("absorbed",[3,2,1],reset_rope=True)
    bad_scale,tbs,_=run_chunks("absorbed",[6],scale=1/math.sqrt(2))
    bad_mask,tbm,_=run_chunks("absorbed",[3,2,1],bad_mask=True)
    cases={"expanded_stream":stream_e,"absorbed_full":full_a,"absorbed_stream":stream_a,
           "expanded_chunk":chunk_e,"absorbed_chunk":chunk_a,"all_positions_shifted_7":shifted}
    comparisons={name:maxdiff(full_e,y) for name,y in cases.items()}
    old=history_example()
    result={
        "environment":{"python":platform.python_version(),"torch":torch.__version__,
                       "numpy":np.__version__,"device":"cpu","dtype":"float64","threads":2},
        "configuration":{"batch":1,"sequence_length":6,"max_cache_length":8,"input_dim":4,
                         "heads":2,"latent_dim":2,"content_key_dim":2,"rotary_dim":2,
                         "value_dim":2,"theta_radians":THETA,"rms_epsilon":EPS,
                         "scale":.5,"positions":[0,1,2,3,4,5],"includes_current_key":True,
                         "query_projection":"Direct fixed map, q_lora_rank=0",
                         "normalization_weight":[1,1],"hidden_inputs":x,
                         "task":"Compare attention feature outputs; no vocabulary head or training."},
        "parameters":{"W_down":ma.WD,"W_key_rope":ma.WKR,"W_query_content":ma.WQC,
                      "W_query_rope":ma.WQR,"W_key_heads":ma.WK,"W_value_heads":ma.WV,
                      "W_output":ma.WO},
        "history_example":old,
        "equivalence_max_absolute_errors":comparisons,
        "expanded_full":{"output":full_e,"traces":te},
        "absorbed_full":{"output":full_a,"traces":ta},
        "expanded_stream":{"output":stream_e,"traces":tse},
        "absorbed_stream":{"output":stream_a,"traces":tsa},
        "expanded_chunks":{"sizes":[3,2,1],"output":chunk_e,"traces":tce},
        "absorbed_chunks":{"sizes":[3,2,1],"output":chunk_a,"traces":tca},
        "shifted_positions":{"offset":7,"output":shifted,"traces":ts},
        "failure_cases":{
            "reset_chunk_rope":{"output":bad_rope,"traces":tbr,"max_output_difference":maxdiff(full_e,bad_rope)},
            "scale_by_sqrt_latent":{"output":bad_scale,"traces":tbs,"max_output_difference":maxdiff(full_e,bad_scale)},
            "left_aligned_chunk_mask":{"output":bad_mask,"traces":tbm,"max_output_difference":maxdiff(full_e,bad_mask)}
        },
        "memory":{"expanded":me.memory(),"absorbed":ma.memory(),
                  "growth":[{"length":i+1,"expanded":tse[i]["memory"],"absorbed":tsa[i]["memory"]}
                            for i in range(6)]},
        "additional":additional_examples(),
        "capacity":capacity_examples()
    }
    return plain(result)

def setup_plot():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "figure.facecolor":"white","savefig.facecolor":"white"})
    FIG.mkdir(parents=True,exist_ok=True)

def save(fig,name):
    fig.savefig(FIG/name,dpi=160,bbox_inches="tight")
    plt.close(fig)

def matrix(ax,A,title,xlabels=None,ylabels=None,vmin=None,vmax=None,cmap="RdBu_r",
           fmt=".2f"):
    A=np.array(A,dtype=float)
    im=ax.imshow(A,cmap=cmap,vmin=vmin,vmax=vmax,aspect="auto")
    ax.set_title(title,pad=12)
    ax.set_xticks(range(A.shape[1]),xlabels if xlabels is not None else range(A.shape[1]))
    ax.set_yticks(range(A.shape[0]),ylabels if ylabels is not None else range(A.shape[0]))
    for (i,j),z in np.ndenumerate(A):
        if np.isfinite(z):
            color="white" if abs(z)>max(abs(im.get_clim()[0]),abs(im.get_clim()[1]))*.65 else "#17202b"
            ax.text(j,i,format(z,fmt),ha="center",va="center",color=color,fontsize=10)
    return im

def plots(r):
    setup_plot()
    blue,orange,green,red="#176b88","#cf8a37","#548b69","#b34c48"
    full=r["absorbed_full"]["traces"][0]
    newc=np.array(full["new_c"])[0]
    raw=np.array(full["new_raw_c"])[0]
    fig,axs=plt.subplots(1,2,figsize=(10,5),layout="constrained")
    matrix(axs[0],raw,"Raw down-projection",["c0","c1"],range(6),-1.5,1.5)
    im=matrix(axs[1],newc,"RMSNorm result stored in cache",["c0","c1"],range(6),-1.5,1.5)
    axs[0].set_ylabel("Input position");axs[1].set_ylabel("Input position")
    fig.colorbar(im,ax=axs,shrink=.7,label="Coordinate value")
    save(fig,"normalized-latents.png")


    history=r["history_example"]
    alphas=np.array([row["weights"] for row in history["heads"]])
    C=np.array(history["latent"]);WV=np.array(r["parameters"]["W_value_heads"])
    expanded=np.stack([alphas[h]@(C@WV[h].T) for h in range(2)]).ravel()
    absorbed=np.array([row["output"] for row in history["heads"]]).ravel()
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    xx=np.arange(3)
    axs[0].bar(xx-.18,alphas[0],.34,label="Head 1",color=blue)
    axs[0].bar(xx+.18,alphas[1],.34,label="Head 2",color=orange)
    axs[0].set(xticks=xx,xlabel="History position",ylabel="Attention weight",
               title="Two heads read the same three latents",ylim=(0,.95))
    axs[0].legend(frameon=False)
    xx=np.arange(4)
    b1=axs[1].bar(xx-.18,expanded,.34,label="Expand K/V first",color=blue)
    b2=axs[1].bar(xx+.18,absorbed,.34,label="Absorb projections",color=orange)
    axs[1].set(xticks=xx,xticklabels=["H1:0","H1:1","H2:0","H2:1"],ylabel="Head output",
               title="Both paths produce the same features",ylim=(0,1.9))
    axs[1].bar_label(b2,fmt="%.4f",padding=3,fontsize=10)
    axs[1].legend(frameon=False)
    save(fig,"history-two-heads.png")

    weights=np.array(full["weights"])[0]
    fig,axs=plt.subplots(1,2,figsize=(11,5),layout="constrained")
    for h in range(2):
        A=weights[:,h].copy()
        A[np.triu_indices(6,1)]=np.nan
        cmap=plt.colormaps["Blues"].copy();cmap.set_bad("#e5e7eb")
        im=matrix(axs[h],A,f"Head {h+1}: same six cached latents",
                  range(6),range(6),0,1,cmap,".3f")
        axs[h].set(xlabel="Key position",ylabel="Query position")
    fig.colorbar(im,ax=axs,shrink=.7,label="Attention weight")
    save(fig,"causal-weights.png")

    mem=r["memory"]["growth"]
    fig,ax=plt.subplots(figsize=(9,4.7),layout="constrained")
    for name,col,label in [("expanded",orange,"Expanded K/V"),("absorbed",blue,"Latent + position key")]:
        ys=[a[name]["filled_prefix_bytes"] for a in mem]
        ax.plot(range(1,7),ys,"o-",color=col,lw=2,label=f"{label}: filled prefix")
        allocated=mem[-1][name]["allocated_bytes"]
        ax.axhline(allocated,color=col,ls="--",lw=1.5,label=f"{label}: allocated {allocated} B")
        for t,y in enumerate(ys,1):ax.annotate(str(y),(t,y),xytext=(0,7),textcoords="offset points",ha="center",fontsize=9)
    ax.set(xlabel="Number of cached positions",ylabel="Bytes (float64, one layer)",
           xticks=range(1,7),ylim=(0,870),title="Eight slots allocated; six positions have been filled")
    ax.legend(loc="upper left",frameon=False,fontsize=9,ncol=2)
    save(fig,"cache-growth.png")

    e=np.array(r["expanded_full"]["output"])[0]
    a=np.array(r["absorbed_stream"]["output"])[0]
    bound=float(np.abs(e).max())
    fig,axs=plt.subplots(1,2,figsize=(11,5),layout="constrained")
    matrix(axs[0],e,"Expanded: full causal prefill",range(4),range(6),-bound,bound,fmt=".3f")
    im=matrix(axs[1],a,"Absorbed: six one-token calls",range(4),range(6),-bound,bound,fmt=".3f")
    for ax in axs:ax.set(xlabel="Output coordinate after Wo",ylabel="Query position")
    fig.colorbar(im,ax=axs,shrink=.7)
    save(fig,"decode-equivalence.png")

    correct=np.array(r["absorbed_chunks"]["traces"][1]["allowed"]).astype(int)
    bad=np.array(r["failure_cases"]["left_aligned_chunk_mask"]["traces"][1]["allowed"]).astype(int)
    fig,axs=plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
    cmap=ListedColormap(["#eef1f5",blue])
    for ax,A,title in zip(axs,[correct,bad],["Use absolute query positions 3, 4","Wrong: restart query rows at 0, 1"]):
        matrix(ax,A,title,range(5),[3,4],0,1,cmap,".0f")
        ax.set(xlabel="Key position (five cached keys)",ylabel="Actual query position")
    save(fig,"chunk-mask.png")

    good=r["absorbed_chunks"]["traces"][1]
    bad=r["failure_cases"]["reset_chunk_rope"]["traces"][1]
    gp=np.array(good["position_scores"])[0,0,0,:4]
    bp=np.array(bad["position_scores"])[0,0,0,:4]
    ga=np.array(good["weights"])[0,0,0,:4]
    ba=np.array(bad["weights"])[0,0,0,:4]
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    xx=np.arange(4)
    for ax,v1,v2,title in [(axs[0],gp,bp,"Position score only, query at 3"),
                           (axs[1],ga,ba,"Final attention after content + position")]:
        ax.bar(xx-.17,v1,.32,color=blue,label="Correct positions")
        ax.bar(xx+.17,v2,.32,color=orange,label="New chunk restarts at zero")
        ax.set(xticks=xx,xlabel="Key position",title=title)
        ax.axhline(0,color="#666",lw=.7)
    axs[0].set_ylabel("Rotated query dot rotated key");axs[1].set_ylabel("Attention weight, head 1")
    hh,ll=axs[0].get_legend_handles_labels()
    fig.legend(hh,ll,loc="lower center",bbox_to_anchor=(.5,-.06),frameon=False,ncol=2,fontsize=10)
    save(fig,"rope-offset.png")

    fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
    cases=[("Correct",e[3],blue)]
    for name,label,col in [("reset_chunk_rope","Reset RoPE",orange),
                           ("scale_by_sqrt_latent","Scale by sqrt(2)",green),
                           ("left_aligned_chunk_mask","Left-aligned mask",red)]:
        vals=np.array(r["failure_cases"][name]["output"])[0,3]
        cases.append((label,vals,col))
    for i,(label,vals,col) in enumerate(cases):
        ax.bar(np.arange(4)+(i-1.5)*.19,vals,width=.18,color=col,label=label)
    ax.set(xticks=range(4),xlabel="Output coordinate after Wo",ylabel="Feature value",
           title="The same query at position 3, with one implementation change")
    ax.axhline(0,color="#777",lw=.7)
    ax.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.15))
    save(fig,"failure-outputs.png")

    rr=r["additional"]["rope_absorption"]
    fig,axs=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    xx=np.arange(3)
    axs[0].bar(xx-.16,rr["per_key_latent_query"],.3,label="Required coefficient",color=blue)
    axs[0].bar(xx+.16,[rr["single_fixed_latent_query"]]*3,.3,label="One fixed coefficient",color=orange)
    axs[0].set(title="Expanded key carries full RoPE",ylabel="Latent-query coefficient")
    axs[1].bar(xx-.16,rr["correct_scores"],.3,label="Rotate each expanded key",color=blue)
    axs[1].bar(xx+.16,rr["wrong_scores"],.3,label="Use one fixed query",color=orange)
    axs[1].set(title="Latents = [1, 2, -1]",ylabel="Unscaled score")
    for ax in axs:
        ax.set(xticks=xx,xlabel="Historical key position")
        ax.axhline(0,color="#777",lw=.7)
        ax.legend(frameon=False,fontsize=9,loc="upper center",bbox_to_anchor=(.5,-.15))
    save(fig,"rope-absorption.png")

    rr=r["additional"]["rank_limit"]
    A=np.array(rr["joint_KV_map"]);B=np.array(rr["rank2_map"])
    fig,axs=plt.subplots(1,3,figsize=(11,3.8),layout="constrained")
    for ax,M,title in zip(axs,[A,B,A-B],["Original joint KV map, rank 3","Best rank-2 linear map","Lost direction"]):
        matrix(ax,M,title,["h0","h1","h2"],["K0","K1","V0"],0,3,"Blues",".0f")
    save(fig,"rank-limit.png")

    cap=r["capacity"]["config_671B"];mac=r["capacity"]["history_MACs_per_token_layer"]
    fig,axs=plt.subplots(1,2,figsize=(10,4.8),layout="constrained")
    series=[([cap["expanded_numbers_per_token_layer"],cap["compact_numbers_per_token_layer"]],
              "Stored numbers per token and layer","Cache elements"),
            ([mac["expanded"],mac["absorbed"]],"History-dependent dot products","MACs per historical position")]
    for ax,(vals,title,label) in zip(axs,series):
        bars=ax.bar(["Expanded","Absorbed"],vals,color=[orange,blue],width=.6)
        for b,y in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,y+max(vals)*.025,f"{y:,}",ha="center",fontsize=11)
        ax.set(title=title,ylabel=label,ylim=(0,max(vals)*1.2))
        ax.ticklabel_format(axis="y",style="plain")
    fig.suptitle("Reference formulas: H=128, r=512, key=128+64, value=128",fontsize=13)
    save(fig,"cache-and-macs.png")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--plots-only",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.plots_only:
        result=json.loads((OUT/"results.json").read_text(encoding="utf-8"))
    else:
        result=execute()
        (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    plots(result)
    print(json.dumps({
        "equivalence":result["equivalence_max_absolute_errors"],
        "failures":{k:v["max_output_difference"] for k,v in result["failure_cases"].items()},
        "allocated_bytes":{k:result["memory"][k]["allocated_bytes"] for k in ["expanded","absorbed"]},
        "results":str(OUT/"results.json"),"figures":[p.name for p in sorted(FIG.glob("*.png"))]
    },indent=2))
