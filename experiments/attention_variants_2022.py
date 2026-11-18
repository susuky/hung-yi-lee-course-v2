from pathlib import Path
import json, math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/attention-variants-2022"
FIG = ROOT / "assets/experiments/attention-variants-2022"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})
torch.set_default_dtype(torch.float64)

def softmax(x, axis=-1):
    z = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return z / z.sum(axis=axis, keepdims=True)

def sparse_attention(q, k, v, mask):
    """Compute only admitted Q-K pairs; expand weights solely for the figure."""
    n = len(q)
    weights = np.zeros((n, len(k)))
    output = np.zeros((n, v.shape[1]))
    pairs = 0
    for i in range(n):
        js = np.flatnonzero(mask[i])
        a = softmax(q[i] @ k[js].T / math.sqrt(k.shape[1]))
        weights[i, js] = a
        output[i] = a @ v[js]
        pairs += len(js)
    return weights, output, pairs

def phi(x):
    return np.where(x > 0, x + 1, np.exp(x))

def save_fig(fig, name):
    path = FIG / (name + ".webp")
    from PIL import Image
    import io
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=150, bbox_inches=None)
    b.seek(0)
    Image.open(b).convert("RGB").save(path, "WEBP", quality=94)
    plt.close(fig)
    return {"path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "width": Image.open(path).width, "height": Image.open(path).height}

def jsonable(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, list): return [jsonable(v) for v in x]
    return x

K = np.array([[1,0],[0,1],[1,1],[-1,1],[-1,0],[0,-1],[1,-1],[-1,-1]], float)
Q = math.sqrt(2) * K
V = np.arange(1,9, dtype=float).reshape(8,1)
i, j = np.indices((8,8))
qcolors = np.array(["r","y","r","p","g","g","g","p"])
kcolors = np.array(["p","r","g","g","r","y","r","y"])
masks = {
    "Full": np.ones((8,8), bool),
    "Block (b=2)": i//2 == j//2,
    "Sliding (r=1)": abs(i-j) <= 1,
    "Stride (s=3)": (i-j)%3 == 0,
    "Global (g=2)": (i < 2) | (j < 2),
    "Clusters": qcolors[:,None] == kcolors[None,:],
}
sparse = {}
for name, mask in masks.items():
    a, y, pairs = sparse_attention(Q,K,V,mask)
    sparse[name] = {"mask": mask.astype(int), "weights": a, "output": y[:,0],
                    "pairs": pairs, "row5_indices": np.flatnonzero(mask[4])+1}
fig, axs = plt.subplots(2,3,figsize=(12,8),layout="constrained")
for ax,(name,data) in zip(axs.flat,sparse.items()):
    ax.imshow(data["weights"],vmin=0,vmax=1,cmap="Blues")
    ax.set_xticks(range(8),range(1,9));ax.set_yticks(range(8),range(1,9))
    ax.set_xlabel("Key j");ax.set_ylabel("Query i")
    ax.set_title(f'{name}: {data["pairs"]} pairs')
    for r in range(8):
        for c in range(8):
            if data["mask"][r,c]:
                a=data["weights"][r,c]
                ax.text(c,r,f"{a:.2f}",ha="center",va="center",fontsize=8,
                        color="white" if a>.58 else "#172b4d")
fig.suptitle("Same Q, K, V; softmax uses only the admitted keys",fontsize=15)
figures=[save_fig(fig,"six-patterns")]

# A single global token; all ordinary tokens read themselves and that global token.
star=np.eye(8,dtype=bool);star[0,:]=True;star[:,0]=True
P=star/star.sum(axis=1,keepdims=True)
h0=np.array([0,8,0,0,0,0,0,0.],float)
h1=P@h0;h2=P@h1
fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
for ax,h,label in zip(axs,[h0,h1,h2],["Input","After one layer","After two layers"]):
    ax.bar(range(1,9),h,color=["#d06f26"]+["#377bba"]*7)
    ax.set_xticks(range(1,9));ax.set_ylim(0,9);ax.set_title(label)
    for pos,val in enumerate(h,1):ax.text(pos,val+.12,f"{val:g}",ha="center")
    ax.set_xlabel("Token (1 is global)")
axs[0].set_ylabel("Signal")
figures.append(save_fig(fig,"global-two-layers"))

# Two blocks of four, with a differentiable soft doubly-stochastic block map.
def sinkhorn(logits, rounds=10):
    z=torch.exp(logits)
    for _ in range(rounds):
        z=z/z.sum(dim=1,keepdim=True)
        z=z/z.sum(dim=0,keepdim=True)
    return z

qt=torch.tensor(Q);kt=torch.tensor(K);vt=torch.tensor(V)
raw=torch.tensor([[math.log(4),0.],[0.,math.log(4)]],requires_grad=True)
def sorted_branch(logits):
    R=sinkhorn(logits)
    sk=(R@kt.reshape(2,8)).reshape(8,2)
    sv=(R@vt.reshape(2,4)).reshape(8,1)
    out=[]
    for row in range(8):
        start=(row//4)*4
        a=torch.softmax(qt[row]@sk[start:start+4].T/math.sqrt(2),dim=-1)
        out.append(a@sv[start:start+4])
    return R,sk,sv,torch.stack(out).reshape(8)
R,sk,sv,sy=sorted_branch(raw)
local_mask=i//4==j//4
local_a,local_y,_=sparse_attention(Q,K,V,local_mask)
paper_sum=sy+torch.tensor(local_y[:,0])
loss=.5*(paper_sum[4]-8.)**2
loss.backward()
grad=raw.grad.detach().numpy().copy()
newraw=raw.detach()-.2*raw.grad
newR,newK,newV,newY=sorted_branch(newraw)
new_sum=newY+torch.tensor(local_y[:,0])
sink={"raw_logits":raw.detach().numpy(),"R":R.detach().numpy(),
      "sorted_K":sk.detach().numpy(),"sorted_V":sv.detach().numpy()[:,0],
      "sorted_output":sy.detach().numpy(),"local_output":local_y[:,0],
      "paper_branch_sum":paper_sum.detach().numpy(),
      "row5_target":8.,"loss_before":loss.item(),"gradient":grad,
      "learning_rate":.2,"new_logits":newraw.numpy(),"R_after":newR.numpy(),
      "output_after":new_sum.numpy(),"loss_after":(.5*(new_sum[4]-8.)**2).item(),
      "local_dot_pairs":32,"sorted_dot_pairs":32}
fig,axs=plt.subplots(1,3,figsize=(12,4),layout="constrained")
axs[0].imshow(R.detach().numpy(),cmap="Blues",vmin=0,vmax=1)
for r in range(2):
    for c in range(2):axs[0].text(c,r,f"{R[r,c].item():.1f}",ha="center",va="center",fontsize=18)
axs[0].set_xticks([0,1],["Original block 1","Original block 2"])
axs[0].set_yticks([0,1],["Mixed block 1","Mixed block 2"])
axs[0].set_title("Soft block map R")
axs[1].plot(range(1,9),V[:,0],"o-",label="Original V")
axs[1].plot(range(1,9),sv.detach().numpy()[:,0],"s-",label="Mixed V")
axs[1].axvline(4.5,color="#999",ls=":");axs[1].legend();axs[1].set_xticks(range(1,9))
axs[1].set_title("Same R mixes K and V")
axs[2].bar(["Original-local","Sorted-local","Sum"],
           [local_y[4,0],sy[4].item(),paper_sum[4].item()],color=["#6999c9","#d49d48","#604d93"])
axs[2].set_title("Query 5: separate softmax + sum")
for x,y in enumerate([local_y[4,0],sy[4].item(),paper_sum[4].item()]):
    axs[2].text(x,y+.1,f"{y:.4f}",ha="center")
axs[2].set_ylim(0,15)
figures.append(save_fig(fig,"sinkhorn-blocks"))

# A fixed projection makes the compression calculation visible.
E=np.zeros((2,8));E[0,:4]=.25;E[1,4:]=.25
F=E.copy()
smallK=E@K;smallV=F@V
lin_a=softmax(Q@smallK.T/math.sqrt(2))
lin_y=(lin_a@smallV)[:,0]
lin={"E":E,"F":F,"compressed_K":smallK,"compressed_V":smallV[:,0],
     "weights":lin_a,"output":lin_y,"query_count":8,"compressed_slots":2,
     "attention_dot_pairs":16,"projection_MACs":48,"attention_MACs":48}

# Associativity for raw dot products, and exact reassociation of a chosen kernel.
raw_direct=(Q@K.T)@V
raw_fast=Q@(K.T@V)
PQ=phi(Q);PK=phi(K)
kernel=PQ@PK.T
kernel_a=kernel/kernel.sum(axis=1,keepdims=True)
kernel_direct=kernel_a@V
S=PK.T@V;z=PK.sum(axis=0)
kernel_fast=(PQ@S)/(PQ@z[:,None])
kernel_result={"phi_Q":PQ,"phi_K":PK,"S":S,"z":z,
               "denominator":PQ@z,"weights":kernel_a,
               "direct_output":kernel_direct[:,0],"fast_output":kernel_fast[:,0],
               "direct_fast_max_abs":np.max(abs(kernel_direct-kernel_fast)),
               "raw_output":raw_direct[:,0],"raw_fast_max_abs":np.max(abs(raw_direct-raw_fast)),
               "softmax_output":sparse["Full"]["output"]}
fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
for vals,label,style in [(sparse["Full"]["output"],"Full softmax","o-"),
                         (lin_y,"Two compressed K/V slots","s--"),
                         (kernel_fast[:,0],"ELU+1 kernel","^-.")]:
    axs[0].plot(range(1,9),vals,style,label=label)
axs[0].set_xticks(range(1,9));axs[0].set_xlabel("Query");axs[0].set_ylabel("Output")
axs[0].legend();axs[0].set_title("Same inputs, different mixing rules")
axs[1].imshow(lin_a,cmap="Blues",vmin=0,vmax=1,aspect="auto")
for r in range(8):
    for c in range(2):axs[1].text(c,r,f"{lin_a[r,c]:.4f}",ha="center",va="center",
                                color="white" if lin_a[r,c]>.58 else "#172b4d")
axs[1].set_xticks([0,1],["Slot 1","Slot 2"]);axs[1].set_yticks(range(8),range(1,9))
axs[1].set_ylabel("Query");axs[1].set_title("Linformer-style example: 8 x 2 weights")
figures.append(save_fig(fig,"compression-and-kernel"))

# Train one input-independent, per-position logit matrix on a reverse-routing task.
logits=np.zeros((8,8))
target=np.arange(7,-1,-1)
history=[]
for step in range(9):
    a=softmax(logits)
    loss=-np.log(a[np.arange(8),target]).mean()
    history.append({"step":step,"loss":loss,"correct_key_probability":a[np.arange(8),target].mean(),
                    "output":(a@V)[:,0].copy(),"logits":logits.copy()})
    if step<8:
        g=a.copy();g[np.arange(8),target]-=1;g/=8
        logits-=8*g
first=history[1]
synth={"initial_logits":history[0]["logits"],"one_step_logits":first["logits"],
       "gradient_initial":(softmax(np.zeros((8,8)))-np.eye(8)[target])/8,
       "learning_rate":8,"parameter_count":64,"target_indices_one_based":target+1,
       "history":history,"final_weights":softmax(logits),
       "fixed_same_input_independent_weights":True,
       "alternate_values":V[::-1,0],"alternate_output":(softmax(logits)@V[::-1])[:,0]}
fig,axs=plt.subplots(1,3,figsize=(12,4),layout="constrained")
for ax,step in zip(axs[:2],[0,8]):
    w=softmax(history[step]["logits"])
    ax.imshow(w,vmin=0,vmax=1,cmap="Blues")
    ax.set_xticks(range(8),range(1,9));ax.set_yticks(range(8),range(1,9))
    ax.set_xlabel("Source position");ax.set_ylabel("Output position")
    ax.set_title(f"Step {step}: target is the anti-diagonal")
axs[2].plot([r["step"] for r in history],[r["loss"] for r in history],"o-")
axs[2].set_xlabel("SGD step");axs[2].set_ylabel("Mean routing cross-entropy")
axs[2].set_title("64 position logits learn a shared rule")
figures.append(save_fig(fig,"synthesizer-training"))

# Published LRA v1 (2020-11-08), not timing measurements of this script.
lra_rows=[
("Transformer",54.39,1.4,9.48),("Local",46.06,7.4,1.37),
("Linformer",51.36,7.7,.99),("Reformer",50.67,1.1,2.28),
("Sinkhorn",51.39,5.3,1.48),("Synthesizer",52.88,1.9,6.99),
("BigBird",55.01,1.5,2.88),("Linear",50.55,7.8,1.03),
("Performer",51.41,8.,1.06)]
lra=[{"model":name,"five_task_average":score,"steps_per_second_4k":speed,
      "examples_per_second":32*speed,"peak_memory_GB_per_device":mem}
     for name,score,speed,mem in lra_rows]
fig,axs=plt.subplots(1,2,figsize=(12,5.2),layout="constrained")
names=[x[0] for x in lra_rows]
pos=np.arange(len(names))
axs[0].barh(pos,[x[2] for x in lra_rows],color="#3f7bb6")
axs[0].set_yticks(pos,names);axs[0].invert_yaxis()
axs[0].set_xlabel("Training steps / second (4K IMDb bytes)")
axs[0].set_title("LRA v1, batch size 32")
axs[1].barh(pos,[x[3] for x in lra_rows],color="#c58d32")
axs[1].set_yticks(pos,names);axs[1].invert_yaxis()
axs[1].set_xlabel("Peak memory per device (GB)")
axs[1].set_title("Same benchmark; 4 x 4 TPU v3 chips")
for ax,index in [(axs[0],2),(axs[1],3)]:
    for p,row in enumerate(lra_rows):ax.text(row[index]+.08,p,f"{row[index]:g}",va="center")
figures.append(save_fig(fig,"lra-published-efficiency"))

# Small attention-free mixing examples: the input remains content dependent.
X=np.arange(1,9,dtype=float).reshape(4,2)
fnet=np.fft.fft2(X).real
u=np.array([1.,2.,3.,4.]);v=np.array([2.,0.,1.,3.])
W=np.full((4,4),.25)
gate=W@v+np.ones(4)
gmlp=u*gate

N=4096;d=64;dv=64;w=129
budget={"N":N,"d":d,"d_v":dv,
        "full_attention_entries":N*N,
        "full_QK_plus_AV_MACs":(d+dv)*N*N,
        "raw_reassociated_MACs":2*N*d*dv,
        "window_width":w,
        "sliding_pairs_with_boundaries":N*w-(w//2)*(w//2+1),
        "image_256_squared_tokens":65536,
        "image_attention_entries":65536**2,
        "image_one_fp32_matrix_GiB":65536**2*4/2**30,
        "count_scope":"Attention pair/aggregation products; QKV projections, FFN, softmax and feature-map evaluation excluded."}
results={"inputs":{"Q":Q,"K":K,"V":V[:,0],"scaled_scores":Q@K.T/math.sqrt(2)},
         "sparse":sparse,"global_two_layers":{"transition":P,"h0":h0,"h1":h1,"h2":h2},
         "sinkhorn":sink,"linformer":lin,"kernel":kernel_result,
         "synthesizer":synth,"lra_v1":lra,"budget":budget,
         "attention_free":{"X":X,"fnet_real_fft2":fnet,"gmlp_u":u,"gmlp_v":v,
                           "gmlp_W":W,"gmlp_bias":np.ones(4),"gmlp_gate":gate,"gmlp_output":gmlp},
         "figures":figures}
(OUT/"results.json").write_text(json.dumps(jsonable(results),ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(jsonable({"sparse":{k:{"pairs":v["pairs"],"row5_output":v["output"][4]} for k,v in sparse.items()},
 "sinkhorn":sink,"linformer":lin,"kernel":kernel_result,"synth_steps":[{k:v for k,v in row.items() if k not in ["logits"]} for row in history],
 "budget":budget,"attention_free":results["attention_free"],"figures":figures}),ensure_ascii=False,indent=2))
