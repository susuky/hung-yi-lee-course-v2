"""Small, reproducible calculations for the FlashAttention illustrated lesson.
Run with: .qa/torch-env/Scripts/python.exe experiments/flash_attention_walkthrough.py
"""
from pathlib import Path
import json
import math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont("C:/Windows/Fonts/msjh.ttc")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/flash-attention-walkthrough"
FIG = ROOT / "assets/illustrations/flash-attention"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)

def softmax(s):
    e = np.exp(s - np.max(s, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def online_row(scores, values, block):
    m, l = -np.inf, 0.0
    u = np.zeros(values.shape[1], dtype=np.float64)
    trace = []
    for start in range(0, len(scores), block):
        s, v = scores[start:start+block], values[start:start+block]
        new_m = max(m, float(s.max()))
        alpha = float(np.exp(m-new_m))
        weights = np.exp(s-new_m)
        l = alpha*l + weights.sum()
        u = alpha*u + weights @ v
        m = new_m
        trace.append(dict(start=start, stop=start+len(s), m=m, alpha=alpha,
                          l=float(l), u=u.tolist(), o=(u/l).tolist()))
    return u/l, trace

def tiled_forward(q, k, v, br=2, bc=2):
    """Square causal attention, without dropout. Each tile has local scores."""
    n, d = q.shape
    out = np.zeros((n, v.shape[1]), dtype=np.float64)
    lse = np.zeros(n, dtype=np.float64)
    trace = []
    for i in range(0, n, br):
        qi = q[i:i+br]
        m = np.full(len(qi), -np.inf)
        l = np.zeros(len(qi))
        u = np.zeros((len(qi), v.shape[1]))
        for j in range(0, n, bc):
            kj, vj = k[j:j+bc], v[j:j+bc]
            score = qi @ kj.T / math.sqrt(d)
            valid = np.arange(j, j+len(kj))[None, :] <= np.arange(i, i+len(qi))[:, None]
            score = np.where(valid, score, -np.inf)
            active = np.any(valid, axis=1)
            if not np.any(active):
                continue
            new_m = np.maximum(m[active], score[active].max(axis=1))
            alpha = np.exp(m[active]-new_m)
            p = np.exp(score[active]-new_m[:, None])
            l[active] = alpha*l[active]+p.sum(axis=1)
            u[active] = alpha[:, None]*u[active]+p@vj
            m[active] = new_m
            trace.append(dict(query_rows=[i, i+len(qi)], key_rows=[j,j+len(kj)],
                              m=m.tolist(), l=l.tolist(), u=u.tolist()))
        out[i:i+len(qi)] = u/l[:, None]
        lse[i:i+len(qi)] = m+np.log(l)
    return out, lse, trace

def tiled_backward(q, k, v, out, lse, grad_out, br=2, bc=2):
    """Recompute local probabilities from saved row log-normalizers."""
    n, d = q.shape
    dq, dk, dv = np.zeros_like(q), np.zeros_like(k), np.zeros_like(v)
    row_dot = (grad_out*out).sum(axis=1)
    for i in range(0, n, br):
        qi, gi = q[i:i+br], grad_out[i:i+br]
        for j in range(0, n, bc):
            kj, vj = k[j:j+bc], v[j:j+bc]
            score = qi@kj.T/math.sqrt(d)
            valid = np.arange(j,j+len(kj))[None,:] <= np.arange(i,i+len(qi))[:,None]
            p = np.exp(np.where(valid, score, -np.inf)-lse[i:i+len(qi),None])
            dp = gi@vj.T
            ds = p*(dp-row_dot[i:i+len(qi),None])
            dq[i:i+len(qi)] += ds@kj/math.sqrt(d)
            dk[j:j+len(kj)] += ds.T@qi/math.sqrt(d)
            dv[j:j+len(vj)] += p.T@gi
    return dq, dk, dv, row_dot

scores = np.log(np.array([1.,2.,4.,8.]))
values = np.array([[2.,0.],[0.,1.],[1.,3.],[4.,-1.]])
weights = softmax(scores)
reference = weights@values
hand, trace = online_row(scores, values, 2)
local = [softmax(scores[:2])@values[:2], softmax(scores[2:])@values[2:]]
partitions = []
for block in (1,2,3,4):
    got, _ = online_row(scores, values, block)
    partitions.append(dict(block=block, output=got.tolist(),
                           max_error=float(np.max(np.abs(got-reference)))))
shifted, _ = online_row(scores+1000., values, 2)
reversed_out, _ = online_row(scores[::-1], values[::-1], 2)
# A one-row backward calculation can be followed exactly as fractions.
g = np.array([1.,-2.])
dp = values@g
D = float(g@reference)
ds = weights*(dp-D)
row_dv = weights[:,None]*g[None,:]

q = np.array([[1.,0.],[0.,1.],[1.,1.],[-1.,1.]])
k = np.array([[1.,0.],[0.,1.],[1.,1.],[-1.,0.]])
v = values.copy()
mask = np.tri(4, dtype=bool)
score = q@k.T/math.sqrt(2)
masked = np.where(mask,score,-np.inf)
p = softmax(masked)
dense = p@v
blocked, lse, tiles = tiled_forward(q,k,v)
grad_out = np.array([[.2,-.4],[1.,.5],[-.3,.7],[.6,-.2]])
dq, dk, dv, row_dot = tiled_backward(q,k,v,blocked,lse,grad_out)
tq,tk,tv = [torch.tensor(x,dtype=torch.float64,requires_grad=True) for x in (q,k,v)]
tp = torch.softmax((tq@tk.T/math.sqrt(2)).masked_fill(~torch.tensor(mask),-torch.inf),dim=-1)
to = tp@tv
loss = (to*torch.tensor(grad_out,dtype=torch.float64)).sum()
loss.backward()
auto = [x.grad.detach().numpy() for x in (tq,tk,tv)]
gradient_errors = {name:float(np.max(np.abs(a-b))) for name,a,b in zip(("dQ","dK","dV"),(dq,dk,dv),auto)}

memory = []
for n in (4096,8192,16384,32768):
    memory.append(dict(tokens=n,score_matrix_bytes=n*n*2,
                       two_dense_matrices_bytes=2*n*n*2,
                       q_k_v_output_bytes=4*n*64*2,
                       m_l_fp32_bytes=2*n*4))
tile_budget = {"query_fp16":32*64*2, "key_value_fp16":2*64*64*2,
               "numerator_fp32":32*64*4,"score_or_weight_fp32":32*64*4,
               "max_and_denominator_fp32":2*32*4}
tile_budget["total_bytes"] = sum(tile_budget.values())
amdahl = [dict(attention_fraction=f, attention_speedup=8,
               total_time_fraction=1-f+f/8, total_speedup=1/(1-f+f/8))
          for f in (.2,.5,.8,1.)]
result = dict(
    scope="Deterministic mathematical teaching examples; CPU float64; causal matrix example has no dropout.",
    runtime=dict(numpy=np.__version__,torch=torch.__version__,device="cpu",dtype="float64"),
    hand=dict(scores=scores.tolist(),exp_ratios=[1,2,4,8],values=values.tolist(),
              probabilities=weights.tolist(),output=hand.tolist(),trace=trace,
              local_outputs=[x.tolist() for x in local],wrong_equal_block_average=np.mean(local,axis=0).tolist(),
              block_probability_mass=[.2,.8],partitions=partitions,
              shifted_by_1000=shifted.tolist(),reversed_order=reversed_out.tolist(),
              upstream=g.tolist(),dP=dp.tolist(),row_dot=D,dS=ds.tolist(),dV=row_dv.tolist()),
    causal_matrix=dict(q=q.tolist(),k=k.tolist(),v=v.tolist(),
                       scores=[[float(score[i,j]) if mask[i,j] else None for j in range(4)] for i in range(4)],
                       probabilities=p.tolist(),dense_output=dense.tolist(),
                       tiled_output=blocked.tolist(),row_lse=lse.tolist(),
                       forward_max_error=float(np.max(np.abs(blocked-dense))),
                       tiles=tiles,upstream=grad_out.tolist(),loss=float(loss.detach()),
                       row_dot=row_dot.tolist(),dQ=dq.tolist(),dK=dk.tolist(),dV=dv.tolist(),
                       autograd_gradients={name:a.tolist() for name,a in zip(("dQ","dK","dV"),auto)},
                       backward_max_errors=gradient_errors),
    memory=dict(assumptions="One attention head; d=64; Q/K/V/O and dense S/P use two bytes per scalar; m/l use four bytes.",
                rows=memory,tile_budget=tile_budget),
    amdahl=amdahl)
(OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

plt.rcParams.update({"font.family":font_manager.FontProperties(fname="C:/Windows/Fonts/msjh.ttc").get_name(),"font.size":12,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(1,2,figsize=(12,4.8),gridspec_kw={"width_ratios":[1,1.35]})
ax[0].bar(["位置 1","位置 2","位置 3","位置 4"],weights,color=["#25828a","#25828a","#c97937","#c97937"])
for x,y,label in zip(range(4),weights,["1/15","2/15","4/15","8/15"]):ax[0].text(x,y+.015,label,ha="center")
ax[0].set_ylim(0,.65);ax[0].set_ylabel("最後分到的注意力權重");ax[0].set_title("兩塊分別占總權重的 20% 與 80%")
ax[1].axis("off")
table=ax[1].table(cellText=[["處理第一塊","ln 2","3/2","[1, 1]"],
                            ["舊狀態乘上 1/4","ln 8","3/8","[1/4, 1/4]"],
                            ["加入第二塊","ln 8","15/8","[19/4, 3/4]"]],
                 colLabels=["處理進度","m","l","u"],loc="center",cellLoc="center",
                 colWidths=[.40,.15,.15,.30])
table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,2.1)
ax[1].set_title("最大值從 ln 2 變成 ln 8，舊貢獻縮為 1/4")
ax[1].text(.5,.17,"輸出 = u / l = [38/15, 2/5]",ha="center",transform=ax[1].transAxes,fontsize=14)
fig.tight_layout();fig.savefig(FIG/"online-rescaling.png",dpi=160);plt.close(fig)

fig,axs=plt.subplots(1,3,figsize=(12,4.8),gridspec_kw={"width_ratios":[1,1,0.8]})
for ax,arr,title in [(axs[0],np.where(mask,score,np.nan),r"縮放後的分數：$QK^{T}/\sqrt{2}$"),
                     (axs[1],p,"因果遮罩後的注意力權重")]:
    ax.imshow(np.ma.masked_invalid(arr),cmap="Blues")
    for i in range(4):
        for j in range(4):
            text="遮住" if not mask[i,j] else f"{arr[i,j]:.3f}"
            ax.text(j,i,text,ha="center",va="center",fontsize=9,color="white" if mask[i,j] and arr[i,j]>.7 else "#263745")
    ax.axhline(1.5,color="#c97937",linewidth=2);ax.axvline(1.5,color="#c97937",linewidth=2)
    ax.set_xticks(range(4),[1,2,3,4]);ax.set_yticks(range(4),[1,2,3,4]);ax.set_xlabel("Key 的位置");ax.set_ylabel("Query 的位置");ax.set_title(title,fontsize=11)
axs[2].axis("off")
table=axs[2].table(cellText=[[str(i+1),f"{row[0]:.6f}",f"{row[1]:.6f}"] for i,row in enumerate(blocked)],
                    colLabels=["Query","輸出 1","輸出 2"],loc="center",cellLoc="center")
table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,1.9)
axs[2].set_title("每次處理 2 × 2 格得到的輸出",fontsize=11)
fig.tight_layout();fig.savefig(FIG/"causal-tiles.png",dpi=160);plt.close(fig)

fig,axs=plt.subplots(2,2,figsize=(10,7))
for ax,arr,title in zip(axs.flat,[grad_out,dq,dk,dv],["傳入的輸出梯度 dO","分塊重算的 dQ","分塊重算的 dK","分塊重算的 dV"]):
    lim=max(float(np.abs(arr).max()),.1)
    ax.imshow(arr,cmap="RdBu",vmin=-lim,vmax=lim,aspect="auto")
    for i in range(4):
        for j in range(2):
            ax.text(j,i,f"{arr[i,j]:.6f}",ha="center",va="center",color="white" if abs(arr[i,j])>.7*lim else "#172331")
    ax.set_xticks([0,1],["維度 1","維度 2"]);ax.set_yticks(range(4),["第 1 列","第 2 列","第 3 列","第 4 列"]);ax.set_title(title)
fig.tight_layout();fig.savefig(FIG/"recomputed-gradients.png",dpi=160);plt.close(fig)
print(json.dumps({"hand_output":hand.tolist(),"matrix_output":blocked.tolist(),
                  "forward_error":result["causal_matrix"]["forward_max_error"],
                  "gradient_errors":gradient_errors,"results":str(OUT/"results.json"),
                  "figures":[str(p) for p in FIG.glob("*.png")]},ensure_ascii=False))
