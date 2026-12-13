"""Four-node companion to the 2020 TA GNN recordings reused in ML2022.
Run from the project root: python experiments/ta_gnn.py
The graph and spectral signal are the official slide's four-node example.
All model/kernel weights below are explicit teaching choices.
"""
from pathlib import Path
import json
import platform
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("experiments/output/ta-gnn")
ASSETS = Path("assets/experiments/ta-gnn")
OUT.mkdir(parents=True, exist_ok=True)
ASSETS.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 11, "figure.facecolor": "#faf9f5",
                     "axes.facecolor": "#faf9f5", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.facecolor": "#faf9f5"})
A = np.array([[0,1,1,0],[1,0,1,1],[1,1,0,0],[0,1,0,0]], dtype=float)
f = np.array([4,2,4,-3], dtype=float)
degree = A.sum(1)
L = np.diag(degree) - A
eigenvalues = np.array([0,1,3,4], dtype=float)
U = np.column_stack((np.ones(4)/2,
                     np.array([-1,0,-1,2])/np.sqrt(6),
                     np.array([1,0,-1,0])/np.sqrt(2),
                     np.array([-1,3,-1,-1])/np.sqrt(12)))
EDGES = [(0,1),(0,2),(1,2),(1,3)]
POS = np.array([[0.15,0.85],[1.2,0.85],[0,0],[2,0.25]])
def native(v):
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, np.generic): return v.item()
    if isinstance(v, dict): return {k:native(x) for k,x in v.items()}
    if isinstance(v, (list,tuple)): return [native(x) for x in v]
    return v

def sym_normalize(adjacency):
    with_self = adjacency + np.eye(len(adjacency))
    d = with_self.sum(1)
    return with_self / np.sqrt(d[:,None]*d[None,:]), d

def draw_signal(ax, values, title, magnitude=4):
    for a,b in EDGES:
        ax.plot(POS[[a,b],0], POS[[a,b],1], color="#546c70", linewidth=2.2, zorder=1)
    ax.scatter(POS[:,0], POS[:,1], c=values, cmap="coolwarm",
               vmin=-magnitude, vmax=magnitude, s=680, edgecolors="#303a43", linewidths=1.2,zorder=2)
    for i,(x,y) in enumerate(POS):
        ax.text(x,y,f"v{i}",ha="center",va="center",fontsize=11,color="#15222b",zorder=3)
        ax.text(x,y-0.22,f"{values[i]:.3f}",ha="center",va="top",fontsize=10,color="#15222b")
    ax.set_title(title,fontsize=12,pad=13)
    ax.set(xlim=(-.4,2.4),ylim=(-.45,1.25),aspect="equal")
    ax.axis("off")

def run_math():
    P = A/degree[:,None]
    h0 = .5*f
    h1 = f + 2*A@h0
    pseudo = np.column_stack((np.full(3,1/np.sqrt(3)),1/np.sqrt(degree[[0,2,3]])))
    mu = np.array([1/np.sqrt(3),1/np.sqrt(2)])
    gaussian = np.exp(-.5*np.sum(((pseudo-mu)/.25)**2,axis=1))
    # Single GAT head: W=1, a_left=a_right=.5, LeakyReLU slope=.2.
    z = f.copy()
    raw = .5*z[:,None]+.5*z[None,:]
    energies = np.where(raw>=0,raw,.2*raw)
    mask = (A+np.eye(4)).astype(bool)
    alpha = np.zeros_like(A)
    for i in range(4):
        ex = np.exp(energies[i,mask[i]])
        alpha[i,mask[i]]=ex/ex.sum()
    transformed = lambda values: np.array([[1,x,x*x] for x in values]).sum(0)
    coeff = U.T@f
    lowpass_gains = np.array([1,.5,0,0])
    lowpass = U@(lowpass_gains*coeff)
    scaled = 2*L/eigenvalues[-1]-np.eye(4)
    cheb_vectors = [f,scaled@f]
    cheb_vectors.append(2*scaled@cheb_vectors[-1]-cheb_vectors[-2])
    theta = np.array([.5,-.4,.1])
    cheb_output = np.column_stack(cheb_vectors)@theta
    scaled_freq = 2*eigenvalues/eigenvalues[-1]-1
    cheb_gains = theta[0]+theta[1]*scaled_freq+theta[2]*(2*scaled_freq**2-1)
    cheb_spectral = U@(cheb_gains*coeff)
    S,dtilde = sym_normalize(A)
    R = (A+np.eye(4))/dtilde[:,None]
    order = np.array([2,0,3,1])
    perm_S,_ = sym_normalize(A[np.ix_(order,order)])
    perm_output=perm_S@f[order]
    unit = np.sqrt(dtilde)/np.sqrt(dtilde.sum())
    limit = unit*(unit@f)
    depth_values=[]
    for depth in [0,1,2,4,8,16,32,64]:
        value=np.linalg.matrix_power(S,depth)@f
        depth_values.append({"depth":depth,"values":value,
                             "degree_scaled":value/np.sqrt(dtilde),
                             "distance_to_limit":np.linalg.norm(value-limit)})
    Adrop=A.copy()
    Adrop[1,3]=Adrop[3,1]=0
    Sdrop,ddrop=sym_normalize(Adrop)
    multiX=np.column_stack((f,np.ones(4)))
    W0=np.array([[.5,.2,1.0],[.3,.7,.1]])
    W1=np.array([[-.4,.1,.2],[.1,-.2,.3]])
    W2=np.array([[.1,.2,-.1],[0,.1,.2]])
    multi_out=multiX@W0+(scaled@multiX)@W1+(2*scaled@scaled@multiX-multiX)@W2
    results={
        "graph":{"A":A,"degree":degree,"L":L,"f":f,"edges":EDGES},
        "nn4g":{"h0":h0,"h1":h1,"layer_means":[h0.mean(),h1.mean()],
                 "readout_weights":[1,2],"readout":h0.mean()+2*h1.mean()},
        "dcnn":{"P":P,"P_f":P@f,"P2":P@P,"P2_f":P@P@f,
                "hop_mix_weights":[.5,.3,.2],"hop_mix":.5*f+.3*P@f+.2*P@P@f},
        "monet":{"center":1,"neighbors":[0,2,3],"pseudo_coordinates":pseudo,
                 "mu":mu,"sigma_diagonal":[.25**2,.25**2],
                 "weights":gaussian,"weighted_sum":gaussian@f[[0,2,3]]},
        "graphsage":{"center":1,"self":f[1],"neighbors":f[[0,2,3]],
                      "mean":f[[0,2,3]].mean(),
                      "concatenation":[f[1],f[[0,2,3]].mean()],
                      "max_pool_phi_x_negx":np.maximum(np.column_stack((f[[0,2,3]],-f[[0,2,3]])),0).max(0)},
        "gat":{"projected":z,"energies":energies,"mask":mask,"alpha":alpha,"output":alpha@z},
        "gin":{"count_collision":{"multisets":[[1,1],[1]],"sum":[2,1],"mean":[1,1],"max":[1,1]},
               "raw_sum_collision":{"multisets":[[1,3],[2,2]],"raw_sum":[4,4],
                                     "embedded_sums":[transformed([1,3]),transformed([2,2])]}},
        "spectral":{"eigenvalues":eigenvalues,"U":U,"coefficients":coeff,
                    "reconstruction":U@coeff,"signal_energy":f@f,
                    "laplacian_energy":f@L@f,
                    "edge_squared_differences":[(f[i]-f[j])**2 for i,j in EDGES],
                    "Lf":L@f,"L2":L@L,"L2f":L@L@f,"lowpass_gains":lowpass_gains,"lowpass":lowpass},
        "cheb":{"scaled_L":scaled,"vectors":cheb_vectors,"theta":theta,
                "gains":cheb_gains,"output":cheb_output,
                "spectral_output":cheb_spectral,
                "difference_norm":np.linalg.norm(cheb_output-cheb_spectral),
                "multichannel_X":multiX,"multichannel_W":[W0,W1,W2],"multichannel_output":multi_out,
                "multichannel_parameters":18},
        "gcn":{"degree_with_self":dtilde,"S":S,"row_sums":S.sum(1),"S_f":S@f,
               "row_mean_operator":R,"row_mean_f":R@f,
               "before_renormalization":np.eye(4)+A/np.sqrt(degree[:,None]*degree[None,:]),
               "permutation":order,"permuted_output":perm_output,"expected_permuted_output":(S@f)[order],
               "readout_sum_original":(S@f).sum(),"readout_sum_permuted":perm_output.sum()},
        "oversmoothing":{"unit_stationary":unit,"limit":limit,
                          "scaled_limit":(unit@f)/np.sqrt(dtilde.sum()),
                          "operator_eigenvalues":np.linalg.eigvalsh(S),
                          "depths":depth_values},
        "dropedge":{"removed_edge":[1,3],"A":Adrop,"degree_with_self":ddrop,"S":Sdrop,"output":Sdrop@f},
        "hypergcn":{"hyperedge":[0,1,3],"signal":[4,2,-3],"extreme_pair":[0,3],
                    "mediator":1,"pairwise_edges":[[0,3],[0,1],[3,1]],"weights":[1/3,1/3,1/3]},
        "syntax_gate":{"messages":[3,-1,2],"sigmoid_logits":[np.log(4),-np.log(4),0],
                       "gates":[.8,.2,.5],"weighted_sum_before_relu":.8*3+.2*(-1)+.5*2}
    }
    return results

def train_small_gcn():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    S,_=sym_normalize(A)
    operator=torch.tensor(S)
    X=torch.tensor([[1,0],[1,0],[1,0],[1,1]],dtype=torch.float64)
    y=torch.tensor([0,1,0,1],dtype=torch.long)
    train_mask=torch.tensor([True,True,False,False])
    class TinyGCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.first=nn.Linear(2,8)
            self.second=nn.Linear(8,2)
        def forward(self,features):
            hidden=torch.relu(self.first(operator@features))
            return self.second(operator@hidden)
    model=TinyGCN()
    optim=torch.optim.Adam(model.parameters(),lr=.02)
    first_params=torch.cat([p.detach().flatten().clone() for p in model.parameters()])
    history=[]
    for step in range(201):
        logits=model(X)
        loss=nn.functional.cross_entropy(logits[train_mask],y[train_mask])
        history.append(float(loss.detach()))
        if step==200: break
        optim.zero_grad()
        loss.backward()
        optim.step()
    optim.zero_grad()
    logits=model(X)
    logits.retain_grad()
    loss=nn.functional.cross_entropy(logits[train_mask],y[train_mask])
    loss.backward()
    with torch.no_grad():
        probs=logits.softmax(dim=1).numpy()
        current=torch.cat([p.flatten() for p in model.parameters()])
        changes=float(torch.linalg.vector_norm(current-first_params))
    return {"seed":7,"steps":200,"learning_rate":.02,"hidden_width":8,
            "dtype":"float64","parameter_count":sum(p.numel() for p in model.parameters()),
            "X":X.numpy(),"labels":y.numpy(),"train_mask":train_mask.numpy(),
            "train_indices":[0,1],"heldout_indices":[2,3],"losses":history,
            "initial_loss":history[0],"final_loss":history[-1],
            "probabilities":probs,"predictions":probs.argmax(1),
            "logit_gradient_norms":torch.linalg.vector_norm(logits.grad,dim=1).numpy(),
            "parameter_change_norm":changes,
            "parameter_shapes":{name:list(p.shape) for name,p in model.named_parameters()}}

def make_plots(r):
    fig,axes=plt.subplots(2,3,figsize=(12.8,7.6),layout="constrained")
    vals=[f,U[:,0],U[:,1],U[:,2],U[:,3],np.array(r["spectral"]["lowpass"])]
    titles=["Original f","Mode 0: lambda = 0","Mode 1: lambda = 1",
            "Mode 2: lambda = 3","Mode 3: lambda = 4","Low-pass output"]
    for ax,value,title in zip(axes.flat,vals,titles):
        draw_signal(ax,value,title,magnitude=4 if "f"==title[-1:] or "output" in title else 1)
    fig.suptitle("Same edges, different graph signals",fontsize=17)
    fig.savefig(ASSETS/"spectral-components.png",dpi=140);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.8),layout="constrained")
    alpha=np.array(r["gat"]["alpha"])
    im=axes[0].imshow(alpha,cmap="Blues",vmin=0,vmax=1)
    for i in range(4):
        for j in range(4):
            axes[0].text(j,i,f"{alpha[i,j]:.3f}",ha="center",va="center",color="#15222b")
    axes[0].set(xticks=range(4),yticks=range(4),xlabel="Sending node j",ylabel="Receiving node i",title="GAT attention weights")
    fig.colorbar(im,ax=axes[0],shrink=.8)
    axes[1].bar(np.arange(4)-.18,f,.36,label="Input",color="#c56b51")
    axes[1].bar(np.arange(4)+.18,r["gat"]["output"],.36,label="One GAT head",color="#347f86")
    axes[1].axhline(0,color="#52616b",linewidth=.8)
    axes[1].set(xticks=range(4),xlabel="Node",ylabel="Signal",title="Weighted neighbor messages")
    axes[1].legend()
    fig.savefig(ASSETS/"attention.png",dpi=140);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    S=np.array(r["gcn"]["S"])
    im=axes[0].imshow(S,cmap="Blues",vmin=0,vmax=.5)
    for i in range(4):
        for j in range(4):
            axes[0].text(j,i,f"{S[i,j]:.3f}",ha="center",va="center",color="white" if S[i,j]>.35 else "#15222b")
    axes[0].set(xticks=range(4),yticks=range(4),xlabel="Source node j",ylabel="Destination node i",title="Symmetric normalization S")
    fig.colorbar(im,ax=axes[0],shrink=.8)
    axes[1].bar(np.arange(4)-.18,r["gcn"]["S_f"],.36,label="Symmetric S f",color="#347f86")
    axes[1].bar(np.arange(4)+.18,r["gcn"]["row_mean_f"],.36,label="Row mean R f",color="#c56b51")
    axes[1].axhline(0,color="#52616b",linewidth=.8)
    axes[1].set(xticks=range(4),xlabel="Node",ylabel="Output",title="The degree factors change the answer")
    axes[1].legend()
    fig.savefig(ASSETS/"gcn-normalization.png",dpi=140);plt.close(fig)
    S=np.array(r["gcn"]["S"]);d=np.array(r["gcn"]["degree_with_self"])
    history=np.array([np.linalg.matrix_power(S,k)@f for k in range(33)])
    limit=np.array(r["oversmoothing"]["limit"])
    fig,axes=plt.subplots(1,3,figsize=(14,4.4),layout="constrained")
    for i in range(4):
        axes[0].plot(history[:,i],label=f"v{i}")
        axes[1].plot(history[:,i]/np.sqrt(d[i]),label=f"v{i}")
    axes[0].set(title="Raw node values",xlabel="Number of S multiplications",ylabel="Value")
    axes[1].set(title="Divide by sqrt(degree + 1)",xlabel="Number of S multiplications",ylabel="Scaled value")
    axes[1].axhline(r["oversmoothing"]["scaled_limit"],color="black",linestyle="--",linewidth=1,label="Limit")
    axes[0].legend();axes[1].legend()
    residual=np.linalg.norm(history-limit,axis=1)
    axes[2].semilogy(np.arange(33),residual,color="#347f86")
    axes[2].set(title="Distance to stationary subspace",xlabel="Number of S multiplications",ylabel="Euclidean distance")
    fig.savefig(ASSETS/"oversmoothing.png",dpi=140);plt.close(fig)
    tr=r["training"]
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.8),layout="constrained")
    axes[0].plot(tr["losses"],color="#347f86")
    axes[0].set(title="Loss uses v0 and v1 labels",xlabel="Parameter updates",ylabel="Cross-entropy")
    p=np.array(tr["probabilities"])[:,1]
    axes[1].bar(range(4),p,color=["#347f86","#347f86","#c56b51","#c56b51"])
    for i,value in enumerate(p):
        axes[1].text(i,value+.025,f"{value:.3f}",ha="center")
    axes[1].set(xticks=range(4),xticklabels=["v0: train","v1: train","v2: held-out","v3: held-out"],
                ylim=(0,1.14),title="Probability of class 1",ylabel="Probability")
    fig.savefig(ASSETS/"training.png",dpi=140);plt.close(fig)

def main():
    results=run_math()
    results["training"]=train_small_gcn()
    results["environment"]={"python":platform.python_version(),"numpy":np.__version__,"torch":torch.__version__,
                             "device":"cpu","execution":"standalone Python"}
    make_plots(results)
    (OUT/"results.json").write_text(json.dumps(native(results),indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(native({k:results[k] for k in ["nn4g","dcnn","monet","graphsage","gat","spectral","cheb","gcn","oversmoothing","dropedge"]}),ensure_ascii=False))
    print("TRAINING",json.dumps(native({k:v for k,v in results["training"].items() if k!="losses"}),ensure_ascii=False))
    print("Saved 5 figures and results.json")
if __name__=="__main__":
    main()
