"""Numerical examples for Lee's Neighbor Embedding lecture."""
from pathlib import Path
import json, math
import numpy as np
import torch
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
from sklearn.datasets import make_s_curve, load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import LocallyLinearEmbedding, TSNE
from sklearn.metrics.pairwise import euclidean_distances
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=dict(seed=202311,curve_samples=600,neighbors=12,digits_per_class=60,
             perplexity=30,tsne_iterations=1000,toy_perplexity=1.8)

def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def nearest(x,k=10):
    d=cdist(x,x,metric="sqeuclidean")
    np.fill_diagonal(d,np.inf)
    return np.argsort(d,axis=1)[:,:k]

def retention(a,b):
    return sum(len(set(x)&set(y)) for x,y in zip(a,b))/a.size

def conditional_probabilities(x,perplexity):
    d=euclidean_distances(x,squared=True)
    p=np.zeros_like(d,dtype=float)
    sigmas=[]
    for i in range(len(x)):
        others=np.arange(len(x))!=i
        distances=d[i,others]
        beta,lower,upper=1.,0.,float("inf")
        for _ in range(80):
            weights=np.exp(-beta*distances)
            row=weights/weights.sum()
            entropy=-sum(v*math.log(v) for v in row if v>0)
            delta=entropy-math.log(perplexity)
            if abs(delta)<1e-10:break
            if delta>0:
                lower=beta
                beta=beta*2 if math.isinf(upper) else (beta+upper)/2
            else:
                upper=beta
                beta=(beta+lower)/2
        p[i,others]=row
        sigmas.append(math.sqrt(1/(2*beta)))
    return p,np.asarray(sigmas)

def low_probabilities(y):
    distances=euclidean_distances(y,squared=True)
    numerator=1/(1+distances)
    np.fill_diagonal(numerator,0.)
    return numerator/numerator.sum(),numerator

def cost_gradient(p,y):
    q,numerator=low_probabilities(y)
    mask=p>0
    cost=float(np.sum(p[mask]*np.log(p[mask]/q[mask])))
    gradient=4*np.sum(((p-q)*numerator)[:,:,None]*(y[:,None,:]-y[None,:,:]),axis=1)
    return cost,gradient,q

def four_points(config):
    x=np.array([[0.,0.],[0.,1.],[3.,0.],[3.,1.]])
    conditional,sigmas=conditional_probabilities(x,config["toy_perplexity"])
    p=(conditional+conditional.T)/(2*len(x))
    y=np.array([[0.,0.],[.8,.9],[0.,.7],[1.,0.]])
    y=y-y.mean(axis=0,keepdims=True)
    initial=y.copy()
    cost,gradient,q=cost_gradient(p,y)
    yt=torch.tensor(y,dtype=torch.float64,requires_grad=True)
    pt=torch.tensor(p,dtype=torch.float64)
    distance=((yt[:,None,:]-yt[None,:,:])**2).sum(-1)
    mask=~torch.eye(len(y),dtype=torch.bool)
    numerator=(1+distance).reciprocal()*mask
    qt=numerator/numerator.sum()
    objective=(pt[mask]*(pt[mask]/qt[mask]).log()).sum()
    objective.backward()
    automatic=yt.grad.detach().numpy()
    history=[];snapshots=[]
    for step in range(201):
        c,g,qi=cost_gradient(p,y)
        history.append({"step":step,"kl":c})
        if step in [0,1,10,50,200]:
            snapshots.append({"step":step,"coordinates":y.tolist(),"kl":c})
        if step<200:
            y=y-1.*g
            y=y-y.mean(axis=0,keepdims=True)
    entropies=[-sum(v*math.log2(v) for v in row if v>0) for row in conditional]
    raw_heights=[{"gaussian_distance":d,"similarity":math.exp(-d*d),
                  "same_height_student_distance":math.sqrt(math.exp(d*d)-1)}
                 for d in [.5,1.,2.,3.]]
    def kl(a,b):return sum(x*math.log(x/y) for x,y in zip(a,b))
    return {"high_coordinates":x.tolist(),"conditional":conditional.tolist(),"sigma":sigmas.tolist(),
        "row_entropies_bits":entropies,"row_perplexities":[2**h for h in entropies],
        "joint_p":p.tolist(),"initial_y":initial.tolist(),"initial_q":q.tolist(),
        "initial_kl":cost,"initial_gradient":gradient.tolist(),"autograd_gradient":automatic.tolist(),
        "gradient_max_difference":float(np.max(np.abs(gradient-automatic))),
        "learning_rate":1.,"updates":200,"snapshots":snapshots,"history":history,
        "matching_unnormalized_kernel_heights":raw_heights,
        "kl_examples":[{"p":[.9,.1],"q":[.5,.5],"kl":kl([.9,.1],[.5,.5])},
                       {"p":[.9,.1],"q":[.01,.99],"kl":kl([.9,.1],[.01,.99])}]}

def graph_and_weights():
    neighbors=np.array([[0.,0.],[1.,0.],[0.,1.]])
    x=np.array([.2,.3])
    weights=np.linalg.solve(np.vstack([neighbors.T,np.ones(3)]),np.r_[x,1.])
    new_neighbors=np.array([[0.,0.],[2.,0.],[0.,1.]])
    W=np.zeros((4,4))
    for i in range(3):W[i,i+1]=W[i+1,i]=1
    D=np.diag(W.sum(axis=1));L=D-W
    eigenvalues,eigenvectors=eigh(L,D)
    y=eigenvectors[:,1]
    if y[0]>0:y=-y
    energy=float(y@L@y)
    z=np.array([[-1.,0.],[0.,1.],[1.,0.],[0.,-1.]])
    raw_energy=float(np.trace(z.T@L@z))
    return {"lle_neighbors":neighbors.tolist(),"lle_point":x.tolist(),"lle_weights":weights.tolist(),
            "reconstruction":(weights@neighbors).tolist(),"new_neighbors":new_neighbors.tolist(),
            "new_point_same_weights":(weights@new_neighbors).tolist(),
            "W":W.tolist(),"D":D.tolist(),"L":L.tolist(),"eigenvalues":eigenvalues.tolist(),
            "embedding":y.tolist(),"weighted_norm":float(y@D@y),
            "weighted_mean":float(y@D@np.ones(4)),"energy":energy,
            "pairwise_energy":float(.5*np.sum(W*(y[:,None]-y[None,:])**2)),
            "scaled_full_rank_example":{"z":z.tolist(),"rank":int(np.linalg.matrix_rank(z)),
                "energy":raw_energy,"scaled_rank":int(np.linalg.matrix_rank(z*.001)),
                "scaled_energy":float(np.trace((z*.001).T@L@(z*.001)))}}

def curve_experiment(config,output):
    x,t=make_s_curve(n_samples=config["curve_samples"],noise=0,random_state=config["seed"])
    unfolded=np.c_[t,x[:,1]]
    true_neighbors=nearest(unfolded)
    maps={};reference_model=None
    with threadpool_limits(limits=4):
        for k in sorted(set([4,config["neighbors"],60,240])):
            model=LocallyLinearEmbedding(n_neighbors=k,n_components=2,reg=.001,
                                         eigen_solver="dense",method="standard")
            y=model.fit_transform(x)
            graph=np.zeros((len(x),len(x)))
            rows=nearest(x,k)
            graph[np.arange(len(x))[:,None],rows]=1
            components=connected_components(graph,directed=False,return_labels=False)
            maps[str(k)]={"coordinates":y.tolist(),
                "intrinsic_neighbor_retention":retention(true_neighbors,nearest(y)),
                "connected_components":int(components),
                "reconstruction_error":float(model.reconstruction_error_)}
            if k==config["neighbors"]:reference_model=model
        pca=PCA(n_components=2).fit_transform(x)
        newer,newt=make_s_curve(n_samples=20,noise=0,random_state=config["seed"]+1)
        mapped_new=reference_model.transform(newer)
    distance=euclidean_distances(x)
    distance[np.abs(t[:,None]-t[None,:])<np.pi]=np.inf
    i,j=np.unravel_index(np.argmin(distance),distance.shape)
    result={"coordinates":x.tolist(),"color_parameter":t.tolist(),"unfolded":unfolded.tolist(),
            "pca_coordinates":pca.tolist(),"pca_intrinsic_neighbor_retention":retention(true_neighbors,nearest(pca)),
            "original_intrinsic_neighbor_retention":retention(true_neighbors,nearest(x)),
            "lle":maps,"new_inputs":newer.tolist(),"new_input_colors":newt.tolist(),
            "new_input_coordinates":mapped_new.tolist(),"reference_neighbors":config["neighbors"],
            "shortcut_pair":{"indices":[int(i),int(j)],"euclidean":float(distance[i,j]),
                             "intrinsic":float(np.linalg.norm(unfolded[i]-unfolded[j]))}}
    dump(Path(output)/"curve.json",result)
    return result

def digit_experiment(config,output):
    data=load_digits()
    rng=np.random.default_rng(config["seed"])
    indices=np.concatenate([np.sort(rng.choice(np.flatnonzero(data.target==c),
                             config["digits_per_class"],replace=False)) for c in range(10)])
    x=data.data[indices];labels=data.target[indices]
    original_neighbors=nearest(x)
    with threadpool_limits(limits=4):
        pca=PCA(n_components=50,svd_solver="full")
        reduced=pca.fit_transform(x)
        pca_neighbors=nearest(reduced)
        maps={}
        settings=[("p5",5,"pca",42),("reference",config["perplexity"],"pca",42),
                  ("p80",80,"pca",42),("random42",config["perplexity"],"random",42),
                  ("random7",config["perplexity"],"random",7)]
        for name,perplexity,init,seed in settings:
            model=TSNE(n_components=2,perplexity=perplexity,init=init,
                       learning_rate="auto",max_iter=config["tsne_iterations"],
                       random_state=seed,n_jobs=1,method="barnes_hut",angle=.5)
            y=model.fit_transform(reduced)
            neighbors=nearest(y)
            maps[name]={"coordinates":y.tolist(),"perplexity":perplexity,"init":init,
                "seed":seed,"kl":float(model.kl_divergence_),"iterations":int(model.n_iter_),
                "learning_rate":float(model.learning_rate_),
                "original_neighbor_retention":retention(original_neighbors,neighbors),
                "pca_neighbor_retention":retention(pca_neighbors,neighbors),
                "same_label_neighbors":float((labels[neighbors]==labels[:,None]).mean())}
    result={"source":"sklearn.datasets.load_digits; UCI Optical Recognition of Handwritten Digits",
            "full_dataset_count":len(data.data),"selected_count":len(indices),"original_features":x.shape[1],
            "indices":indices.tolist(),"labels":labels.tolist(),"images":data.images[indices].tolist(),
            "pca_explained_variance":float(pca.explained_variance_ratio_.sum()),
            "pca_neighbor_retention":retention(original_neighbors,pca_neighbors),
            "original_same_label_neighbors":float((labels[original_neighbors]==labels[:,None]).mean()),
            "pca_first_two":reduced[:,:2].tolist(),"maps":maps,
            "standard_tsne_has_transform":hasattr(TSNE(),"transform"),
            "lle_has_transform":hasattr(LocallyLinearEmbedding(),"transform")}
    dump(Path(output)/"digits.json",result)
    np.savez(Path(output)/"digit-arrays.npz",features=x,labels=labels,indices=indices,pca50=reduced)
    return result
