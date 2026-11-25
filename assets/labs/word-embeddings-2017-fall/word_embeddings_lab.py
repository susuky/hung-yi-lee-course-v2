"""Word embeddings: executable companion to 2017 Fall ADL x MLDS.
All tiny numeric examples are authored exercises. Center/context records and the
lookup matrix come from the lecture; GloVe triples are an authored rearrangement.
Requires Python 3.10+, NumPy and Matplotlib.
"""
from pathlib import Path
import json
import numpy as np

FOOD_RECORDS = [
 ("apple", ["drink", "juice"]), ("orange", ["eat", "apple"]),
 ("rice", ["drink", "juice"]), ("juice", ["drink", "milk"]),
 ("milk", ["drink", "rice"]), ("water", ["drink", "milk"]),
 ("juice", ["orange", "apple"]), ("juice", ["apple", "drink"]),
 ("milk", ["rice", "drink"]), ("drink", ["milk", "water"]),
 ("drink", ["water", "juice"]), ("drink", ["juice", "water"]),
]
VOCAB = ["apple", "drink", "eat", "juice", "milk", "orange", "rice", "water"]
LOOKUP = np.array([[17,24,1],[23,5,7],[4,6,13],[10,12,19],[11,18,25]], float)
SMALL_V = np.array([[.2,-.1],[0,.3],[-.2,.1],[.1,.2]], float)
SMALL_U = np.array([[.4,.2],[-.3,.5],[.1,-.4],[.2,.3]], float)
SMALL_WORDS = ["apple", "drink", "milk", "juice"]

def logsumexp(z, axis=-1, keepdims=False):
    z = np.asarray(z, float)
    m = np.max(z, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(z-m), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)

def softmax(z):
    z = np.asarray(z, float)
    return np.exp(z-logsumexp(z, keepdims=True))

def sigmoid(z):
    return (1+np.tanh(np.asarray(z, float)/2))/2

def finite_difference(fn, values, step=1e-6):
    values = np.asarray(values, float)
    result = np.zeros_like(values)
    for index in np.ndindex(values.shape):
        plus, minus = values.copy(), values.copy()
        plus[index] += step
        minus[index] -= step
        result[index] = (fn(plus)-fn(minus))/(2*step)
    return result

def full_softmax(V, U, centers, outputs, mean=False):
    """Both tables are [vocabulary, dimension]. Repeated pairs count repeatedly."""
    centers, outputs = np.asarray(centers, int), np.asarray(outputs, int)
    H = V[centers]
    scores = H @ U.T
    probs = softmax(scores)
    n = len(centers)
    loss = np.sum(logsumexp(scores)-scores[np.arange(n), outputs])
    ds = probs.copy()
    ds[np.arange(n), outputs] -= 1
    dU = ds.T @ H
    dV = np.zeros_like(V)
    np.add.at(dV, centers, ds @ U)
    if mean:
        loss, dV, dU = loss/n, dV/n, dU/n
    return float(loss), dV, dU, probs

def negative_sampling(V, U, center, positive, negatives):
    """One positive and K fixed noise draws. Duplicate draws keep multiplicity."""
    ids = np.array([positive]+list(negatives), int)
    labels = np.array([1.]+[0.]*len(negatives))
    h = V[center]
    scores = U[ids] @ h
    loss = np.sum(np.logaddexp(0, scores)-labels*scores)
    errors = sigmoid(scores)-labels
    dU = np.zeros_like(U)
    np.add.at(dU, ids, errors[:,None]*h)
    dV = np.zeros_like(V)
    dV[center] = errors @ U[ids]
    return float(loss), dV, dU, scores, errors

TREE_PATHS = [
 [(0,1),(1,1)], [(0,1),(1,0)],
 [(0,0),(2,1)], [(0,0),(2,0)],
]
def hierarchical_softmax(h, nodes, leaf):
    """3 internal nodes, 4 leaves. 1 chooses left; 0 chooses right."""
    ids = np.array([p[0] for p in TREE_PATHS[leaf]], int)
    labels = np.array([p[1] for p in TREE_PATHS[leaf]], float)
    scores = nodes[ids] @ h
    loss = np.sum(np.logaddexp(0,scores)-labels*scores)
    errors = sigmoid(scores)-labels
    dnodes = np.zeros_like(nodes)
    np.add.at(dnodes, ids, errors[:,None]*h)
    dh = errors @ nodes[ids]
    probs = []
    left = sigmoid(nodes @ h)
    for path in TREE_PATHS:
        probs.append(np.prod([left[i] if label else 1-left[i] for i,label in path]))
    return float(loss), dh, dnodes, np.array(probs)

def cbow(V, U, contexts, target):
    contexts = np.array(contexts, int)
    h = V[contexts].mean(axis=0)
    scores = U @ h
    probs = softmax(scores)
    loss = float(logsumexp(scores)-scores[target])
    error = probs.copy()
    error[target] -= 1
    dU = error[:,None]*h
    dh = error @ U
    dV = np.zeros_like(V)
    np.add.at(dV, contexts, np.tile(dh/len(contexts),(len(contexts),1)))
    return loss, dV, dU, h, probs, dh

def food_pairs():
    index = {w:i for i,w in enumerate(VOCAB)}
    pairs = [(index[c],index[o]) for c,outs in FOOD_RECORDS for o in outs]
    return np.array(pairs, int)

def cooccurrence(sentences, vocab, radius=2):
    """Symmetric context, 1 / distance, separate sentence boundaries."""
    index = {w:i for i,w in enumerate(vocab)}
    X = np.zeros((len(vocab),len(vocab)))
    for sentence in sentences:
        for t,word in enumerate(sentence):
            for j in range(max(0,t-radius),min(len(sentence),t+radius+1)):
                if j != t:
                    X[index[word],index[sentence[j]]] += 1/abs(t-j)
    return X

def glove_objective(V, U, b, c, X, xmax=100., alpha=.75, mean=False):
    rows, cols = np.nonzero(X)
    counts = X[rows,cols]
    weight = np.minimum((counts/xmax)**alpha,1)
    residual = np.sum(V[rows]*U[cols],axis=1)+b[rows]+c[cols]-np.log(counts)
    loss = np.sum(weight*residual**2)
    scale = 2*weight*residual
    if mean:
        loss, scale = loss/len(rows), scale/len(rows)
    dV, dU = np.zeros_like(V), np.zeros_like(U)
    db, dc = np.zeros_like(b), np.zeros_like(c)
    np.add.at(dV,rows,scale[:,None]*U[cols])
    np.add.at(dU,cols,scale[:,None]*V[rows])
    np.add.at(db,rows,scale)
    np.add.at(dc,cols,scale)
    return float(loss),dV,dU,db,dc,residual,weight

def cosine(a,b):
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))

def ranks(values):
    """Average ranks, including ties."""
    values = np.asarray(values)
    order = np.argsort(values,kind="stable")
    out = np.empty(len(values),float)
    start = 0
    while start < len(values):
        end = start+1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        out[order[start:end]] = (start+1+end)/2
        start = end
    return out

def spearman(a,b):
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra,rb)[0,1])

def to_jsonable(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,dict): return {str(k):to_jsonable(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)): return [to_jsonable(v) for v in x]
    return x

def word2vec_examples():
    V,U = SMALL_V.copy(), SMALL_U.copy()
    centers,outs = [0,0,0],[1,3,1]
    loss,dV,dU,p = full_softmax(V,U,centers,outs)
    fdV = finite_difference(lambda z:full_softmax(z,U,centers,outs)[0],V)
    fdU = finite_difference(lambda z:full_softmax(V,z,centers,outs)[0],U)
    ng,ngV,ngU,s,err = negative_sampling(V,U,0,1,[0,2,2])
    ngfdV=finite_difference(lambda z:negative_sampling(z,U,0,1,[0,2,2])[0],V)
    ngfdU=finite_difference(lambda z:negative_sampling(V,z,0,1,[0,2,2])[0],U)
    nodes=np.array([[.4,-.2],[-.1,.3],[.2,.5]])
    hl,dh,dnodes,leafp=hierarchical_softmax(V[0],nodes,2)
    hfd=finite_difference(lambda z:hierarchical_softmax(z,nodes,2)[0],V[0])
    nfd=finite_difference(lambda z:hierarchical_softmax(V[0],z,2)[0],nodes)
    cl,cV,cU,h,cp,ch=cbow(V,U,[1,3,1],0)
    cfdV=finite_difference(lambda z:cbow(z,U,[1,3,1],0)[0],V)
    cfdU=finite_difference(lambda z:cbow(V,z,[1,3,1],0)[0],U)
    lm,lmV,lmU,lmp=full_softmax(V,U,[1],[3])
    freq=np.array([.9,.09,.01]);raw=freq**.75;noise=raw/raw.sum()
    subfreq=np.array([1e-2,1e-3,1e-5,1e-6])
    drop=np.maximum(0,1-np.sqrt(1e-5/subfreq))
    v1,v2=V[0],V[1]
    p1,p2=softmax(U@v1),softmax(U@v2)
    product=p1*p2;product/=product.sum()
    return dict(
      lookup=dict(matrix=LOOKUP,one_hot=[0,0,0,1,0],result=LOOKUP[3]),
      full_softmax=dict(V=V,U=U,centers=centers,outputs=outs,
        scores=U@V[0],probabilities=p[0],observed_counts=[0,2,0,1],
        error=3*p[0]-np.array([0,2,0,1]),loss_sum=loss,loss_mean=loss/3,
        dV=dV,dU=dU,step_lr=.1,loss_after_step=full_softmax(V-.1*dV,U-.1*dU,centers,outs)[0],
        finite_difference_max_error=max(np.max(abs(dV-fdV)),np.max(abs(dU-fdU)))),
      negative_sampling=dict(center=0,positive=1,negatives=[0,2,2],sample_scores=s,
        sample_sigmoid=sigmoid(s),errors=err,loss=ng,dV=ngV,dU=ngU,
        loss_after_step=negative_sampling(V-.1*ngV,U-.1*ngU,0,1,[0,2,2])[0],
        finite_difference_max_error=max(np.max(abs(ngV-ngfdV)),np.max(abs(ngU-ngfdU)))),
      hierarchical=dict(h=V[0],nodes=nodes,paths=TREE_PATHS,target_leaf=2,
        loss=hl,leaf_probabilities=leafp,dh=dh,dnodes=dnodes,
        finite_difference_max_error=max(np.max(abs(dh-hfd)),np.max(abs(dnodes-nfd)))),
      noise=dict(frequencies=freq,raw_power=raw,normalized=noise,
        subsampling_frequencies=subfreq,discard_probability=drop),
      cbow=dict(contexts=[1,3,1],target=0,h=h,probabilities=cp,loss=cl,
        dh=ch,dV=cV,dU=cU,
        finite_difference_max_error=max(np.max(abs(cV-cfdV)),np.max(abs(cU-cfdU)))),
      language_model=dict(center=1,target=3,loss=lm,probabilities=lmp[0],dV=lmV,dU=lmU),
      composition=dict(first=p1,second=p2,normalized_product=product,
        summed_vector_probability=softmax(U@(v1+v2))),
      dynamic_window=dict(max_radius=5,distance=[1,2,3,4,5],
        inclusion_probability=[1,.8,.6,.4,.2],expected_radius=3)
    )

def train_food(steps=2500,lr=.8,dim=2,seed=2017):
    rng=np.random.default_rng(seed)
    V=rng.normal(0,.1,(len(VOCAB),dim));U=rng.normal(0,.1,(len(VOCAB),dim))
    pairs=food_pairs()
    history=[]
    for step in range(steps+1):
        loss,dV,dU,_=full_softmax(V,U,pairs[:,0],pairs[:,1],mean=True)
        if step%50==0:history.append([step,loss])
        if step<steps:V,U=V-lr*dV,U-lr*dU
    counts=np.zeros((len(VOCAB),len(VOCAB)),int)
    np.add.at(counts,(pairs[:,0],pairs[:,1]),1)
    empirical=np.divide(counts,counts.sum(axis=1,keepdims=True),out=np.zeros_like(counts,float),where=counts.sum(axis=1,keepdims=True)>0)
    nz=empirical>0
    entropy_floor=-np.sum(counts[nz]*np.log(empirical[nz]))/len(pairs)
    return dict(vocab=VOCAB,records=FOOD_RECORDS,pairs=pairs,counts=counts,
      steps=steps,learning_rate=lr,seed=seed,dimension=dim,history=history,
      V=V,U=U,probabilities=softmax(V@U.T),empirical=empirical,
      entropy_floor=entropy_floor)

def glove_examples():
    V,U=SMALL_V.copy(),SMALL_U.copy()
    b=np.array([.1,-.05,.2,0]);c=np.array([-.2,.1,0,.05])
    X=np.array([[0,4,0,2],[4,0,1,0],[0,1,0,3],[2,0,3,0]],float)
    loss,dV,dU,db,dc,residual,weight=glove_objective(V,U,b,c,X)
    fds=[
      finite_difference(lambda z:glove_objective(z,U,b,c,X)[0],V),
      finite_difference(lambda z:glove_objective(V,z,b,c,X)[0],U),
      finite_difference(lambda z:glove_objective(V,U,z,c,X)[0],b),
      finite_difference(lambda z:glove_objective(V,U,b,z,X)[0],c)]
    ratios=np.array([1.9e-4,6.6e-5,3e-3,1.7e-5])/np.array([2.2e-5,7.8e-4,2.2e-3,1.8e-5])
    single_residual=float(V[0]@U[1]+b[0]+c[1]-np.log(4))
    single_weight=float((4/100)**.75)
    return dict(V=V,U=U,b=b,c=c,X=X,xmax=100,alpha=.75,
      loss=loss,dV=dV,dU=dU,db=db,dc=dc,nonzero_residual=residual,nonzero_weight=weight,
      finite_difference_max_error=max(float(np.max(abs(a-f))) for a,f in zip([dV,dU,db,dc],fds)),
      single_pair=dict(i=0,j=1,count=4,score=float(V[0]@U[1]+b[0]+c[1]),
        residual=single_residual,weight=single_weight,
        loss=single_weight*single_residual**2,gradient_scale=2*single_weight*single_residual),
      ice_steam=dict(contexts=["solid","gas","water","fashion"],
        ice=[1.9e-4,6.6e-5,3e-3,1.7e-5],steam=[2.2e-5,7.8e-4,2.2e-3,1.8e-5],
        paper_reported_ratios=[8.9,.085,1.36,.96],
        ratios_from_rounded_inputs=ratios,log_ratios_from_rounded_inputs=np.log(ratios)))

def train_glove(steps=3000,lr=.1,dim=2,seed=2017,xmax=3.):
    sentences=[[outs[0],center,outs[1]] for center,outs in FOOD_RECORDS]
    X=cooccurrence(sentences,VOCAB,radius=2)
    rng=np.random.default_rng(seed)
    V=rng.normal(0,.1,(len(VOCAB),dim));U=rng.normal(0,.1,(len(VOCAB),dim))
    b=np.zeros(len(VOCAB));c=b.copy()
    params=[V,U,b,c]
    accum=[np.zeros_like(a) for a in params]
    history=[]
    for step in range(steps+1):
        result=glove_objective(*params,X,xmax=xmax,mean=True)
        if step%50==0:history.append([step,result[0]])
        if step<steps:
            for j,grad in enumerate(result[1:5]):
                accum[j]+=grad**2
                params[j]-=lr*grad/(np.sqrt(accum[j])+1e-8)
    V,U,b,c=params
    return dict(sentences=sentences,vocab=VOCAB,X=X,row_totals=X.sum(axis=1),
      total_cooccurrence_weight=X.sum(),nonzero_count=np.count_nonzero(X),
      radius=2,distance_weight="1/d",steps=steps,learning_rate=lr,
      optimizer="full-batch AdaGrad",seed=seed,dimension=dim,xmax=xmax,alpha=.75,
      history=history,V=V,U=U,b=b,c=c,word_vectors=V+U,
      predicted_log_count=V@U.T+b[:,None]+c[None,:])

def evaluation_examples():
    vectors=dict(man=np.array([1.,0]),woman=np.array([1.,1.]),king=np.array([2.,0]),
      queen=np.array([2.,1.]),long_vector=np.array([20.,0]),other=np.array([0.,1.]))
    query=vectors["woman"]-vectors["man"]+vectors["king"]
    candidates=["queen","long_vector","other"]
    dots=[float(query@vectors[w]) for w in candidates]
    cosines=[cosine(query,vectors[w]) for w in candidates]
    human=np.array([7.35,10,7.46,7.58,5.77,6.62,1.62])
    angles=np.array([30,0,20,25,45,40,80])
    toy_vectors=np.column_stack([np.cos(np.deg2rad(angles)),np.sin(np.deg2rad(angles))])
    toy_scores=np.array([cosine([1.,0.],v) for v in toy_vectors])
    ce_cases=[]
    for logits in [[10,9,9],[10,0,0],[0,10,9],[1000,999,999]]:
        z=np.array(logits,float);p=softmax(z);grad=p.copy();grad[0]-=1
        ce_cases.append(dict(logits=z,probabilities=p,loss=float(logsumexp(z)-z[0]),
          target=0,prediction=int(np.argmax(z)),dlogits=grad))
    p=np.array([.7,.2,.1]);q=np.array([.6,.25,.15])
    H=-np.sum(p*np.log(p));CE=-np.sum(p*np.log(q));KL=np.sum(p*np.log(p/q))
    KL_reverse=np.sum(q*np.log(q/p))
    return dict(analogy=dict(vectors=vectors,query=query,candidates=candidates,dot=dots,
        cosine=cosines,excluded=["man","woman","king"],
        convention="raw input offset, full cosine for candidate comparison"),
      word_correlation=dict(pairs=[["tiger","cat"],["tiger","tiger"],["book","paper"],
        ["computer","internet"],["plane","car"],["professor","doctor"],["stock","phone"]],
        human_scores=human,authored_angles_degrees=angles,authored_cosine=toy_scores,
        human_ranks=ranks(human),cosine_ranks=ranks(toy_scores),spearman=spearman(human,toy_scores)),
      cross_entropy=ce_cases,soft_targets=dict(p=p,q=q,entropy=H,cross_entropy=CE,
        kl=KL,reverse_kl=KL_reverse,minimum_cross_entropy=H))

def make_figures(results,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    w=results["word2vec"];f=results["food"];g=results["glove_training"];e=results["evaluation"]
    fig,axes=plt.subplots(2,2,figsize=(9,7),constrained_layout=True)
    for ax,arr,title in zip(axes.flat,
        [w["full_softmax"]["dV"],w["full_softmax"]["dU"],w["negative_sampling"]["dV"],w["negative_sampling"]["dU"]],
        ["Full softmax: input table","Full softmax: output table","Negative sampling: input table","Negative sampling: output table"]):
        arr=np.array(arr);lim=max(np.max(abs(arr)),.001)
        ax.imshow(arr,cmap="coolwarm",vmin=-lim,vmax=lim,aspect="auto")
        ax.set(yticks=range(4),yticklabels=SMALL_WORDS,xticks=[0,1],xticklabels=["coordinate 1","coordinate 2"],title=title)
        for (i,j),v in np.ndenumerate(arr):ax.text(j,i,f"{v:.3f}",ha="center",va="center",color="black")
    fig.suptitle("Gradient support: exact fixed examples")
    fig.savefig(out/"gradient-support.png",dpi=160);plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(15,4.7),constrained_layout=True)
    history=np.array(f["history"])
    axes[0].plot(history[:,0],history[:,1],lw=2,label="rank-2 softmax loss")
    axes[0].axhline(f["entropy_floor"],color="#a34626",ls="--",label="empirical entropy")
    axes[0].set(xlabel="Full-batch update",ylabel="Mean NLL per pair",title="24 observed pairs");axes[0].legend(fontsize=9)
    cmap=plt.get_cmap("Blues").copy();cmap.set_bad("#dddddd")
    observed=np.ma.masked_where(np.array(f["counts"]).sum(axis=1,keepdims=True).repeat(len(VOCAB),axis=1)==0,np.array(f["empirical"]))
    for ax,arr,title in zip(axes[1:],[observed,f["probabilities"]],["Observed distribution","Learned softmax"]):
        im=ax.imshow(arr,cmap=cmap,vmin=0,vmax=1)
        ax.set(xticks=range(8),xticklabels=VOCAB,yticks=range(8),yticklabels=VOCAB,title=title,xlabel="Context",ylabel="Center")
        ax.tick_params(axis="x",labelrotation=65)
    axes[1].text(3.5,VOCAB.index("eat"),"no observed center",ha="center",va="center",fontsize=9,color="#333333")
    fig.colorbar(im,ax=list(axes[1:]),shrink=.7)
    fig.savefig(out/"food-learning.png",dpi=160);plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(15,4.7),constrained_layout=True)
    history=np.array(g["history"]);X=np.array(g["X"]);pred=np.array(g["predicted_log_count"])
    axes[0].semilogy(history[:,0],history[:,1],lw=2)
    axes[0].set(xlabel="Full-batch AdaGrad update",ylabel="Mean weighted squared error",title="GloVe on 12 food triples")
    observed=np.full_like(X,np.nan);observed[X>0]=np.log(X[X>0])
    fitted=np.where(X>0,pred,np.nan)
    lo=min(np.nanmin(observed),np.nanmin(fitted));hi=max(np.nanmax(observed),np.nanmax(fitted))
    for ax,arr,title in zip(axes[1:],[observed,fitted],["Observed log count","Fitted log count (observed pairs)"]):
        im=ax.imshow(arr,cmap="viridis",vmin=lo,vmax=hi)
        ax.set(xticks=range(8),xticklabels=VOCAB,yticks=range(8),yticklabels=VOCAB,title=title)
        ax.tick_params(axis="x",labelrotation=65)
    fig.colorbar(im,ax=list(axes[1:]),shrink=.7)
    fig.savefig(out/"glove-learning.png",dpi=160);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10,4.3),constrained_layout=True)
    x=np.arange(3)
    axes[0].bar(x-.18,w["noise"]["frequencies"],width=.36,label="raw unigram")
    axes[0].bar(x+.18,w["noise"]["normalized"],width=.36,label="normalized power 3/4")
    axes[0].set(xticks=x,xticklabels=["is","constitution","bombastic"],ylabel="Sampling probability",title="Noise distribution");axes[0].legend(fontsize=9)
    xx=np.linspace(0,200,401)
    axes[1].plot(xx,np.minimum((xx/100)**.75,1),lw=2,color="#327a64")
    axes[1].axvline(100,color="#888888",ls="--")
    axes[1].set(xlabel="Co-occurrence count",ylabel="Weight",title="GloVe: x_max=100, alpha=3/4")
    fig.savefig(out/"noise-and-weight.png",dpi=160);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10,4.3),constrained_layout=True)
    margin=np.linspace(-6,12,200)
    loss=np.logaddexp(0,np.log(2)-margin)
    axes[0].plot(margin,loss,lw=2)
    axes[0].axvline(0,color="#888888",ls="--")
    axes[0].set(xlabel="Target logit minus both competitors",ylabel="Cross entropy",title="3 classes: winning still leaves a loss")
    cases=e["cross_entropy"][:3]
    axes[1].bar(["[10,9,9]","[10,0,0]","[0,10,9]"],[q["loss"] for q in cases],color=["#477aab","#327a64","#a34626"])
    axes[1].set(ylabel="Loss for class 0",title="Exact numeric comparison")
    for i,q in enumerate(cases):axes[1].text(i,q["loss"]+.15,f'{q["loss"]:.6f}',ha="center",fontsize=9)
    axes[1].set_ylim(0,12)
    fig.savefig(out/"loss-margins.png",dpi=160);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10,4.3),constrained_layout=True)
    an=e["analogy"]
    axes[0].bar(an["candidates"],an["dot"],color="#a34626")
    axes[0].set(ylabel="Dot product",title="Length dominates raw score")
    axes[1].bar(an["candidates"],an["cosine"],color="#327a64")
    axes[1].set(ylabel="Cosine similarity",ylim=(0,1.1),title="Direction selects queen")
    fig.savefig(out/"analogy-evaluation.png",dpi=160);plt.close(fig)

def run_all(output=None):
    output=Path(output) if output else Path(__file__).resolve().parent
    results=dict(
      provenance={"lecture_lookup_and_food_data":"Lookup matrix and center/context records: official slides 19 and 29",
        "glove_food_triples":"Authored rearrangement of each record as [context0, center, context1]",
        "all_tiny_vectors":"Authored numeric exercises",
        "ice_steam":"GloVe Table 1; displayed rounded probabilities and separately reported ratios",
        "human_scores":"Official slide 42; paired cosine scores are authored exercises"},
      word2vec=word2vec_examples(),food=train_food(),glove=glove_examples(),
      glove_training=train_glove(),evaluation=evaluation_examples())
    errors=[results["word2vec"][key]["finite_difference_max_error"] for key in ["full_softmax","negative_sampling","hierarchical","cbow"]]
    errors.append(results["glove"]["finite_difference_max_error"])
    assert max(errors)<1e-7
    assert abs(sum(results["word2vec"]["hierarchical"]["leaf_probabilities"])-1)<1e-12
    assert abs(results["glove_training"]["total_cooccurrence_weight"]-60)<1e-12
    output.mkdir(parents=True,exist_ok=True)
    (output/"results.json").write_text(json.dumps(to_jsonable(results),ensure_ascii=False,indent=2),encoding="utf-8")
    make_figures(results,output)
    print(json.dumps({"gradient_max_errors":errors,
      "food_initial_final":[results["food"]["history"][0][1],results["food"]["history"][-1][1]],
      "food_entropy_floor":results["food"]["entropy_floor"],
      "glove_initial_final":[results["glove_training"]["history"][0][1],results["glove_training"]["history"][-1][1]],
      "glove_nonzero_count":int(results["glove_training"]["nonzero_count"]),
      "output":str(output)},ensure_ascii=False))
    return results

if __name__=="__main__":
    run_all()
