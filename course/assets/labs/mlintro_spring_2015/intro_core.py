"""Small, fully specified examples for Spring 2015 ML introduction."""
import itertools
import numpy as np

def jsonable(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [jsonable(v) for v in x]
    return x

def sigmoid(x):
    x=np.asarray(x,dtype=np.float64)
    return np.exp(-np.logaddexp(0.,-x))

def softmax(x,axis=-1):
    x=np.asarray(x,dtype=np.float64)
    z=x-np.max(x,axis=axis,keepdims=True)
    p=np.exp(z)
    return p/p.sum(axis=axis,keepdims=True)

def mse(y,p): return float(np.mean((np.asarray(y)-np.asarray(p))**2))

def mlp_forward(X,weights,biases,activation="sigmoid"):
    a=np.asarray(X,dtype=np.float64); layers=[a]; zs=[]
    for i,(W,b) in enumerate(zip(weights,biases)):
        z=a@np.asarray(W)+np.asarray(b);zs.append(z)
        if i==len(weights)-1: a=sigmoid(z)
        elif activation=="sigmoid":a=sigmoid(z)
        elif activation=="relu":a=np.maximum(z,0.)
        else:raise ValueError(activation)
        layers.append(a)
    return {"preactivations":zs,"activations":layers,"probability":a}

def mlp_bce_gradient(X,y,weights,biases,activation="sigmoid"):
    f=mlp_forward(X,weights,biases,activation)
    y=np.asarray(y,dtype=np.float64).reshape(f["probability"].shape)
    n=len(y);delta=(f["probability"]-y)/n;gW=[];gb=[];deltas=[]
    for i in range(len(weights)-1,-1,-1):
        deltas.append(delta.copy())
        gW.append(f["activations"][i].T@delta);gb.append(delta.sum(axis=0))
        if i:
            da=delta@np.asarray(weights[i]).T
            h=f["activations"][i]
            delta=da*h*(1-h) if activation=="sigmoid" else da*(f["preactivations"][i-1]>0)
    z=f["preactivations"][-1]
    loss=float(np.mean(np.logaddexp(0,z)-y*z))
    return {**f,"loss":loss,"gradient_weights":gW[::-1],"gradient_biases":gb[::-1],"deltas":deltas[::-1]}

def parameter_count(sizes):
    return int(sum((a+1)*b for a,b in zip(sizes[:-1],sizes[1:])))

def bump(x,left,right,weight,height):
    x=np.asarray(x,dtype=np.float64)
    a=sigmoid(weight*(x-left));b=sigmoid(weight*(x-right))
    return {"left_sigmoid":a,"right_sigmoid":b,"output":height*(a-b)}

def target_curve(x):
    x=np.asarray(x,dtype=np.float64)
    return .2+.4*x*x+.3*x*np.sin(15*x)+.05*np.cos(50*x)

def bumps_approximation(x,bins,weight):
    edges=np.linspace(0.,1.,bins+1);centers=(edges[:-1]+edges[1:])/2
    values=target_curve(centers);heights=np.log(values/(1-values))
    x=np.asarray(x,dtype=np.float64)
    left_edges=edges[:-1].copy();right_edges=edges[1:].copy()
    left_edges[0]=-1.;right_edges[-1]=2.
    left=sigmoid(weight*(x[:,None]-left_edges))
    right=sigmoid(weight*(x[:,None]-right_edges))
    components=(left-right)*heights
    z=components.sum(axis=1);pred=sigmoid(z)
    return {"edges":edges,"effective_left_edges":left_edges,"effective_right_edges":right_edges,"centers":centers,"target_at_centers":values,"heights":heights,
            "left":left,"right":right,"components":components,"preactivation":z,
            "prediction":pred,"target":target_curve(x),"absolute_error":np.abs(pred-target_curve(x))}

def tower(X,bounds,weight,height,bias):
    X=np.asarray(X,dtype=np.float64)
    bumps=np.column_stack([bump(X[:,j],a,b,weight,1)["output"] for j,(a,b) in enumerate(bounds)])
    z=height*bumps.sum(axis=1)+bias
    return {"coordinate_bumps":bumps,"preactivation":z,"output":sigmoid(z)}

def relu_quadratic(x,n):
    x=np.asarray(x,dtype=np.float64);h=1./n
    knots=np.arange(1,n)*h
    hidden=np.maximum(x[:,None]-knots,0.)
    pred=h*x+2*h*hidden.sum(axis=1)
    return {"knots":knots,"hidden":hidden,"linear_weight":h,"hidden_output_weights":np.full(n-1,2*h),
            "prediction":pred,"target":x*x,"absolute_error":np.abs(pred-x*x),"exact_max_error":h*h/4}

def triangle(x):
    x=np.asarray(x,dtype=np.float64)
    h=np.maximum(2*x[...,None]-np.arange(3),0.)
    return h@np.array([1.,-2.,1.])

def pca(X):
    X=np.asarray(X,dtype=np.float64);mean=X.mean(axis=0);centered=X-mean
    cov=centered.T@centered/len(X)
    vals,vecs=np.linalg.eigh(cov);order=np.argsort(vals)[::-1];vals=vals[order];vecs=vecs[:,order]
    for j in range(vecs.shape[1]):
        i=int(np.argmax(np.abs(vecs[:,j])))
        if vecs[i,j]<0:vecs[:,j]*=-1
    code=centered@vecs[:,0];reconstruction=code[:,None]*vecs[:,0]+mean
    return {"mean":mean,"centered":centered,"covariance":cov,"eigenvalues":vals,"eigenvectors":vecs,
            "code":code,"reconstruction":reconstruction,"squared_error_per_point":((X-reconstruction)**2).sum(axis=1),
            "mean_squared_l2_error":float(np.mean(((X-reconstruction)**2).sum(axis=1)))}

def kmeans(X,initial,steps):
    X=np.asarray(X,dtype=np.float64);centers=np.asarray(initial,dtype=np.float64).copy();trace=[]
    for step in range(steps):
        distance=((X[:,None,:]-centers[None,:,:])**2).sum(axis=2)
        assignment=np.argmin(distance,axis=1)
        updated=np.stack([X[assignment==j].mean(axis=0) for j in range(len(centers))])
        trace.append({"step":step,"centers_before":centers.copy(),"squared_distances":distance,"assignment":assignment,
                      "centers_after":updated.copy(),"sse_before":float(distance[np.arange(len(X)),assignment].sum()),
                      "sse_after_fixed_assignment":float(((X-updated[assignment])**2).sum())})
        centers=updated
    return {"trace":trace,"centers":centers}

def threshold_metrics(prob,y,thresholds,false_positive_cost,false_negative_cost):
    prob=np.asarray(prob);y=np.asarray(y);out=[]
    for t in thresholds:
        p=prob>=t
        tp=int(((p==1)&(y==1)).sum());fp=int(((p==1)&(y==0)).sum())
        tn=int(((p==0)&(y==0)).sum());fn=int(((p==0)&(y==1)).sum())
        precision=tp/(tp+fp) if tp+fp else 0.
        recall=tp/(tp+fn) if tp+fn else 0.
        out.append({"threshold":t,"prediction":p.astype(int),"tp":tp,"fp":fp,"tn":tn,"fn":fn,
                    "accuracy":(tp+tn)/len(y),"precision":precision,"recall":recall,
                    "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                    "total_cost":false_positive_cost*fp+false_negative_cost*fn})
    return out

def enumerate_sequence(unary,transition,start,end):
    unary=np.asarray(unary);transition=np.asarray(transition);start=np.asarray(start);end=np.asarray(end)
    rows=[]
    for y in itertools.product(range(unary.shape[1]),repeat=len(unary)):
        node=[unary[t,a] for t,a in enumerate(y)]
        edge=[transition[y[t-1],y[t]] for t in range(1,len(y))]
        score=float(start[y[0]]+end[y[-1]]+sum(node)+sum(edge))
        rows.append({"path":list(y),"unary_terms":node,"transition_terms":edge,"start":start[y[0]],"end":end[y[-1]],"score":score})
    s=np.array([r["score"] for r in rows]);p=softmax(s)
    for r,q in zip(rows,p):r["probability"]=float(q)
    return {"paths":rows,"winner_index":int(np.argmax(s)),"winner":rows[int(np.argmax(s))]["path"],
            "logZ":float(np.log(np.exp(s-s.max()).sum())+s.max())}

def segmentation_features(y,unary,edges):
    y=np.asarray(y,dtype=int);u=np.asarray(unary,dtype=np.float64)
    return np.array([sum(u[i,a] for i,a in enumerate(y)),
                     -sum(y[i]!=y[j] for i,j in edges)],dtype=np.float64)

def enumerate_segmentation(unary,edges,weights):
    rows=[]
    for y in itertools.product([0,1],repeat=len(unary)):
        phi=segmentation_features(y,unary,edges)
        rows.append({"labels":list(y),"features":phi,"score":float(np.dot(weights,phi))})
    winner=int(np.argmax([r["score"] for r in rows]))
    return {"candidates":rows,"winner_index":winner,"winner":rows[winner]["labels"]}

def box_iou(a,b):
    a=np.asarray(a);b=np.asarray(b)
    inter=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
    aa=(a[2]-a[0])*(a[3]-a[1]);bb=(b[2]-b[0])*(b[3]-b[1])
    return float(inter/(aa+bb-inter))

def checkerboard_labels(X):
    X=np.asarray(X,dtype=np.float64);u=X[...,0]+X[...,1];v=X[...,0]-X[...,1]
    product=np.cos(2*np.pi*u)*np.cos(2*np.pi*v)
    return (product<0.).astype(np.int64)
