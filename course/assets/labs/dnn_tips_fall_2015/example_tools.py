import json,itertools,math
from pathlib import Path
import numpy as np

def arr(x):return np.asarray(x,dtype=np.float64)
def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):serial(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [serial(v) for v in x]
    return x
def sigmoid(x):
    x=arr(x);out=np.empty_like(x);pos=x>=0;out[pos]=1/(1+np.exp(-x[pos]));e=np.exp(x[~pos]);out[~pos]=e/(1+e);return out
def softmax(z):
    z=arr(z);r=z-z.max(axis=-1,keepdims=True);lp=r-np.log(np.exp(r).sum(axis=-1,keepdims=True));return np.exp(lp),lp
def activation(z,name,alpha=.01):
    if name=='relu':return np.maximum(z,0),(z>0).astype(float)
    if name=='sigmoid':a=sigmoid(z);return a,a*(1-a)
    if name=='tanh':a=np.tanh(z);return a,1-a*a
    if name=='softplus':return np.logaddexp(0,z),sigmoid(z)
    if name=='leaky':return np.where(z>=0,z,alpha*z),np.where(z>=0,1.,alpha)
    raise ValueError(name)
def finite(fn,x,h=1e-5):
    x=arr(x);g=np.zeros_like(x)
    for ix in np.ndindex(x.shape):
        a=x.copy();b=x.copy();c=x.copy();d=x.copy()
        a[ix]+=2*h;b[ix]+=h;c[ix]-=h;d[ix]-=2*h
        g[ix]=(-fn(a)+8*fn(b)-8*fn(c)+fn(d))/(12*h)
    return g
def network(p,X,labels):
    p={k:arr(v) for k,v in p.items()};X=arr(X);labels=np.asarray(labels,dtype=int);n=len(X)
    z1=X@p['W1'].T+p['b1'];h1=np.maximum(z1,0);z2=h1@p['W2'].T+p['b2'];h2=np.maximum(z2,0)
    scores=h2@p['U'].T+p['c'];prob,lp=softmax(scores);losses=-lp[np.arange(n),labels]
    ds=prob.copy();ds[np.arange(n),labels]-=1;ds/=n
    g={'U':ds.T@h2,'c':ds.sum(0)};dh2=ds@p['U'];dz2=dh2*(z2>0)
    g.update(W2=dz2.T@h1,b2=dz2.sum(0));dh1=dz2@p['W2'];dz1=dh1*(z1>0);g.update(W1=dz1.T@X,b1=dz1.sum(0))
    return dict(z1=z1,h1=h1,mask1=z1>0,z2=z2,h2=h2,mask2=z2>0,scores=scores,probabilities=prob,losses=losses,loss=losses.mean(),ds=ds,dh2=dh2,dz2=dz2,dh1=dh1,dz1=dz1,dX=dz1@p['W1'],gradients=g)
def masks(q):
    q=arr(q)
    for bits in itertools.product((0.,1.),repeat=len(q)):
        b=arr(bits);yield b,float(np.prod(np.where(b>0,q,1-q)))
def write_json(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(serial(d),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
