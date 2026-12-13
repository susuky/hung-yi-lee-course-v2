"""Small, explicit numerical tools used by the 2015 speech lessons.
All arrays use float64. Time is axis 0; class/state indices start at 0.
These are lesson examples, with complete inputs saved by speech_examples.py.
"""
from __future__ import annotations
import itertools, math
import numpy as np

def softmax(z, axis=-1):
    z=np.asarray(z,dtype=np.float64)
    e=np.exp(z-z.max(axis=axis,keepdims=True))
    return e/e.sum(axis=axis,keepdims=True)

def sigmoid(z):
    return 1/(1+np.exp(-np.asarray(z,dtype=np.float64)))

def logsumexp(x):
    x=np.asarray(x,dtype=np.float64)
    m=float(np.max(x))
    if not np.isfinite(m): return m
    return m+float(np.log(np.exp(x-m).sum()))

def positive_log(x):
    x=np.asarray(x,dtype=np.float64)
    with np.errstate(divide='ignore'): return np.log(x)

def hmm(pi,A,emissions):
    """emissions[t,s] is p(x_t|s), possibly a continuous density or score.
    beta excludes the current emission. Terminal score is 1 for every state.
    """
    pi,A,E=map(lambda z:np.asarray(z,dtype=np.float64),(pi,A,emissions))
    T,S=E.shape; lp,la,le=positive_log(pi),positive_log(A),positive_log(E)
    al=np.full((T,S),-np.inf);be=al.copy();de=al.copy()
    back=np.zeros((T,S),dtype=np.int64)
    al[0]=de[0]=lp+le[0]
    for t in range(1,T):
        for j in range(S):
            al[t,j]=logsumexp(al[t-1]+la[:,j])+le[t,j]
            back[t,j]=int(np.argmax(de[t-1]+la[:,j]))
            de[t,j]=de[t-1,back[t,j]]+la[back[t,j],j]+le[t,j]
    logZ=logsumexp(al[-1]);be[-1]=0
    for t in range(T-2,-1,-1):
        for i in range(S): be[t,i]=logsumexp(la[i]+le[t+1]+be[t+1])
    gamma=np.exp(al+be-logZ)
    xi=np.empty((T-1,S,S),dtype=np.float64)
    for t in range(T-1):
        xi[t]=np.exp(al[t,:,None]+la+le[t+1,None,:]+be[t+1,None,:]-logZ)
    path=[int(np.argmax(de[-1]))]
    for t in range(T-1,0,-1): path.append(int(back[t,path[-1]]))
    path=path[::-1]
    return dict(likelihood=float(np.exp(logZ)),log_likelihood=logZ,
                alpha=np.exp(al),beta=np.exp(be),gamma=gamma,xi=xi,
                viterbi_scores=np.exp(de),backpointers=back,best_path=path,
                best_path_probability=float(np.exp(np.max(de[-1]))))

def hmm_paths(pi,A,E):
    pi,A,E=map(np.asarray,(pi,A,E)); T,S=E.shape;out=[]
    for path in itertools.product(range(S),repeat=T):
        prior=float(pi[path[0]])
        for t in range(1,T): prior*=float(A[path[t-1],path[t]])
        emission=math.prod(float(E[t,path[t]]) for t in range(T))
        out.append(dict(path=list(path),path_prior=prior,emission_product=emission,
                        joint_probability=prior*emission))
    return out

def ctc_collapse(path,blank=0):
    ans=[];previous=None
    for c in path:
        c=int(c)
        if c!=previous and c!=blank: ans.append(c)
        previous=c
    return tuple(ans)

def ctc_min_frames(labels):
    return len(labels)+sum(a==b for a,b in zip(labels,labels[1:]))

def ctc_fb(q,labels,blank=0):
    """Log-domain CTC. alpha includes q[t]; beta excludes q[t].
    Returned alpha/beta are ordinary probabilities for readable tables.
    """
    q=np.asarray(q,dtype=np.float64); labels=list(map(int,labels))
    T,C=q.shape
    if T<ctc_min_frames(labels): raise ValueError("Target needs at least U + adjacent-repeat-count frames.")
    if T==0:
        return dict(probability=1.0,nll=0.0,expanded=[blank],
                    alpha=np.zeros((0,1)),beta=np.zeros((0,1)),
                    state_posterior=np.zeros((0,1)),class_posterior=np.zeros((0,C)),
                    logit_gradient=np.zeros((0,C)))
    ext=[blank]
    for x in labels: ext.extend([x,blank])
    S=len(ext);lp=positive_log(q)
    a=np.full((T,S),-np.inf);b=a.copy()
    a[0,0]=lp[0,blank]
    if S>1:a[0,1]=lp[0,ext[1]]
    for t in range(1,T):
        for s in range(S):
            prev=[a[t-1,s]]
            if s:prev.append(a[t-1,s-1])
            if s>1 and ext[s]!=blank and ext[s]!=ext[s-2]:prev.append(a[t-1,s-2])
            a[t,s]=logsumexp(prev)+lp[t,ext[s]]
    terminal=[S-1] if S==1 else [S-2,S-1]
    logZ=logsumexp(a[-1,terminal]);b[-1,terminal]=0.0
    for t in range(T-2,-1,-1):
        for s in range(S):
            nxt=[s]
            if s+1<S:nxt.append(s+1)
            if s+2<S and ext[s+2]!=blank and ext[s+2]!=ext[s]:nxt.append(s+2)
            b[t,s]=logsumexp([lp[t+1,ext[k]]+b[t+1,k] for k in nxt])
    state=np.exp(a+b-logZ);post=np.zeros_like(q)
    for s,c in enumerate(ext):post[:,c]+=state[:,s]
    return dict(probability=float(np.exp(logZ)),nll=-logZ,expanded=ext,
                alpha=np.exp(a),beta=np.exp(b),state_posterior=state,
                class_posterior=post,logit_gradient=q-post)

def ctc_paths(q,blank=0):
    q=np.asarray(q);T,C=q.shape;paths=[];totals={}
    for path in itertools.product(range(C),repeat=T):
        lab=ctc_collapse(path,blank)
        prob=math.prod(float(q[t,c]) for t,c in enumerate(path))
        totals[lab]=totals.get(lab,0.0)+prob
        paths.append(dict(path=list(path),label=list(lab),probability=prob))
    labels=[dict(label=list(k),probability=v) for k,v in
            sorted(totals.items(),key=lambda kv:(-kv[1],kv[0]))]
    return paths,labels

def ctc_prefix(q,beam=None,blank=0):
    """A finite prefix beam; pb/pnb distinguish blank and nonblank endings."""
    q=np.asarray(q);prev={():np.array([1.0,0.0])};trace=[]
    for t,row in enumerate(q):
        nxt={}
        def add(prefix,which,value):
            if prefix not in nxt:nxt[prefix]=np.zeros(2)
            nxt[prefix][which]+=value
        for prefix,(pb,pnb) in prev.items():
            add(prefix,0,(pb+pnb)*row[blank])
            for c in range(len(row)):
                if c==blank:continue
                if prefix and c==prefix[-1]:
                    add(prefix,1,pnb*row[c])
                    add(prefix+(c,),1,pb*row[c])
                else:add(prefix+(c,),1,(pb+pnb)*row[c])
        ordered=sorted(((k,v) for k,v in nxt.items() if v.sum()>0),key=lambda kv:(-sum(kv[1]),kv[0]))
        if beam is not None:ordered=ordered[:beam]
        prev=dict(ordered)
        trace.append([dict(label=list(k),blank_probability=float(v[0]),
                           nonblank_probability=float(v[1]),probability=float(sum(v)))
                      for k,v in ordered])
    return trace

def edit_distance(reference,hypothesis):
    """Unit edit costs. Tie order: match/substitution, deletion, insertion."""
    r,h=list(reference),list(hypothesis);n,m=len(r),len(h)
    d=np.zeros((n+1,m+1),dtype=np.int64)
    d[:,0]=np.arange(n+1);d[0]=np.arange(m+1)
    for i in range(1,n+1):
        for j in range(1,m+1):
            d[i,j]=min(d[i-1,j-1]+(r[i-1]!=h[j-1]),d[i-1,j]+1,d[i,j-1]+1)
    i,j=n,m;alignment=[]
    while i or j:
        if i and j and d[i,j]==d[i-1,j-1]+(r[i-1]!=h[j-1]):
            alignment.append(dict(operation='=' if r[i-1]==h[j-1] else 'S',reference=r[i-1],hypothesis=h[j-1]));i-=1;j-=1
        elif i and d[i,j]==d[i-1,j]+1:
            alignment.append(dict(operation='D',reference=r[i-1],hypothesis=None));i-=1
        else:
            alignment.append(dict(operation='I',reference=None,hypothesis=h[j-1]));j-=1
    alignment=alignment[::-1]
    counts={k:sum(z['operation']==k for z in alignment) for k in ['S','D','I']}
    return dict(distance=int(d[n,m]),denominator=n,rate=float(d[n,m]/n) if n else None,
                counts=counts,alignment=alignment,dynamic_program=d)

def stft(signal,nfft,hop):
    signal=np.asarray(signal,dtype=np.float64);window=np.hamming(nfft)
    frames=np.stack([signal[s:s+nfft] for s in range(0,len(signal)-nfft+1,hop)])
    spectra=np.fft.rfft(frames*window,axis=1)
    return frames,window,spectra

def istft(spectra,window,hop,length):
    nfft=len(window);frames=np.fft.irfft(spectra,n=nfft,axis=1)
    signal=np.zeros(length);normalizer=np.zeros(length)
    for t,frame in enumerate(frames):
        s=t*hop;signal[s:s+nfft]+=frame*window
        normalizer[s:s+nfft]+=window**2
    np.divide(signal,normalizer,out=signal,where=normalizer>0)
    return signal

def mel_matrix(fs,nfft,nfilters):
    hz_to_mel=lambda hz:2595*np.log10(1+np.asarray(hz)/700)
    mel_to_hz=lambda mel:700*(10**(np.asarray(mel)/2595)-1)
    edges=mel_to_hz(np.linspace(0,hz_to_mel(fs/2),nfilters+2))
    frequencies=np.fft.rfftfreq(nfft,1/fs);H=np.zeros((nfilters,len(frequencies)))
    for m in range(nfilters):
        left=(frequencies-edges[m])/(edges[m+1]-edges[m])
        right=(edges[m+2]-frequencies)/(edges[m+2]-edges[m+1])
        H[m]=np.maximum(0,np.minimum(left,right))
    return edges,frequencies,H

def dct_matrix(n):
    k=np.arange(n)[:,None];m=np.arange(n)[None,:]
    D=np.sqrt(2/n)*np.cos(np.pi*(m+.5)*k/n);D[0]/=np.sqrt(2)
    return D

def davies_bouldin(X,labels):
    X=np.asarray(X,dtype=np.float64);labels=np.asarray(labels)
    classes=np.unique(labels);means=np.stack([X[labels==c].mean(0) for c in classes])
    scatter=np.array([np.linalg.norm(X[labels==c]-means[i],axis=1).mean() for i,c in enumerate(classes)])
    dist=np.linalg.norm(means[:,None]-means[None,:],axis=2);ratios=np.zeros_like(dist)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i!=j:ratios[i,j]=(scatter[i]+scatter[j])/dist[i,j]
    return dict(means=means,scatter=scatter,centroid_distance=dist,
                pair_ratios=ratios,worst_ratio=ratios.max(1),index=float(ratios.max(1).mean()))

def dtw(X,Y):
    X,Y=np.asarray(X),np.asarray(Y);cost=((X[:,None]-Y[None,:])**2).sum(-1)
    N,M=cost.shape;D=np.full((N,M),np.inf);back={}
    D[0,0]=cost[0,0]
    for i in range(N):
        for j in range(M):
            if i==j==0:continue
            options=[]
            if i and j:options.append((D[i-1,j-1],i-1,j-1))
            if i:options.append((D[i-1,j],i-1,j))
            if j:options.append((D[i,j-1],i,j-1))
            score,ii,jj=min(options,key=lambda z:z[0]);D[i,j]=cost[i,j]+score;back[i,j]=(ii,jj)
    path=[(N-1,M-1)]
    while path[-1]!=(0,0):path.append(back[path[-1]])
    return dict(local_cost=cost,accumulated_cost=D,path=path[::-1],total=float(D[-1,-1]))

def five_point_gradient(fn,x,step=1e-4):
    x=np.asarray(x,dtype=np.float64);out=np.empty_like(x)
    for idx in np.ndindex(x.shape):
        values=[]
        for mult in [2,1,-1,-2]:
            z=x.copy();z[idx]+=mult*step;values.append(float(fn(z)))
        out[idx]=(-values[0]+8*values[1]-8*values[2]+values[3])/(12*step)
    return out

def jsonable(x):
    if isinstance(x,np.ndarray): return jsonable(x.tolist())
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [jsonable(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x):return None
    return x
