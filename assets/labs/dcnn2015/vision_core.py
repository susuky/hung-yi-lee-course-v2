"""Small float64 building blocks for the DCNN2015 illustrated lessons.

The original slide/paper conventions are identified in the lesson. These
functions define the finite-array conventions used by the new worked examples.
"""
from __future__ import annotations
import math
import numpy as np

def pair(v):
    return (int(v),int(v)) if np.isscalar(v) else tuple(map(int,v))

def conv2d(x,w,b=None,stride=1,padding=0,groups=1):
    x=np.asarray(x,dtype=np.float64);w=np.asarray(w,dtype=np.float64)
    sh,sw=pair(stride);ph,pw=pair(padding)
    n,c,h,wi=x.shape;k,cg,r,s=w.shape
    assert c==cg*groups and k%groups==0
    xp=np.pad(x,((0,0),(0,0),(ph,ph),(pw,pw)))
    patches=np.lib.stride_tricks.sliding_window_view(xp,(r,s),axis=(2,3))
    patches=patches[:,:,::sh,::sw]
    out=np.empty((n,k,patches.shape[2],patches.shape[3]),dtype=np.float64)
    kg=k//groups
    for g in range(groups):
        out[:,g*kg:(g+1)*kg]=np.einsum('ncpqrs,kcrs->nkpq',
            patches[:,g*cg:(g+1)*cg],w[g*kg:(g+1)*kg],optimize=False)
    if b is not None:out+=np.asarray(b)[None,:,None,None]
    return out

def conv2d_backward(x,w,dy,stride=1,padding=0,groups=1):
    x=np.asarray(x,dtype=np.float64);w=np.asarray(w,dtype=np.float64)
    dy=np.asarray(dy,dtype=np.float64)
    sh,sw=pair(stride);ph,pw=pair(padding)
    n,c,h,wi=x.shape;k,cg,r,s=w.shape;kg=k//groups
    xp=np.pad(x,((0,0),(0,0),(ph,ph),(pw,pw)))
    dxp=np.zeros_like(xp);dw=np.zeros_like(w)
    for a in range(n):
        for o in range(k):
            start=(o//kg)*cg
            for p in range(dy.shape[2]):
                for q in range(dy.shape[3]):
                    z=dy[a,o,p,q]
                    patch=xp[a,start:start+cg,p*sh:p*sh+r,q*sw:q*sw+s]
                    dw[o]+=z*patch
                    dxp[a,start:start+cg,p*sh:p*sh+r,q*sw:q*sw+s]+=z*w[o]
    return dxp[:,:,ph:ph+h,pw:pw+wi],dw,dy.sum((0,2,3))

def corr2(x,k,padding=0,stride=1):
    return conv2d(np.asarray(x)[None,None],np.asarray(k)[None,None],
                  stride=stride,padding=padding)[0,0]

def pool2(x,kernel=2,stride=2,mode='max'):
    x=np.asarray(x,dtype=np.float64)
    kh,kw=pair(kernel);sh,sw=pair(stride)
    p=(x.shape[-2]-kh)//sh+1;q=(x.shape[-1]-kw)//sw+1
    y=np.empty(x.shape[:-2]+(p,q));switch=np.empty(y.shape,dtype=np.int64)
    for i in range(p):
        for j in range(q):
            patch=x[...,i*sh:i*sh+kh,j*sw:j*sw+kw]
            flat=patch.reshape(x.shape[:-2]+(kh*kw,))
            switch[...,i,j]=np.argmax(flat,axis=-1)
            if mode=='max':y[...,i,j]=flat.max(-1)
            elif mode=='mean':y[...,i,j]=flat.mean(-1)
            elif mode=='l2':y[...,i,j]=np.sqrt((flat*flat).sum(-1))
            else:raise ValueError(mode)
    return y,switch

def pool2_backward(x,dy,kernel=2,stride=2,mode='max'):
    x=np.asarray(x,dtype=np.float64);dy=np.asarray(dy,dtype=np.float64)
    kh,kw=pair(kernel);sh,sw=pair(stride)
    y,swit=pool2(x,kernel,stride,mode);dx=np.zeros_like(x)
    for prefix in np.ndindex(x.shape[:-2]):
        for i in range(y.shape[-2]):
            for j in range(y.shape[-1]):
                idx=prefix+(i,j);z=dy[idx];sl=prefix+(slice(i*sh,i*sh+kh),slice(j*sw,j*sw+kw))
                if mode=='max':
                    a,b=divmod(int(swit[idx]),kw)
                    dx[prefix+(i*sh+a,j*sw+b)]+=z
                elif mode=='mean':dx[sl]+=z/(kh*kw)
                elif y[idx]!=0:dx[sl]+=z*x[sl]/y[idx]
    return dx

def spp(x,levels=(1,2,3)):
    """C,H,W; level-major, then channel, row, column; half-open bins."""
    x=np.asarray(x,dtype=np.float64);c,h,w=x.shape
    values=[];bins=[]
    for level in levels:
        for ch in range(c):
            for i in range(level):
                a=math.floor(i*h/level);b=math.ceil((i+1)*h/level)
                for j in range(level):
                    l=math.floor(j*w/level);r=math.ceil((j+1)*w/level)
                    patch=x[ch,a:b,l:r]
                    ii,jj=np.unravel_index(int(np.argmax(patch)),patch.shape)
                    values.append(float(patch[ii,jj]))
                    bins.append({'level':int(level),'channel':ch,'row':i,'column':j,
                        'bounds':[a,b,l,r],'winner':[ch,a+int(ii),l+int(jj)]})
    return np.asarray(values),bins

def spp_backward(shape,bins,dy):
    dx=np.zeros(shape,dtype=np.float64)
    for row,z in zip(bins,dy):dx[tuple(row['winner'])]+=z
    return dx

def sobel(x):
    x=np.asarray(x,dtype=np.float64)
    kx=np.array([[-1,0,1],[-2,0,2],[-1,0,1]],dtype=np.float64)
    xp=np.pad(x,1,mode='reflect')
    gx=corr2(xp,kx);gy=corr2(xp,kx.T)
    return gx,gy,np.hypot(gx,gy),np.mod(np.arctan2(gy,gx),2*np.pi)

def soft_orientation_hist(mag,angle,bins=8,period=2*np.pi):
    mag=np.asarray(mag,dtype=np.float64).ravel()
    z=np.mod(np.asarray(angle,dtype=np.float64).ravel(),period)*bins/period
    lo=np.floor(z).astype(int);f=z-lo
    hist=np.zeros(bins)
    np.add.at(hist,lo%bins,mag*(1-f))
    np.add.at(hist,(lo+1)%bins,mag*f)
    return hist

def phog(magnitude,angle,bins=8,levels=2,edge_mask=None,period=2*np.pi):
    """Spatial pyramid over one gradient image; globally L1 normalized."""
    m=np.asarray(magnitude,dtype=np.float64);a=np.asarray(angle,dtype=np.float64)
    if edge_mask is not None:m=m*np.asarray(edge_mask,dtype=bool)
    h,w=m.shape;raw=[];cells=[]
    for ell in range(levels+1):
        d=2**ell
        for i in range(d):
            t=i*h//d;b=(i+1)*h//d
            for j in range(d):
                l=j*w//d;r=(j+1)*w//d
                hist=soft_orientation_hist(m[t:b,l:r],a[t:b,l:r],bins,period)
                raw.extend(hist);cells.append({'level':ell,'row':i,'column':j,
                    'bounds':[t,b,l,r],'histogram':hist.tolist()})
    raw=np.asarray(raw)
    return (raw/raw.sum() if raw.sum()>0 else raw.copy()),raw,cells

def gaussian_kernel(sigma,radius=None):
    radius=int(math.ceil(3*sigma)) if radius is None else int(radius)
    yy,xx=np.mgrid[-radius:radius+1,-radius:radius+1]
    k=np.exp(-(xx*xx+yy*yy)/(2*sigma*sigma))
    return k/k.sum()

def blur(x,sigma,radius=None):
    k=gaussian_kernel(sigma,radius)
    xp=np.pad(np.asarray(x,dtype=np.float64),k.shape[0]//2,mode='reflect')
    return corr2(xp,k)

def gabor_features(x,scales=(.8,1.2,1.8,2.5),wavelengths=(2.,3.,4.,6.),orientations=6,radius=3):
    x=np.asarray(x,dtype=np.float64)
    yy,xx=np.mgrid[-radius:radius+1,-radius:radius+1]
    xp=np.pad(x,radius,mode='reflect');rows=[];features=[]
    for s,(sigma,wave) in enumerate(zip(scales,wavelengths)):
        for o in range(orientations):
            theta=o*np.pi/orientations
            u=xx*np.cos(theta)+yy*np.sin(theta)
            envelope=np.exp(-(xx*xx+yy*yy)/(2*sigma*sigma))
            even=envelope*np.cos(2*np.pi*u/wave)
            odd=envelope*np.sin(2*np.pi*u/wave)
            norm=np.sqrt((even**2+odd**2).sum());even/=norm;odd/=norm
            re=corr2(xp,even);im=corr2(xp,odd);energy=np.hypot(re,im)
            mu=float(energy.mean());sd=float(energy.std(ddof=0))
            features.extend([mu,sd]);rows.append({'scale':s,'sigma':sigma,'wavelength':wave,
                'orientation_index':o,'theta':theta,'even':even,'odd':odd,
                'real_response':re,'imag_response':im,'energy':energy,'mean':mu,'std':sd})
    return np.asarray(features),rows

def sift_descriptor(magnitude,angle,main_angle=0.,cells=4,bins=8,spacing=4.):
    """Finite 16x16-style example: Gaussian and trilinear spatial/angular votes."""
    m=np.asarray(magnitude,dtype=np.float64);a=np.asarray(angle,dtype=np.float64)
    h,w=m.shape;hist=np.zeros((cells,cells,bins))
    sigma=cells*spacing/2
    votes=[]
    for i in range(h):
        for j in range(w):
            x=j-(w-1)/2;y=i-(h-1)/2
            xr=np.cos(main_angle)*x+np.sin(main_angle)*y
            yr=-np.sin(main_angle)*x+np.cos(main_angle)*y
            xb=xr/spacing+(cells-1)/2;yb=yr/spacing+(cells-1)/2
            ob=((a[i,j]-main_angle)%(2*np.pi))*bins/(2*np.pi)
            x0=int(np.floor(xb));y0=int(np.floor(yb));o0=int(np.floor(ob))
            magnitude=m[i,j]*np.exp(-(x*x+y*y)/(2*sigma*sigma))
            for yi in (y0,y0+1):
                if not 0<=yi<cells:continue
                for xi in (x0,x0+1):
                    if not 0<=xi<cells:continue
                    for oi in (o0,o0+1):
                        v=magnitude*(1-abs(xb-xi))*(1-abs(yb-yi))*(1-abs(ob-oi))
                        hist[yi,xi,oi%bins]+=v
            if i==h//2 and j==w//2:
                votes.append({'pixel':[i,j],'rotated':[xr,yr],'bin_coordinates':[xb,yb,ob],'weighted_magnitude':magnitude})
    raw=hist.ravel()
    n=np.linalg.norm(raw);unit=raw/n if n else raw.copy()
    clipped=np.minimum(unit,.2);norm=np.linalg.norm(clipped)
    final=clipped/norm if norm else clipped.copy()
    return final,{'raw':raw,'first_normalized':unit,'clipped':clipped,'sample_vote':votes}

def lrn(a,n=5,alpha=1e-4,beta=.75,k=2.):
    a=np.asarray(a,dtype=np.float64)
    # Odd n; channel-only vector example.
    assert a.ndim==1 and n%2==1
    denom=np.array([k+alpha*np.dot(a[max(0,i-n//2):min(len(a),i+n//2+1)],
                                  a[max(0,i-n//2):min(len(a),i+n//2+1)])
                    for i in range(len(a))])
    b=a*denom**(-beta)
    jac=np.zeros((len(a),len(a)))
    for i in range(len(a)):
        for j in range(len(a)):
            jac[i,j]=(denom[i]**(-beta) if i==j else 0.)
            if abs(i-j)<=n//2:
                jac[i,j]-=2*alpha*beta*a[i]*a[j]*denom[i]**(-beta-1)
    return b,denom,jac

def softmax(z,axis=-1):
    z=np.asarray(z,dtype=np.float64)
    ez=np.exp(z-z.max(axis=axis,keepdims=True))
    return ez/ez.sum(axis=axis,keepdims=True)

def iou(a,b):
    a=np.asarray(a);b=np.asarray(b)
    inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    aa=np.maximum(0,a[2:]-a[:2]).prod();bb=np.maximum(0,b[2:]-b[:2]).prod()
    return float(inter/(aa+bb-inter)) if aa+bb-inter else 0.

def nms(boxes,scores,threshold=.5):
    order=sorted(range(len(scores)),key=lambda i:(-scores[i],i));keep=[];trace=[]
    while order:
        a=order.pop(0);keep.append(a);left=[]
        for b in order:
            overlap=iou(boxes[a],boxes[b])
            drop=overlap>threshold
            trace.append({'selected':a,'candidate':b,'iou':overlap,'suppressed':drop})
            if not drop:left.append(b)
        order=left
    return keep,trace

def average_precision(tp,positives):
    tp=np.asarray(tp,dtype=np.float64);cum=tp.cumsum()
    recall=cum/positives;precision=cum/np.arange(1,len(tp)+1)
    envelope=np.maximum.accumulate(precision[::-1])[::-1]
    delta=np.diff(np.r_[0.,recall])
    return float(np.dot(delta,envelope)),recall,precision,envelope

def five_point(f,x,step=1e-4):
    x=np.asarray(x,dtype=np.float64);g=np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        xp=x.copy();xp[idx]+=2*step;a=f(xp)
        xp=x.copy();xp[idx]+=step;b=f(xp)
        xp=x.copy();xp[idx]-=step;c=f(xp)
        xp=x.copy();xp[idx]-=2*step;d=f(xp)
        g[idx]=(-a+8*b-8*c+d)/(12*step)
    return g

def serializable(x):
    if isinstance(x,np.ndarray):return serializable(x.tolist())
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):serializable(v)for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [serializable(v)for v in x]
    return x
