"""Portable DSP pieces used by the 2019 statistical VC tutorial experiment.

freqt/mc2b/mlsadf follow the SPTK recurrences distributed with pysptk 1.0.1;
sp2mc/mc2sp and frame interpolation follow pysptk/conversion.py and
pysptk/synthesis.py. Their original sources and licenses are preserved in
sources/repos/pysptk-1.0.1/. See statistical_voice_conversion2019-LICENSE.txt.

This NumPy/Numba port is used because this Windows Python has no C compiler.
It is a separately executed port, not the installed pysptk extension.
"""
import numpy as np
from numba import njit
from scipy.signal import firwin, lfilter
import pyworld

@njit(cache=True)
def freqt_one(c, order, alpha):
    g=np.zeros(order+1)
    d=np.zeros(order+1)
    beta=1-alpha*alpha
    for n in range(len(c)-1,-1,-1):
        d[0]=g[0]; g[0]=c[n]+alpha*d[0]
        if order>=1:
            d[1]=g[1]; g[1]=beta*d[0]+alpha*d[1]
        for j in range(2,order+1):
            d[j]=g[j]; g[j]=d[j-1]+alpha*(d[j]-g[j-1])
    return g

@njit(cache=True)
def freqt_batch(c, order, alpha):
    out=np.empty((len(c),order+1))
    for i in range(len(c)):out[i]=freqt_one(c[i],order,alpha)
    return out

def sp2mc(power, order=34, alpha=.455):
    one=np.ndim(power)==1
    power=np.atleast_2d(power)
    cep=np.fft.irfft(np.log(power),axis=1)
    cep[:,0]/=2
    out=freqt_batch(np.ascontiguousarray(cep),order,alpha)
    return out[0] if one else out

def mc2sp(mc, alpha=.455, fftlen=1024):
    one=np.ndim(mc)==1
    c=freqt_batch(np.ascontiguousarray(np.atleast_2d(mc)),fftlen//2,-alpha)
    c[:,0]*=2
    sym=np.zeros((len(c),fftlen))
    sym[:,:fftlen//2+1]=c
    sym[:,fftlen//2+1:]=c[:,1:fftlen//2][:,::-1]
    out=np.exp(np.fft.rfft(sym,axis=1).real)
    return out[0] if one else out

def mc2b(mc,alpha=.455):
    b=np.array(mc,dtype=np.float64,copy=True)
    for j in range(b.shape[-1]-2,-1,-1):b[...,j]-=alpha*b[...,j+1]
    return b

@njit(cache=True)
def _mlsadf_sample(x,b,alpha,d1,d2,pt):
    # Pade order 4, as pysptk.synthesis.MLSADF default.
    pade=np.array([1.,.4999273,.1067005,.01170221,.0005656279])
    pd=4;m=len(b)-1;aa=1-alpha*alpha
    out=0.
    for i in range(pd,0,-1):
        d1[i]=aa*d1[pd+i]+alpha*d1[i]
        d1[pd+1+i]=d1[i]*b[1]
        v=d1[pd+1+i]*pade[i]
        x+=v if i%2 else -v
        out+=v
    d1[pd+1]=x
    x+=out
    out=0.
    for i in range(pd,0,-1):
        k=i-1
        d2[k,0]=pt[i-1]
        d2[k,1]=aa*d2[k,0]+alpha*d2[k,1]
        y=0.
        for j in range(2,m+1):
            d2[k,j]+=alpha*(d2[k,j+1]-d2[k,j-1])
            y+=d2[k,j]*b[j]
        for j in range(m+1,1,-1):d2[k,j]=d2[k,j-1]
        pt[i]=y
        v=pt[i]*pade[i]
        x+=v if i%2 else -v
        out+=v
    pt[0]=x
    return x+out

@njit(cache=True)
def mlsa_from_b(source,b,hop=110,alpha=.455):
    y=np.zeros_like(source)
    d1=np.zeros(10)
    d2=np.zeros((4,b.shape[1]+1))
    pt=np.zeros(5)
    for frame in range(len(b)):
        start=frame*hop
        if start+hop>len(source):break
        prev=b[max(0,frame-1)].copy()
        slope=(b[frame]-prev)/hop
        for j in range(hop):
            x=source[start+j]*np.exp(prev[0])
            y[start+j]=_mlsadf_sample(x,prev,alpha,d1,d2,pt)
            prev+=slope
    return y

def mlsa(source,mc,hop=110,alpha=.455):
    return mlsa_from_b(np.ascontiguousarray(source,dtype=np.float64),
                       np.ascontiguousarray(mc2b(mc,alpha)),hop,alpha)

def highpass(x,fs=22050):
    return lfilter(firwin(255,70/(fs//2),pass_zero=False),1,
                   np.asarray(x,dtype=np.float64))

def extract_world(x,fs=22050,floor=50,ceiling=190,hop=110,order=34,alpha=.455):
    period=hop/fs*1000
    f0,t=pyworld.harvest(np.asarray(x,dtype=np.float64),fs,
                        f0_floor=floor,f0_ceil=ceiling,frame_period=period)
    sp=pyworld.cheaptrick(x,f0,t,fs,fft_size=1024)
    ap=pyworld.d4c(x,f0,t,fs,fft_size=1024)
    power=(sp[:,0]+sp[:,-1]+2*sp[:,1:-1].sum(axis=1))/1024
    npow=10*np.log10(power/power.mean())
    return dict(f0=f0,times=t,mcep=sp2mc(sp,order,alpha),npow=npow,
                codeap=pyworld.code_aperiodicity(ap,fs),sp=sp,ap=ap)

def world_synthesis(f0,mc,ap,fs=22050,hop=110,alpha=.455,reference_mc=None):
    mc=np.array(mc,dtype=np.float64,copy=True)
    if reference_mc is not None:
        # Sprocket modifies c0 using the ratio of spectral energies.
        p_ref=mc2energy(reference_mc,alpha)
        p_cv=mc2energy(mc,alpha)
        mc[:,0]+=.5*np.log(p_ref/p_cv)
    return pyworld.synthesize(np.ascontiguousarray(f0),
        np.ascontiguousarray(mc2sp(mc,alpha)),np.ascontiguousarray(ap),
        fs,frame_period=hop/fs*1000)

def delta_sprocket(x):
    # The IS19 delta function: backward difference, first row uses x1-x0.
    x=np.asarray(x); d=np.empty_like(x);d[1:]=x[1:]-x[:-1];d[0]=d[1]
    return np.concatenate([x,d],axis=1)

@njit(cache=True)
def c2ir_batch(c):
 out=np.zeros_like(c)
 for row in range(len(c)):
  out[row,0]=np.exp(c[row,0])
  for n in range(1,c.shape[1]):
   for k in range(1,n+1):out[row,n]+=k*c[row,k]*out[row,n-k]/n
 return out

def mc2energy(mc,alpha=.455,irlen=256):
 c=freqt_batch(np.ascontiguousarray(mc),irlen-1,-alpha)
 return np.sum(c2ir_batch(c)**2,axis=1)
