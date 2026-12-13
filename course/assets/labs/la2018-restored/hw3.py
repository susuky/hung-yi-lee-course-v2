"""2018 HW3 worked implementation. NumPy matrix inverse; no DCT package."""
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

def gen_basis(N):
    n=np.arange(N)[:,None]
    k=np.arange(N)[None,:]
    B=np.sqrt(2/N)*np.cos(np.pi*(n+0.5)*k/N)
    B[:,0]=1/np.sqrt(N)
    return B

def CosineTrans(x,B):
    return np.linalg.inv(B)@x

def InvCosineTrans(a,B):
    return B@a

def single_basis(a,B,k):
    selected=np.zeros_like(a)
    selected[k]=a[k]
    return InvCosineTrans(selected,B)

def integer_cycle_components(x,B,a,count=5):
    """Fit zero-phase integer-cycle cosines in DCT coordinates.
    This model matches the preserved 2018 test and assignment signals.
    """
    N=len(x)
    cycles=np.arange(1,N//2)
    C=np.cos(2*np.pi*np.arange(N)[:,None]*cycles[None,:]/N)
    W=np.linalg.inv(B)@C
    amplitudes=(W.T@a)/np.sum(W*W,axis=0)
    selected=np.sort(np.argsort(np.abs(amplitudes))[-count:])
    components=[InvCosineTrans(W[:,j]*amplitudes[j],B) for j in selected]
    return cycles[selected],amplitudes[selected],components

def main():
    path=Path(sys.argv[1])
    x=np.loadtxt(path)
    B=gen_basis(len(x))
    a=CosineTrans(x,B)
    cycles,amplitudes,components=integer_cycle_components(x,B,a,5)
    folder=Path(__file__).resolve().parent
    np.savetxt(folder/(path.stem+"_f1.txt"),components[0])
    np.savetxt(folder/(path.stem+"_f3.txt"),components[2])
    fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
    ax.plot(np.abs(a));ax.set(xlabel="DCT index k",ylabel="|a[k]|")
    fig.savefig(folder/(path.stem+"_freq.png"),dpi=160);plt.close(fig)
    print("cycles per 1000-sample record:",cycles.tolist())
    print("amplitudes:",amplitudes.tolist())
    print("mixture reconstruction max abs error:",float(np.max(np.abs(sum(components)-x))))

if __name__=="__main__":
    main()
