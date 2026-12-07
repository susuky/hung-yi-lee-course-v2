from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
def render():
    v=np.load(OUT/"fixed-study.npz");axis=v["axis"];xx,yy=np.meshgrid(axis,axis)
    names=["clip_001","clip_01","gp_10"];titles=["Clip +/-0.01","Clip +/-0.1","Gradient penalty (lambda=10)"]
    fig,axs=plt.subplots(1,3,figsize=(13.6,4.4),constrained_layout=True)
    for ax,name,title in zip(axs,names,titles):
        z=v[name+"_surface"];z=z-z.mean()
        cs=ax.contour(xx,yy,z,levels=12,linewidths=.9,cmap="viridis")
        ax.scatter(v["fake"][:700,0],v["fake"][:700,1],s=4,c="#d87639",alpha=.3,label="Fixed fake")
        ax.scatter(v["real"][:400,0],v["real"][:400,1],s=5,c="#145d53",alpha=.7,label="Real")
        ax.set(xlim=(-3,3),ylim=(-3,3),aspect="equal",title=title)
        fig.colorbar(cs,ax=ax,shrink=.72,label="Centered critic score")
    axs[0].legend(fontsize=8)
    fig.suptitle("Same fixed generator, data batches, initialization and RMSprop")
    fig.savefig(OUT/"fixed-critic-surfaces.png",dpi=145);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    for j,(name,title) in enumerate(zip(names,titles)):
        weights=v[name+"_weights"];norms=v[name+"_norms"]
        axs[0,j].hist(weights,bins=60,color="#365e91")
        axs[0,j].set(title=title,xlabel="Parameter value",ylabel="Count")
        axs[0,j].xaxis.set_major_locator(MaxNLocator(5))
        axs[0,j].xaxis.set_major_formatter(FormatStrFormatter("%.3g"))
        bins=np.geomspace(max(norms.min()*.9,1e-8),norms.max()*1.1,40)
        axs[1,j].hist(norms,bins=bins,color="#a46433")
        axs[1,j].axvline(1,color="#222",ls="--",lw=1)
        axs[1,j].set(xscale="log",xlim=(.00003,10),xlabel="Input gradient norm (log scale)",ylabel="Count")
    fig.suptitle("Clipped parameters accumulate at the boundary; GP acts on input gradients")
    fig.savefig(OUT/"fixed-critic-diagnostics.png",dpi=150);plt.close(fig)
if __name__=="__main__":render()
