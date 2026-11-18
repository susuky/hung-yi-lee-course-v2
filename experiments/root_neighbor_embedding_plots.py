"""Figures for the neighbor-embedding follow-along."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS=plt.get_cmap("tab10")
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                     "figure.facecolor":"#faf9f5","axes.facecolor":"#faf9f5"})
def save(fig,out,name):
    path=Path(out)/name
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=145,bbox_inches="tight")
    plt.close(fig)
    return path

def equal(ax,title):
    ax.set_title(title,loc="left",fontweight="bold")
    ax.set_aspect("equal",adjustable="box")
    ax.set_xticks([]);ax.set_yticks([])

def barycentric(g,out):
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    sets=[(g["lle_neighbors"],g["lle_point"],"Original triangle"),
          (g["new_neighbors"],g["new_point_same_weights"],"Keep weights, move neighbors")]
    for ax,(neighbors,point,title) in zip(axes,sets):
        n=np.array(neighbors);p=np.array(point)
        ax.fill(n[:,0],n[:,1],color="#94b9d7",alpha=.3)
        ax.plot(*np.vstack([n,n[0]]).T,color="#5685a6")
        for i,(xy,w) in enumerate(zip(n,g["lle_weights"])):
            ax.scatter(*xy,s=80,color=COLORS(i))
            ax.annotate(f"N{i+1}: {w:.1f}",xy,xytext=(4,8),textcoords="offset points",fontsize=10)
        ax.scatter(*p,s=110,marker="*",color="#b52f38",zorder=4)
        ax.annotate(f" x = ({p[0]:.1f}, {p[1]:.1f})",p,xytext=(8,-12),textcoords="offset points")
        ax.set_xlim(-.15,2.15);ax.set_ylim(-.15,1.3)
        ax.set_aspect("equal");ax.set_title(title,loc="left",fontweight="bold")
    fig.suptitle("LLE: reconstruct one point with weights 0.5, 0.2, 0.3",fontsize=14)
    return save(fig,out,"lle-weights.png")

def graph(g,out):
    fig=plt.figure(figsize=(13,7));grid=fig.add_gridspec(2,3,height_ratios=[1,1.1])
    for pos,key in enumerate(["W","D","L"]):
        ax=fig.add_subplot(grid[0,pos]);a=np.array(g[key])
        ax.imshow(a,cmap="RdBu_r",vmin=-2,vmax=2)
        for i in range(4):
            for j in range(4):ax.text(j,i,f"{a[i,j]:g}",ha="center",va="center",color="white" if abs(a[i,j])>1.5 else "#172d42")
        ax.set_xticks(range(4),["A","B","C","D"]);ax.set_yticks(range(4),["A","B","C","D"])
        ax.set_title(key,loc="left",fontweight="bold")
    ax=fig.add_subplot(grid[1,:2]);y=np.array(g["embedding"])
    ax.plot(y,np.zeros(4),"-o",color="#31688e",markersize=10)
    for i,v in enumerate(y):ax.annotate(f"{'ABCD'[i]}\n{v:.4f}",(v,0),xytext=(0,12),textcoords="offset points",ha="center")
    ax.set_ylim(-.1,.15);ax.set_yticks([])
    ax.set_title(f"First nonconstant eigenvector: energy = {g['energy']:.4f}; weighted norm = {g['weighted_norm']:.1f}",loc="left",fontsize=11)
    ax=fig.add_subplot(grid[1,2]);s=g["scaled_full_rank_example"]
    ax.bar(["Z","0.001 Z"],[s["energy"],s["scaled_energy"]],color=["#527b9a","#b45c4b"])
    ax.set_yscale("log");ax.set_ylabel("Graph energy")
    ax.set_title("Both matrices have rank 2",loc="left",fontsize=11)
    for i,v in enumerate([s["energy"],s["scaled_energy"]]):ax.text(i,v*1.5,f"{v:g}",ha="center")
    fig.tight_layout()
    return save(fig,out,"laplacian-and-scale.png")

def curve_overview(c,out):
    x=np.array(c["coordinates"]);t=np.array(c["color_parameter"])
    fig=plt.figure(figsize=(14,4.3));ax=fig.add_subplot(131,projection="3d")
    ax.scatter(x[:,0],x[:,2],x[:,1],c=t,cmap="viridis",s=8)
    pair=x[c["shortcut_pair"]["indices"]]
    ax.plot(pair[:,0],pair[:,2],pair[:,1],color="#dc4c39",lw=3)
    ax.set_title(f"{len(x)} points on an S surface",loc="left")
    ax.set_xlabel("x");ax.set_ylabel("z");ax.set_zlabel("height");ax.view_init(elev=20,azim=-70)
    for pos,key,title in [(132,"unfolded","Known unrolled coordinates"),(133,"pca_coordinates","PCA projection")]:
        ax=fig.add_subplot(pos);y=np.array(c[key]);ax.scatter(*y.T,c=t,cmap="viridis",s=8)
        equal(ax,title)
    fig.tight_layout()
    return save(fig,out,"s-curve-and-pca.png")

def curve_neighbors(c,out):
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    t=np.array(c["color_parameter"])
    for ax,(k,r) in zip(axes.ravel(),c["lle"].items()):
        y=np.array(r["coordinates"]);ax.scatter(*y.T,c=t,cmap="viridis",s=10)
        equal(ax,f"k = {k}\n10-neighbor retention: {r['intrinsic_neighbor_retention']:.1%}")
        ax.set_xlabel(f"Connected components: {r['connected_components']}")
    fig.suptitle("Same S surface; change only the LLE neighborhood size",fontsize=14)
    fig.tight_layout()
    return save(fig,out,"lle-neighborhoods.png")

def curve_new(c,out):
    key=str(c["reference_neighbors"]);old=np.array(c["lle"][key]["coordinates"])
    new=np.array(c["new_input_coordinates"])
    fig,ax=plt.subplots(figsize=(8,6))
    ax.scatter(*old.T,c=c["color_parameter"],cmap="viridis",s=12,alpha=.45)
    ax.scatter(*new.T,c=c["new_input_colors"],cmap="viridis",s=120,marker="*",edgecolors="black",linewidths=.7)
    equal(ax,"LLE.transform\n20 new points in the existing map")
    return save(fig,out,"lle-new-points.png")

def probabilities(t,out):
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,key,title in zip(axes,["conditional","joint_p","initial_q"],["Conditional p(j | i): each row sums to 1","Symmetric P: all entries sum to 1","Initial Q: all entries sum to 1"]):
        a=np.array(t[key]);im=ax.imshow(a,cmap="Blues",vmin=0,vmax=np.max(a))
        for i in range(4):
            for j in range(4):ax.text(j,i,f"{a[i,j]:.3f}",ha="center",va="center",color="white" if a[i,j]>.6*np.max(a) else "#172d42",fontsize=10)
        ax.set_title(title,fontsize=11,loc="left")
        ax.set_xticks(range(4),["A","B","C","D"]);ax.set_yticks(range(4),["A","B","C","D"])
    fig.tight_layout()
    return save(fig,out,"four-point-probabilities.png")

def kernels(t,out):
    x=np.linspace(0,5,300);fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax in axes:
        ax.plot(x,np.exp(-x*x),label="Gaussian exp(-d²)",lw=2,color="#347e9b")
        ax.plot(x,1/(1+x*x),label="Student t: 1/(1+d²)",lw=2,color="#c27042")
        ax.set_xlabel("Distance d");ax.set_ylabel("Unnormalized kernel height");ax.legend(frameon=False)
    axes[0].set_title("Equal distance",loc="left")
    axes[1].set_yscale("log");axes[1].set_ylim(.001,1.2);axes[1].set_title("Tail detail",loc="left")
    fig.tight_layout()
    return save(fig,out,"gaussian-and-student.png")

def gradient(t,out):
    fig,axes=plt.subplots(1,2,figsize=(11,4.5));y=np.array(t["initial_y"]);g=np.array(t["initial_gradient"])
    ax=axes[0];ax.quiver(y[:,0],y[:,1],-g[:,0],-g[:,1],angles="xy",scale_units="xy",scale=.2,width=.006,color="#bc6544")
    ax.scatter(*y.T,c=[COLORS(i) for i in range(4)],s=45,zorder=4)
    for i,p in enumerate(y):ax.annotate("ABCD"[i],p,xytext=(7,5),textcoords="offset points")
    equal(ax,"First descent direction\narrows enlarged ×5")
    ax.set_xlim(-.9,.9);ax.set_ylim(-.9,.9)
    hist=t["history"];axes[1].plot([r["step"] for r in hist],[r["kl"] for r in hist],lw=2,color="#347e9b")
    axes[1].set_xlabel("Gradient updates");axes[1].set_ylabel("KL(P || Q)")
    axes[1].set_title(f"{hist[0]['kl']:.4f} → {hist[-1]['kl']:.4f}",loc="left")
    fig.tight_layout()
    return save(fig,out,"four-point-gradient.png")

def snapshots(t,out):
    fig,axes=plt.subplots(1,5,figsize=(15,3.3))
    all_y=np.concatenate([np.array(s["coordinates"]) for s in t["snapshots"]])
    limit=float(np.max(np.abs(all_y)))*1.15
    for ax,s in zip(axes,t["snapshots"]):
        y=np.array(s["coordinates"]);ax.scatter(*y.T,c=[COLORS(i) for i in range(4)],s=70)
        for a,b in [(0,1),(2,3)]:ax.plot(y[[a,b],0],y[[a,b],1],color="#7c858c",alpha=.5)
        for a,b in [(0,1),(2,3)]:
            if np.linalg.norm(y[a]-y[b])<.15:
                ax.annotate(f"{'ABCD'[a]} / {'ABCD'[b]}",y[[a,b]].mean(axis=0),xytext=(4,7),textcoords="offset points")
            else:
                for i in [a,b]:ax.annotate("ABCD"[i],y[i],xytext=(4,5),textcoords="offset points")
        equal(ax,f"step {s['step']}\nKL {s['kl']:.4f}");ax.set_xlim(-limit,limit);ax.set_ylim(-limit,limit)
    fig.tight_layout()
    return save(fig,out,"four-point-steps.png")

def digit_samples(d,out):
    labels=np.array(d["labels"]);images=np.array(d["images"])
    fig,axes=plt.subplots(3,10,figsize=(12,4.5))
    for col in range(10):
        rows=np.flatnonzero(labels==col)[:3]
        for row,index in enumerate(rows):
            ax=axes[row,col];ax.imshow(images[index],cmap="gray_r",vmin=0,vmax=16,interpolation="nearest")
            ax.set_axis_off()
            if row==0:ax.set_title(f"label {col}")
    fig.suptitle("Actual input: 8 × 8 optical digit images, 64 features",fontsize=14)
    fig.tight_layout()
    return save(fig,out,"optical-digit-inputs.png")

def digit_legend(fig):
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],marker="o",linestyle="",color=COLORS(i),label=str(i),markersize=6) for i in range(10)]
    fig.legend(handles=handles,loc="lower center",ncol=10,frameon=False,bbox_to_anchor=(.5,0))
    fig.tight_layout(rect=(0,.08,1,1))

def digit_perplexity(d,out):
    labels=np.array(d["labels"]);fig,axes=plt.subplots(1,3,figsize=(14,4.6))
    for ax,key in zip(axes,["p5","reference","p80"]):
        r=d["maps"][key];y=np.array(r["coordinates"]);ax.scatter(*y.T,c=labels,cmap="tab10",vmin=0,vmax=9,s=12,alpha=.85)
        equal(ax,f"perplexity {r['perplexity']}\nneighbors kept {r['original_neighbor_retention']:.1%}")
    fig.suptitle(f"Same {d['selected_count']} images, PCA 50, PCA initialization, seed 42",fontsize=13)
    digit_legend(fig)
    return save(fig,out,"digit-perplexities.png")

def digit_initialization(d,out):
    labels=np.array(d["labels"]);fig,axes=plt.subplots(1,3,figsize=(14,4.6))
    for ax,key in zip(axes,["reference","random42","random7"]):
        r=d["maps"][key];y=np.array(r["coordinates"]);ax.scatter(*y.T,c=labels,cmap="tab10",vmin=0,vmax=9,s=12,alpha=.85)
        equal(ax,f"{r['init']} init; seed {r['seed']}\nneighbors kept {r['original_neighbor_retention']:.1%}")
    fig.suptitle(f"Same {d['selected_count']} images; perplexity {d['maps']['reference']['perplexity']}",fontsize=13)
    digit_legend(fig)
    return save(fig,out,"digit-initializations.png")

def digit_statistics(d,out):
    records=list(d["maps"].values())
    labels=[f"p={r['perplexity']}\n{r['init']} / {r['seed']}" for r in records]
    x=np.arange(len(records));fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    axes[0].bar(x,[r["original_neighbor_retention"] for r in records],color="#347e9b")
    axes[0].axhline(d["pca_neighbor_retention"],color="#c27042",ls="--",label="PCA 50")
    axes[0].set_title("Keep the same 10 input-space neighbors",loc="left")
    axes[1].bar(x,[r["same_label_neighbors"] for r in records],color="#739b73")
    axes[1].axhline(d["original_same_label_neighbors"],color="#c27042",ls="--",label="Original 64 features")
    axes[1].set_title("Neighbors with the same digit label",loc="left")
    for ax in axes:
        ax.set_xticks(x,labels,fontsize=9);ax.set_ylim(0,1);ax.legend(frameon=False,loc="lower left")
    fig.tight_layout()
    return save(fig,out,"digit-neighbor-statistics.png")
