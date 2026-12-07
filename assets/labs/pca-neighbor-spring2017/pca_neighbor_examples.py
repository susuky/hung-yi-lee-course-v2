"""Small, recomputable examples for the 2017 PCA / Neighbor Embedding recording.
Run: python pca_neighbor_examples.py --output .
All examples are deterministic; the existing model-training artifacts remain separate.
"""
from pathlib import Path
import argparse
import json
import math
import numpy as np

def plain(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [plain(v) for v in value]
    return value

def kmeans_step(points=(0., 2., 8., 10.), centers=(0., 10.)):
    x=np.asarray(points,float); c=np.asarray(centers,float)
    distances=(x[:,None]-c[None,:])**2
    labels=distances.argmin(axis=1)
    counts=np.bincount(labels,minlength=len(c))
    updated=np.array([x[labels==j].mean() if counts[j] else c[j] for j in range(len(c))])
    old_sse=((x-c[labels])**2).sum()
    new_sse=((x-updated[labels])**2).sum()
    return plain(dict(points=x,initial_centers=c,squared_distances=distances,
                      assignments_zero_based=labels,counts=counts,updated_centers=updated,
                      initial_sse=old_sse,updated_sse=new_sse,
                      empty_cluster_rule="Keep its previous center in this demonstration."))

def pca_axes_and_whitening():
    x=np.array([[2.,1.],[1.,2.],[-1.,-2.],[-2.,-1.]])
    mean=x.mean(axis=0); centered=x-mean
    covariance=centered.T@centered/len(x)
    w=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
    eigenvalues=np.diag(w@covariance@w.T)
    scores=centered@w.T
    whitened=scores/np.sqrt(eigenvalues)
    score_covariance=scores.T@scores/len(x)
    whitened_covariance=whitened.T@whitened/len(x)
    q=w[1]; w1=w[0]
    alpha=float(q@covariance@q)
    # L=q^T C q-alpha(q^T q-1)-2 beta w1^T q.
    beta=float(w1@covariance@q-alpha*(w1@q))
    stationarity=covariance@q-alpha*q-beta*w1
    return plain(dict(points=x,mean=mean,normalization="1/N",covariance=covariance,
                      principal_axes_as_rows=w,eigenvalues=eigenvalues,scores=scores,
                      second_axis=dict(alpha=alpha,beta=beta,
                                       orthogonality=w1@q,stationarity_residual=stationarity),
                      score_covariance=score_covariance,whitened=whitened,
                      whitened_mean=whitened.mean(axis=0),
                      whitened_covariance=whitened_covariance))

def pokemon_variance(ratios=(.45190665,.18225358,.12979086,.12011089,.07142337,.04451466),
                     thresholds=(.9,.95,.99)):
    ratios=np.asarray(ratios,float); cumulative=ratios.cumsum()
    return plain(dict(source="PCA (v3).pptx, slide 25 speaker notes",
                      ratios=ratios,cumulative=cumulative,displayed_sum=ratios.sum(),
                      thresholds=[dict(threshold=float(t),
                                       retained_axes=int(np.searchsorted(cumulative,t,side="left")+1))
                                  for t in thresholds],
                      first_four_sum=cumulative[3],
                      note="Use the displayed decimal ratios directly; their sum differs from 1 by rounding."))

def original_figurine_factors():
    counts=np.array([[5,3,0,1],[4,3,0,1],[1,1,0,5],[1,0,4,4],[0,1,5,4]],float)
    people=["A","B","C","D","E"]
    characters=["Haruhi","Mikoto","Kosaki","Yui"]
    p=np.array([[.2,2.1],[.2,1.8],[1.3,.7],[1.9,.2],[2.2,0.]])
    q=np.array([[0.,2.2],[.1,1.5],[1.9,-.3],[2.2,.5]])
    missing=[(0,2),(1,2),(2,2),(3,1),(4,0)]
    displayed=[-.4,-.3,2.2,.6,.1]
    mask=np.ones_like(counts,dtype=bool)
    for i,j in missing: mask[i,j]=False
    product=p@q.T
    details=[]
    for (i,j),shown in zip(missing,displayed):
        terms=p[i]*q[j]
        details.append(dict(person=people[i],character=characters[j],
                            row=i,column=j,terms=terms,computed_from_displayed_factors=product[i,j],
                            value_printed_on_slide=shown,
                            computed_minus_printed=product[i,j]-shown))
    return plain(dict(people=people,characters=characters,full_initial_counts=counts,
                      observed_mask=mask,person_factors=p,item_factors=q,product=product,
                      missing_values=details,
                      source_note="The slide displays one-decimal factors and a separate set of filled values. The calculation here multiplies the displayed factors exactly."))

def kernel_row_scaling(weights=(.8,.15,.05),scale=7.5,distances=(1.,2.,3.),sigmas=(1.,2.)):
    weights=np.asarray(weights,float); distances=np.asarray(distances,float)
    scaled=scale*weights
    rows=[]
    for sigma in sigmas:
        kernel=np.exp(-(distances**2)/(2*sigma**2))
        rows.append(dict(sigma=float(sigma),kernel=kernel,probabilities=kernel/kernel.sum()))
    return plain(dict(weights=weights,scale=scale,scaled_weights=scaled,
                      original_sum=weights.sum(),scaled_sum=scaled.sum(),
                      original_probabilities=weights/weights.sum(),
                      scaled_probabilities=scaled/scaled.sum(),
                      distances=distances,gaussian_rows=rows))

def constrained_maximum():
    # f(x1,x2)=1-x1^2-x2^2; constraint x1+x2=1.
    x=np.array([.5,.5]); multiplier=1.
    gradient_f=-2*x; gradient_g=np.ones(2)
    return plain(dict(point=x,multiplier=multiplier,value=1-x@x,
                      constraint=x.sum()-1,gradient_f=gradient_f,gradient_constraint=gradient_g,
                      stationarity=gradient_f+multiplier*gradient_g,
                      reduced_polynomial=dict(constant=0.,linear=2.,quadratic=-2.),
                      reduced_second_derivative=-4.))

def evaluate():
    return dict(metadata=dict(title="2017 PCA and Neighbor Embedding: source-linked examples",
                              arithmetic="float64; row-data convention for computations",
                              examples_are_fixed=True,training_reused=True),
                kmeans=kmeans_step(),pca=pca_axes_and_whitening(),
                pokemon=pokemon_variance(),figurines=original_figurine_factors(),
                kernel=kernel_row_scaling(),lagrange=constrained_maximum())

def make_figures(results,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "savefig.dpi":160,"figure.facecolor":"white"})
    paths=[]
    def finish(fig,name):
        fig.tight_layout()
        path=out/name;fig.savefig(path,bbox_inches="tight");plt.close(fig)
        paths.append(path.name)
    r=results["kmeans"];x=np.asarray(r["points"]);labels=np.asarray(r["assignments_zero_based"])
    fig,axes=plt.subplots(1,2,figsize=(10,3))
    for ax,key,title,sse in zip(axes,["initial_centers","updated_centers"],
                              ["Before the center update","After the center update"],
                              [r["initial_sse"],r["updated_sse"]]):
        centers=np.asarray(r[key])
        for i in range(len(x)):
            ax.plot([x[i],centers[labels[i]]],[0,0],color=["#3377aa","#cf7335"][labels[i]%2],lw=4,alpha=.3)
        ax.scatter(x,np.zeros(len(x)),c=labels,cmap="tab10",s=90,zorder=3)
        ax.scatter(centers,np.zeros(len(centers)),marker="x",s=170,c="black",zorder=4)
        ax.set_title(f"{title}\nSSE = {sse:g}");ax.set_xlabel("Coordinate");ax.set_yticks([])
        ax.set_ylim(-.3,.3)
    finish(fig,"01-kmeans.png")
    r=results["pca"];fig,axes=plt.subplots(1,3,figsize=(11,3.6))
    for ax,key,title in zip(axes,["points","scores","whitened"],
                           ["Original centered data","Principal-component scores","Whitened scores"]):
        data=np.asarray(r[key]);ax.scatter(data[:,0],data[:,1],s=65,c=["#2d6a91","#c36b2b","#4d8c5e","#875fa8"])
        for i,(a,b) in enumerate(data):ax.annotate(str(i+1),(a,b),xytext=(5,5),textcoords="offset points")
        ax.axhline(0,c="gray",lw=.7);ax.axvline(0,c="gray",lw=.7);ax.set_aspect("equal")
        ax.set_title(title);ax.set_xlabel("First coordinate");ax.set_ylabel("Second coordinate")
        ax.set_xlim(-2.7,2.7);ax.set_ylim(-2.7,2.7)
    finish(fig,"02-pca-whitening.png")
    r=results["pokemon"];axesn=np.arange(1,len(r["ratios"])+1);fig,ax=plt.subplots(figsize=(8,4.4))
    ax.bar(axesn,np.asarray(r["ratios"])*100,color="#8ab4ca",label="One axis")
    ax.plot(axesn,np.asarray(r["cumulative"])*100,"o-",c="#b45d2b",label="Cumulative")
    for n,v in zip(axesn,r["cumulative"]):
        ax.annotate(f"{100*v:.4f}%",(n,100*v),xytext=(0,7),ha="center",textcoords="offset points",fontsize=8)
    ax.axhline(90,c="gray",ls="--",lw=.8,label="90% threshold")
    ax.set(xticks=axesn,ylim=(0,112),xlabel="Number of retained axes",ylabel="Explained variance (%)")
    ax.legend(loc="upper left");finish(fig,"03-pokemon-variance.png")
    r=results["figurines"];fig,axes=plt.subplots(1,2,figsize=(10,5))
    for ax,key,title in zip(axes,["full_initial_counts","product"],
                           ["Original complete count table","Inner products of displayed factors"]):
        a=np.asarray(r[key]);im=ax.imshow(a,cmap="Blues",vmin=-.5,vmax=5)
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                ax.text(j,i,f"{a[i,j]:g}" if key=="full_initial_counts" else f"{a[i,j]:.2f}",
                        ha="center",va="center",color="white" if a[i,j]>3.2 else "#172b43")
        if key=="product":
            for d in r["missing_values"]:
                from matplotlib.patches import Rectangle
                ax.add_patch(Rectangle((d["column"]-.5,d["row"]-.5),1,1,fill=False,ec="#e17b22",lw=2.5))
        ax.set(xticks=range(4),xticklabels=r["characters"],yticks=range(5),yticklabels=r["people"],title=title)
    finish(fig,"04-figurine-products.png")
    r=results["kernel"];fig,axes=plt.subplots(1,2,figsize=(10,4))
    j=np.arange(len(r["weights"]));width=.34
    axes[0].bar(j-width/2,r["original_probabilities"],width,label="Original kernel")
    axes[0].bar(j+width/2,r["scaled_probabilities"],width,label=f"Kernel times {r['scale']:g}")
    axes[0].set(xticks=j,xticklabels=[f"Neighbor {i+1}" for i in j],ylim=(0,1),ylabel="Conditional probability",title="A common multiplier cancels")
    for row in r["gaussian_rows"]:
        axes[1].plot(r["distances"],row["probabilities"],"o-",label=f"Gaussian sigma = {row['sigma']:g}")
    axes[1].set(xlabel="Distance to the query point",ylabel="Conditional probability",title="Changing width changes the ratios")
    for ax in axes:ax.legend()
    finish(fig,"05-kernel-normalization.png")
    r=results["lagrange"];t=np.linspace(-.25,1.25,301);f=1-t*t-(1-t)**2
    fig,ax=plt.subplots(figsize=(7,4));ax.plot(t,f,label="f(t, 1-t)")
    ax.scatter([r["point"][0]],[r["value"]],s=75,c="#be6a31",zorder=3)
    ax.annotate(f"Maximum ({r['point'][0]:g}, {r['value']:g})",
                (r["point"][0],r["value"]),xytext=(15,-60),textcoords="offset points")
    ax.set(xlabel="x1 = t; x2 = 1 - t",ylabel="1 - x1^2 - x2^2",title="Move only along the constraint")
    ax.legend(loc="lower center");finish(fig,"06-lagrange.png")
    return paths

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--output",default=str(Path(__file__).resolve().parent))
    args=parser.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    results=evaluate();results["figures"]=make_figures(results,out)
    (out/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(out),"groups":6,"figures":results["figures"],
                      "kmeans_sse":results["kmeans"]["updated_sse"],
                      "pokemon_4_axes":results["pokemon"]["first_four_sum"],
                      "missing_products":[x["computed_from_displayed_factors"] for x in results["figurines"]["missing_values"]]},ensure_ascii=False))
if __name__=="__main__": main()
