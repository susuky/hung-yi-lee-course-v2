"""Projection and figures for the actual ML2023 HW3 experiment."""
from pathlib import Path
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits
import root_ml2023_hw3 as core

COLORS = plt.colormaps["tab20"](np.arange(11)/20)
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "figure.facecolor":"white","savefig.facecolor":"white"})

def save(fig, directory, name):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/name
    fig.savefig(path,dpi=100 if name in ["food11-classes.png","six-augmentation-views.png","nearest-photos.png","report-five-transforms.png"] else 150,bbox_inches="tight")
    plt.close(fig)
    return path

def nearest(features,k=10):
    distances=euclidean_distances(features,squared=True)
    np.fill_diagonal(distances,np.inf)
    return np.argsort(distances,axis=1)[:,:k]

def overlap(a,b):
    return sum(len(set(x)&set(y)) for x,y in zip(a,b))/a.size

def projections(features,config,output):
    results={}
    with threadpool_limits(limits=4):
        for layer in ["mid","top"]:
            x=features[layer]
            pca=PCA(n_components=50,svd_solver="randomized",random_state=42)
            reduced=pca.fit_transform(x)
            estimator=TSNE(n_components=2,init="pca",perplexity=config["perplexity"],
                           learning_rate="auto",max_iter=config["tsne_iterations"],
                           random_state=config["tsne_seed"],method="barnes_hut",angle=0.5,
                           n_jobs=1)
            xy=estimator.fit_transform(reduced)
            original_neighbors=nearest(x)
            pca_neighbors=nearest(reduced)
            map_neighbors=nearest(xy)
            y=features["labels"]
            results[layer]={"original_shape":list(x.shape),"pca_shape":list(reduced.shape),
                "pca_explained_variance":float(pca.explained_variance_ratio_.sum()),
                "pca_neighbor_retention":overlap(original_neighbors,pca_neighbors),
                "map_neighbor_retention_from_pca":overlap(pca_neighbors,map_neighbors),
                "map_neighbor_retention_from_original":overlap(original_neighbors,map_neighbors),
                "original_neighbor_label_agreement":float((y[original_neighbors]==y[:,None]).mean()),
                "map_neighbor_label_agreement":float((y[map_neighbors]==y[:,None]).mean()),
                "kl":float(estimator.kl_divergence_),"iterations":int(estimator.n_iter_),
                "learning_rate":float(estimator.learning_rate_),"perplexity":config["perplexity"],
                "tsne_seed":config["tsne_seed"],"coordinates":xy.tolist(),
                "pca_first_two":reduced[:,:2].tolist(),"neighbors_2d":map_neighbors.tolist(),
                "neighbors_original":original_neighbors.tolist(),"k":10}
    core.dump(output,results)
    return results

def scatter(ax,xy,labels,title,legend=False):
    xy=np.asarray(xy)
    for label in range(11):
        select=labels==label
        ax.scatter(xy[select,0],xy[select,1],s=15,color=COLORS[label],
                   label=str(label),alpha=0.78,linewidths=0)
    ax.set_title(title)
    ax.set_xlabel("Coordinate 1");ax.set_ylabel("Coordinate 2")
    if legend:ax.legend(title="Class",ncols=6,loc="upper center",bbox_to_anchor=(0.5,-0.16),
                        fontsize=8,columnspacing=0.9)

def picture_grid(inventory,directory):
    fig,axes=plt.subplots(3,4,figsize=(11,8))
    for label,ax in enumerate(axes.flat):
        ax.axis("off")
        if label==11:continue
        # The saved manifest orders the paths by class, then by full filename.
        candidates=[p for p in inventory["selected"]["train"]
                    if int(Path(p).stem.split("_")[0])==label]
        name=candidates[0]
        ax.imshow(core.read_photo(name))
        ax.set_title(f"Class {label} | {Path(name).name}",fontsize=10)
    fig.suptitle("Eleven classes from the actual 2023 training split",fontsize=15)
    return save(fig,directory,"food11-classes.png")

def views(inventory,config,directory):
    name=inventory["selected"]["train"][0];photo=core.read_photo(name)
    images=[np.asarray(photo),core.fixed_transform()(photo).permute(1,2,0).numpy()]
    titles=["Original: "+Path(name).name,"Fixed Resize"]
    for index in range(6):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config["seed"]+100+index)
            tensor=core.augmented_transform()(photo)
        images.append(tensor.permute(1,2,0).numpy())
        titles.append(f"Augmented view {index+1}")
    fig,axes=plt.subplots(2,4,figsize=(12,6))
    for ax,image,title in zip(axes.flat,images,titles):
        ax.imshow(image);ax.set_title(title,fontsize=10);ax.axis("off")
    fig.suptitle("One source photo, six fresh training views",fontsize=15)
    return save(fig,directory,"six-augmentation-views.png")

def training_plot(result,directory):
    fig,axes=plt.subplots(1,3,figsize=(13,3.6))
    for arm,color in [("fixed","#2962a5"),("augmented","#d66a24")]:
        info=result["arms"][arm]
        steps=info["train_steps"];valid=info["validation"]
        axes[0].plot([x["update"] for x in steps],[x["ce"] for x in steps],color=color,alpha=.7,label=arm)
        axes[1].plot([0]+[x["update"] for x in valid],
                     [result["initial_valid"]["accuracy"]]+[x["accuracy"] for x in valid],
                     "-o",color=color,label=arm)
        axes[2].plot([0]+[x["update"] for x in valid],
                     [result["initial_valid"]["ce"]]+[x["ce"] for x in valid],
                     "-o",color=color,label=arm)
    for ax,title in zip(axes,["Training batch CE","Validation accuracy","Validation CE"]):
        ax.set_title(title);ax.set_xlabel("Optimizer updates");ax.legend();ax.grid(alpha=.15)
    return save(fig,directory,"training-comparison.png")

def projection_plot(projected,labels,arm,directory):
    fig,axes=plt.subplots(1,2,figsize=(11,5))
    for ax,layer in zip(axes,["mid","top"]):
        row=projected[layer]
        scatter(ax,row["coordinates"],labels,
                f"{arm}: {layer} ({row['original_shape'][1]:,} features)",True)
    fig.suptitle(f"Same {len(labels)} validation photos | perplexity={projected['top']['perplexity']}",fontsize=14)
    fig.tight_layout()
    return save(fig,directory,f"{arm}-mid-top-tsne.png")

def pca_map_plot(projected,labels,directory):
    fig,axes=plt.subplots(1,2,figsize=(11,5))
    row=projected["top"]
    scatter(axes[0],row["pca_first_two"],labels,"Top features: first two PCA coordinates",True)
    scatter(axes[1],row["coordinates"],labels,"PCA 50 -> t-SNE 2",True)
    fig.tight_layout()
    return save(fig,directory,"pca-and-tsne.png")

def neighbor_plot(projected,directory):
    keys=[(arm,layer) for arm in ["fixed","augmented"] for layer in ["mid","top"]]
    x=np.arange(len(keys))
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    measures=[("pca_neighbor_retention","Original -> PCA 50"),
              ("map_neighbor_retention_from_original","Original -> 2D map")]
    for i,(key,label) in enumerate(measures):
        axes[0].bar(x+(i-.5)*.32,[projected[a][b][key] for a,b in keys],.32,label=label)
    for i,(key,label) in enumerate([("original_neighbor_label_agreement","Original features"),
                                   ("map_neighbor_label_agreement","2D map")]):
        axes[1].bar(x+(i-.5)*.32,[projected[a][b][key] for a,b in keys],.32,label=label)
    for ax,title in zip(axes,["Fraction of 10 neighbors retained","Fraction of 10 neighbors with the same label"]):
        ax.set_xticks(x,[f"{a}\n{b}" for a,b in keys]);ax.set_ylim(0,1);ax.set_title(title)
        ax.legend(fontsize=8,loc="upper center",bbox_to_anchor=(0.5,-0.20));ax.grid(axis="y",alpha=.15)
    return save(fig,directory,"neighbor-comparison.png")

def confusion_plot(result,directory):
    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    for ax,arm in zip(axes,["fixed","augmented"]):
        row=result["arms"][arm]["valid_fixed_view"]
        mat=confusion_matrix(row["labels"],row["predictions"],labels=np.arange(11))
        ax.imshow(mat,cmap="Blues",vmin=0,vmax=max(np.sum(mat,axis=1)))
        ax.set_xticks(range(11));ax.set_yticks(range(11))
        ax.set_xlabel("Predicted class");ax.set_ylabel("Actual class")
        ax.set_title(f"{arm}: {row['correct']}/{row['count']} correct")
        for i in range(11):
            for j in range(11):
                if mat[i,j]:ax.text(j,i,str(mat[i,j]),ha="center",va="center",fontsize=7,
                                    color="white" if mat[i,j]>18 else "#162b43")
    return save(fig,directory,"validation-confusion.png")

def nearest_photos(inventory,features,projected,directory,query_index=0):
    query=inventory["selected"]["valid"][query_index]
    row=projected["top"]
    groups=[("Original top features",row["neighbors_original"][query_index][:5]),
            ("2D map",row["neighbors_2d"][query_index][:5])]
    fig,axes=plt.subplots(2,6,figsize=(13,4.7))
    for rownum,(name,indices) in enumerate(groups):
        for col,index in enumerate([query_index]+list(indices)):
            path=inventory["selected"]["valid"][index]
            axes[rownum,col].imshow(core.read_photo(path));axes[rownum,col].axis("off")
            axes[rownum,col].set_title(("Query" if col==0 else f"Neighbor {col}")+
                                      f"\n{Path(path).name}",fontsize=9)
        axes[rownum,0].set_ylabel(name)
    fig.suptitle(f"Nearest photos before and after t-SNE | query {Path(query).name}",fontsize=13)
    return save(fig,directory,"nearest-photos.png")

def report_views(inventory,config,directory):
    name=inventory["selected"]["train"][0]
    photo=core.read_photo(name)
    fig,axes=plt.subplots(2,3,figsize=(9,6))
    for index,ax in enumerate(axes.flat):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config["seed"]+200+index)
            transformed=core.report_transform()(photo)
        ax.imshow(transformed.permute(1,2,0).numpy())
        ax.axis("off");ax.set_title(f"Report view {index+1}",fontsize=10)
    fig.suptitle("Five random operations, one photo",fontsize=15)
    return save(fig,directory,"report-five-transforms.png")
