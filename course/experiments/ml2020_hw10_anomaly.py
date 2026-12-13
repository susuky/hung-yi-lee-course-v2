"""2020 HW10: real images, AE reconstruction, centroids, and PCA.
Run from the course project root. Official data: datasets/ml2020-hw10/{train,test}.npy.
The two autoencoder architectures match the official notebook.
"""
from pathlib import Path
import argparse, copy, json, time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, roc_curve, f1_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

class FCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(3072,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,12),nn.ReLU(),nn.Linear(12,3))
        self.decoder=nn.Sequential(nn.Linear(3,12),nn.ReLU(),nn.Linear(12,64),nn.ReLU(),nn.Linear(64,128),nn.ReLU(),nn.Linear(128,3072),nn.Tanh())
    def forward(self,x):
        return self.decoder(self.encoder(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(3,12,4,2,1),nn.ReLU(),nn.Conv2d(12,24,4,2,1),nn.ReLU(),nn.Conv2d(24,48,4,2,1),nn.ReLU())
        self.decoder=nn.Sequential(nn.ConvTranspose2d(48,24,4,2,1),nn.ReLU(),nn.ConvTranspose2d(24,12,4,2,1),nn.ReLU(),nn.ConvTranspose2d(12,3,4,2,1),nn.Tanh())
    def forward(self,x):
        return self.decoder(self.encoder(x))

def tensor_images(images,kind):
    x=torch.from_numpy(np.asarray(images,dtype=np.float32).copy())
    return x.flatten(1) if kind=="fcn" else x.permute(0,3,1,2).contiguous()

def infer(model,images,kind,batch_size=256):
    model.eval()
    rec,codes=[],[]
    x=tensor_images(images,kind)
    with torch.inference_mode():
        for batch in x.split(batch_size):
            z=model.encoder(batch)
            y=model.decoder(z)
            rec.append((y.reshape(-1,32,32,3) if kind=="fcn" else y.permute(0,2,3,1)).numpy())
            codes.append(z.flatten(1).numpy())
    return np.concatenate(rec),np.concatenate(codes)

def train_model(kind,train,valid,epochs,seed,out_dir):
    torch.manual_seed(seed)
    model={"fcn":FCN,"cnn":CNN}[kind]()
    x=tensor_images(train,kind); v=tensor_images(valid,kind)
    loader=DataLoader(TensorDataset(x),batch_size=128,shuffle=True,
                      generator=torch.Generator().manual_seed(seed),num_workers=0)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=0.01)
    history=[]; best=float("inf"); best_state=None; best_epoch=None
    for epoch in range(1,epochs+1):
        model.train(); total=0.0
        for (batch,) in loader:
            optimizer.zero_grad()
            loss=(model(batch)-batch).square().mean()
            loss.backward(); optimizer.step()
            total+=loss.item()*len(batch)
        model.eval(); val_total=0.0
        with torch.inference_mode():
            for batch in v.split(128):
                val_total+=(model(batch)-batch).square().mean().item()*len(batch)
        row={"epoch":epoch,"train_mse":total/len(x),"validation_mse":val_total/len(v)}
        history.append(row)
        if row["validation_mse"]<best:
            best=row["validation_mse"];best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state);model.eval()
    torch.save({"kind":kind,"state_dict":best_state,"best_epoch":best_epoch,
                "layout":"NCHW for cnn, flattened NHWC for fcn","range":[-1,1]},
               out_dir/f"{kind}.pth")
    return model,history,best_epoch

def save_csv(path,score):
    np.savetxt(path,np.column_stack([np.arange(1,len(score)+1),score]),
               delimiter=",",header="id,anomaly",comments="",fmt=["%d","%.10g"])

def postprocess(train_code,test_code):
    km=MiniBatchKMeans(n_clusters=9,batch_size=100,n_init=3,random_state=2020).fit(train_code)
    assigned=km.predict(test_code)
    km_score=np.square(test_code-km.cluster_centers_[assigned]).sum(axis=1)
    pca=PCA(n_components=2,svd_solver="randomized",random_state=2020).fit(train_code)
    reconstructed=pca.inverse_transform(pca.transform(test_code))
    pca_score=np.sqrt(np.square(reconstructed-test_code).sum(axis=1))
    return km_score,pca_score

def mechanics():
    centers=np.array([[0.,1.],[8.,1.]])
    query=np.array([7.,3.])
    distances=np.square(centers-query).sum(axis=1)
    mean=np.array([1.,2.]); axis=np.array([1.,0.]);point=np.array([4.,5.])
    code=float((point-mean)@axis);reconstructed=mean+code*axis
    labels=np.array([0,1,0,1,0,1]);scores=np.array([.1,.2,.4,.6,.8,.9])
    fpr,tpr,thresholds=roc_curve(labels,scores,drop_intermediate=False)
    x=torch.arange(18).reshape(1,2,3,3)
    original=x.transpose(3,1); standard=x.permute(0,3,1,2)
    # KL per latent coordinate for mu=1, logvar=0 is 0.5.
    kl_per_example=20*0.5
    return {
      "centroids":{"query":query.tolist(),"centers":centers.tolist(),"squared_distances":distances.tolist(),"sse":float(distances.min()),"mse":float(distances.min()/2),"l2":float(np.sqrt(distances.min()))},
      "pca":{"mean":mean.tolist(),"axis":axis.tolist(),"point":point.tolist(),"code":code,"reconstruction":reconstructed.tolist(),"sse":float(np.square(point-reconstructed).sum())},
      "same_axes":{"nhwc":list(x.shape),"transpose_3_1":list(original.shape),"permute_0_3_1_2":list(standard.shape),"original_coordinate_0_0_0_1":int(original[0,0,0,1]),"standard_coordinate_0_0_0_1":int(standard[0,0,0,1]),"transpose_round_trip":bool(torch.equal(original.transpose(3,1),x))},
      "vae_reductions":{"mu":1,"logvar":0,"latent_dim":20,"kl_per_example":kl_per_example,"sum_kl_batch32":32*kl_per_example,"sum_kl_batch64":64*kl_per_example,"mean_reconstruction_mse":0.1,"source_loss_batch32":0.1+32*kl_per_example,"source_loss_batch64":0.1+64*kl_per_example},
      "roc":{"labels":labels.tolist(),"scores":scores.tolist(),"auc":float(roc_auc_score(labels,scores)),"pairwise_wins":6,"pairs":9,"fpr":fpr.tolist(),"tpr":tpr.tolist(),"thresholds":["infinity" if not np.isfinite(t) else float(t) for t in thresholds],"f1":[{"threshold":t,"f1":float(f1_score(labels,scores>=t))} for t in [.15,.5,.85]]}
    }

def extremes_plot(images,reconstructed,mse,kind,asset_dir):
    order=np.argsort(mse,kind="stable")
    ids=np.r_[order[:2],order[-2:]]
    fig,axes=plt.subplots(2,4,figsize=(10,5))
    labels=["Lowest 1","Lowest 2","Highest 2","Highest 1"]
    for c,i in enumerate(ids):
        axes[0,c].imshow(np.clip((images[i]+1)/2,0,1),interpolation="nearest")
        axes[0,c].set_title(f"{labels[c]} | id {i+1}",fontsize=11)
        axes[1,c].imshow(np.clip((reconstructed[i]+1)/2,0,1),interpolation="nearest")
        axes[1,c].set_title(f"MSE = {mse[i]:.6f}",fontsize=11)
    for ax in axes.ravel():ax.set_xticks([]);ax.set_yticks([])
    axes[0,0].set_ylabel("Original");axes[1,0].set_ylabel("Reconstruction")
    fig.suptitle(f"{kind.upper()} | extremes among all {len(images):,} test images",fontsize=14)
    fig.tight_layout();fig.savefig(asset_dir/f"{kind}-extremes.png",dpi=160);plt.close(fig)
    return [{"id":int(i+1),"mse":float(mse[i]),"rank_group":labels[c]} for c,i in enumerate(ids)]

def run_experiment(data_dir="datasets/ml2020-hw10",out_dir="experiments/results/ml2020-hw10",
                   asset_dir="assets/experiments/ml2020-hw10",epochs=24,seed=2020,threads=4):
    started=time.perf_counter()
    data_dir=Path(data_dir);out_dir=Path(out_dir);asset_dir=Path(asset_dir)
    out_dir.mkdir(parents=True,exist_ok=True);asset_dir.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(threads)
    threadpool_limits(limits=threads)
    raw_train=np.load(data_dir/"train.npy",mmap_mode="r",allow_pickle=False)
    test=np.asarray(np.load(data_dir/"test.npy",mmap_mode="r",allow_pickle=False),dtype=np.float32)
    pool=np.asarray(raw_train[:4608],dtype=np.float32)
    permutation=np.random.default_rng(seed).permutation(len(pool))
    train_ids=permutation[:4096];valid_ids=permutation[4096:]
    train,valid=pool[train_ids],pool[valid_ids]
    np.savez(out_dir/"split-indices.npz",train=train_ids,validation=valid_ids)
    result={"source":"official 2020 HW10 Google Drive npy files",
      "data":{"train_shape":list(raw_train.shape),"test_shape":list(test.shape),"source_dtype":str(raw_train.dtype),
              "train_range":[float(raw_train.min()),float(raw_train.max())],"test_range":[float(test.min()),float(test.max())],
              "normal_pool":f"first 4608 rows of official train.npy, shuffled with NumPy seed {seed}",
              "fit_images":len(train),"validation_images":len(valid),"test_images":len(test)},
      "config":{"epochs":epochs,"seed":seed,"threads":threads,"batch_size":128,"learning_rate":.001,"weight_decay":.01,
                "clusters":9,"pca_components":2,"device":"cpu"},
      "models":{},"mechanics":mechanics()}
    result["vae_input_range"]={
      "negative_fraction_in_normal_fit":float(np.mean(train<0)),
      "sigmoid_reconstruction_mse_infimum":float(np.square(np.minimum(train,0)).mean()),
      "range_conversion":"vae_input=(image+1)/2; image_reconstruction=2*vae_output-1",
      "original_range_mse_divided_by_unit_range_mse":4}
    matrices={"raw":test.reshape(len(test),-1)}
    score_arrays={}
    raw_km,raw_pca=postprocess(train.reshape(len(train),-1),test.reshape(len(test),-1))
    score_arrays["raw_kmeans_sse"]=raw_km;score_arrays["raw_pca_l2"]=raw_pca
    for offset,kind in enumerate(["fcn","cnn"]):
        model,history,best_epoch=train_model(kind,train,valid,epochs,seed+offset,out_dir)
        reconstructed,test_code=infer(model,test,kind)
        _,train_code=infer(model,train,kind)
        error=np.square(reconstructed.astype(np.float64)-test).reshape(len(test),-1)
        mse=error.mean(axis=1);l2=np.sqrt(error.sum(axis=1))
        km,pca=postprocess(train_code,test_code)
        matrices[kind]=test_code
        score_arrays[f"{kind}_ae_l2"]=l2
        score_arrays[f"{kind}_latent_kmeans_sse"]=km
        score_arrays[f"{kind}_latent_pca_l2"]=pca
        chosen=extremes_plot(test,reconstructed,mse,kind,asset_dir)
        chosen_ids=np.array([x["id"]-1 for x in chosen])
        np.savez(out_dir/f"{kind}-arrays.npz",test_codes=test_code,train_codes=train_code,mse=mse,
                 original=test[chosen_ids],reconstructed=reconstructed[chosen_ids],test_indices=chosen_ids)
        result["models"][kind]={"parameters":sum(p.numel() for p in model.parameters()),
          "code_dimension":int(test_code.shape[1]),"best_epoch":best_epoch,"best_validation_mse":min(h["validation_mse"] for h in history),
          "history":history,"test_mse_mean":float(mse.mean()),"test_mse_median":float(np.median(mse)),
          "extremes":chosen,"ae_l2_first_five":l2[:5].tolist(),
          "mse_l2_sort_equal":bool(np.array_equal(np.argsort(mse),np.argsort(l2)))}
        print(json.dumps({"model":kind,"best_epoch":best_epoch,"validation_mse":result["models"][kind]["best_validation_mse"]}),flush=True)
    for name,score in score_arrays.items():save_csv(out_dir/(name+".csv"),score)
    np.savez(out_dir/"scores.npz",**score_arrays)
    result["score_summary"]={name:{"min":float(x.min()),"median":float(np.median(x)),"max":float(x.max()),"rows":len(x)} for name,x in score_arrays.items()}
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,kind in zip(axes,["fcn","cnn"]):
        hist=result["models"][kind]["history"]
        ax.plot([x["epoch"] for x in hist],[x["train_mse"] for x in hist],label="train")
        ax.plot([x["epoch"] for x in hist],[x["validation_mse"] for x in hist],label="normal validation")
        ax.set(title=kind.upper(),xlabel="Epoch",ylabel="MSE per pixel channel");ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(asset_dir/"training-curves.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4.5))
    projections={}
    for ax,key in zip(axes,["raw","fcn","cnn"]):
        pca=PCA(n_components=2,svd_solver="randomized",random_state=seed)
        xy=pca.fit_transform(matrices[key]);projections[key]=xy
        ax.scatter(xy[:,0],xy[:,1],s=2,c="#35566b",alpha=.3,rasterized=True)
        ax.set(title=f"{key.upper()} test representation",xlabel="PC1",ylabel="PC2")
    fig.tight_layout();fig.savefig(asset_dir/"three-projections.png",dpi=160);plt.close(fig)
    np.savez(out_dir/"report-projections.npz",**projections)
    result["report_projection_fit"]="Each display PCA fits all 10000 test representations; anomaly-score PCAs fit only the 4096 normal training representations."
    roc=result["mechanics"]["roc"]
    fig,ax=plt.subplots(figsize=(5,5));ax.plot(roc["fpr"],roc["tpr"],marker="o",label="Six labeled points | AUC = 2/3")
    ax.plot([0,1],[0,1],linestyle="--",color="gray",label="Random ranking reference")
    ax.set(xlim=(0,1),ylim=(0,1),xlabel="False positive rate",ylabel="True positive rate");ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.tight_layout();fig.savefig(asset_dir/"six-point-roc.png",dpi=160);plt.close(fig)
    result["elapsed_seconds"]=round(time.perf_counter()-started,3)
    result["versions"]={"numpy":np.__version__,"torch":torch.__version__}
    (out_dir/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",default="datasets/ml2020-hw10")
    p.add_argument("--out-dir",default="experiments/results/ml2020-hw10")
    p.add_argument("--asset-dir",default="assets/experiments/ml2020-hw10")
    p.add_argument("--epochs",type=int,default=24)
    args=p.parse_args()
    result=run_experiment(**vars(args))
    summary={k:{x:v[x] for x in ["parameters","code_dimension","best_epoch","best_validation_mse"]} for k,v in result["models"].items()}
    print(json.dumps({"elapsed_seconds":result["elapsed_seconds"],"models":summary},ensure_ascii=False))
