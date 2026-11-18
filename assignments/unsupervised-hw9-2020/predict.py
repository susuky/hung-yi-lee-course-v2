"""HW9 command line: image array, saved autoencoder, prediction CSV."""
from pathlib import Path
import argparse,json,time
import numpy as np
import torch
from torch import nn
from sklearn.decomposition import KernelPCA
from sklearn.manifold import TSNE
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits

class Autoencoder(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(3,width,3,1,1),nn.ReLU(),nn.MaxPool2d(2),
             nn.Conv2d(width,width*2,3,1,1),nn.ReLU(),nn.MaxPool2d(2),
             nn.Conv2d(width*2,width*4,3,1,1),nn.ReLU(),nn.MaxPool2d(2))
        self.decoder=nn.Sequential(nn.ConvTranspose2d(width*4,width*2,5,1),nn.ReLU(),
             nn.ConvTranspose2d(width*2,width,9,1),nn.ReLU(),
             nn.ConvTranspose2d(width,3,17,1),nn.Tanh())

def predict(data_path,checkpoint,output_path,seed=0,threads=4,mapping=None,flip=False):
    start=time.perf_counter();torch.set_num_threads(threads)
    raw=np.load(data_path,allow_pickle=False)
    with np.load(checkpoint,allow_pickle=False) as weights:
        model=Autoencoder(weights['encoder.0.weight'].shape[0])
        model.load_state_dict({k:torch.from_numpy(weights[k].copy()) for k in model.state_dict()})
    model.eval();parts=[]
    with torch.no_grad():
        for first in range(0,len(raw),128):
            x=((raw[first:first+128].transpose(0,3,1,2)/255.)*2-1).astype(np.float32)
            parts.append(model.encoder(torch.from_numpy(np.ascontiguousarray(x))).flatten(1).numpy())
    latent=np.concatenate(parts).astype(np.float64)
    with threadpool_limits(limits=1):
        if mapping is not None:
            with np.load(mapping,allow_pickle=False) as m:
                reduced=(latent-m['pca_mean'])@m['pca_components'].T
                distances=((reduced[:,None,:]-m['centers'][None,:,:])**2).sum(-1)
                labels=distances.argmin(1)
            method='saved train-fit PCA50 / centers'
        else:
            kpca=KernelPCA(n_components=min(200,len(latent)-1),kernel='rbf',gamma=1/latent.shape[1],
                          eigen_solver='dense',remove_zero_eig=False,random_state=0,n_jobs=1)
            reduced=kpca.fit_transform(latent)
            embedded=TSNE(n_components=2,perplexity=30,early_exaggeration=12,learning_rate=200,
                          max_iter=1000,n_iter_without_progress=300,min_grad_norm=1e-7,
                          metric='euclidean',init='random',random_state=seed,
                          method='barnes_hut',angle=.5,n_jobs=1).fit_transform(reduced)
            labels=MiniBatchKMeans(n_clusters=2,init='k-means++',max_iter=100,batch_size=100,
                          compute_labels=True,random_state=0,tol=0,max_no_improvement=10,
                          init_size=None,n_init=3,reassignment_ratio=.01).fit_predict(embedded)
            method='independent split fit: RBF-KPCA200 / t-SNE2 / MiniBatchKMeans2'
    if flip:labels=1-labels
    output_path=Path(output_path);output_path.parent.mkdir(parents=True,exist_ok=True)
    np.savetxt(output_path,np.column_stack([np.arange(len(labels)),labels]),fmt='%d',
               delimiter=',',header='id,label',comments='')
    return {'images':len(labels),'latent_dimension':latent.shape[1],'cluster_counts':np.bincount(labels,minlength=2).tolist(),
            'method':method,'tsne_seed':seed,'flip':flip,'seconds':time.perf_counter()-start,
            'output_path':str(output_path),'model_updates':0}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('images',type=Path);p.add_argument('checkpoint',type=Path);p.add_argument('prediction',type=Path)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--mapping',type=Path);p.add_argument('--flip',action='store_true')
    a=p.parse_args()
    print(json.dumps(predict(a.images,a.checkpoint,a.prediction,a.seed,a.threads,a.mapping,a.flip),ensure_ascii=False))
