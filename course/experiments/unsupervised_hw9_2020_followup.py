"""Readout experiments on fixed HW9 autoencoder checkpoints; no neural updates."""
from pathlib import Path
import argparse, json, time
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
from unsupervised_hw9_2020 import ROOT, DATA, OUT, ROUTES, load_model, preprocess, encode, save_json, clustering_accuracy, cluster_original_style

def tsne_and_cluster(x, seed):
    tsne=TSNE(n_components=2,perplexity=30.0,early_exaggeration=12.0,
              learning_rate=200.0,max_iter=1000,n_iter_without_progress=300,
              min_grad_norm=1e-7,metric='euclidean',init='random',random_state=seed,
              method='barnes_hut',angle=.5,n_jobs=1)
    y=tsne.fit_transform(x)
    km=make_kmeans()
    pred=km.fit_predict(y)
    return {'embedding':y,'prediction':pred,'centers':km.cluster_centers_,
            'counts':km._counts}, {'tsne_kl':float(tsne.kl_divergence_),
            'tsne_iterations':int(tsne.n_iter_),'kmeans_inertia':float(km.inertia_),
            'kmeans_steps':int(km.n_steps_),'kmeans_init_size':int(km._init_size)}

def make_kmeans():
    return MiniBatchKMeans(n_clusters=2,init='k-means++',max_iter=100,batch_size=100,
                          compute_labels=True,random_state=0,tol=0.0,max_no_improvement=10,
                          init_size=None,n_init=3,reassignment_ratio=.01)

def fixed_readouts(out=OUT):
    out=Path(out);folder=out/'readout-followup';folder.mkdir(parents=True,exist_ok=True)
    truth=np.load(DATA/'valY.npy')
    torch.set_num_threads(4)
    train=torch.from_numpy(preprocess(np.load(DATA/'trainX.npy')))
    rows=[];models=[]
    for route in ROUTES:
        result=json.loads((out/route/'result.json').read_text(encoding='utf-8'))
        epoch=result['selected_epoch']
        with np.load(out/route/f'evaluation-{epoch:03d}.npz') as z:
            latent=z['latent_val'].astype(np.float64)
            kpca=z['kpca'].copy()
            original=z['prediction'].copy()
            original_embedding=z['embedding'].copy()
        dest=folder/route;dest.mkdir(exist_ok=True)
        with threadpool_limits(limits=1):
            pca=PCA(n_components=50,svd_solver='full',whiten=False)
            pca_val=pca.fit_transform(latent)
            np.savez_compressed(dest/'val-representations.npz',latent=latent,kpca=kpca,pca=pca_val,
                                pca_mean=pca.mean_,pca_components=pca.components_,
                                pca_eigenvalues=pca.explained_variance_,pca_ratio=pca.explained_variance_ratio_)
            for method,features in [('kpca200-tsne2',kpca),('pca50-tsne2',pca_val)]:
                for seed in range(10):
                    arrays,stats=tsne_and_cluster(features,seed)
                    if method=='kpca200-tsne2' and seed==0:
                        stats['matches_saved_main_prediction']=bool(np.array_equal(arrays['prediction'],original))
                        stats['saved_main_embedding_max_abs']=float(np.max(np.abs(arrays['embedding']-original_embedding)))
                    np.savez_compressed(dest/f'{method}-seed{seed:02d}.npz',**arrays)
                    row={'route':route,'selected_epoch':epoch,'method':method,'seed':seed,
                         **clustering_accuracy(truth,arrays['prediction']),**stats}
                    rows.append(row)
            km=make_kmeans();pred=km.fit_predict(pca_val)
            np.savez_compressed(dest/'pca50-kmeans.npz',prediction=pred,centers=km.cluster_centers_,counts=km._counts)
            rows.append({'route':route,'selected_epoch':epoch,'method':'pca50-kmeans','seed':0,
                         **clustering_accuracy(truth,pred),'kmeans_inertia':float(km.inertia_),
                         'kmeans_steps':int(km.n_steps_)})
        model=load_model(out/route/'selected.npz',result['config']['width'])
        train_latent=encode(model,train)
        np.save(dest/'train-latent.npy',train_latent)
        # This is a separate inductive mapping: fit PCA/centers on train, transform/predict val.
        with threadpool_limits(limits=4):
            train_pca=PCA(n_components=50,svd_solver='randomized',random_state=0,whiten=False)
            train_reduced=train_pca.fit_transform(train_latent.astype(np.float64))
            val_reduced=train_pca.transform(latent)
            km=make_kmeans();train_pred=km.fit_predict(train_reduced);val_pred=km.predict(val_reduced)
        np.savez_compressed(dest/'train-fit-pca50-kmeans.npz',
                            pca_mean=train_pca.mean_,pca_components=train_pca.components_,
                            pca_eigenvalues=train_pca.explained_variance_,pca_ratio=train_pca.explained_variance_ratio_,
                            train_reduced=train_reduced,val_reduced=val_reduced,
                            train_prediction=train_pred,val_prediction=val_pred,
                            centers=km.cluster_centers_,counts=km._counts)
        mapping={'route':route,'selected_epoch':epoch,'method':'train-fit-pca50-kmeans','seed':0,
                 **clustering_accuracy(truth,val_pred),'train_kmeans_inertia':float(km.inertia_),
                 'kmeans_steps':int(km.n_steps_)}
        rows.append(mapping)
        models.append({'route':route,'selected_epoch':epoch,'train_latent_shape':list(train_latent.shape),
                       'val_latent_shape':list(latent.shape),'model_updates':0})
        save_json(folder/'results.json',{'rows':rows,'models':models,
            'selection':'checkpoints already selected using fixed seed0 original-style val clustering',
            'randomness':'10 t-SNE initialization seeds 0..9; MiniBatchKMeans random_state stays0',
            'val_refit_methods':['kpca200-tsne2','pca50-tsne2','pca50-kmeans'],
            'train_fit_method':'PCA50(randomized,seed0) and MiniBatchKMeans fit on all8500 train; val uses transform/predict',
            'neural_updates':0})
        print('READOUT_DONE '+json.dumps({'route':route,'rows':len(rows),'mapping':mapping},ensure_ascii=False),flush=True)
    return rows

def full_original(out=OUT):
    out=Path(out);folder=out/'full-transductive';folder.mkdir(parents=True,exist_ok=True)
    results=[json.loads((out/r/'result.json').read_text(encoding='utf-8')) for r in ROUTES]
    best=max(results,key=lambda r:r['selected']['permutation_accuracy'])
    route=best['route'];latent=np.load(out/'readout-followup'/route/'train-latent.npy')
    start=time.perf_counter()
    # The function explicitly uses one BLAS thread, matching the fixed readout implementation.
    arrays,stats=cluster_original_style(latent,readout_seed=0)
    elapsed=time.perf_counter()-start
    np.savez_compressed(folder/'train-original-pipeline.npz',**arrays)
    pred=arrays['prediction']
    csv=np.column_stack([np.arange(len(pred)),pred])
    np.savetxt(folder/'prediction-original.csv',csv,delimiter=',',header='id,label',comments='',fmt='%d')
    with np.load(out/'readout-followup'/route/'train-fit-pca50-kmeans.npz') as z:
        mapping_pred=z['train_prediction'].copy()
    np.savetxt(folder/'prediction-train-fit-pca.csv',np.column_stack([np.arange(len(mapping_pred)),mapping_pred]),
               delimiter=',',header='id,label',comments='',fmt='%d')
    result={'route':route,'selected_epoch':best['selected_epoch'],'selection_val_accuracy':best['selected']['permutation_accuracy'],
            'images':len(latent),'latent_dimension':latent.shape[1],'phase':'original independent full-train fit',
            'elapsed_seconds_readout_only':elapsed,'cluster_counts':np.bincount(pred,minlength=2).tolist(),
            'prediction_csv':'prediction-original.csv','label_mapping':'raw cluster IDs; no train ground truth supplied',
            'neural_updates':0,**stats}
    save_json(folder/'result.json',result);print('FULL_DONE '+json.dumps(result),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['readouts','full'],required=True)
    p.add_argument('--out',type=Path,default=OUT);a=p.parse_args()
    if a.mode=='readouts':fixed_readouts(a.out)
    else:full_original(a.out)
