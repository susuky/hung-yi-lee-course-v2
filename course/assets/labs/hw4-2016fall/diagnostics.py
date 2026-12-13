"""Post-fit diagnostics and projections; labels are used only for interpretation."""
from pathlib import Path
import json
import numpy as np
import joblib
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from threadpoolctl import threadpool_limits
import document_lab as dl
ROOT=dl.ROOT;OUT=dl.OUT;DATA=dl.DATA
def projection():
 z=dl.feature('lsa100');d=OUT/'projection';d.mkdir(parents=True,exist_ok=True)
 cfg={'PCA':{'n_components':50,'svd_solver':'full'},'TSNE':{'n_components':2,'perplexity':30,'early_exaggeration':12.,'learning_rate':'auto','max_iter':750,'init':'pca','random_state':17,'method':'barnes_hut','angle':.5,'n_jobs':2},'threadpool_limits':1,'n_samples':len(z)}
 with threadpool_limits(limits=1):
  p=PCA(**cfg['PCA']);h=p.fit_transform(z);ts=TSNE(**cfg['TSNE']);xy=ts.fit_transform(h)
  probe=np.sort(np.random.default_rng(23).choice(len(z),1000,replace=False))
  H=NearestNeighbors(n_neighbors=11,algorithm='brute').fit(h);L=NearestNeighbors(n_neighbors=11,algorithm='brute').fit(xy)
  hd,hi=H.kneighbors(h[probe]);ld,li=L.kneighbors(xy[probe])
 def remove_self(ix,dist):
  aa=[];bb=[]
  for pid,ids,ds in zip(probe,ix,dist):
   take=ids!=pid;aa.append(ids[take][:10]);bb.append(ds[take][:10])
  return np.array(aa),np.array(bb)
 hi,hd=remove_self(hi,hd);li,ld=remove_self(li,ld)
 retention=np.array([len(set(a)&set(b))/10 for a,b in zip(hi,li)])
 np.savez_compressed(d/'coordinates.npz',lsa100=z,pca50=h,pca2=h[:,:2],tsne2=xy,pca_mean=p.mean_,pca_components=p.components_,pca_variance=p.explained_variance_,probe_indices=probe,high_neighbors=hi,high_distances=hd,low_neighbors=li,low_distances=ld,neighbor_retention=retention)
 dl.dump(d/'report.json',{'config':cfg,'tsne_reported_KL':float(ts.kl_divergence_),'tsne_iterations':int(ts.n_iter_),'learning_rate':float(ts.learning_rate_),'pca50_explained_variance_ratio':float(p.explained_variance_ratio_.sum()),'pca2_explained_variance_ratio':float(p.explained_variance_ratio_[:2].sum()),'probe_count':len(probe),'neighborhood_size':10,'retention_mean':float(retention.mean()),'retention_median':float(np.median(retention)),'scope':'all20000 titles share one fixed coordinate matrix; only coloring changes between predicted clusters and true topics'})
 print('projection',dl.load(d/'report.json'),flush=True)
def details():
 tt=dl.titles();y=np.loadtxt(DATA/'label_StackOverflow.txt',dtype=int);z=np.load(OUT/'clusters'/'lsa100-k20'/'labels.npy')
 vec=CountVectorizer(lowercase=True,token_pattern=dl.PATTERN,min_df=1,dtype=np.float64);raw=vec.fit_transform(tt).tocsr();tf=TfidfTransformer().fit_transform(raw).tocsr();v=vec.get_feature_names_out()
 keywords=[]
 for k in range(20):
  ix=np.flatnonzero(z==k);r=np.asarray(raw[ix].sum(0)).ravel();w=np.asarray(tf[ix].mean(0)).ravel()
  def top(a,remove=False):
   ids=np.argsort(-a,kind='stable')
   if remove:ids=np.array([j for j in ids if v[j] not in dl.CountVectorizer(stop_words='english').get_stop_words()])
   return [{'word':str(v[j]),'value':float(a[j])} for j in ids[:12]]
  keywords.append({'cluster':k,'size':len(ix),'raw_total_counts':top(r),'mean_tfidf':top(w),'mean_tfidf_without_english_stopwords':top(w,True),'topic_counts':np.bincount(y[ix],minlength=21)[1:].tolist()})
 p=np.load(DATA/'pairs.npz');truth=y[p['x_ID']]==y[p['y_ID']];pred=z[p['x_ID']]==z[p['y_ID']]
 examples={}
 f=dl.feature('lsa100')
 for name,mask in [('TP',truth&pred),('FP',~truth&pred),('FN',truth&~pred),('TN',~truth&~pred)]:
  ix=np.flatnonzero(mask & (p['x_ID']!=p['y_ID']))[:8]
  examples[name]=[{'ID':int(p['ID'][i]),'x_ID':int(p['x_ID'][i]),'y_ID':int(p['y_ID'][i]),'x_title':tt[p['x_ID'][i]],'y_title':tt[p['y_ID'][i]],'x_topic':int(y[p['x_ID'][i]]),'y_topic':int(y[p['y_ID'][i]]),'x_cluster':int(z[p['x_ID'][i]]),'y_cluster':int(z[p['y_ID'][i]]),'cosine_lsa':float(f[p['x_ID'][i]]@f[p['y_ID'][i]])} for i in ix]
 zero=dl.load(OUT/'feature-report.json')['zero_rows']
 x=dl.feature('tfidf');pipe=joblib.load(OUT/'text-pipeline.joblib')
 total=float(x.multiply(x).sum());mean=np.asarray(x.mean(0)).ravel();base=(total-len(tt)*float(mean@mean))/len(tt)
 sv=pipe['svd'].components_;proj=x@sv.T
 linear={str(k):float((total-np.sum(proj[:,:k]**2))/len(tt)) for k in [32,100]}
 dl.dump(OUT/'diagnostics.json',{'keywords':keywords,'pairs':examples,'zero_rows':[{'row':i,'title':tt[i],'topic':int(y[i]),'cluster':int(z[i])} for i in zero],'reconstruction_comparison':{'loss':'sum of feature squared errors, averaged over all20000titles','constant_mean':base,'all_zero':total/len(tt),'approximate_svd_rank':linear,'autoencoder32_final':dl.load(OUT/'ae'/'history.json')[-1]['reconstruction_sum_mse']},'labels_use':'postfit explanatory tables and colors'})
 print('diagnostics saved',len(keywords),'clusters',len(zero),'zero titles',flush=True)
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['projection','details']);a=ap.parse_args()
 if a.stage=='projection':projection()
 else:details()
