"""2016 Fall HW4: unsupervised representations, clustering, and pair decisions.

All representations and KMeans fit without label_StackOverflow.txt. The evaluate
command reads labels only after saved models exist. The submission pipeline was
fixed in config.json as TF-IDF -> LSA100 -> row L2 -> KMeans20.
"""
from pathlib import Path
import argparse, collections, csv, gzip, json, math, re, time
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans, kmeans_plusplus
from sklearn.metrics import normalized_mutual_info_score
from threadpoolctl import threadpool_limits
import joblib

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
OUT=ROOT/'output'
PATTERN=r"(?u)\b\w\w+\b"
SEED=17
CONFIG={
 'seed':SEED, 'fit_data':'all 20000 unlabeled titles; docs.txt additionally supplies word/document-vector contexts',
 'labels_use':'preparation count/ID audit; excluded from representation and KMeans fitting; evaluate() loads for post-fit scores and prescribed visualizations',
 'count':{'lowercase':True,'token_pattern':PATTERN,'min_df':2,'max_features':5000,'stop_words':'english'},
 'tfidf':{'smooth_idf':True,'sublinear_tf':False,'norm':'l2'},
 'lsa':{'n_components':100,'n_iter':7,'random_state':SEED,'row_normalize':True},
 'ae':{'layers':'V -> 128 ReLU -> 32 linear -> 128 ReLU -> V linear','epochs':20,'batch_size':256,'lr':0.001,'betas':[0.9,0.999],'eps':1e-8,'loss':'mean over documents of sum of squared feature reconstruction errors','seed':SEED,'checkpoint_rule':'fixed final epoch20'},
 'words':{'vector_size':64,'window':5,'min_count':2,'sg':1,'negative':5,'ns_exponent':0.75,'sample':0.001,'workers':1,'epochs':5,'seed':SEED,'shrink_windows':True},
 'paragraphs':{'vector_size':64,'dm':0,'dbow_words':0,'negative':5,'min_count':2,'sample':0.001,'workers':1,'epochs':10,'seed':SEED,'context_unit':'title or nonempty tokenized docs.txt line; row tag is a learned document ID, not a topic label'},
 'kmeans':{'n_init':5,'max_iter':300,'tol':1e-4,'algorithm':'lloyd','init':'explicit greedy k-means++ per seed17..21','selection':'smallest unlabeled inertia among the five runs'},
 'submission':{'representation':'lsa100','k':20,'selected_before_label_evaluation':True},
 'cluster_counts':[10,20,40,80],
 'projection':{'input':'row-normalized LSA100 then centered PCA50, fitted on all titles','tsne_perplexity':30,'max_iter':750,'init':'pca','random_state':SEED,'all_titles':True}
}
def dump(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(v,ensure_ascii=False,indent=2,default=lambda o:o.tolist() if isinstance(o,np.ndarray) else o.item())+'\n',encoding='utf-8')
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def tokenize(s):return re.findall(PATTERN,s.lower())
def titles():return (DATA/'title_StackOverflow.txt').read_text(encoding='utf-8').splitlines()
def save_feature(name,x):
 p=OUT/'features';p.mkdir(parents=True,exist_ok=True)
 if sparse.issparse(x):sparse.save_npz(p/(name+'.npz'),x)
 else:np.save(p/(name+'.npy'),x)
def feature(name):
 p=OUT/'features'
 return sparse.load_npz(p/(name+'.npz')) if (p/(name+'.npz')).exists() else np.load(p/(name+'.npy'))
def prepare():
 OUT.mkdir(parents=True,exist_ok=True);dump(OUT/'config.json',CONFIG)
 tt=titles();vec=CountVectorizer(**CONFIG['count'],dtype=np.float64);count=vec.fit_transform(tt).tocsr()
 tf=TfidfTransformer(**CONFIG['tfidf']);weighted=tf.fit_transform(count).tocsr()
 save_feature('count',count);save_feature('count_l2',normalize(count));save_feature('tfidf',weighted)
 svd=TruncatedSVD(**{k:v for k,v in CONFIG['lsa'].items() if k!='row_normalize'})
 z=svd.fit_transform(weighted);save_feature('lsa100_raw',z);save_feature('lsa100',normalize(z))
 joblib.dump({'vectorizer':vec,'tfidf':tf,'svd':svd},OUT/'text-pipeline.joblib',compress=3)
 np.savez_compressed(OUT/'text-pipeline.npz',idf=tf.idf_,components=svd.components_,singular_values=svd.singular_values_,explained_variance=svd.explained_variance_,explained_variance_ratio=svd.explained_variance_ratio_,df=np.asarray((count>0).sum(0)).ravel())
 dump(OUT/'vocabulary.json',vec.get_feature_names_out().tolist())
 rows=[tokenize(s) for s in tt]
 body=[tokenize(s) for s in (DATA/'docs.txt').read_text(encoding='utf-8').splitlines()]
 body=[s for s in body if s]
 with gzip.open(OUT/'corpus.jsonl.gz','wt',encoding='utf-8',newline='\n') as f:
  for s in rows+body:f.write(json.dumps(s,ensure_ascii=False)+'\n')
 dump(OUT/'title-tokens.json',rows)
 freq=collections.Counter(w for s in rows+body for w in s)
 dump(OUT/'corpus-counts.json',dict(sorted(freq.items())))
 dump(OUT/'feature-report.json',{'count_shape':list(count.shape),'nnz':count.nnz,'density':count.nnz/(count.shape[0]*count.shape[1]),'zero_rows':np.flatnonzero(np.asarray(count.sum(1)).ravel()==0).tolist(),'lsa_explained_variance_ratio_sum':float(svd.explained_variance_ratio_.sum()),'corpus_contexts':len(rows)+len(body),'title_contexts':len(rows),'body_line_contexts':len(body),'corpus_tokens':sum(freq.values()),'corpus_vocabulary':len(freq),'min_count2_words':sum(v>=2 for v in freq.values())})
 print('prepared',load(OUT/'feature-report.json'),flush=True)
class Corpus:
 def __iter__(self):
  with gzip.open(OUT/'corpus.jsonl.gz','rt',encoding='utf-8') as f:
   for line in f:yield json.loads(line)
def diagnostic_pairs(model,count=1024):
 rng=np.random.default_rng(29);vocab=model.wv.key_to_index;pos=[]
 for sent in Corpus():
  ids=[vocab[w] for w in sent if w in vocab]
  for a,b in zip(ids,ids[1:]):
   pos.append((a,b))
   if len(pos)>=count:break
  if len(pos)>=count:break
 freq=np.array([model.wv.get_vecattr(w,'count') for w in model.wv.index_to_key],dtype=np.float64)
 prob=freq**.75;prob/=prob.sum();neg=[]
 for a,b in pos:
  ns=[]
  while len(ns)<5:
   w=int(rng.choice(len(prob),p=prob))
   if w!=b:ns.append(w)
  neg.append(ns)
 return np.array(pos,dtype=np.int32),np.array(neg,dtype=np.int32),prob
def diagnostic_sgns(U,V,pos,neg):
 c=U[pos[:,0]].astype(np.float64);p=np.sum(c*V[pos[:,1]],axis=1)
 n=np.einsum('bd,bkd->bk',c,V[neg])
 return {'mean_loss':float(np.mean(np.logaddexp(0,-p)+np.logaddexp(0,n).sum(1))),'positive_logits':p,'negative_logits':n}
def train_words():
 from gensim.models import Word2Vec, Doc2Vec
 from gensim.models.doc2vec import TaggedDocument
 d=OUT/'words';d.mkdir(exist_ok=True)
 cfg=CONFIG['words'];model=Word2Vec(**cfg);model.build_vocab(Corpus())
 pos,neg,prob=diagnostic_pairs(model)
 np.savez_compressed(d/'diagnostic-pairs.npz',positive=pos,negative=neg,noise_probability=prob)
 np.savez_compressed(d/'initial.npz',input=model.wv.vectors,output=model.syn1neg)
 history=[{'epoch':0,**{k:v for k,v in diagnostic_sgns(model.wv.vectors,model.syn1neg,pos,neg).items() if k=='mean_loss'}}]
 for epoch in range(cfg['epochs']):
  start=.025-(.025-.0001)*epoch/cfg['epochs'];end=.025-(.025-.0001)*(epoch+1)/cfg['epochs']
  effective,raw=model.train(Corpus(),total_examples=model.corpus_count,epochs=1,start_alpha=start,end_alpha=end,compute_loss=True)
  diag=diagnostic_sgns(model.wv.vectors,model.syn1neg,pos,neg)
  history.append({'epoch':epoch+1,'start_alpha':start,'end_alpha':end,'effective_words':int(effective),'raw_words':int(raw),'gensim_loss_counter':float(model.get_latest_training_loss()),'mean_loss':diag['mean_loss']})
  print('SGNS',history[-1],flush=True)
 model.save(str(d/'model.gensim'));np.savez_compressed(d/'vectors.npz',input=model.wv.vectors,output=model.syn1neg)
 dump(d/'vocabulary.json',[{'word':w,'count':int(model.wv.get_vecattr(w,'count'))} for w in model.wv.index_to_key])
 dump(d/'history.json',history);dump(d/'diagnostic.json',diag)
 rows=load(OUT/'title-tokens.json');mean=np.zeros((len(rows),cfg['vector_size']),dtype=np.float64);known=[]
 for i,ss in enumerate(rows):
  idx=[model.wv.key_to_index[w] for w in ss if w in model.wv.key_to_index];known.append(len(idx))
  if idx:mean[i]=model.wv.vectors[idx].astype(np.float64).mean(0)
 save_feature('mean_sgns_raw',mean);save_feature('mean_sgns',normalize(mean))
 dump(d/'title-coverage.json',{'known_tokens':known,'all_tokens':[len(s) for s in rows],'zero_titles':np.flatnonzero(np.array(known)==0).tolist()})
 class Tagged:
  def __iter__(self):
   for i,s in enumerate(Corpus()):yield TaggedDocument(s,[i])
 pc={k:v for k,v in CONFIG['paragraphs'].items() if k!='context_unit'}
 doc=Doc2Vec(**pc);doc.build_vocab(Tagged())
 np.savez_compressed(d/'paragraph-initial.npz',document=doc.dv.vectors[:len(rows)],output=doc.syn1neg)
 dh=[]
 for epoch in range(pc['epochs']):
  start=.025-(.025-.0001)*epoch/pc['epochs'];end=.025-(.025-.0001)*(epoch+1)/pc['epochs']
  doc.train(Tagged(),total_examples=doc.corpus_count,epochs=1,start_alpha=start,end_alpha=end)
  dh.append({'epoch':epoch+1,'start_alpha':start,'end_alpha':end,'input_contexts':int(doc.corpus_count),'input_raw_words':int(doc.corpus_total_words)})
  print('PV-DBOW',dh[-1],flush=True)
 doc.save(str(d/'paragraph-model.gensim'))
 np.savez_compressed(d/'paragraph-vectors.npz',document=doc.dv.vectors,output=doc.syn1neg)
 dump(d/'paragraph-vocabulary.json',doc.wv.index_to_key);dump(d/'paragraph-history.json',dh)
 save_feature('dbow64_raw',doc.dv.vectors[:len(rows)].astype(np.float64));save_feature('dbow64',normalize(doc.dv.vectors[:len(rows)].astype(np.float64)))
 print('word and document features complete',flush=True)
def train_autoencoder():
 import torch
 from torch import nn
 torch.set_num_threads(4);torch.manual_seed(SEED)
 x=feature('tfidf');v=x.shape[1];cfg=CONFIG['ae'];d=OUT/'ae';d.mkdir(exist_ok=True)
 model=nn.Sequential(nn.Linear(v,128),nn.ReLU(),nn.Linear(128,32),nn.Linear(32,128),nn.ReLU(),nn.Linear(128,v))
 opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'],betas=tuple(cfg['betas']),eps=cfg['eps'],foreach=False)
 def save(name,step):torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'step':step,'input_dimension':v},d/name)
 def forward_all():
  result=[];total=0.
  with torch.no_grad():
   for lo in range(0,x.shape[0],512):
    xb=torch.from_numpy(x[lo:lo+512].toarray().astype(np.float32));h=model[:3](xb);y=model[3:](h)
    result.append(h.numpy());total+=float(((y-xb)**2).sum().item())
  return np.concatenate(result).astype(np.float64),total/x.shape[0]
 save('initial.pt',0);_,loss0=forward_all();hist=[{'epoch':0,'updates':0,'reconstruction_sum_mse':loss0}]
 rng=np.random.default_rng(SEED);orders=[];trace=[];step=0
 for epoch in range(cfg['epochs']):
  order=rng.permutation(x.shape[0]);orders.append(order.astype(np.int32))
  for lo in range(0,len(order),cfg['batch_size']):
   ix=order[lo:lo+cfg['batch_size']];xb=torch.from_numpy(x[ix].toarray().astype(np.float32))
   opt.zero_grad(set_to_none=True);pred=model(xb);loss=((pred-xb)**2).sum(1).mean();loss.backward()
   if step==0:
    rec={'indices':ix,'input':xb.numpy(),'prediction_before':pred.detach().numpy(),'loss':np.array(float(loss.detach()))}
    for name,p in model.named_parameters():rec['before_'+name]=p.detach().numpy().copy();rec['gradient_'+name]=p.grad.numpy().copy()
   opt.step();step+=1
   if step==1:
    for name,p in model.named_parameters():rec['after_'+name]=p.detach().numpy().copy()
    np.savez_compressed(d/'first-update.npz',**rec);save('step1.pt',step)
   trace.append(float(loss.detach()))
  h,total=forward_all();hist.append({'epoch':epoch+1,'updates':step,'reconstruction_sum_mse':total})
  if epoch+1==10:save('epoch10.pt',step)
  dump(d/'history.json',hist);print('AE',hist[-1],flush=True)
 save('last.pt',step);np.savez_compressed(d/'trace.npz',orders=np.stack(orders),losses=np.array(trace))
 save_feature('ae32_raw',h);save_feature('ae32',normalize(h))
 dump(d/'config.json',{**cfg,'input_dimension':v,'parameters':sum(p.numel() for p in model.parameters()),'examples':x.shape[0],'updates':step})
 print('autoencoder complete',flush=True)
def cluster_one(name,k):
 x=feature(name);d=OUT/'clusters'/f'{name}-k{k}';d.mkdir(parents=True,exist_ok=True);runs=[];best=None
 with threadpool_limits(limits=2):
  for run in range(CONFIG['kmeans']['n_init']):
   seed=SEED+run;init,ix=kmeans_plusplus(x,n_clusters=k,random_state=seed)
   model=KMeans(n_clusters=k,init=init,n_init=1,max_iter=300,tol=1e-4,algorithm='lloyd',random_state=seed).fit(x)
   pred=model.predict(x)
   np.savez_compressed(d/f'run-{run}.npz',initial_centers=init,initial_indices=ix,centers=model.cluster_centers_,labels=pred,inertia=np.array(model.inertia_),iterations=np.array(model.n_iter_))
   rr={'run':run,'seed':seed,'inertia':float(model.inertia_),'iterations':int(model.n_iter_),'sizes':np.bincount(pred,minlength=k).tolist()}
   runs.append(rr)
   if best is None or rr['inertia']<best['inertia']:best=rr.copy();bestmodel=model
  joblib.dump(bestmodel,d/'model.joblib',compress=3);np.save(d/'labels.npy',bestmodel.predict(x))
  dump(d/'selection.json',{'feature':name,'k':k,'criterion':'minimum unlabeled inertia; first run wins exact tie','runs':runs,'selected':best})
 print('KMEANS',name,k,best['inertia'],best['iterations'],flush=True)
def cluster(stage):
 specs={'base':[('count',20),('count_l2',20),('tfidf',20)]+[('lsa100',k) for k in CONFIG['cluster_counts']],'learned':[('ae32',20),('mean_sgns',20),('dbow64',20)]}
 for name,k in specs[stage]:cluster_one(name,k)
def pair_metrics(true,pred):
 true=np.asarray(true,dtype=bool);pred=np.asarray(pred,dtype=bool)
 tp=int(np.sum(true&pred));fp=int(np.sum(~true&pred));fn=int(np.sum(true&~pred));tn=int(np.sum(~true&~pred))
 return counts_metrics(tp,fp,fn,tn)
def counts_metrics(tp,fp,fn,tn):
 den=17*tp+16*fp+fn
 return {'TP':int(tp),'FP':int(fp),'FN':int(fn),'TN':int(tn),'precision':tp/(tp+fp) if tp+fp else 0.,'recall':tp/(tp+fn) if tp+fn else 0.,'F0.25':17*tp/den if den else 0.,'accuracy':(tp+tn)/(tp+fp+fn+tn)}
def all_pairs_metrics(y,z):
 _,y=np.unique(y,return_inverse=True);_,z=np.unique(z,return_inverse=True)
 mat=np.zeros((y.max()+1,z.max()+1),dtype=np.int64);np.add.at(mat,(y,z),1)
 choose=lambda v:int(np.sum(v*(v-1)//2))
 tp=choose(mat);pp=choose(mat.sum(0));positive=choose(mat.sum(1));total=len(y)*(len(y)-1)//2
 return counts_metrics(tp,pp-tp,positive-tp,total-pp-positive+tp),mat
def evaluate():
 y=np.loadtxt(DATA/'label_StackOverflow.txt',dtype=np.int32)
 pairs=np.load(DATA/'pairs.npz');xx,yy=pairs['x_ID'],pairs['y_ID'];truth=y[xx]==y[yy];rows=[]
 for d in sorted((OUT/'clusters').iterdir()):
  z=np.load(d/'labels.npy');allm,mat=all_pairs_metrics(y,z);qm=pair_metrics(truth,z[xx]==z[yy])
  sel=load(d/'selection.json')
  row={'name':d.name,'feature':sel['feature'],'k':sel['k'],'all_unordered_pairs':allm,'provided_5m_rows':qm,'NMI_geometric':float(normalized_mutual_info_score(y,z,average_method='geometric')),'inertia':sel['selected']['inertia'],'selected_run':sel['selected']['run'],'iterations':sel['selected']['iterations']}
  rows.append(row);np.save(d/'contingency.npy',mat);dump(d/'postfit-evaluation.json',row)
 selected=np.load(OUT/'clusters'/'lsa100-k20'/'labels.npy')
 pred=(selected[xx]==selected[yy]).astype(np.uint8)
 out=OUT/'submission.csv'
 with out.open('w',encoding='utf-8',newline='') as f:
  w=csv.writer(f);w.writerow(['ID','Ans']);w.writerows(zip(pairs['ID'].tolist(),pred.tolist()))
 dump(OUT/'evaluation.json',{'label_use':'post-fit evaluation on all labels; original private/public partition is not supplied','submission_selection':CONFIG['submission'],'models':rows,'all-negative-provided-5m':pair_metrics(truth,np.zeros(len(truth),bool)),'all-positive-provided-5m':pair_metrics(truth,np.ones(len(truth),bool)),'one-document-per-cluster-provided-5m':pair_metrics(truth,xx==yy),'submission':{'path':'submission.csv','rows':len(pred),'positive':int(pred.sum()),'negative':int(len(pred)-pred.sum())}})
 print(json.dumps(rows,ensure_ascii=False,indent=2),flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','words','ae','base','learned','evaluate']);args=ap.parse_args()
 OUT.mkdir(exist_ok=True,parents=True)
 if args.stage=='prepare':
  with threadpool_limits(limits=2):prepare()
 elif args.stage=='words':train_words()
 elif args.stage=='ae':train_autoencoder()
 elif args.stage in ['base','learned']:cluster(args.stage)
 elif args.stage=='evaluate':evaluate()
if __name__=='__main__':main()
