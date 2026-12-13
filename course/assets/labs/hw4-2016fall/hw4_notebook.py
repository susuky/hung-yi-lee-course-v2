"""Notebook inference and figures from the selected saved configuration."""
from pathlib import Path
import json,csv
import numpy as np,pandas as pd,joblib,torch
from torch import nn
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import CountVectorizer,TfidfTransformer
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import document_lab as dl
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output'
TOPICS=['wordpress','oracle','svn','apache','excel','matlab','visual-studio','cocoa','osx','bash','spring','hibernate','scala','sharepoint','ajax','qt','drupal','linq','haskell','magento']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def ae_model(file):
 ck=torch.load(file,map_location='cpu',weights_only=False);w=ck['model']
 model=nn.Sequential(nn.Linear(w['0.weight'].shape[1],w['0.weight'].shape[0]),nn.ReLU(),nn.Linear(w['2.weight'].shape[1],w['2.weight'].shape[0]),nn.Linear(w['3.weight'].shape[1],w['3.weight'].shape[0]),nn.ReLU(),nn.Linear(w['5.weight'].shape[1],w['5.weight'].shape[0]))
 model.load_state_dict(w);model.eval();return model
def ae_forward(X,file):
 torch.set_num_threads(4);model=ae_model(file);codes=[];loss=0.
 with torch.no_grad():
  for lo in range(0,len(X) if not sparse.issparse(X) else X.shape[0],512):
   xx=X[lo:lo+512];xx=xx.toarray() if sparse.issparse(xx) else xx
   xb=torch.from_numpy(np.asarray(xx,dtype=np.float32));h=model[:3](xb);pred=model[3:](h)
   codes.append(h.numpy());loss+=float(((pred-xb)**2).sum())
 return np.concatenate(codes).astype(float),loss/X.shape[0]
def infer(feature,k):
 tt=dl.titles();pipe=joblib.load(OUT/'text-pipeline.joblib')
 count=pipe['vectorizer'].transform(tt);tf=pipe['tfidf'].transform(count)
 with threadpool_limits(limits=2):
  if feature=='count':X=count
  elif feature=='count_l2':X=normalize(count)
  elif feature=='tfidf':X=tf
  elif feature=='lsa100':X=normalize(pipe['svd'].transform(tf))
  elif feature=='ae32':X=normalize(ae_forward(tf,OUT/'ae/last.pt')[0])
  elif feature=='mean_sgns':
   vec=np.load(OUT/'words/vectors.npz')['input'];vv=read(OUT/'words/vocabulary.json');wi={r['word']:i for i,r in enumerate(vv)}
   X=np.zeros((len(tt),vec.shape[1]))
   for i,t in enumerate(tt):
    ix=[wi[w] for w in dl.tokenize(t) if w in wi]
    if ix:X[i]=vec[ix].astype(float).mean(0)
   X=normalize(X)
  elif feature=='dbow64':X=normalize(np.load(OUT/'words/paragraph-vectors.npz')['document'][:len(tt)].astype(float))
  else:raise ValueError(feature)
  km=joblib.load(OUT/f'clusters/{feature}-k{k}/model.joblib');z=km.predict(X)
 y=np.loadtxt(ROOT/'data/label_StackOverflow.txt',dtype=int);pairs=np.load(ROOT/'data/pairs.npz')
 truth=y[pairs['x_ID']]==y[pairs['y_ID']]
 pred=z[pairs['x_ID']]==z[pairs['y_ID']]
 metrics=dl.pair_metrics(truth,pred);allmetrics,mat=dl.all_pairs_metrics(y,z)
 return {'titles':tt,'pipeline':pipe,'count':count,'tfidf':tf,'X':X,'model':km,'labels':z,'truth':y,'pairs':pairs,'pair_prediction':pred,'metrics':metrics,'all_pair_metrics':allmetrics,'contingency':mat,'feature':feature,'k':k}
def row_dense(X,rows):
 a=X[rows];return a.toarray() if sparse.issparse(a) else a
def pair_detail(run,pair_id):
 pairs=run['pairs'];i=int(np.flatnonzero(pairs['ID']==pair_id)[0]);ids=[int(pairs['x_ID'][i]),int(pairs['y_ID'][i])]
 X=row_dense(run['X'],ids);d=((X[:,None,:]-run['model'].cluster_centers_[None,:,:])**2).sum(2)
 norm=np.linalg.norm(X,axis=1);cos=float(X[0]@X[1]/np.prod(norm)) if np.all(norm>0) else None
 rows=[]
 if run['feature'] in ['mean_sgns','dbow64']:
  v=read(OUT/'words/vocabulary.json') if run['feature']=='mean_sgns' else read(OUT/'words/paragraph-vocabulary.json')
  known=set(r['word'] if isinstance(r,dict) else r for r in v)
  analyze=dl.tokenize
 else:
  known=set(run['pipeline']['vectorizer'].vocabulary_);analyze=run['pipeline']['vectorizer'].build_analyzer()
 for j in ids:
  t=run['titles'][j];tokens=analyze(t)
  rows.append({'TitleID':j,'physical_line':j+1,'title':t,'retained_tokens':[w for w in tokens if w in known],'cluster':int(run['labels'][j]),'true_topic':TOPICS[run['truth'][j]-1]})
 return {'ID':pair_id,'rows':rows,'squared_distances':d,'cosine':cos,'prediction':int(run['labels'][ids[0]]==run['labels'][ids[1]]),'truth':int(run['truth'][ids[0]]==run['truth'][ids[1]])}
def keyword_data(run,cluster):
 vec=CountVectorizer(token_pattern=dl.PATTERN,lowercase=True,min_df=1,dtype=float)
 raw=vec.fit_transform(run['titles']).tocsr();weighted=TfidfTransformer().fit_transform(raw).tocsr()
 ix=np.flatnonzero(run['labels']==cluster);words=vec.get_feature_names_out()
 counts=np.asarray(raw[ix].sum(0)).ravel();mean=np.asarray(weighted[ix].mean(0)).ravel()
 order=np.argsort(-mean,kind='stable')[:12]
 return pd.DataFrame({'word':words[order],'total_count':counts[order].astype(int),'mean_tfidf':mean[order]}),int(len(ix))
def plot_pair(detail,path):
 d=detail['squared_distances'];fig,ax=plt.subplots(2,1,figsize=(11,6),layout='constrained')
 for a,row,dist in zip(ax,detail['rows'],d):
  kk=np.argmin(dist);a.bar(range(len(dist)),dist,color=['#df7a24' if i==kk else '#2563a6' for i in range(len(dist))]);a.set_title(f"TitleID {row['TitleID']} -> cluster {kk}");a.set_ylabel('squared distance');a.set_xlabel('cluster')
 fig.suptitle(f"Pair ID {detail['ID']}: prediction={detail['prediction']}, truth={detail['truth']}");fig.savefig(path,dpi=110,bbox_inches='tight');plt.close(fig)
def plot_keywords(df,cluster,size,path):
 fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained');a=df.iloc[:8].iloc[::-1];ax.barh(a.word,a.mean_tfidf,color='#2c8d70');ax.set_title(f'Current cluster {cluster}, {size} titles');ax.set_xlabel('mean row-L2 TF-IDF; complete diagnostic vocabulary');fig.savefig(path,dpi=110,bbox_inches='tight');plt.close(fig)
def plot_contingency(run,path):
 mat=run['contingency'];frac=mat/mat.sum(1,keepdims=True)
 fig,ax=plt.subplots(figsize=(max(10,run['k']*.18),7),layout='constrained');im=ax.imshow(frac,cmap='Blues',vmin=0,vmax=1,aspect='auto')
 for i,j in zip(*np.where(frac>=.1)):ax.text(j,i,str(mat[i,j]),ha='center',va='center',fontsize=7,color='white' if frac[i,j]>.5 else '#182a42')
 ax.set_yticks(range(20),TOPICS);ax.set_xlabel('current predicted cluster ID');ax.set_title(f"{run['feature']}, K={run['k']}; rows are true topics");fig.colorbar(im,ax=ax);fig.savefig(path,dpi=110,bbox_inches='tight');plt.close(fig)
def plot_projection(run,kind,path):
 pr=np.load(OUT/'projection/coordinates.npz');xy=pr[kind];order=np.random.default_rng(51).permutation(len(xy))
 fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained')
 for a,labels,title,k in [(ax[0],run['labels'],'current predicted clusters',run['k']),(ax[1],run['truth']-1,'released true topics',20)]:
  a.scatter(xy[order,0],xy[order,1],c=labels[order],cmap='tab20' if k==20 else 'turbo',vmin=0,vmax=k-1,s=3,alpha=.5,linewidths=0);a.set_title(title);a.set_aspect('equal',adjustable='datalim')
 fig.suptitle(f"Fixed LSA100-based {kind} coordinates; coloring: {run['feature']} K={run['k']}");fig.savefig(path,dpi=110,bbox_inches='tight');plt.close(fig)
def write_csv(run,path):
 pairs=run['pairs'];n=len(pairs['ID'])
 with Path(path).open('w',encoding='utf-8',newline='') as f:
  f.write('ID,Ans\n')
  for lo in range(0,n,250000):pd.DataFrame({'ID':pairs['ID'][lo:lo+250000],'Ans':run['pair_prediction'][lo:lo+250000].astype(int)}).to_csv(f,index=False,header=False)
 return {'path':str(path),'rows':n,'positive':int(run['pair_prediction'].sum()),'negative':int(n-run['pair_prediction'].sum()),'feature':run['feature'],'k':run['k']}
