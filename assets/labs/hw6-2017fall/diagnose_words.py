from pathlib import Path
import json,numpy as np
from sklearn.manifold import TSNE
from sklearn.metrics import pairwise_distances
from threadpoolctl import threadpool_limits
threadpool_limits(4)
OUT=Path('assets/labs/hw6-2017fall/words')
vocab=json.loads((OUT/'vocab.json').read_text(encoding='utf-8'));index={x['word']:i for i,x in enumerate(vocab)}
v=np.load(OUT/'vectors.npz');initial=np.load(OUT/'initial.npz');plot=np.load(OUT/'plot-data.npz');X=plot['normalized'].astype(np.float64)
D=pairwise_distances(X);np.fill_diagonal(D,np.inf);high=np.argsort(D,axis=1,kind='stable')[:,:10]
embs={'pca':plot['pca'],'tsne-p30-pca-seed17':plot['tsne17'],'tsne-p30-pca-seed29':plot['tsne29']}
for perp in [10,50]:
 model=TSNE(n_components=2,perplexity=perp,init='pca',learning_rate='auto',max_iter=1000,random_state=17)
 embs[f'tsne-p{perp}-pca-seed17']=model.fit_transform(X.astype(np.float32))
 print('projection',perp,flush=True)
for seed in [17,29]:
 model=TSNE(n_components=2,perplexity=30,init='random',learning_rate='auto',max_iter=1000,random_state=seed)
 embs[f'tsne-p30-random-seed{seed}']=model.fit_transform(X.astype(np.float32))
 print('random projection',seed,flush=True)
diag={}
for name,Y in embs.items():
 d=pairwise_distances(Y);np.fill_diagonal(d,np.inf);low=np.argsort(d,axis=1,kind='stable')[:,:10]
 overlap=np.array([len(set(a)&set(b))/10 for a,b in zip(high,low)])
 diag[name]={'coordinates':Y.tolist(),'nearest10_in_2d':low.tolist(),'nearest10_overlap_fraction':overlap.tolist(),'mean_overlap':float(overlap.mean())}
rng=np.random.default_rng(20261121)
reservoir=[]
with (OUT/'sentences-tokenized.txt').open(encoding='utf-8') as f:
 for line in f:
  ids=[index[w] for w in line.split() if w in index]
  reservoir.extend((ids[i],ids[j]) for i in range(len(ids)) for j in range(max(0,i-2),min(len(ids),i+3)) if i!=j)
  if len(reservoir)>=10000:break
chosen=rng.choice(len(reservoir),1024,replace=False);pairs=np.array(reservoir,dtype=np.int64)[chosen]
noise=np.array([x['count'] for x in vocab],float)**.75;noise/=noise.sum()
neg=rng.choice(len(vocab),(len(pairs),5),p=noise)
for i in range(len(pairs)):
 while np.any(neg[i]==pairs[i,1]):
  mask=neg[i]==pairs[i,1];neg[i,mask]=rng.choice(len(vocab),int(mask.sum()),p=noise)
def evals(a,b):
 pos=(a[pairs[:,0]].astype(float)*b[pairs[:,1]].astype(float)).sum(1)
 nz=np.einsum('bd,bkd->bk',a[pairs[:,0]].astype(float),b[neg].astype(float))
 terms=np.logaddexp(0,-pos)+np.logaddexp(0,nz).sum(1)
 return {'positive_logits':pos.tolist(),'negative_logits':nz.tolist(),'loss_each':terms.tolist(),'mean_loss':float(terms.mean())}
a0,b0=initial['input_vectors'],initial['output_vectors'];a,b=v['input_vectors'],v['output_vectors']
np.savez_compressed(OUT/'diagnostic-pairs.npz',pairs=pairs,negatives=neg,population_pairs=np.array(reservoir),chosen=chosen)
result={'scope':'fixed training-corpus pairs for a transparent frozen-weight SGNS diagnostic; these are not the stochastic minibatches used inside gensim','pair_radius':2,'pairs':1024,'negatives_each':5,'negative_draw':'count^0.75, with replacement; redraw exact positive collisions','seed':20261121,'initial':evals(a0,b0),'trained':evals(a,b),'high_dim_nearest10':high.tolist(),'projections':diag,'pca_init_seed17_29_coordinate_maxdiff':float(np.max(np.abs(plot['tsne17']-plot['tsne29'])))}
(OUT/'diagnostics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'initial_loss':result['initial']['mean_loss'],'trained_loss':result['trained']['mean_loss'],'overlap':{k:x['mean_overlap'] for k,x in diag.items()},'pca_init_seed_diff':result['pca_init_seed17_29_coordinate_maxdiff']}),flush=True)
