"""HW6 official Chinese corpus -> jieba -> SGNS -> 2D diagnostics."""
import os
os.environ['OMP_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='4'
from pathlib import Path
from collections import Counter
import json,time
import numpy as np
import jieba
from gensim.models import Word2Vec
from gensim.models.callbacks import CallbackAny2Vec
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
threadpool_limits(4)
ROOT=Path.cwd();DATA=ROOT/'sources/data/ml2017-fall-hw6'
OUT=ROOT/'assets/labs/hw6-2017fall/words';OUT.mkdir(parents=True,exist_ok=True)
tokenpath=OUT/'sentences-tokenized.txt'
t=time.perf_counter()
jieba.set_dictionary(str(DATA/'dict.txt.big'))
if not tokenpath.exists():
 with (DATA/'all_sents.txt').open(encoding='utf-8') as f,tokenpath.open('w',encoding='utf-8',newline='\n') as g:
  for i,line in enumerate(f,1):
   tokens=[x for x in jieba.lcut(line.strip(),HMM=True) if x.strip()]
   g.write(' '.join(tokens)+'\n')
   if i%100000==0:print('segmented',i,'seconds',time.perf_counter()-t,flush=True)
class Sentences:
 def __iter__(self):
  with tokenpath.open(encoding='utf-8') as f:
   for line in f:yield line.split()
counts=Counter()
n=0
for s in Sentences():counts.update(s);n+=1
config={'corpus':'all_sents.txt','sentences':n,'tokens':sum(counts.values()),'dictionary':'dict.txt.big','segmentation':'jieba 0.42.1 HMM=True, remove whitespace tokens, keep punctuation','vector_size':64,'window':5,'min_count':5,'sg':1,'negative':5,'ns_exponent':0.75,'sample':0.001,'hs':0,'epochs':5,'workers':1,'seed':17,'alpha':0.025,'min_alpha':0.0001,'shrink_windows':True,'visualization_min_count':3000,'tsne_input':'L2-normalized input embedding','tsne_perplexity':30,'tsne_max_iter':1000,'tsne_seeds':[17,29]}
(OUT/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
history=[]
class Recorder(CallbackAny2Vec):
 def __init__(self):self.prev=0;self.epoch=0
 def on_epoch_end(self,model):
  self.epoch+=1;cur=float(model.get_latest_training_loss())
  row={'epoch':self.epoch,'cumulative_negative_sampling_loss':cur,'epoch_loss':cur-self.prev,'seconds':time.perf_counter()-t};history.append(row);self.prev=cur
  print(json.dumps(row),flush=True)
model=Word2Vec(vector_size=64,window=5,min_count=5,sg=1,negative=5,ns_exponent=0.75,sample=0.001,hs=0,workers=1,seed=17,alpha=0.025,min_alpha=0.0001,shrink_windows=True)
model.build_vocab(Sentences())
np.savez_compressed(OUT/'initial.npz',input_vectors=model.wv.vectors,output_vectors=model.syn1neg)
model.train(Sentences(),total_examples=n,epochs=5,compute_loss=True,callbacks=[Recorder()])
model.save(str(OUT/'word2vec.model'))
vocab=model.wv.index_to_key
(OUT/'vocab.json').write_text(json.dumps([{'word':w,'count':counts[w]} for w in vocab],ensure_ascii=False)+'\n',encoding='utf-8')
vec=model.wv.vectors.copy();norm=vec/np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1e-30)
np.savez_compressed(OUT/'vectors.npz',input_vectors=vec,output_vectors=model.syn1neg,normalized=norm)
selected=np.array([i for i,w in enumerate(vocab) if counts[w]>=3000])
print('vocabulary',len(vocab),'plot words',len(selected),flush=True)
allpca=PCA(n_components=2,svd_solver='full').fit(norm[selected])
pc=allpca.transform(norm[selected])
ts={}
for seed in [17,29]:
 obj=TSNE(n_components=2,perplexity=30,init='pca',learning_rate='auto',max_iter=1000,random_state=seed,method='barnes_hut')
 points=obj.fit_transform(norm[selected])
 ts[str(seed)]={'points':points.tolist(),'kl_divergence':float(obj.kl_divergence_),'iterations':int(obj.n_iter_)}
 print('tsne',seed,ts[str(seed)]['kl_divergence'],flush=True)
queries=['我','你','他','我們','台北','北京','醫院','醫生','媽媽','爸爸','昨天','今天','明天','台灣','中國','學校','老師','學生','一','二','三']
near={}
for w in queries:
 if w not in model.wv:continue
 i=model.wv.key_to_index[w];sim=norm@norm[i];order=np.argsort(-sim,kind='stable');order=order[order!=i][:10]
 near[w]=[{'word':vocab[j],'index':int(j),'cosine':float(sim[j]),'count':counts[vocab[j]]} for j in order]
np.savez_compressed(OUT/'plot-data.npz',selected_indices=selected,embedding=vec[selected],normalized=norm[selected],pca=pc,tsne17=np.array(ts['17']['points']),tsne29=np.array(ts['29']['points']))
result={'config':config,'vocabulary':len(vocab),'top30':counts.most_common(30),'threshold_counts':{str(k):sum(counts[w]>=k for w in vocab) for k in [3000,4000,5000,6000]},'selected_words':[vocab[i] for i in selected],'history':history,'nearest':near,'pca_explained_variance_ratio':allpca.explained_variance_ratio_.tolist(),'tsne':ts,'seconds':time.perf_counter()-t,'segmentation_examples':{s:jieba.lcut(s,HMM=True) for s in ['我沒有去台北車站','南京市長江大橋','今天媽媽帶我去醫院']}}
(OUT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'vocabulary':len(vocab),'threshold_counts':result['threshold_counts'],'seconds':result['seconds'],'examples':result['segmentation_examples']},ensure_ascii=False),flush=True)
