"""HW6 image clustering: official-file pipeline and an explicitly separate public-data teaching run."""
import os
os.environ['OMP_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='4'
from pathlib import Path
import argparse,csv,gzip,json,math,time
import numpy as np
import torch
from torch import nn
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
threadpool_limits(4);torch.set_num_threads(4)
B=Path(__file__).resolve().parent
def write_json(p,x):
 Path(p).parent.mkdir(parents=True,exist_ok=True)
 Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def idx(path):
 raw=gzip.open(path,'rb').read()
 magic,n,h,w=np.frombuffer(raw[:16],dtype='>u4')
 if int(magic)!=2051:raise ValueError('Expected IDX image file')
 return np.frombuffer(raw[16:],dtype=np.uint8).reshape(int(n),int(h)*int(w)).copy()
def make_teaching():
 root=B.parents[2]
 mn=root/'sources/data/mnist';fa=root/'sources/data/ml2017-fall-hw6/teaching-fashion'
 m=idx(mn/'train-images-idx3-ubyte.gz');f=idx(fa/'train-images-idx3-ubyte.gz')
 mt=idx(mn/'t10k-images-idx3-ubyte.gz')[:5000];ft=idx(fa/'t10k-images-idx3-ubyte.gz')[:5000]
 rng=np.random.default_rng(17);order=rng.permutation(len(m)+len(f));pool=np.concatenate([m,f])[order]
 origins=np.concatenate([np.zeros(len(m),dtype=np.int8),np.ones(len(f),dtype=np.int8)])[order]
 source_index=np.concatenate([np.arange(len(m)),np.arange(len(f))])[order]
 held=np.concatenate([mt,ft]);truth=np.repeat([0,1],[len(mt),len(ft)]).astype(np.int8)
 o=B/'teaching-data';o.mkdir(exist_ok=True)
 np.save(o/'images.npy',pool);np.save(o/'visualization.npy',held)
 np.savez_compressed(o/'origin-evaluation-only.npz',pool_origin=origins,pool_source_index=source_index,pool_order=order,heldout_origin=truth,heldout_source_index=np.tile(np.arange(5000),2))
 a=rng.integers(0,len(held),20000);b=(a+rng.integers(1,len(held),20000))%len(held)
 with (o/'test_case.csv').open('w',newline='',encoding='utf-8') as h:
  wr=csv.writer(h);wr.writerow(['ID','image1_index','image2_index']);wr.writerows(zip(range(20000),a.tolist(),b.tolist()))
 np.savez_compressed(o/'pair-evaluation-only.npz',i=a,j=b,truth=(truth[a]==truth[b]).astype(np.int8))
 write_json(o/'provenance.json',{'scope':'自建教學資料；不是2017 Kaggle image.npy或官方test_case.csv','source_mnist':str(mn.relative_to(root)).replace('\\','/'),'source_fashion':str(fa.relative_to(root)).replace('\\','/'),'pool':len(pool),'common_fit':110000,'reconstruction_validation':10000,'heldout':len(held),'heldout_per_origin':5000,'seed':17,'shuffle':'numpy default_rng(17).permutation(120000)','fit_labels_used':False,'pair_cases':20000,'pair_indices':'zero based rows of visualization.npy; nonself draws; repeats allowed'})
 print('made teaching pool',pool.shape,'heldout',held.shape,flush=True)
class Autoencoder(nn.Module):
 def __init__(self):
  super().__init__()
  self.layers=nn.ModuleList([nn.Linear(a,b) for a,b in zip([784,128,64,32,64,128],[128,64,32,64,128,784])])
 def encode(self,x):
  for layer in self.layers[:3]:x=torch.relu(layer(x))
  return x
 def forward(self,x):
  z=self.encode(x);x=z
  for layer in self.layers[3:-1]:x=torch.relu(layer(x))
  return torch.sigmoid(self.layers[-1](x)),z
def initialize(model):
 for layer in model.layers:nn.init.xavier_uniform_(layer.weight);nn.init.zeros_(layer.bias)
def normalized(path):
 x=np.load(path,mmap_mode='r')
 if x.ndim==3:x=x.reshape(len(x),-1)
 if x.shape[1]!=784:raise ValueError('Expected N x 784 grayscale rows')
 return np.asarray(x,dtype=np.float32)/255.0
@torch.no_grad()
def forward(model,x,batch=1024):
 zs=[];ms=[];rr=[]
 for start in range(0,len(x),batch):
  y,z=model(torch.from_numpy(x[start:start+batch]));zs.append(z.numpy());ms.append(((y.numpy()-x[start:start+batch])**2).mean(axis=1))
  if start==0:rr=y[:16].numpy().copy()
 return np.concatenate(zs),np.concatenate(ms),rr
def predict_centers(z,centers):
 z=np.asarray(z,dtype=np.float64);c=np.asarray(centers,dtype=np.float64)
 return np.argmin(np.sum((z[:,None,:]-c[None,:,:])**2,axis=2),axis=1).astype(np.int8)
def fit(images,out,epochs=50,validation_count=10000,seed=17):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 x=normalized(images);nfit=len(x)-validation_count
 train=x[:nfit];valid=x[nfit:]
 config={'scope':'PCA/AE/KMeans fit only first nfit rows; last rows are reconstruction validation','images':str(images),'n':len(x),'nfit':nfit,'nvalid':len(valid),'shape':[784,128,64,32,64,128,784],'pca_dimensions':32,'epochs':epochs,'batch_size':256,'seed':seed,'learning_rate':.0005,'adam_betas':[.9,.999],'adam_epsilon':1e-8,'initialization':'Glorot uniform weights; zero biases; torch seed17','loss':'mean squared error over batch and all784 pixels','shuffle':'epoch seed 20261121+epoch, np.default_rng(seed).permutation(nfit)','selected_model':'epoch50 last for reference-style final model; lowest validation checkpoint also saved','kmeans':{'clusters':2,'random_state':17,'n_init':10,'fit_rows':nfit,'algorithm':'lloyd'},'origin_labels_read_by_fit':False,'threads':4}
 write_json(out/'config.json',config)
 t=time.perf_counter()
 mu=train.mean(axis=0,dtype=np.float64);centered=train.astype(np.float64)-mu
 cov=centered.T@centered/(nfit-1);evals,evecs=np.linalg.eigh(cov);ev=evals[::-1];components=evecs[:,::-1][:,:32].T.copy()
 for v in components:
  if v[np.argmax(np.abs(v))]<0:v*=-1
 z=centered@components.T
 km=KMeans(n_clusters=2,random_state=17,n_init=10,algorithm='lloyd').fit(z)
 np.savez_compressed(out/'pca.npz',mean=mu,components=components,eigenvalues=ev,centers=km.cluster_centers_,fit_labels=km.labels_)
 write_json(out/'pca-fit.json',{'inertia':float(km.inertia_),'iterations':int(km.n_iter_),'explained_variance_ratio':(ev[:32]/ev.sum()).tolist(),'fit_counts':np.bincount(km.labels_,minlength=2).tolist(),'seconds':time.perf_counter()-t})
 del centered,cov,z
 torch.manual_seed(seed);model=Autoencoder();initialize(model)
 opt=torch.optim.Adam(model.parameters(),lr=.0005,betas=(.9,.999),eps=1e-8)
 def checkpoint(name,epoch,step):
  torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'step':step,'config':config},out/(name+'.pt'))
 checkpoint('initial',0,0);z0,m0,_=forward(model,valid);best=float(m0.mean());best_epoch=0;checkpoint('best',0,0)
 hist=[{'epoch':0,'step':0,'training_batch_mse':None,'validation_mse':best}];orders=np.empty((epochs,nfit),dtype=np.int32);step=0
 for epoch in range(1,epochs+1):
  order=np.random.default_rng(20261121+epoch).permutation(nfit);orders[epoch-1]=order
  loss_total=0.0
  for offset in range(0,nfit,256):
   ix=order[offset:offset+256];batch=torch.from_numpy(train[ix]);opt.zero_grad(set_to_none=True)
   rec,z=model(batch);loss=((rec-batch)**2).mean();loss.backward()
   if step==0:
    first={};first['indices']=ix;first['input']=batch.numpy();first['reconstruction_before']=rec.detach().numpy();first['latent_before']=z.detach().numpy()
    for name,param in model.named_parameters():first['initial__'+name]=param.detach().numpy().copy();first['gradient__'+name]=param.grad.detach().numpy().copy()
    first_loss=float(loss.detach())
   opt.step();step+=1;loss_total+=float(loss.detach())*len(ix)
   if step==1:
    for name,param in model.named_parameters():first['updated__'+name]=param.detach().numpy().copy()
    np.savez_compressed(out/'first-update.npz',**first);checkpoint('step1',0,1)
    write_json(out/'first-update.json',{'loss':first_loss,'batch':len(ix),'reduction':'sum/(256*784)','parameter_count':sum(p.numel() for p in model.parameters()),'gradient_l2':float(np.sqrt(sum(np.sum(v.astype(np.float64)**2) for k,v in first.items() if k.startswith('gradient__'))))})
   del rec,z,loss
  _,mv,_=forward(model,valid);v=float(mv.mean())
  hist.append({'epoch':epoch,'step':step,'training_batch_mse':loss_total/nfit,'validation_mse':v})
  if v<best:best=v;best_epoch=epoch;checkpoint('best',epoch,step)
  write_json(out/'history.json',hist)
  print(json.dumps({'epoch':epoch,'train_mse':loss_total/nfit,'valid_mse':v,'seconds':time.perf_counter()-t}),flush=True)
 checkpoint('last',epochs,step);np.savez_compressed(out/'batch-orders.npz',orders=orders)
 for name in ['best','last']:
  obj=torch.load(out/(name+'.pt'),map_location='cpu',weights_only=False);model.load_state_dict(obj['model']);zz,_,_=forward(model,train)
  km=KMeans(n_clusters=2,random_state=17,n_init=10,algorithm='lloyd').fit(zz.astype(np.float64))
  np.savez_compressed(out/('ae-'+name+'-kmeans.npz'),centers=km.cluster_centers_,fit_labels=km.labels_)
  write_json(out/('ae-'+name+'-fit.json'),{'inertia':float(km.inertia_),'iterations':int(km.n_iter_),'fit_counts':np.bincount(km.labels_,minlength=2).tolist(),'epoch':obj['epoch']})
 write_json(out/'training-summary.json',{'steps':step,'best_epoch':best_epoch,'best_validation_mse':best,'last_validation_mse':hist[-1]['validation_mse'],'seconds':time.perf_counter()-t,'origin_labels_used':False})

def binary_metrics(y,p):
 y=np.asarray(y);p=np.asarray(p)
 tp=int(np.sum((y==1)&(p==1)));fp=int(np.sum((y==0)&(p==1)));fn=int(np.sum((y==1)&(p==0)));tn=int(np.sum((y==0)&(p==0)))
 return {'TP':tp,'FP':fp,'FN':fn,'TN':tn,'precision':tp/(tp+fp) if tp+fp else 0.,'recall':tp/(tp+fn) if tp+fn else 0.,'F1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,'accuracy':(tp+tn)/len(y)}
def full_pair_metrics(origin,pred):
 table=np.zeros((2,2),dtype=np.int64)
 for a,b in zip(origin,pred):table[a,b]+=1
 choose2=lambda z:int(z)*(int(z)-1)//2
 tp=sum(choose2(z) for z in table.ravel());sp=sum(choose2(z) for z in table.sum(0));st=sum(choose2(z) for z in table.sum(1));total=choose2(len(origin))
 fp=sp-tp;fn=st-tp;tn=total-tp-fp-fn
 return {'contingency_origin_by_cluster':table.tolist(),'pairs':total,'TP':tp,'FP':fp,'FN':fn,'TN':tn,'F1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,'best_origin_alignment_accuracy':float(max(np.trace(table),np.trace(table[:,::-1]))/len(origin))}
def pca_forward(pca,x):
 zs=[];ms=[]
 for start in range(0,len(x),1024):
  batch=x[start:start+1024].astype(np.float64);z=(batch-pca['mean'])@pca['components'].T;rec=pca['mean']+z@pca['components']
  zs.append(z);ms.append(np.mean((batch-rec)**2,axis=1))
  if start==0:rr=rec[:16].copy()
 return np.concatenate(zs),np.concatenate(ms),rr
def infer(method,out,x):
 out=Path(out)
 if method=='pca':
  pc=np.load(out/'pca.npz');z,mse,rec=pca_forward(pc,x);centers=pc['centers']
 else:
  name=method.removeprefix('ae-');obj=torch.load(out/(name+'.pt'),map_location='cpu',weights_only=False);model=Autoencoder();model.load_state_dict(obj['model'])
  z,mse,rec=forward(model,x);centers=np.load(out/('ae-'+name+'-kmeans.npz'))['centers']
 return z,mse,rec,predict_centers(z,centers)
def evaluate_teaching(out):
 out=Path(out);config=json.loads((out/'config.json').read_text(encoding='utf-8'))
 d=B/'teaching-data';pool=normalized(d/'images.npy');held=normalized(d/'visualization.npy')
 truth=np.load(d/'origin-evaluation-only.npz');pair=np.load(d/'pair-evaluation-only.npz');nfit=config['nfit']
 splits={'fit':pool[:nfit],'validation':pool[nfit:],'heldout':held}
 origins={'fit':truth['pool_origin'][:nfit],'validation':truth['pool_origin'][nfit:],'heldout':truth['heldout_origin']}
 summary={'scope':'自建 MNIST/Fashion-MNIST 教學資料；全部 origin 僅在 fit 完成後讀取，用於評估','methods':{}}
 for method in ['pca','ae-best','ae-last']:
  md={}
  for split,x in splits.items():
   z,mse,rec,lab=infer(method,out,x)
   np.savez_compressed(out/(method+'-'+split+'-predictions.npz'),features=z,mse_per_image=mse,labels=lab,reconstruction_first16=rec)
   metrics=full_pair_metrics(origins[split],lab)
   md[split]={'n':len(x),'mse':float(mse.astype(np.float64).mean()),'cluster_counts':np.bincount(lab,minlength=2).tolist(),'all_unordered_pairs':metrics}
   if split=='heldout':
    answers=(lab[pair['i']]==lab[pair['j']]).astype(np.int8)
    md[split]['sampled_20000_pairs']=binary_metrics(pair['truth'],answers)
    with (out/(method+'-pair-predictions.csv')).open('w',encoding='utf-8',newline='') as f:
     w=csv.writer(f);w.writerow(['ID','Ans']);w.writerows(zip(range(len(answers)),answers.tolist()))
   print(method,split,md[split]['mse'],metrics['F1'],flush=True)
  summary['methods'][method]=md
 initial=torch.load(out/'initial.pt',map_location='cpu',weights_only=False);model=Autoencoder();model.load_state_dict(initial['model'])
 summary['initial']={}
 for split in ['validation','heldout']:
  z,mse,rec=forward(model,splits[split])
  np.savez_compressed(out/('initial-'+split+'-predictions.npz'),features=z,mse_per_image=mse,reconstruction_first16=rec)
  summary['initial'][split]={'mse':float(mse.astype(np.float64).mean())}
 write_json(out/'evaluation.json',summary)
def predict(method,out,images,pairs,output):
 x=normalized(images);z,mse,rec,labels=infer(method,out,x)
 with open(pairs,encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 with open(output,'w',encoding='utf-8',newline='') as f:
  w=csv.writer(f);w.writerow(['ID','Ans'])
  for row in rows:
   a=int(row['image1_index']);b=int(row['image2_index'])
   w.writerow([row['ID'],int(labels[a]==labels[b])])
 print(json.dumps({'method':method,'images':len(x),'pairs':len(rows),'output':str(output)},ensure_ascii=False))
if __name__=='__main__':
 ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='command',required=True)
 sub.add_parser('make-teaching')
 tr=sub.add_parser('fit');tr.add_argument('--images',required=True);tr.add_argument('--out',required=True);tr.add_argument('--epochs',type=int,default=50);tr.add_argument('--validation-count',type=int,default=10000)
 ev=sub.add_parser('evaluate-teaching');ev.add_argument('--out',required=True)
 pr=sub.add_parser('predict');pr.add_argument('--method',choices=['pca','ae-best','ae-last'],default='ae-last');pr.add_argument('--model-dir',required=True);pr.add_argument('--images',required=True);pr.add_argument('--pairs',required=True);pr.add_argument('--output',required=True)
 a=ap.parse_args()
 if a.command=='make-teaching':make_teaching()
 elif a.command=='fit':fit(a.images,a.out,a.epochs,a.validation_count)
 elif a.command=='evaluate-teaching':evaluate_teaching(a.out)
 else:predict(a.method,a.model_dir,a.images,a.pairs,a.output)
