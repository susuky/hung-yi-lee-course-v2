"""Follow representations through a trained MNIST classifier."""
from pathlib import Path
import copy,gzip,json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/why-deep-2016/representation'
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
CFG={'seed':17,'train_size':12000,'validation_size':2000,'test_size':2000,'reference_size':2000,'query_size':500,'steps':2000,'batch_size':128,'learning_rate':0.001,'architecture':[784,64,32,16,10],'selection':'minimum validation cross entropy every 100 updates','knn_k':5,'pca_fit':'training reference only','dtype':'float64'}
def save(name,d):(OUT/name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def read_idx(name):
 with gzip.open(ROOT/'sources/data/mnist'/name,'rb')as f:
  header=np.frombuffer(f.read(4),dtype=np.uint8);shape=np.frombuffer(f.read(int(header[3])*4),dtype='>u4');a=np.frombuffer(f.read(),dtype=np.uint8).reshape(tuple(shape))
 return a
def create():
 torch.manual_seed(CFG['seed']);return nn.Sequential(nn.Linear(784,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,10))
def arr(x):return x.detach().cpu().numpy()
def state(m):return{k:arr(v).copy()for k,v in m.state_dict().items()}
def metrics(m,x,y):
 with torch.no_grad():z=m(torch.from_numpy(x))
 return{'cross_entropy':float(F.cross_entropy(z,torch.from_numpy(y))),'accuracy':float((z.argmax(1)==torch.from_numpy(y)).double().mean())},arr(z)
def features(m,x):
 h=torch.from_numpy(x);fs={'input':x.copy()}
 with torch.no_grad():
  for i,layer in enumerate(m):
   h=layer(h)
   if isinstance(layer,nn.ReLU):fs['hidden'+str((i+1)//2)]=arr(h).copy()
 return fs
def knn(ref,query,labels,truth):
 dist=(query*query).sum(1)[:,None]+(ref*ref).sum(1)[None,:]-2*query@ref.T
 inds=np.argsort(dist,axis=1,kind='stable')[:,:CFG['knn_k']]
 votes=np.stack([np.bincount(labels[i],minlength=10)for i in inds])
 pred=votes.argmax(1)
 return{'accuracy':float(np.mean(pred==truth)),'predictions':pred,'indices':inds}
def main():
 start=time.perf_counter();save('config.json',CFG)
 tx=read_idx('train-images-idx3-ubyte.gz').reshape(-1,784).astype(np.float64)/255
 ty=read_idx('train-labels-idx1-ubyte.gz').astype(np.int64)
 ex=read_idx('t10k-images-idx3-ubyte.gz').reshape(-1,784).astype(np.float64)/255
 ey=read_idx('t10k-labels-idx1-ubyte.gz').astype(np.int64)
 perm=np.random.default_rng(117).permutation(len(tx));train_ids=perm[:12000];dev_ids=perm[12000:14000];test_ids=np.random.default_rng(917).permutation(len(ex))[:2000]
 x,y=tx[train_ids],ty[train_ids];dvx,dvy=tx[dev_ids],ty[dev_ids];tsx,tsy=ex[test_ids],ey[test_ids]
 reference_ids=train_ids[:2000];query_ids=test_ids[:500]
 ref=x[:2000];query=tsx[:500];refy=y[:2000];qy=tsy[:500]
 model=create();initial=state(model);np.savez_compressed(OUT/'initial-weights.npz',**initial)
 before_ref=features(model,ref);before_query=features(model,query)
 plan=np.random.default_rng(2717).integers(0,len(x),(2000,128))
 opt=torch.optim.Adam(model.parameters(),lr=.001)
 xt=torch.from_numpy(x);yt=torch.from_numpy(y);best=float('inf');best_step=0;selected=None;history=[]
 for step in range(2001):
  if step%100==0:
   tr,_=metrics(model,x,y);dv,_=metrics(model,dvx,dvy);history.append({'step':step,'train':tr,'validation':dv})
   if dv['cross_entropy']<best:best=dv['cross_entropy'];best_step=step;selected=copy.deepcopy(model.state_dict())
  if step==2000:break
  ix=plan[step];opt.zero_grad(set_to_none=True);loss=F.cross_entropy(model(xt[ix]),yt[ix]);loss.backward();opt.step()
 np.savez_compressed(OUT/'last-weights.npz',**state(model));model.load_state_dict(selected);np.savez_compressed(OUT/'selected-weights.npz',**state(model))
 result={'config':CFG,'parameters':sum(p.numel()for p in model.parameters()),'best_step':best_step,'history':history,'metrics':{},'representations':[]}
 predictions={}
 for key,xx,yy in [('train',x,y),('validation',dvx,dvy),('test',tsx,tsy)]:
  result['metrics'][key],predictions[key]=metrics(model,xx,yy)
 after_ref=features(model,ref);after_query=features(model,query);fs={};pca={}
 for name in after_ref:
  r,q=after_ref[name],after_query[name];mean=r.mean(0);center=r-mean
  _,sv,vt=np.linalg.svd(center,full_matrices=False);basis=vt[:2].T
  # Make the stored axis signs deterministic for readable figures.
  for j in range(2):
   if basis[np.abs(basis[:,j]).argmax(),j]<0:basis[:,j]*=-1
  projected=(q-mean)@basis
  raw_knn=knn(r,q,refy,qy);before_knn=knn(before_ref[name],before_query[name],refy,qy)
  pca.update({name+'_mean':mean,name+'_basis':basis,name+'_singular_values':sv,name+'_query_xy':projected})
  fs.update({name+'_reference':r,name+'_query':q,name+'_initial_reference':before_ref[name],name+'_initial_query':before_query[name],name+'_knn_predictions':raw_knn['predictions'],name+'_knn_indices':raw_knn['indices'],name+'_initial_knn_predictions':before_knn['predictions'],name+'_initial_knn_indices':before_knn['indices']})
  result['representations'].append({'name':name,'dimensions':r.shape[1],'pca_two_component_variance_ratio':float((sv[:2]**2).sum()/(sv**2).sum()),'knn_accuracy':raw_knn['accuracy'],'initial_knn_accuracy':before_knn['accuracy']})
 np.savez_compressed(OUT/'inputs.npz',train_ids=train_ids,validation_ids=dev_ids,test_ids=test_ids,reference_ids=reference_ids,query_ids=query_ids,train_x=x,train_y=y,validation_x=dvx,validation_y=dvy,test_x=tsx,test_y=tsy,reference_y=refy,query_y=qy,batch_plan=plan)
 np.savez_compressed(OUT/'features.npz',**fs);np.savez_compressed(OUT/'pca.npz',**pca);np.savez_compressed(OUT/'predictions.npz',**predictions)
 result['executed_updates']=2000;result['elapsed_seconds']=time.perf_counter()-start;save('results.json',result)
 print(json.dumps({k:result[k]for k in['parameters','best_step','metrics','representations','executed_updates','elapsed_seconds']},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
