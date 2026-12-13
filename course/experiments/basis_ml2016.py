from pathlib import Path
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[name]='1'
import argparse,json,time,platform
import numpy as np
from threadpoolctl import threadpool_limits
threadpool_limits(1)
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/basis-machine-learning-2016'
def dump(path,obj): path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def area_matrix(old=28,new=16):
 e=np.arange(new+1,dtype=float)*old/new
 return np.maximum(0,np.minimum(np.arange(old)[None,:]+1,e[1:,None])-np.maximum(np.arange(old)[None,:],e[:-1,None]))/(old/new)
def make_data(out,seed=2016,ntrain=2000,ndev=500,ntest=1000):
 z=np.load(ROOT/'sources/data/keras-mnist-2017/mnist.npz')
 rng=np.random.default_rng(seed); inds={}
 for name,count,labels in [('train',ntrain,z['y_train']),('dev',ndev,z['y_train']),('test',ntest,z['y_test'])]: inds[name]=[]
 for label in range(10):
  p=rng.permutation(np.flatnonzero(z['y_train']==label))
  inds['train'].extend(p[:ntrain//10]);inds['dev'].extend(p[ntrain//10:(ntrain+ndev)//10])
  p=rng.permutation(np.flatnonzero(z['y_test']==label));inds['test'].extend(p[:ntest//10])
 a=area_matrix(); arrays={'area_weights':a}
 for split in ('train','dev','test'):
  idx=np.asarray(inds[split],dtype=np.int64);idx=idx[rng.permutation(len(idx))]
  raw=z['x_test' if split=='test' else 'x_train'][idx]; y=z['y_test' if split=='test' else 'y_train'][idx]
  small=np.einsum('ah,nhw,bw->nab',a,raw.astype(np.float64)/255.,a,optimize=True)
  arrays.update({split+'_indices':idx,split+'_raw28':raw,split+'_images16':small,split+'_x':small.reshape(len(idx),-1),split+'_y':y})
 np.savez_compressed(out/'data.npz',**arrays);return arrays
def metric(x,recon): return float(np.mean((x-recon)**2))
def nearest(train,query,labels):
 ns=[];ds=[]
 tn=np.sum(train*train,axis=1)
 for start in range(0,len(query),128):
  q=query[start:start+128]
  d=np.sum(q*q,axis=1)[:,None]+tn[None,:]-2*q@train.T
  ix=np.argmin(d,axis=1);ns.append(ix);ds.append(d[np.arange(len(q)),ix])
 ni=np.concatenate(ns);return ni,labels[ni],np.concatenate(ds)
def infer_codes(x,d,steps=200):
 c=np.ones((len(x),len(d)),dtype=np.float64)
 gram=d@d.T;num=x@d.T;hist=[metric(x,c@d)]
 for step in range(steps):
  c*=num/np.maximum(c@gram,1e-12)
  hist.append(metric(x,c@d))
 return c,np.asarray(hist)
def one_nmf(x,k,seed,steps,run):
 rng=np.random.default_rng(np.random.SeedSequence([seed,k]))
 c=rng.uniform(.1,1.,(len(x),k));d=rng.uniform(.1,1.,(k,x.shape[1]))
 norm=np.linalg.norm(d,axis=1);d/=norm[:,None];c*=norm[None,:]
 np.savez_compressed(run/'initial.npz',C=c,D=d)
 history=[metric(x,c@d)]; checkpoints=[0];cs=[c.copy()];dd=[d.copy()];audits={}
 for it in range(1,steps+1):
  if it<=3:audits[f'step{it}_C_before']=c.copy();audits[f'step{it}_D_before']=d.copy()
  num_c=x@d.T;den_c=c@(d@d.T);c*=num_c/np.maximum(den_c,1e-12)
  if it<=3:audits[f'step{it}_C_after_raw']=c.copy();audits[f'step{it}_num_C']=num_c;audits[f'step{it}_den_C']=den_c
  num_d=c.T@x;den_d=(c.T@c)@d;d*=num_d/np.maximum(den_d,1e-12)
  norm=np.linalg.norm(d,axis=1);norm=np.where(norm>0,norm,1.)
  d/=norm[:,None];c*=norm[None,:]
  if it<=3:
   audits.update({f'step{it}_num_D':num_d,f'step{it}_den_D':den_d,f'step{it}_row_norm':norm,f'step{it}_C_after':c.copy(),f'step{it}_D_after':d.copy()})
  history.append(metric(x,c@d))
  if it%25==0 or it==steps:checkpoints.append(it);cs.append(c.copy());dd.append(d.copy())
 np.savez_compressed(run/'trajectory.npz',steps=np.asarray(checkpoints),C=np.asarray(cs),D=np.asarray(dd),loss=np.asarray(history))
 np.savez_compressed(run/'first-three-updates.npz',**audits)
 np.savez_compressed(run/'final.npz',C=c,D=d)
 return c,d,np.asarray(history)
def run_main(out,seed=2016,ks=(8,16,32),seeds=(17,29,43),ntrain=2000,ndev=500,ntest=1000,steps=300):
 out.mkdir(parents=True,exist_ok=True)
 protocol={'dtype':'float64','threads':1,'numpy':np.__version__,'python':platform.python_version(),'platform':platform.platform(),'dataset':'Keras MNIST original 28x28 npz','dataset_url':'https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz','transform':'separable exact area average 28 to 16, divide uint8 by255; C-order flatten; no threshold','data_seed':seed,'counts':{'train':ntrain,'dev':ndev,'test':ntest},'split':'stratified disjoint train/dev from original train; stratified test from original test','ranks':list(ks),'nmf_seeds':list(seeds),'alternating_iterations':steps,'update_order':'C then D, normalize every D row to unit L2 and compensate C; denominator max(value,1e-12)','initialization':'default_rng(SeedSequence([seed,k])), uniform(.1,1), D row normalization with C compensation','new_image_codes':'fixed D, ones initialization, 200 multiplicative C updates','selection':'within each method maximize dev correct under coordinate Euclidean 1-NN; ties choose smaller k then smaller seed; test once after selection','tie_neighbour':'np.argmin lowest training index','pca':'training centering; one full SVD; signs anchored at maximal absolute loading','mse':'mean over images and all256 pixels; no reconstructed clipping','rescale':'predeclared geomspace(.25,4,k), D_new=s[:,None]*D, C_new=C/s; same chosen model','saved_update_scope':'first3 full alternating updates; all scalar train losses; initial and every25 iteration C/D checkpoints','notebook':seed!=2016}
 dump(out/'protocol.json',protocol)
 data=make_data(out,seed,ntrain,ndev,ntest)
 x=data['train_x'];v=data['dev_x'];yt=data['train_y'];yv=data['dev_y']
 start=time.monotonic();mean=x.mean(0);u,s,vt=np.linalg.svd(x-mean,full_matrices=False)
 anchors=np.argmax(abs(vt),axis=1);sign=np.where(vt[np.arange(len(vt)),anchors]<0,-1.,1.);vt*=sign[:,None];u*=sign[None,:]
 np.savez_compressed(out/'pca-full.npz',mean=mean,singular_values=s,U=u,Vt=vt,anchors=anchors)
 records=[];codes={}
 for k in ks:
  d=vt[:k];ct=(x-mean)@d.T;cv=(v-mean)@d.T
  ni,pred,dist=nearest(ct,cv,yt)
  rid=f'pca-k{k}';run=out/rid;run.mkdir(exist_ok=True)
  np.savez_compressed(run/'evaluation.npz',train_codes=ct,dev_codes=cv,D=d,mean=mean,dev_nearest=ni,dev_prediction=pred,dev_distance2=dist)
  rec={'id':rid,'method':'pca','k':k,'seed':None,'train_mse':metric(x,mean+ct@d),'dev_mse':metric(v,mean+cv@d),'dev_correct':int(np.sum(pred==yv)),'dev_n':len(yv),'explained_variance':float(np.sum(s[:k]**2)/np.sum(s**2))}
  records.append(rec);codes[rid]=(ct,cv,d,mean)
  dump(run/'result.json',rec)
 for k in ks:
  for modelseed in seeds:
   rid=f'nmf-k{k}-s{modelseed}';run=out/rid;run.mkdir(exist_ok=True)
   c,d,hist=one_nmf(x,k,modelseed,steps,run)
   ct,ht=infer_codes(x,d);cv,hv=infer_codes(v,d)
   ni,pred,dist=nearest(ct,cv,yt)
   ngi,pg,dg=nearest(ct@d,cv@d,yt)
   gram=d@d.T
   np.savez_compressed(run/'evaluation.npz',train_codes=ct,dev_codes=cv,D=d,gram=gram,train_inference_loss=ht,dev_inference_loss=hv,dev_nearest=ni,dev_prediction=pred,dev_distance2=dist,dev_gram_nearest=ngi,dev_gram_prediction=pg,dev_gram_distance2=dg)
   rec={'id':rid,'method':'nmf','k':k,'seed':modelseed,'steps':steps,'fitted_train_mse':float(hist[-1]),'train_mse':metric(x,ct@d),'dev_mse':metric(v,cv@d),'dev_correct':int(np.sum(pred==yv)),'dev_gram_correct':int(np.sum(pg==yv)),'dev_n':len(yv),'dictionary_rank':int(np.linalg.matrix_rank(d)),'max_loss_increase':float(np.max(np.diff(hist))),'inference_train_final_change':float(ht[-1]-ht[-2]),'inference_dev_final_change':float(hv[-1]-hv[-2])}
   records.append(rec);codes[rid]=(ct,cv,d,None)
   dump(run/'result.json',rec);print(json.dumps({'stage':'fit','result':rec,'seconds':round(time.monotonic()-start,2)}),flush=True)
 selection={}
 for method in ('pca','nmf'):
  best=sorted([r for r in records if r['method']==method],key=lambda r:(-r['dev_correct'],r['k'],r['seed'] or 0))[0]
  selection[method]={'id':best['id'],'k':best['k'],'seed':best['seed'],'dev_correct':best['dev_correct'],'rule':protocol['selection']}
 dump(out/'selection.json',selection)
 # First test predictions happen after the fixed dev selections have been written.
 test=data['test_x'];yz=data['test_y'];final={}
 ni,pred,dist=nearest(x,test,yt);final['raw_pixels']={'correct':int(np.sum(pred==yz)),'n':len(yz)}
 np.savez_compressed(out/'pixel-baseline.npz',test_nearest=ni,test_prediction=pred,test_distance2=dist)
 for method in ('pca','nmf'):
  rid=selection[method]['id'];ct,cv,d,m=codes[rid]
  if method=='pca': cz=(test-m)@d.T; hz=np.zeros(0);rz=m+cz@d
  else: cz,hz=infer_codes(test,d);rz=cz@d
  ni,pred,dist=nearest(ct,cz,yt);ngi,pg,dg=nearest(ct@d,cz@d,yt)
  final[method]={'id':rid,'correct':int(np.sum(pred==yz)),'gram_correct':int(np.sum(pg==yz)),'n':len(yz),'mse':metric(test,rz)}
  np.savez_compressed(out/(method+'-selected-test.npz'),codes=cz,reconstruction=rz,nearest=ni,prediction=pred,distance2=dist,gram_nearest=ngi,gram_prediction=pg,gram_distance2=dg,inference_loss=hz)
  if method=='nmf':
   scales=np.geomspace(.25,4,len(d));d2=d*scales[:,None];ct2=ct/scales;cz2=cz/scales
   si,sp,sd=nearest(ct2,cz2,yt);sgi,sgp,sgd=nearest(ct2@d2,cz2@d2,yt)
   pairs=np.stack([np.arange(min(20,len(test))),ni[:20]],axis=1)
   delta=cz[:20]-ct[ni[:20]];delta2=cz2[:20]-ct2[ni[:20]]
   gram=d@d.T;gram2=d2@d2.T
   np.savez_compressed(out/'rescaling.npz',scales=scales,D=d,D_scaled=d2,gram=gram,gram_scaled=gram2,train_codes=ct,test_codes=cz,train_codes_scaled=ct2,test_codes_scaled=cz2,old_nearest=ni,old_prediction=pred,scaled_nearest=si,scaled_prediction=sp,old_distance2=dist,scaled_distance2=sd,old_gram_nearest=ngi,old_gram_prediction=pg,scaled_gram_nearest=sgi,scaled_gram_prediction=sgp,old_gram_distance2=dg,scaled_gram_distance2=sgd,pair_indices=pairs,pair_delta=delta,pair_delta_scaled=delta2,pair_euclidean2=np.sum(delta**2,1),pair_scaled_euclidean2=np.sum(delta2**2,1),pair_gram2=np.einsum('ni,ij,nj->n',delta,gram,delta),pair_scaled_gram2=np.einsum('ni,ij,nj->n',delta2,gram2,delta2))
   final['rescaling']={'min_scale':float(scales[0]),'max_scale':float(scales[-1]),'max_reconstruction_difference':float(np.max(abs(cz@d-cz2@d2))),'coordinate_prediction_changes':int(np.sum(pred!=sp)),'coordinate_neighbour_changes':int(np.sum(ni!=si)),'scaled_correct':int(np.sum(sp==yz)),'gram_prediction_changes':int(np.sum(pg!=sgp)),'gram_neighbour_changes':int(np.sum(ngi!=sgi)),'max_gram_distance_difference':float(np.max(abs(dg-sgd)))}
 result={'complete':True,'models':records,'selection':selection,'test':final,'alternating_updates':len(ks)*len(seeds)*steps,'elapsed_seconds':round(time.monotonic()-start,3)}
 dump(out/'results.json',result);print(json.dumps({'stage':'complete',**result}),flush=True)
 return result
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--out',default=str(OUT));ap.add_argument('--notebook',action='store_true');a=ap.parse_args()
 if a.notebook:run_main(Path(a.out),seed=73,ks=(8,16),seeds=(73,),ntrain=600,ndev=200,ntest=300,steps=200)
 else:run_main(Path(a.out))
