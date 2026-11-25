"""2019 HW7 clustering companion. Labels are used only in evaluation."""
from pathlib import Path
import argparse,csv,json,random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
LAB=Path(__file__).resolve().parent

class Autoencoder(nn.Module):
 def __init__(self,latent_dim=128):
  super().__init__();self.latent_dim=latent_dim
  self.encoder=nn.Sequential(
   nn.Conv2d(3,16,4,2,1),nn.ReLU(),nn.Conv2d(16,32,4,2,1),nn.ReLU(),
   nn.Conv2d(32,64,4,2,1),nn.ReLU(),nn.Conv2d(64,128,4,2,1),nn.ReLU(),
   nn.Conv2d(128,128,2,2),nn.ReLU())
  self.to_latent=nn.Linear(128,latent_dim);self.from_latent=nn.Linear(latent_dim,128)
  self.decoder=nn.Sequential(
   nn.ConvTranspose2d(128,64,4,1),nn.ReLU(),
   nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(),
   nn.ConvTranspose2d(32,16,4,2,1),nn.ReLU(),
   nn.ConvTranspose2d(16,3,4,2,1),nn.Sigmoid())
 def encode(self,x):return self.to_latent(self.encoder(x).flatten(1))
 def forward(self,x):return self.decoder(self.from_latent(self.encode(x)).reshape(-1,128,1,1))

def load_images(folder):
 paths=sorted([p for p in Path(folder).iterdir() if p.suffix.lower() in ['.jpg','.png','.jpeg']],key=lambda p:(0,int(p.stem)) if p.stem.isdigit() else (1,p.name))
 images=np.stack([np.asarray(Image.open(p).convert('RGB').resize((32,32),Image.Resampling.BILINEAR)) for p in paths])
 return images,np.asarray([p.name for p in paths])

def tensor_images(images):
 return torch.from_numpy(np.asarray(images,dtype=np.float32).transpose(0,3,1,2)/255.)

def train(images,out,latent_dim=128,epochs=45,seed=19):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(2)
 x=tensor_images(images);order=np.random.default_rng(seed).permutation(len(x))
 nval=max(1,len(x)//10);valid_ids=order[:nval];train_ids=order[nval:]
 train_loader=DataLoader(TensorDataset(x[train_ids]),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed))
 valid_loader=DataLoader(TensorDataset(x[valid_ids]),batch_size=64)
 model=Autoencoder(latent_dim);optimizer=torch.optim.Adam(model.parameters(),lr=.001)
 best_loss=float('inf');history=[]
 for epoch in range(1,epochs+1):
  model.train();total=0
  for (batch,) in train_loader:
   optimizer.zero_grad();reconstruction=model(batch);loss=(reconstruction-batch).square().mean();loss.backward();optimizer.step();total+=float(loss.detach())*len(batch)
  model.eval();val=0
  with torch.no_grad():
   for (batch,) in valid_loader:val+=float((model(batch)-batch).square().mean())*len(batch)
  row={'epoch':epoch,'train_mse':total/len(train_ids),'validation_mse':val/len(valid_ids)};history.append(row)
  if row['validation_mse']<best_loss:
   best_loss=row['validation_mse']
   with (out/'autoencoder.pt').open('wb') as checkpoint_file:
    torch.save({'state_dict':model.state_dict(),'latent_dim':latent_dim,'epoch':epoch,'validation_mse':best_loss,'seed':seed},checkpoint_file)
  if epoch==1 or epoch%5==0:print('AE',latent_dim,row,flush=True)
 cp=torch.load(out/'autoencoder.pt',map_location='cpu',weights_only=False);model.load_state_dict(cp['state_dict']);model.eval()
 codes=[];recon=[]
 with torch.no_grad():
  for start in range(0,len(x),128):
   batch=x[start:start+128];codes.append(model.encode(batch).numpy());recon.append(model(batch).numpy())
 codes=np.concatenate(codes);recon=np.concatenate(recon)
 cluster=KMeans(n_clusters=2,n_init=20,max_iter=300,random_state=seed).fit(codes)
 np.savez_compressed(out/'cluster-model.npz',centers=cluster.cluster_centers_)
 np.savez_compressed(out/'encoded-data.npz',codes=codes,cluster=cluster.labels_,train_indices=train_ids,validation_indices=valid_ids,reconstructions=recon[:32])
 metrics={'latent_dim':latent_dim,'epochs':epochs,'seed':seed,'training_images':len(train_ids),'validation_images':len(valid_ids),'best_epoch':cp['epoch'],'best_validation_mse':cp['validation_mse'],'full_reconstruction_mse':float(np.mean((recon-x.numpy())**2)),'history':history,'cluster_sizes':np.bincount(cluster.labels_,minlength=2).tolist(),'clustering_fit':'KMeans on all images: unlabeled train and validation codes','image_scale':'RGB /255, NCHW','labels_used_in_training':False}
 (out/'training.json').write_text(json.dumps(metrics,indent=2)+'\n',encoding='utf-8')
 fig,ax=plt.subplots(figsize=(7,4));ax.plot([r['epoch'] for r in history],[r['train_mse'] for r in history],label='training');ax.plot([r['epoch'] for r in history],[r['validation_mse'] for r in history],label='validation');ax.set_xlabel('epoch');ax.set_ylabel('pixel MSE, 0-1 scale');ax.set_title('AE latent '+str(latent_dim));ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/'loss.png',dpi=150);plt.close(fig)
 fig,axs=plt.subplots(8,8,figsize=(12,12))
 for j in range(32):
  r=j//4;c=(j%4)*2;axs[r,c].imshow(images[j]);axs[r,c].set_title('input '+str(j),fontsize=8);axs[r,c+1].imshow(recon[j].transpose(1,2,0));axs[r,c+1].set_title('reconstructed',fontsize=8)
 for ax in axs.flat:ax.axis('off')
 fig.tight_layout();fig.savefig(out/'reconstruction-32.jpg',dpi=150);plt.close(fig)
 return metrics,codes,cluster.labels_

def aligned_evaluation(truth,clusters,pairs):
 truth=np.asarray(truth,dtype=int);clusters=np.asarray(clusters,dtype=int)
 correct0=int(np.sum(truth==clusters));correct1=len(truth)-correct0;flip=correct1>correct0
 aligned=1-clusters if flip else clusters
 matrix=np.zeros((2,2),dtype=int)
 for t,p in zip(truth,aligned):matrix[t,p]+=1
 a,b=pairs[:,0],pairs[:,1];actual=(truth[a]==truth[b]);pred=(clusters[a]==clusters[b])
 return {'mapping':'cluster index flipped for evaluation' if flip else 'identity for evaluation','image_accuracy':max(correct0,correct1)/len(truth),'confusion':matrix.tolist(),'pair_accuracy':float(np.mean(actual==pred)),'pairs':len(pairs),'true_same_pairs':int(actual.sum()),'predicted_same_pairs':int(pred.sum())}

def write_pairs(ids,clusters,pairs,out):
 out=Path(out)
 with (out/'reference-test-case.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.writer(f);w.writerow(['id','image1_name','image2_name'])
  for k,(a,b) in enumerate(pairs,1):w.writerow([k,str(ids[a]),str(ids[b])])
 with (out/'reference-prediction.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.writer(f);w.writerow(['id','label'])
  for k,(a,b) in enumerate(pairs,1):w.writerow([k,int(clusters[a]==clusters[b])])

def reference(data_path=LAB/'reference-images.npz',out=LAB/'results/clustering',epochs=45):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 data=np.load(data_path);images=data['images'];truth=data['source_labels'];ids=data['image_ids']
 rng=np.random.default_rng(2026);pairs=rng.integers(0,len(images),size=(5000,2))
 # Labels are only passed to evaluation after models and clusters have been fitted.
 rows=[];representations={}
 raw=images.reshape(len(images),-1).astype(np.float32)/255.
 pca=PCA(n_components=32,svd_solver='randomized',random_state=19);pca_codes=pca.fit_transform(raw)
 km=KMeans(n_clusters=2,n_init=20,random_state=19).fit(pca_codes)
 rows.append({'name':'PCA32 + KMeans','latent_dim':32,'retained_variance':float(pca.explained_variance_ratio_.sum()),**aligned_evaluation(truth,km.labels_,pairs)})
 representations['PCA32']=(pca_codes,km.labels_)
 np.savez_compressed(out/'pca32-cluster.npz',mean=pca.mean_,components=pca.components_,centers=km.cluster_centers_,cluster=km.labels_,codes=pca_codes)
 for size in [16,128]:
  metrics,codes,clusters=train(images,out/f'ae{size}',size,epochs)
  evaluation=aligned_evaluation(truth,clusters,pairs)
  rows.append({'name':f'AE{size} + KMeans',**metrics,**evaluation});representations['AE'+str(size)]=(codes,clusters)
  write_pairs(ids,clusters,pairs,out/f'ae{size}')
  if size==128:
   transform=PCA(n_components=16,whiten=True,svd_solver='full')
   whitened=transform.fit_transform(codes)
   white_km=KMeans(n_clusters=2,n_init=20,random_state=19).fit(whitened)
   rows.append({'name':'AE128 + PCA16 whitening + KMeans',**metrics,'post_pca_components':16,'post_pca_whiten':True,**aligned_evaluation(truth,white_km.labels_,pairs)})
   representations['AE128 + PCA16 white']=(whitened,white_km.labels_)
   np.savez_compressed(out/'ae128/whitened-cluster-model.npz',mean=transform.mean_,components=transform.components_,variance=transform.explained_variance_,centers=white_km.cluster_centers_,codes=whitened,cluster=white_km.labels_)
 fig,axs=plt.subplots(2,len(representations),figsize=(4.3*len(representations),8))
 for col,(name,(codes,clusters)) in enumerate(representations.items()):
  coordinates=PCA(n_components=2,random_state=19).fit_transform(codes)
  for label,color in [(0,'#2c7bb6'),(1,'#d7191c')]:
   m=truth==label;axs[0,col].scatter(coordinates[m,0],coordinates[m,1],s=9,alpha=.65,c=color,label=['Aberdeen','CIFAR-10'][label])
   m=clusters==label;axs[1,col].scatter(coordinates[m,0],coordinates[m,1],s=9,alpha=.65,c=color,label='cluster '+str(label))
  for ax in axs[:,col]:ax.set_xlabel('PC1 of representation');ax.set_ylabel('PC2 of representation');ax.legend(fontsize=8);ax.grid(alpha=.15)
  axs[0,col].set_title(name+'\nsource labels (evaluation only)');axs[1,col].set_title(name+'\nlearned clusters')
 fig.tight_layout();fig.savefig(out/'representations-2d.png',dpi=150);plt.close(fig)
 result={'dataset':str(data_path.name),'n_images':len(images),'source_counts':np.bincount(truth).tolist(),'image_shape':list(images.shape[1:]),'seed':19,'pair_seed':2026,'pairs':5000,'reference_scope':'415 original 2019 Aberdeen faces resized to RGB32 plus first 415 images of official CIFAR-10 data_batch_1; this is a documented practice dataset','experiments':rows}
 (out/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({'n':len(images),'experiments':[{k:r[k] for k in ['name','image_accuracy','pair_accuracy']} for r in rows]},ensure_ascii=False),flush=True)
 return result

def predict_pairs(images_dir,pair_csv,output_csv,model_path,cluster_path):
 images,names=load_images(images_dir);x=tensor_images(images)
 cp=torch.load(model_path,map_location='cpu',weights_only=False);model=Autoencoder(cp['latent_dim']);model.load_state_dict(cp['state_dict']);model.eval();torch.set_num_threads(2)
 cluster_state=np.load(cluster_path);centers=cluster_state['centers'];chunks=[]
 with torch.no_grad():
  for start in range(0,len(x),128):chunks.append(model.encode(x[start:start+128]).numpy())
 codes=np.concatenate(chunks)
 if 'components' in cluster_state:codes=(codes-cluster_state['mean'])@cluster_state['components'].T/np.sqrt(cluster_state['variance'])
 clusters=((codes[:,None]-centers[None])**2).sum(2).argmin(1)
 lookup={name:int(c) for name,c in zip(names,clusters)}
 # Original test CSV often uses integer image names without an extension.
 for name,c in zip(names,clusters):
  stem=Path(name).stem;lookup.setdefault(stem,int(c))
  if stem.isdigit():lookup.setdefault(str(int(stem)),int(c))
 count=0
 Path(output_csv).parent.mkdir(parents=True,exist_ok=True)
 with Path(pair_csv).open(encoding='utf-8-sig',newline='') as f,Path(output_csv).open('w',encoding='utf-8',newline='') as g:
  reader=csv.DictReader(f);writer=csv.writer(g);writer.writerow(['id','label'])
  for row in reader:
   writer.writerow([row['id'],int(lookup[row['image1_name']]==lookup[row['image2_name']])]);count+=1
 print(json.dumps({'pairs':count,'output':str(output_csv)}),flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
 a=sub.add_parser('reference');a.add_argument('--data',type=Path,default=LAB/'reference-images.npz');a.add_argument('--out',type=Path,default=LAB/'results/clustering');a.add_argument('--epochs',type=int,default=45)
 a=sub.add_parser('train');a.add_argument('--images',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--latent',type=int,default=128);a.add_argument('--epochs',type=int,default=45)
 a=sub.add_parser('predict');a.add_argument('--images',type=Path,required=True);a.add_argument('--pairs',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--model',type=Path,required=True);a.add_argument('--cluster',type=Path,required=True)
 args=parser.parse_args()
 if args.command=='reference':reference(args.data,args.out,args.epochs)
 elif args.command=='train':images,_=load_images(args.images);train(images,args.out,args.latent,args.epochs)
 else:predict_pairs(args.images,args.pairs,args.out,args.model,args.cluster)
