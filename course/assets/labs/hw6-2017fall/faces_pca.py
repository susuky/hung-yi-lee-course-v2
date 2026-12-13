"""Original HW6 face data: exact dual-Gram PCA, full RGB resolution."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="4"
os.environ["OMP_NUM_THREADS"]="4"
from pathlib import Path
import json,time
import numpy as np
from skimage import io
from threadpoolctl import threadpool_limits
threadpool_limits(4)
DATA=Path('sources/data/ml2017-fall-hw6/faces/Aberdeen')
OUT=Path('assets/labs/hw6-2017fall/faces');OUT.mkdir(parents=True,exist_ok=True)
t=time.perf_counter()
files=sorted(DATA.glob('*.jpg'),key=lambda p:int(p.stem))
images=[io.imread(p) for p in files]
shape=images[0].shape
X=np.stack([im.reshape(-1) for im in images]).astype(np.float64)
del images
mean=X.mean(axis=0);X-=mean
print('centered',X.shape,'seconds',time.perf_counter()-t,flush=True)
G=X@X.T
u,lam,_=np.linalg.svd(G,full_matrices=False)
total=float(np.sum(X*X))
k=4
components=(u[:,:k].T@X)/np.sqrt(lam[:k,None])
for j in range(k):
 if components[j,np.argmax(np.abs(components[j]))]<0:components[j]*=-1
scores=X@components.T
ids=[0,100,200,414]
raw=mean+scores[ids]@components
evr=lam/total
raw_all_mse={str(n):float((total-lam[:n].sum())/X.size) for n in [0,1,2,4,8,16,32,64,100,200,414]}
all_mse={k:max(0.0,v) for k,v in raw_all_mse.items()}
samples={}
for n in [0,1,2,4,16,100]:
 rec=np.broadcast_to(mean,(4,len(mean))).copy() if n==0 else mean+(u[ids,:n]@u[:,:n].T)@X
 samples[str(n)]={'mse_per_image':np.mean((rec-(X[ids]+mean))**2,axis=1).tolist(),'pixel_range':[float(rec.min()),float(rec.max())]}
 np.save(OUT/f'recon-k{n}.npy',rec.reshape(4,*shape).astype(np.float32))
np.savez_compressed(OUT/'pca.npz',mean=mean.astype(np.float32),components=components.astype(np.float32),scores=scores,squared_singular_values=lam,gram=G,selected_ids=np.array(ids),selected_original=(X[ids]+mean).reshape(4,*shape).astype(np.uint8))
orth=components@components.T
config={'source':'official linked Aberdeen.tar.gz','n':len(files),'shape':shape,'dtype':'float64','method':'SVD of centered X X.T; v_i=u_i.T X/sqrt(lambda_i)','threads':4,'k':4,'selected_ids':ids,'eigenface_sign':'largest-absolute component positive','raw_units':'0..255','display_eigenfaces':'per-component min-max; kept separate from numeric components','reconstruction_display':'clip rounded raw reconstruction to [0,255]'}
result={'config':config,'seconds':time.perf_counter()-t,'mean_first6':mean[:6].tolist(),'eigenvalues_covariance_first10':(lam[:10]/(len(files)-1)).tolist(),'explained_variance_ratio_first10':evr[:10].tolist(),'first4_percent_1decimal':[round(float(x*100),1) for x in evr[:4]],'first4_cumulative':float(evr[:4].sum()),'singular_value_share_first4':(np.sqrt(lam[:4])/np.sqrt(np.maximum(lam,0)).sum()).tolist(),'orthogonality_max_error':float(np.max(np.abs(orth-np.eye(4)))),'total_centered_squares':total,'all_image_mse_by_k':all_mse,'raw_mse_from_spectral_subtraction':raw_all_mse,'selected_scores':scores[ids].tolist(),'selected':samples,'raw_recon4_range':[float(raw.min()),float(raw.max())],'original_files':[p.name for p in files]}
(OUT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k not in ['original_files','selected']},ensure_ascii=False),flush=True)
