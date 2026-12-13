"""PCA command matching HW6's image-folder/target-name interface."""
import os,sys
os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['OMP_NUM_THREADS']='4'
import numpy as np
from skimage import io
folder,target=sys.argv[1:3]
names=sorted([x for x in os.listdir(folder) if x.lower().endswith('.jpg')],key=lambda s:int(os.path.splitext(s)[0]))
imgs=[io.imread(os.path.join(folder,n)) for n in names]
shape=imgs[0].shape
x=np.stack([a.reshape(-1) for a in imgs]).astype(np.float64)
mean=x.mean(axis=0);x-=mean
u,rho,_=np.linalg.svd(x@x.T,full_matrices=False)
components=(u[:,:4].T@x)/np.sqrt(rho[:4,None])
target_x=io.imread(os.path.join(folder,target)).reshape(-1).astype(np.float64)
rec=mean+((target_x-mean)@components.T)@components
shown=np.clip(np.rint(rec),0,255).astype(np.uint8).reshape(shape)
dest=os.path.join(os.path.dirname(os.path.abspath(__file__)),'reconstruction.jpg')
io.imsave(dest,shown,check_contrast=False)
print(dest)
