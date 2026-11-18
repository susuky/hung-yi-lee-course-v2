from pathlib import Path
import json,os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import numpy as np
from threadpoolctl import threadpool_limits
threadpool_limits(1)
OUT=Path(__file__).resolve().parents[1]/'experiments/output/basis-machine-learning-2016/mechanisms'
OUT.mkdir(parents=True,exist_ok=True)
a={};r={}
X=np.array([[2,0,1],[2,4,1],[4,6,1],[8,6,1]],float);mu=X.mean(0)
D=np.array([[1,1,0],[1,-1,0]],float)/np.sqrt(2)
C=(X-mu)@D.T;R1=mu+C[:,:1]@D[:1];R2=mu+C@D
_,su,vtu=np.linalg.svd(X,full_matrices=False);R0=(X@vtu[:1].T)@vtu[:1]
a.update(pca_X=X,pca_mean=mu,pca_D=D,pca_C=C,pca_rank1=R1,pca_rank2=R2,pca_uncentered_rank1=R0,pca_singular2=np.array([40,8,0],float),pca_residual=X-R1)
r['pca']={'raw_rank':int(np.linalg.matrix_rank(X)),'centered_rank':int(np.linalg.matrix_rank(X-mu)),'rank1_sse':float(np.sum((X-R1)**2)),'rank1_mse':float(np.mean((X-R1)**2)),'rank2_sse':float(np.sum((X-R2)**2)),'uncentered_rank1_sse':float(np.sum((X-R0)**2)),'rank1_explained':40/48}
W=np.array([[1,1,0],[0,1,1]],float);t=np.linspace(0,1,101);family=np.stack((1-t,t,1-t),1)
pts=np.array([[x,y]for x in np.linspace(0,2,21)for y in np.linspace(0,2,21)])
removed_coeff=np.linalg.solve(W[:,:2],pts.T).T
a.update(cone_W=W,cone_null=np.array([-1,1,-1],float),cone_family_t=t,cone_family_coeff=family,cone_family_recon=family@W.T,cone_unique_coeff=np.array([0,0,1.]),cone_removed_target=np.array([0,1.]),cone_removed_solution=np.array([-1,1.]),cone_points=pts,cone_remaining_coeff=removed_coeff,cone_remaining_feasible=np.all(removed_coeff>=-1e-12,axis=1))
r['cone']={'rank':int(np.linalg.matrix_rank(W)),'unique_target':[0,1],'unique_nonnegative':[0,0,1],'nonunique_target':[1,1],'family':'(1-t,t,1-t),0<=t<=1','delete_column3':'full linear span stays R2; nonnegative image is 0<=y<=x'}
train=np.array([[-10,-1],[10,-1],[-10,1],[10,1]],float);query=np.array([[-9,-1],[9,-1],[-9,1],[9,1]],float);y=np.array([0,0,1,1])
d1=(query[:,:1]-train[:,0][None,:])**2;d2=np.sum((query[:,None,:]-train[None,:,:])**2,2);i1=d1.argmin(1);i2=d2.argmin(1)
a.update(class_train=train,class_query=query,class_labels=y,class_1d_distance=d1,class_2d_distance=d2,class_1d_prediction=y[i1],class_2d_prediction=y[i2])
r['classification']={'retained_variance':100/101,'correct_1d':int(np.sum(y[i1]==y)),'correct_2d':int(np.sum(y[i2]==y)),'n':4,'tie_rule':'lowest training index'}
# One squared-error NMF update, using the same row convention.
Xn=np.array([[1.,0.,1.],[0.,1.,1.],[1.,1.,2.],[2.,1.,3.]])
Cn=np.array([[.4,.7],[.6,.2],[.8,.5],[.3,.9]])
Dn=np.array([[.2,.7,.4],[.8,.3,.6]])
gC=2*(Cn@Dn-Xn)@Dn.T/Xn.size;gD=2*Cn.T@(Cn@Dn-Xn)/Xn.size
eps=1e-6;fdC=np.zeros_like(Cn);fdD=np.zeros_like(Dn)
f=lambda C,D:np.mean((Xn-C@D)**2)
for idx in np.ndindex(Cn.shape):
 cp=Cn.copy();cm=Cn.copy();cp[idx]+=eps;cm[idx]-=eps;fdC[idx]=(f(cp,Dn)-f(cm,Dn))/(2*eps)
for idx in np.ndindex(Dn.shape):
 dp=Dn.copy();dm=Dn.copy();dp[idx]+=eps;dm[idx]-=eps;fdD[idx]=(f(Cn,dp)-f(Cn,dm))/(2*eps)
numC=Xn@Dn.T;denC=Cn@(Dn@Dn.T);C1=Cn*numC/denC
numD=C1.T@Xn;denD=(C1.T@C1)@Dn;D1=Dn*numD/denD
norm=np.linalg.norm(D1,axis=1);D2=D1/norm[:,None];C2=C1*norm
a.update(mu_X=Xn,mu_C0=Cn,mu_D0=Dn,mu_num_C=numC,mu_den_C=denC,mu_C1=C1,mu_num_D=numD,mu_den_D=denD,mu_D1=D1,mu_norm=norm,mu_C2=C2,mu_D2=D2,mu_grad_C=gC,mu_grad_D=gD,mu_fd_C=fdC,mu_fd_D=fdD)
r['multiplicative']={'initial_mse':float(f(Cn,Dn)),'after_C_mse':float(f(C1,Dn)),'after_D_mse':float(f(C1,D1)),'after_normalization_mse':float(f(C2,D2)),'fd_coordinates':int(Cn.size+Dn.size),'max_fd_error':float(max(abs(fdC-gC).max(),abs(fdD-gD).max())),'max_normalization_recon_difference':float(abs(C1@D1-C2@D2).max())}
# Positive and negative coefficient cancellation, using exact pixel arrays.
component1=np.zeros((8,8));component2=np.zeros((8,8));component1[1:7,1:7]=1;component2[2:6,2:6]=1
ring=component1-component2
a.update(add_outer=component1,add_inner=component2,add_ring=ring,add_coeff=np.array([1,-1.]))
# A small explicit coefficient metric example.
B=np.array([[1.,1.],[0.,1.]]) # columns: e1 and (1,1)
c=np.array([[1.,0.],[0.,1.],[1.,1.]])
G=B.T@B;distcoef=np.sum((c[0]-c[1])**2);delta=c[0]-c[1]
a.update(metric_basis=B,metric_codes=c,metric_points=c@B.T,metric_gram=G,metric_delta=delta)
r['metric']={'coordinate_distance2':float(distcoef),'physical_distance2':float(delta@G@delta)}
np.savez_compressed(OUT/'examples.npz',**a)
r.update(arrays=len(a),values=sum(x.size for x in a.values()))
(OUT/'results.json').write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(r,ensure_ascii=False),flush=True)
