"""HW1-2: train a smooth ten-parameter network and examine near-stationary points.
Run: python experiments/stationary_points2018.py --runs 100
All training uses NumPy float64; SciPy least_squares minimizes .5*||grad L||^2.
"""
from pathlib import Path
import argparse,json,time,os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from scipy.optimize import least_squares
WIDTH=3
def data():
 x=np.linspace(-1,1,41,dtype=np.float64)
 y=np.sin(np.pi*x)
 return x,y
def forward(theta,x):
 w,b,v,c=theta[:3],theta[3:6],theta[6:9],theta[9]
 return np.tanh(x[:,None]*w+b)@v+c
def derivatives(theta,x,y,need_hessian=True):
 w,b,v,c=theta[:3],theta[3:6],theta[6:9],theta[9]
 h=np.tanh(x[:,None]*w+b);s=1-h*h
 pred=h@v+c;r=pred-y;n=len(x)
 J=np.concatenate((s*v*x[:,None],s*v,h,np.ones((n,1))),axis=1)
 loss=float(np.mean(r*r));g=2/n*(J.T@r)
 if not need_hessian:return loss,g
 H=2/n*(J.T@J);t=-2*h*s
 for j in range(3):
  H[j,j]+=2/n*np.sum(r*v[j]*t[:,j]*x*x)
  val=2/n*np.sum(r*v[j]*t[:,j]*x);H[j,j+3]+=val;H[j+3,j]+=val
  H[j+3,j+3]+=2/n*np.sum(r*v[j]*t[:,j])
  val=2/n*np.sum(r*s[:,j]*x);H[j,j+6]+=val;H[j+6,j]+=val
  val=2/n*np.sum(r*s[:,j]);H[j+3,j+6]+=val;H[j+6,j+3]+=val
 return loss,g,H
def initialize(seed):
 rng=np.random.default_rng(seed)
 return np.r_[rng.normal(0,.4,3),rng.normal(0,.2,3),rng.normal(0,.4,3),0.]
def fit(seed,steps=700,refine_evals=4000):
 x,y=data();theta=initialize(seed);m=np.zeros(10);v=np.zeros(10)
 weights=[theta.copy()];gradients=[];losses=[];norms=[];snap_steps=[];Hs=[];Es=[]
 for step in range(steps+1):
  L,g=derivatives(theta,x,y,False);losses.append(L);norms.append(float(np.linalg.norm(g)))
  if step in [0,1,steps] or step%50==0:
   H=derivatives(theta,x,y,True)[2];snap_steps.append(step);Hs.append(H);Es.append(np.linalg.eigvalsh(H))
  if step==steps:break
  gradients.append(g.copy());m=.9*m+.1*g;v=.999*v+.001*g*g
  theta=theta-.03*(m/(1-.9**(step+1)))/(np.sqrt(v/(1-.999**(step+1)))+1e-8)
  weights.append(theta.copy())
 queries=[];query_g=[];query_L=[]
 def residual(t):
  L,g=derivatives(t,x,y,False);queries.append(t.copy());query_g.append(g.copy());query_L.append(L)
  return g
 def jac(t):return derivatives(t,x,y,True)[2]
 result=least_squares(residual,theta,jac=jac,method='trf',max_nfev=refine_evals,ftol=1e-12,xtol=1e-12,gtol=1e-12)
 final=result.x;L,g,H=derivatives(final,x,y);ev,Q=np.linalg.eigh(H)
 tol=1e-7*max(1.,float(np.max(np.abs(ev))))
 rec={'seed':seed,'adam_steps':steps,'adam_lr':.03,'betas':[.9,.999],'epsilon':1e-8,
      'initial_loss':losses[0],'adam_final_loss':losses[-1],'adam_final_grad_norm':norms[-1],
      'refined_loss':L,'refined_grad_norm':float(np.linalg.norm(g)),
      'near_stationary_1e-6':bool(np.linalg.norm(g)<=1e-6),
      'eigenvalues':ev.tolist(),'eigen_tolerance':tol,'positive':int((ev>tol).sum()),
      'negative':int((ev < -tol).sum()),'near_zero':int((np.abs(ev)<=tol).sum()),
      'positive_ratio_tolerant':float((ev>tol).mean()),'positive_ratio_raw':float((ev>0).mean()),
      'least_squares':{'method':'trf','objective':'.5 * squared gradient norm','max_nfev':refine_evals,
                       'nfev':int(result.nfev),'njev':int(result.njev),'status':int(result.status),
                       'success':bool(result.success),'message':str(result.message),'optimality':float(result.optimality)},
      'parameter_norm':float(np.linalg.norm(final))}
 arr={'x':x,'y':y,'theta_adam':np.array(weights),'gradient_adam':np.array(gradients),
      'loss_adam':np.array(losses),'gradient_norm_adam':np.array(norms),'hessian_snapshot_steps':np.array(snap_steps),
      'hessian_snapshots':np.array(Hs),'eigen_snapshots':np.array(Es),'theta_refine_queries':np.array(queries),
      'gradient_refine_queries':np.array(query_g),'loss_refine_queries':np.array(query_L),'theta_final':final,
      'prediction_final':forward(final,x),'gradient_final':g,'hessian_final':H,'eigenvalues_final':ev,'eigenvectors_final':Q}
 return rec,arr
def perturb(theta,x,y,directions,radii):
 out=[]
 for radius in radii:
  t=theta+radius*directions
  z=x[None,:,None]*t[:,None,:3]+t[:,None,3:6]
  pred=np.einsum('bnh,bh->bn',np.tanh(z),t[:,6:9])+t[:,9,None]
  out.append(np.mean((pred-y)**2,axis=1))
 return np.array(out)
def execute(runs,steps,refine_evals,out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);began=time.monotonic();records=[]
 x,y=data();rng=np.random.default_rng(20261115)
 dirs=rng.normal(size=(2048,10));dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
 dirs=np.r_[dirs,-dirs];radii=np.array([.001,.01,.05])
 probe_losses=[];endpoints=[]
 for seed in range(runs):
  rec,a=fit(seed,steps,refine_evals);pl=perturb(a['theta_final'],x,y,dirs,radii)
  rec['perturbation_radii']=radii.tolist();rec['perturbation_higher_loss_ratio']=(pl>rec['refined_loss']).mean(axis=1).tolist()
  rec['perturbation_equal_loss_count']=(pl==rec['refined_loss']).sum(axis=1).tolist()
  np.savez_compressed(out/f'run-{seed:03}.npz',**a)
  (out/f'run-{seed:03}.json').write_text(json.dumps(rec,indent=2)+'\n',encoding='utf-8')
  records.append(rec);probe_losses.append(pl);endpoints.append(a['theta_final'])
  if seed<8 or (seed+1)%10==0:print(json.dumps({'seed':seed,'loss':rec['refined_loss'],'grad':rec['refined_grad_norm'],'spectrum':[rec['positive'],rec['negative'],rec['near_zero']],'nfev':rec['least_squares']['nfev']}),flush=True)
 np.savez_compressed(out/'perturbations.npz',directions=dirs,radii=radii,losses=np.array(probe_losses),theta_final=np.array(endpoints))
 result={'model':{'architecture':[1,3,1],'activation':'tanh','parameter_order':['w0','w1','w2','b0','b1','b2','v0','v1','v2','c'],'parameters':10,'dtype':'float64'},
         'dataset':{'x':'41 equally spaced points in [-1,1]','target':'sin(pi*x)','loss':'mean squared error','full_batch':True},
         'runs':records,'total_adam_updates':runs*steps,'total_refine_function_evaluations':sum(r['least_squares']['nfev'] for r in records),
         'near_stationary_count':sum(r['near_stationary_1e-6'] for r in records),
         'negative_curvature_count':sum(r['negative']>0 for r in records),'elapsed_seconds':time.monotonic()-began,
         'perturbation':{'seed':20261115,'directions':4096,'sampling':'2048 isotropic Gaussian unit directions plus their negatives','radii':radii.tolist()}}
 (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
 print('COMPLETE',json.dumps({k:result[k] for k in ['total_adam_updates','total_refine_function_evaluations','near_stationary_count','negative_curvature_count','elapsed_seconds']}),flush=True)
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--runs',type=int,default=100);p.add_argument('--steps',type=int,default=700);p.add_argument('--refine',type=int,default=4000);p.add_argument('--out',default='experiments/output/stationary-points-2018');a=p.parse_args()
 execute(a.runs,a.steps,a.refine,a.out)
