"""Measured geometry of the saved 105-parameter networks."""
import json,time,os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
BASE='20261114-twentyfirst-loss-surface2018';OUT=Path(os.environ.get('LOSS_GEOMETRY_OUTPUT','sources/experiments/'+BASE))
began=time.perf_counter()
def savej(name,d):(OUT/name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
d=np.load(OUT/'dataset.npz')
data={k:(torch.from_numpy(d[k+'_x']),torch.from_numpy(d[k+'_y'])) for k in ['train','validation','test']}
def unpack(t):return t[:16].reshape(8,2),t[16:24],t[24:88].reshape(8,8),t[88:96],t[96:104].reshape(1,8),t[104:]
def pack(parts):return torch.cat([v.flatten() for v in parts])
def forward(t,x):
 w1,b1,w2,b2,w3,b3=unpack(t)
 return (F.relu(F.relu(x@w1.T+b1)@w2.T+b2)@w3.T+b3).flatten()
def loss(t,split='train'):
 x,y=data[split];return F.binary_cross_entropy_with_logits(forward(t,x),y)
def losses(weights,split='train'):
 ts=torch.as_tensor(np.asarray(weights),dtype=torch.float64)
 with torch.no_grad():return torch.cat([torch.vmap(lambda th:loss(th,split))(part) for part in ts.split(64)]).numpy()
keys=[f'{o}-seed{s}' for s in [17,29,43,71] for o in ['sgd','adam']]
runs={key:dict(np.load(OUT/(key+'.npz'))) for key in keys}
summary=json.loads((OUT/'training-summary.json').read_text('utf-8'))
for row in summary['runs']:
 if row['run'] not in runs:runs[row['run']]=dict(np.load(OUT/(row['run']+'.npz')))
a=np.linspace(-.2,1.2,281)
curves={};curve_stats=[]
for key in keys:
 w=runs[key]['weights'];params=w[0]+a[:,None]*(w[-1]-w[0])
 v=losses(params);curves[key]=v
 curve_stats.append({'run':key,'initial_loss':float(loss(torch.from_numpy(w[0]))),'final_loss':float(loss(torch.from_numpy(w[-1]))),
     'largest_neighbor_increase_0_to_1':float(np.diff(v[(a>=0)&(a<=1)]).max())})
np.savez_compressed(OUT/'initial-final-profiles.npz',alpha=a,**curves)
pairs=[(f'sgd-seed{s}',f'adam-seed{s}') for s in [17,29,43,71]]+[('sgd-seed17','sgd-seed29'),('adam-seed17','adam-seed29')]
ap=np.linspace(0,1,201);pc={};pair_stats=[]
preds={k:forward(torch.from_numpy(runs[k]['weights'][-1]),data['test'][0]).detach().numpy() for k in keys}
for left,right in pairs:
 x=runs[left]['weights'][-1];y=runs[right]['weights'][-1]
 vals=losses(x+ap[:,None]*(y-x));name=left+'__'+right;pc[name]=vals
 pair_stats.append({'left':left,'right':right,'parameter_distance':float(np.linalg.norm(y-x)),
                    'prediction_disagreement_count':int(np.sum((preds[left]>=0)!=(preds[right]>=0))),
                    'test_count':2048,'max_logit_difference':float(np.max(np.abs(preds[left]-preds[right]))),
                    'endpoint_max_loss':float(max(vals[0],vals[-1])),'max_profile_loss':float(vals.max()),
                    'barrier_above_higher_endpoint':float(vals.max()-max(vals[0],vals[-1]))})
np.savez_compressed(OUT/'endpoint-profiles.npz',alpha=ap,**pc)
base=torch.from_numpy(runs['sgd-seed17']['weights'][-1]).clone()
parts=[p.clone() for p in unpack(base)];p1=torch.arange(7,-1,-1);p2=torch.tensor([3,4,5,6,7,0,1,2])
perm=pack([parts[0][p1],parts[1][p1],parts[2][p2][:,p1],parts[3][p2],parts[4][:,p2],parts[5]])
scaled_parts=[p.clone() for p in parts];scaled_parts[0]*=8;scaled_parts[1]*=8;scaled_parts[2]/=8
scaled=pack(scaled_parts)
same={}
base_logits=forward(base,data['test'][0]).detach().numpy()
for name,t in [('permuted',perm),('scaled8',scaled)]:
 z=forward(t,data['test'][0]).detach().numpy()
 vals=losses(base.numpy()+ap[:,None]*(t.numpy()-base.numpy()))
 same[name]={'parameter_distance':float(torch.linalg.vector_norm(t-base)),
             'max_logit_difference':float(np.max(np.abs(z-base_logits))),
             'prediction_disagreement_count':int(np.sum((z>=0)!=(base_logits>=0))),
             'max_profile_loss':float(vals.max()),'endpoint_losses':[float(vals[0]),float(vals[-1])],
             'barrier_above_higher_endpoint':float(vals.max()-max(vals[0],vals[-1]))}
 pc[name]=vals
np.savez_compressed(OUT/'symmetry-profiles.npz',alpha=ap,base=base.numpy(),permuted=perm.numpy(),scaled8=scaled.numpy(),permutation_curve=pc['permuted'],scale_curve=pc['scaled8'])
rng=np.random.default_rng(20261116)
raw=torch.from_numpy(rng.normal(size=105));rp=list(unpack(raw))
for i in [1,3,5]:rp[i]=torch.zeros_like(rp[i])
raw=pack(rp);raw/=torch.linalg.vector_norm(raw)
def normalized_direction(t):
 ws=unpack(t);ds=unpack(raw);out=[]
 for i,(w,v) in enumerate(zip(ws,ds)):
  if i in [1,3,5]:out.append(torch.zeros_like(w))
  else:out.append(v/torch.linalg.vector_norm(v,dim=1,keepdim=True)*torch.linalg.vector_norm(w,dim=1,keepdim=True))
 return pack(out)
nb=normalized_direction(base);ns=normalized_direction(scaled)
ar=np.linspace(-2,2,201);an=np.linspace(-.3,.3,201)
raw_b=losses(base.numpy()+ar[:,None]*raw.numpy());raw_s=losses(scaled.numpy()+ar[:,None]*raw.numpy())
norm_b=losses(base.numpy()+an[:,None]*nb.numpy());norm_s=losses(scaled.numpy()+an[:,None]*ns.numpy())
np.savez_compressed(OUT/'rescaling-directions.npz',raw_alpha=ar,normalized_alpha=an,raw_direction=raw.numpy(),
 base_normalized_direction=nb.numpy(),scaled_normalized_direction=ns.numpy(),
 raw_base=raw_b,raw_scaled=raw_s,normalized_base=norm_b,normalized_scaled=norm_s)
rescale={'scale_factor':8,'bias_perturbations':'all zero','normalization':'each weight row has direction norm equal to that row norm',
         'raw_profile_max_difference':float(np.max(np.abs(raw_b-raw_s))),
         'normalized_profile_max_difference':float(np.max(np.abs(norm_b-norm_s)))}
hs={};hs_rows=[];hs_eig={}
for key in keys:
 for step in [0,500,1000,2000]:
  pos=int(np.flatnonzero(runs[key]['steps']==step)[0]);th=torch.from_numpy(runs[key]['weights'][pos]).requires_grad_(True)
  h=torch.autograd.functional.hessian(lambda q:loss(q),th,vectorize=True).detach().numpy()
  ev=np.linalg.eigvalsh(h);g=torch.autograd.grad(loss(th),th)[0].detach().numpy();name=key+'-step'+str(step)
  hs[name]=h;hs_eig[name]=ev
  hs_rows.append({'run':key,'step':step,'loss':float(loss(th).detach()),'gradient_norm':float(np.linalg.norm(g)),
    'negative_count':int(np.sum(ev < -1e-7)),'near_zero_count':int(np.sum(np.abs(ev)<=1e-7)),
    'positive_count':int(np.sum(ev>1e-7)),'threshold':1e-7,'min_eigenvalue':float(ev[0]),
    'max_eigenvalue':float(ev[-1]),'symmetry_max_error':float(np.max(np.abs(h-h.T)))})
hscaled=torch.autograd.functional.hessian(lambda q:loss(q),scaled,vectorize=True).detach().numpy()
hbase=hs['sgd-seed17-step2000'];transform=np.ones(105);transform[:24]*=8;transform[24:88]/=8
predicted=hbase/transform[:,None]/transform[None,:]
rescale.update({'hessian_congruence_max_difference':float(np.max(np.abs(hscaled-predicted))),
 'base_hessian_max_eigenvalue':float(np.linalg.eigvalsh(hbase)[-1]),
 'scaled_hessian_max_eigenvalue':float(np.linalg.eigvalsh(hscaled)[-1])})
np.savez_compressed(OUT/'hessians.npz',**hs,scaled_sgd_seed17=hscaled)
np.savez_compressed(OUT/'hessian-eigenvalues.npz',**hs_eig,scaled_sgd_seed17=np.linalg.eigvalsh(hscaled))
savej('hessian-summary.json',hs_rows)
# Exact BCE Hessian split at the main SGD step 500.
th=torch.from_numpy(runs['sgd-seed17']['weights'][20]);x,y=data['train']
logit_fn=lambda q:forward(q,x)
jac=torch.func.jacrev(logit_fn)(th)
hlog=torch.func.jacfwd(torch.func.jacrev(logit_fn))(th)
p=torch.sigmoid(logit_fn(th))
ggn=torch.einsum('ni,n,nj->ij',jac,p*(1-p),jac)/len(y)
residual=torch.einsum('n,nij->ij',p-y,hlog)/len(y)
full=hs['sgd-seed17-step500'];decomp={'step':500,'run':'sgd-seed17',
 'reconstruction_max_error':float(np.max(np.abs(full-(ggn+residual).numpy()))),
 'ggn_min_eigenvalue':float(torch.linalg.eigvalsh(ggn)[0]),
 'residual_min_eigenvalue':float(torch.linalg.eigvalsh(residual)[0]),
 'full_min_eigenvalue':float(np.linalg.eigvalsh(full)[0])}
np.savez_compressed(OUT/'bce-hessian-decomposition.npz',jacobian=jac.numpy(),logit_hessians=hlog.numpy(),
 ggn=ggn.numpy(),residual=residual.numpy(),full=full,predicted_probability=p.numpy(),targets=y.numpy())
# One common PCA for all main trajectories.
stack=np.concatenate([runs[k]['weights'] for k in keys]);center=stack.mean(0)
u,s,vt=np.linalg.svd(stack-center,full_matrices=False);basis=vt[:2]
coords=(stack-center)@basis.T;reconstructed=center+coords@basis
resnorm=np.linalg.norm(stack-reconstructed,axis=1);actual=losses(stack);projected=losses(reconstructed)
np.savez_compressed(OUT/'common-pca.npz',center=center,basis=basis,coordinates=coords,
 singular_values=s,explained_variance_ratio=s*s/np.sum(s*s),projection_residual_norm=resnorm,
 actual_loss=actual,projected_plane_loss=projected,run_offsets=np.arange(9)*81)
pca={'fitted_runs':keys,'snapshots_per_run':81,'first_two_explained_variance_ratio':float(np.sum(s[:2]**2)/np.sum(s*s)),
 'mean_projection_residual_norm':float(resnorm.mean()),'max_loss_change_after_reconstruction':float(np.max(np.abs(actual-projected)))}
# The official HW1-2 also asks for an individual-layer PCA.
layer_stack=stack[:,:24]
layer_center=layer_stack.mean(0)
layer_u,layer_s,layer_vt=np.linalg.svd(layer_stack-layer_center,full_matrices=False)
layer_basis=layer_vt[:2]
np.savez_compressed(OUT/'first-layer-pca.npz',center=layer_center,basis=layer_basis,
 coordinates=(layer_stack-layer_center)@layer_basis.T,singular_values=layer_s,
 explained_variance_ratio=layer_s*layer_s/np.sum(layer_s*layer_s),run_offsets=np.arange(9)*81)
pca.update({'first_layer_parameter_count':24,'whole_model_parameter_count':105,
 'first_layer_first_two_explained_variance_ratio':float(np.sum(layer_s[:2]**2)/np.sum(layer_s**2))})
# Fixed orthonormal plane through shared seed-17 start and the two final points.
origin=runs['sgd-seed17']['weights'][0];d1=runs['sgd-seed17']['weights'][-1]-origin;e1=d1/np.linalg.norm(d1)
d2=runs['adam-seed17']['weights'][-1]-origin;v2=d2-np.dot(d2,e1)*e1;e2=v2/np.linalg.norm(v2)
b=np.stack([e1,e2]);path=np.concatenate([runs['sgd-seed17']['weights'],runs['adam-seed17']['weights']])
co=(path-origin)@b.T;lo=co.min(0);hi=co.max(0);margin=.15*(hi-lo)
ax=np.linspace(lo[0]-margin[0],hi[0]+margin[0],51);ay=np.linspace(lo[1]-margin[1],hi[1]+margin[1],51)
xx,yy=np.meshgrid(ax,ay);grid=origin+xx.flatten()[:,None]*e1+yy.flatten()[:,None]*e2
z=losses(grid).reshape(51,51);path_reconstructed=origin+co@b
np.savez_compressed(OUT/'fixed-endpoint-plane.npz',origin=origin,basis=b,x=ax,y=ay,loss=z,
 coordinates=co,actual_path_loss=losses(path),projected_path_loss=losses(path_reconstructed),
 residual_norm=np.linalg.norm(path-path_reconstructed,axis=1))
# Projection along the endpoint line plus the time-varying residual direction.
projection={}
for key in ['sgd-seed17','adam-seed17']:
 w=runs[key]['weights'];delta=w-w[0];unit=(w[-1]-w[0])/np.linalg.norm(w[-1]-w[0])
 along=delta@unit;res=delta-along[:,None]*unit;length=np.linalg.norm(res,axis=1)
 projection[key]={'along':along.tolist(),'residual_norm':length.tolist(),
  'residual_unit_vectors':np.divide(res,length[:,None],out=np.zeros_like(res),where=length[:,None]>1e-12).tolist()}
savej('projection-residual.json',projection)
# Eigenvalue sign examples are separate mathematical models.
rng=np.random.default_rng(20261117);goe={};goe_rows=[]
for n in [2,10]:
 m=rng.normal(size=(10000,n,n));m=(m+np.swapaxes(m,1,2))/np.sqrt(2*n)
 eig=np.linalg.eigvalsh(m);count=np.sum(eig<0,axis=1);goe['n'+str(n)]=count
 goe_rows.append({'dimension':n,'samples':10000,'all_positive_observed':int(np.sum(count==0)),
                 'all_negative_observed':int(np.sum(count==n)),'mixed_observed':int(np.sum((count>0)&(count<n))),
                 'independent_sign_all_positive_probability':float(2.**(-n))})
np.savez_compressed(OUT/'goe-sign-counts.npz',**goe)
delta=np.logspace(-5,-.3,200);xedge=-2+delta
cdf=.5+(xedge*np.sqrt(4-xedge*xedge)/4+np.arcsin(xedge/2))/np.pi
asymptote=2/(3*np.pi)*delta**1.5
np.savez_compressed(OUT/'semicircle-edge.npz',delta=delta,mass=cdf,edge_asymptote=asymptote)
all_summary={'initial_final_profiles':curve_stats,'endpoint_pairs':pair_stats,'symmetry_controls':same,
 'rescaling':rescale,'hessian_decomposition':decomp,'pca':pca,'goe':goe_rows,
 'hessian_checkpoint_count':32,'plane_grid_evaluations':2601,'elapsed_seconds':time.perf_counter()-began}
savej('geometry-summary.json',all_summary)
print(json.dumps(all_summary),flush=True)
