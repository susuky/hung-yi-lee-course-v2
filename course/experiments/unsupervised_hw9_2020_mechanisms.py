"""Small exact HW9 examples and one fixed-weight representation intervention."""
from pathlib import Path
import json, math
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from unsupervised_hw9_2020 import OUT, DATA, ROUTES, load_model, preprocess, save_json, clustering_accuracy, cluster_original_style

def conditional_probabilities(x, perplexity=2.0):
    distances=((x[:,None]-x[None,:])**2).sum(-1)
    n=len(x);conditional=np.zeros((n,n));betas=np.zeros(n)
    target=math.log(perplexity)
    for i in range(n):
        ids=np.arange(n)!=i;d=distances[i,ids];lo=0.;hi=np.inf;beta=1.
        for _ in range(100):
            e=np.exp(-d*beta);p=e/e.sum()
            entropy=-np.sum(p*np.log(p))
            if abs(entropy-target)<1e-12:break
            if entropy>target:
                lo=beta;beta=beta*2 if np.isinf(hi) else (beta+hi)/2
            else:
                hi=beta;beta=(beta+lo)/2
        conditional[i,ids]=p;betas[i]=beta
    return distances,conditional,betas

def tsne_loss_gradient(y,p):
    delta=y[:,None,:]-y[None,:,:]
    a=1/(1+(delta**2).sum(-1));np.fill_diagonal(a,0)
    q=a/a.sum()
    mask=p>0
    loss=float(np.sum(p[mask]*np.log(p[mask]/q[mask])))
    gradient=4*np.sum(((p-q)*a)[:,:,None]*delta,axis=1)
    return loss,gradient,q,a

def small_examples(out=OUT):
    folder=Path(out)/'mechanisms';folder.mkdir(parents=True,exist_ok=True)
    a={};s={}
    raw=np.array([0,127,128,255],np.uint8);a['pixels_raw']=raw;a['pixels_scaled']=raw.astype(float)/255*2-1
    # Equal image shapes; unequal batch sizes explain the three reductions.
    errors=np.array([.02,.04,.06,.08,.20,.40])
    batch_means=np.array([errors[:4].mean(),errors[4:].mean()])
    a.update(mse_per_image=errors,mse_batch_means=batch_means,mse_batch_sizes=np.array([4,2]))
    s['mse']={'sum_batch_means':float(batch_means.sum()),'mean_batch_means':float(batch_means.mean()),
              'all_image_mean':float(errors.mean()),'sample_weighted_mean':float(np.average(batch_means,weights=[4,2]))}
    truth=np.array([0,0,1,1,0,1]);pred=np.array([1,1,0,0,0,1])
    a.update(label_truth=truth,label_prediction=pred,label_flipped=1-pred)
    s['permutation']=clustering_accuracy(truth,pred)
    n=500;k=np.arange(n+1)
    mass=np.exp(np.array([math.lgamma(n+1)-math.lgamma(int(v)+1)-math.lgamma(n-int(v)+1)-n*math.log(2) for v in k]))
    s['aligned_random_500_expectation']=float(np.sum(np.maximum(k,n-k)/n*mass))
    # A transposed convolution scatters overlapping weighted patches.
    x=np.array([[1.,2.],[3.,4.]])
    kernel=np.array([[1.,-1.],[2.,0.]])
    pieces=np.zeros((4,3,3));idx=0
    for i in range(2):
        for j in range(2):pieces[idx,i:i+2,j:j+2]=x[i,j]*kernel;idx+=1
    scatter=pieces.sum(0)
    ref=torch.nn.functional.conv_transpose2d(torch.tensor(x)[None,None],torch.tensor(kernel)[None,None]).numpy()[0,0]
    a.update(convtranspose_input=x,convtranspose_kernel=kernel,convtranspose_contributions=pieces,
             convtranspose_output=scatter,convtranspose_torch=ref)
    s['convtranspose_max_abs']=float(np.max(np.abs(scatter-ref)))
    # Centered RBF kernel PCA and a new-point projection using the same train mean.
    xp=np.array([[-2.,0],[-1.,1],[0.,0],[1.,-1],[2.,0],[0.,2]])
    gamma=.5;dist=((xp[:,None]-xp[None,:])**2).sum(-1);gram=np.exp(-gamma*dist)
    h=np.eye(len(xp))-np.ones((len(xp),len(xp)))/len(xp);centered=h@gram@h
    values,vectors=np.linalg.eigh(centered);order=np.argsort(values)[::-1];values=values[order];vectors=vectors[:,order]
    # Fix only eigenvector signs for a readable saved example.
    for j in range(vectors.shape[1]):
        if vectors[np.argmax(abs(vectors[:,j])),j]<0:vectors[:,j]*=-1
    coords=vectors[:,:2]*np.sqrt(values[:2])
    new=np.array([[.5,.5],[-1.5,.2]]);newgram=np.exp(-gamma*((new[:,None]-xp[None,:])**2).sum(-1))
    newcenter=newgram-newgram.mean(1,keepdims=True)-gram.mean(0,keepdims=True)+gram.mean()
    newcoords=newcenter@vectors[:,:2]/np.sqrt(values[:2])
    a.update(kpca_input=xp,kpca_gamma=np.array(gamma),kpca_gram=gram,kpca_H=h,kpca_centered=centered,
             kpca_eigenvalues=values,kpca_eigenvectors=vectors,kpca_coordinates=coords,
             kpca_new_input=new,kpca_new_gram=newgram,kpca_new_centered=newcenter,kpca_new_coordinates=newcoords)
    s['kpca']={'centered_row_sum_max_abs':float(np.max(np.abs(centered.sum(1)))),
               'eigen_residual_max_abs':float(np.max(np.abs(centered@vectors-vectors*values)))}
    # Exact t-SNE P, Q, gradient and finite differences, without early exaggeration.
    tx=np.array([[0.,0.],[.2,0.],[2.,.2],[2.2,0.]])
    distances,conditional,betas=conditional_probabilities(tx,2.)
    p=(conditional+conditional.T)/(2*len(tx))
    y=np.array([[-.3,.1],[-.1,-.2],[.2,.15],[.4,-.1]])
    loss,gradient,q,affinity=tsne_loss_gradient(y,p)
    finite=np.zeros_like(y);eps=1e-6
    for index in np.ndindex(y.shape):
        plus=y.copy();minus=y.copy();plus[index]+=eps;minus[index]-=eps
        finite[index]=(tsne_loss_gradient(plus,p)[0]-tsne_loss_gradient(minus,p)[0])/(2*eps)
    history=[loss];trajectory=[y.copy()]
    for _ in range(40):
        l,g,_,_=tsne_loss_gradient(y,p);y=y-.5*g
        history.append(tsne_loss_gradient(y,p)[0]);trajectory.append(y.copy())
    a.update(tsne_input=tx,tsne_squared_distances=distances,tsne_conditional=conditional,tsne_betas=betas,
             tsne_p=p,tsne_initial_q=q,tsne_initial_affinity=affinity,tsne_gradient=gradient,
             tsne_finite_difference=finite,tsne_trajectory=np.stack(trajectory),tsne_loss=np.array(history))
    s['tsne']={'initial_loss':loss,'last_loss':history[-1],
               'gradient_fd_max_abs':float(np.max(abs(gradient-finite))),
               'gradient_sum_max_abs':float(np.max(abs(gradient.sum(0))))}
    # Sculley's cached mini-batch assignments and running means.
    points=np.array([[0.],[2.],[9.],[11.]])
    tape=np.array([[0,2],[1,3],[0,3]])
    centers=np.array([[0.],[10.]]);counts=np.zeros(2,dtype=int)
    centers_history=[centers.copy()];counts_history=[counts.copy()];assignments=[]
    for batch in tape:
        assignment=((points[batch,None,:]-centers[None,:,:])**2).sum(-1).argmin(1);assignments.append(assignment)
        for point,label in zip(points[batch],assignment):
            counts[label]+=1;eta=1/counts[label];centers[label]=(1-eta)*centers[label]+eta*point
        centers_history.append(centers.copy());counts_history.append(counts.copy())
    a.update(mbk_points=points,mbk_batches=tape,mbk_assignments=np.stack(assignments),
             mbk_centers=np.stack(centers_history),mbk_counts=np.stack(counts_history))
    s['minibatch_final_centers']=centers.ravel().tolist()
    np.savez_compressed(folder/'small.npz',**a);save_json(folder/'small.json',s)
    print('SMALL '+json.dumps(s),flush=True)
    return s

def rescale_representation(out=OUT):
    out=Path(out);folder=out/'mechanisms';folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    route='ta_lr1e4';result=json.loads((out/route/'result.json').read_text(encoding='utf-8'))
    original=load_model(out/route/'selected.npz',64)
    changed=load_model(out/route/'selected.npz',64)
    scales=np.geomspace(.25,4.,256).astype(np.float32)
    with torch.no_grad():
        c=torch.from_numpy(scales)
        changed.encoder[6].weight.mul_(c[:,None,None,None]);changed.encoder[6].bias.mul_(c)
        changed.decoder[0].weight.div_(c[:,None,None,None])
    images=torch.from_numpy(preprocess(np.load(DATA/'valX.npy')))
    z0s=[];z1s=[];err0=[];err1=[];max_reconstruction=0.
    with torch.no_grad():
        for start in range(0,len(images),64):
            x=images[start:start+64];z0,y0=original(x);z1,y1=changed(x)
            z0s.append(z0.flatten(1).numpy());z1s.append(z1.flatten(1).numpy())
            err0.extend((y0-x).double().square().flatten(1).mean(1).tolist())
            err1.extend((y1-x).double().square().flatten(1).mean(1).tolist())
            max_reconstruction=max(max_reconstruction,float((y0-y1).abs().max()))
        _,recon0=original(images[:6]);_,recon1=changed(images[:6])
    z0=np.concatenate(z0s);z1=np.concatenate(z1s)
    before,before_stats=cluster_original_style(z0,0);after,after_stats=cluster_original_style(z1,0)
    val_y=np.load(DATA/'valY.npy')
    distances0=((z0[:20,None,:].astype(float)-z0[None,:20,:])**2).sum(-1)
    distances1=((z1[:20,None,:].astype(float)-z1[None,:20,:])**2).sum(-1)
    arrays={'scales':scales,'latent_before':z0,'latent_after':z1,'mse_before':np.array(err0),
            'mse_after':np.array(err1),'reconstruction_before':recon0.numpy(),'reconstruction_after':recon1.numpy(),
            'squared_distances_before':distances0,'squared_distances_after':distances1}
    arrays.update({'before::'+k:v for k,v in before.items()});arrays.update({'after::'+k:v for k,v in after.items()})
    np.savez_compressed(folder/'rescaling.npz',**arrays)
    result={'route':route,'selected_epoch':result['selected_epoch'],'scale_range':[.25,4.],
            'transformation':'positive per-channel scaling of encoder last conv weights/bias; inverse scale on decoder first ConvTranspose input-channel weights',
            'max_reconstruction_abs':max_reconstruction,'mean_mse_before':float(np.mean(err0)),
            'mean_mse_after':float(np.mean(err1)),'before':clustering_accuracy(val_y,before['prediction']),
            'after':clustering_accuracy(val_y,after['prediction']),
            'pairwise_same_cluster_agreement':float(np.mean((before['prediction'][:,None]==before['prediction'][None,:])==
                                                          (after['prediction'][:,None]==after['prediction'][None,:]))),
            'neural_updates':0}
    save_json(folder/'rescaling.json',result);print('RESCALE '+json.dumps(result),flush=True)
    return result

if __name__=='__main__':
    small_examples()
    rescale_representation()
