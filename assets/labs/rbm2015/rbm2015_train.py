"""Small real-MNIST RBM comparison for the 2015 lecture.
Pure explicit Torch matrix operations; binary RBM updates use one Gibbs sweep.
Training uses 500 selected labels. All classification choices use validation CE.
"""
from pathlib import Path
import argparse, gzip, json, math, time, copy
import numpy as np
import torch

DEFAULT=dict(seed=20261122,fit_per_class=300,validation_per_class=100,label_per_class=50,
             hidden=64,batch_size=100,rbm_epochs=10,rbm_lr=.05,rbm_lr_final=.005,
             rbm_weight_decay=.0001,classifier_epochs=60,classifier_batch=50,
             classifier_lr=.05,classifier_momentum=.9,classifier_weight_decay=.0001,
             threads=4)
def write_json(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def clone_model(m): return {k:v.detach().clone() for k,v in m.items()}
def npstate(m): return {k:v.detach().cpu().numpy() for k,v in m.items()}
def tensor(x): return torch.from_numpy(np.asarray(x,dtype=np.float32))
def idx(path):
    with gzip.open(path,'rb') as f:
        head=f.read(4);nd=head[-1];shape=tuple(int.from_bytes(f.read(4),'big') for _ in range(nd))
        return np.frombuffer(f.read(),dtype=np.uint8).reshape(shape).copy()
def prepare(source,cfg,out):
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    images=idx(source/'train-images-idx3-ubyte.gz').reshape(-1,784)
    labels=idx(source/'train-labels-idx1-ubyte.gz')
    test=idx(source/'t10k-images-idx3-ubyte.gz').reshape(-1,784)
    testy=idx(source/'t10k-labels-idx1-ubyte.gz')
    rng=np.random.default_rng(cfg['seed']);fit=[];valid=[];label_original=[]
    for y in range(10):
        ids=rng.permutation(np.flatnonzero(labels==y))
        f=ids[:cfg['fit_per_class']];v=ids[cfg['fit_per_class']:cfg['fit_per_class']+cfg['validation_per_class']]
        fit.extend(f.tolist());valid.extend(v.tolist());label_original.extend(f[:cfg['label_per_class']].tolist())
    fit=np.array(fit,dtype=np.int64);valid=np.array(valid,dtype=np.int64)
    # Shuffle once for the stored order; label indices refer to that exact order.
    fit=rng.permutation(fit);valid=rng.permutation(valid)
    labelset=set(label_original);label_index=np.array([i for i,n in enumerate(fit) if int(n) in labelset])
    gray=images[fit].astype(np.float32)/255
    binrng=np.random.default_rng(cfg['seed']+1)
    binary=(binrng.random(gray.shape)<gray).astype(np.uint8)
    vgray=images[valid].astype(np.float32)/255
    vbinary=(binrng.random(vgray.shape)<vgray).astype(np.uint8)
    bits=binrng.integers(0,784,len(valid),dtype=np.int64)
    data=dict(fit_images=images[fit],fit_labels=labels[fit],fit_original_ids=fit,
              fit_binary=binary,labeled_fit_indices=label_index,labeled_original_ids=fit[label_index],
              validation_images=images[valid],validation_labels=labels[valid],validation_binary=vbinary,
              validation_original_ids=valid,validation_pl_bits=bits,
              test_images=test,test_labels=testy,test_original_ids=np.arange(len(test),dtype=np.int64))
    np.savez_compressed(out/'data.npz',**data)
    epochs=cfg['rbm_epochs'];batch=cfg['batch_size']
    orders=np.array([rng.permutation(len(fit)) for _ in range(epochs)])
    steps=epochs*math.ceil(len(fit)/batch);seeds=rng.integers(0,2**31-1,steps,dtype=np.int64)
    corders=np.array([rng.permutation(len(label_index)) for _ in range(cfg['classifier_epochs'])])
    np.savez_compressed(out/'batch-orders.npz',rbm=orders,rbm_seeds=seeds,classifier=corders)
    summary=dict(source='Original standard MNIST IDX files already cached in sources/data/mnist',
         original_train_count=len(images),original_test_count=len(test),fit_count=len(fit),
         validation_count=len(valid),labeled_count=len(label_index),unlabeled_training_count=len(fit)-len(label_index),
         class_counts_fit=np.bincount(labels[fit],minlength=10).tolist(),
         class_counts_validation=np.bincount(labels[valid],minlength=10).tolist(),
         class_counts_labeled=np.bincount(labels[fit[label_index]],minlength=10).tolist(),
         normalization='uint8 /255; fixed Bernoulli samples for RBM training only',
         label_use='Only labeled_fit_indices enter classifier training; no labels enter RBM',
         selection=f"Minimum validation mean cross-entropy; fixed {cfg['rbm_epochs']}-epoch RBM representations",
         input_source_files=[str(source/f) for f in ['train-images-idx3-ubyte.gz','train-labels-idx1-ubyte.gz','t10k-images-idx3-ubyte.gz','t10k-labels-idx1-ubyte.gz']])
    write_json(out/'data-summary.json',summary)
    return data,orders,seeds,corders

def rbm_logmass(v,m):
    return v@m['c']+torch.nn.functional.softplus(v@m['W'].T+m['b']).sum(1)
def rbm_monitor(m,gray,binary,bits):
    with torch.no_grad():
        h=torch.sigmoid(gray@m['W'].T+m['b'])
        logits=h@m['W']+m['c'];recon=torch.sigmoid(logits)
        bce=(torch.nn.functional.softplus(logits)-gray*logits).sum(1)
        mse=((recon-gray)**2).mean(1)
        flipped=binary.clone();flipped[torch.arange(len(binary)),bits]=1-flipped[torch.arange(len(binary)),bits]
        logcond=torch.nn.functional.logsigmoid(rbm_logmass(binary,m)-rbm_logmass(flipped,m))
    return dict(reconstruction_bce_per_image=float(bce.mean()),reconstruction_mse_per_pixel=float(mse.mean()),
                one_bit_pseudologlikelihood_estimate=float(784*logcond.mean()),
                active_hidden_mean=float(h.mean()))
def rbm_train(method,initial,data,orders,seeds,cfg,out):
    out.mkdir(parents=True,exist_ok=True);write_json(out/'config.json',{**cfg,'method':method})
    m=clone_model(initial);torch.save(m,out/'initial.pt')
    binary=tensor(data['fit_binary']);gray=tensor(data['validation_images']/255)
    vb=tensor(data['validation_binary']);bits=torch.from_numpy(data['validation_pl_bits'])
    total=len(seeds);B=cfg['batch_size'];step=0;t0=time.perf_counter()
    chain=binary[orders[0][:B]].clone()
    history=[dict(epoch=0,updates=0,**rbm_monitor(m,gray,vb,bits))]
    traces=[];all_visible=[];all_hidden=[]
    for epoch,order in enumerate(orders):
        for start in range(0,len(order),B):
            indices=order[start:start+B];v0=binary[indices];n=len(v0)
            before=clone_model(m);ph0=torch.sigmoid(v0@m['W'].T+m['b'])
            chain_start=(v0 if method=='CD1' else chain[:n]).clone()
            rng=np.random.default_rng(int(seeds[step]))
            uh=tensor(rng.random((n,cfg['hidden'])).astype(np.float32))
            uv=tensor(rng.random((n,784)).astype(np.float32))
            hp=torch.sigmoid(chain_start@m['W'].T+m['b']);h=(uh<hp).float()
            vp=torch.sigmoid(h@m['W']+m['c']);v1=(uv<vp).float()
            ph1=torch.sigmoid(v1@m['W'].T+m['b'])
            pos=dict(W=ph0.T@v0/n,b=ph0.mean(0),c=v0.mean(0))
            neg=dict(W=ph1.T@v1/n,b=ph1.mean(0),c=v1.mean(0))
            g={k:pos[k]-neg[k] for k in m}
            applied={k:g[k]-(cfg['rbm_weight_decay']*m[k] if k=='W' else 0) for k in m}
            lr=cfg['rbm_lr']+(cfg['rbm_lr_final']-cfg['rbm_lr'])*step/max(1,total-1)
            m={k:m[k]+lr*applied[k] for k in m}
            chain[:n]=v1
            all_visible.append(v1.to(torch.uint8).numpy())
            all_hidden.append(h.to(torch.uint8).numpy())
            traces.append(dict(step=step+1,epoch=epoch+1,batch_start=start,seed=int(seeds[step]),batch_size=n,
                learning_rate=lr,mean_positive_hidden=float(ph0.mean()),mean_negative_hidden=float(ph1.mean()),
                mean_visible=float(v1.mean()),weight_norm=float(torch.linalg.vector_norm(m['W'])),
                gradient_norm=float(torch.sqrt(sum((x*x).sum() for x in applied.values())))))
            if step==0:
                arrays=dict(v0=v0.numpy(),chain_start=chain_start.numpy(),hidden_prob=hp.numpy(),
                    uniform_hidden=uh.numpy(),hidden_sample=h.numpy(),visible_prob=vp.numpy(),
                    uniform_visible=uv.numpy(),visible_sample=v1.numpy(),positive_hidden_prob=ph0.numpy(),
                    final_hidden_prob=ph1.numpy(),indices=indices,learning_rate=np.array(lr))
                for label,group in [('before',before),('positive',pos),('negative',neg),('gradient',g),('applied_gradient',applied),('after',m)]:
                    arrays.update({label+'_'+k:v.numpy() for k,v in group.items()})
                np.savez_compressed(out/'first-update.npz',**arrays);torch.save(clone_model(m),out/'step1.pt')
            step+=1
        row=dict(epoch=epoch+1,updates=step,seconds=time.perf_counter()-t0,**rbm_monitor(m,gray,vb,bits))
        history.append(row);torch.save(clone_model(m),out/f'epoch-{epoch+1:03}.pt')
        print(json.dumps({'stage':method,**row}),flush=True)
    torch.save(clone_model(m),out/'last.pt')
    # Flat arrays support a custom final short batch.
    np.savez_compressed(out/'sampled-chain.npz',visible=np.concatenate(all_visible),hidden=np.concatenate(all_hidden),
                        offsets=np.r_[0,np.cumsum([len(x) for x in all_visible])],seeds=seeds)
    write_json(out/'history.json',history);write_json(out/'updates.json',traces)
    result=dict(method=method,epochs=cfg['rbm_epochs'],updates=step,seconds=time.perf_counter()-t0,
                initial=history[0],final=history[-1],parameter_count=sum(v.numel() for v in m.values()),
                probability_note=f"Reconstruction diagnostics and one-bit pseudo-likelihood estimate; exact Z is not evaluated for 784 visible/{cfg['hidden']} hidden",
                random_note='Each saved seed replays np.default_rng(seed) float64 uniforms cast to float32; h then v; strict u<p',
                statistics_note='Positive and final-negative hidden conditional means; sampled h drives visible Gibbs draw')
    write_json(out/'results.json',result)
    return clone_model(m),result

def classifier_forward(m,x):
    h=torch.sigmoid(x@m['W'].T+m['b']);logits=h@m['U'].T+m['d']
    return h,logits,torch.softmax(logits,dim=1)
def classifier_metrics(m,x,y,batch=1000,save=None):
    probs=[];losses=[]
    with torch.no_grad():
        for start in range(0,len(x),batch):
            _,z,p=classifier_forward(m,x[start:start+batch]); yy=y[start:start+batch]
            losses.append(torch.nn.functional.cross_entropy(z,yy,reduction='none'));probs.append(p)
    p=torch.cat(probs);loss=torch.cat(losses);pred=p.argmax(1)
    metric=dict(count=len(y),correct=int((pred==y).sum()),accuracy=float((pred==y).float().mean()),
                mean_cross_entropy=float(loss.mean()))
    if save: np.savez_compressed(save,probabilities=p.numpy(),predictions=pred.numpy(),labels=y.numpy(),loss=loss.numpy())
    return metric
def classifier_train(name,representation,head,data,orders,cfg,out,freeze):
    out.mkdir(parents=True,exist_ok=True);write_json(out/'config.json',{**cfg,'name':name,'freeze_encoder':freeze})
    m={k:representation[k].clone() for k in ['W','b']};m.update({k:v.clone() for k,v in head.items()})
    initial=clone_model(m);velocity={k:torch.zeros_like(v) for k,v in m.items()}
    ix=data['labeled_fit_indices']
    x=tensor(data['fit_images'][ix]/255);y=torch.from_numpy(data['fit_labels'][ix].astype(np.int64))
    vx=tensor(data['validation_images']/255);vy=torch.from_numpy(data['validation_labels'].astype(np.int64))
    train0=classifier_metrics(m,x,y);val0=classifier_metrics(m,vx,vy)
    bestce=val0['mean_cross_entropy'];best=clone_model(m);best_epoch=0
    torch.save(initial,out/'initial.pt');torch.save(best,out/'best.pt')
    history=[dict(epoch=0,step=0,train=train0,validation=val0)]
    t0=time.perf_counter();step=0
    for epoch,order in enumerate(orders):
        for start in range(0,len(order),cfg['classifier_batch']):
            ids=order[start:start+cfg['classifier_batch']];xb=x[ids];yb=y[ids];n=len(ids)
            before=clone_model(m);h,z,p=classifier_forward(m,xb)
            delta=p.clone();delta[torch.arange(n),yb]-=1;delta/=n
            dh=(delta@m['U'])*h*(1-h)
            raw=dict(W=dh.T@xb,b=dh.sum(0),U=delta.T@h,d=delta.sum(0))
            regularized={k:raw[k]+(cfg['classifier_weight_decay']*m[k] if k in ['W','U'] else 0) for k in m}
            applied={k:(torch.zeros_like(v) if freeze and k in ['W','b'] else v) for k,v in regularized.items()}
            velbefore=clone_model(velocity)
            velocity={k:cfg['classifier_momentum']*velocity[k]+applied[k] for k in m}
            m={k:m[k]-cfg['classifier_lr']*velocity[k] for k in m}
            if step==0:
                arrays=dict(x=xb.numpy(),labels=yb.numpy(),hidden=h.numpy(),logits=z.numpy(),probabilities=p.numpy(),
                    delta=delta.numpy(),hidden_delta=dh.numpy(),batch_indices=ids,
                    data_loss=np.array(float(torch.nn.functional.cross_entropy(z,yb))))
                for label,group in [('before',before),('raw_gradient',raw),('regularized_gradient',regularized),
                                    ('applied_gradient',applied),('velocity_before',velbefore),('velocity_after',velocity),('after',m)]:
                    arrays.update({label+'_'+k:v.numpy() for k,v in group.items()})
                np.savez_compressed(out/'first-update.npz',**arrays);torch.save(clone_model(m),out/'step1.pt')
            step+=1
        tr=classifier_metrics(m,x,y);val=classifier_metrics(m,vx,vy)
        history.append(dict(epoch=epoch+1,step=step,train=tr,validation=val,seconds=time.perf_counter()-t0))
        if val['mean_cross_entropy']<bestce:
            bestce=val['mean_cross_entropy'];best=clone_model(m);best_epoch=epoch+1;torch.save(best,out/'best.pt')
    torch.save(clone_model(m),out/'last.pt');write_json(out/'history.json',history)
    tx=tensor(data['test_images']/255);ty=torch.from_numpy(data['test_labels'].astype(np.int64))
    result=dict(name=name,freeze_encoder=freeze,steps=step,best_epoch=best_epoch,
        criterion='Minimum validation mean cross-entropy including epoch0',seconds=time.perf_counter()-t0,
        parameter_count=sum(v.numel() for v in m.values()),
        trainable_parameter_count=sum(v.numel() for k,v in m.items() if not(freeze and k in ['W','b'])),
        best_train=classifier_metrics(best,x,y,save=out/'best-train.npz'),
        best_validation=classifier_metrics(best,vx,vy,save=out/'best-validation.npz'),
        best_test=classifier_metrics(best,tx,ty,save=out/'best-test.npz'),
        last_validation=classifier_metrics(m,vx,vy,save=out/'last-validation.npz'),
        last_test=classifier_metrics(m,tx,ty,save=out/'last-test.npz'))
    write_json(out/'results.json',result);print(json.dumps({'stage':name,**result}),flush=True)
    return result

def run(config=None,out='assets/labs/rbm2015/training',source='sources/data/mnist'):
    cfg={**DEFAULT,**(config or {})};out=Path(out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(cfg['threads'])
    t0=time.perf_counter();write_json(out/'config.json',cfg)
    data,orders,seeds,corders=prepare(source,cfg,out)
    rng=np.random.default_rng(cfg['seed']+2)
    W=tensor(rng.normal(0,.01,(cfg['hidden'],784)))
    p=np.clip(data['fit_binary'].mean(0),1e-4,1-1e-4)
    initial=dict(W=W,b=torch.zeros(cfg['hidden']),c=tensor(np.log(p)-np.log1p(-p)))
    head=dict(U=tensor(rng.normal(0,.01,(10,cfg['hidden']))),d=torch.zeros(10))
    torch.save(initial,out/'shared-rbm-initial.pt');torch.save(head,out/'shared-head-initial.pt')
    reps={'random':initial};rbmresults={}
    for method in ['CD1','PCD']:
        m,r=rbm_train(method,initial,data,orders,seeds,cfg,out/method);reps[method]=m;rbmresults[method]=r
    classifiers={}
    for rep,m in reps.items():
        for freeze in [True,False]:
            name=rep+('-frozen' if freeze else '-finetuned')
            classifiers[name]=classifier_train(name,m,head,data,corders,cfg,out/name,freeze)
    result=dict(config=cfg,rbm=rbmresults,classifiers=classifiers,total_seconds=time.perf_counter()-t0,
                selection='All six specified conditions are reported; no test feedback changes their training.',
                dataset='Original standard MNIST; fitting/validation from60000train;10000test untouched during selection',
                architecture=f"784 sigmoid-hidden{cfg['hidden']} softmax10")
    write_json(out/'results.json',result)
    print(json.dumps({'complete':True,'output':str(out),'total_seconds':result['total_seconds']}),flush=True)
    return result
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='assets/labs/rbm2015/training')
    ap.add_argument('--source',default='sources/data/mnist');ap.add_argument('--config')
    a=ap.parse_args();run(json.loads(Path(a.config).read_text()) if a.config else None,a.output,a.source)
