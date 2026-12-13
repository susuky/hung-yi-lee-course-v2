"""Reproducible NumPy MNIST experiments for the 2015 Fall Tips lecture.
The scalar objective is mean softmax cross entropy + lambda/2 * (||W||²+||U||²).
All arrays use float64. Dropout is inverted, with a fresh mask per example/update.
"""
from __future__ import annotations
import argparse,csv,gzip,json,math,os,time
from pathlib import Path
import numpy as np

KEYS=('W','b','U','c')
def load_json(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def save_json(p,o):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def idx(path):
    raw=gzip.open(path,'rb').read(); dims=raw[3]
    shape=tuple(int.from_bytes(raw[4+4*i:8+4*i],'big') for i in range(dims))
    return np.frombuffer(raw, dtype=np.uint8, offset=4+4*dims).reshape(shape).copy()
def pack(p): return np.concatenate([np.asarray(p[k]).reshape(-1) for k in KEYS])
def unpack(a,layout):
    p={};start=0
    for k,shape in layout.items():
        n=int(np.prod(shape));p[k]=a[start:start+n].reshape(shape).copy();start+=n
    return p
def stable_sigmoid(z):
    out=np.empty_like(z);pos=z>=0
    out[pos]=1/(1+np.exp(-z[pos]));a=np.exp(z[~pos]);out[~pos]=a/(1+a)
    return out
def softmax(z):
    l=z-z.max(axis=1,keepdims=True);lz=np.log(np.exp(l).sum(axis=1,keepdims=True))
    return np.exp(l-lz),l-lz
def rotate(images,angles):
    """Bilinear inverse warp about pixel center (13.5,13.5); zero outside 28x28."""
    n=len(images);v=np.arange(28,dtype=float)-13.5;yy,xx=np.meshgrid(v,v,indexing='ij')
    th=np.deg2rad(angles)[:,None,None];co=np.cos(th);si=np.sin(th)
    sx=co*xx+si*yy+13.5;sy=-si*xx+co*yy+13.5
    x0=np.floor(sx).astype(int);y0=np.floor(sy).astype(int);dx=sx-x0;dy=sy-y0
    out=np.zeros((n,28,28),dtype=float);im=images.reshape(n,28,28);row=np.arange(n)[:,None,None]
    for ox,oy,wt in [(0,0,(1-dx)*(1-dy)),(1,0,dx*(1-dy)),(0,1,(1-dx)*dy),(1,1,dx*dy)]:
        xi=x0+ox;yi=y0+oy;ok=(xi>=0)&(xi<28)&(yi>=0)&(yi<28)
        out+=wt*ok*im[row,np.clip(yi,0,27),np.clip(xi,0,27)]
    return out.reshape(n,784)
def initialize(cfg,hidden):
    branches=cfg.get('branches',2) if cfg['activation']=='maxout' else 1
    rng=np.random.default_rng(cfg['seed'])
    p={'W':rng.normal(0,math.sqrt(2/784),(hidden*branches,784)),
       'b':np.zeros(hidden*branches),
       'U':rng.normal(0,math.sqrt(1/hidden),(10,hidden)),
       'c':np.zeros(10)}
    return p
def forward(p,X,activation,hidden,mi=None,mh=None):
    xd=X if mi is None else X*mi
    z=xd@p['W'].T+p['b']
    winners=None
    if activation=='relu': h=np.maximum(z,0)
    elif activation=='sigmoid': h=stable_sigmoid(z)
    elif activation=='tanh': h=np.tanh(z)
    elif activation=='softplus': h=np.logaddexp(0,z)
    elif activation=='maxout':
        zg=z.reshape(len(X),hidden,-1);winners=zg.argmax(axis=2);h=np.take_along_axis(zg,winners[:,:,None],axis=2)[:,:,0]
    else: raise ValueError(activation)
    hd=h if mh is None else h*mh
    scores=hd@p['U'].T+p['c'];prob,logprob=softmax(scores)
    return dict(xd=xd,z=z,h=h,hd=hd,scores=scores,prob=prob,logprob=logprob,winners=winners)
def backward(p,X,y,c,activation,hidden,mh=None):
    n=len(X);ds=c['prob'].copy();ds[np.arange(n),y]-=1;ds/=n
    raw={'U':ds.T@c['hd'],'c':ds.sum(axis=0)}
    dh=ds@p['U']
    if mh is not None:dh*=mh
    if activation=='relu':dz=dh*(c['z']>0)
    elif activation=='sigmoid':dz=dh*c['h']*(1-c['h'])
    elif activation=='tanh':dz=dh*(1-c['h']**2)
    elif activation=='softplus':dz=dh*stable_sigmoid(c['z'])
    else:
        dzz=np.zeros_like(c['z']).reshape(n,hidden,-1)
        np.put_along_axis(dzz,c['winners'][:,:,None],dh[:,:,None],axis=2);dz=dzz.reshape(n,-1)
    raw['W']=dz.T@c['xd'];raw['b']=dz.sum(axis=0)
    return raw,dict(ds=ds,dh=dh,dz=dz)
def evaluate(p,X,y,cfg,hidden,chunk=512):
    ps=[];ls=[];hs=[]
    for start in range(0,len(X),chunk):
        c=forward(p,X[start:start+chunk],cfg['activation'],hidden)
        ps.append(c['prob']);ls.append(c['logprob']);hs.append(np.mean(c['h']==0,axis=1))
    prob=np.concatenate(ps);lp=np.concatenate(ls);pred=prob.argmax(axis=1)
    return dict(probabilities=prob,log_probabilities=lp,predictions=pred,
        loss=float(-lp[np.arange(len(y)),y].mean()),accuracy=float(np.mean(pred==y)),
        zeros=float(np.concatenate(hs).mean()))
def collect_data(config,mnist):
    tx=idx(mnist/'train-images-idx3-ubyte.gz').reshape(-1,784);ty=idx(mnist/'train-labels-idx1-ubyte.gz')
    vx=idx(mnist/'t10k-images-idx3-ubyte.gz').reshape(-1,784);vy=idx(mnist/'t10k-labels-idx1-ubyte.gz')
    rng=np.random.default_rng(config['split_seed']);tr=[];va=[]
    nt=config['train_count']//10;nv=config['validation_count']//10
    if config['train_count']%10 or config['validation_count']%10:raise ValueError('Counts must be divisible by ten.')
    for label in range(10):
        ids=rng.permutation(np.flatnonzero(ty==label));tr.extend(ids[:nt]);va.extend(ids[nt:nt+nv])
    tr=rng.permutation(tr);va=rng.permutation(va);testids=np.arange(config.get('test_count',10000))
    return dict(train_ids=tr,validation_ids=va,test_ids=testids,train_images=tx[tr],train_labels=ty[tr],
                validation_images=tx[va],validation_labels=ty[va],test_images=vx[testids],test_labels=vy[testids])
def run(config,out,mnist):
    started=time.perf_counter();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    data=collect_data(config,Path(mnist));np.savez_compressed(out/'data.npz',**data);save_json(out/'config.json',config)
    X={s:data[s+'_images'].astype(float)/255 for s in ['train','validation','test']}
    y={s:data[s+'_labels'].astype(int) for s in X};hidden=config['hidden'];epochs=config['epochs'];bs=config['batch_size']
    rng=np.random.default_rng(config['order_seed']);orders=np.array([rng.permutation(len(X['train'])) for _ in range(epochs)])
    np.save(out/'orders.npy',orders);steps_per_epoch=math.ceil(len(X['train'])/bs);models=[]
    for cfg in config['models']:
        m=out/cfg['name'];m.mkdir(exist_ok=True);p=initialize(cfg,hidden);layout={k:list(v.shape) for k,v in p.items()};save_json(m/'parameter-layout.json',layout)
        theta0=pack(p);np.savez_compressed(m/'initial.npz',**p);P=len(theta0);coords=np.unique(np.linspace(0,P-1,24,dtype=int))
        v=np.zeros(P);acc=np.zeros(P);history=[];step_rows=[];coord_rows=[];batch_ids=[];angles_saved=[]
        full_steps={1,2,3,steps_per_epoch,steps_per_epoch*(epochs//2)+1,steps_per_epoch*epochs}
        best=None;full_records=[];step=0
        for epoch in range(epochs+1):
            if epoch:
                for offset in range(0,len(X['train']),bs):
                    step+=1;ids=orders[epoch-1,offset:offset+bs];xx=X['train'][ids].copy();yy=y['train'][ids];n=len(ids)
                    angle_seed=config['augmentation_seed']+step;mask_seed=config['mask_seed']+step
                    if cfg.get('augmentation'):
                        angles=np.random.default_rng(angle_seed).choice(np.array([-15.,0.,15.]),size=n)
                        xx=rotate(xx,angles)
                    else:angles=np.zeros(n)
                    r=np.random.default_rng(mask_seed);qi=1-cfg.get('input_drop',0);qh=1-cfg.get('hidden_drop',0)
                    ui=r.random(xx.shape) if qi<1 else np.zeros_like(xx)
                    uh=r.random((n,hidden)) if qh<1 else np.zeros((n,hidden))
                    mi=(ui<qi)/qi if qi<1 else np.ones_like(xx);mh=(uh<qh)/qh if qh<1 else np.ones((n,hidden))
                    c=forward(p,xx,cfg['activation'],hidden,mi,mh)
                    ce=float(-c['logprob'][np.arange(n),yy].mean());raw,b=backward(p,xx,yy,c,cfg['activation'],hidden,mh)
                    rawflat=pack(raw);reg={k:(cfg.get('l2',0)*p[k] if k in ('W','U') else np.zeros_like(p[k])) for k in KEYS}
                    g=rawflat+pack(reg);before=pack(p);vb=v.copy();ab=acc.copy()
                    if cfg['optimizer']=='sgd':delta=-cfg['learning_rate']*g
                    elif cfg['optimizer']=='momentum':
                        v=cfg['momentum']*v-cfg['learning_rate']*g;delta=v.copy()
                    elif cfg['optimizer']=='adagrad':
                        acc+=g*g;delta=-cfg['learning_rate']*g/(np.sqrt(acc)+cfg['epsilon'])
                    else:raise ValueError(cfg['optimizer'])
                    after=before+delta
                    penalty=float(cfg.get('l2',0)/2*(np.sum(p['W']**2)+np.sum(p['U']**2)))
                    step_rows.append([step,epoch,offset,n,ce,penalty,ce+penalty,float(np.linalg.norm(rawflat)),float(np.linalg.norm(g)),float(np.linalg.norm(delta)),float(np.linalg.norm(v)),float(np.linalg.norm(acc)),mask_seed,angle_seed,int((mi>0).sum()),int((mh>0).sum()),float(np.mean(c['h']==0))])
                    coord_rows.append(np.stack([before[coords],rawflat[coords],g[coords],delta[coords],after[coords],v[coords],acc[coords]],axis=0))
                    bid=np.full(bs,-1,dtype=int);bid[:n]=ids;batch_ids.append(bid);aa=np.zeros(bs);aa[:n]=angles;angles_saved.append(aa)
                    if step in full_steps:
                        f=m/f'update-{step:05d}.npz';record=dict(step=np.array(step),ids=ids,source_ids=data['train_ids'][ids],y=yy,x=xx,
                            input_uniforms=ui,hidden_uniforms=uh,input_multiplier=mi,hidden_multiplier=mh,
                            before=before,raw_gradient=rawflat,regularization_gradient=pack(reg),gradient=g,
                            velocity_before=vb,accumulator_before=ab,velocity_after=v.copy(),accumulator_after=acc.copy(),update=delta,after=after,
                            **{k:v for k,v in c.items() if v is not None},**b)
                        np.savez_compressed(f,**record);full_records.append(f.name)
                    p=unpack(after,layout)
            ev={s:evaluate(p,X[s],y[s],cfg,hidden) for s in ('train','validation')}
            # Select checkpoints with validation CE; exact ties retain the earliest epoch.
            row=dict(epoch=epoch,step=step,train_loss=ev['train']['loss'],validation_loss=ev['validation']['loss'],
                train_accuracy=ev['train']['accuracy'],validation_accuracy=ev['validation']['accuracy'],
                train_hidden_zero_fraction=ev['train']['zeros'],validation_hidden_zero_fraction=ev['validation']['zeros'])
            history.append(row);np.savez_compressed(m/f'checkpoint-{epoch:03d}.npz',**p,velocity=v,accumulator=acc)
            if best is None or row['validation_loss']<best['validation_loss']:
                best=dict(row);np.savez_compressed(m/'best.npz',**p);bestp={k:z.copy() for k,z in p.items()}
        np.savez_compressed(m/'last.npz',**p)
        columns=['step','epoch','offset','batch_size','mean_cross_entropy','l2_penalty','objective','raw_gradient_norm','gradient_norm','update_norm','velocity_norm','accumulator_norm','mask_seed','augmentation_seed','input_kept','hidden_kept','hidden_zero_fraction']
        with (m/'updates.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(columns);w.writerows(step_rows)
        np.savez_compressed(m/'updates.npz',coordinate_indices=coords,coordinate_fields=np.array(['before','raw_gradient','gradient','update','after','velocity','accumulator']),coordinates=np.array(coord_rows),batch_indices=np.array(batch_ids),augmentation_angles=np.array(angles_saved),values=np.array(step_rows),columns=np.array(columns))
        save_json(m/'history.json',history)
        evaluations={}
        for label,params in [('initial',unpack(theta0,layout)),('best',bestp),('last',p)]:
            evaluations[label]={}
            for split in ('train','validation','test'):
                e=evaluate(params,X[split],y[split],cfg,hidden);f=m/f'{label}-{split}-predictions.npz'
                np.savez_compressed(f,ids=data[split+'_ids'],labels=y[split],probabilities=e['probabilities'],log_probabilities=e['log_probabilities'],predictions=e['predictions'])
                evaluations[label][split]={k:e[k] for k in ['loss','accuracy','zeros']}
        model=dict(name=cfg['name'],config=cfg,parameter_count=P,trainable_parameters=P,steps=step,best=best,history=history,evaluations=evaluations,full_updates=full_records,path=cfg['name'],coordinates=coords.tolist())
        models.append(model);save_json(m/'results.json',model)
        print(cfg['name'],step,'best epoch',best['epoch'],'val',best['validation_loss'],'test',evaluations['best']['test']['accuracy'],flush=True)
    # No test quantity participates in model selection.
    selected=min(models,key=lambda r:r['best']['validation_loss'])
    results=dict(config=config,normalization='float64(uint8)/255',split_ids_file='data.npz',orders_file='orders.npy',steps_per_epoch=steps_per_epoch,models=models,
       selection=dict(criterion='minimum validation mean cross entropy; model-list order breaks exact ties',model=selected['name'],epoch=selected['best']['epoch'],step=selected['best']['step'],validation_loss=selected['best']['validation_loss'],test=selected['evaluations']['best']['test']),
       total_updates=sum(m['steps'] for m in models),seconds=time.perf_counter()-started)
    save_json(out/'results.json',results)
    print('complete',results['total_updates'],results['selection'],flush=True)
    return results
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,default=Path(__file__).with_name('training-config.json'));ap.add_argument('--out',type=Path,default=Path(__file__).with_name('training'));ap.add_argument('--mnist',type=Path);args=ap.parse_args()
    if args.mnist is None:
        for p in [Path(__file__).resolve(),*Path(__file__).resolve().parents]:
            if (p/'sources/data/mnist').is_dir():args.mnist=p/'sources/data/mnist';break
    if args.mnist is None:raise FileNotFoundError('Pass --mnist with the directory containing the four original IDX gzip files.')
    run(load_json(args.config),args.out,args.mnist)
if __name__=='__main__':main()
