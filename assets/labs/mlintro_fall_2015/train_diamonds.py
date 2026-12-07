"""以明列菱形目標比較寬／深網路；NumPy float64 完整保存梯度與更新。"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import argparse, json, time, platform
import numpy as np
from intro_examples import diamond, dump, sigmoid
LAB=Path(__file__).resolve().parent
DEFAULT=dict(data_seed=20261122,train_sizes=[2000,5000,10000],validation_size=2000,test_size=10000,
             initialization_seeds=[17,29],epochs=100,batch_size=256,learning_rate=.01,
             beta1=.9,beta2=.999,adam_epsilon=1e-8,
             architectures={'shallow125':[2,125,1],'deep14':[2,14,14,14,1]},
             hidden_activation='tanh',dtype='float64')
def initialize(dims,seed):
    rng=np.random.default_rng(seed);params=[]
    for a,b in zip(dims[:-1],dims[1:]):
        limit=np.sqrt(6/(a+b));params.extend([rng.uniform(-limit,limit,(b,a)),np.zeros(b)])
    return params
def flatten(p):return np.concatenate([x.ravel() for x in p])
def unflatten(v,dims):
    p=[];j=0
    for a,b in zip(dims[:-1],dims[1:]):
        p.append(v[j:j+a*b].reshape(b,a).copy());j+=a*b;p.append(v[j:j+b].copy());j+=b
    return p
def forward(params,X):
    a=np.asarray(X,float);activations=[a];logits=[]
    for i in range(0,len(params),2):
        z=a@params[i].T+params[i+1];logits.append(z)
        a=np.tanh(z) if i+2<len(params) else z
        activations.append(a)
    return a[:,0],activations,logits
def loss_grad(params,X,y):
    z,A,Z=forward(params,X);p=sigmoid(z);loss=float(np.mean(np.logaddexp(0,z)-y*z))
    delta=((p-y)/len(y))[:,None];grads=[None]*len(params);deltas=[]
    for i in range(len(params)-2,-1,-2):
        layer=i//2;deltas.append(delta.copy());grads[i]=delta.T@A[layer];grads[i+1]=delta.sum(0)
        if i:delta=(delta@params[i])*(1-A[layer]**2)
    return loss,grads,dict(logits=z,probabilities=p,activations=A,preactivations=Z,deltas=list(reversed(deltas)))
def evaluate(params,X,y):
    z,_,_=forward(params,X);p=sigmoid(z);return dict(bce=float(np.mean(np.logaddexp(0,z)-y*z)),accuracy=float(np.mean((p>=.5)==y)),correct=int(np.sum((p>=.5)==y)),count=len(y),logits=z,probabilities=p,predictions=(p>=.5).astype(int))
def small_metric(r):return {k:r[k] for k in ['bce','accuracy','correct','count']}
def train_one(X,y,Xv,yv,Xt,yt,n,dims,seed,cfg,out):
    out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    p=initialize(dims,seed);v=flatten(p);P=len(v);m=np.zeros(P);s=np.zeros(P)
    rng=np.random.default_rng(seed+100000);orders=np.array([rng.permutation(n) for _ in range(cfg['epochs'])],dtype=np.int32)
    batches=(n+cfg['batch_size']-1)//cfg['batch_size'];updates=cfg['epochs']*batches
    states=np.empty((updates+1,P));grads=np.empty((updates,P));states[0]=v
    losses=np.empty(updates);gradient_norm=np.empty(updates);history=[];snapshots=[v.copy()]
    initial_train=evaluate(p,X[:n],y[:n]);initial_validation=evaluate(p,Xv,yv)
    history.append(dict(epoch=0,step=0,train=small_metric(initial_train),validation=small_metric(initial_validation)))
    best_epoch=0;best_step=0;best_loss=initial_validation['bce'];best_v=v.copy();step=0
    first={}
    for epoch,order in enumerate(orders,1):
        for offset in range(0,n,cfg['batch_size']):
            ids=order[offset:offset+cfg['batch_size']];loss,g,detail=loss_grad(p,X[ids],y[ids]);gv=flatten(g)
            if step==0:
                first={'ids':ids,'X':X[ids],'y':y[ids],'params_before':v.copy(),'gradient':gv.copy(),'loss':np.array(loss)}
                for k,val in detail.items():
                    if isinstance(val,list):
                        for i,a in enumerate(val):first[f'{k}_{i}']=a
                    else:first[k]=val
            grads[step]=gv;losses[step]=loss;gradient_norm[step]=np.linalg.norm(gv)
            step+=1;m=cfg['beta1']*m+(1-cfg['beta1'])*gv;s=cfg['beta2']*s+(1-cfg['beta2'])*gv*gv
            mhat=m/(1-cfg['beta1']**step);shat=s/(1-cfg['beta2']**step)
            update=cfg['learning_rate']*mhat/(np.sqrt(shat)+cfg['adam_epsilon']);v=v-update;p=unflatten(v,dims);states[step]=v
            if step==1:first.update(momentum=m.copy(),second_moment=s.copy(),mhat=mhat.copy(),vhat=shat.copy(),update=update.copy(),params_after=v.copy())
        tr=evaluate(p,X[:n],y[:n]);va=evaluate(p,Xv,yv);history.append(dict(epoch=epoch,step=step,train=small_metric(tr),validation=small_metric(va)));snapshots.append(v.copy())
        if va['bce']<best_loss:best_loss=va['bce'];best_epoch=epoch;best_step=step;best_v=v.copy()
        if epoch in [1,10,25,50,100] or epoch==cfg['epochs']:
            print(json.dumps(dict(run=out.name,epoch=epoch,train=tr['accuracy'],validation=va['accuracy'],validation_bce=va['bce']),ensure_ascii=False),flush=True)
    best=unflatten(best_v,dims)
    evaluations={}
    for name,xx,yy in [('train',X[:n],y[:n]),('validation',Xv,yv),('test',Xt,yt)]:
        e=evaluate(best,xx,yy);np.savez_compressed(out/(name+'-predictions.npz'),**{k:np.asarray(e[k]) for k in ['logits','probabilities','predictions']},labels=yy)
        evaluations[name]=small_metric(e)
    np.savez_compressed(out/'updates.npz',states=states,gradients=grads,batch_loss=losses,gradient_norm=gradient_norm,orders=orders)
    np.savez_compressed(out/'checkpoints.npz',epoch_states=np.array(snapshots),best=best_v,last=v,initial=states[0],final_m=m,final_v=s)
    np.savez_compressed(out/'first-update.npz',**first)
    dump(out/'history.json',history)
    summary=dict(name=out.name,dimensions=dims,parameters=P,seed=seed,n=n,epochs=cfg['epochs'],batch_size=cfg['batch_size'],batches_per_epoch=batches,updates=updates,best_epoch=best_epoch,best_step=best_step,best_validation_bce=best_loss,metrics=evaluations,seconds=time.perf_counter()-start,files=['updates.npz','checkpoints.npz','first-update.npz','history.json','train-predictions.npz','validation-predictions.npz','test-predictions.npz'])
    dump(out/'summary.json',summary);return summary
def run(config=None,output=None):
    cfg=dict(DEFAULT);cfg.update(config or {});out=Path(output or LAB/'training');out.mkdir(parents=True,exist_ok=True)
    sizes=cfg['train_sizes'];max_n=max(sizes);splits={}
    for name,n,seed in [('train',max_n,cfg['data_seed']),('validation',cfg['validation_size'],cfg['data_seed']+1),('test',cfg['test_size'],cfg['data_seed']+2)]:
        X=np.random.default_rng(seed).uniform(-1,1,(n,2));_,margin,y=diamond(X);splits[name]=(X,y);np.savez_compressed(out/(name+'-data.npz'),X=X,y=y,margin=margin,ids=np.arange(n))
    dump(out/'config.json',cfg)
    start=time.perf_counter();summaries=[]
    for arch,dims in cfg['architectures'].items():
        for seed in cfg['initialization_seeds']:
            for n in sizes:
                name=f'{arch}-n{n}-s{seed}';summary=train_one(*splits['train'],*splits['validation'],*splits['test'],n,dims,seed,cfg,out/name);summaries.append(summary)
    groups=[]
    for arch in cfg['architectures']:
        for n in sizes:
            rows=[r for r in summaries if r['n']==n and r['name'].startswith(arch+'-')];best=min(rows,key=lambda r:r['best_validation_bce'])
            groups.append(dict(architecture=arch,n=n,selected_run=best['name'],selection='minimum validation BCE; exact tie keeps earlier seed',metrics=best['metrics']))
    result=dict(config=cfg,source_role='新增可重跑菱形實驗：由明列公式產生資料；原課100000筆圖另列來源。',target='d(t)=min_{c in {-.75,-.25,.25,.75}}|t-c|; y=1[d(x0)+d(x1)<=.25]',nested='各n使用同一train檔前n列；validation/test獨立seed。',split_counts={k:dict(n=len(y),positive=int(y.sum()),negative=int(len(y)-y.sum())) for k,(x,y) in splits.items()},optimizer='mean binary cross entropy; tanh hidden; linear output logit; Adam bias correction at t=1 first update; epsilon outside sqrt; no weight decay',runs=summaries,selected=groups,seconds=time.perf_counter()-start,environment=dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),processor=platform.processor()))
    dump(out/'results.json',result);print(json.dumps({'complete':True,'output':str(out),'runs':len(summaries),'seconds':result['seconds']},ensure_ascii=False),flush=True);return result
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config');ap.add_argument('--output');a=ap.parse_args();run(json.loads(Path(a.config).read_text(encoding='utf-8')) if a.config else None,a.output)
