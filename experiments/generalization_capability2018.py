"""MNIST capacity and fixed-label memorization experiments for MLDS 2018 HW1-3."""
from pathlib import Path
import argparse,json,time,gzip,struct
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/results/generalization-capability2018'
DTYPE=torch.float64
WIDTHS=[4,8,12,16,24,32,48,64,128,256]
SEEDS=[11,29,47]
EPOCHS=200
BATCH=100
LR=0.001
EVAL_EPOCHS=[0,1,2,3,5,10,20,40,60,80,100,150,200]
def load_mnist():
    folder=ROOT/'sources/data/mnist'
    def images(name):
        with gzip.open(folder/name,'rb') as f:
            magic,n,h,w=struct.unpack('>IIII',f.read(16))
            return np.frombuffer(f.read(),dtype=np.uint8).reshape(n,h*w)
    def labels(name):
        with gzip.open(folder/name,'rb') as f:
            magic,n=struct.unpack('>II',f.read(8))
            return np.frombuffer(f.read(),dtype=np.uint8).astype(np.int64)
    return images('train-images-idx3-ubyte.gz'),labels('train-labels-idx1-ubyte.gz'),images('t10k-images-idx3-ubyte.gz'),labels('t10k-labels-idx1-ubyte.gz')
def prepare_inputs(epochs=EPOCHS,seeds=SEEDS):
    raw,y,rawtest,ytest=load_mnist()
    select=np.random.default_rng(20180324)
    indices=np.concatenate([select.permutation(np.flatnonzero(y==c))[:100] for c in range(10)])
    indices=select.permutation(indices)
    x=raw[indices].astype(np.float64)/255.0
    yt=y[indices]
    xt=rawtest.astype(np.float64)/255.0
    inputs={'train_indices':indices,'train_labels':yt,'test_labels':ytest,
            'test_random_labels':np.random.default_rng(20180325).integers(0,10,len(ytest),dtype=np.int64)}
    for s in seeds:
        rg=np.random.default_rng(s+10000)
        inputs['orders_s'+str(s)]=np.stack([rg.permutation(len(yt)) for e in range(epochs)])
        inputs['fixed_labels_s'+str(s)]=yt[np.random.default_rng(s+20000).permutation(len(yt))]
        rg=np.random.default_rng(s+30000)
        inputs['epoch_labels_s'+str(s)]=np.stack([yt[rg.permutation(len(yt))] for e in range(epochs)])
    return x,yt,xt,ytest,inputs
def make_parameters(width,seed):
    rng=np.random.default_rng(seed)
    dims=[784,width,width,width,10]
    params=[]
    for i,(n,m) in enumerate(zip(dims[:-1],dims[1:])):
        scale=np.sqrt((2.0 if i<3 else 1.0)/n)
        params.extend([torch.nn.Parameter(torch.tensor(rng.normal(0,scale,(n,m)),dtype=DTYPE)),
                       torch.nn.Parameter(torch.zeros(m,dtype=DTYPE))])
    return params
def forward(x,params,activations=False):
    a=x;layers=[]
    for i in range(0,len(params),2):
        z=a@params[i]+params[i+1]
        if activations:layers.append(z)
        a=F.relu(z) if i<len(params)-2 else z
    return (a,layers) if activations else a
def np_params(params):
    return [p.detach().cpu().numpy().copy() for p in params]
def evaluate(params,x,y,xt,yt,noise):
    with torch.no_grad():
        logits=forward(x,params)
        test=torch.cat([forward(xt[i:i+1000],params) for i in range(0,len(xt),1000)],0)
        def stats(z,l):return {'loss':float(F.cross_entropy(z,l)),'accuracy':float((z.argmax(1)==l).to(DTYPE).mean())}
        return stats(logits,y),stats(test,yt),stats(test,noise),logits.numpy().copy(),test.numpy().copy()
def fit(width,seed,condition,x,yt,xt,ytest,inputs,epochs=EPOCHS,tag=None,output_dir=OUT):
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    name=tag or ('w%d-s%d-%s'%(width,seed,condition))
    p=make_parameters(width,seed)
    opt=torch.optim.Adam(p,lr=LR,betas=(0.9,0.999),eps=1e-8,foreach=False)
    tx=torch.tensor(x,dtype=DTYPE);ttrue=torch.tensor(yt,dtype=torch.int64)
    testx=torch.tensor(xt,dtype=DTYPE);testy=torch.tensor(ytest,dtype=torch.int64)
    noise=torch.tensor(inputs['test_random_labels'],dtype=torch.int64)
    target=(yt if condition=='clean' else inputs['fixed_labels_s'+str(seed)] if condition=='fixed' else inputs['epoch_labels_s'+str(seed)][0])
    orders=inputs['orders_s'+str(seed)]
    snapshots=[];snapepochs=[];history=[];trace=[];first={}
    start=time.monotonic()
    def record(epoch,target):
        st,te,rn,train_logits,test_logits=evaluate(p,tx,torch.tensor(target),testx,testy,noise)
        sttrue={'loss':float(F.cross_entropy(torch.tensor(train_logits),ttrue)),
                'accuracy':float(np.mean(train_logits.argmax(1)==yt))}
        h={'epoch':epoch,'updates':epoch*(len(x)//BATCH),'train_assigned':st,
           'train_true':sttrue,'test_true':te,'test_random':rn}
        history.append(h);snapepochs.append(epoch);snapshots.append(np_params(p))
        return train_logits,test_logits
    record(0,target)
    for epoch in range(epochs):
        if condition=='reshuffle':target=inputs['epoch_labels_s'+str(seed)][epoch]
        ty=torch.tensor(target,dtype=torch.int64)
        for batch in range(len(x)//BATCH):
            idx=orders[epoch,batch*BATCH:(batch+1)*BATCH]
            opt.zero_grad(set_to_none=True)
            logits,layers=forward(tx[idx],p,activations=True)
            loss=F.cross_entropy(logits,ty[idx]);loss.backward()
            gradnorm=float(torch.sqrt(sum((q.grad*q.grad).sum() for q in p)))
            if epoch==0 and batch==0:
                first={'indices':idx.copy(),'targets':target[idx].copy(),'logits':logits.detach().numpy().copy()}
                for j,a in enumerate(layers):first['preactivation_'+str(j)]=a.detach().numpy().copy()
                for j,q in enumerate(p):first['gradient_'+str(j)]=q.grad.numpy().copy()
            opt.step()
            if epoch==0 and batch==0:
                for j,q in enumerate(p):
                    first['updated_'+str(j)]=q.detach().numpy().copy()
                    first['adam_m_'+str(j)]=opt.state[q]['exp_avg'].numpy().copy()
                    first['adam_v_'+str(j)]=opt.state[q]['exp_avg_sq'].numpy().copy()
            trace.append([epoch+1,batch,float(loss.detach()),gradnorm])
        if epoch+1 in EVAL_EPOCHS or epoch+1==epochs:
            tl,vl=record(epoch+1,target)
        if (epoch+1)%50==0:print('TRAIN',name,epoch+1,'train',history[-1]['train_assigned']['accuracy'],'test',history[-1]['test_true']['accuracy'],flush=True)
    elapsed=time.monotonic()-start
    arrays={'checkpoint_epochs':np.array(snapepochs,dtype=np.int64),'trace':np.array(trace),
            'final_train_logits':tl,'final_test_logits':vl,'final_assigned_labels':target.copy()}
    for j,q in enumerate(p):
        arrays['checkpoint_p'+str(j)]=np.stack([a[j] for a in snapshots])
        arrays['final_adam_m'+str(j)]=opt.state[q]['exp_avg'].numpy()
        arrays['final_adam_v'+str(j)]=opt.state[q]['exp_avg_sq'].numpy()
    arrays.update({'first_'+k:v for k,v in first.items()})
    npz=output_dir/(name+'.npz');np.savez_compressed(npz,**arrays)
    result={'name':name,'width':width,'seed':seed,'condition':condition,'parameters':sum(q.numel() for q in p),
            'epochs':epochs,'updates':len(trace),'history':history,'final':history[-1],
            'npz':npz.relative_to(ROOT).as_posix(),'elapsed_seconds':elapsed,
            'first_target_matches_true':float(np.mean((yt if condition=='clean' else inputs['fixed_labels_s'+str(seed)] if condition=='fixed' else inputs['epoch_labels_s'+str(seed)][0])==yt))}
    (output_dir/(name+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('DONE',name,json.dumps(result['final']),round(elapsed,2),flush=True)
    return result
def run_all():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    x,y,xt,yt,inputs=prepare_inputs()
    np.savez_compressed(OUT/'inputs.npz',**inputs)
    config={'dataset':'MNIST official training/test split','training_count':len(x),'test_count':len(xt),
            'sampling':'100 examples per class from the official 60,000 training images; seed 20180324; identical indices for all models',
            'input_normalization':'uint8 / 255, no centering or augmentation','hidden_layers':3,'activation':'ReLU',
            'widths':WIDTHS,'seeds':SEEDS,'epochs':EPOCHS,'batch_size':BATCH,'optimizer':'Adam',
            'learning_rate':LR,'betas':[0.9,0.999],'epsilon':1e-8,'weight_decay':0,
            'initialization':'NumPy PCG64 seed, hidden He normal, output normal variance 1/fan_in; zero biases',
            'dtype':'float64','device':'cpu','threads':1,'torch':torch.__version__,'numpy':np.__version__,
            'selection':'fixed epoch 200; no checkpoint or hyperparameter selected using test results',
            'data_paths':['sources/data/mnist/train-images-idx3-ubyte.gz','sources/data/mnist/train-labels-idx1-ubyte.gz',
                          'sources/data/mnist/t10k-images-idx3-ubyte.gz','sources/data/mnist/t10k-labels-idx1-ubyte.gz'],
            'conditions':{'clean':'original labels','fixed':'one fixed permutation of training labels before all epochs',
                          'reshuffle':'a new permutation of training labels at each epoch'},
            'test_random_labels':'one independently drawn uniform label per test example, seed 20180325',
            'inputs':'experiments/results/generalization-capability2018/inputs.npz','results':[],'status':'running'}
    resultpath=OUT/'results.json'
    resultpath.write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    tasks=[(w,s,'clean') for w in WIDTHS for s in SEEDS]+[(256,s,c) for c in ['fixed','reshuffle'] for s in SEEDS]
    start=time.monotonic()
    for w,s,c in tasks:
        result=fit(w,s,c,x,y,xt,yt,inputs)
        config['results'].append(result)
        resultpath.write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    config.update(status='complete',total_updates=sum(r['updates'] for r in config['results']),
                  elapsed_seconds=time.monotonic()-start)
    resultpath.write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('ALL COMPLETE',len(config['results']),config['total_updates'],config['elapsed_seconds'],flush=True)
if __name__=='__main__':run_all()
