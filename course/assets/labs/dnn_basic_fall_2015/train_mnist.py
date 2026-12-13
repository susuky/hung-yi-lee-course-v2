"""Declared MNIST experiment for the 2015 Fall Basic DNN lecture.
Pure NumPy sigmoid network, mean unsquared L2 loss, ordinary SGD.
"""
from pathlib import Path
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
import argparse,gzip,json,struct,time
import numpy as np
LAB=Path(__file__).resolve().parent
REPO=LAB.parents[2]
def dump(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf-8")
def sigmoid(z):return np.exp(-np.logaddexp(0.,-z))
def read_idx(path):
    with gzip.open(path,'rb') as f:
        zero,dtype,ndim=struct.unpack('>HBB',f.read(4))
        if zero!=0 or dtype!=8:raise ValueError("Expected unsigned-byte IDX")
        shape=struct.unpack('>'+'I'*ndim,f.read(4*ndim))
        return np.frombuffer(f.read(),dtype=np.uint8).reshape(shape).copy()
def prepare(config,out):
    src=REPO/config["data_source"]
    image=read_idx(src/'train-images-idx3-ubyte.gz');label=read_idx(src/'train-labels-idx1-ubyte.gz')
    test_image=read_idx(src/'t10k-images-idx3-ubyte.gz');test_label=read_idx(src/'t10k-labels-idx1-ubyte.gz')
    rng=np.random.default_rng(config['split_seed'])
    train=[];valid=[]
    for k in range(10):
        ids=np.flatnonzero(label==k);ids=rng.permutation(ids)
        n=config['train_per_class'];v=config['validation_per_class']
        train.extend(ids[:n]);valid.extend(ids[n:n+v])
    train=rng.permutation(train);valid=rng.permutation(valid)
    test_ids=np.arange(len(test_label),dtype=np.int64)
    if config.get('test_count') is not None:test_ids=test_ids[:config['test_count']]
    data={'train_images':image[train],'train_labels':label[train],'train_ids':train,
          'validation_images':image[valid],'validation_labels':label[valid],'validation_ids':valid,
          'test_images':test_image[test_ids],'test_labels':test_label[test_ids],'test_ids':test_ids}
    np.savez_compressed(out/'data.npz',**data)
    summary={'input_shape':[28,28],'input_dimension':784,'normalization':'uint8 /255.0 float64',
       'label_order':list(range(10)),'split_seed':config['split_seed'],'splits':{}}
    for sp in ['train','validation','test']:
        summary['splits'][sp]={'count':len(data[sp+'_labels']),'class_counts':np.bincount(data[sp+'_labels'],minlength=10).tolist(),
            'id_meaning':'original training IDX zero-based row' if sp!='test' else 'original test IDX zero-based row'}
    dump(out/'data-summary.json',summary)
    return data,summary
def layout(hidden):
    shapes={'W1':(hidden,784),'b1':(hidden,),'W2':(10,hidden),'b2':(10,)}
    result={};n=0
    for key,shape in shapes.items():
        size=int(np.prod(shape));result[key]={'shape':list(shape),'start':n,'stop':n+size};n+=size
    return result,n
def unpack(theta,lay):
    return {k:theta[v['start']:v['stop']].reshape(v['shape']) for k,v in lay.items()}
def flatten(p):return np.concatenate([p[k].ravel() for k in ['W1','b1','W2','b2']])
def init(hidden,seed,kind):
    rng=np.random.default_rng(seed)
    W1=rng.normal(0,1/np.sqrt(784),(hidden,784));W2=rng.normal(0,1/np.sqrt(hidden),(10,hidden))
    if kind=='zero':W1.fill(0);W2.fill(0)
    elif kind=='identical_hidden':
        W1[:]=W1[0:1,:]
        W2[:]=W2[:,0:1]
    elif kind!='random':raise ValueError(kind)
    return flatten({'W1':W1,'b1':np.zeros(hidden),'W2':W2,'b2':np.zeros(10)})
def forward(theta,lay,X):
    p=unpack(theta,lay);z1=X@p['W1'].T+p['b1'];h=sigmoid(z1);z2=h@p['W2'].T+p['b2'];y=sigmoid(z2)
    return z1,h,z2,y
def objective(theta,lay,X,labels,full=False):
    p=unpack(theta,lay);z1,h,z2,y=forward(theta,lay,X);target=np.eye(10)[labels]
    residual=y-target;norm=np.linalg.norm(residual,axis=1)
    gout=np.divide(residual,norm[:,None],out=np.zeros_like(residual),where=norm[:,None]!=0)/len(X)
    dz2=gout*y*(1-y);gh=dz2@p['W2'];dz1=gh*h*(1-h)
    grads={'W1':dz1.T@X,'b1':dz1.sum(0),'W2':dz2.T@h,'b2':dz2.sum(0)}
    if full:return float(norm.mean()),flatten(grads),{'X':X,'labels':labels,'target':target,'z1':z1,'hidden':h,'z2':z2,'output':y,'residual':residual,'norm':norm,'d_output':gout,'d_z2':dz2,'d_hidden':gh,'d_z1':dz1,**{'gradient_'+k:v for k,v in grads.items()}}
    return float(norm.mean()),flatten(grads)
def evaluate(theta,lay,X,labels,chunk=512):
    outs=[]
    for a in range(0,len(X),chunk):outs.append(forward(theta,lay,X[a:a+chunk])[-1])
    y=np.concatenate(outs);pred=np.argmax(y,axis=1);res=y-np.eye(10)[labels]
    return {'loss':float(np.linalg.norm(res,axis=1).mean()),'accuracy':float(np.mean(pred==labels)),
            'correct':int(np.sum(pred==labels))},y,pred
def train_one(config,run,data,out):
    started=time.perf_counter();rd=out/run['id'];rd.mkdir(parents=True,exist_ok=True)
    hidden=config['hidden'];lay,nparam=layout(hidden);theta=init(hidden,run['init_seed'],run['initialization']);initial=theta.copy()
    np.savez_compressed(rd/'initial.npz',theta=initial)
    dump(rd/'parameter-layout.json',lay)
    X={s:data[s+'_images'].reshape(len(data[s+'_images']),-1).astype(np.float64)/255 for s in ['train','validation','test']}
    Y={s:data[s+'_labels'].astype(np.int64) for s in X}
    bs=run['batch_size'];epochs=run['epochs'];steps_per_epoch=(len(X['train'])+bs-1)//bs;total=steps_per_epoch*epochs
    batch_ids=np.full((total,bs),-1,dtype=np.int64);batch_counts=np.zeros(total,dtype=np.int64)
    probes=np.unique(np.linspace(0,nparam-1,24,dtype=int))
    before_probe=np.empty((total,len(probes)));gradient_probe=np.empty_like(before_probe);after_probe=np.empty_like(before_probe)
    losses=np.empty(total);gradient_norms=np.empty(total);history=[];checkpoint_steps=[]
    trace_steps=[];trace_before=[];trace_gradient=[];trace_after=[];best=None;step=0
    rng=np.random.default_rng(config['shuffle_seed']);orders=[]
    def checkpoint(epoch):
        nonlocal best
        tr,_,_=evaluate(theta,lay,X['train'],Y['train']);va,_,_=evaluate(theta,lay,X['validation'],Y['validation'])
        p=unpack(theta,lay)
        symmetry=float(max(np.max(abs(p['W1']-p['W1'][0:1])),np.max(abs(p['b1']-p['b1'][0])),np.max(abs(p['W2']-p['W2'][:,0:1]))))
        row={'epoch':epoch,'step':step,'train_loss':tr['loss'],'train_accuracy':tr['accuracy'],'train_correct':tr['correct'],
             'validation_loss':va['loss'],'validation_accuracy':va['accuracy'],'validation_correct':va['correct'],'hidden_permutation_symmetry_gap':symmetry}
        history.append(row);checkpoint_steps.append(step);np.savez_compressed(rd/f'checkpoint-{step:06d}.npz',theta=theta)
        if best is None or (va['loss'],epoch)<(best['validation_loss'],best['epoch']):
            best=dict(row);np.savez_compressed(rd/'best.npz',theta=theta)
    checkpoint(0)
    for epoch in range(1,epochs+1):
        order=rng.permutation(len(X['train']));orders.append(order)
        for start in range(0,len(order),bs):
            ids=order[start:start+bs];batch_ids[step,:len(ids)]=ids;batch_counts[step]=len(ids)
            before=theta.copy();loss,g=objective(theta,lay,X['train'][ids],Y['train'][ids])
            theta=before-run['learning_rate']*g
            losses[step]=loss;gradient_norms[step]=np.linalg.norm(g)
            before_probe[step]=before[probes];gradient_probe[step]=g[probes];after_probe[step]=theta[probes]
            if step<config['full_trace_first_steps']:
                trace_steps.append(step);trace_before.append(before);trace_gradient.append(g);trace_after.append(theta.copy())
            if step==0:
                _,_,details=objective(before,lay,X['train'][ids],Y['train'][ids],full=True)
                np.savez_compressed(rd/'first-step.npz',**details,theta_before=before,gradient=g,theta_after=theta,batch_indices=ids,original_ids=data['train_ids'][ids])
            step+=1
        checkpoint(epoch)
        if epoch==1 or epoch%5==0:print(json.dumps({'run':run['id'],**history[-1]}),flush=True)
    np.savez_compressed(rd/'last.npz',theta=theta)
    np.save(rd/'orders.npy',np.asarray(orders,dtype=np.int64));np.save(rd/'batches.npy',batch_ids)
    np.savez_compressed(rd/'updates.npz',step=np.arange(1,total+1),batch_count=batch_counts,loss_before=losses,gradient_norm=gradient_norms,
        probe_indices=probes,theta_before=before_probe,gradient=gradient_probe,theta_after=after_probe)
    np.savez_compressed(rd/'full-update-traces.npz',zero_based_step=np.asarray(trace_steps),theta_before=np.asarray(trace_before),gradient=np.asarray(trace_gradient),theta_after=np.asarray(trace_after))
    dump(rd/'history.json',history)
    scores={}
    for stage in ['initial','best','last']:
        th=np.load(rd/f'{stage}.npz')['theta'];scores[stage]={}
        for split in ['train','validation','test']:
            met,y,pred=evaluate(th,lay,X[split],Y[split]);scores[stage][split]=met
            confusion=np.zeros((10,10),dtype=np.int64);np.add.at(confusion,(Y[split],pred),1)
            np.savez_compressed(rd/f'{stage}-{split}-predictions.npz',ids=data[split+'_ids'],labels=Y[split],output=y,predictions=pred,confusion=confusion)
    result={'id':run['id'],'config':run,'parameter_count':nparam,'steps_per_epoch':steps_per_epoch,'updates':total,'best_checkpoint':best,'history':history,
        'scores':scores,'saved_full_update_steps':trace_steps,'probe_coordinate_count':len(probes),
        'elapsed_seconds':time.perf_counter()-started,'directory':run['id']}
    dump(rd/'result.json',result);print(json.dumps({'finished':run['id'],'best':best,'test':scores['best']['test'],'seconds':result['elapsed_seconds']}),flush=True)
    return result
def run_training(config,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);dump(out/'config.json',config)
    data,summary=prepare(config,out);runs=[train_one(config,r,data,out) for r in config['runs']]
    selected=min(runs,key=lambda r:(r['best_checkpoint']['validation_loss'],r['id']))
    result={'schema_version':1,'precision':'float64','loss':'mean unsquared Euclidean distance between10 sigmoid outputs and one-hot target',
      'architecture':[784,config['hidden'],10],'data':summary,'runs':runs,'selection':{'criterion':['validation_loss','run_id'],'selected_run':selected['id'],
      'reported_test':selected['scores']['best']['test']},
      'update_rule':'theta_after = theta_before - learning_rate * gradient; no momentum/regularization/clipping',
      'evaluation':'argmax over label order0..9; first maximum wins; test read after validation checkpoint selection'}
    dump(out/'results.json',result);return result
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    c=json.loads(Path(a.config).read_text(encoding='utf-8'));r=run_training(c,a.output)
    print(json.dumps({'status':'completed','runs':len(r['runs']),'updates':sum(x['updates'] for x in r['runs']),'selection':r['selection']}),flush=True)
