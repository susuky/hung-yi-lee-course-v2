"""Train episode-memory heads on one saved Omniglot visual representation.

The visual encoder is the existing prototype/seed17 checkpoint selected at step1100.
All new trainable memory heads use float64. Inputs are [32 normalized features,5 labels].
"""
from pathlib import Path
import argparse,json,math,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/train-test-rnn-meta-2019'
SOURCE=ROOT/'experiments/output/metric-meta-learning-2019'
METHODS=('lstm','tc','attention','snail')
DTYPE=torch.float64
torch.set_num_threads(1)

def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def prepare_data():
    OUT.mkdir(parents=True,exist_ok=True)
    src=np.load(SOURCE/'data.npz',allow_pickle=False)
    emb=np.load(SOURCE/'prototype-seed-17-selected-embeddings.npz')['embeddings'].astype(np.float64)
    norm=np.linalg.norm(emb,axis=-1,keepdims=True)
    unit=emb/np.maximum(norm,1e-12)
    w=np.load(SOURCE/'prototype-seed-17.npz')['selected_parameters']
    np.savez_compressed(OUT/'data.npz',embeddings_raw=emb,embeddings=unit,embedding_norm=norm,
        train_class_ids=src['train_class_ids'],dev_class_ids=src['dev_class_ids'],
        test_class_ids=src['test_class_ids'],class_paths=src['class_paths'],encoder_parameters=w)
    dump(OUT/'data.json',dict(source='Frozen prototype seed17, selected step1100 from metric-meta-learning-2019',
        source_data=str((SOURCE/'data.npz').relative_to(ROOT)).replace('\\','/'),
        source_encoder=str((SOURCE/'prototype-seed-17.npz').relative_to(ROOT)).replace('\\','/'),
        source_embeddings=str((SOURCE/'prototype-seed-17-selected-embeddings.npz').relative_to(ROOT)).replace('\\','/'),
        image_preprocessing='1 - uint8/255; TA 28x28 Omniglot; original .0 orientation',
        feature_preprocessing='cast saved 32D embeddings to float64, then divide by per-image L2 norm',
        split={s:int(len(src[s+'_class_ids'])) for s in ('train','dev','test')},
        encoder_selected_step=1100,encoder_parameters=5376,encoder_training='Previously trained; frozen for all new runs',
        minimum_raw_embedding_norm=float(norm.min()),shape=list(unit.shape)))
    return unit,{s:src[s+'_class_ids'] for s in ('train','dev','test')}

def load_data():
    d=np.load(OUT/'data.npz',allow_pickle=False)
    return d['embeddings'],{s:d[s+'_class_ids'] for s in ('train','dev','test')}

def episodes(pool,n,rng):
    classes=np.empty((n,5),np.int16)
    images=np.empty((n,5,6),np.int8)
    order=np.empty((n,25),np.int8)
    for j in range(n):
        classes[j]=rng.choice(pool,5,replace=False)
        for c in range(5): images[j,c]=rng.choice(20,6,replace=False)
        order[j]=rng.permutation(25)
    target=rng.integers(0,5,n,dtype=np.int8)
    return dict(classes=classes,images=images,order=order,target=target)

def save_eval_tapes(pools,n_dev=500,n_test=1000):
    arrays={}
    for s,n,seed in [('dev',n_dev,28021),('test',n_test,28031)]:
        t=episodes(pools[s],n,np.random.default_rng(seed))
        arrays.update({s+'_'+k:v for k,v in t.items()})
    np.savez_compressed(OUT/'evaluation-tapes.npz',**arrays)
    return {s:{k:arrays[s+'_'+k] for k in ('classes','images','order','target')} for s in ('dev','test')}

def read_eval_tapes():
    a=np.load(OUT/'evaluation-tapes.npz')
    return {s:{k:a[s+'_'+k] for k in ('classes','images','order','target')} for s in ('dev','test')}

def train_tape(pool,seed,steps,batch,out):
    rng=np.random.default_rng(seed+280000)
    k=rng.integers(1,6,size=steps,dtype=np.int8)
    a=episodes(pool,steps*batch,rng)
    a={key:value.reshape((steps,batch)+value.shape[1:]) for key,value in a.items()}
    a['shot']=k
    np.savez_compressed(out/f'tape-seed-{seed}.npz',**a)
    return a

def slice_tape(a,sl):
    return {k:v[sl] for k,v in a.items() if k!='shot'}

def make_input(emb,tape,k,condition='normal'):
    n=len(tape['target']); support=np.empty((n,5*k,37),np.float64)
    q=np.empty((n,1,37),np.float64)
    for j in range(n):
        z=emb[tape['classes'][j,:,None],tape['images'][j,:,:k]].reshape(5*k,32)
        labels=np.repeat(np.arange(5),k)
        # Filter a shared permutation of all 25 positions, preserving identical order among retained examples.
        full=tape['order'][j]
        ids=full[(full%5)<k]
        cls=ids//5;img=ids%5;pick=cls*k+img
        z=z[pick];labels=labels[pick]
        if condition=='reverse':
            z=z[::-1];labels=labels[::-1]
        onehot=np.eye(5)[labels]
        if condition=='zero_labels':onehot[:]=0
        if condition=='permute_labels':onehot=onehot[:,[4,0,1,2,3]]
        support[j]=np.concatenate([z,onehot],axis=1)
        c=int(tape['target'][j])
        q[j,0,:32]=emb[tape['classes'][j,c],tape['images'][j,c,5]]
        q[j,0,32:]=0
    x=np.concatenate([support,q],axis=1)
    target=tape['target'].astype(np.int64)
    if condition=='permute_labels':target=(target+1)%5
    if condition=='query_only':x=q
    return torch.as_tensor(x,dtype=DTYPE),torch.as_tensor(target,dtype=torch.long)

class Attention(nn.Module):
    def __init__(self,c,key=8,value=8):
        super().__init__()
        self.key=nn.Linear(c,key,dtype=DTYPE)
        self.query=nn.Linear(c,key,dtype=DTYPE)
        self.value=nn.Linear(c,value,dtype=DTYPE)
    def forward(self,x,masked=True,trace=False):
        k=self.key(x);q=self.query(x);v=self.value(x)
        score=q@k.transpose(-1,-2)/math.sqrt(k.shape[-1])
        if masked:
            mask=torch.triu(torch.ones(x.shape[1],x.shape[1],dtype=torch.bool),diagonal=1)
            score=score.masked_fill(mask,-torch.inf)
        weight=torch.softmax(score,dim=-1)
        read=weight@v
        y=torch.cat([x,read],dim=-1)
        return (y,{'key':k,'query':q,'value':v,'weight':weight,'read':read}) if trace else y

class DenseTC(nn.Module):
    def __init__(self,c,dilation,filters=4):
        super().__init__();self.dilation=dilation
        self.weight=nn.Parameter(torch.empty(2*filters,c,2,dtype=DTYPE))
        self.bias=nn.Parameter(torch.zeros(2*filters,dtype=DTYPE))
    def forward(self,x):
        z=F.conv1d(F.pad(x.transpose(1,2),(self.dilation,0)),self.weight,self.bias,dilation=self.dilation).transpose(1,2)
        f,g=z.chunk(2,dim=-1)
        return torch.cat([x,torch.tanh(f)*torch.sigmoid(g)],dim=-1)

class MemoryHead(nn.Module):
    def __init__(self,method,seed):
        super().__init__();self.method=method
        c=37
        if method=='lstm':
            self.Wx=nn.Parameter(torch.empty(c,128,dtype=DTYPE))
            self.Wh=nn.Parameter(torch.empty(32,128,dtype=DTYPE))
            self.bias=nn.Parameter(torch.zeros(128,dtype=DTYPE));c=32
        else:
            self.blocks=nn.ModuleList()
            if method in ('attention','snail'):
                self.blocks.append(Attention(c));c+=8
            if method in ('tc','snail'):
                for d in (1,2,4,8,16):
                    self.blocks.append(DenseTC(c,d));c+=4
            if method in ('attention','snail'):
                self.blocks.append(Attention(c));c+=8
        self.output=nn.Linear(c,5,dtype=DTYPE)
        rng=np.random.default_rng(seed)
        with torch.no_grad():
            for name,p in self.named_parameters():
                if name.endswith('bias') or name=='bias':p.zero_()
                else:
                    fan=p.shape[0] if name in ('Wx','Wh') else np.prod(p.shape[1:])
                    scale=.05 if name=='output.weight' else 1/math.sqrt(fan)
                    p.copy_(torch.tensor(rng.normal(0,scale,tuple(p.shape)),dtype=DTYPE))
            if method=='lstm':self.bias[32:64]=1
    def forward(self,x,trace=False,masked=True):
        record={}
        if self.method=='lstm':
            h=x.new_zeros(x.shape[0],32);c=h.clone();hs=[];cs=[];gs=[]
            for t in range(x.shape[1]):
                pre=x[:,t]@self.Wx+h@self.Wh+self.bias
                i,f,g,o=pre.chunk(4,dim=-1)
                i=torch.sigmoid(i);f=torch.sigmoid(f);g=torch.tanh(g);o=torch.sigmoid(o)
                c=f*c+i*g;h=o*torch.tanh(c);hs.append(h)
                if trace:cs.append(c);gs.append(torch.cat([i,f,g,o],dim=-1))
            y=torch.stack(hs,dim=1)
            if trace:record.update(hidden=y,cell=torch.stack(cs,1),gates=torch.stack(gs,1))
        else:
            y=x
            for j,block in enumerate(self.blocks):
                if isinstance(block,Attention) and trace:
                    y,z=block(y,masked=masked,trace=True)
                    record.update({f'block{j}_{k}':v for k,v in z.items()})
                elif isinstance(block,Attention):y=block(y,masked=masked)
                else:y=block(y)
                if trace:record[f'block{j}_output']=y
        logits=self.output(y)
        if trace:return logits,record
        return logits

def spec(model):
    out=[];start=0
    for n,p in model.named_parameters():
        end=start+p.numel();out.append(dict(name=n,shape=list(p.shape),start=start,end=end));start=end
    return out

def flat(model,grad=False):
    return torch.cat([(p.grad if grad else p).reshape(-1) for p in model.parameters()]).detach().numpy().copy()

def assign(model,w):
    at=0
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.as_tensor(w[at:at+p.numel()].reshape(p.shape),dtype=DTYPE));at+=p.numel()

def metric(logits,target):
    z=logits-logits.max(axis=-1,keepdims=True)
    lp=z-np.log(np.exp(z).sum(-1,keepdims=True))
    pred=logits.argmax(-1)
    return dict(accuracy=float(np.mean(pred==target)),cross_entropy=float(-lp[np.arange(len(target)),target].mean()),
                correct=int((pred==target).sum()),episodes=int(len(target)))

@torch.no_grad()
def evaluate(model,emb,tape,k,condition='normal',batch=100):
    ls=[];ts=[]
    for start in range(0,len(tape['target']),batch):
        x,y=make_input(emb,slice_tape(tape,slice(start,start+batch)),k,condition)
        ls.append(model(x)[:,-1].numpy());ts.append(y.numpy())
    logits=np.concatenate(ls);target=np.concatenate(ts)
    return metric(logits,target),logits,target

def train_one(method,seed,emb,tape,eval_tapes,out,steps=1200,batch=32,lr=.002,check_every=100):
    model=MemoryHead(method,seed)
    ps=spec(model);n=ps[-1]['end']
    optimizer=torch.optim.Adam(model.parameters(),lr=lr,betas=(.9,.999),eps=1e-8,
                               weight_decay=0,foreach=False,fused=False)
    weights=np.empty((steps+1,n));gradients=np.empty((steps,n))
    losses=np.empty(steps);gnorm=np.empty(steps);clip=np.empty(steps)
    train_accuracy=np.empty(steps)
    weights[0]=flat(model);checkpoints=[];dev_logits=[];history=[]
    selected=None;selected_step=None;best=-1;start_time=time.time()
    def checkpoint(step):
        nonlocal selected,selected_step,best
        scores=[];logs=[]
        for k in (1,5):
            m,l,y=evaluate(model,emb,eval_tapes['dev'],k)
            scores.append(m);logs.append(l)
        accuracy=(scores[0]['accuracy']+scores[1]['accuracy'])/2
        checkpoints.append(step);dev_logits.append(logs)
        history.append(dict(step=step,dev_1shot=scores[0],dev_5shot=scores[1],selection_accuracy=accuracy))
        if accuracy>best:
            best=accuracy;selected=flat(model);selected_step=step
    checkpoint(0)
    for step in range(steps):
        x,y=make_input(emb,slice_tape(tape,step),int(tape['shot'][step]))
        optimizer.zero_grad(set_to_none=True)
        logits=model(x)[:,-1];loss=F.cross_entropy(logits,y,reduction='mean')
        loss.backward()
        raw=flat(model,True);norm=float(np.linalg.norm(raw))
        coefficient=min(1.,5./(norm+1e-6))
        with torch.no_grad():
            for p in model.parameters():p.grad.mul_(coefficient)
        gradients[step]=raw;gnorm[step]=norm;clip[step]=coefficient
        losses[step]=float(loss.detach());train_accuracy[step]=float((logits.argmax(-1)==y).double().mean())
        optimizer.step();weights[step+1]=flat(model)
        if (step+1)%check_every==0 or step+1==steps:
            checkpoint(step+1)
            print(method,seed,step+1,'loss',round(losses[step],4),'dev',history[-1]['selection_accuracy'],flush=True)
    final=flat(model)
    m=np.concatenate([optimizer.state[p]['exp_avg'].numpy().reshape(-1) for p in model.parameters()])
    v=np.concatenate([optimizer.state[p]['exp_avg_sq'].numpy().reshape(-1) for p in model.parameters()])
    arrays=dict(weights=weights,gradients=gradients,loss=losses,gradient_norm=gnorm,clip_factor=clip,
        training_accuracy=train_accuracy,adam_final_m=m,adam_final_v=v,checkpoint_steps=np.array(checkpoints),
        checkpoint_dev_logits=np.array(dev_logits),selected_parameters=selected,selected_step=np.array(selected_step),
        final_parameters=final)
    evaluations={}
    for stop,w in [('selected',selected),('final',final)]:
        assign(model,w);ev={}
        for split in ('dev','test'):
            for k in (1,5):
                key=f'{split}_{k}shot';mm,ll,yy=evaluate(model,emb,eval_tapes[split],k)
                ev[key]=mm;arrays[f'{stop}_{key}_logits']=ll
        evaluations[stop]=ev
    np.savez_compressed(out/f'{method}-seed-{seed}.npz',**arrays)
    result=dict(method=method,seed=seed,parameters=n,parameter_spec=ps,updates=steps,batch_episodes=batch,
        learning_rate=lr,optimizer='Adam beta=(.9,.999), eps=1e-8, no decay; foreach=False; float64 CPU',
        clip='global raw gradient norm; multiply by min(1,5/(norm+1e-6))',
        selected_step=int(selected_step),selection='Maximum mean of fixed dev 1shot and 5shot accuracies; earliest exact tie',
        history=history,evaluation=evaluations,elapsed_seconds=time.time()-start_time)
    dump(out/f'{method}-seed-{seed}.json',result)
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',nargs='+',type=int,default=[17,29,43])
    ap.add_argument('--methods',nargs='+',default=list(METHODS))
    ap.add_argument('--steps',type=int,default=1200)
    ap.add_argument('--batch',type=int,default=32)
    ap.add_argument('--out',default=None)
    ap.add_argument('--prepare-only',action='store_true')
    a=ap.parse_args();out=Path(a.out) if a.out else OUT;out.mkdir(parents=True,exist_ok=True)
    if not (OUT/'data.npz').exists():emb,pools=prepare_data()
    else:emb,pools=load_data()
    if not (OUT/'evaluation-tapes.npz').exists():ev=save_eval_tapes(pools)
    else:ev=read_eval_tapes()
    protocol=dict(methods=a.methods,seeds=a.seeds,updates_per_model=a.steps,batch_episodes=a.batch,
        source_encoder='prototype seed17, validation-selected step1100; frozen',
        episode='5 distinct classes; 6 distinct images per class; first K support, sixth query for uniform local target',
        training_K='Uniform integer 1..5 per meta-batch, same tape across methods within seed',
        support_order='Uniform random permutation of25 slots, filtered by within-class slot<K; query always last',
        input='32 L2-normalized features plus 5 one-hot local labels; query label is zero vector',
        loss='Mean cross entropy of final query only, averaged over episodes',
        architecture='LSTM32; TC with5 gated dense kernel2 blocks d=1,2,4,8,16 and4new channels each; attention has2 blocks k=v=8; compact SNAIL A-TC-A',
        dtype='float64',evaluation_episodes={'dev':len(ev['dev']['target']),'test':len(ev['test']['target'])},
        updates_at_test=0,hidden_state_reset='every episode')
    dump(out/'protocol.json',protocol)
    if a.prepare_only:return
    results=[]
    for seed in a.seeds:
        tape=train_tape(pools['train'],seed,a.steps,a.batch,out)
        for method in a.methods:
            results.append(train_one(method,seed,emb,tape,ev,out,a.steps,a.batch))
            dump(out/'results.json',dict(protocol=protocol,runs=results))
    print('DONE',len(results),'models',sum(r['updates'] for r in results),'updates',flush=True)

if __name__=='__main__':main()
