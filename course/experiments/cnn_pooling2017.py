"""Executed companion experiments for the 2017 CNN/Pooling lecture."""
from pathlib import Path
import json, math, time, platform
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
BASE='20261115-twentythird-basic-structure2-2017'
OUT=Path('sources/experiments'); OUT.mkdir(parents=True,exist_ok=True)
MOTIFS=np.array([[1,-1,1,-1,1],[1,1,-1,-1,1]],dtype=np.float32)

def translation_data(n,seed,lo,hi):
    r=np.random.default_rng(seed)
    y=np.arange(n,dtype=np.int64)%2; r.shuffle(y)
    x=r.normal(0,.15,(n,1,64)).astype(np.float32)
    p=r.integers(lo,hi+1,n); amps=r.uniform(.8,1.2,n).astype(np.float32)
    for i in range(n): x[i,0,p[i]:p[i]+5]+=amps[i]*MOTIFS[y[i]]
    return x,y,p

def position_data(pairs,seed):
    r=np.random.default_rng(seed)
    x=np.zeros((pairs*2,1,64),np.float32); y=np.tile([0,1],pairs).astype(np.int64)
    p=r.integers(4,21,pairs); a=r.uniform(.8,1.2,pairs); motif=r.integers(0,2,pairs)
    for j in range(pairs):
        x[2*j,0,p[j]:p[j]+5]=a[j]*MOTIFS[motif[j]]
        x[2*j+1,0,p[j]+32:p[j]+37]=a[j]*MOTIFS[motif[j]]
    return x,y,np.repeat(p,2)+np.tile([0,32],pairs)

def vocabulary_data(repeats,seed):
    starts=np.tile([1,2,4,5],repeats)
    r=np.random.default_rng(seed); r.shuffle(starts)
    x=np.zeros((len(starts),8,2),np.float32)
    for i,a in enumerate(starts): x[i,a,0]=1; x[i,a+1,1]=1
    return x,(starts>=4).astype(np.int64),starts

class Model(nn.Module):
    def __init__(self,kind):
        super().__init__(); self.kind=kind
        if kind=='dense':
            self.w1=nn.Linear(64,16); self.head=nn.Linear(16,2)
        elif kind=='local_global':
            self.weight=nn.Parameter(torch.empty(60,8,5))
            self.bias=nn.Parameter(torch.empty(60,8))
            nn.init.uniform_(self.weight,-1/math.sqrt(5),1/math.sqrt(5))
            nn.init.uniform_(self.bias,-1/math.sqrt(5),1/math.sqrt(5))
            self.head=nn.Linear(8,2)
        elif kind in ('shared_global','shared_flatten'):
            self.conv=nn.Conv1d(1,8,5)
            self.head=nn.Linear(8 if kind=='shared_global' else 480,2)
        elif kind=='vocab_channels':
            self.conv=nn.Conv1d(8,8,2); self.head=nn.Linear(8,2)
        elif kind=='vocab_axis_pool':
            self.conv=nn.Conv2d(1,8,(2,2)); self.head=nn.Linear(8,2)
        else: raise ValueError(kind)
    def features(self,x):
        k=self.kind
        if k=='dense': return F.relu(self.w1(x.flatten(1)))
        if k=='local_global':
            patches=x[:,0,:].unfold(1,5,1)
            a=F.relu(torch.einsum('bpk,pfk->bfp',patches,self.weight)+self.bias.T[None])
            return a.amax(2)
        if k=='shared_global': return F.relu(self.conv(x)).amax(2)
        if k=='shared_flatten': return F.relu(self.conv(x)).flatten(1)
        if k=='vocab_channels': return F.relu(self.conv(x)).squeeze(2)
        return F.relu(self.conv(x[:,None])).flatten(2).amax(2)
    def forward(self,x): return self.head(self.features(x))

def metrics(logits,y):
    l=F.cross_entropy(logits,y).item()
    return {'ce':l,'accuracy':(logits.argmax(1)==y).float().mean().item()}

def main():
    start=time.time(); data={}
    for split,n,seed,lo,hi in [('train',1024,111,4,20),('validation',256,112,4,20),('test_iid',512,113,4,20),('test_shifted',512,114,36,52)]:
        for suffix,a in zip(['x','y','position'],translation_data(n,seed,lo,hi)): data['translation__'+split+'__'+suffix]=a
    for split,n,seed in [('train',256,211),('validation',128,212),('test',256,213)]:
        for suffix,a in zip(['x','y','position'],position_data(n,seed)): data['position__'+split+'__'+suffix]=a
    for split,n,seed in [('train',128,311),('validation',16,312),('test',16,313)]:
        for suffix,a in zip(['x','y','position'],vocabulary_data(n,seed)): data['vocabulary__'+split+'__'+suffix]=a
    np.savez_compressed(OUT/(BASE+'-data.npz'),**data)
    tensors={k:torch.from_numpy(v) for k,v in data.items() if k.endswith('__x') or k.endswith('__y')}
    states={}; runs=[]
    designs=[('translation',['dense','local_global','shared_global'],600),
             ('position',['shared_global','shared_flatten'],600),
             ('vocabulary',['vocab_channels','vocab_axis_pool'],300)]
    for task,kinds,steps in designs:
        splits=['train','validation','test_iid','test_shifted'] if task=='translation' else ['train','validation','test']
        tx=tensors[task+'__train__x']; ty=tensors[task+'__train__y']
        for seed in [7,19,43]:
            for kind in kinds:
                rid=f'{task}-{kind}-seed{seed}'
                torch.manual_seed(seed); m=Model(kind)
                opt=torch.optim.SGD(m.parameters(),lr=.03,momentum=.9)
                batches=np.random.default_rng(seed+9000)
                checkpoints=sorted(set([0,1,50,100,200,steps]+([400] if steps>=400 else [])))
                logs=[]; best=None
                def checkpoint(step):
                    nonlocal best
                    m.eval(); row={'step':step,'metrics':{},'state_prefix':rid+f'__c{step}__'}
                    for name,v in m.state_dict().items(): states[row['state_prefix']+name]=v.detach().numpy().copy()
                    with torch.no_grad():
                        for split in splits:
                            z=m(tensors[task+'__'+split+'__x'])
                            row['metrics'][split]=metrics(z,tensors[task+'__'+split+'__y'])
                            states[row['state_prefix']+'logits__'+split]=z.numpy().copy()
                    logs.append(row)
                    if best is None or row['metrics']['validation']['ce']<best['metrics']['validation']['ce']: best=row
                    m.train()
                checkpoint(0)
                first={}
                for step in range(1,steps+1):
                    idx=batches.integers(0,len(tx),64)
                    opt.zero_grad(set_to_none=True); logits=m(tx[idx]); loss=F.cross_entropy(logits,ty[idx]); loss.backward()
                    if step==1:
                        first={'loss':loss.item(),'batch_key':rid+'__first_batch','gradient_prefix':rid+'__first_grad__'}
                        states[first['batch_key']]=idx
                        for name,p in m.named_parameters(): states[first['gradient_prefix']+name]=p.grad.detach().numpy().copy()
                    opt.step()
                    if step in checkpoints: checkpoint(step)
                row={'id':rid,'task':task,'architecture':kind,'seed':seed,'parameters':sum(p.numel() for p in m.parameters()),
                     'steps':steps,'batch_size':64,'optimizer':{'name':'SGD','lr':.03,'momentum':.9,'weight_decay':0},
                     'first_step':first,'checkpoints':logs,'selected_step':best['step'],'selected':best['metrics'],
                     'final':logs[-1]['metrics']}
                if task=='position':
                    with torch.no_grad():
                        f=m.features(tensors['position__test__x'])
                        row['paired_feature_max_difference']=(f[::2]-f[1::2]).abs().max().item()
                if task=='vocabulary':
                    with torch.no_grad():
                        f=m.features(torch.from_numpy(vocabulary_data(1,1)[0]))
                        row['all_pattern_feature_range']=(f.amax(0)-f.amin(0)).abs().max().item()
                runs.append(row)
                print(json.dumps({k:row[k] for k in ['id','parameters','selected_step','selected']},ensure_ascii=False),flush=True)
    # Hand calculations used in the lesson, independent of the training tasks.
    x=torch.tensor([[[1.,2.,-1.,0.,3.]]],dtype=torch.float64,requires_grad=True)
    w=torch.tensor([[[2.,-1.,.5]]],dtype=torch.float64,requires_grad=True)
    z=F.conv1d(x,w); loss=(z*z).sum()/2; loss.backward()
    mech={'cross_correlation':{'x':x.detach().tolist(),'w':w.detach().tolist(),'output':z.detach().tolist(),
                              'loss':loss.item(),'dx':x.grad.tolist(),'dw':w.grad.tolist()}}
    pool_x=torch.tensor([1.,-2.,3.,0.],dtype=torch.float64)
    pools={}
    for name,fn in [('max',lambda a:a.max()),('average',lambda a:a.mean()),('lecture_l2',lambda a:a.square().sum().sqrt()/a.numel()),
                    ('rms',lambda a:a.square().mean().sqrt()),('l2_norm',lambda a:a.square().sum().sqrt())]:
        a=pool_x.clone().requires_grad_(); v=fn(a); v.backward(); pools[name]={'value':v.item(),'gradient':a.grad.tolist()}
    mech['pooling']={'input':pool_x.tolist(),'operators':pools}
    s=np.array([.8,.3,-.2,.1,-1.]); value=.6; a=np.array([.7,.2,.1])
    push=np.r_[value,s[:-1]]; pop=np.r_[s[1:],-1.]
    mech['stack']={'old':s.tolist(),'push_value':value,'weights_push_pop_nothing':a.tolist(),'push_candidate':push.tolist(),
                   'pop_candidate':pop.tolist(),'nothing_candidate':s.tolist(),'next':(a[0]*push+a[1]*pop+a[2]*s).tolist()}
    stack=np.array([.8,.3,-.2,.1,-1.]); trace=[stack.copy().tolist()]
    for _ in range(8):
        stack=.8*np.r_[.6,stack[:-1]]+.1*np.r_[stack[1:],-1.]+.1*stack
        trace.append(stack.copy().tolist())
        stack=.1*np.r_[.6,stack[:-1]]+.8*np.r_[stack[1:],-1.]+.1*stack
        trace.append(stack.copy().tolist())
    mech['stack_soft_push_pop_trace']=trace
    q=torch.linspace(-2,2,9,dtype=torch.float64)
    branches=torch.stack([q+1,-2*q-.5,.3*q-.8],dim=1)
    mech['maxout']={'x':q.tolist(),'branches':branches.tolist(),'maximum':branches.max(1).values.tolist(),'active':branches.max(1).indices.tolist()}
    mech['output_sizes']=[{'n':n,'kernel':k,'stride':s,'padding_each_side':p,'valid_formula':math.floor((n+2*p-k)/s)+1,
                           'tf_same_output':math.ceil(n/s)} for n,k,s,p in [(7,3,1,0),(7,3,2,0),(7,3,3,0),(7,3,2,1),(6,3,2,1),(5,5,1,2),(5,5,1,4)]]
    # CNN shape trace matching the 2017 TA architecture, without a training run.
    torch.manual_seed(101)
    classic=nn.Sequential(nn.Conv2d(1,32,5,padding=2),nn.ReLU(),nn.MaxPool2d(2),
                          nn.Conv2d(32,64,5,padding=2),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),
                          nn.Linear(7*7*64,1024),nn.ReLU(),nn.Linear(1024,10))
    h=torch.zeros(2,1,28,28); shape=[{'layer':'input','shape':list(h.shape),'parameters':0}]
    with torch.no_grad():
        for layer in classic:
            h=layer(h); shape.append({'layer':type(layer).__name__,'shape':list(h.shape),'parameters':sum(p.numel() for p in layer.parameters())})
    mech['ta_cnn_shape_trace']=shape
    mech['ta_cnn_parameters']=sum(p.numel() for p in classic.parameters())
    np.savez_compressed(OUT/(BASE+'-models.npz'),**states)
    result={'id':BASE,'created_at':'2026-11-15','runtime':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','threads':2},
        'protocol':{'seeds':[7,19,43],'selection':'lowest validation CE among prespecified checkpoints; test sets never select checkpoints',
                    'translation_train_positions':[4,20],'translation_shifted_positions':[36,52],
                    'translation_noise_std':.15,'translation_amplitude_range':[.8,1.2],'position_pairs':'same motif and amplitude, shifted exactly32 with zero background',
                    'vocabulary':'four finite patterns; measure representational aliasing and fitting, no out-of-pattern generalization claim',
                    'runs_fixed_before_execution':21,'updates_fixed_before_execution':10800},
        'data_path':str(OUT/(BASE+'-data.npz')).replace('\\','/'),'model_archive_path':str(OUT/(BASE+'-models.npz')).replace('\\','/'),
        'runs':runs,'mechanisms':mech,'model_count':len(runs),'updates':sum(r['steps'] for r in runs),'elapsed_seconds':time.time()-start}
    (OUT/(BASE+'-results.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'completed':len(runs),'updates':result['updates'],'elapsed_seconds':result['elapsed_seconds'],
                      'mechanisms':mech,'result_path':str(OUT/(BASE+'-results.json'))},ensure_ascii=False),flush=True)
if __name__=='__main__': main()
