"""Learn reverse-bit episodes with a sigmoid RNN and four differentiable stacks.
This is a self-contained teaching adaptation of Joulin & Mikolov (2015).
Every stack action is learned from answer cross-entropy; no action labels.
"""
from pathlib import Path
import argparse,json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
try: torch.set_num_interop_threads(1)
except RuntimeError: pass
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/output/attention-stack-2018'

def dump(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

class ReverseNet(nn.Module):
    def __init__(self,kind,hidden=48,stacks=4,depth=64,topk=2):
        super().__init__()
        self.kind,self.hidden,self.stacks,self.depth,self.topk=kind,hidden,stacks,depth,topk
        self.x=nn.Linear(4,hidden)
        self.r=nn.Linear(hidden,hidden,bias=False)
        if kind=='stack':
            self.read=nn.Linear(stacks*topk,hidden,bias=False)
            self.action=nn.Linear(hidden,stacks*3)
            self.push=nn.Linear(hidden,stacks)
        self.out=nn.Linear(hidden,2)
    def forward(self,tokens,trace=False):
        x=F.one_hot(tokens,4).to(self.x.weight.dtype)
        b,t,_=x.shape
        h=x.new_zeros(b,self.hidden)
        stack=x.new_full((b,self.stacks,self.depth),-1.)
        logits=[]; states=[]; actions=[]; pushes=[]; tops=[]; memories=[]
        for i in range(t):
            pre=self.x(x[:,i])+self.r(h)
            if self.kind=='stack': pre=pre+self.read(stack[:,:,:self.topk].reshape(b,-1))
            h=torch.sigmoid(pre)
            logits.append(self.out(h))
            if trace: states.append(h)
            if self.kind=='stack':
                a=torch.softmax(self.action(h).reshape(b,self.stacks,3),dim=-1)
                v=torch.sigmoid(self.push(h))
                if trace: tops.append(stack[:,:,:self.topk]);actions.append(a);pushes.append(v)
                pushed=torch.cat((v[:,:,None],stack[:,:,:-1]),dim=-1)
                popped=torch.cat((stack[:,:,1:],stack.new_full((b,self.stacks,1),-1.)),dim=-1)
                stack=a[:,:,0,None]*pushed+a[:,:,1,None]*popped+a[:,:,2,None]*stack
                if trace: memories.append(stack)
        z=torch.stack(logits,dim=1)
        tr={}
        if trace:
            tr['hidden']=torch.stack(states,dim=1)
            if self.kind=='stack':
                tr.update(action=torch.stack(actions,dim=1),push=torch.stack(pushes,dim=1),
                          old_top=torch.stack(tops,dim=1),memory=torch.stack(memories,dim=1))
        return z,tr

def episode(bits):
    b,l=bits.shape
    x=np.full((b,2*l),3,dtype=np.int64)
    x[:,:l]=bits;x[:,l]=2
    y=bits[:,::-1].copy()
    return x,y

def fixed_data():
    BASE.mkdir(parents=True,exist_ok=True)
    path=BASE/'inputs.npz'
    if path.exists(): return dict(np.load(path))
    d={}
    for tag,lengths,n,seed in [('dev',range(2,9),64,31017),('test',[2,4,8,12,16,24,32],256,41017)]:
        for l in lengths:
            rng=np.random.default_rng(seed+l)
            bits=rng.integers(0,2,(n,l),dtype=np.int64)
            x,y=episode(bits)
            d[f'{tag}_L{l}_input']=x;d[f'{tag}_L{l}_target']=y
    np.savez_compressed(path,**d)
    return d

def layout(net):
    a=[];offset=0
    for n,p in net.named_parameters():
        a.append(dict(name=n,shape=list(p.shape),start=offset,end=offset+p.numel()))
        offset+=p.numel()
    return a
def flat(net): return torch.cat([p.detach().reshape(-1) for p in net.parameters()]).cpu().numpy().copy()
def loadflat(net,v):
    k=0
    with torch.no_grad():
        for p in net.parameters():
            n=p.numel();p.copy_(torch.as_tensor(v[k:k+n]).view_as(p));k+=n
def gradflat(net): return torch.cat([p.grad.detach().reshape(-1) for p in net.parameters()]).cpu().numpy().copy()
def optflat(net,opt,key):
    return torch.cat([opt.state[p][key].detach().reshape(-1) for p in net.parameters()]).cpu().numpy().copy()
def metrics(z,y):
    z=z.astype(np.float64);z=z-z.max(-1,keepdims=True)
    lp=z-np.log(np.exp(z).sum(-1,keepdims=True))
    ce=-np.take_along_axis(lp,y[:,:,None],-1)[:,:,0].mean()
    pred=z.argmax(-1);correct=pred==y
    return dict(ce=float(ce),bit_accuracy=float(correct.mean()),sequence_accuracy=float(correct.all(1).mean()),
                sequences=len(y),bits=int(y.size),correct_bits=int(correct.sum()),correct_sequences=int(correct.all(1).sum()))

@torch.no_grad()
def eval_set(net,data,tag,trace=False):
    out={};agg=[]
    lengths=range(2,9) if tag=='dev' else [2,4,8,12,16,24,32]
    for l in lengths:
        x=data[f'{tag}_L{l}_input'];y=data[f'{tag}_L{l}_target']
        z,_=net(torch.as_tensor(x))
        z=z[:,l:].numpy()
        m=metrics(z,y);out[str(l)]=m;agg.append(m['ce'])
    # Equal weight per sequence length, each length has the same number of episodes.
    return dict(mean_length_ce=float(np.mean(agg)),lengths=out)

def train(kind,seed,steps=1500,outdir=None,hidden=48):
    outdir=Path(outdir) if outdir else BASE
    outdir.mkdir(parents=True,exist_ok=True)
    stem=f'{kind}-seed{seed}'
    if (outdir/f'{stem}.json').exists():
        return json.loads((outdir/f'{stem}.json').read_text(encoding='utf-8'))
    data=fixed_data();torch.manual_seed(seed)
    net=ReverseNet(kind,hidden=hidden);opt=torch.optim.Adam(net.parameters(),lr=.003)
    rng=np.random.default_rng(seed+17000)
    arrays={'initial_parameters':flat(net)}
    h=[dict(step=0,**eval_set(net,data,'dev'))]
    saves=[flat(net)];save_steps=[0]
    best_ce=h[0]['mean_length_ce'];selected=saves[0].copy();best_step=0
    losses=[];norms=[];train_lengths=[];train_bits=[]
    start=time.perf_counter()
    for step in range(1,steps+1):
        l=int(rng.integers(2,9));bits=rng.integers(0,2,(32,l),dtype=np.int64)
        x,y=episode(bits)
        opt.zero_grad(set_to_none=True)
        before=flat(net) if step==1 else None
        z,tr=net(torch.as_tensor(x),trace=step==1)
        loss=F.cross_entropy(z[:,l:].reshape(-1,2),torch.as_tensor(y).reshape(-1))
        loss.backward()
        if step==1:
            arrays.update(first_input=x,first_target=y,first_before=before,first_logits=z.detach().numpy(),
                          first_raw_gradient=gradflat(net))
            for k,v in tr.items():arrays['first_'+k]=v.detach().numpy()
        norm=nn.utils.clip_grad_norm_(net.parameters(),5.)
        if step==1:arrays['first_clipped_gradient']=gradflat(net)
        opt.step()
        if step==1:
            arrays.update(first_after=flat(net),first_adam_m=optflat(net,opt,'exp_avg'),first_adam_v=optflat(net,opt,'exp_avg_sq'))
        losses.append(float(loss.detach()));norms.append(float(norm));train_lengths.append(l)
        padded=np.full((32,8),-1,dtype=np.int8);padded[:,:l]=bits;train_bits.append(padded)
        if step%100==0 or step==steps:
            m=eval_set(net,data,'dev');h.append(dict(step=step,**m));saves.append(flat(net));save_steps.append(step)
            if m['mean_length_ce']<best_ce:
                best_ce=m['mean_length_ce'];selected=flat(net);best_step=step
    final=flat(net);final_test=eval_set(net,data,'test')
    loadflat(net,selected)
    selected_test=eval_set(net,data,'test')
    arrays.update(selected_parameters=selected,final_parameters=final,checkpoint_parameters=np.stack(saves),
                  checkpoint_steps=np.array(save_steps),train_losses=np.array(losses),train_gradient_norms=np.array(norms),
                  train_lengths=np.array(train_lengths),train_bits=np.stack(train_bits))
    with torch.no_grad():
        for tag,lengths in [('dev',range(2,9)),('test',[2,4,8,12,16,24,32])]:
            for l in lengths:
                x=torch.as_tensor(data[f'{tag}_L{l}_input'])
                z,_=net(x);arrays[f'{tag}_L{l}_logits']=z[:,l:].numpy()
                if tag=='test':
                    zz,tr=net(x[:8],trace=True)
                    arrays[f'trace_L{l}_logits']=zz.numpy()
                    for k,v in tr.items():arrays[f'trace_L{l}_{k}']=v.numpy()
        loadflat(net,final)
        for l in [2,4,8,12,16,24,32]:
            z,_=net(torch.as_tensor(data[f'test_L{l}_input']))
            arrays[f'final_test_L{l}_logits']=z[:,l:].numpy()
    np.savez_compressed(outdir/f'{stem}.npz',**arrays)
    result=dict(kind=kind,seed=seed,steps=steps,selected_step=best_step,parameter_count=sum(p.numel() for p in net.parameters()),
                layout=layout(net),history=h,selected_test=selected_test,final_test=final_test,
                elapsed_seconds=time.perf_counter()-start,arrays=str((outdir/f'{stem}.npz').relative_to(ROOT)).replace('\\','/'),
                protocol=dict(hidden=hidden,stacks=4 if kind=='stack' else 0,depth=64,topk=2,optimizer='Adam',
                              lr=.003,batch_size=32,global_gradient_clip=5,train_lengths=[2,8],
                              train_loss='mean token cross-entropy on reverse-output positions',
                              selection='minimum equal-length mean dev CE; first minimum retained',
                              empty_value=-1,controller='sigmoid; recurrent R retained in both models',
                              tokens={'0':0,'1':1,'delimiter':2,'blank':3}))
    dump(outdir/f'{stem}.json',result)
    print(json.dumps({k:result[k] for k in ['kind','seed','steps','selected_step','parameter_count','elapsed_seconds']}|
                     {'test_bit':{k:v['bit_accuracy'] for k,v in selected_test['lengths'].items()},
                      'test_sequence':{k:v['sequence_accuracy'] for k,v in selected_test['lengths'].items()}}),flush=True)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=1500);ap.add_argument('--seed',type=int)
    a=ap.parse_args()
    runs=[]
    for seed in ([a.seed] if a.seed is not None else [11,29,47]):
        for kind in ['rnn','stack']:
            runs.append(train(kind,seed,a.steps))
            dump(BASE/'results.json',dict(experiment='learned reverse-bit episodes',runs=runs,updates=sum(x['steps'] for x in runs),
                 supervision='reversed bits only; actions and pushed values learned',
                 independence='seed-specific independent model initialization; shared sampled training episodes across architecture',
                 comparison='same hidden width; external-stack controller adds parameters; parameter counts reported',
                 evaluation='fixed independently drawn bit strings per length; short finite alphabets can recur across samples',
                 source='https://arxiv.org/abs/1503.01007v4',
                 adaptation='episode reset, 2–8 train lengths, four stacks, Adam, retained recurrent R; distinct from original paper streams'))
if __name__=='__main__':main()
