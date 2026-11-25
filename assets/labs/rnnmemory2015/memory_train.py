"""Train two explicit recurrent networks on the lecture's add/hold/reset/read task."""
from pathlib import Path
import argparse, json, math, time
import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training'
CONFIG=dict(data_seed=20261121,model_seed=17,batch_seed=29,steps=2000,batch_size=64,hidden=16,
    learning_rate=.003,betas=[.9,.999],eps=1e-8,clip_norm=1.,dtype="float64",train_count=2048,
    validation_count=256,test_count=512,train_length=9,long_length=36,long_count=256,
    evaluation_every=50,
    task="x=(value, command, read); command+1 adds,0 holds,-1 resets; output=read*memory.",
    parameterization="Explicit single-bias tanh RNN and standard tanh LSTM; gate order i,f,g,o; zero initial states.",
    loss="Mean squared error over all batch and time positions; report read-only and hold-only RMSE separately.")
def dump(path,d):path.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def target(X):
    c=np.zeros(len(X));Y=np.empty(X.shape[:2]);C=np.empty_like(Y)
    for t in range(X.shape[1]):
        c=np.where(X[:,t,1]==-1,0.,np.where(X[:,t,1]==1,c+X[:,t,0],c))
        C[:,t]=c;Y[:,t]=c*X[:,t,2]
    return Y,C
def prepare():
    CONFIG['selection']=f"Minimum validation MSE among initial and every {CONFIG['evaluation_every']} post-update checkpoints."
    OUT.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(CONFIG['data_seed']);data={}
    for name,n,T in [('train',CONFIG['train_count'],CONFIG['train_length']),('validation',CONFIG['validation_count'],CONFIG['train_length']),('test',CONFIG['test_count'],CONFIG['train_length']),('long',CONFIG['long_count'],CONFIG['long_length'])]:
        X=np.empty((n,T,3));X[:,:,0]=rng.uniform(-.5,.5,(n,T))
        X[:,:,1]=rng.choice([-1.,0.,1.],(n,T),p=[.1,.55,.35])
        X[:,:,2]=(rng.uniform(size=(n,T))<.4);X[:,-1,2]=1.
        y,c=target(X);data.update({name+'_X':X,name+'_Y':y,name+'_C':c})
    for T in [2,4,9,18,36,72]:
        X=np.zeros((128,T,3));X[:,:,0]=rng.uniform(-.5,.5,(128,T));X[:,0,1]=1;X[:,-1,2]=1
        y,c=target(X);data.update({f'delay{T}_X':X,f'delay{T}_Y':y,f'delay{T}_C':c})
    batches=np.random.default_rng(CONFIG['batch_seed']).integers(0,CONFIG['train_count'],(CONFIG['steps'],CONFIG['batch_size']))
    np.savez_compressed(OUT/'data.npz',**data);np.savez_compressed(OUT/'batches.npz',indices=batches)
    dump(OUT/'config.json',CONFIG)
    print(json.dumps({"data_splits":[k[:-2] for k in data if k.endswith('_X')],"batches":list(batches.shape)}),flush=True)
    return data,batches
class MemoryModel(nn.Module):
    def __init__(self,kind,hidden=16,seed=17):
        super().__init__();self.kind=kind;self.hidden=hidden
        G=4 if kind=='lstm' else 1;rng=np.random.default_rng(seed)
        self.W=nn.Parameter(torch.tensor(rng.normal(0,1/math.sqrt(3),(G*hidden,3)),dtype=torch.float64))
        self.U=nn.Parameter(torch.tensor(rng.normal(0,1/math.sqrt(hidden),(G*hidden,hidden)),dtype=torch.float64))
        b=np.zeros(G*hidden)
        if kind=='lstm':b[hidden:2*hidden]=1.
        self.b=nn.Parameter(torch.tensor(b,dtype=torch.float64))
        hr=np.random.default_rng(seed+100)
        self.v=nn.Parameter(torch.tensor(hr.normal(0,1/math.sqrt(hidden),hidden),dtype=torch.float64))
        self.by=nn.Parameter(torch.zeros((),dtype=torch.float64))
    def forward(self,X,return_states=False):
        h=torch.zeros((len(X),self.hidden),dtype=X.dtype);c=torch.zeros_like(h);ys=[];hs=[];cs=[];gs=[]
        for t in range(X.shape[1]):
            z=X[:,t]@self.W.T+h@self.U.T+self.b
            if self.kind=='lstm':
                zi,zf,zg,zo=z.chunk(4,dim=-1);i=zi.sigmoid();f=zf.sigmoid();g=zg.tanh();o=zo.sigmoid()
                c=f*c+i*g;h=o*c.tanh()
                if return_states:gs.append(torch.stack([i,f,g,o],dim=1));cs.append(c)
            else:h=z.tanh()
            ys.append(h@self.v+self.by)
            if return_states:hs.append(h)
        y=torch.stack(ys,dim=1)
        if not return_states:return y
        states={'hidden':torch.stack(hs,dim=1)}
        if self.kind=='lstm':states.update(cell=torch.stack(cs,dim=1),gates=torch.stack(gs,dim=1))
        return y,states
def metrics(pred,Y,X):
    err=(pred-Y)**2;read=X[:,:,2]==1
    return dict(mse=float(err.mean()),rmse=float(np.sqrt(err.mean())),
        read_rmse=float(np.sqrt(err[read].mean())),closed_rmse=float(np.sqrt(err[~read].mean())) if (~read).any() else None,
        final_rmse=float(np.sqrt(err[:,-1].mean())),count=len(X),steps=X.shape[1],read_positions=int(read.sum()))
@torch.no_grad()
def predict(model,X):
    return np.concatenate([model(torch.as_tensor(X[i:i+128])).numpy() for i in range(0,len(X),128)])
def save_checkpoint(path,m,opt,step):torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),step=step,kind=m.kind,hidden=m.hidden),path)
def load_model(kind,checkpoint='best'):
    d=torch.load(OUT/kind/(checkpoint+'.pt'),map_location='cpu',weights_only=False)
    m=MemoryModel(kind,d['hidden']);m.load_state_dict(d['model']);return m,d
def evaluate(kind):
    d=np.load(OUT/'data.npz');res={};preds={}
    for ck in ['initial','best','last']:
        m,state=load_model(kind,ck);res[ck]={'step':state['step'],'splits':{}}
        for split in [k[:-2] for k in d.files if k.endswith('_X')]:
            X=d[split+'_X'];Y=d[split+'_Y'];p=predict(m,X);preds[ck+'_'+split]=p
            res[ck]['splits'][split]=metrics(p,Y,X)
    np.savez_compressed(OUT/kind/'predictions.npz',**preds)
    dump(OUT/kind/'results.json',res);return res
def train(kind):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    data=np.load(OUT/'data.npz');batches=np.load(OUT/'batches.npz')['indices'];folder=OUT/kind;folder.mkdir(exist_ok=True)
    m=MemoryModel(kind,CONFIG['hidden'],CONFIG['model_seed']);opt=torch.optim.Adam(m.parameters(),lr=CONFIG['learning_rate'],
        betas=tuple(CONFIG['betas']),eps=CONFIG['eps'],foreach=False)
    save_checkpoint(folder/'initial.pt',m,opt,0);save_checkpoint(folder/'best.pt',m,opt,0)
    X=torch.as_tensor(data['train_X']);Y=torch.as_tensor(data['train_Y']);VX=data['validation_X'];VY=data['validation_Y']
    initial=metrics(predict(m,VX),VY,VX);best=initial['mse'];best_step=0;hist=[dict(step=0,validation=initial)]
    losses=[];norms=[];started=time.time()
    for step,ix in enumerate(batches,1):
        opt.zero_grad();out=m(X[ix]);loss=((out-Y[ix])**2).mean();loss.backward()
        raw={n:p.grad.detach().numpy().copy() for n,p in m.named_parameters()} if step==1 else None
        gn=float(torch.nn.utils.clip_grad_norm_(m.parameters(),CONFIG['clip_norm'],foreach=False))
        if step==1:
            first=dict(indices=ix,prediction_before=out.detach().numpy(),target=Y[ix].numpy())
            for n,p in m.named_parameters():first['before_'+n]=p.detach().numpy().copy();first['gradient_raw_'+n]=raw[n];first['gradient_clipped_'+n]=p.grad.detach().numpy().copy()
        opt.step();losses.append(float(loss.detach()));norms.append(gn)
        if step==1:
            for n,p in m.named_parameters():
                first['after_'+n]=p.detach().numpy().copy();first['exp_avg_'+n]=opt.state[p]['exp_avg'].numpy().copy();first['exp_avg_sq_'+n]=opt.state[p]['exp_avg_sq'].numpy().copy()
            np.savez_compressed(folder/'first_update.npz',**first);dump(folder/'first_update.json',dict(loss=losses[-1],gradient_norm=gn,clip_scale=min(1.,CONFIG['clip_norm']/(gn+1e-6)),adam_step=1))
            save_checkpoint(folder/'step1.pt',m,opt,1)
        if step%CONFIG['evaluation_every']==0:
            v=metrics(predict(m,VX),VY,VX);row=dict(step=step,batch_loss_before_update=losses[-1],gradient_norm=gn,validation=v)
            hist.append(row)
            if v['mse']<best:best=v['mse'];best_step=step;save_checkpoint(folder/'best.pt',m,opt,step)
            if step%250==0:print(json.dumps(dict(kind=kind,step=step,val_rmse=v['rmse'],best_step=best_step,elapsed=round(time.time()-started,2))),flush=True)
    save_checkpoint(folder/'last.pt',m,opt,len(batches));np.savez_compressed(folder/'training_trace.npz',batch_loss=losses,gradient_norm=norms)
    dump(folder/'history.json',hist);dump(folder/'config.json',dict(**CONFIG,kind=kind,parameter_count=sum(p.numel() for p in m.parameters()),best_step=best_step))
    result=evaluate(kind);print(json.dumps(dict(kind=kind,best_step=best_step,best=result['best']['splits']['test'],long=result['best']['splits']['long'])),flush=True)
def diagnostics():
    data=np.load(OUT/'data.npz');summary={}
    for kind in ['rnn','lstm']:
        m,_=load_model(kind);arrays={};meta={}
        for split in ['test','long','delay9','delay36','delay72']:
            X=torch.tensor(data[split+'_X'][:8],requires_grad=True)
            pred,states=m(X,True);grad=torch.autograd.grad(pred[:,-1].sum(),X)[0]
            arrays[split+'_prediction']=pred.detach().numpy();arrays[split+'_input_gradient']=grad.detach().numpy()
            for key,v in states.items():arrays[split+'_'+key]=v.detach().numpy()
            meta[split]=dict(rows=list(range(8)),target="sum of final predictions, one independent output per sequence",
                final_prediction=pred[:,-1].detach().tolist(),final_target=data[split+'_Y'][:8,-1].tolist())
        np.savez_compressed(OUT/kind/'diagnostics.npz',**arrays);dump(OUT/kind/'diagnostics.json',meta)
    print("diagnostics complete",flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['prepare','train','evaluate','diagnostics']);a.add_argument('--kind',choices=['rnn','lstm']);a.add_argument('--out',type=Path);a.add_argument('--config',type=Path);args=a.parse_args()
    if args.out is not None:OUT=args.out.resolve()
    if args.config is not None:CONFIG.update(json.loads(args.config.read_text(encoding='utf-8')))
    elif args.action!='prepare' and (OUT/'config.json').exists():CONFIG.update(json.loads((OUT/'config.json').read_text(encoding='utf-8')))
    if args.action=='prepare':prepare()
    elif args.action=='train':train(args.kind)
    elif args.action=='evaluate':evaluate(args.kind)
    else:diagnostics()
