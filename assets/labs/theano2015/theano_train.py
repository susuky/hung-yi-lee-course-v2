"""Theano 2015 examples: current Python 3 reproductions.
XOR follows the original 2-2-1 sigmoid/BCE/SGD .01 update order.
Miku and adding use the explicit modern configurations saved in config.json.
"""
from pathlib import Path
import argparse,json,time,shutil
import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parent
torch.set_num_threads(2)

def js(path,obj):
    def conv(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,dict):return {k:conv(x) for k,x in v.items()}
        if isinstance(v,(list,tuple)):return [conv(x) for x in v]
        return v
    path.write_text(json.dumps(conv(obj),ensure_ascii=False,indent=2),encoding='utf-8')

def snap(path,model,opt,step):
    torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'step':step},path)

def run_xor():
    out=ROOT/'training-xor';out.mkdir(exist_ok=True)
    rng=np.random.RandomState(17)
    w1=rng.randn(2);b1=rng.randn(1)[0];w2=rng.randn(2);b2=rng.randn(1)[0]
    W=np.stack([w1,w2]);bh=np.array([b1,b2]);v=rng.randn(2);bo=rng.randn(1)[0]
    X=np.array([[0.,0.],[0.,1.],[1.,0.],[1.,1.]]);Y=np.array([0.,1.,1.,0.])
    eta=.01;epochs=100000;history=[];first=[]
    sigmoid=lambda z:1/(1+np.exp(-z))
    def eval_now(epoch):
        H=sigmoid(X@W.T+bh);O=H@v+bo;P=sigmoid(O)
        return dict(epoch=epoch,bce_mean=float(np.mean(np.logaddexp(0,O)-Y*O)),outputs=P.copy(),
          accuracy=float(np.mean((P>=.5)==Y)))
    np.savez(out/'initial.npz',W=W,bh=bh,v=v,bo=bo,X=X,Y=Y)
    history.append(eval_now(0));start=time.time()
    for epoch in range(1,epochs+1):
        online=0.
        for j,(x,target) in enumerate(zip(X,Y)):
            z=W@x+bh;h=sigmoid(z);o=v@h+bo;y=sigmoid(o)
            cost=np.logaddexp(0,o)-target*o;delta=y-target
            dz=delta*v*h*(1-h)
            gW=np.outer(dz,x);gbh=dz.copy();gv=delta*h;gbo=delta
            if epoch==1:
                first.append(dict(index=j,x=x,target=target,pre=dict(W=W.copy(),bh=bh.copy(),v=v.copy(),bo=bo),
                  hidden=h,output=y,cost=cost,gradient=dict(W=gW,bh=gbh,v=gv,bo=gbo)))
            W-=eta*gW;bh-=eta*gbh;v-=eta*gv;bo-=eta*gbo
            online+=cost
        if epoch==1:np.savez(out/'step4.npz',W=W,bh=bh,v=v,bo=bo)
        if epoch%1000==0 or epoch==1:
            row=eval_now(epoch);row['online_cost_sum']=float(online);history.append(row)
    np.savez(out/'last.npz',W=W,bh=bh,v=v,bo=bo)
    js(out/'config.json',dict(seed=17,architecture=[2,2,1],activation='sigmoid',loss='binary crossentropy',
       optimizer='SGD',learning_rate=eta,epochs=epochs,updates=epochs*4,order=X,framework='NumPy analytic gradients',dtype='float64'))
    js(out/'first_epoch.json',first);js(out/'history.json',history)
    js(out/'results.json',dict(initial=history[0],final=history[-1],seconds=time.time()-start))
    print('XOR_COMPLETE',json.dumps(history[-1],default=lambda x:x.tolist()),flush=True)

class MLP(nn.Module):
    def __init__(self,h=64):
        super().__init__();self.layers=nn.Sequential(nn.Linear(2,h),nn.Sigmoid(),nn.Linear(h,h),nn.Sigmoid(),nn.Linear(h,1),nn.Sigmoid())
    def forward(self,x):return self.layers(x).squeeze(-1)

def run_miku():
    out=ROOT/'training-miku';out.mkdir(exist_ok=True)
    torch.manual_seed(23);rng=np.random.default_rng(23)
    original=Path('sources/code/theano2015/miku')
    if not original.exists():original=ROOT/'original-miku-data.txt'
    raw=np.loadtxt(original,dtype=np.float32)
    perm=rng.permutation(len(raw));idx={'train':perm[:40000],'valid':perm[40000:45000],'test':perm[45000:50000]}
    data={};saved={}
    for split,ids in idx.items():
        data[split]=(torch.from_numpy(raw[ids,:2]),torch.from_numpy(raw[ids,2]))
        saved[split+'_indices']=ids;saved[split+'_X']=raw[ids,:2];saved[split+'_Y']=raw[ids,2]
    np.savez_compressed(out/'data.npz',**saved)
    model=MLP();opt=torch.optim.Adam(model.parameters(),lr=.003)
    config=dict(seed=23,architecture=[2,64,64,1],parameters=sum(p.numel() for p in model.parameters()),
      activation='sigmoid at all layers',loss='mean squared error over samples',optimizer='Adam',
      learning_rate=.003,betas=[.9,.999],epsilon=1e-8,epochs=100,batch_size=512,
      split_sizes={k:len(v) for k,v in idx.items()},split='random coordinates from one 500x500 original binary image',
      checkpoint_selection='lowest validation MSE after a complete epoch; initial epoch0 included',dtype='float32',
      original_course=dict(architecture=[2,1000,1000,1],batch_size=1000,learning_rate=.01,activation='sigmoid',optimizer='SGD'))
    js(out/'config.json',config);snap(out/'initial.pt',model,opt,0)
    @torch.no_grad()
    def metrics(split):
        x,y=data[split];pred=model(x);return dict(mse=float(((pred-y)**2).mean()),accuracy=float(((pred>=.5)==y.bool()).float().mean()))
    hist=[dict(epoch=0,train=metrics('train'),valid=metrics('valid'))];best=hist[0]['valid']['mse'];best_epoch=0
    snap(out/'best.pt',model,opt,0);orders=[];updates=0;start=time.time()
    for epoch in range(1,101):
        order=rng.permutation(len(data['train'][0]));orders.append(order.astype(np.int32))
        costs=[]
        for start_i in range(0,len(order),512):
            ids=order[start_i:start_i+512];x,y=(v[ids] for v in data['train'])
            opt.zero_grad(set_to_none=True);pred=model(x);loss=((pred-y)**2).mean();loss.backward()
            if updates==0:
                js(out/'first_update.json',dict(indices=ids,loss=float(loss.detach()),outputs=pred.detach().numpy(),
                   gradients={k:v.grad.detach().numpy() for k,v in model.named_parameters()}))
            opt.step();updates+=1;costs.append((len(ids),float(loss.detach())))
            if updates==1:snap(out/'step1.pt',model,opt,1)
        row=dict(epoch=epoch,online_mse=sum(n*c for n,c in costs)/len(order),train=metrics('train'),valid=metrics('valid'));hist.append(row)
        if row['valid']['mse']<best:best=row['valid']['mse'];best_epoch=epoch;snap(out/'best.pt',model,opt,updates)
        if epoch%20==0:print('MIKU_EPOCH',epoch,row['valid'],flush=True)
    snap(out/'last.pt',model,opt,updates)
    last=dict(train=metrics('train'),valid=metrics('valid'),test=metrics('test'))
    state=torch.load(out/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model'])
    best_metrics={s:metrics(s) for s in data}
    with torch.no_grad():
        probs=np.concatenate([model(torch.from_numpy(raw[i:i+4096,:2])).numpy() for i in range(0,len(raw),4096)])
        testpred=model(data['test'][0]).numpy()
    np.savez_compressed(out/'predictions.npz',grid_probability=probs,test_probability=testpred,grid_reference=raw[:,2])
    np.savez_compressed(out/'batch_orders.npz',orders=np.asarray(orders))
    js(out/'history.json',hist);js(out/'results.json',dict(best_epoch=best_epoch,best_step=state['step'],updates=updates,
        best=best_metrics,last=last,seconds=time.time()-start))
    print('MIKU_COMPLETE',best_epoch,best_metrics,flush=True)

class AddingRNN(nn.Module):
    def __init__(self,h=32):
        super().__init__()
        self.Wi=nn.Parameter(torch.empty(2,h));self.Wh=nn.Parameter(torch.empty(h,h))
        self.bh=nn.Parameter(torch.zeros(h));self.Wo=nn.Parameter(torch.empty(h,1));self.bo=nn.Parameter(torch.zeros(1))
        nn.init.xavier_uniform_(self.Wi);nn.init.orthogonal_(self.Wh);nn.init.xavier_uniform_(self.Wo)
    def forward(self,x,mask,return_hidden=False):
        # time x batch x 2, mask=time x batch
        h=x.new_zeros((x.shape[1],len(self.bh)));seq=[]
        for xt,mt in zip(x,mask):
            candidate=torch.sigmoid(xt@self.Wi+h@self.Wh+self.bh)
            h=mt[:,None]*candidate+(1-mt[:,None])*h
            seq.append(h)
        output=(h@self.Wo+self.bo).squeeze(-1)
        return (output,torch.stack(seq)) if return_hidden else output

def make_adding(rng,n,low,high):
    lengths=rng.integers(low,high,n);T=high-1
    X=np.zeros((T,n,2),np.float32);mask=np.zeros((T,n),np.float32);Y=np.zeros(n,np.float32)
    for i,L in enumerate(lengths):
        X[:L,i,0]=rng.random(L);mask[:L,i]=1
        a=int(rng.integers(L//10));b=int(rng.integers(L//2,L))
        X[[a,b],i,1]=1;Y[i]=X[a,i,0]+X[b,i,0]
    return X,mask,Y,lengths

def run_adding(kind):
    low,high=(10,15) if kind=='short' else (50,55)
    out=ROOT/('training-adding-'+kind);out.mkdir(exist_ok=True)
    torch.manual_seed(31);rng=np.random.default_rng(31)
    val=make_adding(np.random.default_rng(321),512,low,high)
    test=make_adding(np.random.default_rng(322),512,low,high)
    model=AddingRNN();opt=torch.optim.Adam(model.parameters(),lr=.003)
    js(out/'config.json',dict(seed=31,architecture='sigmoid Elman 2→32→1 linear',parameters=sum(p.numel() for p in model.parameters()),
        length_low=low,length_high_exclusive=high,batch_size=64,updates=2000,optimizer='Adam',learning_rate=.003,
        betas=[.9,.999],epsilon=1e-8,loss='mean of final-output squared errors',dtype='float32',
        recurrent_init='orthogonal gain1',input_output_init='Xavier uniform',initial_state='zero, reset every sequence',
        mask='candidate at real steps; copy previous hidden state at padding',clip_grad_norm=None,
        checkpoint_selection='minimum fixed validation MSE, every100 updates; includes step0',
        original_course=dict(hidden=100,lengths=[50,51,52,53,54],initial_weights='unscaled Gaussian',optimizer='SGD',learning_rate=.001,batch=1)))
    snap(out/'initial.pt',model,opt,0)
    arrays={}
    for split,d in [('valid',val),('test',test)]:
        for key,a in zip(['X','mask','Y','lengths'],d):arrays[split+'_'+key]=a
    np.savez_compressed(out/'evaluation-data.npz',**arrays)
    @torch.no_grad()
    def evaluate(d):
        X,m,y,L=d;p=model(torch.from_numpy(X),torch.from_numpy(m)).numpy()
        return dict(mse=float(np.mean((p-y)**2)),constant_one_mse=float(np.mean((1-y)**2)),mae=float(np.mean(abs(p-y)))),p
    hist=[dict(step=0,valid=evaluate(val)[0])];best=hist[0]['valid']['mse'];best_step=0
    snap(out/'best.pt',model,opt,0);seeds=rng.integers(0,2**31-1,2000);losses=[];start=time.time()
    for i,seed in enumerate(seeds,1):
        d=make_adding(np.random.default_rng(int(seed)),64,low,high)
        X,m,y,L=d
        opt.zero_grad(set_to_none=True);pred=model(torch.from_numpy(X),torch.from_numpy(m));loss=((pred-torch.from_numpy(y))**2).mean();loss.backward()
        if i==1:
            np.savez_compressed(out/'first-batch.npz',X=X,mask=m,Y=y,lengths=L)
            js(out/'first_update.json',dict(loss=float(loss.detach()),outputs=pred.detach().numpy(),gradients={k:p.grad.detach().numpy() for k,p in model.named_parameters()}))
        opt.step();losses.append(float(loss.detach()))
        if i==1:snap(out/'step1.pt',model,opt,i)
        if i%100==0:
            row=dict(step=i,valid=evaluate(val)[0],last_training_mse=losses[-1]);hist.append(row)
            if row['valid']['mse']<best:best=row['valid']['mse'];best_step=i;snap(out/'best.pt',model,opt,i)
            if i%500==0:print('ADDING_'+kind.upper(),i,row['valid'],flush=True)
    snap(out/'last.pt',model,opt,2000);last=evaluate(test)[0]
    state=torch.load(out/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model'])
    vmetric,vp=evaluate(val);tmetric,tp=evaluate(test)
    np.savez_compressed(out/'training-trace.npz',batch_seeds=seeds,loss=np.asarray(losses))
    np.savez_compressed(out/'predictions.npz',valid=vp,test=tp)
    js(out/'history.json',hist);js(out/'results.json',dict(best_step=best_step,valid=vmetric,test=tmetric,last_test=last,seconds=time.time()-start))
    print('ADDING_COMPLETE',kind,best_step,tmetric,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['xor','miku','adding-short','adding-original-length']);a=p.parse_args()
    if a.task=='xor':run_xor()
    elif a.task=='miku':run_miku()
    elif a.task=='adding-short':run_adding('short')
    else:run_adding('original-length')
