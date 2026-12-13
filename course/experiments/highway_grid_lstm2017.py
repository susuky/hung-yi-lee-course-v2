"""Highway and Grid LSTM lesson experiments, float64 CPU.
Row-vector matrices. Grid outputs use the lecture h=o*tanh(c).
Run main once; notebook imports the same small training functions for a fresh seed.
"""
from pathlib import Path
import argparse,json,time,math
from collections import OrderedDict
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
DT=torch.float64
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/highway-grid-lstm-2017'
SEEDS=(7,19,43)
FCONFIGS=('plain','residual','highway-b0','highway-b3')
SCONFIGS=('stacked','grid-parallel','grid-depth-priority','grid-depth-tied')
def tensor(x):return torch.as_tensor(x,dtype=DT)
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def flat(m):return np.concatenate([p.detach().numpy().ravel() for p in m.parameters()])
def put(m,v):
    with torch.no_grad():
        k=0
        for p in m.parameters():
            n=p.numel();p.copy_(tensor(v[k:k+n]).reshape(p.shape));k+=n
    return m
def pmeta(m):return [{'name':n,'shape':list(p.shape),'size':p.numel()} for n,p in m.named_parameters()]
def optimizer_arrays(opt,m,key):
    return np.concatenate([opt.state[p][key].detach().numpy().ravel() for p in m.parameters()])
class ParameterModel(nn.Module):
    def __init__(self):super().__init__();self.P=nn.ParameterDict()
    def add(self,name,x):self.P[name]=nn.Parameter(tensor(x))
    def affine(self,x,name):return x@self.P[name+'_W']+self.P[name+'_b']
class HighwayModel(ParameterModel):
    def __init__(self,config,seed,width=12,depth=12):
        super().__init__();self.config=config;self.width=width;self.depth=depth
        r=np.random.default_rng(seed);w=width
        self.add('in_W',r.normal(0,1/math.sqrt(2),(2,w)));self.add('in_b',np.zeros(w))
        self.add('out_W',r.normal(0,1/math.sqrt(w),(w,2)));self.add('out_b',np.zeros(2))
        for l in range(depth):
            self.add(f'h{l}_W',r.normal(0,1/math.sqrt(w),(w,w)));self.add(f'h{l}_b',np.zeros(w))
        if config.startswith('highway'):
            for l in range(depth):
                self.add(f't{l}_W',r.normal(0,1/math.sqrt(w),(w,w)))
                self.add(f't{l}_b',np.full(w,-3. if config.endswith('b3') else 0.))
    def forward(self,x,details=False,lesion=-1):
        a=torch.tanh(self.affine(x,'in'));states=[a];gates=[];candidates=[]
        for l in range(self.depth):
            h=torch.tanh(self.affine(a,f'h{l}'))
            if self.config.startswith('highway'):
                t=torch.sigmoid(self.affine(a,f't{l}'));an=a if l==lesion else a+t*(h-a);gates.append(t)
            elif self.config=='residual':an=a+h
            else:an=h
            candidates.append(h);a=an;states.append(a)
        y=self.affine(a,'out')
        if details:return y,{'states':torch.stack(states,1),'candidates':torch.stack(candidates,1),'gates':torch.stack(gates,1) if gates else None}
        return y
def lstm(q,c,W,b):
    z=q@W+b;i,f,o,g=z.chunk(4,dim=-1);i=torch.sigmoid(i);f=torch.sigmoid(f);o=torch.sigmoid(o);g=torch.tanh(g)
    cn=f*c+i*g;hn=o*torch.tanh(cn)
    return hn,cn,torch.stack((i,f,o,g),-2)
class GridModel(ParameterModel):
    def __init__(self,config,seed,width=8,depth=3):
        super().__init__();self.config=config;self.width=width;self.depth=depth
        r=np.random.default_rng(seed);w=width
        self.add('in_h_W',r.normal(0,1/math.sqrt(2),(2,w)));self.add('in_h_b',np.zeros(w))
        cw=r.normal(0,1/math.sqrt(2),(2,w))
        if config!='stacked':self.add('in_c_W',cw);self.add('in_c_b',np.zeros(w))
        self.add('out_W',r.normal(0,1/math.sqrt(2*w),(2*w,1)));self.add('out_b',np.zeros(1))
        n=1 if config.endswith('tied') else depth
        for l in range(n):
            self.add(f'time{l}_W',r.normal(0,1/math.sqrt(2*w),(2*w,4*w)))
            bias=np.zeros(4*w);bias[w:2*w]=1.;self.add(f'time{l}_b',bias)
        if config!='stacked':
            for l in range(n):
                self.add(f'depth{l}_W',r.normal(0,1/math.sqrt(2*w),(2*w,4*w)))
                bias=np.zeros(4*w);bias[w:2*w]=1.;self.add(f'depth{l}_b',bias)
    def forward(self,x,details=False):
        B,T,_=x.shape;w=self.width
        ht=[x.new_zeros(B,w) for _ in range(self.depth)];ct=[x.new_zeros(B,w) for _ in range(self.depth)]
        trace={k:[] for k in ['time_h','time_c','depth_h','depth_c','time_gates','depth_gates']}
        for t in range(T):
            bh=torch.tanh(self.affine(x[:,t],'in_h'))
            ac=x.new_zeros(B,w) if self.config=='stacked' else torch.tanh(self.affine(x[:,t],'in_c'))
            row={k:[] for k in trace}
            for l in range(self.depth):
                k=0 if self.config.endswith('tied') else l
                q=torch.cat((ht[l],bh),dim=-1)
                nh,nc,tg=lstm(q,ct[l],self.P[f'time{k}_W'],self.P[f'time{k}_b'])
                if self.config=='stacked':bh,ac=nh,nc;dg=torch.zeros_like(tg)
                else:
                    qd=torch.cat((nh,bh),dim=-1) if self.config in ('grid-depth-priority','grid-depth-tied') else q
                    bh,ac,dg=lstm(qd,ac,self.P[f'depth{k}_W'],self.P[f'depth{k}_b'])
                ht[l],ct[l]=nh,nc
                if details:
                    for name,v in [('time_h',nh),('time_c',nc),('depth_h',bh),('depth_c',ac),('time_gates',tg),('depth_gates',dg)]:row[name].append(v)
            if details:
                for name in trace:trace[name].append(torch.stack(row[name],1))
        y=self.affine(torch.cat((bh,ac),-1),'out')
        if details:return y,{k:torch.stack(v,1) for k,v in trace.items()}
        return y
def function_target(x):
    u,v=x[:,0],x[:,1];s=1/(1+np.exp(-8*v))
    return np.column_stack((u+.45*s*np.sin(3*np.pi*u),v+.25*s*np.sin(2*np.pi*u)))
def function_data():
    p=OUT/'function-data.npz'
    if p.exists():return dict(np.load(p))
    d={};r=np.random.default_rng(20261115)
    for key,n in [('train',1024),('val',256),('test',1024)]:
        x=r.uniform(-1,1,(n,2));d[key+'_x']=x;d[key+'_y']=function_target(x)
    v=np.linspace(-1,1,41);xx,yy=np.meshgrid(v,v);x=np.column_stack((xx.ravel(),yy.ravel()));d['mesh_x']=x;d['mesh_y']=function_target(x)
    OUT.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**d);return d
def sequence_examples(r,n,length):
    x=np.zeros((n,length,2));x[:,:,0]=r.uniform(0,1,(n,length))
    p=r.integers(0,length//2,n);q=r.integers(length//2,length,n)
    x[np.arange(n),p,1]=1;x[np.arange(n),q,1]=1
    y=(x[:,:,0]*x[:,:,1]).sum(1,keepdims=True)
    return x,y
def sequence_data():
    p=OUT/'sequence-data.npz'
    if p.exists():return dict(np.load(p))
    d={};r=np.random.default_rng(231115)
    for key,n,length in [('train',1024,16),('val',256,16),('test',512,16),('length8',256,8),('length32',256,32),('length64',256,64)]:
        x,y=sequence_examples(r,n,length);d[key+'_x']=x;d[key+'_y']=y
    OUT.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**d);return d
def predict(m,x,batch=128):
    out=[]
    with torch.no_grad():
        for k in range(0,len(x),batch):out.append(m(tensor(x[k:k+batch])).numpy())
    return np.concatenate(out)
def mse(a,b):return float(np.mean((a-b)**2))
def make(family,config,seed):return HighwayModel(config,seed) if family=='function' else GridModel(config,seed)
def run_one(family,config,seed,steps,folder=None,checkpoint_every=100,verbose=True,resume=True):
    folder=Path(folder) if folder else OUT;folder.mkdir(parents=True,exist_ok=True)
    label=f'{family}-{config}-seed{seed}';reportpath=folder/(label+'.json')
    if resume and reportpath.exists():return json.loads(reportpath.read_text(encoding='utf-8'))
    d=function_data() if family=='function' else sequence_data();m=make(family,config,seed)
    batch=64 if family=='function' else 32;lr=.003;clip=5. if family=='function' else 1.
    opt=torch.optim.Adam(m.parameters(),lr=lr,betas=(.9,.999),eps=1e-8,foreach=False)
    rg=np.random.default_rng(seed+10000);batches=rg.integers(0,len(d['train_x']),(steps,batch))
    arrays={'initial_parameters':flat(m),'batch_indices':batches};train_loss=[];norms=[];scales=[];cp=[];weights=[]
    best=(float('inf'),0,None);start=time.perf_counter()
    def checkpoint(step):
        nonlocal best
        tr=predict(m,d['train_x']);va=predict(m,d['val_x']);row={'step':step,'train_mse':mse(tr,d['train_y']),'val_mse':mse(va,d['val_y'])}
        cp.append(row);weights.append(flat(m))
        if row['val_mse']<best[0]:best=(row['val_mse'],step,flat(m).copy())
    checkpoint(0)
    for step,idx in enumerate(batches,1):
        x=tensor(d['train_x'][idx]);y=tensor(d['train_y'][idx]);opt.zero_grad(set_to_none=True)
        pred=m(x);loss=((pred-y)**2).mean();loss.backward()
        grad=np.concatenate([p.grad.numpy().ravel() for p in m.parameters()]);norm=float(np.linalg.norm(grad));scale=min(1.,clip/(norm+1e-6))
        torch.nn.utils.clip_grad_norm_(m.parameters(),clip,foreach=False)
        clipped=np.concatenate([p.grad.numpy().ravel() for p in m.parameters()])
        if step==1:
            arrays.update(first_predictions=pred.detach().numpy(),first_gradient=grad,first_clipped_gradient=clipped,first_pre_parameters=flat(m))
        opt.step()
        if step==1:
            arrays.update(first_post_parameters=flat(m),first_adam_m=optimizer_arrays(opt,m,'exp_avg'),first_adam_v=optimizer_arrays(opt,m,'exp_avg_sq'))
        train_loss.append(float(loss.detach()));norms.append(norm);scales.append(scale)
        if step%checkpoint_every==0 or step==steps:checkpoint(step)
    arrays.update(final_parameters=flat(m),final_adam_m=optimizer_arrays(opt,m,'exp_avg'),final_adam_v=optimizer_arrays(opt,m,'exp_avg_sq'),step_loss=np.array(train_loss),gradient_norm=np.array(norms),clip_scale=np.array(scales),checkpoint_parameters=np.stack(weights),checkpoint_steps=np.array([r['step'] for r in cp]),selected_parameters=best[2])
    put(m,best[2]);metrics={}
    for split in ['train','val','test']:
        yp=predict(m,d[split+'_x']);arrays['selected_'+split+'_predictions']=yp;metrics[split+'_mse']=mse(yp,d[split+'_y'])
    if family=='function':
        arrays['mesh_predictions']=predict(m,d['mesh_x'])
        with torch.no_grad():
            _,states=m(tensor(d['val_x']),details=True)
            for k,v in states.items():
                if v is not None:arrays['val_'+k]=v.numpy()
        if config.startswith('highway'):
            les=[]
            for l in range(m.depth):
                with torch.no_grad():yp=m(tensor(d['val_x']),lesion=l).numpy()
                les.append(mse(yp,d['val_y']))
            arrays['lesion_val_mse']=np.array(les)
            xs=tensor(d['mesh_x']);xs.requires_grad_(True);ys=m(xs)
            jac=torch.stack([torch.autograd.grad(ys[:,k].sum(),xs,retain_graph=True)[0] for k in range(2)],1)
            arrays['mesh_input_jacobian']=jac.detach().numpy()
    else:
        for key in ['length8','length32','length64']:
            yp=predict(m,d[key+'_x']);arrays[key+'_predictions']=yp;metrics[key+'_mse']=mse(yp,d[key+'_y'])
        x=tensor(d['test_x'][:16]);x.requires_grad_(True);y,tr=m(x,details=True)
        arrays['probe_input_gradient']=torch.autograd.grad(y.sum(),x)[0].detach().numpy()
        for k,v in tr.items():arrays['probe_'+k]=v.detach().numpy()
    npz=folder/(label+'.npz');np.savez_compressed(npz,**arrays)
    report={'family':family,'config':config,'seed':seed,'dtype':'float64','steps':steps,'batch_size':batch,'learning_rate':lr,'adam_betas':[.9,.999],'adam_eps':1e-8,'gradient_clip_norm':clip,'selected_step':best[1],'selected_by':'minimum validation MSE among saved checkpoints','parameter_count':sum(p.numel() for p in m.parameters()),'parameter_spec':pmeta(m),'checkpoints':cp,'metrics':metrics,'seconds':time.perf_counter()-start,'arrays':npz.relative_to(ROOT).as_posix(),'notes':['The seed changes initialization and replacement minibatch order.','Test and length-generalization splits are evaluated after validation selection.','Grid output-gate convention: h=o*tanh(c). Priority depth is updated after time.']}
    dump(reportpath,report)
    if verbose:print(json.dumps({k:report[k] for k in ['family','config','seed','steps','selected_step','parameter_count','metrics','seconds']},ensure_ascii=False),flush=True)
    return report
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--family',choices=['function','sequence','both'],default='both');ap.add_argument('--pilot',action='store_true');args=ap.parse_args()
    if args.pilot:
        folder=OUT/'pilot'
        runs=[run_one('function','highway-b3',101,20,folder,10),run_one('sequence','grid-depth-priority',101,20,folder,10)]
        dump(folder/'results.json',{'runs':runs});return
    runs=[]
    if args.family in ['function','both']:
        for c in FCONFIGS:
            for s in SEEDS:runs.append(run_one('function',c,s,1200))
    if args.family in ['sequence','both']:
        for c in SCONFIGS:
            for s in SEEDS:runs.append(run_one('sequence',c,s,600))
    dump(OUT/(args.family+'-results.json'),{'runs':runs,'models':len(runs),'updates':sum(r['steps'] for r in runs)})
if __name__=='__main__':main()
