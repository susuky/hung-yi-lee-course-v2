"""2017 Matrix Factorization lecture: observed-rating experiments.
Run with .qa/torch-env/Scripts/python.exe experiments/matrix_factorization2017.py prepare|main.
The two datasets retain their own user identifiers. No timestamp join is made.
"""
from pathlib import Path
import argparse, json, math, time, datetime
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/matrix-factorization-2017'
DATA=ROOT/'sources/data/mf2017'
OUT.mkdir(parents=True,exist_ok=True)
def write_json(path,x):
    Path(path).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def scalar(x):
    return float(x)
def rmse(y,p):
    return float(np.sqrt(np.mean((np.asarray(y,dtype=np.float64)-np.asarray(p,dtype=np.float64))**2)))
def metrics(y,p):
    y=np.asarray(y,dtype=np.float64);p=np.asarray(p,dtype=np.float64)
    return dict(rmse=rmse(y,p),clipped_rmse=rmse(y,np.clip(p,1,5)),mae=float(np.mean(np.abs(y-p))),mean_prediction=float(p.mean()),outside=int(((p<1)|(p>5)).sum()),n=len(y))
def genres_from(path,header=False):
    rows=Path(path).read_text(encoding='latin-1').splitlines()[int(header):]
    parsed=[r.split('::') for r in rows]
    names=sorted({g for r in parsed for g in r[2].split('|')})
    maxid=max(int(r[0]) for r in parsed)
    z=np.zeros((maxid+1,len(names)),np.float32)
    titles={}
    for ident,title,gs in parsed:
        ii=int(ident);gl=gs.split('|');titles[str(ii)]=title
        for g in gl:z[ii,names.index(g)]=1/len(gl)
    return z,names,titles
def prepare():
    a=np.loadtxt(DATA/'course-hw5-train.csv',delimiter=',',skiprows=1,dtype=np.int32)
    cgenre,names,ctitles=genres_from(DATA/'course-hw5-movies.csv',True)
    raw=np.array([list(map(int,s.split('::'))) for s in (DATA/'ml-1m/ratings.dat').read_text().splitlines()],dtype=np.int64)
    mgenre,mnames,mtitles=genres_from(DATA/'ml-1m/movies.dat')
    details={}
    for protocol,source,u,i,y,stamp,gen in [
        ('course-random','Fall 2017 HW5 released labels (student archive)',a[:,1],a[:,2],a[:,3],None,cgenre),
        ('ml1m-random','Official GroupLens MovieLens 1M',raw[:,0],raw[:,1],raw[:,2],raw[:,3],mgenre),
        ('ml1m-time','Official GroupLens MovieLens 1M',raw[:,0],raw[:,1],raw[:,2],raw[:,3],mgenre)]:
        n=len(y);nu=int(u.max())+1;ni=max(int(i.max())+1,len(gen))
        if len(gen)<ni:gen=np.pad(gen,((0,ni-len(gen)),(0,0)))
        if protocol.endswith('time'):
            sorted_t=np.sort(stamp);t1=int(sorted_t[int(.7*n)]);t2=int(sorted_t[int(.85*n)])
            tr=np.flatnonzero(stamp<=t1);va=np.flatnonzero((stamp>t1)&(stamp<=t2));te=np.flatnonzero(stamp>t2)
            split={'kind':'global chronological rating-event cutoff','cutoffs':[t1,t2],'train_relation':'timestamp <= first cutoff','validation_relation':'first < timestamp <= second','test_relation':'timestamp > second','ties':'All identical timestamps stay on one side of each cutoff.'}
        else:
            rng=np.random.default_rng(20261115);ix=rng.permutation(n)
            ratio=(.8,.9) if protocol.startswith('course') else (.7,.85)
            tr=ix[:int(ratio[0]*n)];va=ix[int(ratio[0]*n):int(ratio[1]*n)];te=ix[int(ratio[1]*n):]
            split={'kind':'random rating-level split','seed':20261115,'fractions':[ratio[0],ratio[1]-ratio[0],1-ratio[1]]}
        uc=np.bincount(u[tr],minlength=nu);ic=np.bincount(i[tr],minlength=ni)
        groups={}
        for sn,ix in [('train',tr),('validation',va),('test',te)]:
            g=(uc[u[ix]]==0).astype(np.int32)*2+(ic[i[ix]]==0)
            groups[sn]={str(k):int((g==k).sum()) for k in range(4)}
        path=OUT/(protocol+'-data.npz')
        np.savez_compressed(path,u=u.astype(np.int64),i=i.astype(np.int64),y=y.astype(np.float32),timestamp=np.array([]) if stamp is None else stamp,genre=gen,train=tr,validation=va,test=te,user_count=uc,item_count=ic)
        details[protocol]=dict(source=source,path=str(path.relative_to(ROOT)),rows=n,n_users=nu-1,n_movie_ids=ni-1,observed_users=len(np.unique(u)),observed_items=len(np.unique(i)),split=split,counts={'train':len(tr),'validation':len(va),'test':len(te)},groups=groups,group_labels={'0':'warm user and item','1':'new item','2':'new user','3':'new user and item'},training_mean=float(y[tr].mean()),training_std=float(y[tr].std()),genre_names=names if protocol.startswith('course') else mnames)
    write_json(OUT/'data.json',details)
    write_json(OUT/'movie-titles.json',{'course':ctitles,'ml1m':mtitles})
    print(json.dumps(details,ensure_ascii=False),flush=True)
    return details
def load_data(protocol):
    return dict(np.load(OUT/(protocol+'-data.npz')))
class RatingModel(nn.Module):
    def __init__(self,d,cfg,seed):
        super().__init__();torch.manual_seed(seed)
        self.cfg=cfg;nu=len(d['user_count']);ni=len(d['item_count']);k=cfg['k']
        self.P=nn.Embedding(nu,k);self.Q=nn.Embedding(ni,k)
        nn.init.normal_(self.P.weight,0,.1);nn.init.normal_(self.Q.weight,0,.1)
        self.register_buffer('genre',torch.tensor(d['genre']))
        with torch.no_grad():
            self.P.weight[d['user_count']==0]=0
            self.Q.weight[d['item_count']==0]=0
        if cfg['bias']:
            self.bu=nn.Embedding(nu,1);self.bi=nn.Embedding(ni,1)
            nn.init.zeros_(self.bu.weight);nn.init.zeros_(self.bi.weight)
        if cfg['kind']=='mlp':
            self.net=nn.Sequential(nn.Linear(2*k,64),nn.ReLU(),nn.Linear(64,16),nn.ReLU(),nn.Linear(16,1))
        if cfg['kind']=='genre':
            self.UG=nn.Embedding(nu,d['genre'].shape[1]);nn.init.zeros_(self.UG.weight)
            self.G=nn.Parameter(torch.zeros(d['genre'].shape[1]))
    def forward(self,u,i,penalty=False):
        p=self.P(u);q=self.Q(i)
        z=(p*q).sum(1) if self.cfg['kind']!='mlp' else self.net(torch.cat([p,q],1)).squeeze(1)
        reg=(p.square().sum(1)+q.square().sum(1)).mean()
        if self.cfg['bias']:
            bu=self.bu(u).squeeze(1);bi=self.bi(i).squeeze(1)
            z=z+bu+bi;reg=reg+(bu.square()+bi.square()).mean()
        if self.cfg['kind']=='mlp':
            reg=reg+sum(v.square().sum() for v in self.net.parameters())
        if self.cfg['kind']=='genre':
            ug=self.UG(u);g=self.genre[i]
            z=z+(ug*g).sum(1)+(self.G*g).sum(1)
            reg=reg+ug.square().sum(1).mean()+self.G.square().sum()
        return (z,reg) if penalty else z
def weights(m):
    return {k:v.detach().numpy().copy() for k,v in m.named_parameters()}
def set_weights(m,w):
    with torch.no_grad():
        for k,v in m.named_parameters():v.copy_(torch.tensor(w[k]))
def predict(m,d,ix,mean,scale):
    out=[]
    m.eval()
    with torch.no_grad():
        for start in range(0,len(ix),16384):
            batch=ix[start:start+16384]
            out.append((mean+scale*m(torch.tensor(d['u'][batch]),torch.tensor(d['i'][batch]))).numpy())
    return np.concatenate(out)
def eval_groups(d,ix,pred):
    g=(d['user_count'][d['u'][ix]]==0).astype(np.int32)*2+(d['item_count'][d['i'][ix]]==0)
    return {str(k):metrics(d['y'][ix][g==k],pred[g==k]) for k in range(4) if np.any(g==k)}
def train_one(protocol,cfg,seed,epochs=20,batch_size=4096,out_parent=None,d_override=None):
    d=load_data(protocol) if d_override is None else d_override
    directory=(OUT if out_parent is None else Path(out_parent))/f'{protocol}-{cfg["name"]}-seed{seed}'
    directory.mkdir(parents=True,exist_ok=True)
    tr=d['train'];va=d['validation'];te=d['test']
    mean=float(d['y'][tr].mean(dtype=np.float64))
    scale=float(d['y'][tr].std(dtype=np.float64)) if cfg.get('standardize') else 1.
    m=RatingModel(d,cfg,seed)
    opt=torch.optim.Adam(m.parameters(),lr=cfg.get('lr',.01),betas=(.9,.999),eps=1e-8,weight_decay=0,foreach=False)
    initial=weights(m);np.savez_compressed(directory/'epoch-00.npz',**initial)
    losses=[];gradnorm=[];curve=[];permutations=[]
    rng=np.random.default_rng(seed+10000);best=np.inf;bestepoch=0;bestweights=None;updates=0
    t0=time.time()
    for ep in range(1,epochs+1):
        perm=rng.permutation(tr).astype(np.int32);permutations.append(perm)
        m.train()
        for start in range(0,len(perm),batch_size):
            ix=perm[start:start+batch_size]
            u=torch.tensor(d['u'][ix]);i=torch.tensor(d['i'][ix]);target=torch.tensor((d['y'][ix]-mean)/scale)
            opt.zero_grad();z,reg=m(u,i,True);mse=(z-target).square().mean();loss=mse+cfg['lambda']*reg
            loss.backward()
            gn=math.sqrt(sum(float(p.grad.square().sum()) for p in m.parameters()))
            losses.append([float(mse.detach()),float(reg.detach()),float(loss.detach())]);gradnorm.append(gn)
            if updates==0:
                first={'indices':ix,'target':target.numpy(),'prediction':z.detach().numpy(),'loss_parts':np.array(losses[-1])}
                for name,p in m.named_parameters():first['grad__'+name]=p.grad.detach().numpy().copy()
            opt.step();updates+=1
            if updates==1:
                for name,p in m.named_parameters():
                    first['after__'+name]=p.detach().numpy().copy()
                    first['m__'+name]=opt.state[p]['exp_avg'].numpy().copy()
                    first['v__'+name]=opt.state[p]['exp_avg_sq'].numpy().copy()
                np.savez_compressed(directory/'first-step.npz',**first)
        w=weights(m);np.savez_compressed(directory/f'epoch-{ep:02d}.npz',**w)
        pv=predict(m,d,va,mean,scale);pt=predict(m,d,tr,mean,scale)
        v=rmse(d['y'][va],pv)
        curve.append({'epoch':ep,'updates':updates,'train_rmse':rmse(d['y'][tr],pt),'validation_rmse':v,'validation_clipped_rmse':rmse(d['y'][va],np.clip(pv,1,5))})
        np.savez_compressed(directory/f'validation-{ep:02d}.npz',prediction=pv)
        if v<best:best=v;bestepoch=ep;bestweights=w
        if ep in [1,5,10,15,20,epochs]:
            print(protocol,cfg['name'],seed,'epoch',ep,'val',round(v,6),'seconds',round(time.time()-t0,1),flush=True)
    finalweights=weights(m)
    np.savez_compressed(directory/'final.npz',**finalweights)
    np.savez_compressed(directory/'selected.npz',**bestweights)
    np.savez_compressed(directory/'training.npz',loss=np.array(losses),gradient_norm=np.array(gradnorm),permutations=np.stack(permutations))
    slots={}
    for name,p in m.named_parameters():
        slots['m__'+name]=opt.state[p]['exp_avg'].numpy()
        slots['v__'+name]=opt.state[p]['exp_avg_sq'].numpy()
    np.savez_compressed(directory/'final-adam.npz',**slots)
    results={}
    for version,w in [('selected',bestweights),('final',finalweights)]:
        set_weights(m,w);preds={}
        for sn,ix in [('train',tr),('validation',va),('test',te)]:
            p=predict(m,d,ix,mean,scale);preds[sn]=p
            results[version+'_'+sn]=metrics(d['y'][ix],p)
            if sn=='test':results[version+'_test_groups']=eval_groups(d,ix,p)
        np.savez_compressed(directory/(version+'-predictions.npz'),**preds)
    info=dict(protocol=protocol,config=cfg,seed=seed,epochs=epochs,batch_size=batch_size,updates=updates,parameter_count=sum(p.numel() for p in m.parameters()),training_mean=mean,training_scale=scale,best_epoch=bestepoch,selection='smallest raw validation RMSE over completed epochs; test evaluated after epoch selection',curve=curve,metrics=results,seconds=time.time()-t0,directory=str(directory.relative_to(ROOT)))
    write_json(directory/'result.json',info)
    return info
def bias_baselines(protocol):
    d=load_data(protocol);tr=d['train'];va=d['validation'];te=d['test']
    u=d['u'];i=d['i'];y=d['y'].astype(np.float64);nu=len(d['user_count']);ni=len(d['item_count']);mean=float(y[tr].mean())
    rows=[];saved={}
    for kind in ['global','user','item','bias']:
        for lam in ([0] if kind=='global' else [1.,10.,100.]):
            bu=np.zeros(nu);bi=np.zeros(ni)
            if kind!='global':
                for it in range(50):
                    if kind in ['user','bias']:bu=np.bincount(u[tr],weights=y[tr]-mean-bi[i[tr]],minlength=nu)/(d['user_count']+lam)
                    if kind in ['item','bias']:bi=np.bincount(i[tr],weights=y[tr]-mean-bu[u[tr]],minlength=ni)/(d['item_count']+lam)
            preds={sn:mean+bu[u[ix]]+bi[i[ix]] for sn,ix in [('train',tr),('validation',va),('test',te)]}
            key=kind+'-'+str(lam)
            np.savez_compressed(OUT/(protocol+'-baseline-'+key+'.npz'),bu=bu,bi=bi,mean=np.array(mean),**preds)
            rows.append({'kind':kind,'lambda':lam,'iterations':0 if kind=='global' else 50,'train':metrics(y[tr],preds['train']),'validation':metrics(y[va],preds['validation']),'test':metrics(y[te],preds['test']),'test_groups':eval_groups(d,te,preds['test']),'file':str((OUT/(protocol+'-baseline-'+key+'.npz')).relative_to(ROOT))})
    selected={kind:min([x for x in rows if x['kind']==kind],key=lambda x:x['validation']['rmse'])['lambda'] for kind in ['global','user','item','bias']}
    out={'protocol':protocol,'rows':rows,'selected_lambda':selected,'selection':'validation raw RMSE; every baseline shares the MF split'}
    write_json(OUT/(protocol+'-baselines.json'),out)
    return out
def configurations():
    return [
        {'name':'dot8','kind':'dot','k':8,'bias':False,'lambda':.002},
        {'name':'dot32','kind':'dot','k':32,'bias':False,'lambda':.002},
        {'name':'bias8','kind':'dot','k':8,'bias':True,'lambda':.002},
        {'name':'bias32','kind':'dot','k':32,'bias':True,'lambda':.002},
        {'name':'bias32-no-reg','kind':'dot','k':32,'bias':True,'lambda':0.},
        {'name':'bias32-standardized','kind':'dot','k':32,'bias':True,'lambda':.002,'standardize':True},
        {'name':'mlp32','kind':'mlp','k':32,'bias':True,'lambda':.002},
        {'name':'genre32','kind':'genre','k':32,'bias':True,'lambda':.002}]
def main():
    all_results=[];base=[]
    cfgs=configurations()
    for protocol in ['course-random','ml1m-random','ml1m-time']:
        base.append(bias_baselines(protocol))
        selected=cfgs if protocol=='course-random' else [x for x in cfgs if x['name'] in (['bias32'] if protocol=='ml1m-random' else ['bias32','genre32'])]
        for cfg in selected:
            for seed in [17,29,43]:
                all_results.append(train_one(protocol,cfg,seed))
                write_json(OUT/'results-progress.json',all_results)
    write_json(OUT/'results.json',{'created':datetime.datetime.now(datetime.timezone.utc).isoformat(),'model_count':len(all_results),'updates':sum(x['updates'] for x in all_results),'models':all_results,'baselines':base})
    print('COMPLETE',len(all_results),sum(x['updates'] for x in all_results),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','main'])
    args=ap.parse_args()
    if args.mode=='prepare':prepare()
    else:main()
