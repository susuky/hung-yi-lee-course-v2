"""Train the two TA architectures on the seven observed ratings of main slide 5.
Modern PyTorch reconstruction. Model operations, MSE and SGD follow the TA code;
latent size 2, seed 17 and 2000 full-batch updates are teaching settings.
"""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from torch import nn

BASE=Path(__file__).resolve().parent
RATINGS=np.array([[5,np.nan,4],[np.nan,3,np.nan],[2,np.nan,2],[4,2,np.nan]])

class MF(nn.Module):
    def __init__(self,nu,ni,k):
        super().__init__()
        self.user=nn.Embedding(nu,k,dtype=torch.float64)
        self.movie=nn.Embedding(ni,k,dtype=torch.float64)
        self.user_bias=nn.Embedding(nu,1,dtype=torch.float64)
        self.movie_bias=nn.Embedding(ni,1,dtype=torch.float64)
        nn.init.normal_(self.user.weight,0,.05)
        nn.init.normal_(self.movie.weight,0,.05)
        nn.init.zeros_(self.user_bias.weight);nn.init.zeros_(self.movie_bias.weight)
    def forward(self,u,i):
        return (self.user(u)*self.movie(i)).sum(-1)+self.user_bias(u).squeeze(-1)+self.movie_bias(i).squeeze(-1)

class DNN(nn.Module):
    def __init__(self,nu,ni,k):
        super().__init__()
        self.user=nn.Embedding(nu,k,dtype=torch.float64)
        self.movie=nn.Embedding(ni,k,dtype=torch.float64)
        self.head=nn.Sequential(nn.Linear(2*k,150,dtype=torch.float64),nn.ReLU(),nn.Linear(150,50,dtype=torch.float64),nn.ReLU(),nn.Linear(50,1,dtype=torch.float64))
        nn.init.normal_(self.user.weight,0,.05);nn.init.normal_(self.movie.weight,0,.05)
        for m in self.head:
            if isinstance(m,nn.Linear):
                nn.init.xavier_uniform_(m.weight,gain=1.);nn.init.zeros_(m.bias)
    def forward(self,u,i):
        return self.head(torch.cat([self.user(u),self.movie(i)],dim=-1)).squeeze(-1)

def arrays(model):
    return {k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}

def train(kind='mf',k=2,steps=2000,lr=.01,seed=17,ratings=None,out=None):
    torch.set_num_threads(4);torch.manual_seed(seed)
    ratings=np.asarray(RATINGS if ratings is None else ratings,dtype=float)
    obs=np.argwhere(np.isfinite(ratings));u=torch.tensor(obs[:,0]);i=torch.tensor(obs[:,1])
    y=torch.tensor(ratings[tuple(obs.T)],dtype=torch.float64)
    model=(MF if kind=='mf' else DNN)(*ratings.shape,k)
    opt=torch.optim.SGD(model.parameters(),lr=lr,momentum=0,weight_decay=0)
    gu,gi=np.indices(ratings.shape);gu=torch.tensor(gu.ravel());gi=torch.tensor(gi.ravel())
    history=[];initial=arrays(model)
    with torch.no_grad():
        p0=model(u,i).numpy();grid0=model(gu,gi).numpy().reshape(ratings.shape)
    history.append({'step':0,'MSE':float(np.mean((p0-y.numpy())**2))})
    first={}
    for t in range(1,steps+1):
        opt.zero_grad();p=model(u,i);loss=((p-y)**2).mean();loss.backward()
        if t==1:
            first={'observed_prediction':p.detach().numpy().tolist(),'loss':float(loss.detach()),
                   'gradients':{n:p.grad.detach().numpy().tolist() for n,p in model.named_parameters()}}
        opt.step()
        if t==1:step1=arrays(model)
        with torch.no_grad():post=float(((model(u,i)-y)**2).mean())
        history.append({'step':t,'MSE':post})
    with torch.no_grad():
        pred=model(u,i).numpy();grid=model(gu,gi).numpy().reshape(ratings.shape)
    cfg={'architecture':kind,'latent_dim':k,'hidden':[150,50] if kind=='dnn' else [],
         'users':ratings.shape[0],'movies':ratings.shape[1],'observed_count':len(y),
         'seed':seed,'steps':steps,'batch':'all seven observed entries, or all finite entries of edited table',
         'optimizer':'SGD','learning_rate':lr,'momentum':0,'weight_decay':0,'loss':'mean squared error over observed entries',
         'dtype':'float64','embedding_initializer':'normal(mean=0,std=0.05)','dense_initializer':'Glorot uniform; bias zero',
         'mean_added':False,'source':'Main slide 5 ratings; TA slides 11-12 architecture and optimizer',
         'modern_reconstruction':'PyTorch random draws; seed, small latent size and update count are teaching settings'}
    result={'config':cfg,'observed_indices':obs.tolist(),'target':y.numpy().tolist(),
            'initial_predictions':p0.tolist(),'initial_grid':grid0.tolist(),'initial_MSE':history[0]['MSE'],
            'predictions':pred.tolist(),'prediction_grid':grid.tolist(),'MSE':float(np.mean((pred-y.numpy())**2)),
            'RMSE':float(np.sqrt(np.mean((pred-y.numpy())**2))),
            'missing_indices':np.argwhere(~np.isfinite(ratings)).tolist(),'missing_predictions':grid[~np.isfinite(ratings)].tolist(),
            'parameter_count':sum(p.numel() for p in model.parameters()),'history':history}
    if out is not None:
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        np.savez(out/'initial.npz',**initial);np.savez(out/'step1.npz',**step1);np.savez(out/'last.npz',**arrays(model))
        np.savez(out/'data.npz',ratings=ratings,observed_indices=obs,target=y.numpy())
        for name,obj in [('config',cfg),('first-update',first),('results',result)]:
            (out/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n','utf-8')
    return model,result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=2000);ap.add_argument('--latent-dim',type=int,default=2)
    ap.add_argument('--lr',type=float,default=.01);ap.add_argument('--seed',type=int,default=17)
    a=ap.parse_args()
    for kind in ['mf','dnn']:
        _,r=train(kind,a.latent_dim,a.steps,a.lr,a.seed,out=BASE/'tiny'/kind)
        print(json.dumps({k:r[k] for k in ['config','parameter_count','initial_MSE','MSE','RMSE','prediction_grid','missing_predictions']}),flush=True)
if __name__=='__main__':main()
