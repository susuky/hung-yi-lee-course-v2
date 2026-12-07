"""同一批 sine tasks，比較 MAML、FOMAML 與一次平均損失更新的 pretraining。"""
from pathlib import Path
from collections import OrderedDict
import argparse,json,time
import numpy as np
import torch
from torch.nn import functional as F
from core import SineNet,adapt

def sine(rng,n=10):
    a=float(rng.uniform(.1,5));b=float(rng.uniform(0,2*np.pi));x=rng.uniform(-5,5,(n,1)).astype('float32');y=a*np.sin(x+b)
    return a,b,torch.from_numpy(x),torch.from_numpy(y.astype('float32'))
def evaluate_model(model,seed=84013,tasks=100):
    rng=np.random.default_rng(seed);curves=[];all_losses={str(k):[] for k in [0,1,5,10]}
    grid=torch.linspace(-5,5,201).reshape(-1,1)
    for task in range(tasks):
        a,b,sx,sy=sine(rng);true=a*torch.sin(grid+b);p=OrderedDict(model.named_parameters())
        example={'task':task,'amplitude':a,'phase':b,'support_x':sx.flatten().tolist(),'support_y':sy.flatten().tolist(),'grid_x':grid.flatten().tolist(),'true_y':true.flatten().tolist(),'predictions':{}}
        for k in range(11):
            if k in [0,1,5,10]:
                with torch.no_grad():
                    pred=model(grid,p);loss=float(F.mse_loss(pred,true));all_losses[str(k)].append(loss)
                    if task<4:example['predictions'][str(k)]=pred.flatten().tolist()
            if k<10:p=adapt(model,sx,sy,steps=1,lr=.01,outer_grad=False,initial=p)
        if task<4:curves.append(example)
    metrics={k:{'mean_mse':float(np.mean(v)),'std_task_mse':float(np.std(v,ddof=1)),'tasks':tasks} for k,v in all_losses.items()}
    return {'seed':seed,'support_points':10,'query_grid_points':201,'adaptation_lr':.01,'metrics':metrics,'task_mses':all_losses,'first_four_tasks':curves}
def main():
    p=argparse.ArgumentParser();p.add_argument('--updates',type=int,default=2000);p.add_argument('--meta-batch',type=int,default=10);p.add_argument('--seed',type=int,default=130020);p.add_argument('--variants',nargs='+',default=['maml','fomaml','pretrain']);p.add_argument('--output',type=Path,default=Path(__file__).parent/'results'/'regression');args=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);out=args.output;out.mkdir(parents=True,exist_ok=True)
    summaries={}
    for variant in args.variants:
        torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed+1);model=SineNet();opt=torch.optim.Adam(model.parameters(),lr=.001);start=time.perf_counter();history=[]
        for step in range(1,args.updates+1):
            opt.zero_grad(set_to_none=True);loss_value=0.
            for task in range(args.meta_batch):
                a,b,x,y=sine(rng);order=rng.permutation(10);sx,sy=x[order[:5]],y[order[:5]];qx,qy=x[order[5:]],y[order[5:]]
                if variant=='pretrain':loss=F.mse_loss(model(x),y)
                else:
                    fast=adapt(model,sx,sy,steps=1,lr=.01,first_order=variant=='fomaml')
                    loss=F.mse_loss(model(qx,fast),qy)
                (loss/args.meta_batch).backward();loss_value+=float(loss.detach())/args.meta_batch
            opt.step()
            if step%max(250,args.updates//10)==0:
                row={'outer_update':step,'last_batch_objective':loss_value,'elapsed_seconds':time.perf_counter()-start};history.append(row);print(variant,json.dumps(row),flush=True)
        evaluated=evaluate_model(model)
        folder=out/variant;folder.mkdir(exist_ok=True);torch.save({'state_dict':model.state_dict(),'variant':variant,'seed':args.seed,'updates':args.updates,'meta_batch':args.meta_batch},folder/'model.bin')
        result={'variant':variant,'updates':args.updates,'meta_batch':args.meta_batch,'task_exposures':args.updates*args.meta_batch,'initialization_seed':args.seed,'phase_range':[0,float(2*np.pi)],'amplitude_range':[.1,5.],'x_range':[-5,5],'train_support':5,'train_query':5,'training_inner_steps':1,'training_inner_lr':.01,'outer_optimizer':'Adam','outer_lr':.001,'pretrain_comparison':'one Adam step on mean of all 10 points per task and 10 tasks; same number of outer updates','elapsed_seconds':time.perf_counter()-start,'history':history,'evaluation':evaluated}
        (folder/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        summaries[variant]={'elapsed_seconds':result['elapsed_seconds'],'metrics':evaluated['metrics']}
        print('FINAL',variant,json.dumps(summaries[variant]),flush=True)
    (out/('summary.json' if len(args.variants)>1 else 'summary-'+args.variants[0]+'.json')).write_text(json.dumps(summaries,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()
