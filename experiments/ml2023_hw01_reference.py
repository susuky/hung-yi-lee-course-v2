"""Replay the archived sample training mechanism against the original 2023 CSV.
The source functions/classes are executed unchanged. Progress output and
TensorBoard are recorded to files; the comparison arm removes only id,
copies common initial parameters, and starts from the same loader RNG.
"""
from pathlib import Path
import csv, io, json, math, os, time, contextlib
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(2)

class QuietProgress:
    def __init__(self, seq, **kwargs): self.seq=seq
    def __iter__(self): return iter(self.seq)
    def set_description(self, *args): pass
    def set_postfix(self, *args): pass

def read_data():
    root=ROOT/'sources/data/ml2023-hw01'
    rows=list(csv.reader((root/'covid_train.csv').open(encoding='utf-8-sig',newline='')))
    test=list(csv.reader((root/'covid_test.csv').open(encoding='utf-8-sig',newline='')))
    return rows[0],np.asarray(rows[1:],dtype=np.float64),np.asarray(test[1:],dtype=np.float64)

def source_namespace():
    nb=json.loads((ROOT/'sources/notebooks/ml2023-hw01-hoper-sample.ipynb').read_text(encoding='utf-8'))
    ns=dict(math=math,np=np,torch=torch,nn=nn,Dataset=Dataset,DataLoader=DataLoader,
            random_split=random_split,os=os,csv=csv,tqdm=QuietProgress)
    for i in [8,10,12,14,16,18]:
        exec(compile(''.join(nb['cells'][i]['source']),f'archived_cell_{i}','exec'),ns)
    return ns

def run_reference(outdir,epochs=5000,seed=5201314,batch_size=256):
    outdir=Path(outdir).resolve();outdir.mkdir(parents=True,exist_ok=True)
    headers,data,test=read_data()
    ns=source_namespace();ns['same_seed'](seed)
    initial=ns['My_Model'](88)
    shared={k:v.detach().clone() for k,v in initial.state_dict().items()}
    loader_rng=torch.get_rng_state().clone()
    arms={}
    for name,cols in [('with_id',list(range(88))),('without_id',list(range(1,88)))]:
        arm=outdir/name;arm.mkdir(parents=True,exist_ok=True)
        ns['same_seed'](seed)
        tr,va=ns['train_valid_split'](data,.2,seed)
        xtr=tr[:,cols];xv=va[:,cols];xt=test[:,cols]
        model=ns['My_Model'](len(cols))
        state={k:v.clone() for k,v in shared.items()}
        if name=='without_id': state['layers.0.weight']=state['layers.0.weight'][:,1:].clone()
        model.load_state_dict(state)
        torch.set_rng_state(loader_rng.clone())
        config=dict(ns['config'],seed=seed,n_epochs=epochs,batch_size=batch_size,
                    save_path=str(arm/'best.pt'))
        train=ns['COVID19Dataset'](xtr,tr[:,-1]);valid=ns['COVID19Dataset'](xv,va[:,-1])
        train_loader=DataLoader(train,batch_size=batch_size,shuffle=True,pin_memory=False)
        valid_loader=DataLoader(valid,batch_size=batch_size,shuffle=True,pin_memory=False)
        records=[];xv_t=torch.tensor(xv,dtype=torch.float32);yt=va[:,-1]
        class Recorder:
            def add_scalar(self,tag,value,step):
                if tag=='Loss/train': self.train=float(value)
                else:
                    with torch.no_grad(): pred=model(xv_t).numpy().astype(float)
                    records.append({'epoch':len(records)+1,'step':step,'train_batch_mean':self.train,
                                    'valid_batch_mean':float(value),'valid_sample_mse':float(np.mean((pred-yt)**2))})
                    if len(records)%500==0:
                        (arm/'progress.json').write_text(json.dumps(records[-1]),encoding='utf-8')
        ns['SummaryWriter']=Recorder
        begin=time.monotonic();old=Path.cwd()
        try:
            os.chdir(arm)
            with (arm/'training.log').open('w',encoding='utf-8') as f,contextlib.redirect_stdout(f):
                ns['trainer'](train_loader,valid_loader,model,config,'cpu')
        finally: os.chdir(old)
        model.load_state_dict(torch.load(arm/'best.pt',map_location='cpu',weights_only=True))
        model.eval()
        with torch.no_grad():
            pred=model(xv_t).numpy().astype(float)
            test_pred=model(torch.tensor(xt,dtype=torch.float32)).numpy().astype(float)
            altered=xv.copy();altered[:,0]=altered[::-1,0] if name=='with_id' else altered[:,0]
            permuted=model(torch.tensor(altered,dtype=torch.float32)).numpy().astype(float)
        best=min(records,key=lambda x:x['valid_batch_mean'])
        result={'settings':config,'columns':cols,'input_dim':len(cols),'parameters':sum(p.numel() for p in model.parameters()),
                'elapsed_seconds':time.monotonic()-begin,'epochs_run':len(records),'best_by_original_metric':best,
                'best_checkpoint_sample_mse':float(np.mean((pred-yt)**2)),
                'id_reversal_sample_mse':float(np.mean((permuted-yt)**2)),
                'id_reversal_prediction_mean_absolute_change':float(np.mean(np.abs(permuted-pred))),
                'validation_prediction':pred.tolist(),'validation_target':yt.tolist(),
                'test_first10':test_pred[:10].tolist(),'records':records}
        (arm/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        with (arm/'pred.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f);w.writerow(['id','tested_positive']);w.writerows(enumerate(test_pred))
        arms[name]=result
        print(name,len(records),'epochs','best',best['epoch'],'sample MSE',result['best_checkpoint_sample_mse'],
              'seconds',round(result['elapsed_seconds'],2),flush=True)
    summary={'source_notebook':'sources/notebooks/ml2023-hw01-hoper-sample.ipynb',
             'source_cells':[8,10,12,14,16,18],'video_crosscheck_seconds':[1080,1120,1280,1480,1520,1600,1680],
             'changes':['CPU two threads; quiet progress and recorder replace display-only output',
                        'pin_memory=False on CPU','second arm omits id with copied common initial parameters and identical initial loader RNG'],
             'arms':arms}
    (outdir/'reference-results.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    return summary

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--outdir',default='experiments/output/ml2023-hw01/reference')
    p.add_argument('--epochs',type=int,default=5000);p.add_argument('--seed',type=int,default=5201314)
    p.add_argument('--batch-size',type=int,default=256);a=p.parse_args()
    run_reference(a.outdir,a.epochs,a.seed,a.batch_size)
