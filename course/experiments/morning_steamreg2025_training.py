"""CPU comparisons on an official Steam HW5 subset, with train-only preprocessing."""
from pathlib import Path
import argparse,csv,json,time,math,copy,sys
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from morning_steamreg2025_mechanics import read_rows,numeric_matrix,fit_scale,split_indices,rmse,DEFAULT,SELECTED

SEED=20251024

def make_model(kind,n_features,hidden=(32,16),dropout=.3):
    if kind=='linear':return nn.Linear(n_features,1)
    return nn.Sequential(nn.Linear(n_features,hidden[0]),nn.ReLU(),nn.Dropout(dropout),
                         nn.Linear(hidden[0],hidden[1]),nn.ReLU(),nn.Dropout(dropout),
                         nn.Linear(hidden[1],1))

def dump_csv(path,columns,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(columns);writer.writerows(rows)

def save_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def infer_checkpoint(checkpoint,rows):
    pack=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=make_model(pack['kind'],len(pack['features']),tuple(pack['hidden']),pack['dropout'])
    model.load_state_dict(pack['state_dict']);model.eval()
    X=numeric_matrix(rows,pack['features'])
    z=(X-np.asarray(pack['x_mean']))/np.asarray(pack['x_std'])
    with torch.no_grad():scaled=model(torch.tensor(z,dtype=torch.float32)).numpy().ravel().astype(np.float64)
    pred=scaled*pack['y_std']+pack['y_mean']
    return pred,pack

def run_one(config,rows,test,train_idx,dev_idx,args):
    name,features,kind,lr=config
    torch.manual_seed(SEED)
    X=numeric_matrix(rows,features)
    y=numeric_matrix(rows,['metacritic_score']).ravel()
    xmu,xstd=fit_scale(X[train_idx])
    ymu,ystd=float(y[train_idx].mean()),float(y[train_idx].std())
    z=(X-xmu)/xstd;u=(y-ymu)/ystd
    xt=torch.tensor(z[train_idx],dtype=torch.float32)
    yt=torch.tensor(u[train_idx,None],dtype=torch.float32)
    xv=torch.tensor(z[dev_idx],dtype=torch.float32)
    model=make_model(kind,len(features))
    generator=torch.Generator().manual_seed(SEED)
    loader=DataLoader(TensorDataset(xt,yt),batch_size=128,shuffle=True,generator=generator,num_workers=0)
    optimizer=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=0)
    history=[];best_epoch=0;best_rmse=math.inf;best_state=None
    start=time.perf_counter()
    def evaluate(epoch,running=None,unweighted=None):
        nonlocal best_epoch,best_rmse,best_state
        model.eval()
        with torch.no_grad():
            ptrain=model(xt).numpy().ravel().astype(np.float64)
            pdev=model(xv).numpy().ravel().astype(np.float64)
        mt=float(np.mean((ptrain-u[train_idx])**2))
        mv=float(np.mean((pdev-u[dev_idx])**2))
        row={'epoch':epoch,'train_standardized_mse':mt,'train_raw_rmse':rmse(y[train_idx],ptrain*ystd+ymu),
             'dev_standardized_mse':mv,'dev_raw_rmse':rmse(y[dev_idx],pdev*ystd+ymu),
             'running_minibatch_mse_weighted':running,'notebook_mean_minibatch_mse':unweighted}
        history.append(row)
        if row['dev_raw_rmse']<best_rmse:
            best_epoch=epoch;best_rmse=row['dev_raw_rmse']
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        return row
    evaluate(0)
    for epoch in range(1,args.epochs+1):
        model.train();total=0.;batch_means=[]
        for xb,yb in loader:
            pred=model(xb);loss=nn.functional.mse_loss(pred,yb)
            optimizer.zero_grad();loss.backward();optimizer.step()
            value=float(loss.detach());total+=value*len(xb);batch_means.append(value)
        row=evaluate(epoch,total/len(train_idx),float(np.mean(batch_means)))
        if epoch%250==0:
            print(name,epoch,'train',round(row['train_raw_rmse'],5),'dev',round(row['dev_raw_rmse'],5),flush=True)
    elapsed=time.perf_counter()-start
    last=history[-1].copy()
    model.load_state_dict(best_state);model.eval()
    pack={'name':name,'kind':kind,'features':features,'hidden':[32,16],'dropout':.3,
          'state_dict':best_state,'x_mean':xmu.tolist(),'x_std':xstd.tolist(),'y_mean':ymu,'y_std':ystd,
          'epoch':best_epoch,'train_count':len(train_idx),'dev_count':len(dev_idx),'seed':SEED}
    checkpoint=args.output/(name+'-best.pt');torch.save(pack,checkpoint)
    pd,loaded=infer_checkpoint(checkpoint,[rows[i] for i in dev_idx])
    pt,_=infer_checkpoint(checkpoint,test)
    rounded=np.round(pd).astype(int)
    errors=pd-y[dev_idx];order=np.argsort(np.abs(errors))[::-1]
    examples=[]
    for j in list(range(5))+order[:5].tolist():
        i=int(dev_idx[j])
        examples.append({'source_row':i,'appid':rows[i]['appid'],'name':rows[i]['name'],
                         'truth':float(y[i]),'prediction':float(pd[j]),'rounded':int(rounded[j]),'error':float(errors[j]),
                         'features':{c:float(rows[i][c]) for c in features}})
    dump_csv(args.output/(name+'-history.csv'),list(history[0]),[[row[k] for k in history[0]] for row in history])
    dump_csv(args.output/(name+'-dev-predictions.csv'),['appid','truth','prediction','rounded','error'],
             [[rows[i]['appid'],y[i],pd[j],rounded[j],errors[j]] for j,i in enumerate(dev_idx)])
    dump_csv(args.output/(name+'-test-float.csv'),['appid','prediction'],[[r['appid'],v] for r,v in zip(test,pt)])
    dump_csv(args.output/(name+'-submission.csv'),['appid','metacritic_score'],[[r['appid'],int(v)] for r,v in zip(test,np.round(pt))])
    selected_epochs=set([0,1,2,5,best_epoch,args.epochs]+list(range(25,args.epochs+1,25)))
    return {'name':name,'features':features,'kind':kind,'learning_rate':lr,'batch_size':128,
            'hidden':[32,16] if kind=='mlp' else [],'dropout':.3 if kind=='mlp' else 0,
            'weight_decay':0,'parameters':sum(p.numel() for p in model.parameters()),
            'epochs_completed':args.epochs,'best_epoch':best_epoch,'best_dev_rmse':best_rmse,
            'best_train_rmse':history[best_epoch]['train_raw_rmse'],'last':last,
            'dev_rmse_after_rounding':rmse(y[dev_idx],rounded),
            'dev_rmse_after_clip_and_round':rmse(y[dev_idx],np.round(np.clip(pd,0,100))),
            'dev_raw_pred_min_max':[float(pd.min()),float(pd.max())],
            'test_raw_pred_min_max':[float(pt.min()),float(pt.max())],
            'test_first5':[{'appid':test[i]['appid'],'prediction':float(pt[i]),'integer':int(np.round(pt[i]))} for i in range(5)],
            'mean_squared_error_identity_max_difference':max(abs(h['dev_raw_rmse']-ystd*math.sqrt(h['dev_standardized_mse'])) for h in history),
            'preprocessing':{'x_mean':xmu.tolist(),'x_std':xstd.tolist(),'y_mean':ymu,'y_std':ystd,'fit_rows':'training subset only'},
            'checkpoint':checkpoint.as_posix(),'history_csv':(args.output/(name+'-history.csv')).as_posix(),
            'history_selected': [h for h in history if h['epoch'] in selected_epochs],
            'dev_examples':examples,'elapsed_seconds':elapsed}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['train','infer'],default='train')
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--epochs',type=int,default=1000)
    parser.add_argument('--only',default='all')
    parser.add_argument('--output',type=Path,default=Path('experiments/output/morning-steamreg2025'))
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    test=read_rows('test')
    if args.mode=='infer':
        pred,pack=infer_checkpoint(args.checkpoint,test)
        dump_csv(args.output/'submission.csv',['appid','metacritic_score'],[[r['appid'],int(v)] for r,v in zip(test,np.round(pred))])
        dump_csv(args.output/'test-float.csv',['appid','prediction'],[[r['appid'],v] for r,v in zip(test,pred)])
        result={'checkpoint':args.checkpoint.as_posix(),'name':pack['name'],'epoch':pack['epoch'],'rows':len(pred),
                'first5':[{'appid':test[i]['appid'],'prediction':float(pred[i]),'integer':int(np.round(pred[i]))} for i in range(5)]}
        save_json(args.output/'inference.json',result);print(json.dumps(result));return
    rows=read_rows('train');train_idx,dev_idx=split_indices(len(rows),args.full)
    y=numeric_matrix(rows,['metacritic_score']).ravel();mean=float(y[train_idx].mean())
    constant={'training_mean':mean,'train_rmse':rmse(y[train_idx],mean),'dev_rmse':rmse(y[dev_idx],mean)}
    configs=[
       ('default_linear_slow',DEFAULT,'linear',1e-5),
       ('default_linear',DEFAULT,'linear',1e-3),
       ('selected_linear',SELECTED,'linear',1e-3),
       ('default_mlp',DEFAULT,'mlp',1e-3),
       ('selected_mlp',SELECTED,'mlp',1e-3)]
    if args.only!='all':configs=[c for c in configs if c[0]==args.only]
    result={'settings':{'python':sys.version.split()[0],'torch':str(torch.__version__),'numpy':np.__version__,
                        'device':'cpu','threads':2,'dtype':'float32','seed':SEED,'split_seed':42,
                        'full':args.full,'train_count':len(train_idx),'dev_count':len(dev_idx),
                        'fit_scope':'Each scaler uses only the chosen training rows.',
                        'batch_size':128,'batches_per_epoch':math.ceil(len(train_idx)/128),
                        'last_batch_size':len(train_idx)%128 or 128,
                        'selection':'Minimum continuous development RMSE over epoch0..epochs; same development rows for every configuration.'},
            'constant_baseline':constant,'models':[]}
    for config in configs:
        model_result=run_one(config,rows,test,train_idx,dev_idx,args)
        result['models'].append(model_result);save_json(args.output/'training-results.json',result)
        print('DONE',config[0],model_result['best_epoch'],model_result['best_dev_rmse'],flush=True)
    print('COMPLETE',json.dumps({'constant':constant,'models':[{k:m[k] for k in ['name','best_epoch','best_dev_rmse','dev_rmse_after_rounding']} for m in result['models']]},ensure_ascii=False),flush=True)

if __name__=='__main__':
    main()
