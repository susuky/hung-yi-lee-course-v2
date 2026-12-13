"""菱形實訓 Notebook 的表格與匯出；保存模型與新 run 分開讀取。"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from train_diamonds import run as train, unflatten, forward
from intro_examples import sigmoid, diamond
LAB=Path(__file__).resolve().parent

def read_result(directory):
    directory=Path(directory)
    return json.loads((directory/'results.json').read_text(encoding='utf-8'))

def summary_table(result):
    rows=[]
    selected={x['selected_run'] for x in result['selected']}
    for r in result['runs']:
        rows.append(dict(run=r['name'],parameters=r['parameters'],n=r['n'],seed=r['seed'],epochs=r['epochs'],updates=r['updates'],best_epoch=r['best_epoch'],best_step=r['best_step'],selected=r['name'] in selected,
            train_bce=r['metrics']['train']['bce'],train_accuracy=r['metrics']['train']['accuracy'],
            validation_bce=r['metrics']['validation']['bce'],validation_accuracy=r['metrics']['validation']['accuracy'],
            test_bce=r['metrics']['test']['bce'],test_accuracy=r['metrics']['test']['accuracy'],test_correct=r['metrics']['test']['correct'],test_count=r['metrics']['test']['count']))
    return pd.DataFrame(rows)

def selected_table(result):
    allrows=summary_table(result).set_index('run')
    rows=[]
    for r in result['selected']:
        row=allrows.loc[r['selected_run']].to_dict()
        row.update(architecture=r['architecture'],run=r['selected_run'])
        rows.append(row)
    return pd.DataFrame(rows)

def parameter_names(dims):
    names=[]
    for layer,(a,b) in enumerate(zip(dims[:-1],dims[1:])):
        names += [f'W{layer}[{j},{i}]' for j in range(b) for i in range(a)]
        names += [f'b{layer}[{j}]' for j in range(b)]
    return names

def split_table(directory):
    directory=Path(directory);rows=[]
    for split in ['train','validation','test']:
        a=np.load(directory/(split+'-data.npz'));y=a['y']
        rows.append(dict(split=split,count=len(y),positive=int(y.sum()),negative=int(len(y)-y.sum()),always_one_accuracy=float(y.mean())))
    return pd.DataFrame(rows)

def history_table(directory):
    directory=Path(directory);rows=[]
    for r in read_result(directory)['runs']:
        h=json.loads((directory/r['name']/'history.json').read_text(encoding='utf-8'))
        for state in h:
            rows.append(dict(run=r['name'],epoch=state['epoch'],step=state['step'],train_bce=state['train']['bce'],train_accuracy=state['train']['accuracy'],train_correct=state['train']['correct'],
            validation_bce=state['validation']['bce'],validation_accuracy=state['validation']['accuracy'],validation_correct=state['validation']['correct']))
    return pd.DataFrame(rows)

def first_tables(directory,name):
    directory=Path(directory);r=next(x for x in read_result(directory)['runs'] if x['name']==name)
    with np.load(directory/name/'first-update.npz') as z:
        arrays={k:z[k].copy() for k in z.files}
    params=pd.DataFrame({'parameter':parameter_names(r['dimensions']),**{k:arrays[k] for k in ['params_before','gradient','momentum','second_moment','mhat','vhat','update','params_after']}})
    batch=pd.DataFrame(dict(batch_row=np.arange(len(arrays['ids'])),data_id=arrays['ids'],x0=arrays['X'][:,0],x1=arrays['X'][:,1],target=arrays['y'],logit=arrays['logits'],probability=arrays['probabilities']))
    stats=[]
    for k,a in arrays.items():
        if k.startswith(('activations_','preactivations_','deltas_')):
            stats.append(dict(array=k,rows=a.shape[0],columns=a.shape[1],minimum=float(a.min()),maximum=float(a.max()),l2=float(np.linalg.norm(a))))
    return dict(parameters=params,batch=batch,layer_statistics=pd.DataFrame(stats),arrays=arrays,loss=float(arrays['loss']),run=r)

def export_tables(directory,out,prefix,inspect_name):
    directory=Path(directory);out=Path(out);out.mkdir(parents=True,exist_ok=True);inventory=[]
    def save(name,df):
        path=out/(prefix+'-'+name+'.csv');df.to_csv(path,index=False,float_format='%.17g')
        inventory.append(dict(path=path.as_posix(),rows=len(df),columns=list(df.columns)))
    result=read_result(directory);save('summary',summary_table(result));save('selected',selected_table(result));save('splits',split_table(directory));save('history',history_table(directory))
    for split in ['train','validation','test']:
        with np.load(directory/(split+'-data.npz')) as a:
            save(split+'-inputs',pd.DataFrame(dict(data_id=a['ids'],x0=a['X'][:,0],x1=a['X'][:,1],target=a['y'],margin=a['margin'])))
    events=[]
    for r in result['runs']:
        d=directory/r['name']
        with np.load(d/'updates.npz') as a:
            for j,(loss,gn) in enumerate(zip(a['batch_loss'],a['gradient_norm'])):
                batch=(j%r['batches_per_epoch']);start=batch*r['batch_size']
                events.append(dict(run=r['name'],step=j+1,epoch=j//r['batches_per_epoch']+1,batch=batch,order_start=start,batch_count=min(r['batch_size'],r['n']-start),mean_bce=float(loss),gradient_l2=float(gn)))
        for split in ['train','validation','test']:
            with np.load(d/(split+'-predictions.npz')) as a:
                save(r['name']+'-'+split+'-predictions',pd.DataFrame(dict(data_id=np.arange(len(a['labels'])),target=a['labels'],logit=a['logits'],probability=a['probabilities'],prediction=a['predictions'])))
    save('all-batch-metrics',pd.DataFrame(events))
    first=first_tables(directory,inspect_name)
    for k in ['parameters','batch','layer_statistics']:save('first-'+k.replace('_','-'),first[k])
    for k,a in first['arrays'].items():
        if k.startswith(('activations_','preactivations_','deltas_')):
            save('first-'+k,pd.DataFrame(a,columns=[f'coordinate_{i}' for i in range(a.shape[1])]))
    return inventory

def run_short(config,output):
    return train(config,output)

def score_grid(directory,run_name,resolution=121):
    directory=Path(directory);result=read_result(directory)
    r=next(x for x in result['runs'] if x['name']==run_name)
    v=np.load(directory/run_name/'checkpoints.npz')['best']
    axis=np.linspace(-1,1,resolution);xx,yy=np.meshgrid(axis,axis);X=np.column_stack([xx.ravel(),yy.ravel()])
    z,_,_=forward(unflatten(v,r['dimensions']),X)
    target=diamond(X)[2].reshape(xx.shape)
    return axis,sigmoid(z).reshape(xx.shape),target
