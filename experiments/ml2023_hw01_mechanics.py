"""2023 HW1: read actual CSV, fit baselines, and compare window splits.
All fitting and feature ranking use the selected training rows.
Ridge minimizes squared-error SUM + alpha * squared standardized slopes.
"""
from pathlib import Path
import csv, json
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'sources/data/ml2023-hw01'

def load_data():
    def read(name):
        with (DATA/name).open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.reader(f))
        return rows[0],np.asarray(rows[1:],dtype=np.float64)
    headers,train=read('covid_train.csv')
    test_headers,test=read('covid_test.csv')
    return headers,train,test_headers,test

def mse(a,b):
    return float(np.mean((np.asarray(a)-np.asarray(b))**2))

def splits(data,seed=5201314,valid_ratio=.2,gap=2):
    n=len(data); nv=int(n*valid_ratio)
    tr,va=torch.utils.data.random_split(range(n),[n-nv,nv],
        generator=torch.Generator().manual_seed(seed))
    state=np.argmax(data[:,1:35],axis=1)
    train=[];valid=[];excluded=[];groups=[]
    for s in range(34):
        ids=np.flatnonzero(state==s);take=int(len(ids)*valid_ratio)
        vstart=len(ids)-take; tstop=vstart-gap
        train.extend(ids[:tstop]);valid.extend(ids[vstart:]);excluded.extend(ids[tstop:vstart])
        groups.append({'state_column':s+1,'total':len(ids),'train':tstop,
                       'excluded':gap,'valid':take,'valid_first_raw_row':int(ids[vstart])})
    return {
      'random':{'train':np.asarray(tr,dtype=int),'valid':np.asarray(va,dtype=int),
                'excluded':np.array([],dtype=int),'groups':[]},
      'ordered_gap':{'train':np.asarray(train,dtype=int),'valid':np.asarray(valid,dtype=int),
                'excluded':np.asarray(excluded,dtype=int),'groups':groups}}

def ols(x,y,xv):
    design=np.column_stack([np.ones(len(x)),x])
    coef,_,rank,_=np.linalg.lstsq(design,y,rcond=None)
    return np.column_stack([np.ones(len(xv)),xv])@coef,coef,int(rank)

def ridge(x,y,xv,alpha):
    mean=x.mean(0);scale=x.std(0);scale=np.where(scale==0,1,scale)
    z=(x-mean)/scale;zv=(xv-mean)/scale;ym=y.mean()
    aug=np.vstack([z,np.sqrt(alpha)*np.eye(x.shape[1])])
    target=np.concatenate([y-ym,np.zeros(x.shape[1])])
    w=np.linalg.lstsq(aug,target,rcond=None)[0]
    raw_w=w/scale;intercept=ym-mean@raw_w
    pred=zv@w+ym
    return pred,{'alpha':float(alpha),'objective':'SSE + alpha * sum(w_standardized**2)',
       'intercept':float(intercept),'raw_slopes':raw_w.tolist(),
       'standardized_slopes':w.tolist(),'train_mean':mean.tolist(),'train_std':scale.tolist(),
       'coefficient_l2':float(np.linalg.norm(w))}

def overlap(data,train,valid):
    ts=set(map(int,train));vs=set(map(int,valid))
    state=np.argmax(data[:,1:35],axis=1)
    pairs=[]
    for i in range(len(data)-1):
        if state[i]==state[i+1] and np.array_equal(data[i,53:71],data[i+1,35:53]) and np.array_equal(data[i,71:89],data[i+1,53:71]):
            pairs.append(i)
    crossing=[i for i in pairs if (i in ts and i+1 in vs) or (i in vs and i+1 in ts)]
    target_reappears=[i for i in pairs if i in vs and i+1 in ts]
    return {'all_exact_adjacent_two_day_overlaps':len(pairs),
        'train_valid_adjacent_pairs':len(crossing),
        'validation_targets_in_next_training_day2':len(target_reappears),
        'target_reappearance_rows':target_reappears,
        'first_target_reappearance':target_reappears[0] if target_reappears else None}

def column_label(headers,c):
    if c==0:return 'id'
    if c<35:return headers[c]
    day=1+(c-35)//18
    return f'D{day}:{headers[c]}'

def run(outdir,seed=5201314,valid_ratio=.2,gap=2,top_k=10,ridge_alphas=(.1,1,10,100,1000)):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    h,d,ht,test=load_data()
    state=np.argmax(d[:,1:35],axis=1)
    schema={'train_shape':list(d.shape),'test_shape':list(test.shape),'raw_headers':h,
      'test_headers':ht,'state_count':34,'state_names':h[1:35],
      'one_hot_row_sums':np.unique(d[:,1:35].sum(1)).tolist(),
      'finite':bool(np.isfinite(d).all() and np.isfinite(test).all()),
      'train_ids_are_row_numbers':bool(np.array_equal(d[:,0],np.arange(len(d)))),
      'test_ids_are_row_numbers':bool(np.array_equal(test[:,0],np.arange(len(test)))),
      'train_first_state':h[1+int(state[0])],
      'test_first_state':h[1+int(np.argmax(test[0,1:35]))],
      'positive_raw_columns':[52,70,88],
      'input_dims':{'with_id':88,'without_id':87,'survey_only':53,'history_only':2},
      'state_rows':{h[1+s]:int(np.sum(state==s)) for s in range(34)},
      'first_six_windows':d[:6,[0,52,70,88]].tolist()}
    results={}
    feature_sets={'history2':[52,70],'all88':list(range(88)),
                  'all87':list(range(1,88)),'survey53':list(range(35,88))}
    for name,sp in splits(d,seed,valid_ratio,gap).items():
        tr,va=sp['train'],sp['valid'];y=d[tr,-1];yv=d[va,-1]
        baselines={'train_mean':mse(np.full(len(va),y.mean()),yv),
          'copy_day2':mse(d[va,70],yv),
          'mean_history':mse(d[va][:,[52,70]].mean(1),yv)}
        models={}
        for kind,cols in feature_sets.items():
            pred,coef,rank=ols(d[tr][:,cols],y,d[va][:,cols])
            models[kind]={'columns':cols,'input_dim':len(cols),'rank':rank,
              'mse':mse(pred,yv),'intercept':float(coef[0]),'coefficients':coef.tolist(),
              'prediction':pred.tolist()}
        survey=d[tr,35:88];centered=survey-survey.mean(0);yc=y-y.mean()
        denom=np.sqrt(np.sum(centered**2,0)*np.sum(yc**2))
        corr=np.divide(centered.T@yc,denom,out=np.zeros(53),where=denom!=0)
        rank=np.argsort(-np.abs(corr),kind='stable')
        cols=(rank[:top_k]+35).tolist()
        pred,coef,rnk=ols(d[tr][:,cols],y,d[va][:,cols])
        models['correlation_top_k']={'columns':cols,'input_dim':len(cols),'rank':rnk,
           'mse':mse(pred,yv),'coefficients':coef.tolist(),'prediction':pred.tolist()}
        ridge_rows=[]
        for alpha in ridge_alphas:
            pred,params=ridge(d[tr,1:88],y,d[va,1:88],alpha)
            ridge_rows.append(dict(params,mse=mse(pred,yv),prediction=pred.tolist()))
        results[name]={'train_rows':tr.tolist(),'valid_rows':va.tolist(),
          'excluded_rows':sp['excluded'].tolist(),'groups':sp['groups'],
          'counts':{'train':len(tr),'valid':len(va),'excluded':len(sp['excluded'])},
          'overlap':overlap(d,tr,va),'baseline_mse':baselines,'ols':models,
          'ridge':ridge_rows,'target':yv.tolist(),
          'correlations':[{'raw_column':int(k+35),'label':column_label(h,int(k+35)),
                           'r':float(corr[k])} for k in rank],
          'history_example':{'raw_row':int(va[0]),'x':d[va[0],[52,70]].tolist(),
             'target':float(yv[0]),'prediction':models['history2']['prediction'][0]}}
    result={'settings':{'seed':seed,'valid_ratio':valid_ratio,'ordered_gap_rows':gap,
                       'top_k':top_k,'ridge_alphas':list(ridge_alphas)},
      'source':'sources/data/ml2023-hw01/covid_train.csv','schema':schema,'splits':results}
    (outdir/'mechanics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result

def fixed_predictions_batch_metric(reference,seed=2023,repeats=40):
    rows={}
    for name,arm in reference['arms'].items():
        errors=(np.asarray(arm['validation_prediction'])-np.asarray(arm['validation_target']))**2
        batch=arm['settings']['batch_size'];rng=np.random.default_rng(seed)
        values=[]
        for _ in range(repeats):
            shuffled=errors[rng.permutation(len(errors))]
            values.append(float(np.mean([part.mean() for part in
              [shuffled[i:i+batch] for i in range(0,len(errors),batch)]])))
        rows[name]={'sample_mse':float(errors.mean()),'batch_size':batch,
          'batch_sizes':[len(errors[i:i+batch]) for i in range(0,len(errors),batch)],
          'unweighted_batch_mses':values,'min':min(values),'max':max(values),
          'last_batch_row_weight_relative_to_sample_mean':len(errors)/
              (len(range(0,len(errors),batch))*len(errors[(len(errors)-1)//batch*batch:]))}
    return {'seed':seed,'repeats':repeats,'fixed_checkpoint':True,'arms':rows}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--outdir',default='experiments/output/ml2023-hw01/default')
    p.add_argument('--seed',type=int,default=5201314);p.add_argument('--gap',type=int,default=2)
    p.add_argument('--top-k',type=int,default=10);a=p.parse_args()
    r=run(a.outdir,seed=a.seed,gap=a.gap,top_k=a.top_k)
    print(json.dumps({k:{'counts':v['counts'],'baseline':v['baseline_mse'],
          'ols':{n:m['mse'] for n,m in v['ols'].items()},'overlap':v['overlap']['validation_targets_in_next_training_day2']}
          for k,v in r['splits'].items()},ensure_ascii=False,indent=2))
