"""Small, reproducible calculations for GenAI-ML 2025 Fall HW5."""
from pathlib import Path
import csv,json,math
import numpy as np
import torch

DATA=Path('sources/data/morning-steamreg2025')
OUT=Path('experiments/output/morning-steamreg2025')
DEFAULT=['recommendations','positive','negative','price']
SELECTED=['pct_pos_total','positive','negative','price']

def read_rows(name):
    with (DATA/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def numeric_matrix(rows,features):
    return np.asarray([[float(r[c]) if r[c].strip() else 0.0 for c in features] for r in rows],dtype=np.float64)

def split_indices(n,full=False):
    # ShuffleSplit with test_size=.25, random_state=42 uses this ordering.
    order=np.random.RandomState(42).permutation(n)
    n_dev=math.ceil(.25*n)
    dev,train=order[:n_dev],order[n_dev:]
    return (train,dev) if full else (train[:600],dev[:200])

def fit_scale(a):
    mean=a.mean(axis=0);scale=a.std(axis=0,ddof=0)
    scale=np.where(scale==0,1.,scale)
    return mean,scale

def rmse(y,pred):
    return float(np.sqrt(np.mean((np.asarray(y)-np.asarray(pred))**2)))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=read_rows('train');test=read_rows('test')
    train,dev=split_indices(len(rows));full_train,full_dev=split_indices(len(rows),True)
    y=numeric_matrix(rows,['metacritic_score']).ravel()
    all_numeric=[]
    for c in rows[0]:
        if c=='metacritic_score':continue
        try:numeric_matrix(rows,[c]);all_numeric.append(c)
        except ValueError:pass
    data={
      'train_csv_rows':len(rows),'test_csv_rows':len(test),
      'feature_count':len(rows[0])-1,'numeric_features':all_numeric,
      'text_features':[c for c in rows[0] if c not in all_numeric+['metacritic_score']],
      'target':{'min':float(y.min()),'max':float(y.max()),'mean':float(y.mean()),'std':float(y.std())},
      'appid_unique_train':len({r['appid'] for r in rows}),
      'appid_unique_test':len({r['appid'] for r in test}),
      'appid_overlap':len({r['appid'] for r in rows}&{r['appid'] for r in test}),
      'review_empty_train':sum(not r['reviews'] for r in rows),
      'description_equal_count':sum(r['detailed_description']==r['about_the_game'] for r in rows),
      'negative_one_counts':{c:sum(r[c]=='-1' for r in rows) for c in ['pct_pos_total','num_reviews_total','pct_pos_recent','num_reviews_recent']},
      'numeric_missing':{c:sum(not r[c].strip() for r in rows) for c in all_numeric},
      'split':{'full_train_count':len(full_train),'full_dev_count':len(full_dev),'small_train_count':len(train),'small_dev_count':len(dev),'train_indices':train.tolist(),'dev_indices':dev.tolist(),'train_first5_appids':[rows[i]['appid'] for i in train[:5]],'dev_first5_appids':[rows[i]['appid'] for i in dev[:5]]}}
    target_scalers={}
    for name,idx in [('full3200',np.arange(len(rows))),('full_training2400',full_train),('small_training600',train)]:
        target_scalers[name]={'mean':float(y[idx].mean()),'std':float(y[idx].std())}
    scale_examples={}
    ols={}
    for name,features in [('default',DEFAULT),('selected',SELECTED)]:
        X=numeric_matrix(rows,features)
        mu,sd=fit_scale(X[train]);ymu,ysd=y[train].mean(),y[train].std()
        z=(X-mu)/sd
        A=np.column_stack([np.ones(len(train)),z[train]])
        coef=np.linalg.lstsq(A,(y[train]-ymu)/ysd,rcond=None)[0]
        pred=(np.column_stack([np.ones(len(dev)),z[dev]])@coef)*ysd+ymu
        both=np.r_[train,dev];mu2,sd2=fit_scale(X[both]);ymu2,ysd2=y[both].mean(),y[both].std()
        z2=(X-mu2)/sd2
        coef2=np.linalg.lstsq(np.column_stack([np.ones(len(train)),z2[train]]),(y[train]-ymu2)/ysd2,rcond=None)[0]
        pred2=np.column_stack([np.ones(len(dev)),z2[dev]])@coef2*ysd2+ymu2
        ols[name]={'features':features,'standardized_intercept':float(coef[0]),'standardized_weights':coef[1:].tolist(),'raw_weights':(coef[1:]*ysd/sd).tolist(),'raw_intercept':float(ymu+ysd*coef[0]-np.dot(coef[1:]*ysd/sd,mu)),'train_rmse':rmse(y[train],A@coef*ysd+ymu),'dev_rmse':rmse(y[dev],pred),'dev_rmse_with_all800_scalers':rmse(y[dev],pred2),'max_prediction_difference_after_affine_rescaling':float(np.max(np.abs(pred-pred2)))}
        scale_examples[name]={'features':features,'mean_small_train':mu.tolist(),'std_small_train':sd.tolist(),'mean_all3200':X.mean(axis=0).tolist(),'std_all3200':X.std(axis=0).tolist(),'row0':{'name':rows[0]['name'],'appid':rows[0]['appid'],'raw':X[0].tolist(),'standardized':z[0].tolist(),'target':float(y[0]),'target_standardized':float((y[0]-ymu)/ysd)}}
    toy_x=np.array([0.,2.,100.])
    scale_toy={}
    for name,fitrows in [('train_only',toy_x[:2]),('train_and_dev',toy_x)]:
        mu,sd=fit_scale(fitrows)
        scale_toy[name]={'mean':float(mu),'std':float(sd),'transformed':((toy_x-mu)/sd).tolist()}
    pca_train=np.array([[-2,0],[2,0],[0,-1],[0,1]],dtype=float)
    pca_dev=np.array([[0,8],[0,-8]],dtype=float)
    pca={}
    for name,points in [('train_only',pca_train),('train_and_dev',np.vstack([pca_train,pca_dev]))]:
        mean=points.mean(axis=0);cov=(points-mean).T@(points-mean)/len(points)
        vals,vecs=np.linalg.eigh(cov);axis=vecs[:,-1]
        pca[name]={'mean':mean.tolist(),'covariance':cov.tolist(),'eigenvalues':vals[::-1].tolist(),'first_axis':axis.tolist(),'training_rank1_projection':(((pca_train-mean)@axis)[:,None]*axis+mean).tolist()}
    pred=np.array([92.,84.,47.]);truth=np.array([87.,80.,55.])
    z=torch.tensor([[-1.],[1.]],dtype=torch.float64)
    target=torch.tensor([[-1.],[1.]],dtype=torch.float64)
    w=torch.tensor(.5,dtype=torch.float64,requires_grad=True)
    b=torch.tensor(.2,dtype=torch.float64,requires_grad=True)
    estimate=w*z+b;loss=((estimate-target)**2).mean();loss.backward()
    w2=float(w.detach()-.1*w.grad);b2=float(b.detach()-.1*b.grad)
    next_loss=float(((w2*z+b2-target)**2).mean())
    gradient={'input':z.tolist(),'target_standardized':target.tolist(),'w':.5,'b':.2,'prediction_standardized':estimate.detach().tolist(),'loss_standardized':float(loss.detach()),'grad_w':float(w.grad),'grad_b':float(b.grad),'learning_rate':.1,'updated_w':w2,'updated_b':b2,'updated_loss_standardized':next_loss,'target_mean':70.,'target_std':5.,'before_raw_rmse':math.sqrt(float(loss.detach()))*5,'after_raw_rmse':math.sqrt(next_loss)*5}
    rounded_input=np.array([70.49,70.51]);rounded_truth=np.array([70.,70.])
    numeric=numeric_matrix(rows,all_numeric)
    corrs={}
    for j,c in enumerate(all_numeric):
        if numeric[train,j].std()>0:corrs[c]=float(np.corrcoef(numeric[train,j],y[train])[0,1])
    result={'settings':{'torch':torch.__version__,'numpy':np.__version__,'seed_split':42,'scaling_std_ddof':0},'data':data,'target_scalers':target_scalers,'feature_scaling':scale_examples,'ols':ols,'toy_scaling':scale_toy,'toy_pca_fit_scope':pca,
      'source_rmse_example':{'prediction':pred.tolist(),'truth':truth.tolist(),'signed_errors':(pred-truth).tolist(),'squared_errors':((pred-truth)**2).tolist(),'mse':float(np.mean((pred-truth)**2)),'rmse':rmse(truth,pred)},
      'scaled_gradient':gradient,
      'rounding':{'halves':[76.5,77.5,-.5,.5],'halves_result':np.round([76.5,77.5,-.5,.5]).tolist(),'prediction':rounded_input.tolist(),'truth':rounded_truth.tolist(),'rounded':np.round(rounded_input).tolist(),'raw_rmse':rmse(rounded_truth,rounded_input),'rounded_rmse':rmse(rounded_truth,np.round(rounded_input))},
      'unequal_batches':{'batch_sizes':[128,128,128,128,88],'example_batch_mse':[1,1,1,1,9],'mean_of_means':float(np.mean([1,1,1,1,9])),'sample_weighted_mse':float(np.average([1,1,1,1,9],weights=[128,128,128,128,88]))},
      'text_feature_order':{'numeric':[1,2],'reviews':[3,4],'short_description':[5,6],'weights':[1,2,3,4,5,6],'correct_dot':int(np.dot([1,2,3,4,5,6],[1,2,3,4,5,6])),'swapped_dot':int(np.dot([1,2,5,6,3,4],[1,2,3,4,5,6]))},
      'training_only_correlations':corrs}
    (OUT/'mechanics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'target':data['target'],'small_split':{'train':len(train),'dev':len(dev)},'target_scalers':target_scalers,'ols':ols,'gradient':gradient,'rounding':result['rounding']},ensure_ascii=False))

if __name__=='__main__':
    main()
