"""Manual NumPy classification experiments for the original 2017 Fall HW2."""
import os
for _key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[_key]='1'
from pathlib import Path
import argparse,csv,json,time
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
BASE=Path(__file__).resolve().parent
OUT=BASE/'training'
def sigmoid(z):
    z=np.asarray(z,float);p=z>=0;r=np.empty_like(z);r[p]=1/(1+np.exp(-z[p]));e=np.exp(z[~p]);r[~p]=e/(1+e);return r
def bce(z,y):return np.logaddexp(0,z)-y*z
def write_json(path,obj):
    def cv(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,dict):return {k:cv(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [cv(v) for v in x]
        return x
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(cv(obj),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def metrics(z,y):
    p=sigmoid(z);pred=(p>=.5).astype(np.int8)
    return {'n':len(y),'correct':int((pred==y).sum()),'accuracy':float((pred==y).mean()),
            'bce':float(bce(z,y).mean()),'brier':float(((p-y)**2).mean()),
            'TP':int(((pred==1)&(y==1)).sum()),'TN':int(((pred==0)&(y==0)).sum()),
            'FP':int(((pred==1)&(y==0)).sum()),'FN':int(((pred==0)&(y==1)).sum())}
def load_data():
    a=np.load(OUT/'data.npz');X=a['X'].astype(float);y=a['y'].astype(float);tr=a['train_indices'];va=a['validation_indices']
    return X,y,a['Xtest'].astype(float),tr,va
def affine(X,mu,scale,w,b):return ((X-mu)/scale)@w+b
def save_model(path,w,b,mu,scale,step=0):
    np.savez_compressed(path,w=w,b=np.asarray(b),mu=mu,scale=scale,step=np.asarray(step))
def train_logistic(name,X,y,tr,va,normalized=True,lam=0.,steps=1500):
    dest=OUT/name;dest.mkdir(parents=True,exist_ok=True);t0=time.perf_counter()
    mu=X[tr].mean(0) if normalized else np.zeros(X.shape[1])
    sd=X[tr].std(0) if normalized else np.ones(X.shape[1]);scale=np.where(sd==0,1,sd)
    Z=(X[tr]-mu)/scale;V=(X[va]-mu)/scale;Y=y[tr]
    A=np.column_stack([Z,np.ones(len(Z))]);bound=float(np.linalg.eigvalsh(A.T@A/(4*len(A)))[-1]+lam)
    lr=.25 if normalized else 1/bound
    w=np.zeros(X.shape[1]);b=0.
    config={'name':name,'algorithm':'full-batch gradient descent, manual NumPy','dtype':'float64',
            'steps':steps,'learning_rate':lr,'lipschitz_upper_bound':bound,'lambda':lam,'normalization':normalized,
            'fit_indices':'training/data.npz:train_indices','selection':'minimum validation BCE among step0 and every25steps; ties keep earlier',
            'objective':'mean BCE + lambda/2 * sum(w^2), bias not penalized','threshold':.5,'positive_on_tie':True}
    write_json(dest/'config.json',config);save_model(dest/'initial.npz',w,b,mu,scale,0)
    history=[];snap=[];trace=[];best=float('inf');best_step=0;best_w=w.copy();best_b=b
    def evaluate(step):
        nonlocal best,best_step,best_w,best_b
        tm=metrics(Z@w+b,Y);vm=metrics(V@w+b,y[va])
        rec={'step':step,'train':tm,'validation':vm,'l2_penalty':float(lam*(w@w)/2),'weight_norm':float(np.linalg.norm(w))}
        history.append(rec);snap.append(np.r_[w,b])
        if vm['bce']<best:
            best=vm['bce'];best_step=step;best_w=w.copy();best_b=float(b)
    evaluate(0)
    for step in range(1,steps+1):
        z=Z@w+b;r=sigmoid(z)-Y;gw=Z.T@r/len(Z)+lam*w;gb=r.mean()
        loss=float(bce(z,Y).mean()+lam*(w@w)/2)
        if step==1:
            write_json(dest/'first-update.json',{'loss_before':loss,'mean_probability_before':float(sigmoid(z).mean()),
                 'w_before':w,'b_before':b,'gradient_w':gw,'gradient_b':gb,'learning_rate':lr,
                 'w_after':w-lr*gw,'b_after':b-lr*gb,'training_rows':len(Z)})
        w-=lr*gw;b-=lr*gb;trace.append([loss,float(np.sqrt(gw@gw+gb*gb))])
        if step==1:save_model(dest/'step1.npz',w,b,mu,scale,step)
        if step%25==0:evaluate(step)
    save_model(dest/'best.npz',best_w,best_b,mu,scale,best_step);save_model(dest/'last.npz',w,b,mu,scale,steps)
    np.savez_compressed(dest/'trace.npz',loss_and_gradient_norm=np.asarray(trace),checkpoint_steps=np.asarray([h['step'] for h in history]),parameters=np.asarray(snap))
    write_json(dest/'history.json',history)
    rec={'name':name,'best_step':best_step,'best':{'train':metrics(Z@best_w+best_b,Y),'validation':metrics(V@best_w+best_b,y[va])},
         'last':{'train':metrics(Z@w+b,Y),'validation':metrics(V@w+b,y[va])},'seconds':time.perf_counter()-t0}
    write_json(dest/'results.json',rec);print(json.dumps({'name':name,'best_step':best_step,'val':rec['best']['validation'],'seconds':rec['seconds']}),flush=True);return rec
def fit_gaussian(name,X,y,tr,va,ridge):
    dest=OUT/name;dest.mkdir(parents=True,exist_ok=True)
    mu=X[tr].mean(0);sd=X[tr].std(0);scale=np.where(sd==0,1,sd);Z=(X[tr]-mu)/scale;Y=y[tr]
    C1=Z[Y==1];C0=Z[Y==0];m1=C1.mean(0);m0=C0.mean(0)
    S1=(C1-m1).T@(C1-m1)/len(C1);S0=(C0-m0).T@(C0-m0)/len(C0)
    S=(len(C1)*S1+len(C0)*S0)/len(Z);e,U=np.linalg.eigh(S);cutoff=1e-10
    if ridge is None:
        keep=e>cutoff;w=U[:,keep]@((U[:,keep].T@(m1-m0))/e[keep]);method='eigh pseudoinverse, eigenvalues > 1e-10'
    else:w=np.linalg.solve(S+ridge*np.eye(len(mu)),m1-m0);method='solve(S + ridge*I, mu1-mu0)'
    b=float(-.5*(m1+m0)@w+np.log(len(C1)/len(C0)))
    save_model(dest/'best.npz',w,b,mu,scale,0)
    np.savez_compressed(dest/'sufficient-statistics.npz',mu1=m1,mu0=m0,cov1=S1,cov0=S0,shared_covariance=S,eigenvalues=e,eigenvectors=U,n1=len(C1),n0=len(C0))
    config={'name':name,'algorithm':'shared-covariance Gaussian maximum likelihood','ridge':ridge,'solver':method,
            'covariance_divisor':'class count for each class; pooled within-class scatter / training N','normalization':'training split only',
            'threshold':.5,'positive_on_tie':True,'eigenvalue_cutoff':cutoff,'rank':int(sum(e>cutoff))}
    write_json(dest/'config.json',config)
    rec={'name':name,'best_step':0,'best':{'train':metrics(affine(X[tr],mu,scale,w,b),y[tr]),'validation':metrics(affine(X[va],mu,scale,w,b),y[va])}}
    write_json(dest/'results.json',rec);print(json.dumps({'name':name,'val':rec['best']['validation']}),flush=True);return rec

def train_all():
    X,y,Xtest,tr,va=load_data();start=time.perf_counter();records=[]
    for lam in [0.,.0001,.001,.01]:
        name='logistic-std-lambda'+format(lam,'.4g')
        records.append(train_logistic(name,X,y,tr,va,True,lam))
    records.append(train_logistic('logistic-raw-control',X,y,tr,va,False,0.))
    for rho in [None,1e-6,.001,.1]:
        name='gaussian-pinv' if rho is None else 'gaussian-ridge'+format(rho,'.4g')
        records.append(fit_gaussian(name,X,y,tr,va,rho))
    def choose(rows):return min(rows,key=lambda r:(r['best']['validation']['bce'],r['name']))['name']
    selection={'criterion':'minimum validation BCE from the fixed training split; official-test labels are excluded from fitting and model selection, used for post-selection evaluation; prepare_data separately audits label counts and IDs',
               'logistic':choose([r for r in records if r['name'].startswith('logistic-')]),
               'generative':choose([r for r in records if r['name'].startswith('gaussian-')]),'best':choose(records),
               'candidate_validation_results':{r['name']:r['best']['validation'] for r in records}}
    write_json(OUT/'selection.json',selection);write_json(OUT/'training-summary.json',{'models':records,'training_seconds':time.perf_counter()-start})
    evaluate_all()
def model_parts(name,which='best'):
    a=np.load(OUT/name/(which+'.npz'));return a['mu'],a['scale'],a['w'],float(a['b'])
def test_labels():
    with (ROOT/'sources/datasets/ml2017-fall-hw2/correct_answer.csv').open(encoding='utf-8',newline='') as f:
        r=csv.DictReader(f);rows=list(r)
    assert [int(v['id']) for v in rows]==list(range(1,len(rows)+1))
    return np.array([int(v['label']) for v in rows],float)
def evaluate_all():
    X,y,Xtest,tr,va=load_data();selection=json.loads((OUT/'selection.json').read_text(encoding='utf-8'));yt=test_labels()
    summary=json.loads((OUT/'training-summary.json').read_text(encoding='utf-8'));result=[]
    for record in summary['models']:
        name=record['name'];out={}
        for which in ['best','last'] if (OUT/name/'last.npz').exists() else ['best']:
            mu,scale,w,b=model_parts(name,which)
            ztr=affine(X[tr],mu,scale,w,b);zv=affine(X[va],mu,scale,w,b);zt=affine(Xtest,mu,scale,w,b)
            np.savez_compressed(OUT/name/(which+'-predictions.npz'),train_logits=ztr,validation_logits=zv,official_test_logits=zt,
                                train_probabilities=sigmoid(ztr),validation_probabilities=sigmoid(zv),official_test_probabilities=sigmoid(zt),
                                train_predictions=(ztr>=0).astype(np.int8),validation_predictions=(zv>=0).astype(np.int8),official_test_predictions=(zt>=0).astype(np.int8))
            out[which]={'train':metrics(ztr,y[tr]),'validation':metrics(zv,y[va]),'official_test':metrics(zt,yt)}
        result.append({'name':name,'best_step':record['best_step'],'evaluation':out})
    prior=y[tr].mean();majority=int(prior>=.5)
    majority_metrics={k:{'n':len(v),'prediction':majority,'accuracy':float((v==majority).mean())} for k,v in [('train',y[tr]),('validation',y[va]),('official_test',yt)]}
    write_json(OUT/'evaluation.json',{'selection':selection,'models':result,'majority':majority_metrics,'test_label_role':'post-selection evaluation only'})
    for role in ['logistic','generative','best']:
        write_predictions(OUT/(role+'-prediction.csv'),Xtest,selection[role])
    diagnostics(X,y,Xtest,tr,va,yt,selection)
    print(json.dumps({'finished':True,'selected':{k:selection[k] for k in ['logistic','generative','best']},
                      'results':[{r['name']:r['evaluation']['best']['official_test']['accuracy']} for r in result]}),flush=True)
def diagnostics(X,y,Xtest,tr,va,yt,selection):
    name=selection['best'];mu,scale,w,b=model_parts(name);V=X[va];Y=y[va];z=affine(V,mu,scale,w,b)
    groups=json.loads((OUT/'data-report.json').read_text(encoding='utf-8'))['groups'];base=metrics(z,Y)
    perms=np.stack([np.random.default_rng(seed).permutation(len(va)) for seed in range(201,206)])
    np.savez_compressed(OUT/'importance-permutations.npz',permutations=perms,seeds=np.arange(201,206))
    importance=[]
    for group,cols in groups.items():
        rows=[]
        for j,perm in enumerate(perms):
            delta=((V[perm][:,cols]-V[:,cols])/scale[cols])@w[cols]
            m=metrics(z+delta,Y);rows.append({'seed':201+j,**m,'accuracy_drop':base['accuracy']-m['accuracy'],'bce_increase':m['bce']-base['bce']})
        importance.append({'group':group,'columns':cols,'runs':rows,'mean_accuracy_drop':np.mean([r['accuracy_drop'] for r in rows]),
                           'std_accuracy_drop':np.std([r['accuracy_drop'] for r in rows]),'mean_bce_increase':np.mean([r['bce_increase'] for r in rows])})
    importance.sort(key=lambda r:r['mean_bce_increase'],reverse=True)
    zt=affine(Xtest,mu,scale,w,b);pt=sigmoid(zt);pred=(pt>=.5).astype(int)
    calibration=[]
    for j in range(10):
        keep=(pt>=j/10)&((pt<(j+1)/10) if j<9 else (pt<=1))
        if keep.any():calibration.append({'low':j/10,'high':(j+1)/10,'n':int(keep.sum()),'mean_probability':pt[keep].mean(),'positive_fraction':yt[keep].mean()})
    selections={'first_three':[0,1,2],'first_false_positives':np.flatnonzero((pred==1)&(yt==0))[:3].tolist(),
                'first_false_negatives':np.flatnonzero((pred==0)&(yt==1))[:3].tolist()}
    with (ROOT/'sources/datasets/ml2017-fall-hw2/raw_data/test.csv').open(encoding='utf-8',newline='') as f:raw=list(csv.DictReader(f))
    examples=[]
    for reason,ids in selections.items():
        for i in ids:
            c=(Xtest[i]-mu)/scale*w
            examples.append({'selection':reason,'index':int(i),'id':int(i+1),'raw':{k:v.strip() for k,v in raw[i].items()},
                             'truth':int(yt[i]),'prediction':int(pred[i]),'probability':pt[i],'logit':zt[i],'bias':b,
                             'group_logit_contributions':{k:c[v].sum() for k,v in groups.items()}})
    Xt=X[tr];Yt=y[tr];wr=np.zeros(X.shape[1]);br=0.;unstable=[]
    for step in range(6):
        zz=Xt@wr+br;rr=sigmoid(zz)-Yt
        unstable.append({'step':step,'train_bce':bce(zz,Yt).mean(),'train_accuracy':((zz>=0)==Yt).mean(),'max_abs_logit':np.max(np.abs(zz))})
        wr-=.25*(Xt.T@rr/len(Xt));br-=.25*rr.mean()
    threshold_rows=[]
    for t in [.25,.5,.75]:
        yh=(pt>=t).astype(int);threshold_rows.append({'threshold':t,'correct':int((yh==yt).sum()),'accuracy':float((yh==yt).mean()),
                 'TP':int(((yh==1)&(yt==1)).sum()),'TN':int(((yh==0)&(yt==0)).sum()),'FP':int(((yh==1)&(yt==0)).sum()),'FN':int(((yh==0)&(yt==1)).sum())})
    write_json(OUT/'diagnostics.json',{'model':name,'validation_baseline':base,'importance':importance,'calibration_official_test':calibration,
          'examples':examples,'raw_features_at_normalized_learning_rate':unstable,'post_selection_threshold_examples':threshold_rows,
          'importance_interpretation':'Jointly permute the columns of one original attribute on validation; preserve each one-hot group, change its relation to other fields.'})
def write_predictions(path,X,name,threshold=.5):
    mu,scale,w,b=model_parts(name);prob=sigmoid(affine(X,mu,scale,w,b));pred=(prob>=threshold).astype(int)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['id','label']);writer.writerows((i+1,int(v)) for i,v in enumerate(pred))
    return pred
def predict(feature_path,output,role,threshold):
    with Path(feature_path).open(encoding='utf-8-sig',newline='') as f:
        r=csv.reader(f);header=next(r);X=np.asarray(list(r),dtype=float)
    expected=json.loads((OUT/'data-report.json').read_text(encoding='utf-8'))['headers']
    if header!=expected:raise ValueError('Feature columns must use the saved 106-column order.')
    sel=json.loads((OUT/'selection.json').read_text(encoding='utf-8'));name=sel.get(role,role)
    pred=write_predictions(output,X,name,threshold);print(json.dumps({'model':name,'rows':len(pred),'positive':int(pred.sum()),'output':str(output)}))
if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True);sub.add_parser('train');sub.add_parser('evaluate')
    q=sub.add_parser('predict');q.add_argument('--features',required=True);q.add_argument('--output',required=True);q.add_argument('--model',default='best');q.add_argument('--threshold',type=float,default=.5)
    a=p.parse_args()
    if a.command=='train':train_all()
    elif a.command=='evaluate':evaluate_all()
    else:predict(a.features,a.output,a.model,a.threshold)
