"""2017 Fall HW2: read the original CSVs and reconstruct all 106 features."""
from pathlib import Path
import csv,json
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/'sources/datasets/ml2017-fall-hw2'
OUT=Path(__file__).resolve().parent/'training'
GROUPS={'age':[0],'fnlwgt':[1],'sex':[2],'capital_gain':[3],'capital_loss':[4],'hours_per_week':[5],
        'workclass':list(range(6,15)),'education':list(range(15,31)),'marital_status':list(range(31,38)),
        'occupation':list(range(38,53)),'relationship':list(range(53,59)),'race':list(range(59,64)),
        'native_country':list(range(64,106))}
def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        r=csv.reader(f); return next(r),list(r)
def reconstruct(rows,raw_header,header):
    d=[dict(zip(raw_header,[v.strip() for v in row])) for row in rows]
    a=np.zeros((len(rows),len(header)),dtype=np.int32)
    for i,row in enumerate(d):
        for k in ['age','fnlwgt','capital_gain','capital_loss','hours_per_week']:
            a[i,GROUPS[k][0]]=int(row[k])
        a[i,2]=int(row['sex']=='Male')
        for k in ['workclass','education','marital_status','occupation','relationship','race','native_country']:
            name='?_'+k if row[k]=='?' else row[k]
            indices=GROUPS[k];names=[header[j].strip() for j in indices]
            a[i,indices[names.index(name)]]=1
    return a,d
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    header,tr=csv_rows(DATA/'feature/X_train');te_header,te=csv_rows(DATA/'feature/X_test')
    X=np.array(tr,dtype=np.int32);Xtest=np.array(te,dtype=np.int32)
    _,yy=csv_rows(DATA/'feature/Y_train');y=np.array(yy,dtype=np.int8).reshape(-1)
    rh,rr=csv_rows(DATA/'raw_data/train.csv');rht,rrt=csv_rows(DATA/'raw_data/test.csv')
    R,raw=reconstruct(rr,rh,header);Rt,rawt=reconstruct(rrt,rht,header)
    assert header==te_header and np.array_equal(R,X) and np.array_equal(Rt,Xtest)
    assert np.array_equal(y,np.array([int(v['income']=='>50K') for v in raw]))
    rng=np.random.default_rng(17);train=[];val=[]
    for cls in [0,1]:
        ids=np.flatnonzero(y==cls);ids=rng.permutation(ids);n=int(np.floor(.2*len(ids)))
        val.extend(ids[:n]);train.extend(ids[n:])
    train=rng.permutation(np.array(train));val=rng.permutation(np.array(val))
    np.savez_compressed(OUT/'data.npz',X=X,y=y,Xtest=Xtest,train_indices=train,validation_indices=val)
    means=X[train].mean(0);scales=X[train].std(0);zero=np.flatnonzero(scales==0)
    Z=(X[train]-means)/np.where(scales==0,1,scales);evals=np.linalg.eigvalsh(Z.T@Z/len(Z))
    edu={}
    for r in raw+rawt:edu.setdefault(r['education'],set()).add(int(r['education_num']))
    ah,ar=csv_rows(DATA/'correct_answer.csv')
    rec={'data_sources':'Official ntumlta/2017fall-ml-hw2 preserved CSVs','rows':{'train':len(X),'official_test':len(Xtest)},
         'labels':{'train':np.bincount(y).tolist(),'official_test':np.bincount(np.array(ar,dtype=int)[:,1]).tolist()},
         'headers':header,'groups':GROUPS,'raw_attributes':rh,'features_reconstructed_exact':{'train_values':int(X.size),'test_values':int(Xtest.size)},
         'missing_as_category':{k:{'train':sum(r[k]=='?' for r in raw),'official_test':sum(r[k]=='?' for r in rawt)} for k in ['workclass','occupation','native_country']},
         'education_num_by_education':{k:sorted(v) for k,v in edu.items()},'education_num_in_provided_features':False,
         'split':{'seed':17,'method':'within each label, permute; floor(.2*class_count) validation; separately permute each combined split',
                  'train_rows':len(train),'validation_rows':len(val),'train_labels':np.bincount(y[train]).tolist(),'validation_labels':np.bincount(y[val]).tolist()},
         'train_only_mean':means.tolist(),'train_only_std':scales.tolist(),'zero_std_features':[header[i] for i in zero],
         'standardized_covariance_eigenvalues':evals.tolist(),'centered_rank_at_1e-10':int(np.count_nonzero(evals>1e-10)),
         'onehot_group_sums':{k:sorted(np.unique(X[:,v].sum(1)).tolist()) for k,v in GROUPS.items() if len(v)>1},
         'first_train_record':{'raw':raw[0],'nonzero_feature_values':{header[i]:int(X[0,i]) for i in np.flatnonzero(X[0])},'label':int(y[0])},
         'first_test_record':{'raw':rawt[0],'nonzero_feature_values':{header[i]:int(Xtest[0,i]) for i in np.flatnonzero(Xtest[0])}},
         'answer_file':{'rows':len(ar),'id_first':ar[0][0],'id_last':ar[-1][0],'ids_in_order':all(int(row[0])==i+1 for i,row in enumerate(ar)),
                        'use':'preparation ID/count audit; excluded from fitting and model selection; evaluation after selection; not stored in training data.npz'}}
    i=[header.index(v) for v in ['?_occupation','?_workclass',' Never-worked']]
    rec['exact_feature_relation']={'formula':'?_occupation = ?_workclass + Never-worked','all_train_exact':bool(np.all(X[:,i[0]]==X[:,i[1]]+X[:,i[2]])),'all_official_test_exact':bool(np.all(Xtest[:,i[0]]==Xtest[:,i[1]]+Xtest[:,i[2]]))}
    fullsd=X.std(0);fullz=(X-X.mean(0))/np.where(fullsd==0,1,fullsd);fullev=np.linalg.eigvalsh(fullz.T@fullz/len(X))
    rec['full_train_centered_rank_at_1e-10']=int(np.count_nonzero(fullev>1e-10))
    rare=np.flatnonzero(X[:,header.index(' Holand-Netherlands')])
    rec['rare_category']={'name':'Holand-Netherlands','train_original_indices':rare.tolist(),'in_validation':np.intersect1d(rare,val).tolist()}
    (OUT/'data-report.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:rec[k] for k in ['rows','labels','split','zero_std_features','centered_rank_at_1e-10','features_reconstructed_exact']},ensure_ascii=False))
if __name__=='__main__':main()
