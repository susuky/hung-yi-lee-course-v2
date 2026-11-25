"""NumPy inference from the already trained, independently reviewed 2017 models."""
from pathlib import Path
import json,csv
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUTPUT=ROOT/'experiments/output/matrix-factorization-2017'
DATA=ROOT/'sources/data/mf2017'
DEFAULT='course-random-bias32-lambda0.1-seed17'

def load_model(name=DEFAULT,state='selected'):
    path=OUTPUT/name
    info=json.loads((path/'result.json').read_text('utf-8'))
    weights={k:v.astype(np.float64) for k,v in np.load(path/(state+'.npz')).items()}
    return weights,info

def load_data(protocol='course-random'):
    return dict(np.load(OUTPUT/(protocol+'-data.npz')))

def predict(weights,info,user_ids,movie_ids,genres=None,batch_size=16384):
    u=np.asarray(user_ids,dtype=np.int64);i=np.asarray(movie_ids,dtype=np.int64)
    chunks=[]
    for start in range(0,len(u),batch_size):
        a=u[start:start+batch_size];b=i[start:start+batch_size]
        pu=weights['P.weight'][a];qi=weights['Q.weight'][b]
        if info['config']['kind']=='mlp':
            h=np.concatenate([pu,qi],axis=1)
            for layer in [0,2]:
                h=np.maximum(h@weights[f'net.{layer}.weight'].T+weights[f'net.{layer}.bias'],0)
            z=(h@weights['net.4.weight'].T+weights['net.4.bias']).ravel()
        else:
            z=np.sum(pu*qi,axis=1)
        if info['config']['bias']:
            z=z+weights['bu.weight'][a,0]+weights['bi.weight'][b,0]
        if info['config']['kind']=='genre':
            g=np.asarray(genres[b],dtype=float)
            z=z+np.sum(weights['UG.weight'][a]*g,axis=1)+g@weights['G']
        chunks.append(info['training_mean']+info['training_scale']*z)
    return np.concatenate(chunks) if chunks else np.empty(0)

def metrics(y,p):
    y=np.asarray(y,dtype=np.float64);p=np.asarray(p,dtype=np.float64);e=p-y
    return {'n':len(y),'RMSE':float(np.sqrt(np.mean(e*e))),'MAE':float(np.mean(abs(e))),
            'clipped_RMSE':float(np.sqrt(np.mean((np.clip(p,1,5)-y)**2))),
            'outside_1_5':int(((p<1)|(p>5)).sum())}

def evaluate(name=DEFAULT,state='selected',split='test'):
    w,m=load_model(name,state);d=load_data(m['protocol']);ix=d[split]
    p=predict(w,m,d['u'][ix],d['i'][ix],d['genre'])
    return p,metrics(d['y'][ix],p)

def model_results():
    rows=[]
    for path in sorted(OUTPUT.glob('*-seed*/result.json')):
        r=json.loads(path.read_text('utf-8'))
        if r['seed'] in [17,29,43] and r['protocol'] in ['course-random','ml1m-random','ml1m-time']:
            r['model_name']=path.parent.name;rows.append(r)
    return rows

def grouped_results(protocol='course-random'):
    rows=[r for r in model_results() if r['protocol']==protocol];names=list(dict.fromkeys(r['config']['name'] for r in rows));out=[]
    for name in names:
        rr=[r for r in rows if r['config']['name']==name]
        row={'name':name,'seeds':[r['seed'] for r in rr],'parameters':rr[0]['parameter_count'],'config':rr[0]['config'],
             'best_epochs':[r['best_epoch'] for r in rr]}
        for split in ['train','validation','test']:
            values=np.array([r['metrics']['selected_'+split]['rmse'] for r in rr])
            row[split+'_RMSE_mean']=float(values.mean());row[split+'_RMSE_sd_ddof0']=float(values.std(ddof=0))
        out.append(row)
    return sorted(out,key=lambda r:r['validation_RMSE_mean'])

def read_movies(path=DATA/'course-hw5-movies.csv'):
    # The preserved course metadata uses Latin-1. The separator is ::, not comma.
    lines=Path(path).read_text('latin-1').splitlines()
    records={}
    for line in lines[1:]:
        ident,title,genres=line.split('::',2)
        records[int(ident)]={'title':title,'genres':genres.split('|')}
    return records

def read_users(path=DATA/'course-hw5-users.csv'):
    lines=Path(path).read_text('latin-1').splitlines();records={}
    for line in lines[1:]:
        ident,gender,age,occupation,zip_code=line.split('::',4)
        records[int(ident)]={'gender':gender,'age_code':int(age),'occupation_code':int(occupation),'zip':zip_code}
    return records

def genre_matrix(movies,n_items):
    names=sorted({g for v in movies.values() for g in v['genres']})
    result=np.zeros((n_items,len(names)),dtype=float)
    for ident,row in movies.items():
        for g in row['genres']:result[ident,names.index(g)]=1/len(row['genres'])
    return result,names

def submission(test_path,output_path,movies_path,users_path,model=DEFAULT,clip=False,state='selected'):
    movies=read_movies(movies_path);users=read_users(users_path)
    with Path(test_path).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    u=np.array([int(r['UserID']) for r in rows]);i=np.array([int(r['MovieID']) for r in rows])
    # The explicit joins retain each metadata record and the leading-zero ZIP strings.
    joined_users=[users[int(k)] for k in u];joined_movies=[movies[int(k)] for k in i]
    w,info=load_model(model,state)
    genres,_=genre_matrix(movies,len(w['Q.weight']))
    p=predict(w,info,u,i,genres)
    if clip:p=np.clip(p,1,5)
    output_path=Path(output_path);output_path.parent.mkdir(parents=True,exist_ok=True)
    with output_path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['TestDataID','Rating'])
        writer.writerows((r['TestDataID'],format(float(v),'.12g')) for r,v in zip(rows,p))
    return {'model':model,'state':state,'rows':len(rows),'clip':clip,'prediction_min':float(p.min()),'prediction_max':float(p.max()),
            'first_rows':[[r['TestDataID'],float(v)] for r,v in list(zip(rows,p))[:5]],'output':str(output_path)}

def movie_projection(name=DEFAULT,state='selected',limit=600,min_ratings=50,perplexity=30.,seed=17):
    from sklearn.manifold import TSNE
    w,info=load_model(name,state);d=load_data(info['protocol']);movies=read_movies()
    groups=[{'Drama','Musical'},{'Thriller','Horror','Crime'},{'Adventure','Animation',"Children's"}]
    candidates=[]
    for mid in sorted(movies):
        labels=[j for j,g in enumerate(groups) if g.intersection(movies[mid]['genres'])]
        if labels and mid<len(d['item_count']) and d['item_count'][mid]>=min_ratings:
            candidates.append((mid,labels))
    rng=np.random.default_rng(seed)
    selected=np.sort(rng.choice(len(candidates),size=min(limit,len(candidates)),replace=False))
    ids=np.array([candidates[j][0] for j in selected]);labels=np.array([candidates[j][1][0] for j in selected])
    features=w['Q.weight'][ids]
    ts=TSNE(n_components=2,perplexity=perplexity,init='pca',learning_rate='auto',max_iter=1000,random_state=seed)
    xy=ts.fit_transform(features)
    distances=((features[:,None,:]-features[None,:,:])**2).sum(-1)
    low=((xy[:,None,:]-xy[None,:,:])**2).sum(-1);np.fill_diagonal(distances,np.inf);np.fill_diagonal(low,np.inf)
    top=min(10,len(ids)-1);hi_n=np.argsort(distances,axis=1)[:,:top];lo_n=np.argsort(low,axis=1)[:,:top]
    retention=np.array([len(set(a)&set(b))/top for a,b in zip(hi_n,lo_n)])
    record={'model':name,'state':state,'movie_count':len(ids),'min_training_ratings':min_ratings,'perplexity':perplexity,'seed':seed,
            'init':'pca','learning_rate':'auto','max_iter':1000,'KL':float(ts.kl_divergence_),'n_iter':int(ts.n_iter_),
            'genre_groups':[sorted(g) for g in groups],'color_rule':'first matching group in the above order',
            'candidate_count':len(candidates),'mean_neighbor_retention':float(retention.mean()),'neighbor_count':top,
            'titles':[movies[int(k)]['title'] for k in ids],'all_matching_groups':[[j for j,g in enumerate(groups) if g.intersection(movies[int(k)]['genres'])] for k in ids]}
    return {'movie_ids':ids,'labels':labels,'features':features,'xy':xy,'neighbor_retention':retention},record
