"""Read fixed MF weights and fit visual t-SNE layouts; no predictor training."""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ.setdefault(k,'1')
import json,datetime
import numpy as np
from sklearn.manifold import TSNE
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/output/matrix-factorization-2017'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,j):Path(p).write_text(json.dumps(j,ensure_ascii=False,indent=2),encoding='utf-8')
def score(y,p):return {'n':len(y),'rmse':float(np.sqrt(np.mean((y.astype(float)-p.astype(float))**2))),'mae':float(np.mean(np.abs(y-p)))}
def main():
    main=read(OUT/'results.json');follow=read(OUT/'regularization-followup.json');runs=main['models']+follow['models']
    groups={}
    for r in runs:groups.setdefault(r['protocol']+'/'+r['config']['name'],[]).append(r)
    grouped={}
    for key,rr in groups.items():
        g={'protocol':rr[0]['protocol'],'config':rr[0]['config'],'seeds':[r['seed'] for r in rr],'best_epochs':[r['best_epoch'] for r in rr],'parameter_count':rr[0]['parameter_count'],'runs':[r['directory'].replace('\\','/') for r in rr]}
        for stop in ['selected','final']:
            for split in ['train','validation','test']:
                for metric in ['rmse','clipped_rmse','mae','outside']:
                    a=np.array([r['metrics'][stop+'_'+split][metric] for r in rr])
                    g[stop+'_'+split+'_'+metric]={'values':a.tolist(),'mean':float(a.mean()),'sd':float(a.std(ddof=1))}
        grouped[key]=g
    best=min((k for k in grouped if k.startswith('course-random/')),key=lambda k:grouped[k]['selected_validation_rmse']['mean'])
    exemplar=next(r for r in groups[best] if r['seed']==17)
    path=ROOT/exemplar['directory'];weights=dict(np.load(path/'selected.npz'));d=dict(np.load(OUT/'course-random-data.npz'));pred=np.load(path/'selected-predictions.npz')['test'];test=d['test'];y=d['y'][test]
    baselines={}
    for protocol in ['course-random','ml1m-random','ml1m-time']:
        b=read(OUT/(protocol+'-baselines.json'))
        baselines[protocol]=[r for r in b['rows'] if r['lambda']==b['selected_lambda'][r['kind']]]
    pop={}
    for name,counts in [('user',d['user_count'][d['u'][test]]),('item',d['item_count'][d['i'][test]])]:
        rows=[]
        for label,lo,hi in [('0',0,1),('1–9',1,10),('10–49',10,50),('50–199',50,200),('200+',200,10**9)]:
            m=(counts>=lo)&(counts<hi)
            if m.any():rows.append({'bin':label,**score(y[m],pred[m])})
        pop[name]=rows
    rating=[{'rating':v,**score(y[y==v],pred[y==v])} for v in range(1,6)]
    titles=read(OUT/'movie-titles.json')['course']
    # Genre feature label order is explicit; each film receives one plotting color.
    names=read(OUT/'data.json')['course-random']['genre_names']
    categories=['Documentary',"Children's",'Horror'];ids=[];labels=[]
    for movie in range(len(d['item_count'])):
        if d['item_count'][movie]<20:continue
        for c,g in enumerate(categories):
            if d['genre'][movie,names.index(g)]>0:ids.append(movie);labels.append(c);break
    ids=np.array(ids,np.int64);labels=np.array(labels,np.int64)
    if len(ids)>1200:
        chosen=np.sort(np.random.default_rng(20261115).choice(len(ids),1200,replace=False));ids=ids[chosen];labels=labels[chosen]
    features=weights['Q.weight'][ids]
    layouts={'movie_ids':ids,'labels':labels,'features':features}
    layout_meta=[]
    for seed in [17,29]:
        for perp in [20,50]:
            model=TSNE(n_components=2,perplexity=perp,init='pca',learning_rate='auto',max_iter=1000,random_state=seed,method='barnes_hut',n_jobs=1)
            xy=model.fit_transform(features);key=f'p{perp}-seed{seed}';layouts[key]=xy
            layout_meta.append({'key':key,'seed':seed,'perplexity':perp,'kl':float(model.kl_divergence_),'n_iter':int(model.n_iter_)})
            print('LAYOUT',key,'n',len(ids),'KL',model.kl_divergence_,flush=True)
    np.savez_compressed(OUT/'movie-embeddings-layouts.npz',**layouts)
    eligible=np.flatnonzero(d['item_count']>=20);q=weights['Q.weight'].astype(float);norm=np.linalg.norm(q,axis=1);neighbors=[]
    for query in [1,50,318]:
        sim=(q[eligible]@q[query])/np.maximum(norm[eligible]*norm[query],1e-20)
        ix=np.argsort(-sim,kind='stable');chosen=[int(eligible[k]) for k in ix if eligible[k]!=query][:6]
        neighbors.append({'query':query,'title':titles[str(query)],'neighbors':[{'movie':i,'title':titles[str(i)],'cosine':float(q[i]@q[query]/(norm[i]*norm[query])),'training_ratings':int(d['item_count'][i])} for i in chosen]})
    # Retain fixed first cases and the three largest test errors as separately labelled examples.
    cases=[]
    positions=list(range(3))+np.argsort(-np.abs(pred-y),kind='stable')[:3].tolist()
    for n in positions:
        row=int(test[n]);u=int(d['u'][row]);i=int(d['i'][row])
        factors=float(weights['P.weight'][u]@weights['Q.weight'][i])
        ub=float(weights.get('bu.weight',np.zeros((len(d['user_count']),1)))[u,0])
        ib=float(weights.get('bi.weight',np.zeros((len(d['item_count']),1)))[i,0])
        cases.append({'selection':'first fixed test records' if n<3 else 'largest absolute test errors','data_row':row,'user':u,'movie':i,'title':titles.get(str(i),str(i)),'rating':float(y[n]),'prediction':float(pred[n]),'mean':exemplar['training_mean'],'user_bias':ub,'item_bias':ib,'interaction':factors,'user_train_count':int(d['user_count'][u]),'movie_train_count':int(d['item_count'][i])})
    cold=[]
    for r in runs:
        if r['protocol']!='ml1m-time':continue
        dd=np.load(OUT/'ml1m-time-data.npz');w=np.load(ROOT/r['directory']/'selected.npz')
        cold.append({'run':r['directory'].replace('\\','/'),'max_unseen_P':float(np.abs(w['P.weight'][dd['user_count']==0]).max()),'max_unseen_Q':float(np.abs(w['Q.weight'][dd['item_count']==0]).max()),'test_groups':r['metrics']['selected_test_groups']})
    result={'model_count':len(runs),'updates':sum(r['updates'] for r in runs),'groups':grouped,'selected_course_configuration':best,'selection':'minimum mean selected validation RMSE across the three seeds; the displayed example uses seed17','exemplar':exemplar['directory'].replace('\\','/'),'baselines':baselines,'popularity_bins':pop,'rating_groups':rating,'cases':cases,'movie_neighbors':neighbors,'movie_layouts':{'n':len(ids),'run':exemplar['directory'].replace('\\','/'),'checkpoint_epoch':exemplar['best_epoch'],'eligibility':'training ratings >=20 and one of Documentary, Children or Horror','multiple_genre_color_priority':categories,'layout_parameters':layout_meta},'cold_start':cold}
    save(OUT/'analysis.json',result)
    print(json.dumps({'models':result['model_count'],'updates':result['updates'],'best':best,'rmse':grouped[best]['selected_test_rmse'],'tsne_n':len(ids),'groups':{k:{'epoch':v['best_epochs'],'validation':v['selected_validation_rmse']['mean'],'test':v['selected_test_rmse']['mean']} for k,v in grouped.items()}},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
