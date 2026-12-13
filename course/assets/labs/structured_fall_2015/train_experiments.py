"""Eight fully recorded linear-chain training experiments (NumPy, float64)."""
from pathlib import Path
import argparse,csv,itertools,json,time
import numpy as np

TIE_ATOL=1e-12
TEACHER=[1.1,-.6,-.9,.8,.35,-.25,-.15,.45,.2,-.2,-.1,.1]

def default_config():
    return dict(seed=314159,classes=2,features=2,lengths=[3,4],
        train_count=24,valid_count=12,test_count=12,teacher_theta=TEACHER,
        teacher_temperature=1.,perceptron_epochs=30,perceptron_eta=1.,
        ssvm_C=[.05,.2,1.],crf_l2=[0.,.05,.2],optimizer_steps=300,
        checkpoint_every=10,learning_rate=.1,epsilon=1e-8)

def native(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):native(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [native(v) for v in x]
    return x

def save_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(native(obj),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def number(x):
    if isinstance(x,(float,np.floating)):return format(float(x),'.17g')
    if isinstance(x,(tuple,list,dict,np.ndarray)):return json.dumps(native(x),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    return x

def save_csv(path,rows,columns=None):
    rows=list(rows);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if columns is None:columns=list(rows[0]) if rows else []
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
        for r in rows:w.writerow({k:number(r.get(k,'')) for k in columns})

def first_max(v):
    a=np.asarray(v);return int(np.flatnonzero(a>=a.max()-TIE_ATOL)[0])

def softmax(v):
    z=np.asarray(v,dtype=np.float64);m=z.max();e=np.exp(z-m)
    return e/e.sum(),float(m+np.log(e.sum()))

def parameter_names(K,F):
    return ([f'emission[{k},{f}]' for k in range(K) for f in range(F)]+
        [f'transition[{a},{b}]' for a in range(K) for b in range(K)]+
        [f'start[{k}]' for k in range(K)]+[f'end[{k}]' for k in range(K)])

def chain_features(X,y,K):
    X=np.asarray(X,dtype=np.float64);T,F=X.shape
    e=np.zeros((K,F));tr=np.zeros((K,K));st=np.zeros(K);en=np.zeros(K)
    for t,k in enumerate(y):e[k]+=X[t]
    for a,b in zip(y[:-1],y[1:]):tr[a,b]+=1.
    st[y[0]]=1.;en[y[-1]]=1.
    return np.r_[e.ravel(),tr.ravel(),st,en]

def make_problem(record,K):
    X=np.asarray(record['X'],dtype=np.float64);gold=np.asarray(record['gold'],dtype=int)
    labels=np.asarray(list(itertools.product(range(K),repeat=len(X))),dtype=int)
    phi=np.asarray([chain_features(X,y,K) for y in labels])
    gi=int(np.flatnonzero(np.all(labels==gold,axis=1))[0])
    return dict(record=record,X=X,gold=gold,labels=labels,phi=phi,gold_index=gi,
        gold_phi=phi[gi],delta=np.mean(labels!=gold,axis=1))

def generate_data(cfg,output):
    K=cfg['classes'];F=cfg['features'];theta=np.asarray(cfg['teacher_theta'],dtype=float)
    assert len(theta)==K*F+K*K+2*K
    assert cfg['teacher_temperature']>0 and cfg['epsilon']>0
    problems={};manifest={}
    for split,offset in [('train',101),('valid',202),('test',303)]:
        seed=int(cfg['seed'])+offset;rng=np.random.default_rng(seed);rows=[]
        for i in range(cfg[split+'_count']):
            T=int(cfg['lengths'][i%len(cfg['lengths'])])
            X=np.round(rng.normal(0,.85,(T,F)),4)
            labels=np.asarray(list(itertools.product(range(K),repeat=T)),dtype=int)
            phi=np.asarray([chain_features(X,y,K) for y in labels])
            scores=phi@theta;prob,lz=softmax(scores/cfg['teacher_temperature'])
            u=float(rng.random());gi=int(np.searchsorted(np.cumsum(prob),u,side='right'))
            gi=min(gi,len(labels)-1)
            rows.append(dict(id=i,split=split,X=X,gold=labels[gi],length=T,
                teacher_uniform=u,teacher_sample_index=gi,teacher_map_index=first_max(scores),
                teacher_gold_probability=float(prob[gi]),teacher_scores=scores,
                teacher_probabilities=prob,teacher_logZ=lz))
        save_json(output/'data'/f'{split}.json',rows)
        problems[split]=[make_problem(native(r),K) for r in rows]
        manifest[split]=dict(seed=seed,count=len(rows),tokens=sum(r['length'] for r in rows),
            path=f'data/{split}.json')
    rng=np.random.default_rng(int(cfg['seed'])+404)
    orders=np.asarray([rng.permutation(cfg['train_count']) for _ in range(cfg['perceptron_epochs'])])
    np.save(output/'data'/'orders.npy',orders)
    manifest['orders']=dict(seed=int(cfg['seed'])+404,path='data/orders.npy',shape=list(orders.shape))
    save_json(output/'data'/'manifest.json',manifest)
    return problems,orders,manifest

def batch(theta,problems):
    n=len(problems);M=max(len(p['labels']) for p in problems);P=len(theta)
    scores=np.zeros((n,M));probs=np.zeros((n,M));la_scores=np.zeros((n,M))
    expect=np.zeros((n,P));gold_phi=np.asarray([p['gold_phi'] for p in problems])
    nll=np.zeros(n);hinge=np.zeros(n);perceptron_loss=np.zeros(n)
    pred=np.zeros(n,dtype=int);oracle=np.zeros(n,dtype=int);gold_score=np.zeros(n)
    for i,p in enumerate(problems):
        s=p['phi']@theta;pr,lz=softmax(s);j=first_max(s);aug=s+p['delta'];a=first_max(aug)
        m=len(s);scores[i,:m]=s;probs[i,:m]=pr;la_scores[i,:m]=aug
        expect[i]=pr@p['phi'];gold_score[i]=s[p['gold_index']]
        nll[i]=lz-gold_score[i];hinge[i]=max(0.,float(aug.max()-gold_score[i]))
        perceptron_loss[i]=max(0.,float(s.max()-gold_score[i]))
        pred[i]=j;oracle[i]=a
    diff=np.asarray([p['phi'][a]-p['gold_phi'] for p,a in zip(problems,oracle)])
    return dict(candidate_scores=scores,candidate_probabilities=probs,
        loss_augmented_scores=la_scores,expected_features=expect,gold_features=gold_phi,
        nll=nll,hinge=hinge,perceptron_loss=perceptron_loss,predicted_index=pred,
        oracle_index=oracle,gold_score=gold_score,hinge_gradient_per_sequence=diff,
        nll_gradient_per_sequence=expect-gold_phi)

def metrics(theta,problems):
    b=batch(theta,problems);wrong=0;sent_wrong=0;total=0;examples=[]
    for p,j in zip(problems,b['predicted_index']):
        pred=p['labels'][j];d=int(np.count_nonzero(pred!=p['gold']));wrong+=d
        sent_wrong+=int(d>0);total+=len(pred)
        examples.append(dict(id=p['record']['id'],gold=p['gold'],prediction=pred,
            wrong_tokens=d,length=len(pred),hamming_fraction=d/len(pred)))
    return dict(token_error=wrong/total,token_accuracy=1-wrong/total,
        sentence_error=sent_wrong/len(problems),sentence_accuracy=1-sent_wrong/len(problems),
        wrong_tokens=wrong,tokens=total,wrong_sentences=sent_wrong,sentences=len(problems),
        mean_hamming_fraction=float(np.mean([r['hamming_fraction'] for r in examples])),
        mean_nll=float(b['nll'].mean()),mean_perceptron_loss=float(b['perceptron_loss'].mean()),
        sum_hinge=float(b['hinge'].sum()),theta_norm=float(np.linalg.norm(theta))),b,examples

def objective(theta,problems,model):
    b=batch(theta,problems)
    if model['family']=='ssvm':
        data=model['C_n']*float(b['hinge'].sum());pen=.5*float(theta@theta)
        g=theta+model['C_n']*b['hinge_gradient_per_sequence'].sum(0)
    elif model['family']=='crf':
        data=float(b['nll'].mean());pen=.5*model['l2']*float(theta@theta)
        g=b['nll_gradient_per_sequence'].mean(0)+model['l2']*theta
    else:
        data=float(b['perceptron_loss'].mean());pen=0.;g=None
    return dict(objective=data+pen,data_term=data,penalty=pen),g,b

def decode_details(theta,p,K,F):
    j=K*F;e=theta[:j].reshape(K,F);tr=theta[j:j+K*K].reshape(K,K);j+=K*K
    st=theta[j:j+K];en=theta[j+K:j+2*K];X=p['X'];T=len(X);unary=X@e.T
    scores=p['phi']@theta;prob,lz=softmax(scores);ei=first_max(scores)
    dp=np.zeros((T,K));dp[0]=st+unary[0];prefix=[(k,) for k in range(K)];dptrace=[]
    for t in range(1,T):
        prev=prefix;prefix=[]
        for k in range(K):
            terms=dp[t-1]+tr[:,k]+unary[t,k]
            ties=np.flatnonzero(terms>=terms.max()-TIE_ATOL)
            a=min(ties,key=lambda a:prev[a]);dp[t,k]=terms[a];prefix.append(prev[a]+(k,))
            dptrace.append(dict(time=t,state=k,predecessor=int(a),terms=terms,prefix=prefix[-1]))
    terminal=dp[-1]+en;ties=np.flatnonzero(terminal>=terminal.max()-TIE_ATOL)
    end=min(ties,key=lambda k:prefix[k]);path=prefix[end]
    la=np.zeros((T,K));lb=np.zeros((T,K));la[0]=st+unary[0];lb[-1]=en
    fa=[];ba=[]
    for t in range(1,T):
        terms=la[t-1,:,None]+tr+unary[t,None,:]
        la[t]=[softmax(terms[:,k])[1] for k in range(K)]
        fa.append(dict(time=t,terms=terms))
    for t in range(T-2,-1,-1):
        terms=tr+unary[t+1,None,:]+lb[t+1,None,:]
        lb[t]=[softmax(terms[k])[1] for k in range(K)]
        ba.append(dict(time=t,terms=terms))
    node=np.exp(la+lb-lz)
    edge=np.asarray([np.exp(la[t,:,None]+tr+unary[t+1,None,:]+lb[t+1,None,:]-lz) for t in range(T-1)])
    expected=prob@p['phi'];cov=(p['phi']-expected).T@(prob[:,None]*(p['phi']-expected))
    aug=scores+p['delta'];oi=first_max(aug)
    return dict(id=p['record']['id'],X=X,gold=p['gold'],labels=p['labels'],features=p['phi'],
        scores=scores,probabilities=prob,logZ=lz,gold_index=p['gold_index'],
        prediction=p['labels'][ei],predicted_index=ei,gold_score=float(scores[p['gold_index']]),
        loss_augmented_scores=aug,oracle_index=oi,oracle_path=p['labels'][oi],
        hamming_fraction=p['delta'],unary=unary,transitions=tr,start=st,end=en,
        dp=dp,dp_trace=dptrace,terminal_scores=terminal,dp_path=path,
        log_forward=la,forward_terms=fa,log_backward=lb,backward_terms=ba,
        node_marginals=node,edge_marginals=edge,expected_features=expected,
        gold_features=p['gold_phi'],nll=float(lz-scores[p['gold_index']]),
        nll_gradient=expected-p['gold_phi'],nll_hessian=cov,
        hinge=float(aug.max()-scores[p['gold_index']]),
        hinge_gradient=p['phi'][oi]-p['gold_phi'])

def model_specs(cfg):
    fmt=lambda z:format(z,'.8g').replace('.','p')
    return [dict(id='perceptron',family='perceptron',average=False),
        dict(id='averaged-perceptron',family='perceptron',average=True)]+[
        dict(id='ssvm-c-'+fmt(c),family='ssvm',C_n=c) for c in cfg['ssvm_C']]+[
        dict(id='crf-l2-'+fmt(l),family='crf',l2=l) for l in cfg['crf_l2']]

def train_model(spec,cfg,data,orders,output):
    folder=output/'models'/spec['id'];folder.mkdir(parents=True,exist_ok=True)
    P=len(cfg['teacher_theta']);theta=np.zeros(P);average_sum=np.zeros(P);acc=np.zeros(P)
    checkpoints=[];history=[];updates=[];best_key=None;best_theta=None;best_step=0
    def checkpoint(step,active):
        nonlocal best_key,best_theta,best_step
        tr,_,_=metrics(active,data['train']);va,_,_=metrics(active,data['valid'])
        ob,_,_=objective(active,data['train'],spec)
        row=dict(step=step,epoch=(step/cfg['train_count'] if spec['family']=='perceptron' else None),
            theta=active.copy(),live_theta=theta.copy(),train=tr,valid=va,**ob)
        checkpoints.append(row)
        key=(va['token_error'],va['sentence_error'],step)
        if best_key is None or key<best_key:best_key=key;best_theta=active.copy();best_step=step
    checkpoint(0,theta)
    if spec['family']=='perceptron':
        count=0;cumulative_mistakes=0;M=max(len(p['labels']) for p in data['train'])
        for epoch,order in enumerate(orders,1):
            for i in order:
                count+=1;p=data['train'][i];before=theta.copy();scores=p['phi']@before
                j=first_max(scores);mistake=not np.array_equal(p['labels'][j],p['gold'])
                delta=p['gold_phi']-p['phi'][j] if mistake else np.zeros(P)
                change=cfg['perceptron_eta']*delta;theta=before+change;average_sum+=theta
                active=average_sum/count if spec['average'] else theta
                cumulative_mistakes+=int(mistake);after_scores=p['phi']@theta
                padded=np.zeros(M);padded[:len(scores)]=scores
                updates.append(dict(step=count,sample_index=int(i),theta_before=before,
                    theta_after=theta.copy(),active_theta=active.copy(),gradient=-delta,
                    change=change,average_sum=average_sum.copy(),candidate_scores_before=padded,
                    predicted_index=j,gold_index=p['gold_index'],candidate_count=len(scores),
                    wrong_before=int(mistake),online_loss_before=float(scores.max()-scores[p['gold_index']]),
                    online_loss_after=float(after_scores.max()-after_scores[p['gold_index']])))
                history.append(dict(step=count,epoch=epoch,sample_index=int(i),mistake=int(mistake),
                    cumulative_mistakes=cumulative_mistakes,update_norm=float(np.linalg.norm(change)),
                    active_norm=float(np.linalg.norm(active)),live_norm=float(np.linalg.norm(theta)),
                    online_loss_before=updates[-1]['online_loss_before'],
                    online_loss_after=updates[-1]['online_loss_after']))
            checkpoint(count,active)
        last=active.copy()
    else:
        for step in range(1,cfg['optimizer_steps']+1):
            before=theta.copy();ob,g,b=objective(before,data['train'],spec);old_acc=acc.copy()
            acc+=g*g;change=-cfg['learning_rate']*g/(np.sqrt(acc)+cfg['epsilon']);theta=before+change
            new,_,_=objective(theta,data['train'],spec)
            updates.append(dict(step=step,theta_before=before,theta_after=theta.copy(),
                active_theta=theta.copy(),gradient=g.copy(),accumulator_before=old_acc,
                accumulator_after=acc.copy(),change=change,
                candidate_scores_before=b['candidate_scores'],candidate_probabilities_before=b['candidate_probabilities'],
                loss_augmented_scores_before=b['loss_augmented_scores'],expected_features=b['expected_features'],
                gold_features=b['gold_features'],nll_per_sequence=b['nll'],hinge_per_sequence=b['hinge'],
                hinge_gradient_per_sequence=b['hinge_gradient_per_sequence'],
                nll_gradient_per_sequence=b['nll_gradient_per_sequence'],oracle_indices=b['oracle_index'],
                predicted_indices=b['predicted_index']))
            history.append(dict(step=step,objective_before=ob['objective'],objective_after=new['objective'],
                data_term_before=ob['data_term'],penalty_before=ob['penalty'],
                gradient_norm=float(np.linalg.norm(g)),update_norm=float(np.linalg.norm(change)),
                theta_norm=float(np.linalg.norm(theta))))
            if step%cfg['checkpoint_every']==0 or step==cfg['optimizer_steps']:checkpoint(step,theta)
        last=theta.copy()
    arrays={k:np.asarray([u[k] for u in updates]) for k in updates[0]}
    np.savez_compressed(folder/'updates.npz',**arrays)
    np.savez_compressed(folder/'weights.npz',initial=np.zeros(P),best=best_theta,last=last,live_last=theta)
    save_csv(folder/'history.csv',history);save_json(folder/'checkpoints.json',checkpoints)
    selected={}
    for stage,w in [('initial',np.zeros(P)),('best',best_theta),('last',last)]:
        selected[stage]={}
        for split,problems in data.items():
            met,_,rows=metrics(w,problems)
            selected[stage][split]=met
            save_json(folder/'predictions'/f'{stage}-{split}.json',dict(theta=w,metrics=met,examples=rows,
                details=[decode_details(w,p,cfg['classes'],cfg['features']) for p in problems]))
    save_json(folder/'model.json',dict(spec=spec,best_step=best_step,updates=len(updates),
        sequence_presentations=(len(updates) if spec['family']=='perceptron' else len(updates)*cfg['train_count']),
        parameter_count=P,selected=selected))
    print(f"{spec['id']}: {len(updates)} updates; best={best_step}; valid token acc={selected['best']['valid']['token_accuracy']:.6f}; test token acc={selected['best']['test']['token_accuracy']:.6f}",flush=True)
    return dict(**spec,best_step=best_step,updates=len(updates),
        sequence_presentations=(len(updates) if spec['family']=='perceptron' else len(updates)*cfg['train_count']),
        parameter_count=P,path=f'models/{spec["id"]}',selected=selected)

def run_experiment(output,config=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    cfg=default_config();cfg.update(config or {});start=time.perf_counter()
    save_json(output/'config.json',cfg)
    data,orders,manifest=generate_data(cfg,output)
    specs=model_specs(cfg);models=[train_model(s,cfg,data,orders,output) for s in specs]
    rank=min(range(len(models)),key=lambda i:(models[i]['selected']['best']['valid']['token_error'],
        models[i]['selected']['best']['valid']['sentence_error'],i))
    label_counts=np.bincount(np.concatenate([p['gold'] for p in data['train']]),minlength=cfg['classes'])
    majority=int(np.argmax(label_counts));baselines={}
    for split,ps in data.items():
        wrong=sum(np.count_nonzero(p['gold']!=majority) for p in ps);total=sum(len(p['gold']) for p in ps)
        baselines[split]=dict(label=majority,token_accuracy=1-wrong/total,
            sentence_accuracy=float(np.mean([np.all(p['gold']==majority) for p in ps])))
    result=dict(schema_version=1,task='Synthetic linear-chain labeling',config=cfg,
        parameter_names=parameter_names(cfg['classes'],cfg['features']),datasets=manifest,
        tie_rule='Lexicographically first path within 1e-12 of the maximum computed score.',
        checkpoint_selection=['validation token error','validation sentence error','earlier step'],
        model_selection=['validation token error','validation sentence error','listed model order'],
        average_definition='Arithmetic mean of the live parameter vector after every training presentation, including presentations without an update.',
        ssvm_definition='.5 ||theta||^2 + C_n sum_i max_y [HammingFraction(y,gold_i) + score(y) - score(gold_i)]',
        crf_definition='mean_i NLL_i + .5 lambda ||theta||^2',
        regularization_scope='All emission, transition, start and end parameters.',
        adagrad_definition='S <- S + g^2; theta <- theta - eta*g/(sqrt(S)+epsilon); full batch; no clipping.',
        score_distribution='exp(score)/sum exp(score) is recorded for every model; CRF directly optimizes its negative log-likelihood.',
        models=models,selected_model=models[rank]['id'],majority_baseline=baselines,
        total_updates=sum(m['updates'] for m in models),
        total_sequence_presentations=sum(m['sequence_presentations'] for m in models),
        elapsed_seconds=time.perf_counter()-start)
    save_json(output/'results.json',result)
    print(json.dumps(dict(status='completed',models=len(models),updates=result['total_updates'],
        selected_model=result['selected_model'],elapsed_seconds=result['elapsed_seconds'])),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--config')
    a=p.parse_args();run_experiment(a.output,json.loads(Path(a.config).read_text(encoding='utf-8')) if a.config else None)
