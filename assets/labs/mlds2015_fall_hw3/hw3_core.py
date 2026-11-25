"""Explicit finite-state algorithms for the Fall 2015 HW3 teaching lab."""
from itertools import product, groupby
from pathlib import Path
import csv
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize, nnls

TIE_ATOL=1e-12

def jsonable(x):
    if isinstance(x,np.ndarray):return jsonable(x.tolist())
    if isinstance(x,np.generic):return jsonable(x.item())
    if isinstance(x,float) and not np.isfinite(x):return '-inf' if x<0 else 'inf'
    if isinstance(x,dict):return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [jsonable(v) for v in x]
    return x

def first_max(values,keys=None,atol=TIE_ATOL):
    v=np.asarray(values,float);m=float(np.max(v))
    ids=np.flatnonzero(np.isclose(v,m,rtol=0,atol=atol))
    if keys is None:return int(ids[0])
    return int(min(ids,key=lambda i:tuple(keys[i])))

def log_values(a):
    with np.errstate(divide='ignore'):return np.log(np.asarray(a,float))

def enumerate_chain(unary,transition,start=None,end=None):
    u=np.asarray(unary,float);tr=np.asarray(transition,float);T,K=u.shape
    st=np.zeros(K) if start is None else np.asarray(start,float)
    en=np.zeros(K) if end is None else np.asarray(end,float)
    paths=np.array(list(product(range(K),repeat=T)),int)
    local=np.array([[u[t,y[t]] for t in range(T)] for y in paths])
    edge=np.array([[tr[y[t-1],y[t]] for t in range(1,T)] for y in paths])
    score=st[paths[:,0]]+local.sum(1)+edge.sum(1)+en[paths[:,-1]]
    z=float(logsumexp(score));p=np.exp(score-z);b=first_max(score,paths)
    return dict(paths=paths,unary_terms=local,transition_terms=edge,
                start_terms=st[paths[:,0]],end_terms=en[paths[:,-1]],
                scores=score,logZ=z,probability=p,best_index=b,
                best_path=paths[b],best_score=float(score[b]))

def viterbi(unary,transition,start=None,end=None):
    u=np.asarray(unary,float);tr=np.asarray(transition,float);T,K=u.shape
    st=np.zeros(K) if start is None else np.asarray(start,float)
    en=np.zeros(K) if end is None else np.asarray(end,float)
    delta=np.full((T,K),-np.inf);back=np.full((T,K),-1,int);delta[0]=st+u[0]
    prefixes=[(k,) for k in range(K)];candidates=[]
    for t in range(1,T):
        mat=delta[t-1,:,None]+tr+u[t,None,:];new=[]
        for k in range(K):
            j=first_max(mat[:,k],prefixes);back[t,k]=j;delta[t,k]=mat[j,k];new.append(prefixes[j]+(k,))
        candidates.append(mat);prefixes=new
    terminal=delta[-1]+en;k=first_max(terminal,prefixes);best_terminal=k;path=[k]
    for t in range(T-1,0,-1):k=int(back[t,k]);path.append(k)
    path=path[::-1]
    return dict(delta=delta,backpointer=back,candidates=np.asarray(candidates),
                terminal_scores=terminal,path=path,score=float(terminal[best_terminal]))

def forward_backward(unary,transition,start=None,end=None):
    u=np.asarray(unary,float);tr=np.asarray(transition,float);T,K=u.shape
    st=np.zeros(K) if start is None else np.asarray(start,float)
    en=np.zeros(K) if end is None else np.asarray(end,float)
    a=np.empty((T,K));b=np.empty((T,K));a[0]=st+u[0];b[-1]=en
    for t in range(1,T):a[t]=u[t]+logsumexp(a[t-1,:,None]+tr,axis=0)
    for t in range(T-2,-1,-1):b[t]=logsumexp(tr+u[t+1,None,:]+b[t+1,None,:],axis=1)
    z=float(logsumexp(a[-1]+en));node=np.exp(a+b-z)
    edge=np.array([np.exp(a[t,:,None]+tr+u[t+1,None,:]+b[t+1,None,:]-z) for t in range(T-1)])
    return dict(log_alpha=a,log_beta=b,logZ=z,node_marginals=node,edge_marginals=edge,
                beta_convention='excludes the current unary/emission')

def hmm_counts(observation_sequences,label_sequences,K,V,smoothing):
    start=np.zeros(K);trans=np.zeros((K,K));emit=np.zeros((K,V));state=np.zeros(K)
    for obs,y in zip(observation_sequences,label_sequences):
        start[y[0]]+=1
        for o,k in zip(obs,y):emit[k,o]+=1;state[k]+=1
        for a,b in zip(y[:-1],y[1:]):trans[a,b]+=1
    norm=lambda a:(a+smoothing)/(a+smoothing).sum(axis=-1,keepdims=True)
    return dict(start_counts=start,transition_counts=trans,emission_counts=emit,
                state_counts=state,pi=norm(start),transition=norm(trans),emission=norm(emit),
                prior=(state+smoothing)/(state.sum()+K*smoothing))

def expand_minimum_duration(unary,transition,minimum,start=None,end=None):
    # For N>=2: 1 -> 2 (self-loop) -> ... -> N -> next-phone phase 1.
    u=np.asarray(unary,float);tr=np.asarray(transition,float);T,K=u.shape;N=int(minimum)
    if N<2:raise ValueError('This phase illustration requires minimum >= 2.')
    names=[(k,p) for k in range(K) for p in range(N)]
    exu=np.column_stack([u[:,k] for k,p in names]);ext=np.full((K*N,K*N),-np.inf)
    for k in range(K):
        for p in range(N-1):ext[k*N+p,k*N+p+1]=tr[k,k]
        ext[k*N+1,k*N+1]=tr[k,k]
        for j in range(K):
            if j!=k:ext[k*N+N-1,j*N]=tr[k,j]
    st=np.full(K*N,-np.inf);en=np.full(K*N,-np.inf)
    for k in range(K):
        st[k*N]=0 if start is None else start[k]
        en[k*N+N-1]=0 if end is None else end[k]
    decoded=viterbi(exu,ext,st,en)
    return dict(states=names,unary=exu,transition=ext,start=st,end=en,decode=decoded,
                phone_path=[int(q)//N for q in decoded['path']])

def duration_valid(y,n):
    return all(sum(1 for _ in it)>=n for _,it in groupby(y))

def load_maps(directory):
    d=Path(directory)
    m39=dict(line.split()[:2] for line in (d/'48_39.map').read_text().splitlines() if line.strip())
    rows=[line.split() for line in (d/'48_idx_chr.map').read_text().splitlines() if line.strip()]
    chars={p:c for p,i,c in rows};indices={p:int(i) for p,i,c in rows}
    return m39,chars,indices

def collapse(sequence):
    return [x for x,_ in groupby(sequence)]

def trim_silence(sequence,silence='sil'):
    y=list(sequence);a=0;b=len(y)
    while a<b and y[a]==silence:a+=1
    while b>a and y[b-1]==silence:b-=1
    return y[a:b]

def phone_pipeline(phones,map39,chars):
    mapped=[map39[p] for p in phones];collapsed=collapse(mapped);trimmed=trim_silence(collapsed)
    return dict(input48=list(phones),mapped39=mapped,collapsed39=collapsed,trimmed39=trimmed,
                encoded_before_collapse=''.join(chars[p] for p in mapped),
                submission=''.join(chars[p] for p in trimmed))

def split_frame_id(frame_id):
    utterance,frame=frame_id.rsplit('_',1)
    return utterance,int(frame)

def order_frames(rows):
    groups={}
    for row in rows:
        u,i=split_frame_id(row['id']);groups.setdefault(u,[]).append((i,row))
    return [{'utterance':u,'frames':[r for _,r in sorted(v,key=lambda z:z[0])]} for u,v in groups.items()]

def edit_distance(reference,prediction):
    a=list(reference);b=list(prediction);m=len(a);n=len(b)
    d=np.zeros((m+1,n+1),int);d[:,0]=np.arange(m+1);d[0,:]=np.arange(n+1)
    back=[[None]*(n+1) for _ in range(m+1)]
    for i in range(1,m+1):back[i][0]='delete'
    for j in range(1,n+1):back[0][j]='insert'
    for i in range(1,m+1):
        for j in range(1,n+1):
            same=a[i-1]==b[j-1]
            values=[d[i-1,j-1]+(not same),d[i-1,j]+1,d[i,j-1]+1]
            z=int(np.argmin(values));d[i,j]=values[z];back[i][j]=['match' if same else 'substitute','delete','insert'][z]
    i=m;j=n;steps=[]
    while i or j:
        op=back[i][j];entry={'from_cell':[i,j],'operation':op}
        if op in ['match','substitute']:entry.update(reference=a[i-1],prediction=b[j-1]);i-=1;j-=1
        elif op=='delete':entry.update(reference=a[i-1],prediction=None);i-=1
        else:entry.update(reference=None,prediction=b[j-1]);j-=1
        entry['to_cell']=[i,j];steps.append(entry)
    steps=steps[::-1];counts={k:sum(s['operation']==k for s in steps) for k in ['substitute','delete','insert','match']}
    return dict(reference=a,prediction=b,matrix=d,distance=int(d[m,n]),alignment=steps,counts=counts,
                tie_order=['diagonal match/substitute','delete','insert'])

def evaluation_metrics(references,predictions):
    rows=[edit_distance(a,b) for a,b in zip(references,predictions)]
    distances=np.array([r['distance'] for r in rows]);lengths=np.array([len(a) for a in references])
    return dict(rows=rows,total_distance=int(distances.sum()),utterances=len(rows),
                reference_symbols=int(lengths.sum()),mean_distance=float(distances.mean()),
                corpus_phone_error_rate=float(distances.sum()/lengths.sum()),
                mean_per_utterance_phone_error_rate=float(np.mean(distances/lengths)))

def joint_feature(X,y,K):
    X=np.asarray(X,float);D=X.shape[1];unary=np.zeros((K,D));transition=np.zeros((K,K))
    for x,k in zip(X,y):unary[k]+=x
    for a,b in zip(y[:-1],y[1:]):transition[a,b]+=1
    return np.r_[unary.ravel(),transition.ravel()]

def chain_terms(X,w,K):
    X=np.asarray(X,float);w=np.asarray(w,float);D=X.shape[1]
    return X@w[:K*D].reshape(K,D).T,w[K*D:].reshape(K,K)

def candidate_features(X,K):
    paths=np.array(list(product(range(K),repeat=len(X))),int)
    return paths,np.array([joint_feature(X,y,K) for y in paths])

def structured_oracles(X,gold,w,K,loss_scale=1):
    paths,phi=candidate_features(X,K);w=np.asarray(w,float);score=phi@w
    gold_phi=joint_feature(X,gold,K);gold_score=float(gold_phi@w)
    loss=np.sum(paths!=np.asarray(gold),axis=1)*loss_scale
    margin=score+loss;slack=loss*(1+score-gold_score)
    ordinary=first_max(score,paths);mi=first_max(margin,paths);si=first_max(slack,paths)
    hinge=float(margin[mi]-gold_score)
    gradient=phi[mi]-gold_phi if hinge>0 else np.zeros_like(w)
    return dict(paths=paths,features=phi,scores=score,loss=loss,gold_feature=gold_phi,gold_score=gold_score,
                margin_objective=margin,slack_objective=slack,ordinary_index=ordinary,
                margin_index=mi,slack_index=si,ordinary_path=paths[ordinary],margin_path=paths[mi],
                slack_path=paths[si],hinge=hinge,subgradient=gradient)

def crf_example(X,gold,w,K):
    paths,phi=candidate_features(X,K);w=np.asarray(w,float);score=phi@w;z=float(logsumexp(score));p=np.exp(score-z)
    empirical=joint_feature(X,gold,K);expected=p@phi;centered=phi-expected
    hessian=centered.T@(p[:,None]*centered)
    unary,transition=chain_terms(X,w,K)
    return dict(paths=paths,features=phi,scores=score,logZ=z,probabilities=p,
                gold_feature=empirical,expected_feature=expected,nll=z-float(w@empirical),
                gradient=expected-empirical,hessian=hessian,
                forward_backward=forward_backward(unary,transition),
                viterbi=viterbi(unary,transition),unary=unary,transition=transition)

def crf_batch(examples,w,K,l2=0):
    rows=[crf_example(e['X'],e['y'],w,K) for e in examples];w=np.asarray(w,float)
    data_loss=float(np.mean([r['nll'] for r in rows]));g=np.mean([r['gradient'] for r in rows],axis=0)
    h=np.mean([r['hessian'] for r in rows],axis=0)
    return dict(examples=rows,mean_nll=data_loss,regularizer=float(.5*l2*w@w),
                objective=data_loss+float(.5*l2*w@w),data_gradient=g,gradient=g+l2*w,hessian=h+l2*np.eye(len(w)))

def ssvm_constraints(examples,K,loss_scale=1):
    rows=[];D=len(joint_feature(examples[0]['X'],examples[0]['y'],K))
    for i,e in enumerate(examples):
        paths,phi=candidate_features(e['X'],K);gold=joint_feature(e['X'],e['y'],K)
        for y,p in zip(paths,phi):
            loss=float(np.sum(y!=e['y'])*loss_scale)
            if loss:rows.append(dict(example=i,path=y,delta=gold-p,loss=loss))
    return rows,D

def solve_ssvm_qp(rows,D,N,c,selected=None):
    chosen=list(range(len(rows))) if selected is None else list(selected);M=len(chosen)
    deltas=np.array([rows[j]['delta'] for j in chosen],float).reshape(M,D)
    example=np.array([rows[j]['example'] for j in chosen],int);loss=np.array([rows[j]['loss'] for j in chosen],float)
    A=np.zeros((M+N,D+N));A[:M,:D]=deltas
    if M:A[np.arange(M),D+example]=1
    A[M:,D:]=np.eye(N);b=np.r_[loss,np.zeros(N)]
    q=np.r_[np.zeros(D),np.full(N,c)];H=np.diag(np.r_[np.ones(D),np.zeros(N)])
    z0=np.r_[np.zeros(D),np.full(N,max(loss,default=0))]
    fun=lambda z:.5*z[:D]@z[:D]+c*z[D:].sum()
    jac=lambda z:H@z+q
    opt=minimize(fun,z0,jac=jac,method='SLSQP',constraints={'type':'ineq','fun':lambda z:A@z-b,'jac':lambda z:A},
                 options={'ftol':1e-12,'maxiter':2000})
    z=opt.x;active=np.flatnonzero(A@z-b<1e-7)
    dual_active,_=nnls(A[active].T,jac(z),maxiter=max(10000,10*len(active)))
    positive=active[dual_active>1e-9]
    if len(positive):
        B=A[positive];kkt=np.block([[H,-B.T],[B,np.zeros((len(B),len(B)))]])
        rhs=np.r_[-q,b[positive]];sol=np.linalg.lstsq(kkt,rhs,rcond=None)[0]
        candidate=sol[:D+N];multipliers=sol[D+N:]
        if np.min(A@candidate-b)>-1e-8 and np.min(multipliers)>-1e-8:
            z=candidate;dual_all=np.zeros(M+N);dual_all[positive]=multipliers
        else:dual_all=np.zeros(M+N);dual_all[active]=dual_active
    else:dual_all=np.zeros(M+N);dual_all[active]=dual_active
    alpha=dual_all[:M];w=z[:D];xi=z[D:]
    primal=float(fun(z));dual=float(loss@alpha-.5*w@w)
    return dict(w=w,slack=xi,selected=chosen,alpha=alpha,slack_nonnegative_multiplier=dual_all[M:],
                primal=primal,dual=dual,gap=primal-dual,margins=A[:M]@z-loss,
                stationarity=jac(z)-A.T@dual_all,complementarity=dual_all*(A@z-b),
                optimizer_success=bool(opt.success),optimizer_message=str(opt.message))

def cutting_plane(examples,K,c,loss_scale=1,epsilon=1e-9):
    rows,D=ssvm_constraints(examples,K,loss_scale);N=len(examples);selected=[];trace=[]
    for iteration in range(len(rows)+1):
        q=solve_ssvm_qp(rows,D,N,c,selected);oracles=[];added=[]
        for i in range(N):
            ids=[j for j,r in enumerate(rows) if r['example']==i]
            v=[rows[j]['loss']-np.dot(q['w'],rows[j]['delta'])-q['slack'][i] for j in ids]
            j=ids[first_max(v,[rows[j]['path'] for j in ids])];violation=float(max(v))
            oracles.append({'example':i,'row':j,'path':rows[j]['path'],'violation':violation})
            if violation>epsilon and j not in selected:added.append(j)
        trace.append({'iteration':iteration,'qp':q,'oracles':oracles,'added':added})
        if not added:break
        selected.extend(added)
    return dict(constraints=rows,trace=trace,final=trace[-1]['qp'],epsilon=epsilon)
