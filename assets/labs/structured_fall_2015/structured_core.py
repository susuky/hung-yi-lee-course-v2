"""Transparent float64 examples for autumn 2015 structured learning.
All arrays are supplied by data.json. Candidate order and tie rule are explicit.
"""
from __future__ import annotations
import itertools, math, heapq
from pathlib import Path
import numpy as np
TIE_ATOL=1e-12

def array(x): return np.asarray(x,dtype=np.float64)
def jsonable(x):
    if isinstance(x,np.ndarray):return jsonable(x.tolist())
    if isinstance(x,np.generic):return jsonable(x.item())
    if isinstance(x,dict):return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [jsonable(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x):return 'Infinity' if x>0 else '-Infinity' if x<0 else 'NaN'
    return x
def first_max(x,atol=TIE_ATOL):
    x=array(x);return int(np.flatnonzero(x>=np.max(x)-atol)[0])
def softmax(x):
    x=array(x);a=np.exp(x-np.max(x));return a/a.sum()
def logsumexp(x):
    x=array(x);m=x.max();return float(m+np.log(np.exp(x-m).sum()))
def five_point(fun,x,h=1e-4):
    x=array(x);ans=np.empty_like(x)
    for i in np.ndindex(x.shape):
        e=np.zeros_like(x);e[i]=h
        ans[i]=(fun(x-2*e)-8*fun(x-e)+8*fun(x+e)-fun(x+2*e))/(12*h)
    return ans

def boxes(width,height):
    return sorted((x0,y0,x1,y1) for x0 in range(width) for y0 in range(height)
                  for x1 in range(x0+1,width+1) for y1 in range(y0+1,height+1))
def area(b):return max(0.,b[2]-b[0])*max(0.,b[3]-b[1])
def iou(a,b):
    inter=area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    union=area(a)+area(b)-inter
    return float(inter/union) if union>0 else 0.
def nms(box_list,scores,threshold):
    pending=sorted(range(len(scores)),key=lambda i:(-scores[i],i));kept=[];trace=[]
    while pending:
        i=pending.pop(0);kept.append(i);removed=[];remain=[]
        for j in pending:
            ov=iou(box_list[i],box_list[j])
            (removed if ov>threshold else remain).append(j)
        trace.append({'selected':i,'remaining_before':pending,'overlaps':[{'candidate':j,'IoU':iou(box_list[i],box_list[j]),'suppress':j in removed} for j in pending],'suppressed':removed})
        pending=remain
    return {'kept':kept,'trace':trace}
def rectangle_search(pixel_scores):
    v=array(pixel_scores);height,width=v.shape;bs=boxes(width,height)
    masks=np.array([[[int(x0<=x<x1 and y0<=y<y1) for x in range(width)]for y in range(height)] for x0,y0,x1,y1 in bs],dtype=bool)
    scores=(masks*v).sum(axis=(1,2));nodes=[];heap=[];evaluated=[];inc=None;incscore=-math.inf
    def add(ids,parent):
        stack=masks[ids];union=np.any(stack,axis=0);mandatory=np.all(stack,axis=0)
        pos=float(np.maximum(v,0)[union].sum());neg=float(np.minimum(v,0)[mandatory].sum())
        n=len(nodes);nodes.append({'node':n,'parent':parent,'candidates':list(map(int,ids)),'union':union,'mandatory':mandatory,'positive_part':pos,'negative_part':neg,'upper_bound':pos+neg,'status':'queued'})
        heapq.heappush(heap,(-(pos+neg),n))
    add(list(range(len(bs))),None)
    while heap:
        _,n=heapq.heappop(heap);nd=nodes[n];ids=nd['candidates']
        if nd['upper_bound']<incscore-TIE_ATOL:
            nd['status']='pruned';nd['incumbent']=inc;continue
        if len(ids)==1:
            j=ids[0];s=float(scores[j]);evaluated.append(j);nd['status']='evaluated';nd['score']=s
            if s>incscore+TIE_ATOL or (abs(s-incscore)<=TIE_ATOL and (inc is None or j<inc)):
                inc=j;incscore=s
            nd['incumbent']=inc;continue
        vals=np.array([bs[i] for i in ids]);spreads=vals.max(axis=0)-vals.min(axis=0);coord=int(np.argmax(spreads))
        uniq=np.unique(vals[:,coord]);cut=int(uniq[(len(uniq)-1)//2]);left=[i for i in ids if bs[i][coord]<=cut];right=[i for i in ids if bs[i][coord]>cut]
        nd.update(status='split',coordinate=coord,cut=cut)
        add(left,n);add(right,n)
    for nd in nodes:
        nd['audit_exact_max']=float(scores[nd['candidates']].max())
        nd['audit_bound_margin']=nd['upper_bound']-nd['audit_exact_max']
    return {'boxes':bs,'scores':scores,'nodes':nodes,'evaluated_indices':evaluated,'evaluated_count':len(evaluated),'best_index':inc,'best_box':bs[inc],'best_score':incscore,'enumerated_best':first_max(scores)}

def summaries(lengths,salience,redundancy,budget,penalty):
    lengths=array(lengths);salience=array(salience);R=array(redundancy);rows=[]
    for bits in itertools.product([0,1],repeat=len(lengths)):
        b=array(bits);chosen=np.flatnonzero(b).tolist();red=sum(R[i,j] for i,j in itertools.combinations(chosen,2))
        rows.append({'bits':bits,'selected':chosen,'length':float(b@lengths),'salience':float(b@salience),'redundancy':float(red),'score':float(b@salience-penalty*red),'feasible':bool(chosen and b@lengths<=budget)})
    feasible=[i for i,r in enumerate(rows) if r['feasible']]
    best=feasible[first_max([rows[i]['score'] for i in feasible])]
    return {'candidates':rows,'feasible_indices':feasible,'best_index':best,'best':rows[best]}

def hmm(pi,A,B,observations):
    pi,A,B=array(pi),array(A),array(B);obs=list(observations);T=len(obs);K=len(pi)
    paths=[];probs=[]
    for seq in itertools.product(range(K),repeat=T):
        factors=[pi[seq[0]],B[seq[0],obs[0]]]
        for t in range(1,T):factors.extend([A[seq[t-1],seq[t]],B[seq[t],obs[t]]])
        p=float(np.prod(factors));paths.append({'states':seq,'factors':factors,'joint':p});probs.append(p)
    alpha=np.zeros((T,K));alpha[0]=pi*B[:,obs[0]];alpha_terms=[]
    for t in range(1,T):
        terms=alpha[t-1,:,None]*A*B[None,:,obs[t]]
        alpha[t]=terms.sum(axis=0);alpha_terms.append(terms)
    beta=np.ones((T,K));beta_terms=[]
    for t in range(T-2,-1,-1):
        terms=A*B[None,:,obs[t+1]]*beta[t+1,None,:]
        beta[t]=terms.sum(axis=1);beta_terms.append({'t':t,'terms':terms})
    Z=float(alpha[-1].sum());gamma=alpha*beta/Z
    xi=np.array([alpha[t,:,None]*A*B[None,:,obs[t+1]]*beta[t+1,None,:]/Z for t in range(T-1)])
    vit=np.zeros((T,K));vit[0]=pi*B[:,obs[0]];prefix=[(k,)for k in range(K)];vtrace=[]
    for t in range(1,T):
        prev=prefix;prefix=[]
        for k in range(K):
            terms=vit[t-1]*A[:,k]*B[k,obs[t]]
            mx=terms.max();ties=np.flatnonzero(terms>=mx-TIE_ATOL);j=min(ties,key=lambda j:prev[j])
            vit[t,k]=terms[j];prefix.append(prev[j]+(k,));vtrace.append({'t':t,'state':k,'terms':terms,'predecessor':int(j),'prefix':prefix[-1]})
    best=first_max(probs);em_A=xi.sum(axis=0)/gamma[:-1].sum(axis=0)[:,None]
    counts=np.array([[gamma[np.array(obs)==o,k].sum() for o in range(B.shape[1])] for k in range(K)])
    em_B=counts/gamma.sum(axis=0)[:,None]
    return {'paths':paths,'likelihood':Z,'path_posterior':array(probs)/Z,'forward':alpha,'forward_terms':alpha_terms,'backward':beta,'backward_terms':beta_terms,'gamma':gamma,'xi':xi,'viterbi':vit,'viterbi_trace':vtrace,'best_index':best,'best_path':paths[best]['states'],'best_joint':probs[best],'EM':{'pi':gamma[0],'A_counts':xi.sum(axis=0),'A_denominator':gamma[:-1].sum(axis=0),'A':em_A,'B_counts':counts,'B_denominator':gamma.sum(axis=0),'B':em_B}}

def chain_features(X,labels,K):
    X=array(X);T,F=X.shape;z=np.zeros((K,F));tr=np.zeros((K,K));st=np.zeros(K);en=np.zeros(K)
    for t,k in enumerate(labels):z[k]+=X[t]
    for a,b in zip(labels[:-1],labels[1:]):tr[a,b]+=1
    st[labels[0]]=1;en[labels[-1]]=1
    return np.r_[z.ravel(),tr.ravel(),st,en]
def unpack_chain(theta,K,F):
    t=array(theta);j=K*F;e=t[:j].reshape(K,F);tr=t[j:j+K*K].reshape(K,K);j+=K*K
    return e,tr,t[j:j+K],t[j+K:j+2*K]
def chain(X,theta,K,gold=None):
    X=array(X);theta=array(theta);T,F=X.shape;e,tr,st,en=unpack_chain(theta,K,F);unary=X@e.T
    labels=list(itertools.product(range(K),repeat=T));phi=np.array([chain_features(X,z,K) for z in labels]);scores=phi@theta;p=softmax(scores);Z=logsumexp(scores)
    rows=[{'labels':z,'phi':phi[i],'unary':[float(unary[t,k]) for t,k in enumerate(z)],'transitions':[float(tr[a,b]) for a,b in zip(z[:-1],z[1:])],'start':float(st[z[0]]),'end':float(en[z[-1]]),'score':float(scores[i]),'probability':float(p[i])}for i,z in enumerate(labels)]
    dp=np.zeros((T,K));dp[0]=st+unary[0];prefix=[(k,)for k in range(K)];dp_trace=[]
    for t in range(1,T):
        prev=prefix;prefix=[]
        for k in range(K):
            terms=dp[t-1]+tr[:,k]+unary[t,k];mx=terms.max();ties=np.flatnonzero(terms>=mx-TIE_ATOL);j=min(ties,key=lambda j:prev[j])
            dp[t,k]=terms[j];prefix.append(prev[j]+(k,));dp_trace.append({'t':t,'state':k,'terms':terms,'predecessor':int(j),'prefix':prefix[-1]})
    terminal=dp[-1]+en;mx=terminal.max();k=min(np.flatnonzero(terminal>=mx-TIE_ATOL),key=lambda k:prefix[k]);path=prefix[k]
    la=np.zeros((T,K));la[0]=st+unary[0];fa=[]
    for t in range(1,T):
        terms=la[t-1,:,None]+tr+unary[t,None,:];la[t]=[logsumexp(terms[:,k]) for k in range(K)];fa.append(terms)
    lb=np.zeros((T,K));lb[-1]=en;ba=[]
    for t in range(T-2,-1,-1):
        terms=tr+unary[t+1,None,:]+lb[t+1,None,:];lb[t]=[logsumexp(terms[k]) for k in range(K)];ba.append({'t':t,'terms':terms})
    marg=np.exp(la+lb-Z);edge=np.array([np.exp(la[t,:,None]+tr+unary[t+1,None,:]+lb[t+1,None,:]-Z)for t in range(T-1)])
    mu=p@phi;center=phi-mu;cov=center.T@(p[:,None]*center)
    out={'candidates':rows,'features':phi,'scores':scores,'probabilities':p,'logZ':Z,'unary':unary,'dp':dp,'dp_trace':dp_trace,'terminal_scores':terminal,'best_path':path,'best_score':float(terminal[k]),'enumerated_best_index':first_max(scores),'log_forward':la,'forward_terms':fa,'log_backward':lb,'backward_terms':ba,'node_marginal':marg,'edge_marginal':edge,'expected_features':mu,'feature_covariance':cov}
    if gold is not None:
        gi=labels.index(tuple(gold));out.update(gold_index=gi,gold_phi=phi[gi],nll=float(Z-scores[gi]),nll_gradient=mu-phi[gi],nll_hessian=cov)
    return out
def beam_chain(X,theta,K,width):
    X=array(X);e,tr,st,en=unpack_chain(theta,K,X.shape[1]);unary=X@e.T;beam=[((),0.)];trace=[]
    for t in range(len(X)):
        allc=[]
        for seq,score in beam:
            for k in range(K):
                val=score+unary[t,k]+(st[k] if t==0 else tr[seq[-1],k])
                if t==len(X)-1:val+=en[k]
                allc.append({'labels':seq+(k,),'score':float(val)})
        allc.sort(key=lambda r:(-r['score'],r['labels']));ret=allc[:width]
        trace.append({'t':t,'expanded':allc,'retained':ret});beam=[(r['labels'],r['score'])for r in ret]
    return {'width':width,'trace':trace,'best':trace[-1]['retained'][0]}
def perceptron(features,golds,epochs,w0=None,order=None):
    phis=[array(x)for x in features];d=phis[0].shape[1];w=np.zeros(d) if w0 is None else array(w0).copy();s=np.zeros(d);trace=[];mistakes=changes=0
    order=list(range(len(phis))) if order is None else list(order)
    for ep in range(epochs):
        for n in order:
            old=w.copy();scores=phis[n]@old;pred=first_max(scores);wrong=pred!=golds[n];delta=phis[n][golds[n]]-phis[n][pred] if wrong else np.zeros(d)
            w=old+delta;mistakes+=int(wrong);changed=bool(np.any(delta!=0));changes+=int(changed);s+=w
            trace.append({'epoch':ep,'sample':n,'scores':scores,'gold':int(golds[n]),'prediction':pred,'mistake':wrong,'nonzero_change':changed,'before':old,'delta':delta,'after':w.copy(),'running_average':s/(len(trace)+1)})
    return {'trace':trace,'final':w,'average':s/len(trace),'mistakes':mistakes,'nonzero_changes':changes}

def selective_search(label_grid,colour,texture,weights):
    grid=np.asarray(label_grid,dtype=int);H,W=grid.shape;colour,texture,weights=array(colour),array(texture),array(weights);ids=sorted(np.unique(grid).tolist());active={}
    def record(i,pixels,c,t):
        ys=[p[0]for p in pixels];xs=[p[1]for p in pixels]
        return {'id':i,'pixels':sorted(pixels),'size':len(pixels),'box':[min(xs),min(ys),max(xs)+1,max(ys)+1],'colour':array(c),'texture':array(t)}
    for i in ids:
        pixels=set(map(tuple,np.argwhere(grid==i)));active[i]=record(i,pixels,colour[i],texture[i])
    all_regions=list(active.values());trace=[];newid=max(ids)+1
    def adjacent(a,b):
        bs=set(map(tuple,b['pixels']))
        return any((y+dy,x+dx) in bs for y,x in a['pixels'] for dy,dx in [(1,0),(-1,0),(0,1),(0,-1)])
    while len(active)>1:
        pairs=[]
        for i,j in itertools.combinations(sorted(active),2):
            a,b=active[i],active[j]
            if not adjacent(a,b):continue
            bb=[min(a['box'][0],b['box'][0]),min(a['box'][1],b['box'][1]),max(a['box'][2],b['box'][2]),max(a['box'][3],b['box'][3])]
            components=array([np.minimum(a['colour'],b['colour']).sum(),np.minimum(a['texture'],b['texture']).sum(),1-(a['size']+b['size'])/(H*W),1-(area(bb)-a['size']-b['size'])/(H*W)])
            pairs.append({'pair':[i,j],'joint_box':bb,'components':components,'similarity':float(weights@components)})
        k=first_max([p['similarity']for p in pairs]);i,j=pairs[k]['pair'];a,b=active.pop(i),active.pop(j);size=a['size']+b['size']
        merged=record(newid,set(map(tuple,a['pixels']))|set(map(tuple,b['pixels'])),(a['size']*a['colour']+b['size']*b['colour'])/size,(a['size']*a['texture']+b['size']*b['texture'])/size)
        trace.append({'step':len(trace),'all_adjacent_pairs':pairs,'selected_index':k,'merged':merged});active[newid]=merged;all_regions.append(merged);newid+=1
    return {'regions':all_regions,'trace':trace,'boxes':[r['box']for r in all_regions]}

def hinge(features,gold,w,losses,mode='margin'):
    p=array(features);w=array(w);loss=array(losses);scores=p@w;delta=p-p[gold];gaps=scores-scores[gold]
    values=loss+gaps if mode=='margin' else loss*(1+gaps)
    i=first_max(values);val=max(0.,float(values[i]));gradient=(delta[i] if mode=='margin' else loss[i]*delta[i]) if val>0 else np.zeros_like(w)
    ties=np.flatnonzero(np.abs(values-values.max())<=TIE_ATOL).tolist()
    return {'scores':scores,'score_gaps':gaps,'losses':loss,'candidate_values':values,'oracle':i,'ties':ties,'hinge':val,'gradient':gradient,'all_candidate_gradients':delta if mode=='margin' else loss[:,None]*delta}
def regularized(features,golds,w,losses,C):
    w=array(w);parts=[hinge(p,g,w,l)for p,g,l in zip(features,golds,losses)]
    reg=.5*float(w@w);gg=np.array([p['gradient']for p in parts])
    return {'examples':parts,'regularizer':reg,'sum_hinge':sum(p['hinge']for p in parts),'objective':reg+C*sum(p['hinge']for p in parts),'gradient':w+C*gg.sum(axis=0),'individual_hinge_gradients':gg}

def make_constraints(features,golds,losses):
    D=[];ell=[];groups=[];labels=[]
    for n,(phi,g,ls) in enumerate(zip(features,golds,losses)):
        phi=array(phi)
        for y in range(len(phi)):
            D.append(phi[g]-phi[y]);ell.append(ls[y]);groups.append(n);labels.append([n,y])
    return array(D),array(ell),np.asarray(groups,int),labels

def solve_dual_qp(D,loss,groups,C,prior=None):
    """Find a KKT face of max loss@alpha-.5*||D.T@alpha||².
    Constraints alpha>=0; sum(alpha[group n])<=C[n].
    With prior mu, solve for v=w-mu using shifted rhs loss-D@mu.
    Small teaching QPs enumerate support faces; no opaque optimizer output.
    """
    D=array(D);ell=array(loss);groups=np.asarray(groups,int);C=np.atleast_1d(array(C));N=len(C);d=D.shape[1]
    mu=np.zeros(d) if prior is None else array(prior);l=ell-D@mu;M=len(l)
    if M==0:
        return {'w':mu,'v':np.zeros(d),'slack':np.zeros(N),'alpha':np.zeros(0),'primal':0.,'dual':0.,'gap':0.,'support':[],'active_budgets':[],'faces_considered':1,'constraint_surplus':np.zeros(0),'stationarity':np.zeros(d),'budget_remaining':C,'complementarity':np.zeros(0)}
    E=np.eye(N)[groups].T;G=D@D.T;tol=2e-9;faces=0
    eligible=[i for i in range(M) if np.any(D[i]!=0) or l[i]>0]
    budget_masks=[tuple(j for j in range(N)if mask&(1<<j))for mask in range(1<<N)]
    for size in range(min(len(eligible),d+N)+1):
        for support in itertools.combinations(eligible,size):
            S=list(support)
            for budget in budget_masks:
                T=list(budget);faces+=1
                if size+len(T):
                    ES=E[np.ix_(T,S)]
                    K=np.block([[G[np.ix_(S,S)],ES.T],[ES,np.zeros((len(T),len(T)))]])
                    rhs=np.r_[l[S],C[T]];z=np.linalg.lstsq(K,rhs,rcond=1e-12)[0]
                    if np.max(np.abs(K@z-rhs),initial=0)>tol:continue
                    a=np.zeros(M);a[S]=z[:size];nu=np.zeros(N);nu[T]=z[size:]
                else:a=np.zeros(M);nu=np.zeros(N)
                if np.min(a,initial=0)<-tol or np.min(nu,initial=0)<-tol or np.max(E@a-C,initial=0)>tol:continue
                reduced=l-G@a-E.T@nu
                if np.max(reduced,initial=0)>tol or np.max(np.abs(a*reduced),initial=0)>tol:continue
                a[np.abs(a)<1e-13]=0;nu[np.abs(nu)<1e-13]=0;v=D.T@a;w=mu+v
                slack=np.array([max(0.,float(np.max(ell[groups==n]-D[groups==n]@w,initial=0)))for n in range(N)])
                primal=.5*float(v@v)+float(C@slack);dual=float(l@a-.5*v@v)
                if abs(primal-dual)>5e-8:continue
                return {'w':w,'v':v,'prior':mu,'slack':slack,'alpha':a,'primal':primal,'dual':dual,'gap':primal-dual,'support':np.flatnonzero(a>1e-10),'active_budgets':np.flatnonzero(C-E@a<1e-9),'faces_considered':faces,'constraint_surplus':D@w+slack[groups]-ell,'stationarity':v-D.T@a,'budget_remaining':C-E@a,'complementarity':a*(D@w+slack[groups]-ell),'budget_complementarity':slack*(C-E@a),'dual_reduced_gradient':l-G@a-E.T@slack}
    raise RuntimeError('No KKT face found for teaching QP')
def cutting_plane(features,golds,losses,C,epsilon=1e-10):
    D,l,g,labels=make_constraints(features,golds,losses);N=len(features);d=D.shape[1];caps=np.full(N,C);working=[];trace=[]
    sol=solve_dual_qp(D[:0],l[:0],g[:0],caps)
    for t in range(50):
        oracles=[]
        for n in range(N):
            ids=np.flatnonzero(g==n);vals=l[ids]-D[ids]@sol['w'];j=int(ids[first_max(vals)]);viol=float(l[j]-D[j]@sol['w']-sol['slack'][n])
            oracles.append({'sample':n,'constraint':j,'label':labels[j][1],'values':vals,'violation':viol})
        pick=first_max([o['violation']for o in oracles]);chosen=oracles[pick]
        new=[chosen['constraint']] if chosen['violation']>epsilon and chosen['constraint'] not in working else []
        fullslack=np.array([max(0.,float(np.max(l[g==n]-D[g==n]@sol['w'])))for n in range(N)])
        trace.append({'round':t,'working_set':working.copy(),'solution':sol,'oracles':oracles,'added':new,'full_objective':.5*float(sol['w']@sol['w'])+C*float(fullslack.sum()),'max_violation':max(o['violation']for o in oracles)})
        if not new:break
        working+=new;sol=solve_dual_qp(D[working],l[working],g[working],caps)
    return {'D':D,'loss':l,'groups':g,'labels':labels,'C_per_example':caps,'epsilon':epsilon,'selection':'one globally most violated constraint per round; sample order breaks ties','trace':trace,'final':sol,'working_set':working}
def one_slack(features,golds,losses,C_n):
    N=len(features);rows=[]
    for ys in itertools.product(*[range(len(p))for p in features]):
        delta=np.mean([array(p)[g]-array(p)[y]for p,g,y in zip(features,golds,ys)],axis=0);ell=float(np.mean([ls[y]for ls,y in zip(losses,ys)]))
        rows.append({'labels':ys,'D_average':delta,'loss_average':ell})
    D=np.array([r['D_average']for r in rows]);l=np.array([r['loss_average']for r in rows]);C_one=N*C_n
    return {'rows':rows,'C_one':C_one,'solution':solve_dual_qp(D,l,np.zeros(len(l),int),[C_one])}

def nonlinear_candidate(theta,x,yfeatures):
    theta=array(theta);x=array(x);yf=array(yfeatures);W=theta[:6].reshape(3,2);b=theta[6:8];v=theta[8:10];c=theta[10]
    Z=np.array([np.r_[x,y]for y in yf]);a=Z@W+b;h=np.tanh(a);scores=h@v+c;grads=[];input_grads=[]
    for z,hh in zip(Z,h):
        da=v*(1-hh*hh);grads.append(np.r_[np.outer(z,da).ravel(),da,hh,1.]);input_grads.append(W@da)
    return {'input_matrix':Z,'W':W,'b':b,'v':v,'c':c,'preactivation':a,'hidden':h,'scores':scores,'score_gradients':np.array(grads),'score_input_gradients':np.array(input_grads)}
def nonlinear_hinge(theta,x,yfeatures,gold,losses,aggregation='max'):
    out=nonlinear_candidate(theta,x,yfeatures);s=out['scores'];ls=array(losses);vals=ls+s-s[gold];vals[gold]=0
    per=np.maximum(vals,0);pg=out['score_gradients']-out['score_gradients'][gold];active=[i for i in range(len(s))if i!=gold and vals[i]>0]
    oracle=first_max(vals)
    grad=(pg[oracle] if vals[oracle]>0 else np.zeros_like(theta)) if aggregation=='max' else pg[active].sum(axis=0)
    value=float(per[oracle] if aggregation=='max' else per.sum())
    return {**out,'candidate_hinges':per,'unclipped_values':vals,'active':active,'oracle':oracle,'aggregation':aggregation,'loss':value,'per_candidate_gradient':pg,'gradient':grad}
def chain_network(theta,X,K,gold,loss_weight=1.,reg=0.):
    theta=array(theta);X=array(X);W=theta[:4].reshape(2,2);b=theta[4:6];a=X@W+b;h=np.tanh(a);top=theta[6:];z=chain(h,top,K,gold)
    labels=[r['labels']for r in z['candidates']];e,tr,st,en=unpack_chain(top,K,2);score_grads=[];hidden_grads=[]
    for seq in labels:
        gh=np.array([e[k]for k in seq]);ga=gh*(1-h*h);gw=X.T@ga;gb=ga.sum(axis=0)
        score_grads.append(np.r_[gw.ravel(),gb,chain_features(h,seq,K)]);hidden_grads.append({'labels':seq,'dhidden':gh,'dpreactivation':ga,'dW':gw,'db':gb,'dX':ga@W.T})
    score_grads=np.array(score_grads);gi=z['gold_index'];loss=np.array([loss_weight*sum(k!=g for k,g in zip(seq,gold))for seq in labels]);aug=loss+z['scores']-z['scores'][gi];j=first_max(aug);raw=score_grads[j]-score_grads[gi] if aug[j]>0 else np.zeros_like(theta)
    return {'W':W,'b':b,'preactivation':a,'hidden':h,'chain':z,'losses':loss,'candidate_hinge':aug,'oracle':j,'score_gradients':score_grads,'per_path_network_backward':hidden_grads,'hinge':float(max(0.,aug[j])),'raw_gradient':raw,'raw_input_gradient':hidden_grads[j]['dX']-hidden_grads[gi]['dX'] if aug[j]>0 else np.zeros_like(X),'regularizer':.5*reg*float(theta@theta),'objective':float(max(0.,aug[j]))+.5*reg*float(theta@theta),'gradient':raw+reg*theta}

def latent_segments(observations,emission,word_transition,word_prior,weights):
    obs=list(observations);E=array(emission);A=array(word_transition);pi=array(word_prior);w=array(weights);rows=[]
    for words in itertools.product(range(len(E)),repeat=2):
        for boundary in range(1,len(obs)):
            spans=[obs[:boundary],obs[boundary:]]
            model_loglik=np.array([sum(math.log(E[k,o])for span in spans for o in span) for k in range(len(E))])
            acoustic=sum(math.log(E[k,o])for k,span in zip(words,spans)for o in span)
            language=math.log(pi[words[0]])+math.log(A[words[0],words[1]])
            durations=[len(s)for s in spans];phi=np.array([acoustic,language,-abs(durations[0]-durations[1])])
            rows.append({'words':words,'boundary':boundary,'spans':spans,'acoustic_loglik':acoustic,'language_loglik':language,'model_loglik_input_only':model_loglik,'durations':durations,'phi':phi,'score':float(w@phi)})
    best=first_max([r['score']for r in rows]);perword=[]
    for words in itertools.product(range(len(E)),repeat=2):
        ids=[i for i,r in enumerate(rows)if r['words']==words];j=ids[first_max([rows[i]['score']for i in ids])]
        perword.append({'words':words,'candidate_indices':ids,'best_index':j,'max_score':rows[j]['score'],'logsumexp_score':logsumexp([rows[i]['score']for i in ids])})
    return {'candidates':rows,'best_index':best,'best':rows[best],'per_word_sequence':perword}
