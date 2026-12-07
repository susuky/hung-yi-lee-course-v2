"""Exact finite Markov-logic examples for Spring 2015 MLN(v3).

All states, feature counts and transition probabilities are explicit.
Friend(A,B) is the single friendship atom in the lecture example.
"""
from __future__ import annotations
import itertools, json, math
from pathlib import Path
import numpy as np

ATOM_ORDER = ["F_AB", "H_A", "H_B", "R_A", "R_B"]
QUERY_ORDER = ["R_A", "H_B", "R_B"]

def serial(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {str(k): serial(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [serial(v) for v in x]
    return x

def save_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(serial(value),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def bits(n):
    return np.array(list(itertools.product((1,0),repeat=int(n))),dtype=int)

def logsumexp(a):
    a=np.asarray(a,dtype=float);m=float(np.max(a))
    return m+math.log(float(np.exp(a-m).sum()))

def probabilities(scores):
    scores=np.asarray(scores,float);lz=logsumexp(scores)
    return np.exp(scores-lz),lz

def moments(features,p):
    f=np.asarray(features,float);p=np.asarray(p,float)
    mean=p@f;c=f-mean
    return mean,(c.T*p)@c

def lecture_features(x):
    a=np.atleast_2d(x).astype(bool);f,ha,hb,ra,rb=a.T
    ground=np.column_stack((~ha|ra,~hb|rb,~f|(ha==hb))).astype(int)
    counts=np.column_stack((ground[:,0]+ground[:,1],ground[:,2]))
    return ground,counts

def lecture_model(weights=(1.5,1.1),evidence=False):
    if evidence:
        x=np.array([[1,1,hb,ra,rb] for ra,hb,rb in itertools.product((1,0),repeat=3)])
    else:x=bits(5)
    ground,n=lecture_features(x);s=n@np.asarray(weights,float);p,z=probabilities(s)
    mean,cov=moments(n,p)
    return {"states":x,"ground_truth":ground,"counts":n,"scores":s,"p":p,"logZ":z,
            "Z":math.exp(z),"mean":mean,"covariance":cov}

def gibbs_kernel(states,scores,coordinates=None):
    x=np.asarray(states,int);s=np.asarray(scores,float)
    coords=list(range(x.shape[1])) if coordinates is None else list(coordinates)
    lookup={tuple(row):i for i,row in enumerate(x)};K=np.zeros((len(x),len(x)));rows=[]
    for i,row in enumerate(x):
        for j in coords:
            alternatives=[]
            for v in [0,1]:
                y=row.copy();y[j]=v
                if tuple(y) in lookup:alternatives.append(lookup[tuple(y)])
            q,_=probabilities(s[alternatives])
            for dest,p in zip(alternatives,q):K[i,dest]+=p/len(coords)
            rows.append({"from":i,"coordinate":j,"destinations":alternatives,"probabilities":q})
    return K,rows

def ideal_mcsat(truth,weights):
    f=np.asarray(truth,int);w=np.asarray(weights,float)
    if np.any(w<0):raise ValueError("Pass nonnegative weights after complementing negative factors.")
    retain=-np.expm1(-w);K=np.zeros((len(f),len(f)));terms=[]
    for i,row in enumerate(f):
        true=np.flatnonzero(row);rowterms=[]
        for switches in itertools.product((0,1),repeat=len(true)):
            selected=[int(j) for j,b in zip(true,switches) if b]
            mass=float(np.prod([retain[j] if b else 1-retain[j] for j,b in zip(true,switches)]))
            sat=np.flatnonzero(np.all(f[:,selected]==1,axis=1)) if selected else np.arange(len(f))
            K[i,sat]+=mass/len(sat)
            rowterms.append({"selected":selected,"selection_probability":mass,"satisfying_states":sat,"uniform_each":1/len(sat)})
        terms.append({"from":i,"satisfied_factors":true,"subsets":rowterms})
    return {"kernel":K,"retention_probabilities":retain,"subset_terms":terms}

def kernel_summary(K,p):
    K=np.asarray(K,float);p=np.asarray(p,float);flow=p[:,None]*K
    return {"row_sums":K.sum(axis=1),"piK":p@K,
            "stationarity_max_error":float(np.max(np.abs(p@K-p))),
            "detailed_balance_max_error":float(np.max(np.abs(flow-flow.T)))}

def five_point(fn,w,h=1e-4):
    w=np.asarray(w,float);g=[]
    for j in range(len(w)):
        e=np.zeros_like(w);e[j]=h
        g.append((fn(w-2*e)-8*fn(w-e)+8*fn(w+e)-fn(w+2*e))/(12*h))
    return np.asarray(g)

def likelihood_cases(weights=(1.5,1.1),eta=.1):
    w=np.asarray(weights,float);a=lecture_model(w);c=lecture_model(w,True);obs=np.ones(5,int)
    nobs=lecture_features(obs)[1][0]
    funcs={
      "complete":lambda v:float(nobs@v-lecture_model(v)["logZ"]),
      "conditional":lambda v:float(nobs@v-lecture_model(v,True)["logZ"]),
      "partial":lambda v:float(lecture_model(v,True)["logZ"]-lecture_model(v)["logZ"])}
    grads={"complete":nobs-a["mean"],"conditional":nobs-c["mean"],"partial":c["mean"]-a["mean"]}
    hs={"complete":-a["covariance"],"conditional":-c["covariance"],"partial":c["covariance"]-a["covariance"]}
    cases={}
    for k,fn in funcs.items():
        new=w+eta*grads[k]
        cases[k]={"log_likelihood":fn(w),"gradient":grads[k],"hessian":hs[k],
                  "finite_difference":five_point(fn,w),"eta":eta,"weights_after":new,
                  "log_likelihood_after":fn(new)}
    px=math.exp(c["logZ"]-a["logZ"])
    return {"weights":w,"observed":obs,"observed_counts":nobs,
       "model_mean":a["mean"],"posterior_mean":c["mean"],
       "model_covariance":a["covariance"],"posterior_covariance":c["covariance"],
       "P_evidence":px,"cases":cases,
       "incorrect_unnormalized_positive":px*c["mean"],
       "incorrect_gradient":px*c["mean"]-a["mean"]}

def pseudolikelihood(features,states,counts,weights,coefficients=None,l2=0.0):
    f=np.asarray(features,float);x=np.asarray(states,int);freq=np.asarray(counts,float)
    w=np.asarray(weights,float);co=np.ones(x.shape[1]) if coefficients is None else np.asarray(coefficients,float)
    index={tuple(row):i for i,row in enumerate(x)};prob=freq/freq.sum()
    obj=0.;g=np.zeros(len(w));H=np.zeros((len(w),len(w)));rows=[]
    for i,row in enumerate(x):
        for j in range(x.shape[1]):
            a=row.copy();a[j]=0;b=row.copy();b[j]=1
            pair=[index[tuple(a)],index[tuple(b)]];score=f[pair]@w;p,z=probabilities(score)
            mean,cov=moments(f[pair],p);local=float(f[i]@w-z)
            grad=f[i]-mean;scale=float(prob[i]*co[j])
            obj+=scale*local;g+=scale*grad;H-=scale*cov
            rows.append({"state":i,"atom":j,"pair_indices":pair,"scores":score,"p0_p1":p,
                         "log_conditional":local,"gradient":grad,"coefficient":float(co[j]),
                         "empirical_probability":float(prob[i])})
    return {"objective":obj-.5*l2*float(w@w),"data_objective":obj,"gradient":g-l2*w,
            "hessian":H-l2*np.eye(len(w)),"local_terms":rows}

def newton_fit(features,states,counts,l2=.1,initial=None,coefficients=None,max_steps=80):
    f=np.asarray(features,float);w=np.zeros(f.shape[1]) if initial is None else np.asarray(initial,float).copy()
    trace=[]
    for step in range(max_steps+1):
        r=pseudolikelihood(f,states,counts,w,coefficients,l2)
        trace.append({"step":step,"weights":w.copy(),"objective":r["objective"],"gradient":r["gradient"].copy(),
                      "gradient_norm":float(np.linalg.norm(r["gradient"]))})
        if np.max(np.abs(r["gradient"]))<2e-11 or step==max_steps:break
        direction=np.linalg.solve(-r["hessian"],r["gradient"]);rate=1.
        while rate>2**-24:
            trial=w+rate*direction
            if pseudolikelihood(f,states,counts,trial,coefficients,l2)["objective"]>=r["objective"]+1e-4*rate*float(r["gradient"]@direction):break
            rate*=.5
        trace[-1].update({"direction":direction,"step_size":rate})
        w=trial
    r=pseudolikelihood(f,states,counts,w,coefficients,l2)
    return {"weights":w,"objective":r["objective"],"gradient":r["gradient"],"hessian":r["hessian"],"trace":trace,
            "local_terms":r["local_terms"]}

def restricted_growth_partitions(n):
    def recurse(prefix):
        if len(prefix)==n:yield tuple(prefix);return
        for a in range(max(prefix,default=-1)+2):
            yield from recurse(prefix+[a])
    yield from recurse([0]) if n else [()]

def blocks(partition):
    return [[i for i,c in enumerate(partition) if c==j] for j in range(max(partition,default=-1)+1)]

def entropy_term(t,f,a=0.,b=0.):
    denom=t+f+a+b;p=(t+a)/denom
    value=(t*math.log(p) if t else 0.)+(f*math.log1p(-p) if f else 0.)
    return p,value

def relational_partition(tensor,partitions,alpha=.5,beta=.5,penalty=.45,mu=.05,p_false=.99):
    tensor=np.asarray(tensor,int);groups=[blocks(p) for p in partitions];rows=[];fit=0.;activefit=0.;active=0;allfalse=0
    for rids in itertools.product(*[range(len(g)) for g in groups]):
        idx=[groups[axis][rids[axis]] for axis in range(3)]
        vals=tensor[np.ix_(*idx)];t=int(vals.sum());f=int(vals.size-t);p,ll=entropy_term(t,f,alpha,beta)
        rows.append({"cluster_indices":rids,"symbol_indices":idx,"true_count":t,"false_count":f,"p_true":p,"fit":ll})
        fit+=ll
        if t:activefit+=ll;active+=1
        else:allfalse+=f
    m=len(rows);d=sum(sum(1 for i in range(len(p)) for j in range(i+1,len(p)) if p[i]!=p[j]) for p in partitions)
    return {"partitions":partitions,"groups":groups,"combination_count":m,"distinct_pairs":d,"blocks":rows,
            "fit":fit,"course_objective":fit-penalty*m,
            "full_mrc_objective":fit-penalty*m+mu*d,
            "positive_combination_count":active,"all_false_ground_atoms":allfalse,
            "sparse_sne_objective":activefit+allfalse*math.log(p_false)-penalty*active+mu*d}

def canonical(p):
    m={};return tuple(m.setdefault(v,len(m)) for v in p)

def merge_candidates(partitions):
    for axis,p in enumerate(partitions):
        for a,b in itertools.combinations(range(max(p)+1),2):
            q=list(partitions);q[axis]=canonical([a if c==b else c for c in p])
            yield axis,a,b,tuple(q)

def mrc_search(tensor,alpha=.5,beta=.5,penalty=.45,mu=.05,p_false=.99):
    args=(tensor,);kw={"alpha":alpha,"beta":beta,"penalty":penalty,"mu":mu,"p_false":p_false}
    allrows=[]
    choices=[list(restricted_growth_partitions(n)) for n in np.asarray(tensor).shape]
    for parts in itertools.product(*choices):allrows.append(relational_partition(tensor,parts,**kw))
    initial=tuple(tuple(range(n)) for n in np.asarray(tensor).shape);hist=[]
    for step in range(sum(np.asarray(tensor).shape)):
        current=relational_partition(tensor,initial,**kw);candidates=[]
        for axis,a,b,q in merge_candidates(initial):
            r=relational_partition(tensor,q,**kw)
            candidates.append({"axis":axis,"merge":[a,b],"partitions":q,"objective":r["course_objective"],
                               "gain":r["course_objective"]-current["course_objective"]})
        best=max(candidates,key=lambda r:r["gain"]) if candidates else None
        hist.append({"step":step,"current":current,"candidates":candidates,"selected":best if best and best["gain"]>1e-12 else None})
        if not best or best["gain"]<=1e-12:break
        initial=best["partitions"]
    return {"all_partitions":allrows,"greedy_trace":hist,
            "best_course":max(allrows,key=lambda r:r["course_objective"]),
            "best_full_mrc":max(allrows,key=lambda r:r["full_mrc_objective"]),
            "best_sparse_sne":max(allrows,key=lambda r:r["sparse_sne_objective"]),
            "tie_rule":"First enumerated candidate among equal scores; require gain > 1e-12."}

def coref_features():
    # New teaching data: true mention spans and observed gender/apposition cues.
    names=["Anna","the researcher","she","Bob","he"]
    gender=["F",None,"F","M","M"];pronouns=[2,4];rows=[]
    for p in restricted_growth_partitions(5):
        bs=blocks(p);conflicts=[]
        for group in bs:
            known={gender[i] for i in group if gender[i] is not None}
            if len(known)>1:conflicts.append(group)
        apposition=p[0]==p[1];distances=[]
        for m in pronouns:
            prior=[j for j in range(m) if p[j]==p[m]]
            distances.append(m-max(prior) if prior else 6)
        sameknown=sum(1 for i in range(5) for j in range(i+1,5)
                      if p[i]==p[j] and gender[i] is not None and gender[i]==gender[j])
        rows.append({"partition":p,"clusters":bs,"names":[[names[i] for i in g] for g in bs],
                     "gender_conflicts":conflicts,"apposition_satisfied":apposition,
                     "allowed":bool(not conflicts and apposition),
                     "pronoun_distances":distances,"features":[len(bs),sum(distances),sameknown]})
    return {"mentions":names,"gender":gender,"pronoun_indices":pronouns,"apposition":[0,1],
            "feature_order":["number_of_clusters","sum_pronoun_distances","same_known_gender_pairs"],
            "no_antecedent_distance":6,"rows":rows}

def coref_objective(weights,l2=0.):
    data=coref_features();f=np.array([r["features"] for r in data["rows"]],float)
    mask=np.array([r["allowed"] for r in data["rows"]],bool);w=np.asarray(weights,float)
    p,z=probabilities(f@w);q,za=probabilities(f[mask]@w)
    mean,cov=moments(f,p);amean,acov=moments(f[mask],q);mass=math.exp(za-z)
    return {"data":data,"features":f,"allowed_mask":mask,"scores":f@w,"probabilities":p,
            "allowed_probabilities":q,"logZ":z,"allowed_logZ":za,"allowed_mass":mass,
            "log_allowed_mass":za-z,"objective":za-z-.5*l2*float(w@w),
            "mean":mean,"allowed_mean":amean,"gradient":amean-mean-l2*w,
            "hessian":acov-cov-l2*np.eye(len(w))}

def coref_train(initial=(0.,0.,0.),eta=.08,steps=80,l2=.1):
    w=np.asarray(initial,float);history=[]
    for step in range(steps+1):
        r=coref_objective(w,l2)
        history.append({"step":step,"weights":w.copy(),"objective":r["objective"],
           "log_allowed_mass":r["log_allowed_mass"],"allowed_mass":r["allowed_mass"],
           "gradient":r["gradient"],"scores":r["scores"],"probabilities":r["probabilities"],
           "allowed_probabilities":r["allowed_probabilities"]})
        if step<steps:w=w+eta*r["gradient"]
    return {"initial":list(initial),"eta":eta,"steps":steps,"l2":l2,"history":history,
            "final":coref_objective(w,l2),"weights":w}
