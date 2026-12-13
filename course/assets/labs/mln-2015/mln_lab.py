"""Exact, small Markov logic examples for Hung-yi Lee's 2015 lecture.

The lecture treats friendship as one unordered pair with no self-friendships.
Each whole ground formula contributes one truth indicator.  No external MLN
engine is needed.  All saved values and figures are calculated from parameters.
"""
from __future__ import annotations
import argparse, collections, itertools, json, math, re
from pathlib import Path
import numpy as np

ATOM_ORDER = ["F_AB", "H_A", "H_B", "R_A", "R_B"]
QUERY_ORDER = ["R_A", "H_B", "R_B"]
DEFAULT_WEIGHTS = (1.5, 1.1)

def serial(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {str(k): serial(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [serial(v) for v in x]
    return x

def save_json(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(serial(obj),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def worlds():
    return np.array(list(itertools.product((1,0),repeat=5)),dtype=int)

def feature(x):
    a=np.atleast_2d(x).astype(bool)
    f,ha,hb,ra,rb=a.T
    n1=(~ha|ra).astype(int)+(~hb|rb).astype(int)
    n2=(~f|(ha==hb)).astype(int)
    return np.column_stack((n1,n2)).astype(float)

def distribution(w, states=None):
    x=worlds() if states is None else np.asarray(states,dtype=int)
    n=feature(x); score=n@np.asarray(w,float)
    shift=float(np.max(score)); logz=shift+math.log(float(np.exp(score-shift).sum()))
    p=np.exp(score-logz)
    return x,n,score,p,logz

def conditional_states():
    return np.array([[1,1,hb,ra,rb] for ra,hb,rb in itertools.product((1,0),repeat=3)],dtype=int)

def moment(n,p):
    mean=p@n; centered=n-mean
    cov=(centered.T*p)@centered
    return mean,cov

def derivative5(fn,w,h=1e-4):
    w=np.asarray(w,float); ans=[]
    for j in range(len(w)):
        e=np.zeros_like(w);e[j]=h
        ans.append(float((fn(w-2*e)-8*fn(w-e)+8*fn(w+e)-fn(w+2*e))/(12*h)))
    return np.array(ans)

def truth_grounding(people=3):
    implication=[{"H":h,"R":r,"truth":int((not h) or r)}
                 for h,r in itertools.product((1,0),repeat=2)]
    equivalence=[]
    for f,ha,hb in itertools.product((1,0),repeat=3):
        equivalence.append({"F":f,"HA":ha,"HB":hb,"truth":int((not f) or ha==hb)})
    people=int(people); edges=people*(people-1)//2
    x=conditional_states(); n=feature(x)
    return {"people":people,"implication":implication,"friend_formula":equivalence,
            "unordered_no_self":{"friend_atoms":edges,"unary_atoms":2*people,"all_atoms":edges+2*people,"worlds":2**(edges+2*people)},
            "ordered_with_self":{"friend_atoms":people**2,"unary_atoms":2*people,"all_atoms":people**2+2*people,"worlds":2**(people**2+2*people)},
            "two_person_evidence":{"F_AB":1,"H_A":1},
            "conditional_worlds":8,"hard_survivors":x[np.all(n==[2,1],axis=1)].tolist(),
            "three_person_partial":{"all_atoms":9,"observed_atoms":5,"unknown_atoms":4,"completions":16}}

def single_person(weight=1.5):
    x=np.array(list(itertools.product((1,0),repeat=2)),dtype=int)
    n=np.array([int((not h) or r) for h,r in x])
    score=float(weight)*n
    logz=float(np.logaddexp.reduce(score));p=np.exp(score-logz)
    s=1/(1+math.exp(-float(weight)))
    return {"weight":float(weight),"world_order":["H","R"],"worlds":x,
            "counts":n,"scores":score,"Z":math.exp(logz),"probabilities":p,
            "p_R_given_H_true":s,"p_R_given_H_false":0.5,
            "conditional_odds":math.exp(float(weight)),
            "negative_same_magnitude_p_R_given_H_true":1/(1+math.exp(abs(float(weight))))}

def two_people(weights=DEFAULT_WEIGHTS):
    x,n,l,p,z=distribution(weights)
    cx,cn,cl,cp,cz=distribution(weights,conditional_states())
    rows=[]
    for a,b,c,d in zip(cx,cn,cl,cp):
        rows.append({"query_bits":a[[3,2,4]],"world":a,"counts":b,"score":c,"probability":d})
    mean,cov=moment(n,p);cmean,ccov=moment(cn,cp)
    return {"weights":list(weights),"atom_order":ATOM_ORDER,"query_order":QUERY_ORDER,
            "worlds":x,"features":n,"scores":l,"probabilities":p,"logZ":z,"Z":math.exp(z),
            "evidence":{"F_AB":1,"H_A":1},"rows":rows,"conditional_logZ":cz,
            "conditional_Z":math.exp(cz),"P_evidence":math.exp(cz-z),
            "query_marginals":cp@cx[:,[3,2,4]],"joint_MAP_bits":cx[np.argmax(cp),[3,2,4]],
            "joint_MAP_probability":float(cp.max()),"mean_features":mean,"feature_covariance":cov,
            "conditional_mean_features":cmean,"conditional_feature_covariance":ccov,
            "printed_two_decimal_sum":float(np.round(cp,2).sum())}

def gibbs_p1(query, coordinate, weights):
    query=np.array(query,dtype=int)
    vals=[]
    for bit in [0,1]:
        t=query.copy();t[coordinate]=bit
        ra,hb,rb=t
        vals.append(float(feature([1,1,hb,ra,rb])[0]@np.asarray(weights,float)))
    return 1/(1+math.exp(vals[0]-vals[1])), vals

def gibbs_example(weights=DEFAULT_WEIGHTS,initial=(0,0,0),uniforms=(0.2,0.8,0.4)):
    q=np.array(initial,dtype=int);trace=[]
    for j,u in enumerate(uniforms):
        before=q.copy();p,scores=gibbs_p1(q,j,weights);q[j]=int(float(u)<p)
        trace.append({"coordinate":QUERY_ORDER[j],"before":before,"score_if_0":scores[0],"score_if_1":scores[1],
                      "p1":p,"uniform":float(u),"after":q.copy()})
    qs=np.array(list(itertools.product((1,0),repeat=3)),dtype=int);index={tuple(q):i for i,q in enumerate(qs)}
    K=np.zeros((8,8))
    for i,state in enumerate(qs):
        for j in range(3):
            prob,_=gibbs_p1(state,j,weights)
            for b,pb in [(0,1-prob),(1,prob)]:
                dest=state.copy();dest[j]=b;K[i,index[tuple(dest)]]+=pb/3
    _,_,_,pi,_=distribution(weights,conditional_states())
    flows=pi[:,None]*K
    return {"weights":list(weights),"initial":list(initial),"uniforms":list(uniforms),"coordinate_order":QUERY_ORDER,
            "systematic_sweep_trace":trace,"final":q,"random_scan_states":qs,"random_scan_kernel":K,
            "stationary_distribution":pi,"pi_times_kernel":pi@K,
            "max_stationarity_error":float(np.max(np.abs(pi@K-pi))),
            "max_detailed_balance_error":float(np.max(np.abs(flows-flows.T)))}

def gibbs_sampling(weights=DEFAULT_WEIGHTS,seed=20151127,burn_sweeps=500,kept_sweeps=3000):
    rng=np.random.default_rng(seed);starts=np.array([[0,0,0],[1,1,1],[1,0,1]],int)
    draws=np.zeros((len(starts),kept_sweeps,3),int)
    all_u=rng.random((len(starts),burn_sweeps+kept_sweeps,3))
    trace=[]
    for chain,q0 in enumerate(starts):
        q=q0.copy()
        for sweep in range(burn_sweeps+kept_sweeps):
            for j in range(3):
                p,_=gibbs_p1(q,j,weights);q[j]=int(all_u[chain,sweep,j]<p)
            if sweep>=burn_sweeps:draws[chain,sweep-burn_sweeps]=q
            if sweep<5:trace.append({"chain":chain,"sweep":sweep+1,"uniforms":all_u[chain,sweep],"state":q.copy()})
    exact=two_people(weights)["query_marginals"]
    cumulative=np.cumsum(draws,axis=1)/np.arange(1,kept_sweeps+1)[None,:,None]
    return {"parameters":{"weights":list(weights),"seed":seed,"burn_sweeps":burn_sweeps,"kept_sweeps":kept_sweeps,
                          "chains":len(starts),"update_order":QUERY_ORDER},
            "starts":starts,"first_five_sweeps_per_chain":trace,"uniforms":all_u,"samples":draws,
            "exact_marginals":exact,"empirical_marginals_per_chain":draws.mean(axis=1),
            "pooled_marginals":draws.mean(axis=(0,1)),"cumulative_marginals":cumulative}

def learning_gradients(weights=DEFAULT_WEIGHTS,observed=(1,1,1,1,1),step_size=0.1):
    w=np.asarray(weights,float);obs=np.asarray(observed,int)
    _,n,_,p,logz=distribution(w);mean,cov=moment(n,p)
    cx,cn,_,cp,clogz=distribution(w,conditional_states());cmean,ccov=moment(cn,cp)
    no=feature(obs)[0];px=math.exp(clogz-logz)
    functions={
        "complete":lambda v:float(no@v-distribution(v)[4]),
        "conditional":lambda v:float(no@v-distribution(v,conditional_states())[4]),
        "partial":lambda v:float(distribution(v,conditional_states())[4]-distribution(v)[4])}
    grads={"complete":no-mean,"conditional":no-cmean,"partial":cmean-mean}
    hess={"complete":-cov,"conditional":-ccov,"partial":ccov-cov}
    res={}
    for key,fn in functions.items():
        updated=w+float(step_size)*grads[key]
        res[key]={"log_likelihood":fn(w),"gradient":grads[key],"five_point_gradient":derivative5(fn,w),
                  "hessian":hess[key],"step_size":float(step_size),"weights_after":updated,"log_likelihood_after":fn(updated)}
    # Pseudo-likelihood is a sum of five local log conditionals for the observed world.
    pll=0.;pg=np.zeros(2);local=[]
    for j,name in enumerate(ATOM_ORDER):
        pair=np.repeat(obs[None,:],2,axis=0);pair[0,j]=0;pair[1,j]=1
        pn=feature(pair);sc=pn@w;lp=np.logaddexp.reduce(sc);pp=np.exp(sc-lp)
        g=no-pp@pn;term=float(sc[obs[j]]-lp);pll+=term;pg+=g
        local.append({"atom":name,"observed_bit":int(obs[j]),"p0_p1":pp,"log_probability":term,"gradient":g})
    def pllfn(v):
        ans=0.
        for j in range(5):
            pair=np.repeat(obs[None,:],2,axis=0);pair[0,j]=0;pair[1,j]=1
            sc=feature(pair)@v;ans+=sc[obs[j]]-np.logaddexp.reduce(sc)
        return float(ans)
    res["pseudolikelihood"]={"log_likelihood":pll,"gradient":pg,"five_point_gradient":derivative5(pllfn,w),"local_terms":local}
    wrong=px*cmean-mean
    return {"weights":w,"observed_world":obs,"observed_counts":no,"evidence":{"F_AB":1,"H_A":1},
            "model_mean":mean,"posterior_mean":cmean,"P_evidence":px,"cases":res,
            "slide_p22_first_term_as_printed":px*cmean,"slide_p22_gradient_as_printed":wrong,
            "correct_partial_gradient":grads["partial"],
            "printed_minus_correct":wrong-grads["partial"]}

def negative_weight(world_counts=(4,12,2,2)):
    counts=np.asarray(world_counts,float);N=float(counts.sum());q=float((counts[0]+counts[2]+counts[3])/N)
    optimum=math.log(q/(3*(1-q)));p=single_person(optimum)["probabilities"]
    return {"world_order":[[1,1],[1,0],[0,1],[0,0]],"observed_counts":counts,"sample_size":N,
            "satisfied_fraction":q,"unweighted_satisfied_fraction":0.75,"optimal_weight":optimum,
            "fitted_world_probabilities":p,"fitted_satisfied_probability":float(p[[0,2,3]].sum()),
            "gradient_at_optimum":float(N*q-N*p[[0,2,3]].sum())}

def cnf_example(weight=1.1):
    x=np.array(list(itertools.product((1,0),repeat=3)),int);f,h1,h2=x.T.astype(bool)
    whole=(~f|(h1==h2)).astype(int)
    c1=(~f|~h1|h2).astype(int);c2=(~f|h1|~h2).astype(int)
    def prob(scores):return np.exp(scores-np.logaddexp.reduce(scores))
    pw=prob(float(weight)*whole);ps=prob(float(weight)*(c1+c2));ph=prob(float(weight)/2*(c1+c2))
    return {"weight":float(weight),"bits_order":["F","HA","HB"],"worlds":x,"whole_truth":whole,
            "clause1_truth":c1,"clause2_truth":c2,"clause_count":c1+c2,
            "clause_count_minus_whole":c1+c2-whole,"whole_formula_p":pw,
            "same_weight_each_clause_p":ps,"half_weight_each_clause_p":ph,
            "same_weight_max_probability_difference":float(np.max(np.abs(pw-ps))),
            "half_weight_max_probability_difference":float(np.max(np.abs(pw-ph)))}

def inspect_official_data(root):
    root=Path(root);folder=root/"sources/data/mln2015/alchemy/uw-cse"
    rows=[];union=set();pred=collections.Counter()
    for path in sorted(folder.glob("*.db")):
        constants=set();atoms=[];counts=collections.Counter()
        for lineno,line in enumerate(path.read_text().splitlines(),1):
            m=re.fullmatch(r"\s*(\w+)\((.*)\)\s*",line)
            if not m:continue
            args=tuple(a.strip() for a in m[2].split(","))
            constants.update(args);counts[m[1]]+=1;atoms.append((m[1],args))
        rows.append({"file":path.name,"fact_rows":len(atoms),"unique_facts":len(set(atoms)),
                     "distinct_constants":len(constants),"predicates":dict(sorted(counts.items())),
                     "first_three_facts":[{"predicate":a,"arguments":b} for a,b in atoms[:3]]})
        union.update(constants);pred.update(counts)
    path=root/"sources/code/mln2015-uw.mln"
    active=[(i,s.strip()) for i,s in enumerate(path.read_text().splitlines(),1)
            if s.strip() and not s.strip().startswith("//")]
    declarations=active[:22];clauses=active[22:]
    return {"source_urls":{"database":"https://alchemy.cs.washington.edu/data/uw-cse/uw-cse.tgz",
                           "formulas":"https://alchemy.cs.washington.edu/mlns/uw-cse/uw.mln"},
            "files":rows,"total_fact_rows":sum(r["fact_rows"] for r in rows),
            "union_distinct_constant_strings":len(union),"sum_per_file_distinct_constants":sum(r["distinct_constants"] for r in rows),
            "predicate_declarations":len(declarations),"declared_predicates":[s for _,s in declarations],
            "observed_predicate_names":sorted(pred),"formula_count":len(clauses),"formula_source_lines":clauses,
            "lecture_p23_counts":{"constants":1158,"predicates":22,"ground_atoms_approx":4000000,"true_atoms_approx":3000,"formulas":94},
            "richardson2006_p18_counts":{"constants":2707,"ground_atoms":4106841,"true_atoms":3380,"formulas":96},
            "counting_scope":"Five current Alchemy .db files: count written true facts; constants are a union of literal argument strings. The lecture and 2006 article counts are separately attributed."}

def run_fixed(root=None,weights=DEFAULT_WEIGHTS):
    root=Path(__file__).resolve().parents[3] if root is None else Path(root)
    return {"metadata":{"title":"Markov logic: exact lecture examples","weights":list(weights),"friendship":"one unordered distinct pair",
                        "features":"truth count of the whole ground formula","atom_order":ATOM_ORDER,"query_order":QUERY_ORDER,
                        "probability":"exp(weighted true-grounding counts) / sum over allowed worlds",
                        "numeric_dtype":"float64"},
            "truth_grounding":truth_grounding(),"single_person":single_person(weights[0]),
            "two_people":two_people(weights),"gibbs":gibbs_example(weights),
            "learning":learning_gradients(weights),"negative_weight":negative_weight(),
            "cnf":cnf_example(weights[1]),"official_data":inspect_official_data(root)}

def fit_synthetic(seed=20151127,true_weights=(1.2,0.7),samples=512,train_size=384,
                  steps=400,learning_rate=1.0,l2=0.01,initial_weights=(0.,0.)):
    x,n,_,true_p,_=distribution(true_weights);rng=np.random.default_rng(seed)
    indices=rng.choice(len(x),size=int(samples),p=true_p)
    train_indices=indices[:train_size];held_indices=indices[train_size:]
    data_mean=n[train_indices].mean(axis=0);w=np.array(initial_weights,float)
    history=[];first=None
    def evaluate(v):
        _,_,_,p,z=distribution(v)
        mean,cov=moment(n,p)
        grad=data_mean-mean-float(l2)*v
        train_ll=float(data_mean@v-z)
        held_ll=float(n[held_indices].mean(axis=0)@v-z)
        return {"weights":v.copy(),"train_mean_log_likelihood":train_ll,
                "heldout_mean_log_likelihood":held_ll,
                "objective":train_ll-float(l2)/2*float(v@v),"gradient":grad,
                "gradient_norm":float(np.linalg.norm(grad)),"model_feature_mean":mean,
                "KL_true_to_model":float(true_p@np.log(true_p/p)),
                "world_probabilities":p}
    for k in range(steps+1):
        rec=evaluate(w);rec["step"]=k;history.append(rec)
        if k==steps:break
        after=w+float(learning_rate)*rec["gradient"]
        if k==0:first={"before":w.copy(),"data_feature_mean":data_mean,"model_feature_mean":rec["model_feature_mean"],
                       "penalty_gradient":-float(l2)*w,"gradient":rec["gradient"],"learning_rate":float(learning_rate),"after":after.copy()}
        w=after
    final=history[-1];init=history[0]
    return {"parameters":{"seed":seed,"true_weights":list(true_weights),"samples":samples,"train_size":train_size,
                          "heldout_size":samples-train_size,"steps":steps,"learning_rate":learning_rate,"l2":l2,
                          "initial_weights":list(initial_weights),"objective":"mean complete-world log likelihood - (l2/2)*sum(weights**2)",
                          "optimizer":"full-batch gradient ascent with exact enumeration of 32 worlds",
                          "selection":"fixed 400 updates by default; heldout data are used only for reporting"},
            "world_order":ATOM_ORDER,"worlds":x,"features":n,"true_probabilities":true_p,
            "sampled_world_indices":indices,"sampled_worlds":x[indices],
            "train_indices_within_sample":np.arange(train_size),"heldout_indices_within_sample":np.arange(train_size,samples),
            "train_world_histogram":np.bincount(train_indices,minlength=len(x)),
            "heldout_world_histogram":np.bincount(held_indices,minlength=len(x)),
            "first_update":first,"history":history,"final_weights":w,
            "initial_train_NLL":-init["train_mean_log_likelihood"],"final_train_NLL":-final["train_mean_log_likelihood"],
            "initial_heldout_NLL":-init["heldout_mean_log_likelihood"],"final_heldout_NLL":-final["heldout_mean_log_likelihood"],
            "initial_KL_true_to_model":init["KL_true_to_model"],"final_KL_true_to_model":final["KL_true_to_model"],
            "final_query_marginals":two_people(w)["query_marginals"]}

def make_figures(results,training,sampling,out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    made=[]
    def finish(fig,name):
        fig.tight_layout();p=out/name;fig.savefig(p,dpi=160,bbox_inches="tight");plt.close(fig);made.append(p.as_posix())
    # All plot values come from the current arguments.
    g=results["single_person"];p=np.array(g["probabilities"])
    fig,axs=plt.subplots(1,2,figsize=(9,3.4))
    axs[0].bar(["TT","TF","FT","FF"],p,color=["#147d92","#e17442","#147d92","#147d92"])
    for i,v in enumerate(p):axs[0].text(i,v+0.008,f"{v:.4f}",ha="center")
    axs[0].set_ylim(0,max(p)*1.25);axs[0].set_title(f"H implies R, w={g['weight']:g}");axs[0].set_ylabel("World probability")
    vals=[g["p_R_given_H_true"],g["p_R_given_H_false"]]
    axs[1].bar(["H = true","H = false"],vals,color=["#147d92","#64875d"])
    for i,v in enumerate(vals):axs[1].text(i,v+.018,f"P(R=1)={v:.4f}",ha="center")
    axs[1].set_ylim(0,1.08);axs[1].set_title("Conditioning changes the denominator")
    finish(fig,"01-single-worlds.png")
    g=results["two_people"];rows=g["rows"];labels=["".join(map(str,row["query_bits"])) for row in rows]
    vals=np.array([r["probability"] for r in rows]);fig,ax=plt.subplots(figsize=(8,3.8))
    ax.bar(labels,vals,color=["#147d92" if r["query_bits"][2] else "#bec9cb" for r in rows])
    for i,v in enumerate(vals):ax.text(i,v+.007,f"{v:.4f}",ha="center")
    ax.set_ylim(0,max(vals)*1.2);ax.set_xlabel("Bits = R_A, H_B, R_B");ax.set_ylabel("P(world | F=1, H_A=1)")
    ax.set_title(f"8 worlds; weights={list(g['weights'])}; P(R_B=1)={g['query_marginals'][2]:.4f}")
    finish(fig,"02-eight-worlds.png")
    fig,axs=plt.subplots(1,2,figsize=(10,4));K=np.array(results["gibbs"]["random_scan_kernel"])
    im=axs[0].imshow(K,cmap="Blues",vmin=0,vmax=1);fig.colorbar(im,ax=axs[0],shrink=.75,label="Transition probability")
    axs[0].set_xticks(range(8),labels,rotation=45);axs[0].set_yticks(range(8),labels);axs[0].set_xlabel("Next");axs[0].set_ylabel("Current")
    axs[0].set_title("Random scan: choose 1 of 3 coordinates")
    tr=results["gibbs"]["systematic_sweep_trace"];axs[1].bar(QUERY_ORDER,[z["p1"] for z in tr],label="P(bit = 1)",color="#147d92")
    axs[1].scatter(range(3),[z["uniform"] for z in tr],marker="x",s=80,color="#c54b35",label="Uniform draw")
    axs[1].set_ylim(0,1);axs[1].legend(loc="upper right");axs[1].set_title("One systematic sweep: 000 to "+"".join(map(str,results["gibbs"]["final"])))
    finish(fig,"03-gibbs-step-kernel.png")
    fig,axs=plt.subplots(1,3,figsize=(11,3.3));cum=np.array(sampling["cumulative_marginals"]);exact=sampling["exact_marginals"]
    for j,ax in enumerate(axs):
        for c in range(cum.shape[0]):ax.plot(np.arange(1,cum.shape[1]+1),cum[c,:,j],lw=.9,alpha=.75,label=f"chain {c+1}")
        ax.axhline(exact[j],ls="--",color="black",label=f"exact {exact[j]:.4f}")
        ax.set_title(QUERY_ORDER[j]);ax.set_xlabel("Retained sweep");ax.set_ylim(0,1);ax.legend(fontsize=8,loc="lower right")
    axs[0].set_ylabel("Cumulative P(bit = 1)")
    finish(fig,"04-gibbs-marginals.png")
    g=results["learning"];means=[g["observed_counts"],g["posterior_mean"],g["model_mean"]]
    fig,axs=plt.subplots(1,2,figsize=(10,3.7));xx=np.arange(2)
    for k,(v,label) in enumerate(zip(means,["Observed complete world","Posterior given evidence","Unconditional model"])):
        axs[0].bar(xx+(k-1)*.24,v,width=.23,label=label)
    axs[0].set_xticks(xx,["n1","n2"]);axs[0].set_ylim(0,2.5);axs[0].legend(fontsize=8,loc="upper right");axs[0].set_title("Three different feature counts")
    for k,key in enumerate(["complete","conditional","partial"]):
        axs[1].bar(xx+(k-1)*.24,g["cases"][key]["gradient"],width=.23,label=key)
    axs[1].set_xticks(xx,["gradient w1","gradient w2"]);axs[1].axhline(0,color="black",lw=.7);axs[1].legend();axs[1].set_title("Which expectation is subtracted?")
    finish(fig,"05-learning-gradients.png")
    fig,axs=plt.subplots(1,2,figsize=(10,3.5));v1=np.array(g["correct_partial_gradient"]);v2=np.array(g["slide_p22_gradient_as_printed"])
    axs[0].bar(xx-.18,v1,width=.35,label="Posterior: P(H|X)")
    axs[0].bar(xx+.18,v2,width=.35,label="Printed joint: P(X,H)")
    axs[0].set_xticks(xx,["w1","w2"]);axs[0].axhline(0,color="black",lw=.7);axs[0].legend(fontsize=9)
    axs[0].set_title(f"Missing-data gradient; P(X)={g['P_evidence']:.4f}")
    base=np.array(g["weights"]);grid=np.linspace(base[0]-.6,base[0]+.6,101)
    ll=[distribution((v,base[1]),conditional_states())[4]-distribution((v,base[1]))[4] for v in grid]
    axs[1].plot(grid,ll,color="#147d92");point=g["cases"]["partial"]["log_likelihood"]
    axs[1].plot(grid,point+v1[0]*(grid-base[0]),"--",label="Correct local tangent")
    axs[1].plot(grid,point+v2[0]*(grid-base[0]),":",label="Printed expression")
    axs[1].set_xlabel("w1 (w2 fixed)");axs[1].set_ylabel("log P(evidence)");axs[1].legend(fontsize=8);axs[1].set_title("The normalization changes the derivative")
    finish(fig,"06-missing-gradient.png")
    fig,axs=plt.subplots(1,2,figsize=(10,3.5));g=results["negative_weight"]
    axs[0].bar(["TT","TF","FT","FF"],np.array(g["observed_counts"])/g["sample_size"],alpha=.5,label="Observed fraction")
    axs[0].plot(range(4),g["fitted_world_probabilities"],"o-",label=f"Fitted, w={g['optimal_weight']:.4f}")
    axs[0].legend();axs[0].set_title("A negative weight favors the violation" if g["optimal_weight"] < 0 else ("A positive weight favors satisfaction" if g["optimal_weight"] > 0 else "Zero weight makes worlds uniform"))
    c=results["cnf"];ids=np.arange(8)
    axs[1].plot(ids,c["whole_formula_p"],"o-",label="Whole formula")
    axs[1].plot(ids,c["same_weight_each_clause_p"],"x--",label="Each clause gets w")
    axs[1].plot(ids,c["half_weight_each_clause_p"],"s:",label="Each clause gets w/2")
    axs[1].set_xticks(ids,["".join(map(str,b)) for b in c["worlds"]],rotation=45);axs[1].set_xlabel("F, H_A, H_B");axs[1].legend(fontsize=8);axs[1].set_title("CNF weights define the soft model")
    finish(fig,"07-negative-cnf.png")
    hist=training["history"];steps=[v["step"] for v in hist];ws=np.array([v["weights"] for v in hist])
    fig,axs=plt.subplots(1,3,figsize=(12,3.7))
    for j in range(2):
        axs[0].plot(steps,ws[:,j],label=f"learned w{j+1}")
        axs[0].axhline(training["parameters"]["true_weights"][j],color=f"C{j}",ls="--",alpha=.65)
    axs[0].legend(fontsize=8);axs[0].set_title("Weights (dashed: data generator)")
    axs[1].plot(steps,[-v["train_mean_log_likelihood"] for v in hist],label="train")
    axs[1].plot(steps,[-v["heldout_mean_log_likelihood"] for v in hist],label="heldout")
    axs[1].legend();axs[1].set_title("Mean negative log likelihood")
    axs[2].plot(steps,[v["KL_true_to_model"] for v in hist],color="#147d92");axs[2].set_title("KL(true || learned)")
    for ax in axs:ax.set_xlabel("Full-batch update")
    finish(fig,"08-weight-training.png")
    d=results["official_data"];fig,axs=plt.subplots(1,2,figsize=(10,3.6))
    names=[f["file"].replace(".db","") for f in d["files"]];counts=[f["fact_rows"] for f in d["files"]]
    axs[0].bar(names,counts,color="#147d92")
    for j,v in enumerate(counts):axs[0].text(j,v+12,str(v),ha="center")
    axs[0].set_ylim(0,max(counts)*1.2);axs[0].set_title(f"Official five .db files: {sum(counts)} written facts");axs[0].set_ylabel("Rows")
    axs[1].axis("off");axs[1].text(0,.9,f"{d['predicate_declarations']} predicate declarations\n{d['formula_count']} formula lines\n{d['union_distinct_constant_strings']} distinct argument strings\n{len(d['observed_predicate_names'])} predicate names in written facts",va="top",fontsize=13,linespacing=1.8)
    axs[1].text(0,.14,"Unlisted atoms: choose closed-world or missing-data\nsemantics before defining the training objective.",fontsize=10)
    finish(fig,"09-official-data.png")
    return made

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output-dir",default=str(Path(__file__).resolve().parent))
    ap.add_argument("--w1",type=float,default=1.5);ap.add_argument("--w2",type=float,default=1.1)
    args=ap.parse_args();out=Path(args.output_dir);root=Path(__file__).resolve().parents[3]
    fixed=run_fixed(root,(args.w1,args.w2));training=fit_synthetic();sampling=gibbs_sampling((args.w1,args.w2))
    save_json(out/"results.json",fixed);save_json(out/"training-results.json",training)
    np.savez_compressed(out/"gibbs-samples.npz",uniforms=sampling["uniforms"],samples=sampling["samples"],starts=sampling["starts"])
    saved={k:v for k,v in sampling.items() if k not in ("uniforms","samples","cumulative_marginals")}
    save_json(out/"gibbs-summary.json",saved)
    figs=make_figures(fixed,training,sampling,out/"figures")
    save_json(out/"figure-manifest.json",{"figures":figs,"parameters":fixed["metadata"]})
    print(json.dumps(serial({"fixed":str(out/"results.json"),"figures":len(figs),"training_final":training["final_weights"],
                           "heldout_NLL":[training["initial_heldout_NLL"],training["final_heldout_NLL"]],
                           "gradient_norm":training["history"][-1]["gradient_norm"],
                           "gibbs_pooled":sampling["pooled_marginals"]}),ensure_ascii=False))
if __name__=="__main__":main()
