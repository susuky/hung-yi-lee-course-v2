"""24 complete numerical groups. Defaults in data.json; all custom runs return fresh values."""
from __future__ import annotations
import argparse,itertools,json,math
from pathlib import Path
import numpy as np
from mln_core import *

HERE=Path(__file__).resolve().parent
def load_data():return json.loads((HERE/"data.json").read_text(encoding="utf-8"))
def run(data=None):
    d=load_data() if data is None else data;w=np.array(d["lecture"]["weights"],float)
    model=lecture_model(w);cond=lecture_model(w,True);results={}
    def put(key,origin,inputs,values):results[key]={"origin":origin,"inputs":inputs,**values}
    # 01–06: worlds, factors, logistic regression and signs.
    imp=[{"H":int(h),"R":int(r),"truth":int(not h or r)} for h,r in bits(2)]
    truth=[{"F":int(f),"HA":int(a),"HB":int(b),"truth":int(not f or a==b)} for f,a,b in bits(3)]
    put("01_truth_grounding","原課9–19頁",{"persons":["Anna","Bob"],"friend_atoms":["F_AB"]},
        {"implication":imp,"friend_formula":truth,"atoms":ATOM_ORDER,"all_world_count":32,
         "evidence":d["lecture"]["evidence"],"conditional_world_count":8,
         "three_people_unary_atoms":6,"three_people_friend_atoms":3,"three_people_world_count":512,
         "hard_survivors":cond["states"][np.all(cond["counts"]==[2,1],axis=1)]})
    x=bits(2);f=np.array([int(not h or r) for h,r in x]);p,z=probabilities(w[0]*f)
    limits=[]
    for v in [0.,float(w[0]),5.,20.]:
        q,lz=probabilities(v*f);limits.append({"weight":v,"p":q,"satisfied_mass":float(q@f),"P_R_given_H":1/(1+math.exp(-v))})
    put("02_single_person","原課18頁；另列不同權重",{"weight":w[0],"state_order":["H","R"]},
        {"states":x,"truth":f,"scores":w[0]*f,"p":p,"Z":math.exp(z),"P_R_given_H":1/(1+math.exp(-w[0])),
         "P_R_given_not_H":.5,"weight_comparison":limits})
    put("03_two_people","原課19頁，沿用已核秋季同算例的定義",{"weights":w,"atoms":ATOM_ORDER},
        {"full":model,"conditioned":cond,"query_order":QUERY_ORDER,
         "query_marginals":cond["p"]@cond["states"][:,[3,2,4]],
         "MAP_query":cond["states"][int(np.argmax(cond["p"])),[3,2,4]],
         "P_evidence":math.exp(cond["logZ"]-model["logZ"]),
         "rounded_probability_sum":float(np.round(cond["p"],2).sum())})
    ld=d["logistic"];xx=np.array(ld["features"]);ww=np.array(ld["weights"]);bias=ld["bias"]
    ls=float(ww@xx+bias);lf=np.array([np.r_[xx,1],np.zeros(len(xx)+1)]);lp,lz=probabilities([ls,0])
    wi=np.r_[ww,bias];wrong=np.array([np.r_[np.ones(len(xx)),1],np.r_[1-xx,0]])
    put("04_logistic_conjunction","原課26–28頁公式；數值為新增",ld,
        {"class_order":[1,0],"feature_rows":lf,"scores":lf@wi,"probabilities":lp,"logZ":lz,
         "sigmoid":1/(1+math.exp(-ls)),"implication_feature_rows":wrong,
         "implication_scores":wrong@wi,"implication_p":probabilities(wrong@wi)[0],
         "implication_minus_conjunction_constant":wrong@wi-lf@wi,
         "reverse_implication_feature_rows":np.array([np.r_[xx,1],np.r_[np.ones(len(xx)),0]]),
         "reverse_implication_p":probabilities(np.array([np.r_[xx,1],np.r_[np.ones(len(xx)),0]])@wi)[0]})
    x=bits(3);F,A,B=x.T.astype(bool);whole=(~F|(A==B)).astype(int)
    c1=(~F|~A|B).astype(int);c2=(~F|A|~B).astype(int)
    put("05_cnf_equivalence","原課完整Friend公式的CNF展開",{"weight":w[1],"atoms":["F","HA","HB"]},
        {"states":x,"whole":whole,"clause1":c1,"clause2":c2,"clause_sum":c1+c2,
         "constant_difference":c1+c2-whole,
         "whole_p":probabilities(w[1]*whole)[0],"same_weight_p":probabilities(w[1]*(c1+c2))[0],
         "half_weight_p":probabilities(.5*w[1]*(c1+c2))[0]})
    x=bits(2);f=np.array([int(not h or r) for h,r in x]);nw=d["negative"]["weight"]
    put("06_negative_weight","新增負權重例，對照Poon2006整個formula取反",{"weight":nw,"atoms":["H","R"]},
        {"states":x,"formula_truth":f,"complement_truth":1-f,"original_scores":nw*f,
         "complement_scores":-nw*(1-f),"constant_difference":nw*f+nw*(1-f),
         "original_p":probabilities(nw*f)[0],"complement_p":probabilities(-nw*(1-f))[0]})
    # 07–11: all finite transition kernels and per-factor auxiliary variables.
    K,loc=gibbs_kernel(cond["states"],cond["scores"],[3,2,4])
    q=np.array(d["lecture"]["gibbs_initial"]);trace=[]
    for j,u in enumerate(d["lecture"]["gibbs_uniforms"]):
        before=q.copy();pair=[]
        for bit in [0,1]:
            qq=q.copy();qq[j]=bit;ra,hb,rb=qq
            pair.append([1,1,hb,ra,rb])
        scores=lecture_features(pair)[1]@w;pp,_=probabilities(scores);q[j]=int(u<pp[1])
        trace.append({"coordinate":QUERY_ORDER[j],"before":before,"scores0_1":scores,"p0_1":pp,"uniform":u,"after":q.copy()})
    put("07_gibbs_kernel","原課30頁；新增完整8×8矩陣與一輪固定亂數",{"weights":w,"coordinates":QUERY_ORDER},
        {"states":cond["states"],"kernel":K,"local_conditionals":loc,"p":cond["p"],"summary":kernel_summary(K,cond["p"]),"sweep":trace})
    factorweights=np.array([w[0],w[0],w[1]])
    mc=ideal_mcsat(model["ground_truth"],factorweights);mcc=ideal_mcsat(cond["ground_truth"],factorweights)
    current=np.array(d["lecture"]["mcsat_original_world"]);truth=lecture_features(current)[0][0]
    us=np.array(d["lecture"]["mcsat_uniforms"]);chosen=np.flatnonzero((truth==1)&(us<mc["retention_probabilities"]))
    sat=np.flatnonzero(np.all(model["ground_truth"][:,chosen]==1,axis=1))
    dest=int(sat[min(int(d["lecture"]["mcsat_next_uniform"]*len(sat)),len(sat)-1)])
    put("08_ideal_mcsat","原課31–35頁與Poon2006 ideal uniform SAT",d["lecture"],
        {"factor_order":["H_A=>R_A","H_B=>R_B","F_AB=>(H_A<=>H_B)"],
         "factor_weights":factorweights,"full":mc,"conditioned":mcc,
         "full_summary":kernel_summary(mc["kernel"],model["p"]),"conditional_summary":kernel_summary(mcc["kernel"],cond["p"]),
         "original_current_truth":truth,"selected_factors":chosen,"selected_sat_indices":sat,
         "selected_sat_count":len(sat),"next_index":dest,"next_world":model["states"][dest]})
    x=bits(2);eq=(x[:,0]==x[:,1]).astype(int);sw=d["sampling"]["strong_weight"]
    p,z=probabilities(sw*eq);Kg,_=gibbs_kernel(x,sw*eq);Km=ideal_mcsat(eq[:,None],[sw])["kernel"]
    trajectories=[]
    for k in [0,1,2,10,100,1000]:
        start=np.array([0.,0.,0.,1.]);pg=start@np.linalg.matrix_power(Kg,k);pm=start@np.linalg.matrix_power(Km,k)
        trajectories.append({"steps":k,"gibbs":pg,"mcsat":pm,"gibbs_TV":float(np.abs(pg-p).sum()/2),"mcsat_TV":float(np.abs(pm-p).sum()/2)})
    put("09_strong_equality","新增兩變數強規則例",{"weight":sw,"states":x,"equality":eq},
        {"p":p,"gibbs":Kg,"mcsat":Km,"trajectories":trajectories,
         "gibbs_gap":1-sorted(np.abs(np.linalg.eigvals(Kg)))[-2],
         "mcsat_gap":1-sorted(np.abs(np.linalg.eigvals(Km)))[-2],
         "hard_states":[[1,1],[0,0]],"hard_single_site_kernel":np.eye(2),"hard_joint_kernel":np.full((2,2),.5)})
    scores=np.array([0.,.7,1.4]);heights=np.exp(scores);levels=np.r_[0.,np.sort(np.unique(heights))]
    S=np.zeros((3,3));pieces=[]
    for i in range(3):
        for lo,hi in zip(levels[:-1],levels[1:]):
            if hi<=heights[i]+1e-12:
                active=np.flatnonzero(heights>=hi-1e-12);mass=(hi-lo)/heights[i]
                S[i,active]+=mass/len(active)
                pieces.append({"from":i,"interval":[lo,hi],"states":active,"interval_probability":mass})
    pp,_=probabilities(scores)
    put("10_slice_auxiliary","新增離散slice高度例，對照原課33–34頁",{"scores":scores},
        {"heights":heights,"intervals":pieces,"kernel":S,"p":pp,"summary":kernel_summary(S,pp)})
    x=bits(2);clause=np.any(x==1,axis=1).astype(int);nw=-d["negative"]["independent_literal_weight"]
    good=ideal_mcsat((1-clause)[:,None],[-nw]);bad=ideal_mcsat(1-x,[-nw,-nw])
    target=probabilities(nw*clause)[0];wrongp=probabilities((-nw)*(1-x).sum(axis=1))[0]
    put("11_grouped_negative_clause","Poon2006：否定A∨B後的兩個literal共用一次選入",{"weight":nw,"states":x},
        {"original_clause":clause,"negated_conjunction":1-clause,"target":target,
         "correct_kernel":good,"independent_literal_kernel":bad,"incorrect_target":wrongp,
         "correct_summary":kernel_summary(good["kernel"],target),
         "wrong_target_stationarity":target@bad["kernel"]})
    # 12–17: exact gradients, hidden positive phase and structure search.
    lc=likelihood_cases(w,d["learning"]["eta"])
    put("12_likelihood_derivatives","原課37–38頁；新增一步更新",d["learning"],
        {"weights":w,"counts":lc["observed_counts"],"model_mean":lc["model_mean"],
         "model_covariance":lc["model_covariance"],"complete":lc["cases"]["complete"],"conditional":lc["cases"]["conditional"]})
    counts=np.zeros(32);counts[0]=1
    pl=pseudolikelihood(model["counts"],model["states"],counts,w)
    coeff=np.array([1.,.5,.5,.5,.5]);wpl=pseudolikelihood(model["counts"],model["states"],counts,w,coeff)
    put("13_pseudo_likelihood","原課39–40頁PL；Kok2005依predicate平均的WPLL",{"observed":d["learning"]["observed"],"weights":w,"wpll_coefficients":coeff},
        {"PL":pl,"WPLL":wpl,"PL_gradient_FD":five_point(lambda v:pseudolikelihood(model["counts"],model["states"],counts,v)["objective"],w)})
    put("14_hidden_positive_phase","原課41–42頁：正相以觀察到的X條件化",{"evidence":d["lecture"]["evidence"],"weights":w},
        {"P_evidence":lc["P_evidence"],"conditional_mean":lc["posterior_mean"],"unconditional_mean":lc["model_mean"],
         "conditional_covariance":lc["posterior_covariance"],"unconditional_covariance":lc["model_covariance"],
         "partial":lc["cases"]["partial"],"printed_missing_denominator_positive":lc["incorrect_unnormalized_positive"],
         "printed_missing_denominator_gradient":lc["incorrect_gradient"]})
    sd=d["sampling"];rng=np.random.default_rng(sd["seed"]);uniforms=rng.random(sd["burn"]+sd["kept"])
    allK={"gibbs":gibbs_kernel(model["states"],model["scores"])[0],"mcsat":mc["kernel"]}
    estimates={}
    for name,k in allK.items():
        index=31;chain=[]
        for u in uniforms:
            index=min(int(np.searchsorted(np.cumsum(k[index]),u,side="right")),31);chain.append(index)
        kept=np.array(chain[sd["burn"]:]);ns=model["counts"][kept]
        estimates[name]={"state_indices":chain,"retained_indices":kept,"feature_mean":ns.mean(axis=0),
             "running_feature_mean":np.cumsum(ns,axis=0)/np.arange(1,len(ns)+1)[:,None],
             "world_frequencies":np.bincount(kept,minlength=32)/len(kept)}
    put("15_sampled_expectations","新增固定seed，兩抽樣器用同一串uniform",sd,
        {"uniforms":uniforms,"exact_mean":model["mean"],"exact_p":model["p"],"chains":estimates})
    cc=np.array(d["negative"]["world_counts"],float);N=cc.sum();sat=(cc[0]+cc[2]+cc[3])/N
    optimum=math.log(sat/(3*(1-sat)));sf=np.array([1,0,1,1]);fp=probabilities(optimum*sf)[0]
    put("16_negative_weight_fit","新增單人經驗計數，沿用已核秋季負權重例",{"counts":cc,"worlds":bits(2)},
        {"satisfied_fraction":sat,"uniform_satisfied_fraction":.75,"optimal_weight":optimum,"fitted_p":fp,
         "fitted_satisfied_mass":float(fp@sf),"sample_log_likelihood":float(cc@np.log(fp)),
         "gradient":float(N*(sat-fp@sf))})
    st=d["structure"];x=bits(3);a,b,c=x.T.astype(bool);base=x.astype(float);cand={
      "A_implies_B":(~a|b).astype(int),"B_implies_C":(~b|c).astype(int),
      "A_implies_C":(~a|c).astype(int),"A_equivalent_B":(a==b).astype(int)}
    bfit=newton_fit(base,x,st["counts"],st["l2"]);fits=[]
    for name,feat in cand.items():
        f=np.column_stack((base,feat));r=newton_fit(f,x,st["counts"],st["l2"],np.r_[bfit["weights"],0.])
        cost=st["length_penalty"]*2
        fits.append({"candidate":name,"feature":feat,"features":f,"fit":r,"complexity_penalty":cost,
                     "gain":r["objective"]-bfit["objective"]-cost})
    put("17_structure_candidate_refits","新增完整有限資料；Kok2005 warm-start/refit概念",st,
        {"states":x,"unit_features":base,"baseline":bfit,"candidates":fits,
         "selected":max(fits,key=lambda r:r["gain"])["candidate"],
         "BUSL_source_example":{"head":["Actor(brando)","Actor(coppola)"],
             "template_rows":[[1,1,1,1,1,0,0,0],[0,0,1,0,1,1,1,1]],
             "column_names":["Actor(A)","WorkedFor(A,B)","Movie(C,A)","WorkedFor(A,D)&Movie(E,D)","Movie(F,A)&Movie(F,G)","Director(A)","WorkedFor(H,A)","WorkedFor(I,A)&Movie(J,I)"]}})
    # 18–24: semantic clustering, higher-order transfer and coreference.
    md=d["mrc"];t=md["block"]["true_count"];f=md["block"]["false_count"];prob,ll=entropy_term(t,f,md["alpha"],md["beta"])
    plainp,plainll=entropy_term(t,f);H=-(plainp*math.log(plainp)+(1-plainp)*math.log1p(-plainp))
    put("18_block_entropy","原課58–60頁組合大小；新增t9/f3",md["block"],
        {"size":t+f,"alpha":md["alpha"],"beta":md["beta"],"smoothed_p":prob,"smoothed_fit":ll,
         "unsmoothed_p":plainp,"unsmoothed_fit":plainll,"entropy":H,"negative_count_entropy":-(t+f)*H,
         "weight_log_odds":math.log((t+md["alpha"])/(f+md["beta"]))})
    cluster=mrc_search(md["tensor"],md["alpha"],md["beta"],md["lambda"],md["mu"],md["p_false"])
    put("19_joint_relational_clustering","新增18triple完整輸入；比較原課與Kok2008目標",md,cluster)
    kd=d["transfer"];x=bits(3);klrows=[]
    for name,counts in kd["counts"].items():
        counts=np.array(counts,float);p=(counts+kd["dirichlet_alpha"])/(counts.sum()+8*kd["dirichlet_alpha"]);decomps=[]
        for j in range(3):
            other=[k for k in range(3) if k!=j];p1=np.zeros(2);p2=np.zeros((2,2))
            for row,pr in zip(x,p):p1[row[j]]+=pr;p2[tuple(row[other])]+=pr
            q=np.array([p1[row[j]]*p2[tuple(row[other])] for row in x])
            terms=p*np.log(p/q)
            decomps.append({"isolated_variable":j,"marginal_one":p1,"marginal_two":p2,
                           "product_q":q,"KL_terms":terms,"KL":float(terms.sum())})
        klrows.append({"name":name,"counts":counts,"p":p,"decompositions":decomps,"score_min_KL":min(r["KL"] for r in decomps)})
    put("20_second_order_KL","Davis2009的min-KL；三組新增計數",kd,{"states":x,"candidates":klrows})
    # Legal arity/type maps for the source formula shown in TAMAR Figure4.
    members={("movie","director"),("movie","actor")};roles={"Director":{"director"},"Actor":{"actor"}}
    worked={("actor","director")};maprows=[]
    for prof,student in [("Director","Actor"),("Actor","Director")]:
        ground=[]
        for a,b in itertools.product(["director","actor"],repeat=2):
            antecedent=(("movie",a) in members and ("movie",b) in members and a in roles[prof] and b in roles[student] and a!=b)
            cons=(b,a) in worked
            ground.append({"A":a,"B":b,"antecedent":bool(antecedent),"WorkedFor_B_A":cons,"formula":bool(not antecedent or cons)})
        maprows.append({"mapping":{"Publication":"MovieMember","Professor":prof,"Student":student,"AdvisedBy":"WorkedFor","SamePerson":"SamePerson"},
                        "groundings":ground,"satisfied_count":sum(r["formula"] for r in ground)})
    put("21_typed_transfer","TAMAR Figure4樣板；新增兩人一電影的可檢查事實",
        {"source_types":{"Publication":["Title","Person"],"Professor":["Person"],"Student":["Person"],"AdvisedBy":["Person","Person"]},
         "target_types":{"MovieMember":["Movie","Person"],"Director":["Person"],"Actor":["Person"],"WorkedFor":["Person","Person"],"Cites":["Movie","Movie"]},
         "facts":{"MovieMember":sorted(members),"Director":["director"],"Actor":["actor"],"WorkedFor":sorted(worked)}},
        {"type_map":{"Title":"Movie","Person":"Person"},"legal_maps":maprows,
         "excluded_binary_map":{"AdvisedBy_to_Cites":"arity2matches but Person maps toPerson, notMovie"},
         "consequent_argument_order":["B","A"]})
    cd=d["coreference"];cr=coref_objective(cd["weights"]);cnew=np.asarray(cd["weights"])+d["learning"]["eta"]*cr["gradient"];after=coref_objective(cnew)
    put("22_coreference_allowed_mass","原課66–71頁目標；新增五mention完整枚舉",cd,
        {**cr,"gradient_five_point":five_point(lambda v:coref_objective(v)["log_allowed_mass"],cd["weights"]),
         "weights_after":cnew,"allowed_mass_after":after["allowed_mass"],"eta":d["learning"]["eta"]})
    ct=coref_train(cd["initial"],cd["eta"],cd["steps"],cd["l2"])
    put("23_coreference_training","新增規則弱監督目標：合法群組總機率加L2",cd,ct)
    tables=d["source_tables"];f1=np.array([r[3] for r in tables["muc6"][-5:]])
    put("24_original_result_tables","Poon2008原Tables1/3與三個UW版本",tables,
        {"muc6_incremental_F1":f1,"muc6_incremental_gain_points":np.diff(f1),
         "muc6_full_vs_rule_han_gain_points":79.2-76.7,
         "ace2_full_minus_DB_points":[67.4-69.2,67.4-67.5,70.4-72.5]})
    return {"metadata":{"course":"MLDS2015 spring MLN(v3)","dtype":"float64","group_count":len(results),
       "lecture_atoms":ATOM_ORDER,"scope":"24 groups; new finite examples carry explicit input/origin fields.",
       "max_tie_rule":"First enumerated row."},"groups":results}
def main():
    p=argparse.ArgumentParser();p.add_argument("--data");p.add_argument("--out",default=str(HERE/"results.json"));a=p.parse_args()
    data=json.loads(Path(a.data).read_text(encoding="utf-8")) if a.data else None
    r=run(data);save_json(a.out,r)
    print(json.dumps({"output":a.out,"groups":len(r["groups"]),
       "lecture_Bob_marginal":r["groups"]["03_two_people"]["query_marginals"][2],
       "MC_SAT_rows":len(r["groups"]["08_ideal_mcsat"]["full"]["kernel"]),
       "MRC_partitions":len(r["groups"]["19_joint_relational_clustering"]["all_partitions"]),
       "coref_partitions":len(r["groups"]["22_coreference_allowed_mass"]["data"]["rows"]),
       "coref_mass_first_last":[r["groups"]["23_coreference_training"]["history"][0]["allowed_mass"],r["groups"]["23_coreference_training"]["history"][-1]["allowed_mass"]]},ensure_ascii=False))
if __name__=="__main__":main()
