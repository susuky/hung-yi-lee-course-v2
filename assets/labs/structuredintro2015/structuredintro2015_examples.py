"""Numerical companion for MLDS 2015 Structured Introduction (v3).

All added coordinates, weights and short candidate sets are explicit teaching
inputs. Original lecture examples and retained 2016 experiments are identified
in each group's origin. No external data or training is downloaded.
"""
from __future__ import annotations
import argparse
import itertools
import json
import math
from collections import Counter
from pathlib import Path

def dot(a,b): return sum(x*y for x,y in zip(a,b))
def add(a,b): return [x+y for x,y in zip(a,b)]
def sub(a,b): return [x-y for x,y in zip(a,b)]
def mul(c,a): return [c*x for x in a]
def norm2(a): return dot(a,a)
def first_max(xs): return max(range(len(xs)), key=lambda i:xs[i])
def softmax(xs):
    m=max(xs); e=[math.exp(x-m) for x in xs]; z=sum(e)
    return [v/z for v in e]
def overlapping(text,pattern):
    return sum(text[i:i+len(pattern)]==pattern for i in range(max(0,len(text)-len(pattern)+1)))

def score_and_search_counts():
    rows=[]
    for x,ys,scores in [
        ("How are you",["你好嗎","嗨","天氣好嗎","哈哈哈"],[10,4,0,-5]),
        ("I am sorry",["對不起","天氣很好","哈哈哈","人帥真好"],[10,1,0,-1])
    ]:
        rows.append(dict(x=x,candidates=ys,source_scores=scores,
            probabilities_from_new_softmax=softmax(scores),
            shifted_scores=[s+100 for s in scores],
            shifted_probabilities=softmax([s+100 for s in scores]),
            prediction_index=first_max(scores)))
    return dict(origin="v3 pp5–6 original scores; softmax is an added normalization example; pp15,17 search counts",
        rows=rows,summary_subset_counts=[dict(sentences=n,subsets=2**n) for n in [4,5,20]],
        complete_ranking_counts=[dict(documents=n,permutations=math.factorial(n)) for n in [3,5,10]],
        large_ranking=dict(documents=10000,log10_permutations=math.lgamma(10001)/math.log(10)))

def translation_features(weights=None):
    w=list(weights or [2,-1,1.5,.5,.25,-.5])
    x="I am a student"; ys=["我是學生","你是學生","我是你好","你好你好","好你","學生是我"]
    rows=[]
    for y in ys:
        f=[int("I" in x.split() and "我" in y),
           int("I" in x.split() and "你" in y),
           int("I am" in x and "我是" in y),
           int(x.split()[0]=="I" and y.startswith("我")),
           overlapping(y,"你好"),overlapping(y,"好你")]
        rows.append(dict(y=y,features=f,contributions=[a*b for a,b in zip(w,f)],score=dot(w,f)))
    return dict(origin="v3 p20 six feature definitions; x, candidate set and weights are explicit new teaching inputs",
        x=x,weights=w,feature_names=["I_and_我","I_and_你","I_am_and_我是","first_I_first_我","count_你好","count_好你"],
        rows=rows,prediction_index=first_max([r["score"] for r in rows]))

def summary_subsets(weights=None):
    w=list(weights or [2,2,-.1,1,.5])
    sentences=[dict(id="s0",words=8,important=1,definition=0,topics=[0]),
               dict(id="s1",words=10,important=0,definition=1,topics=[1]),
               dict(id="s2",words=9,important=1,definition=0,topics=[0]),
               dict(id="s3",words=6,important=0,definition=0,topics=[2])]
    rows=[]
    for mask in itertools.product([0,1],repeat=4):
        ids=[i for i,v in enumerate(mask) if v]; ss=[sentences[i] for i in ids]
        pair_count=sum(bool(set(sentences[i]["topics"]) & set(sentences[j]["topics"])) for i,j in itertools.combinations(ids,2))
        topics=set(t for s in ss for t in s["topics"])
        f=[int(any(s["important"] for s in ss)),int(any(s["definition"] for s in ss)),sum(s["words"] for s in ss),-pair_count,len(topics)]
        rows.append(dict(mask=list(mask),selected=[s["id"] for s in ss],features=f,contributions=[a*b for a,b in zip(w,f)],score=dot(w,f)))
    return dict(origin="v3 p21 importance/definition/length/succinctness/representativeness; all sentence values and formulas below are new teaching inputs",
        sentences=sentences,feature_names=["has_important","has_definition","word_count","negative_overlapping_pairs","covered_topics"],
        weights=w,rows=rows,prediction_index=first_max([r["score"] for r in rows]),
        important_only_selection=["s0","s2"])

def ranking_orders(weights=None):
    w=list(weights or [1,.5,2])
    docs={"A":dict(relevance=3,topic="news",binary_relevant=True),"B":dict(relevance=2,topic="news",binary_relevant=True),"C":dict(relevance=1,topic="sports",binary_relevant=False)}
    rows=[]
    for order in itertools.permutations(docs):
        a,b=order[:2]; f=[docs[a]["relevance"],docs[a]["relevance"]-docs[b]["relevance"],int(docs[a]["topic"]!=docs[b]["topic"])]
        count=0; precisions=[]
        for rank,d in enumerate(order,1):
            if docs[d]["binary_relevant"]:
                count+=1;precisions.append(count/rank)
        rows.append(dict(order=list(order),features=f,score=dot(w,f),precision_at_relevant_positions=precisions,average_precision=sum(precisions)/2))
    return dict(origin="v3 p22 three ranking feature ideas; explicit new three-document inputs, plus AP for the p53 Yue2007 reading",
        documents=docs,weights=w,feature_names=["top1_relevance","top1_minus_top2_relevance","top2_topic_diversity"],
        rows=rows,prediction_index=first_max([r["score"] for r in rows]))

def run_perceptron(examples,epochs=20,scale=1,stop_on_clean=True):
    w=[0]*len(examples[0]["features"][0]); traces=[];updates=[];history=[];clean=False
    for epoch in range(epochs):
        mistakes=0
        for i,ex in enumerate(examples):
            fs=[mul(scale,f) for f in ex["features"]];scores=[dot(w,f) for f in fs]; pred=first_max(scores); gold=ex["gold"]
            before=list(w); delta=sub(fs[gold],fs[pred]); wrong=pred!=gold
            if wrong:
                w=add(w,delta);mistakes+=1
            row=dict(epoch=epoch,example_index=i,scores_before=scores,prediction_index=pred,gold_index=gold,
                incorrect=wrong,weight_before=before,delta=delta,weight_after=list(w),
                perceptron_loss=max(scores)-scores[gold],cross_term=dot(before,delta),
                squared_norm_before=norm2(before),delta_squared_norm=norm2(delta),squared_norm_after=norm2(w))
            traces.append(row);history.append(list(w))
            if wrong:updates.append(dict(update=len(updates)+1,**row))
        if mistakes==0:
            clean=True
            if stop_on_clean: break
    avg=[sum(v[j] for v in history)/len(history) for j in range(len(w))]
    final=[]
    for ex in examples:
        scores=[dot(w,mul(scale,f)) for f in ex["features"]]
        average_scores=[dot(avg,mul(scale,f)) for f in ex["features"]]
        final.append(dict(scores=scores,prediction_index=first_max(scores),gold_index=ex["gold"],
            average_scores=average_scores,average_prediction_index=first_max(average_scores)))
    return dict(scale=scale,tie_rule="first candidate in listed order",trace=traces,updates=updates,
        update_count=len(updates),presentation_count=len(traces),passes=traces[-1]["epoch"]+1,clean_pass_observed=clean,
        final_weight=w,weight_after_every_example=history,averaged_weight=avg,final_predictions=final)

def geometric_updates():
    ex=[dict(x="How are you",candidates=["我很好","你好嗎","人帥真好","天氣好嗎"],features=[[1,0],[1,2],[-2,-2],[0,-3]],gold=1),
        dict(x="I am sorry",candidates=["顆顆","抱歉","太強了","我很好"],features=[[1,2],[4,1],[-1,-2],[2,-3]],gold=1)]
    u=[1/math.sqrt(2),1/math.sqrt(2)];differences=[]
    for i,e in enumerate(ex):
        for j,f in enumerate(e["features"]):
            if j!=e["gold"]:
                d=sub(e["features"][e["gold"]],f)
                differences.append(dict(example_index=i,wrong_index=j,difference=d,squared_norm=norm2(d),unit_separator_projection=dot(u,d)))
    delta=min(r["unit_separator_projection"] for r in differences);r2=max(r["squared_norm"] for r in differences)
    pts=[(i,j,f) for i,e in enumerate(ex) for j,f in enumerate(e["features"])]
    pairs=[dict(left=[i,j],right=[k,l],squared_distance=norm2(sub(a,b))) for (i,j,a),(k,l,b) in itertools.combinations(pts,2)]
    global_r2=max(p["squared_distance"] for p in pairs)
    baseline=run_perceptron(ex);scaled=run_perceptron(ex,scale=2)
    bounds=[]
    for row in baseline["updates"]:
        k=row["update"];w=row["weight_after"]
        bounds.append(dict(update=k,projection=dot(u,w),projection_lower=k*delta,squared_norm=norm2(w),
            squared_norm_upper=k*r2,cosine=dot(u,w)/math.sqrt(norm2(w)),cosine_lower=math.sqrt(k)*delta/math.sqrt(r2)))
    return dict(origin="v3 pp25–33 circle/star demonstration; coordinates are explicit chosen teaching values, not measurements from the drawing",
        examples=ex,unit_separator=u,gold_wrong_differences=differences,delta=delta,
        within_input_R_squared=r2,all_pairs=pairs,all_points_R_squared=global_r2,
        within_input_mistake_bound=r2/delta**2,source_all_points_mistake_bound=global_r2/delta**2,
        baseline=baseline,scaled_by_two=scaled,proof_bounds=bounds,
        scaled_delta=2*delta,scaled_R_squared=4*r2,scaled_mistake_bound=(4*r2)/(2*delta)**2)

def retained_angle_and_average():
    ex=[dict(x="retained x0",candidates=["A","B"],features=[[2,0],[3,3]],gold=1),
        dict(x="retained x1",candidates=["A","B"],features=[[2,2],[3,0]],gold=1)]
    r=run_perceptron(ex);rows=[]
    for t in r["updates"]:
        w=t["weight_after"];k=t["update"]
        rows.append(dict(update=k,weight=w,cosine_to_unit_separator=w[0]/math.sqrt(norm2(w)),
            projection_lower=k,squared_norm_upper=10*k,cosine_lower=math.sqrt(k/10)))
    mistakes_mean=[sum(t["weight_after"][j] for t in r["updates"])/len(r["updates"]) for j in range(2)]
    vote_weights=[[10],[-1],[-1]];vphi=[[0],[1]]
    votes=[first_max([dot(w,f) for f in vphi]) for w in vote_weights];mean=[sum(w[0] for w in vote_weights)/3]
    return dict(origin="Retained audited experiments/structured_perceptron_2016.py inputs and five-update example; short exact replay only",
        prior_results="experiments/output/structured-perceptron-2016/results.json",examples=ex,result=r,
        unit_separator=[1,0],delta=1,R_squared=10,mistake_bound=10,angle_rows=rows,
        average_only_mistake_steps=mistakes_mean,
        separate_voted_example=dict(origin="Explicit additional three saved parameter vectors",weights=vote_weights,features=vphi,
            votes=votes,vote_counts=[votes.count(i) for i in range(2)],voted_prediction=first_max([votes.count(i) for i in range(2)]),
            average_weight=mean,average_scores=[dot(mean,f) for f in vphi],average_prediction=first_max([dot(mean,f) for f in vphi])))

def zero_loss_ties():
    ex=[dict(x="tie input",candidates=["wrong A","wrong B","gold"],features=[[1,0],[0,1],[0,0]],gold=2)]
    r=run_perceptron(ex)
    return dict(origin="v3 pp48–51 perceptron loss, explicit tie example",examples=ex,result=r,
        loss_expression="max(0,w1,w2)",initial_active_subgradients=[[1,0],[0,1],[0,0]],
        zero_subgradient_convex_weights=[0,0,1])

def oracle_cross_term():
    phi=[[1,0],[2,-1],[0,-1]];w=[1,0];gold=0;u=[0,1];scores=[dot(w,f) for f in phi]
    rows=[]
    for name,pred in [("exact",first_max(scores)),("approximate_subset_only_candidate_2",2)]:
        d=sub(phi[gold],phi[pred]);new=add(w,d)
        rows.append(dict(oracle=name,prediction=pred,predicted_score=scores[pred],gold_score=scores[gold],
            delta=d,cross_term=dot(w,d),weight_after=new,squared_norm_after=norm2(new),
            old_norm_plus_delta_norm=norm2(w)+norm2(d)))
    return dict(origin="v3 p38 exact inference step in norm proof; explicit separable candidate set",
        candidates=["gold","highest wrong","omitted-search output"],features=phi,weight=w,gold=gold,scores=scores,
        unit_separator=u,gold_wrong_unit_margins=[dot(u,sub(phi[gold],phi[i])) for i in [1,2]],rows=rows)

def trigram_feature_update():
    words=["the","man","saw","the","dog"];gold=["D","N","V","D","N"];pred=["D","N","N","D","N"]
    def counts(tags):
        trans=Counter();emit=Counter();padded=["NULL","NULL"]+tags
        for i,(word,tag) in enumerate(zip(words,tags)):
            trans["T:"+"/".join(padded[i:i+3])]+=1;emit["E:"+tag+"/"+word]+=1
        return trans+emit
    g=counts(gold);p=counts(pred);keys=sorted(set(g)|set(p))
    return dict(origin="Collins2002 p2 exact 'the man saw the dog' example; no EOS feature in this source example",
        words=words,gold_tags=gold,predicted_tags=pred,rows=[dict(feature=k,gold_count=g[k],predicted_count=p[k],update=g[k]-p[k]) for k in keys])

def inseparable_first_pass():
    ex=[dict(x="same input, occurrence0",candidates=["A","B"],features=[[0],[1]],gold=1),
        dict(x="same input, occurrence1",candidates=["A","B"],features=[[0],[1]],gold=0)]
    r=run_perceptron(ex,epochs=3,stop_on_clean=False);u=[1];delta=1;R=1;margins=[1,-1]
    eps=[max(0,delta-m) for m in margins];D=math.sqrt(sum(e*e for e in eps));Delta=math.sqrt(R*D)
    return dict(origin="Collins2002 Theorem2 first-pass bound; explicit contradictory labels",
        examples=ex,result=r,unit_separator_candidate=u,delta=delta,R=R,margins=margins,slacks=eps,D=D,
        first_pass_mistakes=sum(t["incorrect"] for t in r["trace"] if t["epoch"]==0),
        first_pass_bound=(R+D)**2/delta**2,augmented_Delta=Delta,
        augmented_bound=(R*R+Delta*Delta)*(1+D*D/(Delta*Delta))/delta**2,
        original_p8_printed_last_expression=(R*R+D*D)/delta**2)

def multiclass_blocks():
    x=[2,-1];W=[[1,0],[0,2],[-1,-1]];flat=sum(W,[]);phi=[]
    for c in range(3):
        f=[0]*6;f[2*c:2*c+2]=x;phi.append(f)
    scores=[dot(flat,f) for f in phi];pred=first_max(scores);gold=2;d=sub(phi[gold],phi[pred]);new=add(flat,d)
    return dict(origin="v3 p54 multiclass-to-structured connection; new explicit block features",x=x,W=W,flat_weight=flat,
        features=phi,scores=scores,prediction=pred,gold=gold,delta=d,updated_flat_weight=new,
        updated_W=[new[2*i:2*i+2] for i in range(3)])

def ramp_losses(eta=.1):
    phi=[[2,0],[0,1.5],[1,.9]];w=[1,1];costs=[1,0,.1];gold=1
    def evaluate(weight):
        scores=[dot(weight,f) for f in phi];aug=[s+c for s,c in zip(scores,costs)];dim=[s-c for s,c in zip(scores,costs)]
        hat=first_max(scores);plus=first_max(dim);minus=first_max(aug)
        ps=softmax(scores);mean=[sum(p*f[j] for p,f in zip(ps,phi)) for j in range(2)]
        return dict(weight=list(weight),scores=scores,cost_augmented_scores=aug,cost_diminished_scores=dim,
            prediction=hat,prediction_cost=costs[hat],towards_index=plus,away_index=minus,
            perceptron_loss=max(scores)-scores[gold],hinge_loss=max(aug)-scores[gold],
            ramp1=max(aug)-max(scores),ramp2=max(scores)-max(dim),ramp3=max(aug)-max(dim),
            probabilities=ps,negative_log_probability_gold=-math.log(ps[gold]),
            nll_gradient=sub(mean,phi[gold]),ramp3_gradient=sub(phi[minus],phi[plus]))
    before=evaluate(w);new=sub(w,mul(eta,before["ramp3_gradient"]));after=evaluate(new)
    return dict(origin="Gimpel and Smith2012 Eq6–8,12–13; explicit finite candidate example, one unregularized local step",
        features=phi,costs=costs,designated_gold_index=gold,eta=eta,before=before,after=after,
        ramp2_below_prediction_cost=before["ramp2"]<before["prediction_cost"])

def evaluate():
    return {
        "score_and_search_counts":score_and_search_counts(),
        "translation_features":translation_features(),
        "summary_subsets":summary_subsets(),
        "ranking_orders":ranking_orders(),
        "geometric_updates":geometric_updates(),
        "retained_angle_and_average":retained_angle_and_average(),
        "zero_loss_ties":zero_loss_ties(),
        "oracle_cross_term":oracle_cross_term(),
        "trigram_feature_update":trigram_feature_update(),
        "inseparable_first_pass":inseparable_first_pass(),
        "multiclass_blocks":multiclass_blocks(),
        "ramp_losses":ramp_losses()
    }

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,default=Path(__file__).with_name("results.json"));args=ap.parse_args()
    result={"description":"MLDS2015 Structured Introduction(v3), explicit numerical companion","groups":evaluate()}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({"output":str(args.output),"groups":list(result["groups"]),
        "geometry_updates":result["groups"]["geometric_updates"]["baseline"]["update_count"],
        "retained_updates":result["groups"]["retained_angle_and_average"]["result"]["update_count"],
        "summary_best":result["groups"]["summary_subsets"]["rows"][result["groups"]["summary_subsets"]["prediction_index"]],
        "ramp3_before_after":[result["groups"]["ramp_losses"][s]["ramp3"] for s in ["before","after"]]},ensure_ascii=False))
if __name__=="__main__":main()
