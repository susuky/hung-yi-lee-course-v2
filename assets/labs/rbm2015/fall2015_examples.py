"""Small complete calculations for the 2015 fall unlabeled-data lecture.

Run:
  python fall2015_examples.py --output fall2015-additional-results.json
All three examples use only Python's standard library.
"""
from fractions import Fraction as F
from itertools import product
import argparse,json,math

def frac(v):
    v=F(v)
    return {"fraction":str(v),"value":float(v)}

def boundary_example():
    points=[("cat-label",-2,0,"given",-1),("dog-label",2,0,"given",1),
            ("u1",-3,1,"unlabeled",-1),("u2",F(-1,4),F(-7,4),"unlabeled",-1),
            ("u3",F(1,4),F(7,4),"unlabeled",1),("u4",3,-1,"unlabeled",1)]
    rows=[]
    for name,x,y,role,pseudo in points:
        x,y=F(x),F(y)
        rows.append({"id":name,"x":frac(x),"y":frac(y),"role":role,
                     "first_pseudo_label":pseudo,
                     "vertical_score":frac(x/2),"diagonal_score":frac((x+y)/2),
                     "vertical_distance":float(abs(x)),
                     "vertical_distance_squared":frac(x*x),
                     "diagonal_distance":float(abs(x+y))/math.sqrt(2),
                     "diagonal_distance_squared":frac((x+y)**2/2),
                     "vertical_functional_margin":frac(pseudo*x/2),
                     "diagonal_functional_margin":frac(pseudo*(x+y)/2)})
    return {"points":rows,"labeled_only_svm":{"w":[.5,0.0],"b":0.0,"norm":.5,"margin":2.0},
            "pseudo_labeled_svm":{"w":[.5,.5],"b":0.0,"norm":math.sqrt(.5),"margin":math.sqrt(2)},
            "all_point_min_distances":{"vertical":.25,"diagonal":math.sqrt(2)},
            "convex_hull_certificate":{"positive_point":[1,1],"negative_point":[-1,-1],
                "positive_combination":{"u3":frac(F(8,11)),"u4":frac(F(3,11))},
                "negative_combination":{"u2":frac(F(8,11)),"u1":frac(F(3,11))},
                "hull_distance":2*math.sqrt(2)},
            "interpretation":"The initial x=0 predictions are used as pseudo-labels for the four unlabeled inputs. Both separators assign the same sides; including these points changes the maximum-margin geometry."}

def topic_example(theta=(F(3,4),F(1,4)),
                  beta=((F(3,5),F(1,10),F(3,10)),(F(1,10),F(7,10),F(1,5))),
                  words=(0,1,0)):
    theta=tuple(map(F,theta)); beta=tuple(tuple(map(F,b)) for b in beta)
    word_probs=[sum(theta[k]*beta[k][w] for k in range(2)) for w in range(3)]
    paths=[]
    for z in product(range(2),repeat=len(words)):
        factors=[theta[k]*beta[k][w] for k,w in zip(z,words)]
        value=math.prod(factors)
        paths.append({"topics":["G" if k==0 else "D" for k in z],
                      "factors":[frac(v) for v in factors],"joint":frac(value)})
    likelihood=sum(F(row["joint"]["fraction"]) for row in paths)
    for row in paths:
        row["posterior"]=frac(F(row["joint"]["fraction"])/likelihood)
    post=[[theta[k]*beta[k][w]/word_probs[w] for k in range(2)] for w in words]
    expected=[sum(p[k] for p in post) for k in range(2)]
    return {"theta":[frac(t) for t in theta],"vocabulary":["gene","data","other"],
            "beta":[[frac(x) for x in row] for row in beta],
            "observed_words":[["gene","data","other"][w] for w in words],
            "word_probabilities":[frac(p) for p in word_probs],
            "paths":paths,"likelihood":frac(likelihood),
            "product_of_word_marginals":frac(math.prod(word_probs[w] for w in words)),
            "token_posteriors":[[frac(p) for p in row] for row in post],
            "expected_topic_counts":[frac(p) for p in expected],
            "condition":"theta and beta are fixed and known in this teaching example"}

def rbm_missing_example(W=((1,1,-1,-1),(-1,-1,1,1)),b=(0,0),c=(0,0,0,0)):
    visible=list(product((0,1),repeat=4)); hidden=list(product((0,1),repeat=2))
    rows=[]; marginal=[]
    for x in visible:
        subtotal=0
        for h in hidden:
            score=sum(cj*xj for cj,xj in zip(c,x))+sum(bi*hi for bi,hi in zip(b,h))
            score+=sum(W[i][j]*h[i]*x[j] for i in range(2) for j in range(4))
            weight=math.exp(score); subtotal+=weight
            rows.append({"x":list(x),"h":list(h),"score":score,"weight":weight})
        marginal.append({"x":list(x),"F":subtotal})
    Z=math.fsum(r["weight"] for r in rows)
    for r in rows:r["joint_probability"]=r["weight"]/Z
    for r in marginal:r["visible_probability"]=r["F"]/Z
    known_x1=[r for r in marginal if r["x"][0]==1]
    total=math.fsum(r["F"] for r in known_x1)
    group=[]
    for x2 in (0,1):
        xs=[r for r in known_x1 if r["x"][1]==x2]
        mass=math.fsum(r["F"] for r in xs)
        group.append({"x2":x2,"visible_rows":xs,"unnormalized_mass":mass,
                      "conditional_probability":mass/total})
    f1000=next(r["F"] for r in marginal if r["x"]==[1,0,0,0])
    f1100=next(r["F"] for r in marginal if r["x"]==[1,1,0,0])
    high=next(r for r in rows if r["x"]==[1,1,0,0] and r["h"]==[1,0])
    low=next(r for r in rows if r["x"]==[1,1,0,0] and r["h"]==[0,1])
    return {"W":[list(r) for r in W],"b":list(b),"c":list(c),"states":rows,
            "visible_marginals":marginal,"Z":Z,"partial_input_groups":group,
            "partial_total_mass":total,"p_x1_one":total/Z,
            "p_x2_one_given_x1_one":group[1]["conditional_probability"],
            "p_x3_one_given_x1_one":math.fsum(r["F"] for r in known_x1 if r["x"][2]==1)/total,
            "p_x2_one_given_x1_one_x3_zero_x4_zero":f1100/(f1000+f1100),
            "fall_high":high,"fall_low":low,"fall_joint_probability_ratio":high["weight"]/low["weight"]}

def calculate():
    return {"provenance":"Explicit teaching examples added to the fall 2015 course; original numerical core preserved.",
            "F01_boundary":boundary_example(),"F02_topics":topic_example(),"F03_missing_rbm":rbm_missing_example()}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="fall2015-additional-results.json")
    args=p.parse_args();path=__import__("pathlib").Path(args.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(calculate(),ensure_ascii=False,indent=2),encoding="utf-8")
    print(path)
