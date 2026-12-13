"""Small calculations accompanying the full 2017 semi-supervised lecture."""
from itertools import product
from collections import deque
from pathlib import Path
import json
import numpy as np

def tsvm_line():
    x=np.array([-4.,-3.,-2.,2.,3.,4.])
    rows=[]
    for mid in product([-1,1], repeat=4):
        y=np.array([-1,*mid,1])
        neg=x[y==-1];pos=x[y==1]
        feasible=neg.max()<pos.min()
        row={"unlabeled_labels":list(mid),"hard_margin_feasible":bool(feasible)}
        if feasible:
            gap=float(pos.min()-neg.max());boundary=float((pos.min()+neg.max())/2)
            w=2/gap;b=-w*boundary
            row.update(boundary=boundary,gap=gap,geometric_margin=gap/2,w=w,b=b,
                       objective=.5*w*w,functional_margins=(y*(w*x+b)).tolist())
        rows.append(row)
    good=sorted((r for r in rows if r["hard_margin_feasible"]),key=lambda r:r["boundary"])
    best=min(good,key=lambda r:r["objective"])
    return {"x":x.tolist(),"labeled_indices":[0,5],"unlabeled_indices":[1,2,3,4],
            "all_assignments":rows,"feasible":good,"best":best,
            "assumptions":"One-dimensional linear hard-margin classifier, labels of -4/+4 fixed, no positive-count constraint for enumeration."}

def tsvm_swap():
    scores=np.array([-.2,.4]);before=np.array([1,-1]);after=-before
    cp=.3;cn=.1
    def term(y):
        slack=np.maximum(0,1-y*scores)
        cost=np.where(y==1,cp,cn)
        return {"labels":y.tolist(),"slacks":slack.tolist(),"class_costs":cost.tolist(),
                "weighted_slack":float(cost@slack)}
    a,b=term(before),term(after)
    return {"scores":scores.tolist(),"C_plus":cp,"C_minus":cn,"before":a,"after":b,
            "slack_sum":sum(a["slacks"]),"decrease":a["weighted_slack"]-b["weighted_slack"],
            "positive_count_before":int(sum(before==1)),"positive_count_after":int(sum(after==1)),
            "meaning":"w and b remain fixed during this comparison; all other loss terms stay fixed. Retraining the convex subproblem can further improve its optimum."}

def embedding_pairs():
    h=np.array([.2,.8]);weight=2.;eta=.1;m=1.
    e=weight*(h[0]-h[1])**2
    g=2*weight*np.array([h[0]-h[1],h[1]-h[0]])
    nxt=h-eta*g
    sq=(h[0]-h[1])**2;rep=m-sq
    rg=-2*np.array([h[0]-h[1],h[1]-h[0]])
    rn=h-eta*rg
    return {"initial":h.tolist(),"learning_rate":eta,
      "positive_pair":{"weight":weight,"energy":float(e),"gradient":g.tolist(),
       "next":nxt.tolist(),"next_energy":float(weight*(nxt[0]-nxt[1])**2)},
      "negative_pair":{"squared_margin":m,"squared_distance":float(sq),"loss":float(rep),
       "gradient":rg.tolist(),"next":rn.tolist(),
       "next_squared_distance":float((rn[0]-rn[1])**2),"next_loss":float(max(0,m-(rn[0]-rn[1])**2))},
      "meaning":"Direct updates of two scalar representations for one term, with coefficient 1; a network applies the same representation gradients through its Jacobian."}

def document_paths():
    docs={"d1":["asteroid","bright"],"d5":["bright","comet"],"d6":["comet","year"],
          "d7":["year","zodiac"],"d3":["zodiac"],"d4":["airport","bike"],
          "d8":["bike","camp"],"d9":["camp","yellowstone"],"d2":["yellowstone","zion"]}
    keys=list(docs);edges=[];adj={k:[] for k in keys}
    for i,a in enumerate(keys):
        for b in keys[i+1:]:
            shared=sorted(set(docs[a])&set(docs[b]))
            if shared:
                edges.append({"a":a,"b":b,"shared_words":shared});adj[a].append(b);adj[b].append(a)
    def path(start,end):
        q=deque([[start]]);seen={start}
        while q:
            p=q.popleft()
            if p[-1]==end:return p
            for v in adj[p[-1]]:
                if v not in seen:seen.add(v);q.append(p+[v])
    return {"documents":docs,"edge_rule":"An undirected edge iff at least one displayed word is shared.",
            "edges":edges,"astronomy_path":path("d1","d3"),"travel_path":path("d2","d4"),
            "labeled_documents":["d1","d2"],"unlabeled_count":7,
            "direct_shared_words_d1_d3":[],"direct_shared_words_d2_d4":[]}

def results():
    return {"tsvm_line":tsvm_line(),"tsvm_swap":tsvm_swap(),
            "embedding_pairs":embedding_pairs(),"document_paths":document_paths()}

if __name__=="__main__":
    out=Path(__file__).with_name("results.json")
    out.write_text(json.dumps(results(),ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(out),"groups":4,"feasible_tsvm":len(results()["tsvm_line"]["feasible"]),
                      "best":results()["tsvm_line"]["best"],
                      "swap":results()["tsvm_swap"],"embedding":results()["embedding_pairs"]},ensure_ascii=False))
