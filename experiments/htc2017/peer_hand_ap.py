from pathlib import Path
import sys, json, math
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from scorer_walkthrough import load_original, load_hand, hand_lines, hand_score, hand_ap
m=load_original("judger_hand")
rec=np.array([1/3,1/3,2/3,2/3,1.])
prec=np.array([1.,.5,2/3,.5,.6])
suffix=np.maximum.accumulate(prec[::-1])[::-1]
group_max=np.array([prec[rec==r].max() for r in rec])
delta=np.diff(np.r_[0.,rec])
exact=float(m._voc_ap(rec,prec))
assert math.isclose(exact,34/45,abs_tol=1e-12)
assert np.allclose(suffix,[1,2/3,2/3,.6,.6])
assert np.allclose(group_max,[1,1,2/3,2/3,.6])
assert np.allclose(delta,[1/3,0,1/3,0,1/3])
gt={"toy":[[0,0,9,9],[20,0,29,9],[40,0,49,9]]}
pred=[["toy",.9,0,0,9,9],["toy",.8,0,30,9,39],
      ["toy",.7,20,0,29,9],["toy",.6,20,30,29,39],["toy",.5,40,0,49,9]]
via_matching=hand_ap(gt,pred)
assert math.isclose(via_matching,exact,abs_tol=1e-12)
rec2=np.array([1/3,1/3,2/3,1.])
prec2=np.array([1.,.5,2/3,3/4])
suffix2=np.maximum.accumulate(prec2[::-1])[::-1]
ap2=float(m._voc_ap(rec2,prec2))
assert math.isclose(ap2,5/6,abs_tol=1e-12)
assert np.allclose(suffix2,[1,.75,.75,.75])
hand=load_hand(); perfect=hand_lines(hand)
cases={"perfect":perfect,
 "swapped":[[*r[:5],1-r[5],r[6]] for r in perfect],
 "book_only":[r for r in perfect if "/book/" in r[0]],
 "low_fp":perfect+[[n,0,0,1,1,c,.1] for n in hand._files for c in [0,1]],
 "high_fp":perfect+[[n,0,0,1,1,c,.9] for n in hand._files for c in [0,1]]}
observed={k:hand_score(v) for k,v in cases.items()}
expected={"perfect":1.,"swapped":0.,"book_only":.5,"low_fp":1.,"high_fp":.4125}
for k,v in observed.items():
 assert v["error"] is None and math.isclose(v["score"],expected[k],abs_tol=1e-12),(k,v)
boundaries={str(x):hand_ap({"one":[[0,0,9,9]]},[["one",.9,0,0,x,9]]) for x in [4,5]}
assert boundaries=={"4":0.,"5":1.}
out={"original_scorer":"judger_hand 0.3.0","five_predictions":{
 "recall":rec.tolist(),"precision":prec.tolist(),"same_recall_max":group_max.tolist(),
 "reverse_row_max":suffix.tolist(),"recall_increments":delta.tolist(),
 "ap_from_pr":exact,"ap_from_original_matching":via_matching,
 "rounded_slide_precision_average":(1+.67+.6)/3},
 "later_precision_recovery":{"tp":[1,0,1,1],"recall":rec2.tolist(),
 "precision":prec2.tolist(),"reverse_row_max":suffix2.tolist(),"ap":ap2},
 "sample_cases":observed,"inclusive_boundary_ap":boundaries,
 "sample_images":len(hand._files),"sample_gt":len(perfect)}
path=ROOT/"outputs/peer-hand-ap.json"
path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(out,ensure_ascii=False))
