"""Segmental CRF classroom examples; input spans use [b,e) in Python.
Displayed triples are 1-based inclusive (b+1,e,label).
O = person name, X = other; a single BOS starts every path.
"""
from pathlib import Path
import argparse, json, math, time
import numpy as np

LABELS=("O","X")
DEFAULT={
 "text":"李宏毅先生","weights":[3.,1.,3.],"max_length":3,
 "lexicon":["這位","是","先生","李","宏","毅","先","生"],
 "surnames":["李","陳","王","林","張","黃","楊"],
 "titles":["先生","老師","小姐","醫師","教授","同學"],
 "gradient_eta":0.1,"crf_l2":0.05,"perceptron_passes":12,
 "length_weights":[0.,1.,5.],"length_mean":3.,"length_strength":0.4
}
def plain(x):
 if isinstance(x,np.ndarray): return x.tolist()
 if isinstance(x,(np.floating,np.integer)): return x.item()
 if isinstance(x,dict): return {str(k):plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)): return [plain(v) for v in x]
 return x
def lse(a):
 a=np.asarray(a,dtype=float); m=float(a.max())
 return m+float(np.log(np.exp(a-m).sum())) if np.isfinite(m) else m
def params(cfg=None):
 c={**DEFAULT,**(cfg or {})}
 c["weights"]=np.asarray(c["weights"],float)
 for k in ("lexicon","surnames","titles"): c[k]=set(c[k])
 return c
def feature(x,b,e,label,previous,c,previous_length=None,length_guard=False):
 token=x[b:e]
 return np.array([
  float(label=="O" and e-b==3 and token[0] in c["surnames"]),
  float(label=="X" and token in c["lexicon"]),
  float(previous=="O" and token in c["titles"] and (not length_guard or previous_length==3))
 ])
def triples(path): return [[b+1,e,y] for b,e,y in path]
def features(x,path,c,length_guard=False):
 v=np.zeros(3); previous="BOS"; oldlen=0; parts=[]
 for b,e,y in path:
  f=feature(x,b,e,y,previous,c,oldlen,length_guard);v+=f
  parts.append({"segment":[b+1,e,y],"text":x[b:e],"previous":previous,"previous_length":oldlen,"feature":f})
  previous=y;oldlen=e-b
 return v,parts
def paths(n,D):
 def rec(b):
  if b==n: yield ();return
  for d in range(min(D,n-b),0,-1):
   for y in LABELS:
    for tail in rec(b+d): yield ((b,b+d,y),)+tail
 return list(rec(0))
def all_candidates(x,c,w=None,length_guard=False):
 w=c["weights"] if w is None else np.asarray(w,float)
 ps=paths(len(x),c["max_length"]); F=np.array([features(x,p,c,length_guard)[0] for p in ps]);scores=F@w
 p=np.exp(scores-lse(scores))
 return ps,F,scores,p
def decoded(x,w,c,extra=None,length_guard=False,augment_length=False):
 """When length_guard=True, augment_length=True retains necessary history."""
 w=np.asarray(w,float); n=len(x); D=c["max_length"]
 state=[{} for _ in range(n+1)];state[0][("BOS",0)]=(0.,(),np.zeros(3))
 records=[]
 for e in range(1,n+1):
  for d in range(min(D,e),0,-1):
   b=e-d
   for label in LABELS:
    for (prev,oldlen),(oldscore,oldpath,oldF) in state[b].items():
     oldlen=oldpath[-1][1]-oldpath[-1][0] if oldpath else 0
     f=feature(x,b,e,label,prev,c,oldlen,length_guard)
     add=float(w@f)+(0. if extra is None else float(extra(b,e,label)))
     score=oldscore+add; key=(label,d if augment_length else 0)
     row={"end":e,"start":b+1,"length":d,"label":label,"previous":prev,"previous_length":oldlen,
          "previous_score":oldscore,"feature":f,"increment":add,"score":score,
          "prefix":triples(oldpath+((b,e,label),))}
     records.append(row)
     if key not in state[e] or score>=state[e][key][0]:
      state[e][key]=(score,oldpath+((b,e,label),),oldF+f)
 best_key=max(state[n],key=lambda k:(state[n][k][0],k[0]=="X"))
 score,path,F=state[n][best_key]
 summary=[]
 for e in range(1,n+1):
  for (label,lastlen),(s,p,f) in state[e].items():
   summary.append({"end":e,"label":label,"last_length":lastlen if augment_length else (p[-1][1]-p[-1][0]),
                   "score":s,"path":triples(p),"feature":f})
 return {"score":score,"path":triples(path),"feature":F,"states":summary,"transitions":records}
def gold_for_text(x):
 if x=="李宏毅先生": return ((0,3,"O"),(3,5,"X"))
 if x=="這位是李宏毅先生":return ((0,2,"X"),(2,3,"X"),(3,6,"O"),(6,8,"X"))
 raise ValueError("Supply an explicit gold path for a new text.")
def char_labels(path,n):
 out=[""]*n
 for b,e,y in path: out[b:e]=[y]*(e-b)
 return out
def untriples(p):return tuple((b-1,e,y) for b,e,y in p)
def forward_backward(x,w,c):
 n=len(x);D=c["max_length"];w=np.asarray(w,float)
 alpha=np.full((n+1,2),-np.inf);rows=[]
 for e in range(1,n+1):
  for yi,y in enumerate(LABELS):
   terms=[]
   for d in range(1,min(D,e)+1):
    b=e-d
    prior=[("BOS",0.)] if b==0 else [(p,float(alpha[b,pi])) for pi,p in enumerate(LABELS)]
    for p,a in prior:
     f=feature(x,b,e,y,p,c);score=float(w@f)
     terms.append(a+score);rows.append({"start":b+1,"end":e,"label":y,"previous":p,"local_score":score,"log_alpha_previous":a,"log_forward_term":a+score,"feature":f})
   alpha[e,yi]=lse(terms)
 logZ=lse(alpha[n]); beta=np.full((n+1,2),-np.inf);beta[n]=0.
 for b in range(n-1,0,-1):
  for pi,p in enumerate(LABELS):
   beta[b,pi]=lse([float(w@feature(x,b,b+d,y,p,c))+beta[b+d,yi]
                         for d in range(1,min(D,n-b)+1) for yi,y in enumerate(LABELS)])
 expected=np.zeros(3);position=np.zeros((n,2))
 for row in rows:
  e=row["end"];b=row["start"]-1; yi=LABELS.index(row["label"])
  q=math.exp(row["log_forward_term"]+beta[e,yi]-logZ)
  row.update(log_beta_after=float(beta[e,yi]),probability=q)
  expected+=q*row["feature"];position[b:e,yi]+=q
 return {"logZ":logZ,"Z":math.exp(logZ),"log_alpha":alpha[1:],"log_beta":beta[1:],
         "transitions":rows,"expected_features":expected,"position_label_marginals":position,
         "expected_segment_count":sum(r["probability"] for r in rows)}
def crf_loss(x,gold,w,c,l2=0.):
 ps,F,s,p=all_candidates(x,c,w);gf=features(x,gold,c)[0]
 mean=p@F;center=F-mean
 return {"loss":lse(s)-float(np.asarray(w)@gf)+.5*l2*float(np.asarray(w)@w),
 "data_loss":lse(s)-float(np.asarray(w)@gf),"gold_features":gf,"expected_features":mean,
 "gradient":mean-gf+l2*np.asarray(w),"hessian":center.T@(p[:,None]*center)+l2*np.eye(3),
 "gold_probability":math.exp(float(np.asarray(w)@gf)-lse(s))}
def perceptron_run(examples,c,passes):
 w=np.zeros(3);trace=[];ep=[]
 for epoch in range(passes):
  mistakes=0
  for i,(x,gold) in enumerate(examples):
   before=w.copy(); pred=decoded(x,w,c); gf=features(x,gold,c)[0]
   update=not(pred["path"]==triples(gold))
   delta=gf-pred["feature"] if update else np.zeros(3);w+=delta
   mistakes+=int(update)
   trace.append({"epoch":epoch+1,"example":i,"text":x,"gold":triples(gold),"prediction":pred["path"],
                 "weights_before":before,"gold_features":gf,"predicted_features":pred["feature"],"delta":delta,"weights_after":w.copy(),"mistake":update})
  ep.append({"epoch":epoch+1,"mistakes":mistakes,"weights":w.copy()})
  if mistakes==0:break
 return {"examples":[{"text":x,"gold":triples(g)} for x,g in examples],"trace":trace,"epochs":ep,"final_weights":w}
def speech_example(duration_strength=.5):
 E=np.array([[2,0,0],[2,0,0],[2,0,0],[.8,1,0],[0,2,0],[0,.8,1],[0,0,2],[0,0,2]],float)
 labels=["TSI","I","N"];mu=np.array([4.,2.,2.]);n=8;D=4
 states=[{} for _ in range(n+1)];states[0][-1]=(0.,[]);rows=[]
 for e in range(1,n+1):
  for k in range(3):
   for d in range(1,min(D,e)+1):
    b=e-d;unary=float(E[b:e,k].sum());duration=-duration_strength*(d-mu[k])**2
    for prev,(old,p) in states[b].items():
     if prev==k:continue
     s=old+unary+duration
     rows.append({"start":b+1,"end":e,"label":labels[k],"previous":None if prev<0 else labels[prev],"emission_sum":unary,"duration_score":duration,"score":s})
     if k not in states[e] or s>states[e][k][0]:states[e][k]=(s,p+[[b+1,e,labels[k]]])
 best=max(states[n],key=lambda k:states[n][k][0])
 return {"origin":"明列自訂八個影格分數，對照原課兩種切分示意","emissions":E,"labels":labels,"preferred_lengths":mu,"duration_strength":duration_strength,
         "framewise_labels":[labels[i] for i in E.argmax(1)],"framewise_score":float(E.max(1).sum()),
         "segmental_score":states[n][best][0],"segmental_path":states[n][best][1],"transitions":rows}
def evaluate(cfg=None):
 c=params(cfg);w=c["weights"];x=c["text"];gold=gold_for_text(x)
 original="這位是李宏毅先生";good=gold_for_text(original);bad=((0,1,"O"),(1,3,"X"),(3,5,"X"),(5,7,"O"),(7,8,"X"))
 course=[]
 for label,p in [("original_gold",good),("original_bad",bad)]:
  f,parts=features(original,p,c);course.append({"name":label,"text":original,"path":triples(p),"parts":parts,"features":f,"score":float(w@f)})
 branch=[]
 for label,p in [("name_and_title_O",((0,3,"O"),(3,5,"O"))),("name_and_title_X",((0,3,"O"),(3,5,"X"))),("name_then_two_O",((0,3,"O"),(3,4,"O"),(4,5,"O")))]:
  f,parts=features("李宏毅先生",p,c);branch.append({"name":label,"path":triples(p),"parts":parts,"features":f,"score":float(w@f)})
 counts=[{"length":0,"segmentations":1,"labeled_paths":1}]
 for n in range(1,9):
  counts.append({"length":n,"segmentations":sum(counts[n-d]["segmentations"] for d in range(1,min(c["max_length"],n)+1)),
                 "labeled_paths":2*sum(counts[n-d]["labeled_paths"] for d in range(1,min(c["max_length"],n)+1))})
 ps,F,s,p=all_candidates(x,c);dec=decoded(x,w,c);fb=forward_backward(x,w,c)
 candidates=[{"index":i,"path":triples(pp),"features":ff,"score":float(ss),"probability":float(pr)} for i,(pp,ff,ss,pr) in enumerate(zip(ps,F,s,p))]
 prefix=[]
 for name,path in [("O_long",((0,3,"O"),)),("XXO",((0,1,"X"),(1,2,"X"),(2,3,"O"))),("XXX",((0,1,"X"),(1,2,"X"),(2,3,"X")))]:
  f,_=features("李宏毅先生",path,c);ff,_=features("李宏毅先生",path+((3,5,"O"),),c)
  prefix.append({"name":name,"prefix":triples(path),"prefix_score":float(w@f),"with_title_O":float(w@ff)})
 lw=np.array(c["length_weights"]);lp,lF,ls,lprob=all_candidates("李宏毅先生",c,lw,True)
 length={"weights":lw,"rule":"E3 requires the previous O segment to have length 3","enumerated_max":float(ls.max()),
         "enumerated_max_paths":[triples(pp) for pp,ss in zip(lp,ls) if ss==ls.max()],
         "insufficient_state":decoded("李宏毅先生",lw,c,length_guard=True,augment_length=False),
         "augmented_state":decoded("李宏毅先生",lw,c,length_guard=True,augment_length=True)}
 before=crf_loss(x,gold,w,c,c["crf_l2"]);new=w-c["gradient_eta"]*before["gradient"];after=crf_loss(x,gold,new,c,c["crf_l2"])
 fd=[];h=1e-5
 for j in range(3):
  d=np.eye(3)[j]*h
  fd.append((crf_loss(x,gold,w+d,c,c["crf_l2"])["loss"]-crf_loss(x,gold,w-d,c,c["crf_l2"])["loss"])/(2*h))
 crf={"gold":triples(gold),"l2":c["crf_l2"],"eta":c["gradient_eta"],"before":before,"finite_difference":fd,"weights_after":new,"after":after}
 pg=perceptron_run([("李宏毅先生",gold_for_text("李宏毅先生")),("這位是李宏毅先生",good)],c,c["perceptron_passes"])
 gl=char_labels(gold,len(x))
 def loss(b,e,y):return sum(z!=y for z in gl[b:e])
 la=decoded(x,w,c,extra=loss);yp=untriples(la["path"]);cost=sum(a!=b for a,b in zip(gl,char_labels(yp,len(x))))
 gf=features(x,gold,c)[0];hinge=max(0.,la["score"]-float(w@gf));grad=la["feature"]-gf if hinge>0 else np.zeros(3)
 hw=w-c["gradient_eta"]*grad;ha=decoded(x,hw,c,extra=loss)
 hinge_group={"gold_character_labels":gl,"loss_augmented_decode":la,"cost":cost,"hinge":hinge,"gradient":grad,"weights_after":hw,
              "hinge_after":max(0.,ha["score"]-float(hw@gf)),
              "enumerated_augmented_scores":[float(ss)+sum(a!=b for a,b in zip(gl,char_labels(pp,len(x)))) for pp,ss in zip(ps,s)]}
 ds=np.arange(1,7);lengths=-c["length_strength"]*(ds-c["length_mean"])**2;lp2=np.exp(lengths-lse(lengths))
 def chars(t):return set(t)
 query="李宏毅";dictionary=["李宏毅","李明","陳宏毅"];sims=[len(chars(query)&chars(t))/len(chars(query)|chars(t)) for t in dictionary]
 paper={"origin":"自訂長度與字典相似度小例，對照Sarawagi2004 p3/p5","lengths":ds,"length_scores":lengths,"length_probabilities":lp2,
        "mean_length":float(lp2@ds),"query":query,"dictionary":dictionary,"jaccard":sims,"max_similarity":max(sims),"argmax_entry":dictionary[int(np.argmax(sims))]}
 return plain({"config":{k:sorted(v) if isinstance(v,set) else v for k,v in c.items()},
 "course_features":course,"branch_scores":branch,"path_counts":counts,
 "enumeration":{"text":x,"count":len(ps),"candidates":candidates,"logZ":lse(s),"maximum":float(s.max()),"maximizers":[triples(pp) for pp,ss in zip(ps,s) if ss==s.max()]},
 "viterbi":dec,"pruning":prefix,"length_history":length,"forward_backward":fb,"crf_update":crf,"perceptron":pg,"loss_augmented":hinge_group,
 "paper_features":paper,"speech_example":speech_example()})
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--config");ap.add_argument("--out",default="results.json");a=ap.parse_args()
 cfg=json.loads(Path(a.config).read_text(encoding="utf-8")) if a.config else None
 r=evaluate(cfg);Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 print(json.dumps({"out":a.out,"groups":len(r)-1,"candidates":r["enumeration"]["count"],"dp_transitions":len(r["viterbi"]["transitions"]),"best":r["viterbi"]["path"],"score":r["viterbi"]["score"]},ensure_ascii=False))
if __name__=="__main__": main()
