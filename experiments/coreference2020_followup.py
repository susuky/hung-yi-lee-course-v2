from pathlib import Path
import sys,json,numpy as np
sys.path.insert(0,str(Path.cwd()/"experiments"))
import coreference2020 as lab
OUT=Path("experiments/output/coreference-2020")
corpus=json.loads((OUT/"corpus.json").read_text(encoding="utf-8"))
saved=np.load(OUT/"test-forward-arrays.npz")
followup={}
for label,keep,width in [("K8",8,3),("K10",10,3),("K11",11,3),("width2",18,2)]:
 rows=[];first_spans=None
 for i,doc in enumerate(corpus["documents"]["test"]):
  prefix="final_"+str(i).zfill(4);spans=saved[prefix+"_spans"]
  selected=np.flatnonzero(spans[:,1]-spans[:,0]+1<=width)
  chosen_spans=spans[selected]
  mention=saved[prefix+"_mention"][selected]
  pair=saved[prefix+"_pair"][np.ix_(selected,selected)]
  row=lab.predict_record(doc,chosen_spans,mention,pair,keep,label)
  rows.append(row)
  if i==0:first_spans=chosen_spans
 metrics=lab.summarize_records(rows);r=rows[0];doc=corpus["documents"]["test"][0]
 spans=first_spans[r["kept_indices"]];edges=[]
 for i,j in enumerate(r["antecedents"]):
  a,b=map(int,spans[i]);edge={"span":[a,b],"text":" ".join(doc["tokens"][a:b+1]),"antecedent":None}
  if j>=0:
   c,d=map(int,spans[j]);edge["antecedent"]={"span":[c,d],"text":" ".join(doc["tokens"][c:d+1])}
  edges.append(edge)
 followup[label]={"keep":keep,"maximum_width":width,"metrics":metrics,"first_document":r,"first_edges":edges}
 print(label,json.dumps({"recall":metrics["candidate_mention_recall"],"f1":metrics["conll_f1"],"exact":metrics["exact_documents"],"first_edges":edges},ensure_ascii=False),flush=True)
(OUT/"followup-candidate-budgets.json").write_text(json.dumps(followup,ensure_ascii=False,indent=2),encoding="utf-8")
