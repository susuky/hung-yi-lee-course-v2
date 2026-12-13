from pathlib import Path
import math,json
from fractions import Fraction
out={}
pclass=[.6,.4];within=[[.25,.75],[.5,.5]]
flat=[pclass[c]*p for c,ps in enumerate(within) for p in ps]
out["class_output"]={"classes":["animal","action"],"class_probabilities":pclass,"words":["cat","dog","run","sleep"],"within_class":within,"word_probabilities":flat,"total":sum(flat),"dog_nll_by_heads":-math.log(.6)-math.log(.75),"dog_nll_direct":-math.log(.45),"rare_uniform_total":.2,"rare_word_count":4,"rare_each_probability":.2/4}
e1={"B-arr":math.log(.55),"I-arr":math.log(.45)}
e2={"B-arr":math.log(.6),"I-arr":math.log(.4)}
valid=[["B-arr","B-arr"],["B-arr","I-arr"]]
paths=[]
for a,b in valid:
 transition=math.log(3) if b=="I-arr" else 0.
 score=e1[a]+e2[b]+transition
 paths.append({"tags":[a,b],"emission_score":e1[a]+e2[b],"transition_score":transition,"score":score,"unnormalized_weight":math.exp(score)})
z=sum(p["unnormalized_weight"] for p in paths)
for p in paths:p["sequence_probability"]=p["unnormalized_weight"]/z
out["slot_sequence"]={"words":["New","York"],"local_argmax":["B-arr","B-arr"],"start_rule":"first tag must be B-arr","paths":paths,"partition":z,"sequence_argmax":max(paths,key=lambda p:p["score"])["tags"],"gold_nll":-math.log(paths[1]["sequence_probability"])}
q=[.9,.8,.7,.95,.6,.75,.8]
out["joint_eos"]={"input":["find","recent","comedies","by","james","cameron","<EOS>"],"targets":["O","B-date","B-genre","O","B-dir","I-dir","movies_find_movie"],"gold_probabilities":q,"position_nll":[-math.log(p) for p in q],"slot_nll":-sum(math.log(p) for p in q[:-1]),"terminal_nll":-math.log(q[-1]),"total_nll":-sum(math.log(p) for p in q),"sequence_probability":math.prod(q)}
q=[.6,.7,.8]
out["teacher_forcing"]={"target":["je","viens","<EOS>"],"gold_prefixes":[[],["je"],["je","viens"]],"gold_token_probabilities":q,"sequence_probability":math.prod(q),"nll":-sum(map(math.log,q)),"mean_token_nll":-sum(map(math.log,q))/len(q),"token_perplexity":math.prod(q)**(-1/len(q))}
first={"A":Fraction(3,5),"B":Fraction(2,5)}
after={"A":{"<EOS>":Fraction(1,2),"C":Fraction(1,2)},"B":{"<EOS>":Fraction(9,10),"C":Fraction(1,10)}}
beam_paths=[]
for a,pa in first.items():
 for b,pb in after[a].items():
  seq=[a,b] if b=="<EOS>" else [a,b,"<EOS>"]
  beam_paths.append({"tokens":seq,"probability":float(pa*pb),"exact_probability":str(pa*pb)})
out["beam"]={"rule":"C is followed by EOS with probability 1; greedy tie after A chooses EOS","paths":beam_paths,"greedy":["A","<EOS>"],"greedy_probability":.3,"beam2_best":["B","<EOS>"],"beam2_probability":.36}
plain=["a","b","c","<EOS>","alpha","beta","gamma"]
reverse=["c","b","a","<EOS>","alpha","beta","gamma"]
aligned=[("a","alpha"),("b","beta"),("c","gamma")]
gap=lambda xs:[xs.index(y)-xs.index(x) for x,y in aligned]
out["reversal"]={"counting":"position differences including boundary EOS; this is a constructed aligned example","plain_order":plain,"reversed_order":reverse,"plain_gaps":gap(plain),"reversed_gaps":gap(reverse),"plain_average":sum(gap(plain))/3,"reversed_average":sum(gap(reverse))/3,"plain_min":min(gap(plain)),"reversed_min":min(gap(reverse))}
out["reported_result_arithmetic"]={"multijoint_frame_absolute_pp":14.4-13.4,"multijoint_frame_relative_reduction":(14.4-13.4)/14.4,"mikolov2011_training_ratio":154/9.1,"mikolov2011_test_ratio":212/5.6,"conversational_human_counts":{"neural":97,"cleverbot":60,"tie":20,"disagreement":23},"conversational_human_total":97+60+20+23}
out["provenance"]="Author-written arithmetic examples; no original-paper model training reproduced."
p=Path("experiments/output/fall2017-rnn-readings");p.mkdir(parents=True,exist_ok=True);(p/"summary.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(out,ensure_ascii=False,indent=2))
