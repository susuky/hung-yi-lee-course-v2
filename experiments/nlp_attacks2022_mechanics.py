"""可重算的文字替換機制、逐句結果與分母。"""
from pathlib import Path
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "sources/notes/nlp-attacks2022-sentence-audit-20261112.json"

def dump(path, value):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def edit_distance(a="kitten", b="sitting"):
    d=np.zeros((len(a)+1,len(b)+1),dtype=int)
    d[:,0]=np.arange(len(a)+1); d[0,:]=np.arange(len(b)+1)
    for i in range(1,len(a)+1):
        for j in range(1,len(b)+1):
            d[i,j]=min(d[i-1,j]+1,d[i,j-1]+1,d[i-1,j-1]+(a[i-1]!=b[j-1]))
    i,j=len(a),len(b); path=[(i,j)]; operations=[]
    while i or j:
        if i and j and d[i,j]==d[i-1,j-1]+(a[i-1]!=b[j-1]):
            operations.append(dict(operation="match" if a[i-1]==b[j-1] else "replace",
                                   source=a[i-1],target=b[j-1],source_index=i-1,target_index=j-1))
            i-=1;j-=1
        elif i and d[i,j]==d[i-1,j]+1:
            operations.append(dict(operation="delete",source=a[i-1],target="",source_index=i-1,target_index=j))
            i-=1
        else:
            operations.append(dict(operation="insert",source="",target=b[j-1],source_index=i,target_index=j-1))
            j-=1
        path.append((i,j))
    return dict(source=a,target=b,distance=int(d[-1,-1]),matrix=d.tolist(),
                trace=list(reversed(path)),operations=list(reversed(operations)))

def gradient_vectors():
    e0=np.array([1.,1.]); candidates=np.array([[2.,0.],[0.,2.], [1.,1.]])
    g=np.array([2.,-1.]); deltas=candidates-e0
    batch=np.array([[2.,-1.],[-1.,1.]])
    scores=deltas@g; mean=batch.mean(axis=0); targeted=deltas@mean
    return dict(original=e0.tolist(),names=["A","B","原字"],candidates=candidates.tolist(),
                gradient=g.tolist(),deltas=deltas.tolist(),candidate_minus_original=scores.tolist(),
                reversed_sign=(-scores).tolist(),untargeted_choice=int(scores.argmax()),
                batch_gradients=batch.tolist(),mean_gradient=mean.tolist(),
                targeted_scores=targeted.tolist(),targeted_choice=int(targeted.argmin()))

def weighted_example():
    words=["I","highly","recommend","it"]
    saliency=np.array([.01,.05,.48,.02])
    best_drop=np.array([.01,.49,.47,.02])
    weights=np.exp(saliency-saliency.max());weights/=weights.sum()
    scores=weights*best_drop
    return dict(words=words,saliency=saliency.tolist(),best_drop=best_drop.tolist(),
                softmax_weights=weights.tolist(),weighted_scores=scores.tolist(),
                saliency_order=np.argsort(-saliency,kind="stable").tolist(),
                weighted_order=np.argsort(-scores,kind="stable").tolist())

def genetic_example(fitness=(.01,.49,.28,.02)):
    f=np.asarray(fitness,dtype=float)
    p=f/f.sum()
    return dict(fitness=f.tolist(),total=float(f.sum()),probabilities=p.tolist(),
                percentages=(100*p).tolist())

def counterfit_example(angles=(60,90,180), delta=1., gamma=0., old_distance=.1, new_distance=.4):
    rows=[]
    for degrees in angles:
        distance=1-math.cos(math.radians(degrees))
        rows.append(dict(angle=degrees,cosine=1-distance,distance=distance,
                         antonym_cost=max(0.,delta-distance)))
    synonym_distance=1-math.cos(math.pi/4)
    return dict(delta=delta,gamma=gamma,antonyms=rows,
                synonym_angle=45,synonym_distance=synonym_distance,
                synonym_cost=max(0.,synonym_distance-gamma),
                old_distance=old_distance,new_distance=new_distance,
                preservation_cost=max(0.,new_distance-old_distance),original_neighbor_radius=.2)

def mechanical_results():
    p=np.array([.96,.51,.72,.53,.56])
    return dict(edit=edit_distance(),gradient=gradient_vectors(),weighted=weighted_example(),
                genetic=genetic_example(),counterfit=counterfit_example(),
                classification=dict(candidate_names=["strongly","inordinately","urge","advocate","commend"],
                                    positive_probabilities=p.tolist(),cross_entropy=(-np.log(p)).tolist()),
                units=dict(sentence="I highly recommend it",word_count=4,changed_words=1,
                           changed_fraction=1/4),
                thresholds=dict(word_cosines=[.85,.63],threshold=.82,pass_strict=[True,False]))

def audited_examples(examples):
    # Apply a saved language judgment only to the same original and replacement text.
    source=read(AUDIT)
    lookup={}
    for row in source["rows"]:
        key=(row["idx"],row["original_text"],row["final_text"])
        lookup[key]=dict(status=row["status"],reason=row["reason"])
    counts={k:0 for k in ["pass","borderline","reject","unreviewed"]}
    rows=[]
    for x in examples:
        if not x["flipped"]:continue
        item=lookup.get((x["idx"],x["original_text"],x["final_text"]),
                        dict(status="unreviewed",reason="這組原句／最終句尚無保存的逐句審讀。"))
        counts[item["status"]]+=1
        rows.append(dict(idx=x["idx"],original_text=x["original_text"],final_text=x["final_text"],**item))
    return dict(criteria=source["criteria"],counts=counts,rows=rows,
                initially_correct=sum(x["clean_correct"] for x in examples))

def paired_results(weighted_examples, saliency_examples):
    w={x["idx"]:x for x in weighted_examples}
    s={x["idx"]:x for x in saliency_examples}
    ids=sorted(set(w)&set(s))
    eligible=[i for i in ids if w[i]["clean_correct"] and s[i]["clean_correct"]]
    groups={"both":[],"weighted_only":[],"saliency_only":[],"neither":[]}
    for i in eligible:
        a,b=w[i]["flipped"],s[i]["flipped"]
        key="both" if a and b else "weighted_only" if a else "saliency_only" if b else "neither"
        groups[key].append(i)
    return dict(eligible=len(eligible),groups=groups,
                counts={k:len(v) for k,v in groups.items()},
                weighted_audit=audited_examples(weighted_examples),
                saliency_audit=audited_examples(saliency_examples))

def actual_rank_case(examples, idx=59):
    x=next(v for v in examples if v["idx"]==idx)
    return dict(idx=idx,original=x["original_text"],final=x["final_text"],label=x["label"],
                words=[dict(position=p["position"],word=p["word"],candidate=p["best"]["candidate"],
                            saliency=p["saliency"],weight=p["weight"],drop=p["best"]["drop"],
                            weighted_score=p["weighted_score"]) for p in x["positions"]],
                steps=x["steps"],clean_probabilities=x["clean_probabilities"],
                final_probabilities=x["final_probabilities"])

def summarize(output, local_results, examples, probes):
    output=Path(output)
    mechanical=mechanical_results()
    other_name="variant" if local_results["config"]["ranking"]=="weighted" else "default"
    reference_dir=ROOT/"experiments/output/nlp-attacks2022"/other_name
    other=read(reference_dir/"examples.json")
    other_config=read(reference_dir/"results.json")["config"]
    configs=({"weighted":local_results["config"],"saliency":other_config}
             if local_results["config"]["ranking"]=="weighted"
             else {"weighted":other_config,"saliency":local_results["config"]})
    different_keys=[k for k in configs["weighted"]
                    if configs["weighted"][k]!=configs["saliency"][k]]
    weighted,saliency=(examples,other) if local_results["config"]["ranking"]=="weighted" else (other,examples)
    paired=paired_results(weighted,saliency)
    result=dict(mechanics=mechanical,local=local_results,author_audit=audited_examples(examples),
                paired=paired,paired_reference="experiments/output/nlp-attacks2022/"+other_name+"/examples.json",
                paired_configs=configs,paired_different_keys=different_keys,
                ranking_case=actual_rank_case(examples),probes=probes)
    dump(output/"lesson-results.json",result)
    return result
