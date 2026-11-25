"""MLDS2018 HW0: tweet sentiment with a transparent multinomial Naive Bayes model.
The bundled full-data experiment uses the preserved ML2017 Fall tweet corpus.
Only Python's standard library is required for fitting and prediction.
"""
from pathlib import Path
from collections import Counter
import argparse, csv, gzip, json, math, random, re, time

TOKEN_PATTERN = r"\w+(?:['’]\w+)*|[^\w\s]"
HERE = Path(__file__).resolve().parent

def tokens(text):
    return re.findall(TOKEN_PATTERN, text.casefold())

def features(text, bigrams=False):
    ts=tokens(text)
    result=["u:"+x for x in ts]
    if bigrams:result += ["b:"+a+" "+b for a,b in zip(ts,ts[1:])]
    return result

def read_labeled(path):
    rows=[]
    with Path(path).open(encoding="utf-8-sig") as f:
        for index,line in enumerate(f):
            label,separator,text=line.rstrip("\r\n").partition("+++$+++")
            if not separator or label.strip() not in {"0","1"}:
                raise ValueError("Expected label +++$+++ text on line "+str(index+1))
            rows.append({"source_index":index,"label":int(label),"text":text.strip()})
    return rows

def read_test(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        header=next(f).strip()
        if header!="id,text":raise ValueError("Expected id,text header")
        for line in f:
            identity,comma,text=line.rstrip("\r\n").partition(",")
            if not comma:raise ValueError("Expected first comma after id")
            yield {"id":identity,"text":text}

def unique_consistent(rows):
    first={}; labels={}
    for row in rows:
        t=row["text"];first.setdefault(t,row);labels.setdefault(t,set()).add(row["label"])
    conflict={t for t,v in labels.items() if len(v)>1}
    result=[v for t,v in first.items() if t not in conflict]
    return result,{"original_rows":len(rows),"unique_texts":len(first),
        "duplicate_rows":len(rows)-len(first),"conflicting_text_groups":len(conflict),
        "retained_unique_consistent_rows":len(result)}

def split_rows(rows, seed=2018):
    order=list(range(len(rows)));random.Random(seed).shuffle(order)
    n_train=int(len(order)*.8);n_valid=int(len(order)*.1)
    return ([rows[i] for i in order[:n_train]],
            [rows[i] for i in order[n_train:n_train+n_valid]],
            [rows[i] for i in order[n_train+n_valid:]])

def fit(rows, alpha=1.0, bigrams=False, min_count=2):
    counts=[Counter(),Counter()];docs=[0,0]
    for row in rows:
        y=row["label"];docs[y]+=1;counts[y].update(features(row["text"],bigrams))
    total=counts[0]+counts[1]
    vocab=sorted(w for w,c in total.items() if c>=min_count)
    kept=[{w:counts[y][w] for w in vocab if counts[y][w]} for y in [0,1]]
    model={"alpha":alpha,"bigrams":bigrams,"min_count":min_count,"vocabulary":vocab,
           "class_documents":docs,"token_totals":[sum(c.values()) for c in kept],"counts":kept}
    return prepare(model)

def prepare(model):
    alpha=model["alpha"];v=len(model["vocabulary"]);n=sum(model["class_documents"])
    model["_prior"]=[math.log(c/n) for c in model["class_documents"]]
    model["_logs"]=[{w:math.log((model["counts"][y].get(w,0)+alpha)/(model["token_totals"][y]+alpha*v))
                    for w in model["vocabulary"]} for y in [0,1]]
    return model

def predict_one(model, text, explain=False):
    count=Counter(features(text,model["bigrams"]))
    known={w:c for w,c in count.items() if w in model["_logs"][0]}
    scores=[model["_prior"][y]+sum(c*model["_logs"][y][w] for w,c in known.items()) for y in [0,1]]
    m=max(scores);weights=[math.exp(s-m) for s in scores];p=weights[1]/sum(weights)
    result={"prediction":int(scores[1]>=scores[0]),"positive_probability":p,
            "log_scores":scores,"log_odds":scores[1]-scores[0],
            "known_feature_count":sum(known.values()),"ignored_feature_count":sum(count.values())-sum(known.values())}
    if explain:
        contributions=[{"feature":w,"count":c,"log_odds_contribution":c*(model["_logs"][1][w]-model["_logs"][0][w])} for w,c in known.items()]
        result.update(prior_log_odds=model["_prior"][1]-model["_prior"][0],
            contributions=sorted(contributions,key=lambda x:-abs(x["log_odds_contribution"])))
    return result

def evaluate(model, rows):
    confusion=[[0,0],[0,0]];predictions=[]
    for row in rows:
        pred=predict_one(model,row["text"]);y=row["label"];phat=pred["prediction"]
        confusion[y][phat]+=1;predictions.append({**row,**pred})
    tn,fp=confusion[0];fn,tp=confusion[1]
    result={"rows":len(rows),"confusion_true_rows_predicted_columns":confusion,
        "accuracy":(tn+tp)/len(rows),
        "positive_precision":tp/(tp+fp) if tp+fp else None,
        "positive_recall":tp/(tp+fn) if tp+fn else None,
        "positive_f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}
    return result,predictions

def save_model(model,path):
    obj={k:v for k,v in model.items() if not k.startswith("_")}
    with gzip.open(path,"wt",encoding="utf-8") as f:json.dump(obj,f,ensure_ascii=False)

def load_model(path):
    with gzip.open(path,"rt",encoding="utf-8") as f:return prepare(json.load(f))

def save_predictions(rows,path):
    fields=["source_index","label","prediction","positive_probability","log_odds","text"]
    with Path(path).open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(rows)

def binary_example(p):
    return [{"label":y,"positive_probability":p,"bce":-y*math.log(p)-(1-y)*math.log1p(-p),"logit_gradient":p-y} for y in [1,0]]

def run_toy(cfg):
    rows=[{"source_index":i,"label":x["label"],"text":x["text"]} for i,x in enumerate(cfg["training"])]
    model=fit(rows,**cfg["model"]);out=[]
    for query in cfg["queries"]:out.append({"text":query,**predict_one(model,query,True)})
    return {"input":cfg,"class_documents":model["class_documents"],"vocabulary":model["vocabulary"],
        "token_totals":model["token_totals"],"counts":model["counts"],
        "conditional_probabilities":[{w:math.exp(v) for w,v in logs.items()} for logs in model["_logs"]],
        "queries":out,"binary_cross_entropy":binary_example(cfg.get("binary_probability",0.95))}

def run_full(labeled_path,testing_path,out_dir,seed=2018):
    start=time.monotonic();out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    original=read_labeled(labeled_path);unique,data_report=unique_consistent(original)
    train,valid,heldout=split_rows(unique,seed)
    data_report.update(seed=seed,split={"train":len(train),"validation":len(valid),"heldout":len(heldout)},
        split_label_counts={name:dict(Counter(x["label"] for x in rows)) for name,rows in [("train",train),("validation",valid),("heldout",heldout)]},
        split_rule="Exact-text groups: retain first row per consistent group; exclude conflicting groups. Seeded permutation of retained texts, 80/10/remaining percent.",
        labeled_source=str(labeled_path),test_source=str(testing_path))
    examples=["on the flipside","ahaha im here carlos","at least they text you","i feel icky , i need a hug",
              "hey that ' s something i ' d do","color selectors"]
    data_report["hw0_slide3_text_matches"]=[{"fragment":q,"rows":[x for x in original if q in x["text"]][:5]} for q in examples]
    results=[];best_model=None;best_config=None;best_score=-1
    for name,config in [("unigram",{"alpha":1.0,"bigrams":False,"min_count":2}),("unigram_bigram",{"alpha":1.0,"bigrams":True,"min_count":2})]:
        print("fit "+name+" on "+str(len(train))+" rows",flush=True)
        model=fit(train,**config);metrics,preds=evaluate(model,valid)
        save_model(model,out_dir/(name+"-validation-model.json.gz"))
        save_predictions(preds,out_dir/(name+"-validation-predictions.csv"))
        results.append({"name":name,"config":config,"vocabulary_size":len(model["vocabulary"]),
            "class_documents":model["class_documents"],"token_totals":model["token_totals"],"validation":metrics})
        print(json.dumps(results[-1],ensure_ascii=False),flush=True)
        if metrics["accuracy"]>best_score:
            best_model=model;best_config=config;best_score=metrics["accuracy"];selected=name
    metrics,preds=evaluate(best_model,heldout)
    save_predictions(preds,out_dir/"selected-heldout-predictions.csv")
    errors=[x for x in preds if x["label"]!=x["prediction"]][:12]
    correct=[x for x in preds if x["label"]==x["prediction"]][:6]
    for row in errors+correct:row["explanation"]=predict_one(best_model,row["text"],True)
    print("refit selected "+selected+" on "+str(len(unique))+" rows",flush=True)
    final=fit(unique,**best_config);save_model(final,out_dir/"final-model.json.gz")
    count=0;classes=Counter();first=[];last=None
    with (out_dir/"submission.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f);writer.writerow(["id","label"])
        for row in read_test(testing_path):
            pred=predict_one(final,row["text"])["prediction"];writer.writerow([row["id"],pred])
            count+=1;classes[pred]+=1;last={"id":row["id"],"label":pred}
            if len(first)<10:first.append({**row,"label":pred})
    report={"provenance":"Preserved ML2017 Fall corpus; HW0 2018 instruction and file interface are taught alongside it.",
        "data":data_report,"candidates":results,"selected_by_validation":selected,"heldout":metrics,
        "heldout_errors_first_twelve":errors,"heldout_correct_first_six":correct,
        "final_model":{"training_rows":len(unique),"vocabulary_size":len(final["vocabulary"]),"config":best_config},
        "submission":{"rows":count,"label_counts":dict(classes),"first_ten":first,"last":last},
        "elapsed_seconds":time.monotonic()-start}
    (out_dir/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"selected":selected,"heldout":metrics,"submission_rows":count,"elapsed_seconds":report["elapsed_seconds"]},ensure_ascii=False),flush=True)
    return report

def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest="mode",required=True)
    p=sub.add_parser("toy");p.add_argument("--input",type=Path,default=HERE/"data/default.json");p.add_argument("--output",type=Path)
    p=sub.add_parser("full");p.add_argument("--labeled",type=Path,required=True);p.add_argument("--testing",type=Path,required=True);p.add_argument("--out",type=Path,default=HERE/"full");p.add_argument("--seed",type=int,default=2018)
    p=sub.add_parser("predict");p.add_argument("--model",type=Path,required=True);p.add_argument("--text",required=True)
    args=parser.parse_args()
    if args.mode=="toy":
        result=run_toy(json.loads(args.input.read_text(encoding="utf-8")))
        target=args.output or HERE/("toy-"+args.input.stem+".json")
        target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(json.dumps(result,ensure_ascii=False))
    elif args.mode=="full":run_full(args.labeled,args.testing,args.out,args.seed)
    else:print(json.dumps(predict_one(load_model(args.model),args.text,True),ensure_ascii=False,indent=2))

if __name__=="__main__":main()
