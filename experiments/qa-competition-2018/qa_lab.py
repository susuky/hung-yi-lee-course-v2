"""DRCD character scoring and sentence-retrieval lab for the 2018 QA lesson."""
from pathlib import Path
from collections import Counter
import argparse, json, re, unicodedata, time, platform
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import sklearn

HERE = Path(__file__).resolve().parent

def data_root():
    candidates = [HERE / "data", HERE.parents[1] / "sources" / "datasets" / "qa-competition2018-drcd"]
    for p in candidates:
        if (p / "DRCD_training.json").exists():
            return p
    raise FileNotFoundError("Put the three DRCD JSON files in the lab's data/ directory.")

def read_data(split):
    name = {"train": "training", "dev": "dev", "test": "test"}[split]
    return json.loads((data_root() / f"DRCD_{name}.json").read_text(encoding="utf-8"))

def paragraphs(data):
    for article in data["data"]:
        for para in article["paragraphs"]:
            yield article, para

def normalized(text):
    # The paper specifies ignoring punctuation; this lab additionally removes whitespace.
    # Case and Traditional/Simplified forms are preserved.
    return "".join(c for c in text if not c.isspace() and not unicodedata.category(c).startswith("P"))

def character_scores(prediction, reference):
    p, r = normalized(prediction), normalized(reference)
    exact = int(p == r)
    common = sum((Counter(p) & Counter(r)).values())
    if not p or not r:
        f1 = float(p == r)
        precision = recall = f1
    else:
        precision, recall = common / len(p), common / len(r)
        f1 = 2 * precision * recall / (precision + recall) if common else 0.0
    return {"em": exact, "precision": precision, "recall": recall, "f1": f1,
            "common": common, "prediction_length": len(p), "reference_length": len(r)}

def score_references(prediction, references):
    scores = [character_scores(prediction, ref) for ref in references]
    return {"em": max(s["em"] for s in scores), "f1": max(s["f1"] for s in scores)}

def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        new = [i]
        for j, cb in enumerate(b, 1):
            new.append(min(new[-1]+1, row[j]+1, row[j-1]+int(ca != cb)))
        row = new
    return row[-1]

def sentence_spans(context):
    spans, begin = [], 0
    for i, c in enumerate(context):
        if c in "。！？!?；;\n":
            end = i + 1
            if normalized(context[begin:end]):
                spans.append((begin, end, context[begin:end]))
            begin = end
    if normalized(context[begin:]):
        spans.append((begin, len(context), context[begin:]))
    return spans or [(0, len(context), context)]

def profile_datasets(datasets):
    output, article_ids, para_ids = {}, {}, {}
    for split, data in datasets.items():
        rows = list(paragraphs(data))
        questions = [q for _, p in rows for q in p["qas"]]
        answers = [(p, a) for _, p in rows for q in p["qas"] for a in q["answers"]]
        mismatches = [{"paragraph":p["id"], "answer":a} for p,a in answers
                      if p["context"][a["answer_start"]:a["answer_start"]+len(a["text"])] != a["text"]]
        article_ids[split] = {a["id"] for a in data["data"]}
        para_ids[split] = {p["id"] for _,p in rows}
        output[split] = {"version":data["version"], "article_objects":len(data["data"]),
                         "paragraphs":len(rows), "questions":len(questions), "answer_annotations":len(answers),
                         "offset_mismatches":mismatches}
    output["unique_article_ids"] = len(set.union(*article_ids.values()))
    output["unique_paragraph_ids"] = len(set.union(*para_ids.values()))
    output["article_id_overlap"] = {f"{a}_{b}":len(article_ids[a]&article_ids[b])
                                   for a,b in [("train","dev"),("train","test"),("dev","test")]}
    output["paragraph_id_overlap"] = {f"{a}_{b}":len(para_ids[a]&para_ids[b])
                                     for a,b in [("train","dev"),("train","test"),("dev","test")]}
    return output

def evaluate(vectorizer, data, label):
    predictions = []
    for article, para in paragraphs(data):
        spans = sentence_spans(para["context"])
        candidate_vectors = vectorizer.transform([s[2] for s in spans])
        question_vectors = vectorizer.transform([q["question"] for q in para["qas"]])
        similarities = (question_vectors @ candidate_vectors.T).toarray()
        for i,q in enumerate(para["qas"]):
            j = int(np.argmax(similarities[i]))
            begin,end,prediction = spans[j]
            refs = [a["text"] for a in q["answers"]]
            score = score_references(prediction,refs)
            hit = any(begin <= a["answer_start"] and a["answer_start"]+len(a["text"]) <= end
                      for a in q["answers"])
            predictions.append({"id":q["id"], "paragraph_id":para["id"], "title":article["title"],
                                "question":q["question"], "references":refs, "prediction":prediction,
                                "sentence_start":begin, "sentence_end_exclusive":end,
                                "cosine":float(similarities[i,j]), "sentence_contains_answer":hit, **score})
    n = len(predictions)
    metrics = {"label":label, "questions":n,
               "em_percent":100*sum(x["em"] for x in predictions)/n,
               "character_f1_percent":100*sum(x["f1"] for x in predictions)/n,
               "sentence_contains_answer_percent":100*sum(x["sentence_contains_answer"] for x in predictions)/n,
               "mean_prediction_characters":sum(len(normalized(x["prediction"])) for x in predictions)/n}
    return metrics,predictions

def scoring_examples():
    pairs = [("臺灣大學","臺灣大學"),("臺灣大學","國立臺灣大學"),
             ("大學臺灣","臺灣大學"),("哈哈","哈"),("《八篇書》","八篇書"),
             ("想交往","不想交往"),("想交往","沒有交往意願")]
    return [{"prediction":p,"reference":r,**character_scores(p,r)} for p,r in pairs]

def make_plots(result, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":11, "axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(figsize=(8.2,4.6))
    labels=["Train","Dev","Test"]
    q=[result["dataset"][s]["questions"] for s in ["train","dev","test"]]
    a=[result["dataset"][s]["answer_annotations"] for s in ["train","dev","test"]]
    x=np.arange(3);ax.bar(x-.18,q,.36,label="Questions",color="#146C94");ax.bar(x+.18,a,.36,label="Answer annotations",color="#E9A23B")
    for xx,v in zip(x-.18,q):ax.text(xx,v+350,f"{v:,}",ha="center",fontsize=10)
    for xx,v in zip(x+.18,a):ax.text(xx,v+350,f"{v:,}",ha="center",fontsize=10)
    ax.set_xticks(x,labels);ax.set_ylim(0,32000);ax.set_ylabel("Count");ax.set_title("DRCD repository version 1.3");ax.legend(frameon=False)
    fig.tight_layout();fig.savefig(out/"dataset-counts.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.2,4.6))
    configs=result["dev_comparison"];x=np.arange(len(configs))
    for shift,key,label,color in [(-.2,"character_f1_percent","Character F1","#146C94"),(.2,"sentence_contains_answer_percent","Answer inside selected sentence","#E9A23B")]:
        vals=[r[key] for r in configs];ax.bar(x+shift,vals,.38,label=label,color=color)
        for xx,v in zip(x+shift,vals):ax.text(xx,v+1,f"{v:.2f}",ha="center",fontsize=10)
    ax.set_xticks(x,[r["label"] for r in configs]);ax.set_ylabel("Percent");ax.set_ylim(0,100);ax.set_title("Dev: 3,524 questions, IDF fitted on training paragraphs")
    ax.legend(frameon=False,loc="upper left");fig.tight_layout();fig.savefig(out/"dev-retrieval.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.2,4.6))
    metrics=result["test"];vals=[metrics["sentence_contains_answer_percent"],metrics["character_f1_percent"],metrics["em_percent"]]
    ax.barh(["Answer inside sentence","Character F1","Exact match"],vals,color=["#E9A23B","#146C94","#3B9D8F"])
    for i,v in enumerate(vals):ax.text(v+1,i,f"{v:.2f}%",va="center")
    ax.set_xlim(0,100);ax.invert_yaxis();ax.set_xlabel("Percent");ax.set_title("Test: selecting evidence versus trimming the answer")
    fig.tight_layout();fig.savefig(out/"test-answer-boundary.png",dpi=180);plt.close(fig)

def run(output=None):
    started=time.perf_counter()
    out=Path(output) if output else HERE/"results"
    out.mkdir(parents=True,exist_ok=True)
    datasets={s:read_data(s) for s in ["train","dev","test"]}
    profile=profile_datasets(datasets)
    train_contexts=[p["context"] for _,p in paragraphs(datasets["train"])]
    comparisons=[];models={}
    for label,ngram in [("char-1",(1,1)),("char-2",(2,2)),("char-1+2",(1,2))]:
        model=TfidfVectorizer(analyzer="char",ngram_range=ngram,preprocessor=normalized,lowercase=False,
                              norm="l2",smooth_idf=True,sublinear_tf=False,dtype=np.float64)
        model.fit(train_contexts)
        metrics,predictions=evaluate(model,datasets["dev"],label)
        metrics["vocabulary_size"]=len(model.vocabulary_)
        comparisons.append(metrics);models[label]=model
        (out/f"dev-{label}-predictions.json").write_text(json.dumps(predictions,ensure_ascii=False,indent=2),encoding="utf-8")
        print(json.dumps(metrics),flush=True)
    chosen=max(comparisons,key=lambda r:r["character_f1_percent"])["label"]
    test,predictions=evaluate(models[chosen],datasets["test"],chosen)
    (out/"test-predictions.json").write_text(json.dumps(predictions,ensure_ascii=False,indent=2),encoding="utf-8")
    # Fixed selection rules for examples; these do not influence configuration selection.
    cases={}
    for p in predictions:
        kind="retrieval_miss" if not p["sentence_contains_answer"] else ("exact" if p["em"] else "boundary_too_wide")
        if kind not in cases: cases[kind]=p
    clean="小王人是不錯但是我就不想讓他以為我對他有意思"
    noisy=clean.replace("不想","想")
    edit=edit_distance(clean,noisy)
    result={"implementation":"Character TF-IDF sentence retrieval; training-fitted IDF, dev-selected n-grams, case-preserving exact match and character-multiset F1 after removing Unicode punctuation and whitespace.",
            "selection":"Fit IDF on training paragraphs. Choose among three character n-gram settings by dev macro character F1. Evaluate the chosen setting on test once.",
            "dataset":profile,"environment":{"python":platform.python_version(),"numpy":np.__version__,"sklearn":sklearn.__version__},
            "dev_comparison":comparisons,"selected":chosen,"test":test,"worked_cases":cases,
            "scoring_examples":scoring_examples(),
            "controlled_negation_example":{"reference":clean,"hypothesis":noisy,"edit_distance":edit,
                 "reference_characters":len(clean),"cer":edit/len(clean)},
            "elapsed_seconds":time.perf_counter()-started}
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    make_plots(result,out)
    print(json.dumps({"selected":chosen,"test":test,"seconds":result["elapsed_seconds"]}),flush=True)
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default=None)
    args=parser.parse_args()
    run(args.output)
