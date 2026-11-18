"""Fresh light correctness scorer and budgeted cascade search on released answers."""
from pathlib import Path
import argparse
import csv
import itertools
import json
import math
import re
import time
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import ml2023_frugalgpt_mechanics as m

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sources/data/ml2023-frugalgpt"
DEFAULT = {"seed": 2023, "fit_queries": 3500, "C": 2.0, "budget_ratio": .20,
           "max_features": 12000, "min_df": 2}
THRESHOLDS = np.r_[np.arange(0, 101, 5)/100, 1.01]
BUDGET_RATIOS = [.01, .02, .05, .10, .20, .40, .60, 1., 1.1]

def headline(query):
    last = query.rsplit("\n\n", 1)[-1]
    return last.removeprefix("Q: ").removesuffix("\nA:").strip()

def load_split(split):
    path = DATA / f"HEADLINES_{split}.csv"
    items = {}
    all_rows = 0
    all_models = Counter()
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            all_rows += 1
            model = row["model name"]
            all_models[model] += 1
            if model not in m.MODELS:
                continue
            query = row["query"]
            if query not in items:
                items[query] = {"query": query, "headline": headline(query),
                                "gold": row["ref_answer"], "answers": [None]*3,
                                "costs": [None]*3}
            item = items[query]
            j = m.MODELS.index(model)
            item["answers"][j] = row["answer"]
            item["costs"][j] = float(row["cost"])
    rows = list(items.values())
    answers = np.array([r["answers"] for r in rows], dtype=object)
    correct = np.array([[m.exact_match(a, r["gold"]) for a in r["answers"]]
                        for r in rows], dtype=int)
    return {"split": split, "rows": rows, "answers": answers, "correct": correct,
            "costs": np.array([r["costs"] for r in rows]),
            "headlines": [r["headline"] for r in rows],
            "queries": [r["query"] for r in rows],
            "gold": [r["gold"] for r in rows],
            "archive_rows": all_rows, "archive_models": dict(all_models)}

def pair_features(record):
    # Same question and answer always have the same features, regardless of model.
    question, answer = record.split("\x1e", 1)
    words = re.findall(r"[a-z]+|\d+(?:\.\d+)?", question.lower())
    terms = words + [a+" "+b for a,b in zip(words, words[1:])]
    normalized = m.normalize(answer)
    category = normalized if normalized in {"up", "down", "none", "neutral"} else "other"
    return ["answer="+category] + ["q:"+t for t in terms] + [
        "answer="+category+"|q:"+t for t in terms]

def pair_texts(data, indices):
    return [data["headlines"][i]+"\x1e"+str(a)
            for i in indices for a in data["answers"][i]]

def split_train(data, config):
    order = np.random.default_rng(config["seed"]).permutation(len(data["rows"]))
    return np.sort(order[:config["fit_queries"]]), np.sort(order[config["fit_queries"]:])

def fit_scorer(data, fit_ids, config):
    before = time.perf_counter()
    vectorizer = TfidfVectorizer(analyzer=pair_features, min_df=config["min_df"],
        max_features=config["max_features"], sublinear_tf=True, norm="l2")
    x = vectorizer.fit_transform(pair_texts(data, fit_ids))
    y = data["correct"][fit_ids].ravel()
    scorer = LogisticRegression(C=config["C"], solver="liblinear", max_iter=1000,
                                random_state=config["seed"])
    with threadpool_limits(limits=2):
        scorer.fit(x, y)
    return (vectorizer, scorer), {"training_seconds": time.perf_counter()-before,
        "fit_pairs": len(y), "fit_correct_fraction": float(y.mean()),
        "features": x.shape[1], "iterations": scorer.n_iter_.tolist()}

def predict_scores(scorer, data):
    vectorizer, logistic = scorer
    x = vectorizer.transform(pair_texts(data, range(len(data["rows"]))))
    with threadpool_limits(limits=2):
        probabilities = logistic.predict_proba(x)
    right_column = list(logistic.classes_).index(1)
    return probabilities[:,right_column].reshape(-1,3)

def policy_search(scores, correct, costs):
    candidates = []
    for order in itertools.permutations(range(3)):
        for thresholds in itertools.product(THRESHOLDS, repeat=2):
            routed = m.route(scores, correct, costs, order, thresholds)
            candidates.append({"order": list(order), "thresholds": list(thresholds),
                "correct_count": routed["correct_count"], "accuracy": routed["accuracy"],
                "cost_total": routed["cost_total"], "cost_mean": routed["cost_mean"],
                "mean_calls": routed["mean_calls"]})
    return candidates

def select_policy(candidates, budget):
    feasible = [p for p in candidates if p["cost_mean"] <= budget + 1e-12]
    if not feasible:
        return None
    return min(feasible, key=lambda p:(-p["correct_count"], p["cost_total"],
                                      p["mean_calls"], p["order"], p["thresholds"]))

def summarize_route(routed, order):
    return {k:routed[k] for k in ["count","correct_count","accuracy","cost_total",
                                  "cost_mean","mean_calls"]} | {
        "reach_count_by_stage": [int(routed["consulted"][:,j].sum()) for j in order],
        "stop_count_by_stage": [int((routed["selected"]==j).sum()) for j in order],
        "selected_count_by_model": np.bincount(routed["selected"],minlength=3).tolist()}

def calibration(scores, correct):
    output = []
    for j,name in enumerate(m.NAMES):
        bins = []
        for lo,hi in zip(np.arange(0,1,.1), np.arange(.1,1.1,.1)):
            member = (scores[:,j] >= lo) & (scores[:,j] < hi if hi < .999 else scores[:,j] <= 1)
            n = int(member.sum())
            if n:
                bins.append({"lower":float(lo),"upper":float(min(hi,1)),"count":n,
                    "mean_score":float(scores[member,j].mean()),
                    "observed_correct":float(correct[member,j].mean())})
        output.append({"model":name,"bins":bins,
                       "brier":float(((scores[:,j]-correct[:,j])**2).mean())})
    return output

def example_record(data, scores, routed, i):
    return {"id":f'{data["split"]}:{i:05d}', "headline":data["headlines"][i],
        "gold":data["gold"][i], "answers":data["answers"][i].tolist(),
        "scores":scores[i].tolist(), "correct_by_model":data["correct"][i].tolist(),
        "selected_model":int(routed["selected"][i]),"paid":float(routed["paid"][i]),
        "calls":int(routed["calls"][i]),"consulted":routed["consulted"][i].tolist()}

def report(train, test, fit_ids, tune_ids, config, fit_meta, scores_train,
           scores_test, candidates):
    reference_cost = float(train["costs"][tune_ids,2].mean())
    budget = config["budget_ratio"]*reference_cost
    chosen = select_policy(candidates,budget)
    if chosen is None:
        raise ValueError(f"No candidate meets mean budget {budget}; raise budget_ratio.")
    order, thresholds = chosen["order"],chosen["thresholds"]
    routed = m.route(scores_test,test["correct"],test["costs"],order,thresholds)
    curve = []
    for ratio in BUDGET_RATIOS:
        p = select_policy(candidates,ratio*reference_cost)
        if p is not None:
            run = m.route(scores_test,test["correct"],test["costs"],p["order"],p["thresholds"])
            curve.append({"budget_ratio":ratio,"policy":p,
                          "test":summarize_route(run,p["order"])})
    individual = [{"model":name,"accuracy":float(test["correct"][:,j].mean()),
        "correct_count":int(test["correct"][:,j].sum()),
        "cost_total":float(test["costs"][:,j].sum()),
        "cost_mean":float(test["costs"][:,j].mean())} for j,name in enumerate(m.NAMES)]
    rescued = (routed["correct"]==1)&(test["correct"][:,2]==0)
    lost = (routed["correct"]==0)&(test["correct"][:,2]==1)
    cheap_false_stop = (routed["selected"]!=2)&(routed["correct"]==0)
    escalated_from_correct = (routed["selected"]!=order[0]) & (test["correct"][:,order[0]]==1) & (routed["correct"]==0)
    example_groups = {}
    for name,mask in [("rescued_vs_gpt4",rescued),("lost_vs_gpt4",lost),
                      ("cheap_false_stop",cheap_false_stop),("escalated_from_correct",escalated_from_correct)]:
        ids = np.flatnonzero(mask)
        example_groups[name] = {"count":len(ids),"first_examples":[
            example_record(test,scores_test,routed,int(i)) for i in ids[:3]]}
    upfront = float(train["costs"].sum())
    saving_each = float(test["costs"][:,2].mean()-routed["cost_mean"])
    result = {"config":config,"models":m.MODELS,"model_names":m.NAMES,
        "data":{"train_archive_rows":train["archive_rows"],"test_archive_rows":test["archive_rows"],
                "train_queries":len(train["rows"]),"test_queries":len(test["rows"]),
                "fit_queries":len(fit_ids),"tune_queries":len(tune_ids),
                "train_labels":dict(Counter(train["gold"])),"test_labels":dict(Counter(test["gold"])),
                "exact_query_overlap":len(set(train["queries"])&set(test["queries"])),
                "exact_headline_overlap":len(set(train["headlines"])&set(test["headlines"])),
                "all_archive_models":train["archive_models"]},
        "fit":fit_meta,"search":{"policies":len(candidates),"threshold_grid":THRESHOLDS.tolist(),
            "budget_reference":"mean GPT-4 archived cost on policy-tune queries",
            "tune_reference_cost_mean":reference_cost,"budget_mean":budget},
        "chosen":chosen,"test":summarize_route(routed,order),"individual_test":individual,
        "relative_to_gpt4":{"accuracy_gain_pp":(routed["accuracy"]-individual[2]["accuracy"])*100,
            "cost_saved_fraction":1-routed["cost_total"]/individual[2]["cost_total"],
            "rescued":int(rescued.sum()),"lost":int(lost.sum())},
        "mpi_all_test_row_wrong_column_right":((1-test["correct"]).T@test["correct"]/len(test["rows"])).tolist(),
        "oracle_any_correct":float(test["correct"].max(axis=1).mean()),
        "calibration_test":calibration(scores_test,test["correct"]),
        "budget_curve":curve,"examples":example_groups,
        "upfront_counterfactual":{"source":"sum of archived costs for all selected train responses",
            "train_answer_acquisition_cost":upfront,"test_inference_saving_each":saving_each,
            "break_even_queries":math.ceil(upfront/saving_each) if saving_each>0 else None}}
    arrays = {"fit_indices":fit_ids,"tune_indices":tune_ids,
        "scores_train":scores_train,"scores_test":scores_test,"correct_test":test["correct"],
        "costs_test":test["costs"],"selected_test":routed["selected"],
        "paid_test":routed["paid"],"calls_test":routed["calls"]}
    return m.serial(result),arrays

def run_experiment(out_dir, config=None):
    config = DEFAULT | (config or {})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True,exist_ok=True)
    m.save(out_dir/"configuration.json",{"fixed_before_test":config,"budget_curve":BUDGET_RATIOS,
        "training":"question/answer TF-IDF + logistic correctness scorer",
        "source":"released API answers; no new LLM calls"})
    started = time.perf_counter()
    train,test = load_split("train"),load_split("test")
    fit_ids,tune_ids = split_train(train,config)
    scorer,fit_meta = fit_scorer(train,fit_ids,config)
    scores_train = predict_scores(scorer,train)
    candidates = policy_search(scores_train[tune_ids],train["correct"][tune_ids],train["costs"][tune_ids])
    # The test scores and labels enter only after the candidate policies are fixed.
    scores_test = predict_scores(scorer,test)
    result,arrays = report(train,test,fit_ids,tune_ids,config,fit_meta,scores_train,scores_test,candidates)
    result["execution_seconds"] = time.perf_counter()-started
    m.save(out_dir/"results.json",result)
    np.savez_compressed(out_dir/"arrays.npz",**arrays)
    return result,arrays

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default="experiments/output/ml2023-frugalgpt/default")
    parser.add_argument("--budget-ratio",type=float,default=.2)
    parser.add_argument("--C",type=float,default=2.)
    args=parser.parse_args()
    result,_=run_experiment(ROOT/args.out,{"budget_ratio":args.budget_ratio,"C":args.C})
    print(json.dumps({k:result[k] for k in ["config","fit","chosen","test","individual_test",
         "relative_to_gpt4","upfront_counterfactual","execution_seconds"]},ensure_ascii=False))
