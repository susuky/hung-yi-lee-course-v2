"""Read the actual evaluator step by step and compare matched versus shuffled videos."""
from pathlib import Path
import argparse,collections,importlib.util,json,math,random
import numpy as np
import torch
from core import ROOT,S2VT,CaptionDataset,collate,load_features,evaluate,bleu1,old_bleu1

def bleu_details(candidate,references):
    words=candidate.strip().lower().split()
    refs=[r.rstrip(".").strip().lower().split() for r in references]
    cand=collections.Counter(words);ref_counts=[collections.Counter(r) for r in refs]
    maxima={word:max(r[word] for r in ref_counts) for word in cand}
    best_index=min(range(len(refs)),key=lambda i:abs(len(refs[i])-len(words)))
    clipped=sum(min(count,maxima[word]) for word,count in cand.items())
    precision=clipped/len(words) if words else 0.
    bp=min(1.,math.exp(1-len(refs[best_index])/len(words))) if words else 0.
    return {"candidate":candidate,"references":references,"candidate_length":len(words),
        "tokens":[{"word":word,"candidate_count":count,"max_reference_count":maxima[word],
                   "clipped_count":min(count,maxima[word]),
                   "reference_indices_with_maximum":[i for i,r in enumerate(ref_counts) if r[word]==maxima[word]]} for word,count in cand.items()],
        "reference_lengths":[len(r) for r in refs],"effective_reference_index":best_index,
        "effective_reference_length":len(refs[best_index]),"clipped_total":clipped,"precision":precision,
        "brevity_penalty":bp,"new_bleu1":precision*bp,"old_bleu1":old_bleu1(candidate,references),
        "per_reference_bleu1":[bleu1(candidate,[r]) for r in references]}

def loader(records,features,vocabulary,max_words,batch=16):
    return torch.utils.data.DataLoader(CaptionDataset(records,features,vocabulary,max_words),
            batch_size=batch,shuffle=False,collate_fn=collate,num_workers=0)

def summarize(rows):
    captions=[r["prediction"] for r in rows]
    return {"videos":len(rows),"bleu1_new":float(np.mean([r["bleu1_new"] for r in rows])),
      "bleu1_old":float(np.mean([r["bleu1_old"] for r in rows])),
      "mean_words":float(np.mean([len(c.split()) for c in captions])),
      "unique_captions":len(set(captions)),"top_captions":collections.Counter(captions).most_common(10)}

def run(data_root,models,output):
    torch.set_num_threads(2)
    meta=json.loads((ROOT/"data/data.json").read_text());records=meta["records"]
    test=[r for r in records if r["split"]=="test"];dev=[r for r in records if r["split"]=="dev"]
    features=load_features(data_root,test)
    official_path=ROOT/"sources/official-2017-bleu.py"
    spec=importlib.util.spec_from_file_location("official2017",official_path)
    official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
    cases=[
      ("original-slide","a man is riding a man on a woman is riding a motorcycle",["a man is mowing a lawn"]),
      ("mixed-references","a man is walking",["a man walks.","a woman is walking."]),
      ("tie-reference-first-short","a a a",["a a","a b c d"]),
      ("tie-reference-first-long","a a a",["a b c d","a a"]),
      ("word-order","the man bites the dog",["the dog bites the man"])]
    result={"data_version":meta["source_version"],"cases":{},"constants":{},"models":{}}
    for name,candidate,refs in cases:
        details=bleu_details(candidate,refs)
        expected=official.BLEU(candidate,[r.rstrip(".") for r in refs],True)
        assert abs(details["new_bleu1"]-expected)<1e-12
        result["cases"][name]=details
    rice=next(r for r in test if r["id"]=="UXs3eq68ZjE_250_255.avi")
    result["rice_counterexample"]=bleu_details("a man is a",rice["caption"])
    result["rice_counterexample"]["id"]=rice["id"]
    for candidate in ["a man is a","a man is playing a guitar","a person is doing something","a dog is playing with a ball","a person is pouring rice into a pot"]:
        result["constants"][candidate]={}
        for split,rr in [("dev",dev),("test",test)]:
            rows=[{"prediction":candidate,"bleu1_new":bleu1(candidate,r["caption"]),"bleu1_old":old_bleu1(candidate,r["caption"])} for r in rr]
            result["constants"][candidate][split]=summarize(rows)
    permutation=list(range(len(test)));rng=random.Random(20171028)
    while True:
        rng.shuffle(permutation)
        if all(i!=j for i,j in enumerate(permutation)):break
    shuffled={r["id"]:features[test[permutation[i]]["id"]] for i,r in enumerate(test)}
    result["shuffle"]={"seed":20171028,"fixed_points":0,
        "mapping":[{"reference_video":r["id"],"input_video":test[permutation[i]]["id"]} for i,r in enumerate(test)]}
    numeric_comparisons=0
    for name in models:
        saved=torch.load(ROOT/"results"/name/"best.pt",map_location="cpu",weights_only=True)
        model=S2VT(**saved["config"]);model.load_state_dict(saved["state_dict"]);model.eval()
        vocab=saved["vocabulary"];max_words=saved["max_words"]
        matched=evaluate(model,loader(test,features,vocab,max_words),vocab,max_words)
        expected=json.loads((ROOT/"results"/name/"test.json").read_text())
        assert [r["prediction"] for r in matched["rows"]]==[r["prediction"] for r in expected["rows"]]
        for row in matched["rows"]:
            refs=[c.rstrip(".") for c in row["references"]]
            new=official.BLEU(row["prediction"],refs,True)
            old=float(np.mean([official.BLEU(row["prediction"],ref) for ref in refs]))
            assert abs(new-row["bleu1_new"])<1e-12
            assert abs(old-row["bleu1_old"])<1e-12
            numeric_comparisons+=2
        wrong=evaluate(model,loader(test,shuffled,vocab,max_words),vocab,max_words)
        result["models"][name]={"epoch":saved["epoch"],"matched":summarize(matched["rows"]),
            "shuffled":summarize(wrong["rows"]),
            "changed_predictions":sum(a["prediction"]!=b["prediction"] for a,b in zip(matched["rows"],wrong["rows"])),
            "matched_rows":matched["rows"],"shuffled_rows":wrong["rows"]}
    result["official_score_comparisons"]=numeric_comparisons
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"models":{k:{q:v[q] for q in ["epoch","matched","shuffled","changed_predictions"]} for k,v in result["models"].items()},
        "original":result["cases"]["original-slide"],"rice":{k:v for k,v in result["rice_counterexample"].items() if k not in ["references","per_reference_bleu1"]},
        "official_comparisons":numeric_comparisons}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data-root",required=True)
    p.add_argument("--models",nargs="+",default=["s2vt","s2vt-attention"])
    p.add_argument("--output",default=str(ROOT/"results/analysis-40epoch.json"))
    a=p.parse_args();run(a.data_root,a.models,a.output)
