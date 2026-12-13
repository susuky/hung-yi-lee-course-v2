from pathlib import Path
import argparse,collections,json,random
from core import ROOT,tokenize

def prepare(data_root,output,seed=20171028,max_words=35):
    source=Path(data_root);out=Path(output);out.mkdir(parents=True,exist_ok=True)
    training=json.loads((source/"training_label.json").read_text(encoding="utf-8"))
    test=json.loads((source/"testing_label.json").read_text(encoding="utf-8"))
    ids=sorted(r["id"] for r in training);rng=random.Random(seed);rng.shuffle(ids);dev=set(ids[:150])
    records=[{**r,"split":"dev" if r["id"] in dev else "train"} for r in training]+[{**r,"split":"test"} for r in test]
    counts=collections.Counter(w for r in records if r["split"]=="train" for c in r["caption"] for w in tokenize(c))
    vocabulary=["<pad>","<bos>","<eos>","<unk>"]+[w for w,n in sorted(counts.items(),key=lambda x:(-x[1],x[0])) if n>=3][:2996]
    orders={}
    for r in records:
        order=list(range(len(r["caption"])));rng.shuffle(order);orders[r["id"]]=order
    splits={}
    for s in ["train","dev","test"]:
        rr=[r for r in records if r["split"]==s]
        tokens=[tokenize(c) for r in rr for c in r["caption"]]
        splits[s]={"videos":len(rr),"captions":len(tokens),"tokens":sum(len(t) for t in tokens),
                   "captions_over_max_words":sum(len(t)>max_words for t in tokens),
                   "unknown_tokens":sum(w not in vocabulary for t in tokens for w in t)}
    metadata={"source_version":"official MLDS 2018 HW2-1 archive, used for a 2017-task companion",
              "data_root":str(source),"seed":seed,"feature_shape":[80,4096],"feature_dtype_on_disk":"float64",
              "feature_model_dtype":"float32","feature_scaling":"none","max_words":max_words,
              "vocabulary":vocabulary,"vocabulary_min_count":3,"vocabulary_max_size":3000,
              "split_summary":splits,"caption_order":orders,"records":records,
              "caption_sampling":"One caption per training video per epoch; each video's seeded permutation cycles.",
              "max_training_captions_per_video":max(len(r["caption"]) for r in records if r["split"]=="train")}
    (out/"data.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"vocabulary_size":len(vocabulary),"splits":splits,"max_train_captions":metadata["max_training_captions_per_video"]}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data-root",required=True);p.add_argument("--output",default=str(ROOT/"data"))
    a=p.parse_args();prepare(a.data_root,a.output)
