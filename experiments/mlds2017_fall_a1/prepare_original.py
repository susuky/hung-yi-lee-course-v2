"""Prepare a user's original assignment ARK/LAB files using speaker-disjoint splits."""
from pathlib import Path
import argparse,collections,json,random
import numpy as np
from core import ROOT,read_ark,read_maps

def prepare(data_root,output,feature="mfcc",seed=20171005):
    source=Path(data_root);out=Path(output);out.mkdir(parents=True,exist_ok=True)
    phones,_,_=read_maps();index={p:i for i,p in enumerate(phones)}
    utterances=read_ark(source/feature/"train.ark",source/"label/train.lab")
    speakers=sorted({r["id"].split("_")[0] for r in utterances})
    random.Random(seed).shuffle(speakers)
    n=len(speakers);nt=max(1,int(.1*n));nd=max(1,int(.1*n))
    held_test=set(speakers[:nt]);held_dev=set(speakers[nt:nt+nd])
    records=[];arrays={}
    for i,r in enumerate(utterances):
        speaker=r["id"].split("_")[0];split="test" if speaker in held_test else "dev" if speaker in held_dev else "train"
        key="u"+str(i).zfill(5);y=np.array([index[p] for p in r["labels"]],dtype=np.int16)
        arrays[key+"_"+feature]=r["x"];arrays[key+"_y"]=y
        records.append({"id":r["id"],"speaker":speaker,"key":key,"split":split,"frames":len(y),
                        "scored_frames":len(y),"q_frames":0,"unannotated_frames":0})
    train=np.concatenate([arrays[r["key"]+"_"+feature] for r in records if r["split"]=="train"])
    normalization={feature:{"mean":train.mean(0,dtype=np.float64).astype(np.float32).tolist(),
                           "std":train.std(0,dtype=np.float64).clip(1e-6).astype(np.float32).tolist()}}
    meta={"source":"User-supplied original 2017 ARK/LAB","split":"Internal train/dev/test from labeled train.ark; provided test.ark remains for inference.",
          "seed":seed,"feature":feature,"records":records,"normalization":normalization,
          "split_counts":dict(collections.Counter(r["split"] for r in records)),
          "split_speakers":{s:sorted({r["speaker"] for r in records if r["split"]==s}) for s in ["train","dev","test"]}}
    np.savez_compressed(out/"features.npz",**arrays);(out/"data.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(json.dumps({"utterances":len(records),"speakers":len(speakers),"split_counts":meta["split_counts"]}))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data_root");p.add_argument("--output",default=str(ROOT/"original-data"))
    p.add_argument("--feature",choices=["mfcc","fbank"],default="mfcc")
    a=p.parse_args();prepare(a.data_root,a.output,a.feature)
