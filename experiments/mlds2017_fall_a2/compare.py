"""Compare model-selection metrics and decoding rules on the same 100 videos."""
from pathlib import Path
import argparse,collections,json,time
import numpy as np
import torch
from core import ROOT,bleu1,old_bleu1
from predict import load_model,caption_ids
from analysis import summarize

CHECKPOINTS={
 "s2vt-40-new":"s2vt/best.pt",
 "attention-40-new":"s2vt-attention/best.pt",
 "s2vt-200-old":"s2vt-200-old/best.pt",
 "attention-200-old":"s2vt-attention-200-old/best.pt",
 "s2vt-200-new":"s2vt-200-old/best-new.pt",
 "attention-200-new":"s2vt-attention-200-old/best-new.pt",
}
def score_rows(rows,references):
    for row in rows:
        row["references"]=references[row["id"]]
        row["bleu1_new"]=bleu1(row["prediction"],row["references"])
        row["bleu1_old"]=old_bleu1(row["prediction"],row["references"])
    return {**summarize(rows),"rows":rows}

def run(args):
    torch.set_num_threads(args.threads)
    meta=json.loads((ROOT/"data/data.json").read_text(encoding="utf-8"))
    records=[r for r in meta["records"] if r["split"]=="test"]
    ids=[r["id"] for r in records];references={r["id"]:r["caption"] for r in records}
    result={"source_version":meta["source_version"],"selection_data":"150 development videos",
            "test_videos":len(ids),"checkpoints":{},"decoding":{}}
    for name in args.models:
        path=ROOT/"results"/CHECKPOINTS[name]
        model,checkpoint=load_model(path);start=time.perf_counter()
        scored=score_rows(caption_ids(model,checkpoint,Path(args.data_root)/"testing_data/feat",ids),references)
        result["checkpoints"][name]={"checkpoint":CHECKPOINTS[name],"epoch":checkpoint["epoch"],
                "config":checkpoint["config"],"seconds":time.perf_counter()-start,**scored}
        print(json.dumps({"model":name,"epoch":checkpoint["epoch"],**{k:v for k,v in scored.items() if k!="rows"}},ensure_ascii=False),flush=True)
    model,checkpoint=load_model(ROOT/"results"/CHECKPOINTS[args.decode_model])
    for width,alpha in [(1,0.),(3,0.),(3,.7)]:
        start=time.perf_counter()
        scored=score_rows(caption_ids(model,checkpoint,Path(args.data_root)/"testing_data/feat",ids,
                           beam_width=width,length_alpha=alpha),references)
        key="greedy" if width==1 else f"beam{width}-alpha{alpha:g}"
        result["decoding"][key]={"model":args.decode_model,"epoch":checkpoint["epoch"],
                "beam_width":width,"length_alpha":alpha,"seconds":time.perf_counter()-start,**scored}
        print(json.dumps({"decoding":key,**{k:v for k,v in scored.items() if k!="rows"}},ensure_ascii=False),flush=True)
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"output":str(out)}),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data-root",default=str(ROOT/"example_data"))
    p.add_argument("--models",nargs="+",choices=list(CHECKPOINTS),default=list(CHECKPOINTS))
    p.add_argument("--decode-model",choices=list(CHECKPOINTS),default="attention-200-old")
    p.add_argument("--output",default=str(ROOT/"results/comparison.json"));p.add_argument("--threads",type=int,default=2)
    run(p.parse_args())
