"""Recompute the saved support-order comparison from selected checkpoints."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from train_test_rnn2019 import OUT, MemoryHead, assign, load_data, read_eval_tapes, make_input, slice_tape

def main(destination):
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    embeddings,_=load_data()
    tapes=read_eval_tapes()
    report={split+"_target_counts":np.bincount(tapes[split]["target"],minlength=5).tolist()
            for split in ("dev","test")}
    arrays={}
    sample=slice_tape(tapes["test"],slice(0,20))
    for method in ("attention","snail"):
        saved=np.load(OUT/f"{method}-seed-17.npz")
        model=MemoryHead(method,17)
        assign(model,saved["selected_parameters"])
        values={}
        for condition,name in (("normal","normal"),("reverse","reversed")):
            x,_=make_input(embeddings,sample,5,condition)
            with torch.no_grad():
                logits,trace=model(x,trace=True)
            values[name]=(trace["block0_read"][:,-1].numpy(),logits[:,-1].numpy())
            arrays[method+"_first_read_"+name]=values[name][0]
            arrays[method+"_final_"+name]=values[name][1]
        normal,reversed_=values["normal"],values["reversed"]
        report[method]={
            "first_attention_query_read_max_diff":float(np.abs(normal[0]-reversed_[0]).max()),
            "final_query_logits_max_diff":float(np.abs(normal[1]-reversed_[1]).max()),
            "normal_predictions":normal[1].argmax(-1).tolist(),
            "reversed_predictions":reversed_[1].argmax(-1).tolist()
        }
    for method in ("lstm","tc"):
        d=np.load(OUT/f"{method}-seed-17-diagnostics.npz")
        predicted=d["5shot_query_only_logits"].argmax(-1)
        report[method+"_query_only_prediction_counts"]=np.bincount(predicted,minlength=5).tolist()
    np.savez_compressed(destination/"order-followup.npz",**arrays)
    (destination/"order-followup.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False))
    return report,arrays

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=OUT)
    main(parser.parse_args().output)
