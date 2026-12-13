"""Five companion examples using the original two-argument special entry."""
from pathlib import Path
import argparse,json
import torch
from core import ROOT
from predict import DEFAULT_CHECKPOINT,read_ids,load_model,caption_ids,write_captions

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data_root");p.add_argument("output")
    p.add_argument("--checkpoint",default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--ids",default=str(ROOT/"special_id.txt"))
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args();torch.set_num_threads(a.threads)
    model,checkpoint=load_model(a.checkpoint);ids=read_ids(a.ids)
    rows=caption_ids(model,checkpoint,Path(a.data_root)/"testing_data/feat",ids)
    write_captions(a.output,rows)
    print(json.dumps({"videos":len(rows),"ids":ids,"checkpoint_epoch":checkpoint["epoch"],"output":a.output}))
