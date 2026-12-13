"""Predict an original-format test.ark without any test labels."""
from pathlib import Path
import argparse,csv
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from core import ROOT,PhoneModel,read_ark,read_maps,clean_phones,mode_filter

def predict(data_root,output,checkpoint,batch_size=8):
    torch.set_num_threads(2)
    saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
    config=saved["config"];model=PhoneModel(config["feature_dim"],config["architecture"],config["hidden"],config["classes"])
    model.load_state_dict(saved["state_dict"]);model.eval()
    phones,reduction,char=read_maps();feature=config["feature"]
    mean=np.asarray(saved["normalization"]["mean"],dtype=np.float32)
    std=np.asarray(saved["normalization"]["std"],dtype=np.float32)
    records=read_ark(Path(data_root)/feature/"test.ark")
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("w",newline="",encoding="utf-8") as stream,torch.no_grad():
        writer=csv.writer(stream);writer.writerow(["id","phone_sequence"])
        for offset in range(0,len(records),batch_size):
            batch=records[offset:offset+batch_size]
            x=[torch.from_numpy((r["x"]-mean)/std) for r in batch]
            lengths=torch.tensor([len(a) for a in x],dtype=torch.int64)
            predictions=model(pad_sequence(x,batch_first=True),lengths).argmax(-1)
            for i,r in enumerate(batch):
                mapped=[reduction[phones[v]] for v in predictions[i,:lengths[i]].tolist()]
                decoded=clean_phones(mode_filter(mapped,saved.get("smoothing_window",1)),reduction)
                writer.writerow([r["id"],"".join(char[p] for p in decoded)])
    print(f"Wrote {len(records)} utterances to {output}")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data_root");p.add_argument("output")
    p.add_argument("--checkpoint",default=str(ROOT/"results/rnn-mfcc/best.pt"))
    a=p.parse_args();predict(a.data_root,a.output,a.checkpoint)
