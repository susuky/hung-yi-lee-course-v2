"""2017 three-argument caption entry point; also reads the 2018 ID location."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from core import ROOT,S2VT,text_from_ids

DEFAULT_CHECKPOINT=ROOT/"results/s2vt-attention-200-old/best.pt"

def read_ids(path):
    return [line.strip() for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]

def load_model(checkpoint):
    checkpoint=torch.load(checkpoint,map_location="cpu",weights_only=True)
    model=S2VT(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"]);model.eval()
    return model,checkpoint

@torch.no_grad()
def caption_ids(model,checkpoint,feature_dir,ids,batch_size=16,beam_width=1,length_alpha=0.):
    feature_dir=Path(feature_dir);rows=[]
    for start in range(0,len(ids),batch_size):
        batch_ids=ids[start:start+batch_size]
        video=torch.from_numpy(np.stack([np.load(feature_dir/(item+".npy")).astype(np.float32) for item in batch_ids]))
        if beam_width==1:
            tokens,_,_=model.greedy(video,checkpoint["max_words"])
            captions=[text_from_ids(x.tolist(),checkpoint["vocabulary"]) for x in tokens]
        else:
            captions=[]
            for item in video:
                tokens,_,_=model.beam(item[None],width=beam_width,max_words=checkpoint["max_words"],length_alpha=length_alpha)
                captions.append(text_from_ids(tokens,checkpoint["vocabulary"]))
        rows.extend({"id":item,"prediction":caption} for item,caption in zip(batch_ids,captions))
    return rows

def write_captions(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8",newline="") as f:
        for row in rows:f.write(row["id"]+","+row["prediction"]+"\n")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("data_root");p.add_argument("test_output");p.add_argument("peer_output")
    p.add_argument("--checkpoint",default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--batch-size",type=int,default=16);p.add_argument("--threads",type=int,default=2)
    p.add_argument("--beam-width",type=int,default=1);p.add_argument("--length-alpha",type=float,default=0.)
    a=p.parse_args();torch.set_num_threads(a.threads);root=Path(a.data_root)
    model,checkpoint=load_model(a.checkpoint)
    test_ids=root/"testing_id.txt"
    if not test_ids.exists():test_ids=root/"testing_data/id.txt"
    outputs={}
    for name,ids_path,feature_path,output in [
        ("test",test_ids,root/"testing_data/feat",a.test_output),
        ("peer",root/"peer_review_id.txt",root/"peer_review/feat",a.peer_output)]:
        rows=caption_ids(model,checkpoint,feature_path,read_ids(ids_path),a.batch_size,a.beam_width,a.length_alpha)
        write_captions(output,rows);outputs[name]={"videos":len(rows),"output":str(output)}
    print(json.dumps({"checkpoint_epoch":checkpoint["epoch"],"attention":model.use_attention,
                      "beam_width":a.beam_width,"length_alpha":a.length_alpha,"outputs":outputs},ensure_ascii=False))

if __name__=="__main__":main()
