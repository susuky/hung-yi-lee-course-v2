"""Generate five 64x64 JPEGs for each original A4 test line."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from PIL import Image
import torch
from models import Generator,NOISE_DIM,encode_labels,parse_description
ROOT=Path(__file__).resolve().parent

def read_prompts(path):
    rows=[]
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        for line,row in enumerate(csv.reader(f),1):
            if not row:continue
            if len(row)!=2 or not row[0].strip().isdigit():
                raise ValueError(f"Line {line}: expected numeric ID,description")
            rid=str(int(row[0]));description=row[1].strip()
            rows.append((rid,description,parse_description(description)))
    if len({r[0] for r in rows})!=len(rows):
        raise ValueError("Prompt IDs must be distinct")
    return rows

def generate(testing_text,checkpoint=None,out=None,seed=20171231,per_text=5):
    checkpoint=Path(checkpoint) if checkpoint else ROOT/"outputs/mismatch.pt"
    out=Path(out) if out else ROOT/"samples";out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    g=Generator(base=state.get("base",16));g.load_state_dict(state["generator"]);g.eval()
    rows=read_prompts(testing_text)
    z=torch.randn(per_text,NOISE_DIM,generator=torch.Generator().manual_seed(seed))
    records=[]
    with torch.no_grad():
        for rid,description,pair in rows:
            c=encode_labels(torch.tensor([pair]*per_text));fake=g(z,c)
            pixels=((fake.clamp(-1,1)+1)*127.5).round().byte().permute(0,2,3,1).numpy()
            for j,arr in enumerate(pixels,1):
                path=out/f"sample_{rid}_{j}.jpg"
                Image.fromarray(arr).save(path,quality=95)
                records.append({"id":rid,"description":description,"sample":j,"path":path.name})
    result={"checkpoint":checkpoint.name,"branch":state["branch"],"training_steps":state["steps"],
            "seed":seed,"same_noise_across_prompts":True,"image_shape":[64,64,3],
            "files":records}
    (out/"generation.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("testing_text",type=Path)
    p.add_argument("--checkpoint",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--seed",type=int,default=20171231);p.add_argument("--per-text",type=int,default=5)
    a=p.parse_args();r=generate(a.testing_text,a.checkpoint,a.out,a.seed,a.per_text)
    print(json.dumps({"images":len(r["files"]),"branch":r["branch"],"seed":r["seed"]}))
