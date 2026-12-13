"""Generate five 64x64 JPEGs for each original test-file ID."""
from pathlib import Path
import argparse,csv,json,time
import numpy as np
import torch
from PIL import Image
from models import Generator,parse_description,encode_labels,NOISE_DIM

ROOT=Path(__file__).resolve().parent

def generate(testing_file, output_dir=None, model_file=None, seed=700):
    start=time.perf_counter()
    output_dir=Path(output_dir) if output_dir else ROOT/"samples"
    model_file=Path(model_file) if model_file else ROOT/"outputs/mismatch.pt"
    records=[]
    with Path(testing_file).open(encoding="utf-8-sig",newline="") as handle:
        for row in csv.reader(handle):
            if row:
                text_id,description=row
                records.append((text_id,description,parse_description(description)))
    state=torch.load(model_file,map_location="cpu",weights_only=True)
    model=Generator(base=state["base"]).eval()
    model.load_state_dict(state["generator"])
    torch.set_num_threads(2)
    shared_z=torch.randn(5,NOISE_DIM,generator=torch.Generator().manual_seed(seed))
    output_dir.mkdir(parents=True,exist_ok=True)
    files=[]
    with torch.inference_mode():
        for text_id,description,label in records:
            conditions=encode_labels(torch.tensor([label]*5))
            generated=model(shared_z,conditions)
            pixels=((generated.clamp(-1,1)+1)*127.5).round().byte().permute(0,2,3,1).numpy()
            for sample_id,array in enumerate(pixels,start=1):
                target=output_dir/f"sample_{text_id}_{sample_id}.jpg"
                Image.fromarray(array).save(target,quality=95,subsampling=0)
                files.append({"id":text_id,"sample_id":sample_id,"description":description,"file":target.name})
    return {"branch":state["branch"],"seed":seed,"text_count":len(records),"image_count":len(files),"size":[64,64],"elapsed_seconds":time.perf_counter()-start,"files":files}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("testing_file",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--seed",type=int,default=700)
    args=parser.parse_args()
    print(json.dumps(generate(args.testing_file,args.output,args.model,args.seed),indent=2))
