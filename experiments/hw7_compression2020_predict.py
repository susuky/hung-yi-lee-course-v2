"""Load an HW7 StudentNet parameter file and write the original two-column prediction CSV."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from PIL import Image
import torch
import hw7_compression2020 as h
from hw7_compression2020_codec import decode
def classify(weights,fmt,width,folder,output):
    model=h.StudentNet(width_mult=width)
    model.load_state_dict(decode(weights,fmt));model.eval()
    paths=sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png"})
    predictions=[]
    for start in range(0,len(paths),16):
        arrays=[]
        for path in paths[start:start+16]:
            with Image.open(path) as source:
                im=source.convert("RGB");w,hh=im.size
                left=round((w-256)/2);top=round((hh-256)/2)
                im=im.crop((left,top,left+256,top+256))
                arrays.append(np.array(im).transpose(2,0,1))
        x=torch.from_numpy(np.stack(arrays)).float()/255
        with torch.no_grad():predictions.extend(model(x).argmax(1).tolist())
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f);writer.writerow(["Id","Category"]);writer.writerows(enumerate(predictions))
    return {"count":len(paths),"file_bytes":Path(weights).stat().st_size,"format":fmt,"width":width,"output":str(output),"file_order":"lexicographic filename order","filenames":[p.name for p in paths],"predictions":predictions}
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--weights",required=True);p.add_argument("--format",required=True,choices=["torch32","fp16","uint8","uint7-in-byte","packed4"])
    p.add_argument("--width",type=float,required=True);p.add_argument("--images",required=True);p.add_argument("--output",required=True)
    a=p.parse_args()
    print(json.dumps(classify(a.weights,a.format,a.width,a.images,a.output),ensure_ascii=False))
