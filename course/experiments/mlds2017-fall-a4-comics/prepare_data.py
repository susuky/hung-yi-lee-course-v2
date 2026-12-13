"""Prepare the original 2017 Fall A4 data and a reproducible train/validation split."""
from pathlib import Path
import argparse,csv,collections,json,tarfile,urllib.request,shutil,time
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
HAIR=["aqua","black","blonde","blue","brown","gray","green","orange","pink","purple","red","white"]
EYES=["aqua","black","blue","brown","gray","green","orange","pink","purple","red","yellow"]
FILES={"faces.tar.gz":"1UKApRnqpepFgm9vb8JeqhDvejpqX-tas","tags_clean.csv":"1tKNnAFToqwytTp62x4nWuPRvZhy5-TRa","sample_testing_text.txt":"1zgl92KOCK9hfjbxUAn72KxrQVU1Lwzwk"}

def download(source):
    source=Path(source);source.mkdir(parents=True,exist_ok=True)
    for name,file_id in FILES.items():
        target=source/name
        if target.exists():continue
        url="https://drive.usercontent.google.com/download?id="+file_id+"&export=download&confirm=t"
        with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0"}),timeout=60) as response,target.open("wb") as output:
            shutil.copyfileobj(response,output,1024*1024)
        print("Downloaded",name,target.stat().st_size,flush=True)

def parse_tags(path):
    selected=[];counts=collections.Counter();raw=[]
    with Path(path).open(encoding="utf-8",newline="") as f:
        for image_id,text in csv.reader(f):
            raw.append((image_id,text))
            tags=[part.rsplit(":",1)[0].strip() for part in text.split("\t") if part.strip()]
            h=[x for x in HAIR if x+" hair" in tags]
            e=[x for x in EYES if x+" eyes" in tags]
            counts[f"{len(h)} hair / {len(e)} eyes"]+=1
            if len(h)==1 and len(e)==1:
                selected.append({"id":image_id,"hair":h[0],"eyes":e[0],"labels":[HAIR.index(h[0]),EYES.index(e[0])],"description":h[0]+" hair "+e[0]+" eyes"})
    return raw,selected,dict(counts)

def prepare(source,out=None):
    start=time.perf_counter();source=Path(source);out=Path(out) if out else ROOT/"data";out.mkdir(parents=True,exist_ok=True)
    raw,rows,status=parse_tags(source/"tags_clean.csv")
    lookup={r["id"]:i for i,r in enumerate(rows)}
    arrays=np.empty((len(rows),3,64,64),dtype=np.uint8)
    native=collections.Counter();modes=collections.Counter();source_ids=set()
    preview=out/"preview";preview.mkdir(exist_ok=True)
    chosen={rows[i]["id"] for i in np.linspace(0,len(rows)-1,48,dtype=int)}
    chosen.update(str(i) for i in [0,1,2,3,4,39,15823])
    with tarfile.open(source/"faces.tar.gz","r|gz") as archive:
        for member in archive:
            if not member.isfile():continue
            image_id=Path(member.name).stem;source_ids.add(image_id)
            if image_id not in lookup and image_id not in chosen:continue
            with archive.extractfile(member) as stream:
                image=Image.open(stream);image.load()
            native[str(image.size)]+=1;modes[image.mode]+=1
            if image_id in chosen:image.save(preview/(image_id+".jpg"),quality=95)
            if image_id in lookup:
                arrays[lookup[image_id]]=np.asarray(image.convert("RGB").resize((64,64),Image.Resampling.BILINEAR)).transpose(2,0,1)
    assert all(r["id"] in source_ids for r in rows)
    split=np.random.default_rng(20171214).permutation(len(rows));val_count=round(len(rows)*0.1)
    val_idx=np.sort(split[:val_count]);train_idx=np.sort(split[val_count:])
    np.save(out/"images.npy",arrays)
    np.savez(out/"split.npz",train=train_idx,val=val_idx)
    (out/"manifest-full.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
    shutil.copyfile(source/"sample_testing_text.txt",ROOT/"sample_testing_text.txt")
    shutil.copyfile(source/"tags_clean.csv",out/"tags_clean.csv")
    pair=collections.Counter((r["hair"],r["eyes"]) for r in rows)
    profile={"source_rows":len(raw),"source_image_count":len(source_ids),"selected_count":len(rows),"train_count":len(train_idx),"val_count":len(val_idx),"split_seed":20171214,"status_counts":status,"native_dimensions_of_decoded_images":dict(native),"native_modes_of_decoded_images":dict(modes),"decoded_image_count":sum(native.values()),"preview_ids":sorted(chosen,key=int),"all_csv_ids_have_images":all(r[0] in source_ids for r in raw),"hair_order":HAIR,"eye_order":EYES,"pair_counts":[{"hair":h,"eyes":e,"count":n} for (h,e),n in sorted(pair.items())],"preprocessing":"RGB, Pillow bilinear resize to 64x64; uint8 cache; each training batch converted to float32 and scaled x/127.5-1","elapsed_seconds":time.perf_counter()-start}
    (out/"profile.json").write_text(json.dumps(profile,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in profile.items() if k not in ["pair_counts","status_counts"]},ensure_ascii=False,indent=2))
    return profile

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,default=ROOT/"original-data");p.add_argument("--download",action="store_true");p.add_argument("--out",type=Path);a=p.parse_args()
    if a.download:download(a.source)
    prepare(a.source,a.out)
