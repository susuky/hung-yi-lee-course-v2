from pathlib import Path
import argparse, json
from hw1_examples import build,load_data,LAB
from hw1_core import read_map,train_files,save_json

def run(out_dir,data=None,train=True):
    d=data or load_data();out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    fixed=build(out/"fixed",d)
    result={"fixed":fixed,"training":None}
    if train:
        toy=out/"toy-data";toy.mkdir(exist_ok=True)
        for split,q in d["toy_dataset"].items():
            if split=="classes":continue
            (toy/(split+".ark")).write_text("".join(fid+" "+" ".join(format(v,".17g") for v in x)+"\n" for fid,x in zip(q["ids"],q["x"])),encoding="utf-8")
            if "labels" in q:
                (toy/(split+".lab")).write_text("".join(fid+","+y+"\n" for fid,y in zip(q["ids"],q["labels"])),encoding="utf-8")
        result["training"]=train_files(toy,out/"training",d["toy_training"],d["toy_dataset"]["classes"],dict(read_map(LAB/"maps/48_39.map")))
    return result
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--data",type=Path);ap.add_argument("--out",type=Path,default=LAB/"runs/manual");ap.add_argument("--fixed-only",action="store_true")
    a=ap.parse_args();r=run(a.out,load_data(a.data),not a.fixed_only)
    print("FIXED",len(r["fixed"]["groups"]))
    if r["training"]:print("TRAINING",len(r["training"]["updates"]),"updates","best epoch",r["training"]["selected_epoch"])
