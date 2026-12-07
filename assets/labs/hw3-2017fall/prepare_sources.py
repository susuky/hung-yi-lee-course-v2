"""Read the preserved source files and reconstruct the complete pixel dataset."""
from pathlib import Path
import argparse,csv,io,json,pickle,zipfile
import numpy as np
LAB=Path(__file__).resolve().parent
ROOT=LAB.parents[2]
SOURCE=ROOT/"sources/datasets/ml2017-fall-hw3"

class DataOnlyUnpickler(pickle.Unpickler):
 def find_class(self,module,name):
  raise pickle.UnpicklingError("The TA file is a plain list of pixel strings; no classes are needed.")

def prepare(export_csv=False):
 with zipfile.ZipFile(SOURCE/"fer2013-original.csv.zip") as archive:
  member=next(n for n in archive.namelist() if n.endswith("fer2013.csv"))
  with archive.open(member) as file:
   rows=list(csv.DictReader(io.TextIOWrapper(file,encoding="utf-8-sig")))
 pixels=np.stack([np.fromstring(r["pixels"],sep=" ",dtype=np.uint8).reshape(48,48) for r in rows])
 labels=np.array([int(r["emotion"]) for r in rows],dtype=np.int64)
 usage=np.array([r["Usage"] for r in rows]);ix=np.flatnonzero(usage=="Training")
 with (SOURCE/"ta-train_pixels.pkl").open("rb") as f:
  ta=DataOnlyUnpickler(f,encoding="latin1").load()
 different=[]
 for i,text in enumerate(ta):
  if isinstance(text,bytes):text=text.decode("ascii")
  values=np.fromstring(text,sep=" ",dtype=np.uint8)
  if not np.array_equal(values,pixels[ix[i]].ravel()):different.append(i)
 report={"source_rows":len(rows),"ta_rows":len(ta),"compared_values":len(ta)*2304,
         "same_training_length":len(ta)==len(ix),"different_rows":different,
         "class_counts":{k:np.bincount(labels[usage==k],minlength=7).tolist() for k in np.unique(usage)}}
 if len(ta)!=len(ix) or different:raise ValueError(report)
 target=SOURCE/"fer2013-pixels-labels.npz"
 np.savez_compressed(target,pixels=pixels,labels=labels,usage=usage,original_row=np.arange(len(rows)))
 (LAB/"source-data-report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 if export_csv:
  folder=LAB/"csv-data";folder.mkdir(exist_ok=True)
  for name,indices,labeled in [("train.csv",ix,True),("fer-heldout.csv",np.flatnonzero(usage!="Training"),False)]:
   with (folder/name).open("w",encoding="utf-8",newline="") as f:
    w=csv.writer(f);w.writerow(["label" if labeled else "id","feature"])
    for j in indices:w.writerow([int(labels[j]) if labeled else int(j)," ".join(map(str,pixels[j].ravel()))])
 print(json.dumps(report),flush=True)
 return report

if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--export-csv",action="store_true");args=p.parse_args()
 prepare(args.export_csv)
