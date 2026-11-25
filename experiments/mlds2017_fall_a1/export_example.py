"""Export real sample features in the original ARK/LAB layout for the CLI walkthrough."""
from pathlib import Path
import csv,json,shutil
import numpy as np
from core import ROOT,read_maps,read_ark

def export(output=ROOT/"example_ark"):
    output=Path(output)
    meta=json.loads((ROOT/"data/data.json").read_text())
    with np.load(ROOT/"data/features.npz") as z:arrays={k:z[k] for k in z.files}
    phones,_,_=read_maps()
    selected=[];speakers=set()
    for r in meta["records"]:
        if r["split"]=="train" and r["q_frames"]==0 and r["unannotated_frames"]==0 and r["speaker"] not in speakers:
            selected.append(r);speakers.add(r["speaker"])
            if len(selected)==3:break
    test=[r for r in meta["records"] if r["split"]=="test"]
    for feature in ["mfcc","fbank"]:
        (output/feature).mkdir(parents=True,exist_ok=True)
        for split,records in [("train",selected),("test",test)]:
            rows=[]
            for r in records:
                x=arrays[r["key"]+"_"+feature]
                rows.extend((f'{r["id"]}_{i+1}',row) for i,row in enumerate(x))
            rows.sort(key=lambda row:row[0])
            with (output/feature/(split+".ark")).open("w",encoding="utf-8",newline="\n") as stream:
                for frame_id,row in rows:stream.write(frame_id+" "+" ".join(format(float(v),".9g") for v in row)+"\n")
    (output/"label").mkdir(exist_ok=True)
    labels=[(f'{r["id"]}_{i+1}',phones[int(v)]) for r in selected for i,v in enumerate(arrays[r["key"]+"_y"])]
    with (output/"label/train.lab").open("w",encoding="utf-8",newline="") as stream:csv.writer(stream).writerows(reversed(labels))
    (output/"phones").mkdir(exist_ok=True)
    shutil.copy2(ROOT/"maps/48_39.map",output/"phones/48_39.map")
    shutil.copy2(ROOT/"maps/48phone_char.map",output/"48phone_char.map")
    parsed=read_ark(output/"mfcc/train.ark",output/"label/train.lab")
    by_id={r["id"]:r for r in selected}
    for record in parsed:
        source=by_id[record["id"]]
        assert np.array_equal(record["x"],arrays[source["key"]+"_mfcc"])
        assert record["labels"]==[phones[int(v)] for v in arrays[source["key"]+"_y"]]
    report={"source":"Actual features from the companion NLTK TIMIT sample",
        "train_ids":[r["id"] for r in selected],"train_speakers":sorted(speakers),
        "train_frames":sum(r["frames"] for r in selected),"test_ids":[r["id"] for r in test],
        "test_frames":sum(r["frames"] for r in test),"feature_row_order":"lexicographic frame ID",
        "label_row_order":"reverse of natural source order","purpose":"Run the real ARK/LAB reader, train/dev/test splitter and submission interface."}
    (output/"example.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report),flush=True)
if __name__=="__main__":export()
