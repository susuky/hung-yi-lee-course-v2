"""Offline numerical checks for the Caffe reference units (Python standard library).
Run: python caffe-reference-check.py
Compare: python caffe-reference-check.py --without-weight-decay
Compare: python caffe-reference-check.py --bias-lr 1
Initializers: python caffe-reference-check.py --fillers
"""
import argparse,csv,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def update_report(weight_decay=0.0005,bias_lr=2):
    with (ROOT/"first-update.csv").open(encoding="utf8",newline="") as handle:
        rows=list(csv.DictReader(handle))
    errors=[];by_blob={};largest_update=largest_after=0.0;zero_gradient_changed=0
    for row in rows:
        before,raw,actual,after=[float(row[k]) for k in ["before","raw_gradient","actual_update","after"]]
        # compact/network.prototxt: all blobs decay_mult=1; bias lr_mult=2.
        multiplier=bias_lr if row["blob"].endswith(".1") else 1
        regularizer=weight_decay*before
        predicted_update=0.01*multiplier*(raw+regularizer) # first step: momentum history is zero
        predicted_after=before-predicted_update
        eu=abs(predicted_update-actual);ea=abs(predicted_after-after)
        largest_update=max(largest_update,eu);largest_after=max(largest_after,ea)
        passed=eu<=1e-8 and ea<=1e-7
        group=by_blob.setdefault(row["blob"],{"rows":0,"mismatches":0})
        group["rows"]+=1;group["mismatches"]+=not passed
        if raw==0 and actual!=0:zero_gradient_changed+=1
        if not passed:errors.append({"blob":row["blob"],"coordinate":row["coordinate"],
            "predicted_update":predicted_update,"recorded_update":actual,
            "update_error":eu,"after_error":ea})
    return {"rows":len(rows),"weight_decay":weight_decay,"bias_lr_mult":bias_lr,
            "decay_mult_all_blobs":1,"initial_momentum_history":0,
            "mismatches":len(errors),"max_update_error":largest_update,"max_after_error":largest_after,
            "zero_raw_gradient_but_changed":zero_gradient_changed,"by_blob":by_blob,"first_errors":errors[:5]}

def filler_report():
    groups={}
    with (ROOT/"fillers.csv").open(encoding="utf8",newline="") as handle:
        for row in csv.DictReader(handle):groups.setdefault(row["filler"],[]).append(float(row["value"]))
    rows=[]
    for name,values in groups.items():
        mean=sum(values)/len(values)
        variance=sum((x-mean)**2 for x in values)/len(values)
        if name=="gaussian":theory=0.0001;bound=None
        else:
            n={"fan_in":20,"fan_out":30,"average":25}[name.split("-",1)[1]]
            theory=(1 if name.startswith("xavier") else 2)/n
            bound=math.sqrt(3/n) if name.startswith("xavier") else None
        rows.append({"filler":name,"count":len(values),"mean":mean,"population_variance":variance,
                     "theoretical_variance":theory,"relative_variance_difference":variance/theory-1,
                     "uniform_bound":bound,"max_absolute_value":max(map(abs,values))})
    return {"seed":771,"matrix_shape":[30,20],"results":rows}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--without-weight-decay",action="store_true")
    parser.add_argument("--bias-lr",type=float,default=2)
    parser.add_argument("--fillers",action="store_true")
    args=parser.parse_args()
    report=filler_report() if args.fillers else update_report(0 if args.without_weight_decay else 0.0005,args.bias_lr)
    print(json.dumps(report,ensure_ascii=False,indent=2))
