"""Write the three CSV interfaces from the matching phone map and model."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from acoustic_lab import read_ark,read_labels,group_rows,context,predict_mlp,fast_viterbi,sequence_chars,read_maps,joint_feature

def frame_csv(ark,model,config,out,decision="map-argmax48"):
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    p=dict(np.load(model));cfg=json.loads(Path(config).read_text(encoding="utf-8"))["config"];records=group_rows(read_ark(ark))
    m,a,b=read_maps();by={r["index"]:r["phone"] for r in b};rows=[];labels39=sorted(set(m.values()))
    for r in records:
        x=(context(r["x"],cfg["radius"])-p["mean"])/p["std"];prob=predict_mlp(p,x)[-1]
        if decision=="marginal39":
            pooled=np.zeros((len(x),len(labels39)))
            for k in range(48):pooled[:,labels39.index(m[by[k]])]+=prob[:,k]
            predictions=[labels39[k] for k in pooled.argmax(1)]
        else:predictions=[m[by[int(k)]] for k in prob.argmax(1)]
        rows.extend(zip(r["frame_ids"],predictions))
    with Path(out).open("w",newline="",encoding="utf-8") as f:w=csv.writer(f);w.writerow(["Id","Prediction"]);w.writerows(rows)
    return {"rows":len(rows),"output":str(out),"decision":decision}

def feature_csv(ark,labels,utterance,out,version="a"):
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    records=group_rows(read_ark(ark),read_labels(labels));r=next(r for r in records if r["id"]==utterance);_,a,b=read_maps()
    if version=="a":
        aidx={q["phone"]:q["index"] for q in a};bphone={q["index"]:q["phone"] for q in b};y=[aidx[bphone[int(k)]] for k in r["y"]]
    else:y=r["y"]
    feature,emission,transition=joint_feature(r["x"],y,48)
    with Path(out).open("w",newline="",encoding="utf-8") as f:w=csv.writer(f);w.writerow(["id","feature"]);w.writerows((f"{utterance}_{j}",format(v,".17g")) for j,v in enumerate(feature))
    return {"utterance":utterance,"dimension":len(feature),"frames":len(y),"transition_count":int(transition.sum()),"map":version,"output":str(out)}

def sequence_csv(ark,model,out):
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    p=np.load(model);w=p["weights"];D=len(p["mean"]);W=w[:48*D].reshape(48,D);A=w[48*D:].reshape(48,48);rows=[]
    for r in group_rows(read_ark(ark)):
        x=(r["x"]-p["mean"])/p["std"];y,score=fast_viterbi(x@W.T,A);rows.append((r["id"],sequence_chars(y)))
    with Path(out).open("w",newline="",encoding="utf-8") as f:w=csv.writer(f);w.writerow(["id","phone_sequence"]);w.writerows(rows)
    return {"rows":len(rows),"output":str(out)}
if __name__=="__main__":
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest="command",required=True)
    p=sub.add_parser("frames");p.add_argument("--ark",required=True);p.add_argument("--model",required=True);p.add_argument("--config",required=True);p.add_argument("--out",required=True);p.add_argument("--decision",choices=["map-argmax48","marginal39"],default="map-argmax48")
    p=sub.add_parser("features");p.add_argument("--ark",required=True);p.add_argument("--labels",required=True);p.add_argument("--utterance",required=True);p.add_argument("--out",required=True);p.add_argument("--version",choices=["a","b"],default="a")
    p=sub.add_parser("sequence");p.add_argument("--ark",required=True);p.add_argument("--model",required=True);p.add_argument("--out",required=True)
    a=vars(ap.parse_args());cmd=a.pop("command");print(json.dumps({"frames":frame_csv,"features":feature_csv,"sequence":sequence_csv}[cmd](**a),ensure_ascii=False))
