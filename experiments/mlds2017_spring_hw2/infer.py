import argparse,json,time
from pathlib import Path
from core import ROOT,load_data,load_features,restored_model,greedy_captions,beam_caption

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("testing_id_file");ap.add_argument("feature_path")
    ap.add_argument("--model",choices=["s2vt","attention"],default="attention")
    ap.add_argument("--beam",type=int,default=1);ap.add_argument("--alpha",type=float,default=0.)
    ap.add_argument("--output",default=str(ROOT/"output.json"))
    args=ap.parse_args();start=time.time()
    ids=[x.strip() for x in Path(args.testing_id_file).read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    features=load_features(ids,args.feature_path)
    data=load_data();model=restored_model(args.model)
    if args.beam==1:
        captions,_,_=greedy_captions(model,features,data["vocab"])
    else:
        captions=[beam_caption(model,x,data["vocab"],width=args.beam,alpha=args.alpha)["caption"] for x in features]
    out=[{"caption":caption,"id":video} for video,caption in zip(ids,captions)]
    Path(args.output).write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"videos":len(out),"model":args.model,"beam":args.beam,"output":args.output,"seconds":round(time.time()-start,3)}))
    return out

if __name__=="__main__":main()
