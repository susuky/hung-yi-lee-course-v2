"""Run the complete teaching experiment, or redraw its recorded measurements."""
from pathlib import Path
import argparse,json
from mechanics import run_mechanics
from nas import prepare_data,run_nas
from plots import draw_all
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials",type=int,default=48)
    parser.add_argument("--child-epochs",type=int,default=12)
    parser.add_argument("--controller-lr",type=float,default=.01)
    parser.add_argument("--output",type=Path,default=Path("results"))
    parser.add_argument("--figures",type=Path,default=Path("figures"))
    parser.add_argument("--plots-only",action="store_true")
    args=parser.parse_args()
    data=Path(__file__).resolve().parent/"data"/"digits-split.npz"
    if not args.plots_only:
        if not data.exists():print(prepare_data(data),flush=True)
        run_mechanics(args.output)
        run_nas(data,args.output,args.trials,args.child_epochs,args.controller_lr)
    names=draw_all(args.output,args.figures)
    record=json.loads((args.output/"nas.json").read_text(encoding="utf-8"))
    best=record["selected"]
    print(json.dumps({"figures":names,"selected":{k:best[k] for k in ["trial","architecture","dev_correct","dev_count","test_correct","test_count"]}},ensure_ascii=False))
if __name__=="__main__":main()
