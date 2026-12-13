"""Rebuild the Caffe examples from editable input JSON with the historical engine."""
from pathlib import Path
import argparse,json,os,time
import caffe
from caffe_support import save_json
from caffe_group_layers import run_layers
from caffe_group_layers_more import run_layers_more
from caffe_group_solvers import run_solvers
from caffe_group_deployment import run_deployment
LAB=Path(__file__).resolve().parent
def run_examples(data,out,parts=None):
    d=json.loads(Path(data).read_text(encoding="utf-8")) if isinstance(data,(str,Path)) else data
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    old=Path.cwd();os.chdir(LAB);caffe.set_mode_cpu();t=time.perf_counter();groups={}
    try:
        for part,fun in [(1,run_layers),(2,run_layers_more),(3,run_solvers),(4,run_deployment)]:
            if parts and part not in parts:continue
            print("start part",part,flush=True);groups.update(fun(d,out/"artifacts"));print("done part",part,flush=True)
            save_json(out/"results.json",{"schema_version":1,"source_date":d["source_date"],"groups":{str(k):v for k,v in sorted(groups.items())}})
        result={"schema_version":1,"source_date":d["source_date"],"group_count":len(groups),"seconds":time.perf_counter()-t,
                "groups":{str(k):v for k,v in sorted(groups.items())}}
        save_json(out/"data.json",d);save_json(out/"results.json",result);return result
    finally:os.chdir(old)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--data",default=str(LAB/"data.json"));ap.add_argument("--out",default=str(LAB/"fixed"));ap.add_argument("--parts",type=int,nargs="*")
    a=ap.parse_args();r=run_examples(a.data,a.out,a.parts);print("completed",r["group_count"],"groups",r["seconds"],flush=True)
