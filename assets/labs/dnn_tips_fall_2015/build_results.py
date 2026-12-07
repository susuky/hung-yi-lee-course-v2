"""Recompute all forty explicit-input numerical examples."""
import argparse,json
from pathlib import Path
from example_tools import serial,write_json
from activation_examples import GROUPS as A
from optimization_examples import GROUPS as O
from regularization_examples import GROUPS as R
GROUPS={**A,**O,**R}
def build_results(data):
    out={k:data[k] for k in ('schema_version','course','numeric_type') if k in data}
    out['groups']={}
    for key,row in data['groups'].items():
        out['groups'][key]={'title':row['title'],'inputs':row['inputs'],'provenance':row.get('provenance',{}),'outputs':serial(GROUPS[key](row['inputs']))}
    return out
def main():
    root=Path(__file__).resolve().parent
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=root/'data.json');ap.add_argument('--out',type=Path,default=root/'results.json');args=ap.parse_args()
    data=json.loads(args.data.read_text(encoding='utf-8'));out=build_results(data);write_json(args.out,out)
    print(json.dumps({'groups':len(out['groups']),'output':str(args.out),'bytes':args.out.stat().st_size},ensure_ascii=False))
if __name__=='__main__':main()
