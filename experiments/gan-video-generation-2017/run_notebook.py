from pathlib import Path
import argparse,json,time
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--changed',action='store_true');p.add_argument('--output');a=p.parse_args()
nb=nbformat.read(ROOT/'video-generation.ipynb',as_version=4)
if a.changed:
    for cell in nb.cells:
        if 'parameters' in cell.metadata.get('tags',[]):
            cell.source="PROB_RIGHT = 0.7\nDISPLAY_SEED = 2026\nEVAL_SEED = 2601\nROLLOUT_STEPS = 8\nMASK_ACTIVE = 20\nOMEGA = 1.0\n"
start=time.time()
NotebookClient(nb,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
dest=Path(a.output) if a.output else ROOT/('video-generation-changed.ipynb' if a.changed else 'video-generation.ipynb')
dest.parent.mkdir(parents=True,exist_ok=True);nbformat.write(nb,dest)
codes=[c for c in nb.cells if c.cell_type=='code'];errors=[{'cell':i,'error':o.get('ename'),'message':o.get('evalue')} for i,c in enumerate(nb.cells) for o in c.get('outputs',[]) if o.get('output_type')=='error'];pngs=sum('image/png' in o.get('data',{}) for c in codes for o in c.get('outputs',[]))
report={'variant':'changed' if a.changed else 'default','cells':len(nb.cells),'code_cells':len(codes),'executed_code_cells':sum(c.execution_count is not None for c in codes),'png_outputs':pngs,'errors':errors,'seconds':time.time()-start,'output':str(dest)}
(ROOT/('notebook-changed-run.json' if a.changed else 'notebook-default-run.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,ensure_ascii=False))
