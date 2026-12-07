from pathlib import Path
import json,time,nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parent

def run():
 path=ROOT/'gan-feature-representation-2017.ipynb';start=time.perf_counter()
 nb=nbformat.read(path,as_version=4)
 NotebookClient(nb,timeout=300,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
 nbformat.write(nb,path)
 cells=[c for c in nb.cells if c.cell_type=='code']
 result={'notebook':path.name,'cells':len(nb.cells),'code_cells':len(cells),'executed':sum(c.execution_count is not None for c in cells),'png_outputs':sum('image/png' in o.get('data',{}) for c in cells for o in c.get('outputs',[])),'errors':sum(o.get('output_type')=='error' for c in cells for o in c.get('outputs',[])),'elapsed_seconds':time.perf_counter()-start,'execution':'Load completed G/E; recompute 600 test errors; one E update; four new 20-step inversions; changed-parameter CLI; regenerate 15 figures.'}
 (ROOT/'outputs').mkdir(exist_ok=True)
 (ROOT/'outputs/notebook-execution.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 print(json.dumps(result,indent=2));return result
if __name__=='__main__':run()
