from pathlib import Path
import sys,json
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
ROOT=Path(__file__).resolve().parent
results=[]
for kind in ['dnn','rnn']:
    p=ROOT/f'theano_{kind}_2015.ipynb'
    nb=nbformat.read(p,as_version=4)
    km=KernelManager(kernel_name='python3')
    km.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    NotebookClient(nb,timeout=300,km=km,resources={'metadata':{'path':str(ROOT)}}).execute()
    nbformat.write(nb,p)
    errors=[o for c in nb.cells for o in c.get('outputs',[]) if o.output_type=='error']
    pngs=sum('image/png' in o.get('data',{}) for c in nb.cells for o in c.get('outputs',[]))
    row={'kind':kind,'cells':len(nb.cells),'code':sum(c.cell_type=='code' for c in nb.cells),'pngs':pngs,'errors':len(errors)}
    results.append(row)
    print(json.dumps(row),flush=True)
(ROOT/'notebook-run.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
