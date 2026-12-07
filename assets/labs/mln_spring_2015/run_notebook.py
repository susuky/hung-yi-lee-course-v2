"""Execute the teaching Notebook from an extracted project root."""
from pathlib import Path
import argparse,json,sys,time
import nbformat
from nbclient import NotebookClient
from jupyter_client import AsyncKernelManager
ROOT=Path(__file__).resolve().parents[3]
def execute(source,target,root=ROOT):
    source=Path(source).resolve();target=Path(target).resolve()
    nb=nbformat.read(source,as_version=4)
    for c in nb.cells:
        if c.cell_type=='code':c.outputs=[];c.execution_count=None
    km=AsyncKernelManager(kernel_name='python3')
    km.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    t=time.perf_counter()
    client=NotebookClient(nb,timeout=900,km=km,resources={'metadata':{'path':str(root)}})
    client.execute(cwd=str(root))
    target.parent.mkdir(parents=True,exist_ok=True);nbformat.write(nb,target)
    outputs=[o for c in nb.cells if c.cell_type=='code' for o in c.get('outputs',[])]
    result=dict(source=str(source),output=str(target),cells=len(nb.cells),
                code=sum(c.cell_type=='code' for c in nb.cells),
                outputs=len(outputs),images=sum('image/png' in o.get('data',{}) for o in outputs),
                errors=sum(o.output_type=='error' for o in outputs),elapsed_seconds=time.perf_counter()-t)
    print(json.dumps(result,ensure_ascii=False));return result
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--input',default=str(ROOT/'notebooks/20261122-mln-spring-2015-foundations.ipynb'));ap.add_argument('--output');a=ap.parse_args()
    execute(a.input,a.output or a.input)
