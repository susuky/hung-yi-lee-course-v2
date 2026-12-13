"""Run a course notebook from any working directory."""
from pathlib import Path
import argparse,json,time,sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
ROOT=Path(__file__).resolve().parents[3]
def resolve(path):
    p=Path(path)
    return p.resolve() if p.is_absolute() or p.exists() else (ROOT/p).resolve()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',default='notebooks/20261123-sequence-labeling-fall-2015.ipynb')
    ap.add_argument('--output')
    ap.add_argument('--workdir')
    ap.add_argument('--timeout',type=int,default=600)
    args=ap.parse_args();source=resolve(args.input);dest=resolve(args.output) if args.output else source
    cwd=resolve(args.workdir) if args.workdir else ROOT
    nb=nbformat.read(source,as_version=4);start=time.perf_counter()
    manager=KernelManager(kernel_name='python3')
    manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    client=NotebookClient(nb,timeout=args.timeout,km=manager,resources={'metadata':{'path':str(cwd)}})
    client.execute();dest.parent.mkdir(parents=True,exist_ok=True);nbformat.write(nb,dest)
    outputs=[o for c in nb.cells if c.cell_type=='code' for o in c.get('outputs',[])]
    report=dict(input=str(source),output=str(dest),workdir=str(cwd),cells=len(nb.cells),code_cells=sum(c.cell_type=='code' for c in nb.cells),outputs=len(outputs),png=sum('image/png' in o.get('data',{}) for o in outputs),errors=sum(o.output_type=='error' for o in outputs),seconds=time.perf_counter()-start)
    dest.with_suffix('.execution.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
