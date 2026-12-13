"""Execute a saved course notebook with this Python environment."""
from pathlib import Path
import argparse,json,re,sys,time
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

ROOT=Path(__file__).resolve().parents[3]
def relative(path):
    p=Path(path)
    return p if p.is_absolute() else ROOT/p

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',default='notebooks/20261123-hw1-presentations-2018-full-a.ipynb')
    parser.add_argument('--output')
    parser.add_argument('--setting',choices=['default','custom'])
    parser.add_argument('--timeout',type=int,default=600)
    args=parser.parse_args()
    source=relative(args.input)
    target=relative(args.output) if args.output else source.with_name(source.stem+'-executed.ipynb')
    nb=nbformat.read(source,as_version=4)
    if args.setting:
        for cell in nb.cells:
            if cell.cell_type=='code' and 'parameters' in cell.metadata.get('tags',[]):
                cell.source=re.sub(r'SETTING = "(?:default|custom)"','SETTING = "'+args.setting+'"',cell.source)
    manager=KernelManager(kernel_name='python3')
    manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    start=time.perf_counter()
    NotebookClient(nb,timeout=args.timeout,km=manager,resources={'metadata':{'path':str(ROOT)}}).execute()
    target.parent.mkdir(parents=True,exist_ok=True);nbformat.write(nb,target)
    print(json.dumps({'output':str(target),'executed_code_cells':sum(c.cell_type=='code' and c.execution_count is not None for c in nb.cells),'seconds':time.perf_counter()-start},ensure_ascii=False))

if __name__=='__main__':main()
