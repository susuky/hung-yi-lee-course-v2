"""從任何工作目錄執行包內 Notebook。"""
from pathlib import Path
import argparse,json,time,sys
import nbformat
from nbclient import NotebookClient
LAB=Path(__file__).resolve().parent
ROOT=LAB.parents[2]
PREFIX='20261122-deeprl-fall-2015'
def execute(path,output=None,workdir=None):
    path=Path(path);output=Path(output or path);started=time.perf_counter()
    nb=nbformat.read(path,as_version=4);failure=None
    try:
        NotebookClient(nb,timeout=900,kernel_name='python3',resources={'metadata':{'path':str(workdir or ROOT)}}).execute()
    except Exception as exc:
        failure=str(exc)
    output.parent.mkdir(parents=True,exist_ok=True);nbformat.write(nb,output)
    code=[c for c in nb.cells if c.cell_type=='code']
    outputs=[o for c in code for o in c.get('outputs',[])]
    result=dict(notebook=str(path),output=str(output),cells=len(nb.cells),code=len(code),outputs=len(outputs),
                PNG=sum('image/png' in o.get('data',{}) for o in outputs),errors=sum(o.output_type=='error' for o in outputs),
                seconds=time.perf_counter()-started,status='PASS' if failure is None else 'FAIL',failure=failure)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result
def main():
    p=argparse.ArgumentParser()
    p.add_argument('which',nargs='?',default='all',choices=['all','foundations','research','training'])
    p.add_argument('--custom',action='store_true');p.add_argument('--notebook');p.add_argument('--output');p.add_argument('--workdir');p.add_argument('--report')
    a=p.parse_args()
    names=['foundations','research','training'] if a.which=='all' else [a.which]
    paths=[Path(a.notebook)] if a.notebook else [ROOT/'notebooks'/(PREFIX+'-'+n+('-custom' if a.custom else '')+'.ipynb') for n in names]
    paths=[x if x.is_absolute() else ROOT/x for x in paths]
    output=Path(a.output) if a.output else None
    if output is not None and not output.is_absolute():output=ROOT/output
    workdir=Path(a.workdir).resolve() if a.workdir else ROOT
    results=[execute(path,output,workdir) for path in paths]
    report=Path(a.report) if a.report else LAB/('notebook-execution'+('-custom' if a.custom else '')+'.json')
    if not report.is_absolute():report=ROOT/report
    report.parent.mkdir(parents=True,exist_ok=True);report.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    return int(any(r['status']!='PASS' for r in results))
if __name__=='__main__':sys.exit(main())
