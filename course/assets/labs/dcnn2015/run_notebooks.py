"""Execute either/both DCNN2015 notebooks from the extracted lesson package."""
from pathlib import Path
import argparse,json,os,sys,time,traceback
import nbformat
from nbclient import NotebookClient
HERE=Path(__file__).resolve().parent
DEFAULT=['visual-features-cnn-2015.ipynb','image-classification-architectures-2015.ipynb']
def run(names=None,report_path=None):
    os.environ['PATH']=str(Path(sys.executable).parent)+os.pathsep+os.environ.get('PATH','')
    reports=[]
    for name in names or DEFAULT:
        path=Path(name)
        if not path.is_absolute():path=HERE/path
        nb=nbformat.read(path,as_version=4)
        for cell in nb.cells:
            if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None
        start=time.perf_counter();error=None
        try:
            NotebookClient(nb,timeout=300,kernel_name='python3',
                resources={'metadata':{'path':str(HERE)}},record_timing=True).execute()
        except Exception:
            error=traceback.format_exc();print(error,flush=True)
        nbformat.write(nb,path)
        row={'notebook':path.name,'status':'PASS'if error is None else'FAILED',
             'cells':len(nb.cells),'code_cells':sum(c.cell_type=='code'for c in nb.cells),
             'executed_cells':sum(c.cell_type=='code'and c.execution_count is not None for c in nb.cells),
             'images':sum('image/png'in o.get('data',{})for c in nb.cells for o in c.get('outputs',[])),
             'errors':[{'cell':i,'ename':o.get('ename'),'evalue':o.get('evalue')}
                       for i,c in enumerate(nb.cells)for o in c.get('outputs',[])if o.get('output_type')=='error'],
             'seconds':time.perf_counter()-start,'traceback':error}
        reports.append(row);print(json.dumps({k:v for k,v in row.items()if k!='traceback'},ensure_ascii=False),flush=True)
        if error:break
    report={'status':'PASS'if all(r['status']=='PASS'for r in reports)else'FAILED',
            'python':sys.executable,'notebooks':reports}
    (Path(report_path) if report_path else HERE/'notebook-execution.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('notebooks',nargs='*')
    args=parser.parse_args();report=run(args.notebooks)
    sys.exit(0 if report['status']=='PASS'else 1)
