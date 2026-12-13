from pathlib import Path
import argparse,json,os,sys,time,traceback
import nbformat
from nbclient import NotebookClient

def main():
    lab=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description="Execute the complete cuDNN 2015 notebook.")
    p.add_argument("--notebook",type=Path,default=lab/"cudnn-2015.ipynb")
    p.add_argument("--output-dir",type=Path,default=lab/"executed")
    a=p.parse_args()
    notebook=a.notebook.resolve();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    nb=nbformat.read(notebook,as_version=4)
    os.environ["PATH"]=str(Path(sys.executable).parent)+os.pathsep+os.environ.get("PATH","")
    started=time.time();status="pass";error=None
    try:
        NotebookClient(nb,timeout=300,kernel_name="python3",
            resources={"metadata":{"path":str(lab)}},record_timing=True).execute()
    except Exception:
        status="failed";error=traceback.format_exc();print(error,flush=True)
    result=out/notebook.name;nbformat.write(nb,result)
    report=dict(status=status,interpreter=sys.executable,source=str(notebook),notebook=str(result),
        seconds=time.time()-started,cells=len(nb.cells),
        code_cells=sum(c.cell_type=="code"for c in nb.cells),
        executed_cells=sum(c.cell_type=="code"and c.get("execution_count")is not None for c in nb.cells),
        errors=[dict(cell=i,ename=o.get("ename"),evalue=o.get("evalue"))for i,c in enumerate(nb.cells)
                for o in c.get("outputs",[])if o.get("output_type")=="error"],traceback=error)
    (out/"execution.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items()if k!="traceback"},ensure_ascii=False),flush=True)
    return 0 if status=="pass"else 1

if __name__=="__main__":
    raise SystemExit(main())
