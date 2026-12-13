"""Execute a notebook using this Python environment, including paths with spaces."""
from pathlib import Path
import argparse,json,sys,tempfile,time
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

def execute(source,output=None,timeout=900):
    source=Path(source).resolve();output=Path(output).resolve() if output else source
    book=nbformat.read(source,as_version=4)
    for cell in book.cells:
        if cell.cell_type=="code":cell.outputs=[];cell.execution_count=None
    started=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="basic-dnn-kernel-") as temp:
        path=Path(temp)/"basic-dnn-python";path.mkdir()
        (path/"kernel.json").write_text(json.dumps({"argv":[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],"display_name":"Current Python","language":"python"}),encoding="utf8")
        km=KernelManager(kernel_name="basic-dnn-python",kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        client=NotebookClient(book,timeout=timeout,km=km,resources={"metadata":{"path":str(source.parent)}})
        client.execute()
    output.parent.mkdir(parents=True,exist_ok=True);nbformat.write(book,output)
    outputs=[o for c in book.cells if c.cell_type=="code" for o in c.outputs]
    report={"notebook":str(output),"cells":len(book.cells),"code":sum(c.cell_type=="code" for c in book.cells),
            "outputs":len(outputs),"images":sum("image/png" in o.get("data",{}) for o in outputs),
            "html_tables":sum(o.get("data",{}).get("text/html","").count("<table") for o in outputs),
            "errors":sum(o.output_type=="error" for o in outputs),"seconds":time.perf_counter()-started,"python":sys.executable}
    output.with_suffix(".execution.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(report,ensure_ascii=False),flush=True);return report
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("notebook");p.add_argument("--output");p.add_argument("--timeout",type=int,default=900)
    a=p.parse_args();execute(a.notebook,a.output,a.timeout)
