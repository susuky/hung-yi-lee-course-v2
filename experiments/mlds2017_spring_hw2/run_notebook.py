"""Execute the companion with the Python interpreter used to launch this script."""
from pathlib import Path
import argparse,json,sys,time
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

ROOT=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",default="companion.executed.ipynb")
    args=ap.parse_args()
    destination=Path(args.output)
    if not destination.is_absolute():destination=ROOT/destination
    notebook=nbformat.read(ROOT/"companion.ipynb",as_version=4)
    manager=KernelManager(kernel_name="python3")
    manager.kernel_spec.argv[0]=sys.executable
    start=time.time()
    try:
        NotebookClient(notebook,km=manager,timeout=600,resources={"metadata":{"path":str(ROOT)}}).execute()
    finally:
        if manager.has_kernel:manager.shutdown_kernel(now=True)
    nbformat.write(notebook,destination)
    code=[c for c in notebook.cells if c.cell_type=="code"]
    record={"notebook":destination.name,"code_cells":len(code),"executed":sum(c.execution_count is not None for c in code),
            "errors":[o for c in code for o in c.get("outputs",[]) if o.output_type=="error"],
            "png_outputs":sum("image/png" in o.get("data",{}) for c in code for o in c.get("outputs",[])),
            "seconds":round(time.time()-start,3)}
    (ROOT/"outputs/notebook-execution.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(record,ensure_ascii=False),flush=True)

if __name__=="__main__":main()
