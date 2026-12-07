"""Execute fresh-training.ipynb and preserve all actual outputs."""
from pathlib import Path
import json,time,sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpec
ROOT=Path(__file__).resolve().parent
def run():
    path=ROOT/"fresh-training.ipynb"
    nb=nbformat.read(path,as_version=4)
    started=time.perf_counter()
    km=KernelManager(kernel_name="python3")
    km._kernel_spec=KernelSpec(argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],display_name="Python 3",language="python")
    client=NotebookClient(nb,km=km,timeout=300,
                          resources={"metadata":{"path":str(ROOT)}})
    try:
        client.execute()
    finally:
        nbformat.write(nb,path)
    cells=[c for c in nb.cells if c.cell_type=="code"]
    result={"notebook":path.name,"cells":len(nb.cells),"code_cells":len(cells),
            "executed":sum(c.execution_count is not None for c in cells),
            "errors":sum(o.output_type=="error" for c in cells for o in c.get("outputs",[])),
            "png_outputs":sum("image/png" in o.get("data",{}) for c in cells for o in c.get("outputs",[])),
            "elapsed_seconds":time.perf_counter()-started}
    (ROOT/"outputs/fresh-notebook-execution.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False))
    return result
if __name__=="__main__":run()
