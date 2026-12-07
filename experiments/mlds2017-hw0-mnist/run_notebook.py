from pathlib import Path
import json,time,shutil
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parent
p=ROOT/"20261121-mlds2017-hw0-mnist.ipynb"
nb=nbformat.read(p,as_version=4)
started=time.perf_counter()
NotebookClient(nb,timeout=300,kernel_name="python3",resources={"metadata":{"path":str(ROOT)}}).execute()
nbformat.write(nb,p)
report={"notebook":p.name,"cells":len(nb.cells),"code_cells":sum(c.cell_type=="code" for c in nb.cells),
        "executed":sum(c.cell_type=="code" and c.execution_count is not None for c in nb.cells),
        "png_outputs":sum("image/png" in o.get("data",{}) for c in nb.cells for o in c.get("outputs",[])),
        "errors":sum(o.get("output_type")=="error" for c in nb.cells for o in c.get("outputs",[])),
        "elapsed_seconds":time.perf_counter()-started,
        "training":"Loads the two completed 10-epoch runs; toy SGD executed; both selected weights re-evaluated on standard test; all course-test predictions recomputed."}
(ROOT/"outputs/notebook-execution.json").write_text(json.dumps(report,indent=2)+"\n")
pub=ROOT.parents[1]/"notebooks"/p.name
if pub.parent.is_dir():
    shutil.copyfile(p,pub)
print(json.dumps(report,indent=2))
