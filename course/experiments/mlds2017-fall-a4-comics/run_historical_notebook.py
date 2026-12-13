from pathlib import Path
import json,time,nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parent
path=ROOT/"historical-reference.ipynb"
start=time.perf_counter()
nb=nbformat.read(path,as_version=4)
NotebookClient(nb,timeout=300,kernel_name="python3",resources={"metadata":{"path":str(ROOT)}}).execute()
nbformat.write(nb,path)
codes=[c for c in nb.cells if c.cell_type=="code"]
result={"notebook":path.name,"cells":len(nb.cells),"code_cells":len(codes),"executed":sum(c.execution_count is not None for c in codes),"png_outputs":sum("image/png" in o.get("data",{}) for c in codes for o in c.get("outputs",[])),"errors":sum(o.get("output_type")=="error" for c in codes for o in c.get("outputs",[])),"elapsed_seconds":time.perf_counter()-start}
(ROOT/"reference_outputs/notebook-execution.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
print(json.dumps(result,indent=2))
