from pathlib import Path
import json,sys
import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient
root=Path(__file__).resolve().parent
nb=nbformat.read(root/"companion.ipynb",as_version=4)
km=KernelManager(kernel_name="python3")
km.kernel_spec.argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"]
NotebookClient(nb,timeout=300,km=km,resources={"metadata":{"path":str(root)}}).execute()
nbformat.write(nb,root/"companion.ipynb")
code=[c for c in nb.cells if c.cell_type=="code"]
images=sum("image/png" in o.get("data",{}) for c in code for o in c.outputs)
record={"status":"passed","code_cells":len(code),"executed":sum(c.execution_count is not None for c in code),
        "errors":sum(o.output_type=="error" for c in code for o in c.outputs),"embedded_images":images}
(root/"outputs/notebook-execution.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
print(json.dumps(record))
