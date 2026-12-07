"""Execute the companion Notebook in its own folder."""
from pathlib import Path
import json,time
import nbformat
from nbclient import NotebookClient
root=Path(__file__).resolve().parent
book=nbformat.read(root/"mlds2017-fall-a2-follow-along.ipynb",as_version=4)
started=time.perf_counter()
print("Running the A2 follow-along Notebook...",flush=True)
NotebookClient(book,timeout=600,kernel_name="python3",resources={"metadata":{"path":str(root)}}).execute()
out=root/"notebook-output";out.mkdir(exist_ok=True)
target=out/"mlds2017-fall-a2-follow-along-executed.ipynb"
nbformat.write(book,target)
cells=[c for c in book.cells if c.cell_type=="code"]
report={"code_cells":len(cells),"executed":sum(c.execution_count is not None for c in cells),
        "errors":[dict(o) for c in cells for o in c.outputs if o.output_type=="error"],
        "png_outputs":sum("image/png" in o.get("data",{}) for c in cells for o in c.outputs),
        "seconds":time.perf_counter()-started,"notebook":str(target)}
(out/"execution.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
print(json.dumps(report,ensure_ascii=False),flush=True)
