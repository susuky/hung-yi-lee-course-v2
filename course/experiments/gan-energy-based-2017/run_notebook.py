from pathlib import Path
import json, sys, time
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
root = Path(__file__).resolve().parent
path = root / "Energy_Based_GAN.ipynb"
nb = nbformat.read(path, as_version=4)
km = KernelManager(kernel_name="python3")
km.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
started = time.perf_counter()
NotebookClient(nb, timeout=180, km=km, resources={"metadata":{"path":str(root)}}).execute(cleanup_kc=True)
nbformat.write(nb, path)
codes = [c for c in nb.cells if c.cell_type == "code"]
summary = {"cells":len(nb.cells), "code_cells":len(codes),
           "executed":sum(c.execution_count is not None for c in codes),
           "errors":sum(o.output_type == "error" for c in codes for o in c.get("outputs", [])),
           "embedded_images":sum("image/png" in o.get("data", {}) for c in codes for o in c.get("outputs", [])),
           "seconds":time.perf_counter()-started, "python":sys.version.split()[0]}
(root/"outputs/notebook-execution.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary))
