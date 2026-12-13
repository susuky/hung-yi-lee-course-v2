from pathlib import Path
import json,sys,time
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

LAB=Path(__file__).resolve().parent
for name in ['hidden-information.ipynb','hidden-information-custom.ipynb']:
    path=LAB/name
    notebook=nbformat.read(path,as_version=4)
    manager=KernelManager(kernel_name='python3')
    manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    started=time.monotonic()
    NotebookClient(notebook,km=manager,timeout=600,resources={'metadata':{'path':str(LAB)}}).execute()
    nbformat.write(notebook,path)
    print(json.dumps({'notebook':name,'code_cells':sum(c.cell_type=='code' for c in notebook.cells),'seconds':round(time.monotonic()-started,3)}),flush=True)
