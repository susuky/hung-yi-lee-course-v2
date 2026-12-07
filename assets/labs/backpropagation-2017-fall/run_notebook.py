from pathlib import Path
import json, sys, platform
import numpy as np
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
root=Path(__file__).resolve().parent
path=root/'companion.ipynb'
nb=nbformat.read(path,as_version=4)
km=KernelManager(kernel_name='python3')
km.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
NotebookClient(nb,timeout=120,km=km,resources={'metadata':{'path':str(root)}}).execute()
nbformat.write(nb,path)
code=[c for c in nb.cells if c.cell_type=='code']
errors=[o for c in code for o in c.get('outputs',[]) if o.get('output_type')=='error']
result={'status':'passed' if not errors else 'failed','python':platform.python_version(),'numpy':np.__version__,'code_cells':len(code),'executed':sum(c.get('execution_count') is not None for c in code),'errors':len(errors),'embedded_png_outputs':sum('image/png' in o.get('data',{}) for c in code for o in c.get('outputs',[]))}
(root/'notebook-execution.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False),flush=True)
