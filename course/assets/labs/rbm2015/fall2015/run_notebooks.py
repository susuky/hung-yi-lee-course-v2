from pathlib import Path
import json,sys,time
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

LAB=Path(__file__).resolve().parent
ROOT=LAB.parents[3]
results=[]
for name in ['20261123-rbm-fall-2015-examples.ipynb','20261123-rbm-fall-2015-examples-custom.ipynb']:
    path=ROOT/'notebooks'/name
    notebook=nbformat.read(path,as_version=4)
    manager=KernelManager(kernel_name='python3')
    manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    started=time.monotonic()
    NotebookClient(notebook,km=manager,timeout=600,resources={'metadata':{'path':str(ROOT/'notebooks')}}).execute()
    nbformat.write(notebook,path)
    outputs=[o for c in notebook.cells if c.cell_type=='code' for o in c.get('outputs',[])]
    row={'notebook':path.relative_to(ROOT).as_posix(),'cells':len(notebook.cells),'code_cells':sum(c.cell_type=='code' for c in notebook.cells),'output_blocks':len(outputs),'png_outputs':sum('image/png' in o.get('data',{}) for o in outputs),'errors':sum(o.output_type=='error' for o in outputs),'seconds':round(time.monotonic()-started,3)}
    results.append(row)
    print(json.dumps(row),flush=True)
report={'status':'PASS','runtime':sys.executable,'notebooks':results}
(ROOT/'sources/notes/20261123-rbm-fall-2015-full-root-additional-notebook-execution.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
