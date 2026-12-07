"""Execute with the active Python and standard NotebookClient."""
from pathlib import Path
import json,sys,time
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
rows=[]
for mode,suffix in [('default',''),('custom','-custom')]:
    p=root/'notebooks'/('mockingjay-2020'+suffix+'.ipynb');nb=nbformat.read(p,as_version=4)
    km=KernelManager(kernel_name='python3')
    km.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    t=time.perf_counter()
    NotebookClient(nb,km=km,timeout=300,resources={'metadata':{'path':str(root/'notebooks')}}).execute()
    nbformat.write(nb,p)
    code=[c for c in nb.cells if c.cell_type=='code'];outputs=[o for c in code for o in c.get('outputs',[])]
    row={'mode':mode,'path':str(p.relative_to(root)),'code_cells':len(code),'executed_code_cells':sum(c.execution_count is not None for c in code),
         'outputs':len(outputs),'inline_png':sum('image/png' in o.get('data',{}) for o in outputs),'errors':[o for o in outputs if o.output_type=='error'],
         'html_tables':sum(''.join(o.get('data',{}).get('text/html',[])).count('<tbody>') for o in outputs),'seconds':time.perf_counter()-t}
    rows.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
report={'status':'PASS' if all(not r['errors'] and r['code_cells']==r['executed_code_cells'] for r in rows) else 'FAIL',
        'runner':'nbclient.NotebookClient; active Python KernelManager','python':sys.executable,'notebooks':rows,
        'code_cells':sum(r['code_cells'] for r in rows),'inline_png':sum(r['inline_png'] for r in rows)}
dest=root/'sources/notes/20261123-conference-asr-separation-full-mockingjay-notebook-execution.json'
dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(report['status'],flush=True)
