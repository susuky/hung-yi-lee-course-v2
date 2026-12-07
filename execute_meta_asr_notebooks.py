from pathlib import Path
from datetime import datetime, timezone
import copy,json,sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

root=Path(sys.argv[1]).resolve()
prefix='20261123-conference-asr-separation-full'
rows=[]
def compare(a,b,path=''):
    if isinstance(a,dict):
        assert set(a)==set(b),(path,'keys')
        return sum((compare(a[k],b[k],path+'/'+k) for k in a),0)
    if isinstance(a,list):
        assert len(a)==len(b),(path,'length')
        return sum((compare(x,y,path+'/'+str(i)) for i,(x,y) in enumerate(zip(a,b))),0)
    if isinstance(a,(int,float)) and not isinstance(a,bool):
        assert abs(a-b)<=1e-10*max(1,abs(a)),(path,a,b)
        return 1
    assert a==b,(path,a,b)
    return 0
for mode in ['default','custom']:
    relative='notebooks/meta-learning-low-resource-asr-2020'+('-custom' if mode=='custom' else '')+'.ipynb'
    path=root/relative
    notebook=nbformat.read(path,as_version=4)
    for cell in notebook.cells:
        if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None
    manager=KernelManager(kernel_name='python3')
    manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    print('START '+relative,flush=True)
    NotebookClient(notebook,timeout=180,kernel_name='python3',km=manager,resources={'metadata':{'path':str(root)}}).execute()
    nbformat.write(notebook,path)
    outputs=[o for cell in notebook.cells if cell.cell_type=='code' for o in cell.outputs]
    errors=[o for o in outputs if o.output_type=='error']
    assert not errors
    lab=root/'assets/labs/conference_asr_separation_2020/meta_asr'
    expected=json.loads((lab/f'results-{mode}.json').read_text(encoding='utf-8'))
    actual=json.loads((lab/f'results-notebook-{mode}.json').read_text(encoding='utf-8'))
    count=compare(expected,actual)
    row={'mode':mode,'notebook':relative,'fresh_kernel':True,'code_cells':sum(c.cell_type=='code' for c in notebook.cells),
         'outputs':len(outputs),'inline_png':sum('image/png' in o.get('data',{}) for o in outputs),
         'html_tables':sum(o.get('data',{}).get('text/html','').count('<table>') for o in outputs),
         'numeric_output_values_compared':count,'errors':[],'status':'PASS'}
    rows.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
report={'status':'PASS','created_utc':datetime.now(timezone.utc).isoformat(),'root':str(root),'python':sys.executable,'notebooks':rows,
        'summary':{'code_cells':sum(x['code_cells'] for x in rows),'inline_png':sum(x['inline_png'] for x in rows),'html_tables':sum(x['html_tables'] for x in rows)}}
dest=root/'sources/notes'/f'{prefix}-meta-asr-notebook-execution.json';dest.parent.mkdir(parents=True,exist_ok=True)
dest.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('COMPLETE '+str(dest),flush=True)
