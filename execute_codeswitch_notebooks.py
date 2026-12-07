from pathlib import Path
import sys,json,math,re,datetime
sys.path.insert(0,'C:/Users/hpisj/mambaforge/Lib/site-packages')
import nbformat
from nbclient import NotebookClient

ROOT=Path(sys.argv[1]).resolve();P='20261123-codeswitch-complete-full'
LID='code-switching-language-model-monolingual-2020';LAB='assets/labs/unpaired_codeswitch_2020'
runs=[]
def compare(a,b):
    count={'numeric_values':0,'labels':0,'differences':[]}
    def walk(x,y,p):
        if isinstance(x,dict):
            if not isinstance(y,dict)or set(x)!=set(y):count['differences'].append(p+' keys');return
            for k in x:walk(x[k],y[k],p+'.'+k)
        elif isinstance(x,list):
            if not isinstance(y,list)or len(x)!=len(y):count['differences'].append(p+' length');return
            for i,(v,w)in enumerate(zip(x,y)):walk(v,w,p+'['+str(i)+']')
        elif isinstance(x,(float,int))and not isinstance(x,bool):
            count['numeric_values']+=1
            if not isinstance(y,(float,int))or not math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-10):count['differences'].append(p)
        else:
            count['labels']+=1
            if x!=y:count['differences'].append(p)
    walk(a,b,'result');return count
for variant in ['default','custom']:
    rel='notebooks/'+LID+('-custom'if variant=='custom'else'')+'.ipynb';path=ROOT/rel
    nb=nbformat.read(path,as_version=4)
    for cell in nb.cells:
        if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None
    NotebookClient(nb,timeout=360,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    nbformat.write(nb,path)
    cells=[c for c in nb.cells if c.cell_type=='code'];outputs=[o for c in cells for o in c.outputs]
    expected=json.loads((ROOT/LAB/f'codeswitch-results-{variant}.json').read_text(encoding='utf-8'))
    result_path=ROOT/('codeswitch-'+variant)/f'notebook-results-codeswitch-{variant}.json'
    actual=json.loads(result_path.read_text(encoding='utf-8'));comparison=compare(expected,actual)
    errors=[dict(o)for o in outputs if o.output_type=='error']
    htmls=[''.join(o.get('data',{}).get('text/html',''))for o in outputs if 'text/html'in o.get('data',{})]
    row={'path':rel,'variant':variant,'code_cells':len(cells),'inline_png':sum('image/png'in o.get('data',{})for o in outputs),'html_blocks':len(htmls),'html_tables':sum(len(re.findall(r'<table(?:\s|>)',h))for h in htmls),'numeric_output_values_compared':comparison['numeric_values'],'labels_compared':comparison['labels'],'differences':comparison['differences'],'errors':errors,'result_path':result_path.relative_to(ROOT).as_posix()}
    assert all(c.execution_count is not None for c in cells)and not errors and not comparison['differences'],row
    runs.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
report={'status':'PASS','notebooks':runs,'fresh_kernels':2,'finished':datetime.datetime.now(datetime.timezone.utc).isoformat()}
(ROOT/'sources/notes'/f'{P}-notebook-execution.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
