"""Execute the Graphical Models and Gibbs Sampling, Fall 2015 notebooks using the current Python environment."""
from pathlib import Path
import argparse,json,sys,time
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
ROOT=Path(__file__).resolve().parents[3]
NAMES={'factors': '20261123-graphical-fall-2015-factors.ipynb', 'practice': '20261123-graphical-fall-2015-practice.ipynb', 'theory': '20261123-graphical-fall-2015-theory.ipynb', 'factors-custom': '20261123-graphical-fall-2015-factors-custom.ipynb', 'practice-custom': '20261123-graphical-fall-2015-practice-custom.ipynb', 'theory-custom': '20261123-graphical-fall-2015-theory-custom.ipynb'}
def run(name):
 path=ROOT/'notebooks'/NAMES[name]
 nb=nbformat.read(path,as_version=4);start=time.perf_counter()
 manager=KernelManager(kernel_name='python3')
 manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
 client=NotebookClient(nb,timeout=600,km=manager,resources={'metadata':{'path':str(ROOT)}})
 try:
  client.execute()
 finally:
  nbformat.write(nb,path)
 outputs=[o for c in nb.cells if c.cell_type=='code' for o in c.get('outputs',[])]
 result={'notebook':path.relative_to(ROOT).as_posix(),'cells':len(nb.cells),'code_cells':sum(c.cell_type=='code' for c in nb.cells),'executed':sum(c.cell_type=='code' and c.execution_count is not None for c in nb.cells),'png_outputs':sum('image/png' in o.get('data',{}) for o in outputs),'errors':[o.get('evalue') for o in outputs if o.output_type=='error'],'seconds':round(time.perf_counter()-start,3)}
 out=ROOT/'assets/labs/graphical_fall_2015/executions';out.mkdir(exist_ok=True)
 (out/(name+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(result,ensure_ascii=False),flush=True)
 return result
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('topic',choices=[*NAMES,'all'],nargs='?',default='all')
 args=parser.parse_args()
 for name in NAMES if args.topic=='all' else [args.topic]:run(name)
