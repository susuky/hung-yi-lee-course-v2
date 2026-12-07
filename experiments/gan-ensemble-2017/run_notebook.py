from pathlib import Path
import argparse,json,sys,time
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
ROOT=Path(__file__).resolve().parent
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--notebook',default='Ensemble_GAN.ipynb')
 args=parser.parse_args()
 source=ROOT/args.notebook
 nb=nbformat.read(source,as_version=4)
 kernel_dir=ROOT/'.kernels/ensemblegan-python'
 kernel_dir.mkdir(parents=True,exist_ok=True)
 (kernel_dir/'kernel.json').write_text(json.dumps({
  'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
  'display_name':'Ensemble GAN Python','language':'python'}),encoding='utf-8')
 ksm=KernelSpecManager(kernel_dirs=[str(ROOT/'.kernels')])
 km=KernelManager(kernel_name='ensemblegan-python',kernel_spec_manager=ksm)
 client=NotebookClient(nb,timeout=180,km=km,
                       resources={'metadata':{'path':str(ROOT)}})
 start=time.perf_counter()
 client.execute()
 nbformat.write(nb,source)
 codes=[c for c in nb.cells if c.cell_type=='code']
 errors=[o for c in codes for o in c.get('outputs',[]) if o.output_type=='error']
 images=sum('image/png' in o.get('data',{}) for c in codes for o in c.get('outputs',[]))
 result=dict(status='pass',cells=len(nb.cells),code_cells=len(codes),
             executed=sum(c.get('execution_count') is not None for c in codes),
             errors=len(errors),embedded_png=images,seconds=time.perf_counter()-start,
             python=sys.executable)
 (ROOT/'outputs/notebook-execution.json').write_text(
  json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
