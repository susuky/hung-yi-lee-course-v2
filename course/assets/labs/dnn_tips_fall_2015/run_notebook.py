"""Execute a notebook with this Python, keeping a portable relative project layout."""
import argparse,tempfile,sys,json,os
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager
def execute(source,output=None,timeout=900):
 source=Path(source).resolve();output=Path(output).resolve() if output else source
 nb=nbformat.read(source,as_version=4)
 with tempfile.TemporaryDirectory(prefix='tips-notebook-kernel-') as td:
  p=Path(td)/'python3';p.mkdir()
  (p/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Current Python','language':'python'}),encoding='utf-8')
  manager=KernelSpecManager(kernel_dirs=[td])
  client=NotebookClient(nb,timeout=timeout,kernel_name='python3',resources={'metadata':{'path':str(source.parent)}})
  client.create_kernel_manager();client.km.kernel_spec_manager=manager
  client.execute()
 output.parent.mkdir(parents=True,exist_ok=True);nbformat.write(nb,output)
 errors=[o for c in nb.cells if c.cell_type=='code' for o in c.get('outputs',[]) if o.output_type=='error']
 print(json.dumps({'input':str(source),'output':str(output),'cells':len(nb.cells),'code':sum(c.cell_type=='code' for c in nb.cells),'png':sum('image/png' in o.get('data',{}) for c in nb.cells for o in c.get('outputs',[])),'errors':len(errors)},ensure_ascii=False))
 return nb
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('input');ap.add_argument('--output');ap.add_argument('--timeout',type=int,default=900);a=ap.parse_args();execute(a.input,a.output,a.timeout)
