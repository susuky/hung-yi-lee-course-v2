"""Run the word or sentence NLP2015 Notebook with its current settings."""
from pathlib import Path
import argparse,json,time
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[3]
NAMES={'word':'20261121-word-meaning2015.ipynb','sentence':'20261121-sentence-document-meaning2015.ipynb'}
def run(name):
 path=ROOT/'notebooks'/NAMES[name]
 nb=nbformat.read(path,as_version=4)
 start=time.perf_counter()
 client=NotebookClient(nb,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}})
 try:
  client.execute()
 finally:
  nbformat.write(nb,path)
 outputs=[o for c in nb.cells if c.cell_type=='code' for o in c.get('outputs',[])]
 result={'notebook':path.relative_to(ROOT).as_posix(),'cells':len(nb.cells),'code':sum(c.cell_type=='code' for c in nb.cells),'executed':sum(c.cell_type=='code' and c.execution_count is not None for c in nb.cells),'png':sum('image/png' in o.get('data',{}) for o in outputs),'errors':[o.get('evalue') for o in outputs if o.output_type=='error'],'seconds':time.perf_counter()-start}
 out=ROOT/'assets/labs/nlp2015/notebook-output'
 (out/(name+'-execution.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(result,ensure_ascii=False),flush=True)
 return result
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('lesson',choices=['word','sentence','all'],nargs='?',default='all')
 args=parser.parse_args()
 for name in NAMES if args.lesson=='all' else [args.lesson]:run(name)
