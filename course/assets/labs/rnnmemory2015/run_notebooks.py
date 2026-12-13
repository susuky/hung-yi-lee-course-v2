from pathlib import Path
import argparse,json,sys,time,os
import nbformat
from nbclient import NotebookClient
LAB=Path(__file__).resolve().parent
a=argparse.ArgumentParser(description='Run the complete RNN/BPTT learning notebooks.')
a.add_argument('lesson',choices=['rnn','bptt','both'],nargs='?',default='both')
a.add_argument('--training-dir',type=Path)
args=a.parse_args()
if args.training_dir is not None:os.environ['RNN_TRAINING_DIR']=str(args.training_dir.resolve())
names={'rnn':'rnn-memory-2015','bptt':'bptt-gradients-2015'}
out=LAB/'notebook-output';out.mkdir(exist_ok=True)
report=[]
for key in names if args.lesson=='both' else [args.lesson]:
 name=names[key];nb=nbformat.read(LAB/(name+'.ipynb'),as_version=4);start=time.time()
 client=NotebookClient(nb,timeout=600,kernel_name='python3',resources={'metadata':{'path':str(LAB)}})
 client.execute()
 nbformat.write(nb,out/(name+'.ipynb'))
 row=dict(lesson=key,cells=len(nb.cells),seconds=time.time()-start,training_dir=os.environ.get('RNN_TRAINING_DIR',str(LAB/'training')),output=str(out/(name+'.ipynb')))
 report.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
(out/'execution.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
