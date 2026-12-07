"""Run the HW2 notebooks using the active Python environment."""
from pathlib import Path
import argparse,json,sys,time
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2] if (HERE/'hw2_presentations_lab.py').is_file() else HERE
LAB=ROOT/'assets/labs/hw2_presentations_2018'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--setting',choices=['default','custom','all'],default='all');args=ap.parse_args()
    reports=[]
    for setting in (['default','custom'] if args.setting=='all' else [args.setting]):
        path=ROOT/'assets/notebooks'/f'homework2-presentations-2018-{setting}.ipynb'
        nb=nbformat.read(path,as_version=4);start=time.perf_counter()
        manager=KernelManager(kernel_name='python3')
        manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
        NotebookClient(nb,timeout=300,km=manager,resources={'metadata':{'path':str(LAB)}}).execute()
        nbformat.write(nb,path)
        outputs=[o for c in nb.cells if c.cell_type=='code' for o in c.get('outputs',[])]
        row={'setting':setting,'notebook':path.relative_to(ROOT).as_posix(),'workdir':LAB.relative_to(ROOT).as_posix(),'code_cells':sum(c.cell_type=='code'for c in nb.cells),'errors':sum(o.output_type=='error'for o in outputs),'inline_png':sum('image/png'in o.get('data',{})for o in outputs),'seconds':time.perf_counter()-start}
        reports.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
    (LAB/'portable-execution.json').write_text(json.dumps({'status':'PASS','executions':reports},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()
