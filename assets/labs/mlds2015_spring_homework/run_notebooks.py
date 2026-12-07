from pathlib import Path
import argparse,json,sys,time
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
def execute(path,output,workdir):
 t0=time.perf_counter();nb=nbformat.read(path,as_version=4)
 for c in nb.cells:
  if c.cell_type=="code":c.outputs=[];c.execution_count=None
 km=KernelManager(kernel_name="python3")
 km.kernel_spec.argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"]
 NotebookClient(nb,timeout=600,km=km,resources={"metadata":{"path":str(workdir)}}).execute()
 output.parent.mkdir(parents=True,exist_ok=True);nbformat.write(nb,output)
 report={"notebook":str(output),"cells":len(nb.cells),"code":sum(c.cell_type=="code" for c in nb.cells),"pngs":sum("image/png" in o.get("data",{}) for c in nb.cells for o in c.get("outputs",[])),"errors":sum(o.output_type=="error" for c in nb.cells for o in c.get("outputs",[])),"seconds":time.perf_counter()-t0}
 print(json.dumps(report,ensure_ascii=False),flush=True);return report
def main():
 root=Path(__file__).resolve().parents[3];a=argparse.ArgumentParser()
 a.add_argument("homework",choices=["hw1","hw2","hw3","all"],nargs="?",default="all");a.add_argument("--custom",action="store_true")
 a.add_argument("--notebook",type=Path);a.add_argument("--output",type=Path);a.add_argument("--workdir",type=Path,default=root)
 q=a.parse_args()
 if q.notebook:execute(q.notebook,q.output or q.notebook,q.workdir);return
 for name in (["hw1","hw2","hw3"] if q.homework=="all" else [q.homework]):
  path=root/"notebooks"/("20261122-mlds2015-spring-"+name+("-custom" if q.custom else "")+".ipynb")
  execute(path,path,q.workdir)
if __name__=="__main__":main()
