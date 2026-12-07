from pathlib import Path
import argparse, sys, json
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
def execute(path,output,workdir):
    nb=nbformat.read(path,as_version=4)
    km=KernelManager(kernel_name="python3")
    km.kernel_spec.argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"]
    NotebookClient(nb,timeout=300,km=km,resources={"metadata":{"path":str(workdir)}}).execute()
    output.parent.mkdir(parents=True,exist_ok=True);nbformat.write(nb,output)
    print(json.dumps({"notebook":str(output),"cells":len(nb.cells),"code":sum(c.cell_type=="code" for c in nb.cells),"pngs":sum("image/png" in o.get("data",{}) for c in nb.cells for o in c.get("outputs",[])),"errors":sum(o.output_type=="error" for c in nb.cells for o in c.get("outputs",[]))},ensure_ascii=False),flush=True)
def main():
    root=Path(__file__).resolve().parents[3]
    p=argparse.ArgumentParser(description="Run the Hidden More 2015 notebooks.")
    p.add_argument("book",choices=["cccp","extensions","all"],nargs="?",default="all")
    p.add_argument("--notebook",type=Path);p.add_argument("--output",type=Path)
    p.add_argument("--workdir",type=Path,default=root)
    a=p.parse_args()
    if a.notebook:
        execute(a.notebook,a.output or a.notebook,a.workdir);return
    for name in (["cccp","extensions"] if a.book=="all" else[a.book]):
        path=root/f"notebooks/20261122-hidden-more-2015-{name}.ipynb"
        execute(path,path,a.workdir)
if __name__=="__main__":main()
