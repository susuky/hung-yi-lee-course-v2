from pathlib import Path
import argparse, sys, json
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

def main():
    root=Path(__file__).resolve().parents[3]
    parser=argparse.ArgumentParser(description="Run either Structured SVM and Hidden 2015 notebook.")
    parser.add_argument("--notebook",type=Path,default=root/"notebooks/20261122-structured-hidden-2015-localization.ipynb")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--workdir",type=Path,default=root)
    args=parser.parse_args()
    output=args.output or args.notebook
    nb=nbformat.read(args.notebook,as_version=4)
    km=KernelManager(kernel_name="python3")
    km.kernel_spec.argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"]
    NotebookClient(nb,timeout=1800,km=km,resources={"metadata":{"path":str(args.workdir)}}).execute()
    output.parent.mkdir(parents=True,exist_ok=True)
    nbformat.write(nb,output)
    record={"notebook":str(output),"cells":len(nb.cells),
        "code":sum(c.cell_type=="code" for c in nb.cells),
        "pngs":sum("image/png" in o.get("data",{}) for c in nb.cells for o in c.get("outputs",[])),
        "errors":sum(o.output_type=="error" for c in nb.cells for o in c.get("outputs",[]))}
    print(json.dumps(record,ensure_ascii=False),flush=True)
if __name__=="__main__":
    main()
