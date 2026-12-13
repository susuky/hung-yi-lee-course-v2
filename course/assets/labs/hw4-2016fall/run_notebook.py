"""Run the bundled Notebook using the current Python environment."""
from pathlib import Path
import argparse,json,os,sys
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
import nbformat
from nbclient import NotebookClient
def main():
    root=Path(__file__).resolve().parents[3]
    parser=argparse.ArgumentParser()
    parser.add_argument("--notebook",type=Path,default=root/"notebooks/20261121-ml2016fall-hw4-document-clustering.ipynb")
    args=parser.parse_args()
    path=args.notebook.resolve()
    notebook=nbformat.read(path,as_version=4)
    client=NotebookClient(notebook,timeout=1800,kernel_name="python3",
                          resources={"metadata":{"path":str(root)}})
    client.execute()
    nbformat.write(notebook,path)
    codes=[c for c in notebook.cells if c.cell_type=="code"]
    errors=[o for c in codes for o in c.outputs if o.output_type=="error"]
    images=sum("image/png" in o.get("data",{}) for c in codes for o in c.outputs)
    report={"notebook":str(path),"cells":len(notebook.cells),"code":len(codes),
            "executed_code":sum(c.execution_count is not None for c in codes),
            "images":images,"errors":len(errors),"python":sys.executable}
    out=root/"assets/labs/hw4-2016fall/notebook-output";out.mkdir(exist_ok=True)
    (out/"execution.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report))
if __name__=="__main__":main()
