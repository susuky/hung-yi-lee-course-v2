from pathlib import Path
import argparse,json,time,sys
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parent

def run(changed=False):
    source=ROOT/"linear-algebra-foundations-2017.ipynb"
    nb=nbformat.read(source,as_version=4)
    name="notebook-changed" if changed else "notebook"
    if changed:
        cell=next(c for c in nb.cells if "parameters" in c.metadata.get("tags",[]))
        cell.source+='\nCONFIG.update({"seed":20170921,"pca_shift":[-4.,6.],"rank_rcond":1e-6,"ridge_alpha":1e-12,"fd_eps":2e-6,"gd_lr":.1,"gd_steps":15})\nRUN_NAME="notebook-changed"\nprint("Active changed configuration:", CONFIG)'
    start=time.perf_counter()
    NotebookClient(nb,timeout=180,kernel_name="python3",resources={"metadata":{"path":str(ROOT)}}).execute()
    out=ROOT/"outputs";out.mkdir(exist_ok=True)
    path=out/"linear-algebra-foundations-2017-changed.ipynb" if changed else source
    nbformat.write(nb,path)
    codes=[c for c in nb.cells if c.cell_type=="code"]
    record={"notebook":str(path.relative_to(ROOT)),"variant":name,"cells":len(nb.cells),
            "code_cells":len(codes),"executed":sum(c.execution_count is not None for c in codes),
            "png_outputs":sum("image/png" in o.get("data",{}) for c in codes for o in c.get("outputs",[])),
            "errors":sum(o.get("output_type")=="error" for c in codes for o in c.get("outputs",[])),
            "elapsed_seconds":time.perf_counter()-start,"python":sys.version.split()[0],
            "results":str((out/name/"notebook-results.json").relative_to(ROOT))}
    (out/(name+"-execution.json")).write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(record,ensure_ascii=False,indent=2))
    return record

if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Execute the whole linear algebra notebook.")
    parser.add_argument("--changed",action="store_true",help="Execute a saved second notebook with changed parameters.")
    args=parser.parse_args()
    run(args.changed)
