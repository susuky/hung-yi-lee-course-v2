from pathlib import Path
import argparse,json,time
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[3]
NAMES={"three":"20261122-structuredintro2015-three.ipynb","perceptron":"20261122-structuredintro2015-perceptron.ipynb"}
def run(name):
    path=ROOT/"notebooks"/NAMES[name]
    book=nbformat.read(path,as_version=4)
    for cell in book.cells:
        if cell.cell_type=="code":cell.outputs=[];cell.execution_count=None
    start=time.perf_counter()
    client=NotebookClient(book,timeout=180,kernel_name="python3",resources={"metadata":{"path":str(ROOT)}})
    try:client.execute()
    finally:nbformat.write(book,path)
    outputs=[o for c in book.cells if c.cell_type=="code" for o in c.get("outputs",[])]
    result=dict(notebook=path.relative_to(ROOT).as_posix(),cells=len(book.cells),
      code=sum(c.cell_type=="code" for c in book.cells),
      executed=sum(c.cell_type=="code" and c.execution_count is not None for c in book.cells),
      png=sum("image/png" in o.get("data",{}) for o in outputs),
      errors=[o.get("evalue") for o in outputs if o.output_type=="error"],
      seconds=time.perf_counter()-start)
    out=ROOT/"assets/labs/structuredintro2015/notebook-execution";out.mkdir(parents=True,exist_ok=True)
    (out/f"{name}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("lesson",choices=["three","perceptron","all"],nargs="?",default="all")
    args=parser.parse_args()
    for name in NAMES if args.lesson=="all" else [args.lesson]:run(name)
