from pathlib import Path
import argparse
import nbformat
from nbclient import NotebookClient

def main():
    parser=argparse.ArgumentParser(description="Execute one Attention notebook and save all outputs.")
    parser.add_argument("notebook",type=Path)
    parser.add_argument("--kernel",default="python3")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--timeout",type=int,default=1200)
    args=parser.parse_args()
    source=args.notebook.resolve()
    output=(args.output or source.with_name(source.stem+"-executed.ipynb")).resolve()
    nb=nbformat.read(source,as_version=4)
    NotebookClient(nb,timeout=args.timeout,kernel_name=args.kernel,
        resources={"metadata":{"path":str(source.parent)}}).execute()
    output.parent.mkdir(parents=True,exist_ok=True)
    nbformat.write(nb,output)
    code=sum(c.cell_type=="code" for c in nb.cells)
    print(f"Saved {output} ({code} code cells)")
if __name__=="__main__":
    main()
