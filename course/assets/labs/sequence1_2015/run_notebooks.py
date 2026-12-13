"""Execute all four Sequence (1) notebooks from the project root."""
from pathlib import Path
import json,sys,time,traceback
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[3]
def run(paths=None):
    paths=paths or [ROOT/"notebooks"/f"20261122-sequence1-2015-{part}{suffix}.ipynb" for part in ["hmm-crf","perceptron-svm"] for suffix in ["","-custom"]]
    rows=[]
    for path in paths:
        path=Path(path);start=time.perf_counter();book=nbformat.read(path,as_version=4)
        for cell in book.cells:
            if cell.cell_type=="code":cell.outputs=[];cell.execution_count=None
        problem=None
        try:
            NotebookClient(book,timeout=300,kernel_name="python3",resources={"metadata":{"path":str(ROOT)}}).execute()
        except Exception as exc:
            problem={"type":type(exc).__name__,"message":str(exc),"traceback":traceback.format_exc()}
        finally:
            nbformat.write(book,path)
        code=[c for c in book.cells if c.cell_type=="code"]
        outputs=[o for c in code for o in c.get("outputs",[])]
        row={"notebook":path.relative_to(ROOT).as_posix(),"seconds":round(time.perf_counter()-start,3),"cells":len(book.cells),"code_cells":len(code),"executed_cells":sum(c.execution_count is not None for c in code),"png_outputs":sum("image/png" in o.get("data",{}) for o in outputs),"error_outputs":[{"ename":o.get("ename"),"evalue":o.get("evalue")} for o in outputs if o.get("output_type")=="error"],"exception":problem}
        rows.append(row)
        print(json.dumps(row,ensure_ascii=False),flush=True)
        report={"status":"PASS" if all(r["exception"] is None and not r["error_outputs"] and r["executed_cells"]==r["code_cells"] for r in rows) else "FAIL","python":sys.executable,"notebooks":rows}
        (ROOT/"sources/notes/20261122-sequence1-2015-full-root-notebook-execution.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        if problem:raise RuntimeError(f"Notebook failed: {path.name}") from None
    return report
if __name__=="__main__":run()
