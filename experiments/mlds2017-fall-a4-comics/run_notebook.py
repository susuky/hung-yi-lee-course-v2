from pathlib import Path
import json, time
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent

def run():
    path = ROOT / "20261121-mlds2017-fall-a4-comics.ipynb"
    start = time.perf_counter()
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=300, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.write(nb, path)
    code = [c for c in nb.cells if c.cell_type == "code"]
    result = {
        "notebook": path.name, "cells": len(nb.cells), "code_cells": len(code),
        "executed": sum(c.execution_count is not None for c in code),
        "png_outputs": sum("image/png" in o.get("data", {}) for c in code for o in c.get("outputs", [])),
        "errors": sum(o.get("output_type") == "error" for c in code for o in c.get("outputs", [])),
        "elapsed_seconds": time.perf_counter() - start,
        "training": "Loads existing 4000-step weights; one separate eight-image D/G example and one synthetic CycleGAN update."
    }
    (ROOT / "outputs/notebook-execution.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result

if __name__ == "__main__":
    run()
