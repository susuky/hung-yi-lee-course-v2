"""Run small, real IPython/PyTorch examples for the course tools lesson."""
from pathlib import Path
import contextlib
import csv
import io
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".qa/morning-coursetools2026-deps"))
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
import IPython
import torch

OUT = ROOT / "experiments/output/morning-coursetools2026"
EXAMPLES = ROOT / "assets/examples/morning-coursetools2026"
WORK = OUT / "workspace"
for folder in (OUT, EXAMPLES, WORK, WORK / "sample_data"):
    folder.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
os.chdir(WORK)

shell = InteractiveShell.instance()
shell.colors = "nocolor"
trace = []


def cell(source, label):
    with capture_output() as captured:
        result = shell.run_cell(source, store_history=True)
    error = result.error_before_exec or result.error_in_exec
    row = {
        "label": label, "source": source,
        "execution_count": shell.execution_count - 1,
        "stdout": captured.stdout, "stderr": captured.stderr,
        "result": repr(result.result),
        "error": None if error is None else type(error).__name__ + ": " + str(error),
    }
    trace.append(row)
    return row


cell("rate = 2", "set_rate_2")
cell("total = rate * 3\nprint(total)", "calculate_total")
cell("rate = 5\nprint(rate, total)", "change_rate_without_recalculating")
cell("total = rate * 3\nprint(rate, total)", "recalculate_total")
cell("from pathlib import Path\nPath('answer.txt').write_text(str(total), encoding='utf-8')\nprint(Path('answer.txt').read_text(encoding='utf-8'))", "write_answer")
cwd_initial = os.getcwd()
cell("!cd sample_data", "child_shell_cd")
cwd_after_bang = os.getcwd()
cell("%pwd", "pwd_after_child_shell")
cell("%cd sample_data", "ipython_cd")
cwd_after_magic = os.getcwd()
cell("%pwd", "pwd_after_magic")
cell("%cd ..", "return_to_workspace")
directory = {
    "initial": cwd_initial,
    "after_bang_cd": cwd_after_bang,
    "after_magic_cd": cwd_after_magic,
    "bang_changed_parent": cwd_initial != cwd_after_bang,
    "magic_changed_parent": cwd_initial != cwd_after_magic,
}

# These four rows are authored teaching data, not a course submission.
training_rows = [(-1.5, -2.0), (-0.5, 0.0), (0.5, 2.0), (1.5, 4.0)]
with (WORK / "train.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["x", "y"])
    writer.writerows(training_rows)
x = torch.tensor([[r[0]] for r in training_rows], dtype=torch.float64)
y = torch.tensor([[r[1]] for r in training_rows], dtype=torch.float64)
model = torch.nn.Linear(1, 1, dtype=torch.float64)
with torch.no_grad():
    model.weight.zero_()
    model.bias.zero_()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
history = []
for step in range(21):
    with torch.no_grad():
        history.append({
            "step": step, "weight": model.weight.item(),
            "bias": model.bias.item(),
            "mse": ((model(x) - y) ** 2).mean().item(),
        })
    if step == 20:
        break
    loss = ((model(x) - y) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

test_x = torch.tensor([[-1.0], [0.0], [1.0], [2.0]], dtype=torch.float64)
with torch.no_grad():
    predictions = model(test_x).flatten().tolist()
torch.save(model.state_dict(), WORK / "model.pt")
with (WORK / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "x", "prediction"])
    for i, (v, pred) in enumerate(zip(test_x.flatten().tolist(), predictions)):
        writer.writerow([i, v, format(pred, ".9f")])

# A genuinely separate Python process has fresh variables but can open files.
fresh_code = r"""
from pathlib import Path
import csv,json
import torch
try:
    value = rate
except NameError as e:
    memory_error = type(e).__name__ + ": " + str(e)
m = torch.nn.Linear(1, 1, dtype=torch.float64)
m.load_state_dict(torch.load("model.pt", map_location="cpu", weights_only=True))
x = torch.tensor([[-1.0],[0.0],[1.0],[2.0]], dtype=torch.float64)
with torch.no_grad():
    pred = m(x).flatten().tolist()
print(json.dumps({
    "rate_in_memory": "rate" in globals(),
    "memory_error": memory_error,
    "saved_text": Path("answer.txt").read_text(encoding="utf-8"),
    "restored_weight": m.weight.item(),
    "restored_bias": m.bias.item(),
    "predictions": pred,
    "csv_rows": list(csv.DictReader(Path("predictions.csv").open(encoding="utf-8")))
}))
"""
completed = subprocess.run(
    [sys.executable, "-c", fresh_code], cwd=WORK,
    capture_output=True, text=True, encoding="utf-8", check=True,
)
fresh = json.loads(completed.stdout)
result = {
    "settings": {"python": sys.version.split()[0], "ipython": IPython.__version__,
                 "torch": torch.__version__, "device": "cpu", "dtype": "float64",
                 "training_steps": 20, "learning_rate": 0.1},
    "cell_trace": trace,
    "directory": directory,
    "training": {"rows": training_rows, "history": history,
                 "test_x": test_x.flatten().tolist(), "predictions": predictions},
    "fresh_process": fresh,
    "round_trip_max_abs_difference": max(abs(a-b) for a,b in zip(predictions,fresh["predictions"])),
    "files": {"answer": "answer.txt", "weights": "model.pt",
              "training_data": "train.csv", "predictions": "predictions.csv"},
}
(OUT / "runtime-results.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
)
for name in ("train.csv", "predictions.csv", "answer.txt", "model.pt"):
    (EXAMPLES / name).write_bytes((WORK / name).read_bytes())

# This notebook can be opened in Colab/Kaggle/Jupyter and run from top to bottom.
nb_cells = []
def md(text):
    nb_cells.append({"cell_type":"markdown","metadata":{},"source":text.splitlines(True)})
def code(text):
    nb_cells.append({"cell_type":"code","metadata":{},"source":text.splitlines(True),
                     "execution_count":None,"outputs":[]})
md("# Course tools：儲存格、檔案與重新載入\n這份範例使用自行建立的四筆資料，在 CPU 執行。")
code("from pathlib import Path\nimport csv\nimport torch\nwork = Path('course_tools_lab')\nwork.mkdir(exist_ok=True)\nprint('working directory:', Path.cwd())\nprint('CPU example; CUDA available:', torch.cuda.is_available())")
md("## 先看變數何時改變\n依序執行下列四格，留意 total 什麼時候才重新計算。")
code("rate = 2")
code("total = rate * 3\nprint(total)")
code("rate = 5\nprint(rate, total)")
code("total = rate * 3\nprint(rate, total)")
code("(work / 'answer.txt').write_text(str(total), encoding='utf-8')\nprint((work / 'answer.txt').read_text(encoding='utf-8'))")
md("## 用四筆資料訓練 y = wx + b\n初始 w=b=0，完整批次 SGD，學習率 0.1，共 20 步。")
code("rows = [(-1.5, -2.0), (-0.5, 0.0), (0.5, 2.0), (1.5, 4.0)]\nwith (work / 'train.csv').open('w', newline='', encoding='utf-8') as f:\n    writer = csv.writer(f)\n    writer.writerow(['x', 'y'])\n    writer.writerows(rows)\nx = torch.tensor([[r[0]] for r in rows], dtype=torch.float64)\ny = torch.tensor([[r[1]] for r in rows], dtype=torch.float64)\nmodel = torch.nn.Linear(1, 1, dtype=torch.float64)\nwith torch.no_grad():\n    model.weight.zero_()\n    model.bias.zero_()\noptimizer = torch.optim.SGD(model.parameters(), lr=0.1)\nfor step in range(20):\n    loss = ((model(x) - y) ** 2).mean()\n    optimizer.zero_grad()\n    loss.backward()\n    optimizer.step()\nprint('weight:', model.weight.item())\nprint('bias:', model.bias.item())\nprint('MSE:', ((model(x) - y) ** 2).mean().item())")
code("test_x = torch.tensor([[-1.0], [0.0], [1.0], [2.0]], dtype=torch.float64)\nwith torch.no_grad():\n    prediction = model(test_x).flatten().tolist()\ntorch.save(model.state_dict(), work / 'model.pt')\nwith (work / 'predictions.csv').open('w', newline='', encoding='utf-8') as f:\n    writer = csv.writer(f)\n    writer.writerow(['id', 'x', 'prediction'])\n    for i, (value, pred) in enumerate(zip(test_x.flatten().tolist(), prediction)):\n        writer.writerow([i, value, format(pred, '.9f')])\nprint((work / 'predictions.csv').read_text(encoding='utf-8'))")
md("## 重新開啟模型檔\n下面一格自行 import、設定路徑並建立模型。執行階段重啟後，先把 model.pt 放回 course_tools_lab，再直接跑這格。")
code("from pathlib import Path\nimport torch\nwork = Path('course_tools_lab')\nrestored = torch.nn.Linear(1, 1, dtype=torch.float64)\nrestored.load_state_dict(torch.load(work / 'model.pt', map_location='cpu', weights_only=True))\nquery = torch.tensor([[-1.0], [0.0], [1.0], [2.0]], dtype=torch.float64)\nwith torch.no_grad():\n    print(restored(query).flatten().tolist())")
md("## 將整個成果資料夾壓成一個檔案\nColab 的 Files 或 Kaggle 的 Output 中可下載這個 zip。若你選 Save & Run All，等該版本完成後再開 Output。")
code("import shutil\narchive = shutil.make_archive('course_tools_lab', 'zip', root_dir=work)\nprint(archive)")
notebook = {"nbformat":4, "nbformat_minor":4,
            "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                        "language_info":{"name":"python","version":sys.version.split()[0]}},
            "cells":nb_cells}
(EXAMPLES / "runtime-lab.ipynb").write_text(json.dumps(notebook,ensure_ascii=False,indent=2),encoding="utf-8")
# Execute the authored notebook's actual code cells with the same IPython engine.
shell.reset(new_session=True)
os.chdir(WORK)
notebook_outputs = []
for i, item in enumerate(nb_cells):
    if item["cell_type"] != "code":
        continue
    with capture_output() as cap:
        r = shell.run_cell("".join(item["source"]), store_history=True)
    err = r.error_before_exec or r.error_in_exec
    if err is not None:
        raise err
    item["execution_count"] = shell.execution_count - 1
    item["outputs"] = [{"output_type":"stream","name":"stdout","text":cap.stdout.splitlines(True)}] if cap.stdout else []
    notebook_outputs.append({"cell":i,"stdout":cap.stdout})
(EXAMPLES / "runtime-lab-executed.ipynb").write_text(json.dumps(notebook,ensure_ascii=False,indent=2),encoding="utf-8")
(OUT / "notebook-outputs.json").write_text(json.dumps(notebook_outputs,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"final_training":history[-1],"fresh_process":fresh,
                  "same_predictions":result["round_trip_max_abs_difference"],
                  "directory":directory,"notebook_code_cells":len(notebook_outputs)},ensure_ascii=False,indent=2))
