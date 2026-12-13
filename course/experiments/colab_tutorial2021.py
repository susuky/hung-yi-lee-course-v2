"""Colab tutorial: executed Python/IPython/file workflows.

Run:
  python experiments/colab_tutorial2021.py --out experiments/output/colab-linear-algebra-tutorial-2021/main
The working folders are created below --out. Drive authorization is a manual notebook step.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.io import capture_output
from traitlets.config import Config

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def plain(value: Any):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [plain(x) for x in value]
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    return repr(value)


def bash_executable():
    if os.name == "nt":
        candidate = Path(r"C:\Program Files\Git\bin\bash.exe")
        if candidate.exists():
            return str(candidate)
    candidate = shutil.which("bash")
    if candidate:
        return candidate
    raise RuntimeError("This shell exercise uses Bash; run it in Colab or install Git Bash on Windows.")


class Session:
    """A real, isolated IPython session with its executed cells recorded."""

    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        config = Config()
        config.HistoryManager.hist_file = ":memory:"
        config.InteractiveShell.colors = "nocolor"
        self.shell = InteractiveShell(config=config)
        self.shell.user_ns["__name__"] = "__main__"
        self.cells = []
        self.bash = bash_executable()
        self.shell.system = self._system
        self.shell.user_ns["sys"] = sys

    def _system(self, command):
        command = self.shell.var_expand(command, depth=1)
        completed = subprocess.run(
            [self.bash, "--noprofile", "--norc", "-c", command],
            cwd=Path.cwd(), text=True, capture_output=True,
            encoding="utf-8", errors="replace",
        )
        if completed.stdout:
            print(completed.stdout, end="")
        if completed.stderr:
            print(completed.stderr, end="", file=sys.stderr)
        self.shell.user_ns["_exit_code"] = completed.returncode
        self.shell_events.append({"command": command, "exit_code": completed.returncode})
        return None

    def run(self, source, *, expected_error=None):
        self.shell_events = []
        with capture_output() as captured:
            result = self.shell.run_cell(source, store_history=True)
        error = result.error_before_exec or result.error_in_exec
        row = {
            "execution_count": result.execution_count,
            "source": source,
            "stdout": ANSI.sub("", captured.stdout),
            "stderr": ANSI.sub("", captured.stderr),
            "result": plain(result.result),
            "result_type": type(result.result).__name__,
            "error": None if error is None else {
                "type": type(error).__name__, "message": str(error)
            },
            "out_keys": sorted(self.shell.user_ns["Out"]),
            "shell_commands": list(self.shell_events),
        }
        self.cells.append(row)
        if expected_error is None and error is not None:
            raise RuntimeError(f"Cell failed: {source}\n{row}") from error
        if expected_error is not None and not isinstance(error, expected_error):
            raise AssertionError(f"Expected {expected_error.__name__}: {row}")
        return row

    def __enter__(self):
        self.previous = Path.cwd()
        os.chdir(self.folder)
        return self

    def __exit__(self, exc_type, exc, tb):
        os.chdir(self.previous)
        self.shell.history_manager.end_session()

    def packet(self, params=None, facts=None):
        return {"params": params or {}, "cells": self.cells, "facts": facts or {}}


def python_basics(folder, names=("Jeff", "Daniel", "Kevin"), count=10, radius=5.5):
    names = list(names)
    with Session(folder) as s:
        s.run('print("Hello world!")')
        loop = s.run(f"for i in range({int(count)}):\n    print(i)")
        s.run('def greeting(name):\n    print(f"Hello {name}!")')
        greetings = s.run(f"names = {names!r}\nfor person in names:\n    greeting(person)")
        s.run("import math\nclass Circle:\n    def __init__(self, radius, color='red'):\n        self.radius = radius\n        self.color = color\n    def get_area(self):\n        return math.pi * self.radius ** 2")
        area = s.run(f"small_circle = Circle({float(radius)!r})\nsmall_circle.get_area()")
        assert loop["stdout"].splitlines() == [str(i) for i in range(count)]
        assert greetings["stdout"].splitlines() == [f"Hello {name}!" for name in names]
        assert math.isclose(area["result"], math.pi * radius ** 2, rel_tol=1e-14)
        return s.packet({"names": names, "count": count, "radius": radius},
                        {"loop": list(range(count)), "greetings": greetings["stdout"].splitlines(),
                         "area": area["result"], "color": s.shell.user_ns["small_circle"].color})


def history_and_return(folder, a=1, b=2, multiplier=5):
    with Session(folder) as s:
        first = s.run(f"{a!r} + {b!r}")
        first_id = first["execution_count"]
        printed = s.run(f"print({a!r} + {b!r})")
        print_id = printed["execution_count"]
        s.run("def show_three():\n    print(3)\n\ndef return_three():\n    return 3")
        shown = s.run("shown = show_three()\nprint(type(shown).__name__)\nprint(shown)")
        returned = s.run("value = return_three()\nvalue * 5")
        reuse = s.run(f"Out[{first_id}] * {multiplier!r}")
        source = s.run(f"In[{first_id}]")
        types = s.run("(type(In).__name__, type(Out).__name__)")
        assert printed["result"] is None and print_id not in printed["out_keys"]
        assert first_id in first["out_keys"] and reuse["result"] == (a + b) * multiplier
        assert returned["result"] == 15
        return s.packet({"a": a, "b": b, "multiplier": multiplier}, {
            "expression_execution": first_id, "print_execution": print_id,
            "expression_result": first["result"], "print_result": printed["result"],
            "print_stdout": printed["stdout"].strip(), "print_cached": False,
            "show_function_stdout": shown["stdout"].splitlines(),
            "return_function_product": returned["result"],
            "reused_product": reuse["result"], "input_source": source["result"],
            "history_types": types["result"],
        })


def execution_order(folder, initial=10, changed=3, scale=2):
    with Session(folder) as s:
        s.run(f"a = {initial!r}")
        s.run(f"b = {scale!r} * a")
        before = s.run("(a, b)")
        edited_source = f"a = {changed!r}"
        after_edit = [s.shell.user_ns["a"], s.shell.user_ns["b"]]
        s.run(edited_source)
        stale = s.run("(a, b)")
        s.run(f"b = {scale!r} * a")
        fresh = s.run("(a, b)")
        assert after_edit == [initial, scale * initial]
        assert stale["result"] == [changed, scale * initial]
        assert fresh["result"] == [changed, scale * changed]
        return s.packet({"initial": initial, "changed": changed, "scale": scale}, {
            "before_edit": before["result"], "edited_source": edited_source,
            "after_edit_before_run": after_edit, "after_a_only": stale["result"],
            "after_b_rerun": fresh["result"],
        })


def errors_and_state(folder, name="Mina"):
    with Session(folder) as s:
        missing = s.run("greeting('Mina')", expected_error=NameError)
        s.run('def greeting(name):\n    return f"Hello {name}!"')
        fixed = s.run(f"greeting({name!r})")
        absent = s.run("from pathlib import Path\nPath('missing.txt').read_text(encoding='utf-8')",
                       expected_error=FileNotFoundError)
        s.run("Path('notes.txt').write_text('read me', encoding='utf-8')")
        found = s.run("Path('notes.txt').read_text(encoding='utf-8')")
        return s.packet({"name": name}, {
            "missing_definition": missing["error"]["type"],
            "after_definition": fixed["result"],
            "missing_file": absent["error"]["type"], "after_correct_path": found["result"],
        })


def shell_and_paths(folder, message="hi", filename="example.json"):
    with Session(folder) as s:
        root = Path.cwd()
        (root / "sample_data").mkdir(exist_ok=True)
        fixture = {"x": [1, 2, 3], "label": "tutorial"}
        (root / "sample_data" / filename).write_text(json.dumps(fixture), encoding="utf-8")
        start = s.run("%pwd")
        child = s.run("!cd sample_data")
        after_child = s.run("%pwd")
        s.run("%cd sample_data")
        after_magic = s.run("%pwd")
        shell_pwd = s.run("!pwd")
        listing = s.run("!ls")
        s.run(f"!cp {filename} ..")
        s.run("%cd ..")
        copied = s.run("!ls")
        assert Path(filename).exists()
        s.run(f"!mv {filename} renamed.json")
        renamed = s.run("!ls")
        assert not Path(filename).exists() and Path("renamed.json").exists()
        text = s.run(f"!echo {message}")
        cat = s.run("!cat renamed.json")
        s.run("!rm renamed.json")
        final = s.run("!ls")
        assert not Path("renamed.json").exists()
        assert (root / "sample_data" / filename).exists()
        assert Path(after_child["result"]) == root
        assert Path(after_magic["result"]) == root / "sample_data"
        return s.packet({"message": message, "filename": filename}, {
            "start": start["result"], "after_bang_cd": after_child["result"],
            "after_magic_cd": after_magic["result"], "shell_pwd": shell_pwd["stdout"].strip(),
            "sample_listing": listing["stdout"].splitlines(),
            "after_copy": copied["stdout"].splitlines(),
            "after_rename": renamed["stdout"].splitlines(),
            "echo": text["stdout"].strip(), "copied_content": json.loads(cat["stdout"]),
            "final_listing": final["stdout"].splitlines(), "original_remains": True,
            "renamed_copy_removed": True,
        })


def script_editing(folder, count=5, offset=1):
    count, offset = int(count), int(offset)
    original = f"for j in range({count}):\n    print(j)\n"
    added = f"for j in range({count}):\n    print(j)\n    print(j + {offset})\n"
    replaced = f"for j in range({count}):\n    print(j + {offset})\n"
    with Session(folder) as s:
        s.run("from pathlib import Path")
        s.run(f"Path('demo.py').write_text({original!r}, encoding='utf-8')")
        original_cat = s.run("!cat demo.py")
        original_run = s.run("!python demo.py")
        s.run(f"Path('demo.py').write_text({added!r}, encoding='utf-8')")
        added_cat = s.run("!cat demo.py")
        added_run = s.run("!python demo.py")
        s.run(f"Path('demo.py').write_text({replaced!r}, encoding='utf-8')")
        replaced_run = s.run("!python demo.py")
        s.run(f"Path('demo.py').write_text({original!r}, encoding='utf-8')")
        rewritten = s.run("!python demo.py")
        values = lambda row: [int(x) for x in row["stdout"].splitlines()]
        assert values(original_run) == list(range(count))
        assert values(added_run) == [v for j in range(count) for v in (j, j + offset)]
        assert values(replaced_run) == [j + offset for j in range(count)]
        assert values(rewritten) == list(range(count))
        return s.packet({"count": count, "offset": offset}, {
            "original_source": original_cat["stdout"], "original_output": values(original_run),
            "added_source": added_cat["stdout"], "added_output": values(added_run),
            "replaced_source": replaced, "replaced_output": values(replaced_run),
            "rerun_writer_output": values(rewritten),
        })


def magics(folder, first_line="first", second_line="second"):
    with Session(folder) as s:
        s.run(f"%%writefile message.txt\n{first_line}\n{second_line}\n")
        read = s.run("from pathlib import Path\nPath('message.txt').read_text(encoding='utf-8')")
        s.run("%%capture captured\nprint('captured text')")
        capture = s.run("captured.stdout")
        s.run("!mkdir empty_folder")
        created = Path("empty_folder").is_dir()
        s.run("!touch scratch.txt")
        touched = Path("scratch.txt").stat().st_size
        s.run("!rm scratch.txt")
        s.run("!rmdir empty_folder")
        return s.packet({"first_line": first_line, "second_line": second_line}, {
            "file_text": read["result"], "captured_stdout": capture["result"],
            "directory_created": created, "touched_bytes": touched,
            "directory_removed": not Path("empty_folder").exists(),
            "file_removed": not Path("scratch.txt").exists(),
        })


def notebook_file(folder, initial=7, edited=9):
    folder = Path(folder)
    with Session(folder) as s:
        first_source = f"number = {initial!r}\nnumber"
        first = s.run(first_source)
        nb = nbformat.v4.new_notebook(cells=[
            nbformat.v4.new_markdown_cell("# My experiment\nThe following cell records one result."),
            nbformat.v4.new_code_cell(first_source,
                execution_count=first["execution_count"],
                outputs=[nbformat.v4.new_output("execute_result",
                    data={"text/plain": repr(first["result"])},
                    execution_count=first["execution_count"])]),
        ])
        nb.cells[1].source = f"number = {edited!r}\nnumber"
        nbformat.write(nb, "saved-example.ipynb")
        loaded = nbformat.read("saved-example.ipynb", as_version=4)
        saved_source = loaded.cells[1].source
        saved_output = loaded.cells[1].outputs[0].data["text/plain"]
        assert saved_source == f"number = {edited!r}\nnumber"
        assert saved_output == repr(initial)
        packet = s.packet({"initial": initial, "edited": edited}, {
            "cell_types": [c.cell_type for c in loaded.cells],
            "saved_source": saved_source, "saved_output": saved_output,
            "saved_execution_count": loaded.cells[1].execution_count,
            "file": str((Path.cwd() / "saved-example.ipynb").resolve()),
        })
    with Session(folder / "fresh_runtime") as fresh:
        missing = fresh.run("number", expected_error=NameError)
        rerun = fresh.run(saved_source)
        packet["fresh_session"] = fresh.cells
        packet["facts"]["fresh_before_execution"] = missing["error"]["type"]
        packet["facts"]["fresh_after_execution"] = rerun["result"]
    return packet


def complete_workflow(folder, values=(1, 2, 3, 4), factor=1):
    values = list(values)
    folder = Path(folder)
    with Session(folder) as s:
        s.run("from pathlib import Path\nimport csv")
        s.run(f"values = {values!r}\nwith open('input.csv', 'w', newline='', encoding='utf-8') as f:\n    writer = csv.writer(f)\n    writer.writerow(['x'])\n    writer.writerows([[x] for x in values])")
        s.run(f"factor = {factor!r}\nwith open('input.csv', encoding='utf-8') as f:\n    xs = [float(row['x']) for row in csv.DictReader(f)]\nys = [factor * x ** 2 for x in xs]\nwith open('result.csv', 'w', newline='', encoding='utf-8') as f:\n    writer = csv.writer(f)\n    writer.writerow(['x', 'y'])\n    writer.writerows(zip(xs, ys))")
        display = s.run("!cat result.csv")
        s.run("!mkdir -p saved_files")
        s.run("!cp result.csv saved_files/result.csv")
        s.run("with open('saved_files/result.csv', encoding='utf-8') as f:\n    restored = list(csv.DictReader(f))\nrestored")
        total = s.run("sum(ys)")
        assert math.isclose(total["result"], sum(factor * x ** 2 for x in values))
        return s.packet({"values": values, "factor": factor}, {
            "x": s.shell.user_ns["xs"], "y": s.shell.user_ns["ys"],
            "sum_y": total["result"], "csv_text": display["stdout"],
            "restored": s.shell.user_ns["restored"],
            "original_file": str((Path.cwd() / "result.csv").resolve()),
            "copied_file": str((Path.cwd() / "saved_files/result.csv").resolve()),
        })


def official_replay(folder, official_notebook):
    nb = nbformat.read(official_notebook, as_version=4)
    adaptation = []
    with Session(folder) as s:
        base = Path.cwd()
        (base / "sample_data").mkdir(exist_ok=True)
        fixture = {"purpose": "file-copy exercise", "values": [1, 2, 3]}
        (base / "sample_data/anscombe.json").write_text(json.dumps(fixture), encoding="utf-8")
        for index, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            original = cell.source
            if "drive.mount" in original:
                adaptation.append({"cell": index, "status": "manual_google_authorization",
                                   "source": original})
                continue
            executed = original
            stripped = original.strip()
            if stripped == "pwd":
                executed = "%pwd"
            elif stripped == "cd /content/sample_data":
                executed = "%cd sample_data"
            elif stripped == "cd /content":
                executed = "%cd .."
            elif stripped == "!cp anscombe.json /content":
                executed = "!cp anscombe.json .."
            result = s.run(executed)
            adaptation.append({"cell": index, "status": "executed",
                               "original_source": original, "executed_source": executed,
                               "execution_count": result["execution_count"]})
        return s.packet({}, {
            "source": str(official_notebook), "total_source_cells": len(nb.cells),
            "source_code_cells": sum(c.cell_type == "code" for c in nb.cells),
            "executed_code_cells": len(s.cells), "manual_drive_cells": 1,
            "path_mapping": {"/content": str(base), "/content/sample_data": str(base / "sample_data")},
            "file_fixture": fixture, "cell_mapping": adaptation,
        })


def build(out, source_notebook, *, count=10, radius=5.5, offset=1, factor=1):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    prior_path = os.environ.get("PATH", "")
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + prior_path
    cases = {
        "python_basics": python_basics(out / "python_basics", count=count, radius=radius),
        "history": history_and_return(out / "history"),
        "execution_order": execution_order(out / "execution_order"),
        "errors": errors_and_state(out / "errors"),
        "shell_paths": shell_and_paths(out / "shell_paths"),
        "scripts": script_editing(out / "scripts", offset=offset),
        "magics": magics(out / "magics"),
        "notebook_file": notebook_file(out / "notebook_file"),
        "workflow": complete_workflow(out / "workflow", factor=factor),
        "official": official_replay(out / "official", Path(source_notebook).resolve()),
    }
    executed = sum(len(c["cells"]) + len(c.get("fresh_session", [])) for c in cases.values())
    expected_errors = [
        {"case": name, "execution_count": row["execution_count"], **row["error"]}
        for name, case in cases.items()
        for row in case["cells"] + case.get("fresh_session", [])
        if row["error"]
    ]
    report = {"status": "passed", "lesson_id": "colab-linear-algebra-tutorial-2021",
              "python": sys.version, "shell": bash_executable(), "cases": cases,
              "case_count": len(cases), "executed_cells": executed,
              "expected_learning_errors": expected_errors, "drive_authorization_executed": False}
    (out / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="experiments/output/colab-linear-algebra-tutorial-2021/main")
    parser.add_argument("--official", default="sources/code/la2021-colab-tutorial/Google_Colab_Tutorial_LA_Version.ipynb")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--radius", type=float, default=5.5)
    parser.add_argument("--offset", type=int, default=1)
    parser.add_argument("--factor", type=float, default=1)
    args = parser.parse_args()
    report = build(args.out, args.official, count=args.count, radius=args.radius, offset=args.offset, factor=args.factor)
    print(json.dumps({k: report[k] for k in ["status", "case_count", "executed_cells", "expected_learning_errors"]}, ensure_ascii=False))
