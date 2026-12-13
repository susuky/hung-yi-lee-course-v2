"""2023 Hill Cipher workflow, using the existing exact modular solution.

The official 2023 main is embedded verbatim. Each experiment records actual
IPython execution, actual returned values, and the generated teaching files.
"""
from pathlib import Path
import argparse
import ast
import contextlib
import json
import os
import re
import shutil
import zipfile
import numpy as np
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from traitlets.config import Config

BASE = "20261117-eightyfourth-la-hill-cipher2023"
MATH_SOURCE = 'import numpy as np\nimport sympy as sp\n\nALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ_.,?!"\n\ndef string_to_matrix(text):\n    values = [ALPHABET.index(c) for c in text]\n    return np.array(values, dtype=np.int64).reshape(-1, 3).T\n\ndef matrix_to_string(matrix):\n    return "".join(ALPHABET[int(v)] for v in matrix.T.ravel())\n\ndef mod_inv(key):\n    A = sp.Matrix(key)\n    determinant = int(A.det())\n    factor = pow(determinant, -1, 31)\n    B = (factor * A.adjugate()).applyfunc(lambda x: int(x) % 31)\n    return np.array(B.tolist(), dtype=np.int64)\n\ndef decode(cipher, key):\n    A = np.array([int(v) for v in key.split()], dtype=np.int64)\n    A = A.reshape(3, 3)\n    C = string_to_matrix(cipher)\n    P = mod_inv(A) @ C % 31\n    return matrix_to_string(P)\n\ndef get_key(cipher, plain):\n    P = string_to_matrix(plain)\n    C = string_to_matrix(cipher)\n    A = C @ mod_inv(P) % 31\n    return " ".join(str(int(v)) for v in A.ravel())\n'
OFFICIAL_MAIN_SOURCE = "# @title\nimport sys\n\ndef main(stu_id: str):\n    with open(f'{stu_id}.txt', 'r') as fi:\n        problems = fi.read().split('\\n')\n        p1_cipher, p1_key = problems[:2]\n        #print(p1_cipher)\n        #print(p1_key)\n        p2_cipher1, p2_plain1, p2_cipher2 = problems[3:]\n\n    p1_plain = decode(p1_cipher, p1_key)\n    p2_key = get_key(p2_cipher1, p2_plain1)\n    p2_plain2 = decode(p2_cipher2, p2_key)\n\n    with open(f'{stu_id}_ans.txt', 'w') as fo:\n        fo.write(f'{stu_id}\\n')\n        fo.write(f'{p1_plain}\\n')\n        fo.write(f'{p2_key}\\n')\n        fo.write(f'{p2_plain2}')"
OFFICIAL_P1_SOURCE = "import numpy as np\n\ndef decode(cipher, key):\n\n    # TODO\n\n    '''\n    Decode ciphertext with public key.\n\n    Arguments:\n        cipher: str, ciphertext\n        key: str, public key\n\n    Return:\n        plain: str, plaintext\n    '''\n\n    plain = ''\n\n    return plain"
OFFICIAL_P2_SOURCE = "import numpy as np\n\ndef get_key(cipher, plain):\n\n    # TODO\n\n    '''\n    Calculate public key with ciphertext and plaintext.\n\n    Arguments:\n        cipher: str, ciphertext\n        plain: str, plaintext\n\n    Return:\n        key: str, public key\n    '''\n\n    key = ''\n\n    return key"
P1_DEPENDENT_SOURCE = 'import numpy as np\nimport sympy as sp\n\nALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ_.,?!"\n\ndef string_to_matrix(text):\n    values = [ALPHABET.index(c) for c in text]\n    return np.array(values, dtype=np.int64).reshape(-1, 3).T\n\ndef matrix_to_string(matrix):\n    return "".join(ALPHABET[int(v)] for v in matrix.T.ravel())\n\ndef decode(cipher, key):\n    A = np.array([int(v) for v in key.split()], dtype=np.int64)\n    A = A.reshape(3, 3)\n    C = string_to_matrix(cipher)\n    P = mod_inv(A) @ C % 31\n    return matrix_to_string(P)\n'
P2_DEPENDENT_SOURCE = 'import numpy as np\nimport sympy as sp\n\nALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ_.,?!"\n\ndef string_to_matrix(text):\n    values = [ALPHABET.index(c) for c in text]\n    return np.array(values, dtype=np.int64).reshape(-1, 3).T\n\ndef matrix_to_string(matrix):\n    return "".join(ALPHABET[int(v)] for v in matrix.T.ravel())\n\ndef get_key(cipher, plain):\n    P = string_to_matrix(plain)\n    C = string_to_matrix(cipher)\n    A = C @ mod_inv(P) % 31\n    return " ".join(str(int(v)) for v in A.ravel())\n'
P1_COMPLETE_SOURCE = 'import numpy as np\nimport sympy as sp\n\nALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ_.,?!"\n\ndef string_to_matrix(text):\n    values = [ALPHABET.index(c) for c in text]\n    return np.array(values, dtype=np.int64).reshape(-1, 3).T\n\ndef matrix_to_string(matrix):\n    return "".join(ALPHABET[int(v)] for v in matrix.T.ravel())\n\ndef mod_inv(key):\n    A = sp.Matrix(key)\n    determinant = int(A.det())\n    factor = pow(determinant, -1, 31)\n    B = (factor * A.adjugate()).applyfunc(lambda x: int(x) % 31)\n    return np.array(B.tolist(), dtype=np.int64)\n\ndef decode(cipher, key):\n    A = np.array([int(v) for v in key.split()], dtype=np.int64)\n    A = A.reshape(3, 3)\n    C = string_to_matrix(cipher)\n    P = mod_inv(A) @ C % 31\n    return matrix_to_string(P)\n'
P2_COMPLETE_SOURCE = 'import numpy as np\nimport sympy as sp\n\nALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ_.,?!"\n\ndef string_to_matrix(text):\n    values = [ALPHABET.index(c) for c in text]\n    return np.array(values, dtype=np.int64).reshape(-1, 3).T\n\ndef matrix_to_string(matrix):\n    return "".join(ALPHABET[int(v)] for v in matrix.T.ravel())\n\ndef mod_inv(key):\n    A = sp.Matrix(key)\n    determinant = int(A.det())\n    factor = pow(determinant, -1, 31)\n    B = (factor * A.adjugate()).applyfunc(lambda x: int(x) % 31)\n    return np.array(B.tolist(), dtype=np.int64)\n\ndef get_key(cipher, plain):\n    P = string_to_matrix(plain)\n    C = string_to_matrix(cipher)\n    A = C @ mod_inv(P) % 31\n    return " ".join(str(int(v)) for v in A.ravel())\n'
MOD_INV_SOURCE = 'def mod_inv(key):\n    A = sp.Matrix(key)\n    determinant = int(A.det())\n    factor = pow(determinant, -1, 31)\n    B = (factor * A.adjugate()).applyfunc(lambda x: int(x) % 31)\n    return np.array(B.tolist(), dtype=np.int64)\n'

FIXTURES = {
    "format": {
        "input": "LBXJKZYNB,FZFYD\n14 30 9 8 15 21 2 12 24\n\nTFBS.QML?\nS_WOKEISM\nY.J!FUMXW",
        "source": "2023 PDF pages 17-18",
    },
    "left": {
        "input": "IVXOVNEU_NG.THK\n18 11 22 26 0 3 16 15 16\n\nZ.XIAHKLM\nEXCEPT_I_\nGTKWUVQVV",
        "source": "2023 PDF page 22, left example; also existing 2021 PDF",
    },
    "right": {
        "input": "XB?WOCEG.?.KTYC\n6 30 19 11 7 6 27 2 3\n\nHZMM.PYBY\nSO_WE_FAK\nBQJVE.,G,",
        "source": "2023 PDF page 22, right example; also existing 2021 PDF",
    },
}
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)

class Session:
    """An actual IPython session with in-memory input history."""
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        config = Config()
        config.HistoryManager.hist_file = ":memory:"
        config.InteractiveShell.colors = "nocolor"
        self.shell = InteractiveShell(config=config)
        self.shell.user_ns["__name__"] = "__main__"
        self.cells = []

    def run(self, source, *, expected_error=None, allow_error=False):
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
        }
        self.cells.append(row)
        if error is not None and expected_error is None and not allow_error:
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

    def packet(self, kind, settings, facts):
        return {"kind": kind, "settings": plain(settings),
                "cells": self.cells, "facts": plain(facts)}

def math_namespace():
    ns = {"__name__": "existing_exact_math"}
    exec(MATH_SOURCE, ns)
    return ns

def input_setup(source, student_id):
    return (
        "from pathlib import Path\n"
        f"stu_id = {student_id!r}\n"
        f"input_text = {source!r}\n"
        "Path(stu_id + '.txt').write_text(input_text, encoding='utf-8')\n"
        "Path(stu_id + '_ans.txt').unlink(missing_ok=True)\n"
        "print(repr(input_text.split('\\n')))"
    )

def read_answer(folder, student_id):
    path = Path(folder) / (student_id + "_ans.txt")
    if not path.exists():
        return None
    answer = path.read_text(encoding="utf-8")
    return {"lines": answer.split("\n"),
            "ends_in_newline": answer.endswith("\n")}

def run_input(folder, input_text, student_id="B10901112", expected_error=None):
    with Session(folder) as s:
        s.run(input_setup(input_text, student_id))
        s.run(MATH_SOURCE)
        s.run(OFFICIAL_MAIN_SOURCE)
        called = s.run("main(stu_id)", expected_error=expected_error, allow_error=True)
        answer = read_answer(s.folder, student_id)
        return s.packet("official_main", {"student_id": student_id, "input_text": input_text},
                        {"input_items": input_text.split("\n"),
                         "call_error": called["error"], "answer": answer})

def official_case(folder, fixture="format", student_id="B10901112",
                  blank_line=True, trailing_newline=False):
    lines = FIXTURES[fixture]["input"].split("\n")
    if not blank_line:
        del lines[2]
    text = "\n".join(lines) + ("\n" if trailing_newline else "")
    packet = run_input(folder, text, student_id)
    packet["settings"].update(fixture=fixture, blank_line=bool(blank_line),
                              trailing_newline=bool(trailing_newline))
    packet["facts"]["source"] = FIXTURES[fixture]["source"]
    return packet

def definition_order(folder, fixture="format", placeholder=""):
    values = FIXTURES[fixture]["input"].split("\n")
    cipher, key = values[:2]
    draft = (
        "import numpy as np\n\n"
        "def decode(cipher, key):\n"
        f"    plain = {placeholder!r}\n"
        "    return plain\n"
    )
    with Session(folder) as s:
        s.run(MATH_SOURCE)
        s.run(draft)
        before = s.run(f"decode({cipher!r}, {key!r})")
        edited_source = P1_DEPENDENT_SOURCE
        after_edit = s.run(f"decode({cipher!r}, {key!r})")
        s.run(edited_source)
        after_run = s.run(f"decode({cipher!r}, {key!r})")
        return s.packet("definition_order",
                        {"fixture": fixture, "placeholder": placeholder},
                        {"draft_source": draft, "edited_source": edited_source,
                         "before_edit": before["result"],
                         "after_edit_before_run": after_edit["result"],
                         "after_definition_run": after_run["result"]})

def return_contract(folder, fixture="format"):
    text = FIXTURES[fixture]["input"]
    cipher, key = text.split("\n")[:2]
    with Session(folder) as s:
        s.run(input_setup(text, "DEMO"))
        s.run(MATH_SOURCE)
        s.run(OFFICIAL_MAIN_SOURCE)
        s.run(
            "exact_decode = decode\n"
            "def show_plain(cipher, key):\n"
            "    print(exact_decode(cipher, key))\n\n"
            "def return_plain(cipher, key):\n"
            "    return exact_decode(cipher, key)\n"
        )
        shown = s.run(f"shown = show_plain({cipher!r}, {key!r})\nprint(type(shown).__name__)\nprint(shown)")
        returned = s.run(f"returned = return_plain({cipher!r}, {key!r})\nprint(type(returned).__name__)\nreturned")
        printed_main = s.run("decode = show_plain\nmain(stu_id)")
        print_answer = read_answer(s.folder, "DEMO")
        s.run("decode = return_plain\nmain(stu_id)")
        return_answer = read_answer(s.folder, "DEMO")
        return s.packet("return_contract", {"fixture": fixture},
                        {"shown_stdout": shown["stdout"].splitlines(),
                         "shown_value": s.shell.user_ns["shown"],
                         "returned_value": returned["result"],
                         "main_with_print_stdout": printed_main["stdout"].splitlines(),
                         "answer_with_print": print_answer,
                         "answer_with_return": return_answer})

def export_cell(filename):
    # The Path call removes this experiment's previous generated export, so
    # rerunning a cell does not open an interactive overwrite question.
    return (
        "from pathlib import Path\n"
        f"Path({filename!r}).unlink(missing_ok=True)\n"
        f"%history -l 1 -f {json.dumps(filename, ensure_ascii=False)}"
    )

def definition_source(target, complete=False):
    if target == "p1":
        return P1_COMPLETE_SOURCE if complete else P1_DEPENDENT_SOURCE
    if target == "p2":
        return P2_COMPLETE_SOURCE if complete else P2_DEPENDENT_SOURCE
    raise ValueError("target must be 'p1' or 'p2'")

def history_export(folder, target="p1", preceding="definition",
                   filename="p1.py", fixture="format", complete=False):
    text = FIXTURES[fixture]["input"]
    with Session(folder) as s:
        s.run(input_setup(text, "DEMO"))
        s.run(MATH_SOURCE)
        s.run(OFFICIAL_MAIN_SOURCE)
        definition = s.run(definition_source(target, complete))
        if preceding == "must_run":
            previous = s.run("stu_id = 'DEMO'\nmain(stu_id)")
        elif preceding == "print":
            previous = s.run("print('The answer file was written.')")
        elif preceding == "definition":
            previous = definition
        else:
            raise ValueError("preceding must be definition, must_run, or print")
        exported = s.run(export_cell(filename))
        source = (s.folder / filename).read_text(encoding="utf-8")
        functions = [node.name for node in ast.parse(source).body
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        return s.packet("history_export",
                        {"target": target, "preceding": preceding,
                         "filename": filename, "fixture": fixture, "complete": complete},
                        {"definition_execution": definition["execution_count"],
                         "previous_execution": previous["execution_count"],
                         "export_execution": exported["execution_count"],
                         "previous_source": previous["source"],
                         "exported_source": source,
                         "top_level_function_names": functions,
                         "export_stdout": exported["stdout"].splitlines()})

def export_dependency(folder, target="p1", fixture="format"):
    folder = Path(folder).resolve()
    export = history_export(folder / "history", target=target, fixture=fixture,
                            filename=target + ".py", complete=False)
    source = export["facts"]["exported_source"]
    data = FIXTURES[fixture]["input"].split("\n")
    expression = (f"decode({data[0]!r}, {data[1]!r})" if target == "p1"
                  else f"get_key({data[3]!r}, {data[4]!r})")
    with Session(folder / "fresh_namespace") as s:
        imported = s.run(source)
        missing = s.run(expression, expected_error=NameError)
        s.run(MOD_INV_SOURCE)
        working = s.run(expression)
        packet = s.packet("export_dependency", {"target": target, "fixture": fixture},
                          {"definition_error": imported["error"],
                           "call_without_helper": missing["error"],
                           "call_with_helper": working["result"],
                           "called_expression": expression,
                           "exported_function_names": export["facts"]["top_level_function_names"]})
        packet["export_session"] = export
        return packet

def complete_workflow(folder, fixture="format", student_id="B10901112"):
    text = FIXTURES[fixture]["input"]
    with Session(folder) as s:
        s.run(input_setup(text, student_id))
        s.run(MATH_SOURCE)
        s.run(OFFICIAL_MAIN_SOURCE)
        s.run("main(stu_id)")
        initial_answer = read_answer(s.folder, student_id)
        s.run(P1_COMPLETE_SOURCE)
        s.run(export_cell("p1.py"))
        s.run(P2_COMPLETE_SOURCE)
        s.run(export_cell("p2.py"))
        package_source = (
            "import shutil, zipfile\n"
            "package = Path(stu_id + '_HW2')\n"
            "package.mkdir(parents=True, exist_ok=True)\n"
            "names = [stu_id + '_ans.txt', 'p1.py', 'p2.py']\n"
            "for name in names:\n"
            "    shutil.copyfile(name, package / name)\n"
            "with zipfile.ZipFile(stu_id + '_HW2.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:\n"
            "    for name in names:\n"
            "        archive.write(package / name, arcname=(package / name).as_posix())\n"
            "with zipfile.ZipFile(stu_id + '_HW2.zip') as archive:\n"
            "    members = archive.namelist()\n"
            "    answer_rows = archive.read((package / names[0]).as_posix()).decode('utf-8').splitlines()\n"
            "print('\\n'.join(members))\n"
            "print(answer_rows)"
        )
        s.run(package_source)
        data = text.split("\n")
        fresh = (
            "p1_namespace = {'__name__': 'exported_p1'}\n"
            "p2_namespace = {'__name__': 'exported_p2'}\n"
            "exec(Path('p1.py').read_text(encoding='utf-8'), p1_namespace)\n"
            "exec(Path('p2.py').read_text(encoding='utf-8'), p2_namespace)\n"
            f"p1_plain = p1_namespace['decode']({data[0]!r}, {data[1]!r})\n"
            f"p2_key = p2_namespace['get_key']({data[3]!r}, {data[4]!r})\n"
            f"p2_plain = p1_namespace['decode']({data[5]!r}, p2_key)\n"
            "(p1_plain, p2_key, p2_plain)"
        )
        called = s.run(fresh)
        return s.packet("complete_workflow", {"fixture": fixture, "student_id": student_id},
                        {"answer": initial_answer,
                         "zip_members": s.shell.user_ns["members"],
                         "zip_answer_rows": s.shell.user_ns["answer_rows"],
                         "exported_functions_result": called["result"],
                         "files": [str((s.folder / student_id).with_name(student_id + "_HW2") / name)
                                   for name in s.shell.user_ns["names"]],
                         "archive": str(s.folder / (student_id + "_HW2.zip"))})

def synthetic_workflow(folder, p1_key=((4,9,-2),(3,5,7),(1,-6,11)),
                       p1_plain="MEET_AT_NOON!", p2_key=((2,1,0),(0,3,1),(1,0,7)),
                       known_plain="BAAABAAAB", p2_plain="CATDOG", student_id="LEARN2023"):
    ns = math_namespace()
    first = np.asarray(p1_key, dtype=np.int64).reshape(3,3)
    second = np.asarray(p2_key, dtype=np.int64).reshape(3,3)
    def padded(text):
        return text + text[-1] * (-len(text) % 3)
    first_plain = padded(p1_plain)
    last_plain = padded(p2_plain)
    known = ns["string_to_matrix"](known_plain)
    ns["mod_inv"](known)
    first_matrix = ns["string_to_matrix"](first_plain)
    last_matrix = ns["string_to_matrix"](last_plain)
    first_cipher = first @ first_matrix % 31
    known_cipher = second @ known % 31
    last_cipher = second @ last_matrix % 31
    rows = [ns["matrix_to_string"](first_cipher),
            " ".join(str(int(v)) for v in first.ravel()), "",
            ns["matrix_to_string"](known_cipher), known_plain,
            ns["matrix_to_string"](last_cipher)]
    packet = run_input(folder, "\n".join(rows), student_id)
    packet["kind"] = "synthetic_workflow"
    packet["settings"] = plain({
        "p1_key": first, "p1_plain": p1_plain, "p2_key": second,
        "known_plain": known_plain, "p2_plain": p2_plain, "student_id": student_id})
    packet["facts"].update(
        padded_p1=first_plain, padded_p2=last_plain,
        p1_plain_matrix=plain(first_matrix), p1_cipher_matrix=plain(first_cipher),
        known_plain_matrix=plain(known), known_cipher_matrix=plain(known_cipher),
        p2_plain_matrix=plain(last_matrix), p2_cipher_matrix=plain(last_cipher))
    return packet

def save_packet(path, packet):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(packet), ensure_ascii=False, indent=2), encoding="utf-8")

def count_cells(value):
    if isinstance(value, dict):
        return (len(value.get("cells", []))
                + sum(count_cells(v) for k,v in value.items() if k != "cells"))
    if isinstance(value, list):
        return sum(count_cells(v) for v in value)
    return 0

def build(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    packets = {}
    for fixture in FIXTURES:
        packets["official_" + fixture] = official_case(output / ("official_" + fixture), fixture=fixture)
    packets["missing_separator"] = official_case(output / "missing_separator", blank_line=False)
    packets["final_newline"] = official_case(output / "final_newline", trailing_newline=True)
    packets["definition_order"] = definition_order(output / "definition_order")
    packets["return_contract"] = return_contract(output / "return_contract")
    packets["history_p1"] = history_export(output / "history_p1", target="p1", filename="p1.py")
    packets["history_p2"] = history_export(output / "history_p2", target="p2", filename="p2.py")
    packets["history_after_must_run"] = history_export(output / "history_after_must_run", preceding="must_run")
    packets["dependency_p1"] = export_dependency(output / "dependency_p1", target="p1")
    packets["dependency_p2"] = export_dependency(output / "dependency_p2", target="p2")
    packets["complete_package"] = complete_workflow(output / "complete_package")
    packets["synthetic"] = synthetic_workflow(output / "synthetic")
    report = {"base": BASE, "case_count": len(packets), "executed_cells": count_cells(packets),
              "cases": packets}
    save_packet(output / "results.json", report)
    print(json.dumps({"cases": len(packets), "executed_cells": count_cells(packets),
                      "path": str(output / "results.json")}, ensure_ascii=False))
    return report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/output/hill-cipher-2023-workflow/main")
    arguments = parser.parse_args()
    build(arguments.output)
