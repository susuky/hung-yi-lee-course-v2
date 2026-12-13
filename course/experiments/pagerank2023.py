"""Focused 2023 PageRank workflow experiments; the full 2021 mathematics is reused."""
from pathlib import Path
from fractions import Fraction
import contextlib
import json
import os
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
OFFICIAL_REPO = ROOT / "sources/code/la2023-pagerank/repository"
OFFICIAL_SOURCE = (OFFICIAL_REPO/"PageRank.py").read_text(encoding="utf-8") if (OFFICIAL_REPO/"PageRank.py").exists() else ""
DATASETS = {}
EXAMPLE = [[0, 3], [1, 2, 3], [2], [0, 1]]

def rational(x):
    return x if isinstance(x, Fraction) else Fraction(str(x))

def incoming_matrix(incoming):
    n = len(incoming)
    if n == 0:
        raise ValueError("請至少提供一個網頁。")
    B = np.zeros((n, n), dtype=int)
    for i, sources in enumerate(incoming):
        for j in sources:
            if isinstance(j, bool) or not isinstance(j, (int, np.integer)) or not 0 <= int(j) < n:
                raise ValueError("來源 ID 請使用 0 到 n-1 的整數。")
            B[i, int(j)] = 1
    return B

def exact_transition(incoming, fill_dangling=True):
    B = incoming_matrix(incoming)
    n = len(B); degree = B.sum(axis=0)
    A = np.empty((n, n), dtype=object)
    for i in range(n):
        for j in range(n):
            A[i, j] = Fraction(int(B[i, j]), int(degree[j])) if degree[j] else (Fraction(1, n) if fill_dangling else Fraction(0))
    return B, degree, A

def packet(kind, parameters, arrays, info=None):
    answer = {"kind": kind, "parameters": parameters, "arrays": {}, "exact": {}, "shapes": {}, "types": {}, "info": info or {}}
    for name, value in arrays.items():
        a = np.asarray(value)
        if a.ndim == 0:
            a = a.reshape(1, 1)
        elif a.ndim == 1:
            a = a.reshape(1, -1)
        if a.ndim != 2:
            raise ValueError("封包陣列使用二維形狀。")
        exact = a.dtype.kind in "biu" or (a.dtype.kind == "O" and all(isinstance(x, (Fraction, int, np.integer)) for x in a.flat))
        answer["arrays"][name] = np.asarray(a, dtype=float).tolist()
        answer["shapes"][name] = list(a.shape)
        answer["types"][name] = "exact" if exact else "float"
        if exact:
            answer["exact"][name] = [[str(rational(x)) for x in row] for row in a.tolist()]
    return answer

def notation(incoming=EXAMPLE, d="17/20", start=None):
    B, degree, A = exact_transition(incoming)
    n = len(B); d = rational(d)
    if not 0 <= d <= 1:
        raise ValueError("d 請放在 0 到 1。")
    w = [Fraction(1) for _ in range(n)] if start is None else [rational(x) for x in start]
    if len(w) != n or any(x < 0 for x in w) or sum(w) == 0:
        raise ValueError("起點需要 n 個非負權重，總和大於零。")
    initial = np.asarray([x/sum(w) for x in w], dtype=object).reshape(n, 1)
    S = np.full((n, n), Fraction(1, n), dtype=object)
    m = 1-d
    G_d = d*A+(1-d)*S
    G_m = (1-m)*A+m*S
    G_wrong = (1-d)*A+d*S
    one = G_d@initial; wrong = G_wrong@initial
    return packet("notation", {"incoming": incoming, "d": str(d), "start": [str(x) for x in w]},
                  {"B": B, "outdegree": degree, "A": A, "S": S, "G_d": G_d, "G_m": G_m,
                   "same_matrix_difference": G_d-G_m, "G_if_m_equals_d": G_wrong, "initial": initial,
                   "next_correct": one, "next_if_m_equals_d": wrong, "score_difference": wrong-one,
                   "d_and_m": [[d,m]]},
                  {"d": str(d), "m": str(m), "message": "d 是沿連結比例，m 是均勻跳頁比例。"})

def todo_code(d="17/20", steps=50):
    d = rational(d); steps = int(steps)
    if not 0 <= d <= 1 or steps < 0:
        raise ValueError("d 請在 0..1，更新次數請為非負整數。")
    return "\n".join([
        "# 延用前文的均勻懸空頁規則；官方兩套資料沒有零出度。",
        "empty_columns = original_transition.sum(axis=0) == 0",
        "original_transition[:, empty_columns] = 1 / len(link)",
        f"d = {float(d)!r}",
        "score = initial_vector.copy()",
        "score_history = [score.copy()]",
        f"for _ in range({steps}):",
        "    score = d * (original_transition @ score) + (1 - d) / len(link)",
        "    score_history.append(score.copy())",
        'ordering_of_websites = np.argsort(-score, kind="stable")',
    ])+"\n"

def filled_source(d="17/20", steps=50):
    marker = "\n##########\n"
    before, middle, after = OFFICIAL_SOURCE.split(marker)
    assert "#TODO:" in middle
    return before+marker+todo_code(d,steps)+marker+after

TRACE_RUNNER = r'''from pathlib import Path
import json, runpy, sys
import numpy as np
program, input_path, output_path, trace_path = sys.argv[1:]
sys.argv = [program, input_path, output_path]
state = runpy.run_path(program, run_name="__main__")
A = state["original_transition"]
rows, cols = np.nonzero(A)
trace = {
 "shape": list(A.shape),
 "transition_indices": np.column_stack((rows, cols)).tolist(),
 "transition_values": A[rows, cols].tolist(),
 "column_sums": A.sum(axis=0).tolist(),
 "initial": state["initial_vector"].tolist(),
 "ordering": state["ordering_of_websites"],
 "score": state["score"].tolist() if "score" in state else None,
 "history": [x.tolist() for x in state["score_history"]] if "score_history" in state else None
}
Path(trace_path).write_text(json.dumps(trace), encoding="utf-8")
'''

def run_program(incoming=EXAMPLE, d="17/20", steps=50, fill_todo=True, output_dir=None, label="program"):
    B = incoming_matrix(incoming)
    d = rational(d); steps = int(steps)
    folder = Path(output_dir or ROOT/"experiments/output/pagerank2023/interactive")/"runs"/label
    folder.mkdir(parents=True, exist_ok=True)
    folder = folder.resolve()
    input_path = folder/"input.json"; result_path = folder/"my_answer.json"
    script_path = folder/"PageRank.py"; runner_path = folder/"capture_run.py"; trace_path = folder/"execution_trace.json"
    input_path.write_text(json.dumps(incoming),encoding="utf-8")
    script_path.write_text(filled_source(d,steps) if fill_todo else OFFICIAL_SOURCE,encoding="utf-8")
    runner_path.write_text(TRACE_RUNNER,encoding="utf-8")
    command=[sys.executable,str(runner_path),str(script_path),str(input_path),str(result_path),str(trace_path)]
    done=subprocess.run(command,cwd=folder,text=True,encoding="utf-8",capture_output=True)
    (folder/"stdout.txt").write_text(done.stdout,encoding="utf-8")
    (folder/"stderr.txt").write_text(done.stderr,encoding="utf-8")
    if done.returncode:
        raise RuntimeError(done.stderr)
    trace=json.loads(trace_path.read_text(encoding="utf-8"))
    ordering=json.loads(result_path.read_text(encoding="utf-8"))
    assert ordering==trace["ordering"]
    n=len(incoming)
    arrays={"edge_pairs":np.argwhere(B).reshape(-1,2),"outdegree":B.sum(axis=0),
            "transition_indices":np.asarray(trace["transition_indices"],dtype=int).reshape(-1,2),
            "transition_values":np.asarray(trace["transition_values"],dtype=float).reshape(-1,1),
            "column_sums":trace["column_sums"],"initial":trace["initial"],"ordering":ordering}
    if n <= 8:
        A=np.zeros((n,n),dtype=float)
        for (i,j),value in zip(trace["transition_indices"],trace["transition_values"]): A[i,j]=value
        arrays.update({"B":B,"transition":A})
    if fill_todo:
        score=np.asarray(trace["score"])
        history=np.asarray(trace["history"])
        arrays.update({"final_score":score,"history":history,"mass_history":history.sum(axis=1),"ordered_scores":score[np.asarray(ordering,dtype=int)]})
        assert len(history)==steps+1
        assert sorted(ordering)==list(range(n))
        assert abs(float(score.sum())-1)<1e-12
    parameters={"incoming":incoming,"d":str(d),"steps":steps,"fill_todo":bool(fill_todo)}
    info={"pages":n,"links":int(B.sum()),"script_exit_code":done.returncode,"filled_todo":bool(fill_todo),
          "ranking_is_permutation":sorted(ordering)==list(range(n)),
          "output_path":str(result_path),"script_path":str(script_path),"trace_path":str(trace_path),
          "stdout_path":str(folder/"stdout.txt"),"stdout":done.stdout,"stderr":done.stderr,
          "execution":"The unchanged top-level official source is executed by runpy in a fresh Python child, with its original two positional arguments; the wrapper records the actual namespace after the JSON output is written."}
    return packet("program",parameters,arrays,info)

def sorting(scores=(.25,.25,.4,.1)):
    values=np.asarray([float(rational(x)) for x in scores])
    if not len(values):
        raise ValueError("請提供至少一個分數。")
    stable=np.argsort(-values,kind="stable")
    reversed_ascending=np.argsort(values,kind="stable")[::-1]
    return packet("sorting",{"scores":[str(x) for x in scores]},
                  {"scores":values,"stable_order":stable,"reverse_ascending_order":reversed_ascending,
                   "stable_scores":values[stable],"reverse_ascending_scores":values[reversed_ascending]},
                  {"message":"同分時 stable 保留原 ID 次序；反轉整個升冪結果會連同同分群一起反轉。"})

def directory_case(start_location="parent", use_absolute=False, output_dir=None, label="directory"):
    if start_location not in ("parent","repository"):
        raise ValueError("start_location 使用 parent 或 repository。")
    folder=(Path(output_dir or ROOT/"experiments/output/pagerank2023/interactive")/"paths"/label).resolve()
    parent=folder/"MyDrive"; repo=parent/"Linear_Algebra_2023_fall_hw4"
    repo.mkdir(parents=True,exist_ok=True)
    start=parent if start_location=="parent" else repo
    saved=Path.cwd()
    try:
        os.chdir(start)
        tested=repo if use_absolute else Path("Linear_Algebra_2023_fall_hw4")
        resolved=tested.resolve()
        exists=tested.is_dir()
        before=Path.cwd()
        if exists:
            os.chdir(tested)
            after=Path.cwd()
        else:
            after=before
    finally:
        os.chdir(saved)
    simplify=lambda p: str(p.relative_to(folder)).replace("\\","/")
    return packet("directory",{"start_location":start_location,"use_absolute":bool(use_absolute)},
                  {"flags":[[int(exists),int(not exists),int(resolved==repo)]]},
                  {"columns":["資料夾存在","原碼會進入clone分支","目標是預期repo"],
                   "start":simplify(before),"candidate":simplify(resolved),"after_existing_chdir":simplify(after),
                   "expected_repository":simplify(repo),
                   "actual_directory_probe":True,
                   "clone_branch":"The experiment records the original directory test; it does not invoke a network clone."})

def compare_rankings(actual=(1.,3.,0.,2.), expected=(1,3,0,2)):
    actual=list(actual);expected=list(expected)
    common=min(len(actual),len(expected))
    mask=[int(actual[i]==expected[i]) for i in range(common)]
    differences=[]
    for i in range(max(len(actual),len(expected))):
        got=actual[i] if i<len(actual) else None
        wanted=expected[i] if i<len(expected) else None
        if i>=common or got!=wanted:
            differences.append({"index":i,"position":i+1,"actual":got,"expected":wanted})
    return packet("comparison",{"actual":actual,"expected":expected},
                  {"actual":actual,"expected":expected,"matching_common_positions":mask,
                   "mismatch_indices":[x["index"] for x in differences],
                   "lengths":[len(actual),len(expected)]},
                  {"equal":actual==expected,"matching_positions":sum(mask),
                   "differences":differences,
                   "first_difference":differences[0] if differences else None})

def official(dataset=1,top_n=10,output_dir=None,label=None):
    dataset=int(dataset);top_n=int(top_n)
    if dataset not in (1,2):
        raise ValueError("官方資料選 1 或 2。")
    if DATASETS:
        source=DATASETS[dataset] if dataset in DATASETS else DATASETS[str(dataset)]
        incoming=source["incoming"];expected=source["ranking"]
    else:
        incoming=json.loads((OFFICIAL_REPO/"inputs"/f"summary{dataset}.json").read_text(encoding="utf-8"))
        expected=json.loads((OFFICIAL_REPO/"outputs"/f"answer{dataset}.json").read_text(encoding="utf-8"))
    if not 1<=top_n<=len(incoming):
        raise ValueError("top_n 請放在 1 到頁數之間。")
    result=run_program(incoming,"17/20",50,True,output_dir,label or f"official-{dataset}")
    result["kind"]="official"
    result["parameters"]={"dataset":dataset,"top_n":top_n,"d":"17/20","steps":50}
    order=[int(x) for x in result["arrays"]["ordering"][0]]
    score=result["arrays"]["final_score"][0]
    extra=packet("extra",{},{"reference_order":expected,"matching_positions":[int(a==b) for a,b in zip(order,expected)],
                            "top_ids":order[:top_n],"top_scores":[score[i] for i in order[:top_n]]})
    for k in ("arrays","exact","shapes","types"): result[k].update(extra[k])
    result["info"].update({"dataset":dataset,"matched_positions":sum(a==b for a,b in zip(order,expected)),
                          "reference_path":f"sources/code/la2023-pagerank/repository/outputs/answer{dataset}.json"})
    assert order==expected
    return result

def counts(cases):
    return {"packets":len(cases),
            "arrays":sum(len(c["arrays"]) for c in cases.values()),
            "values":sum(r*k for c in cases.values() for r,k in c["shapes"].values()),
            "exact_arrays":sum(len(c["exact"]) for c in cases.values())}

def save_cases(path,cases,info=None):
    result={"schema":"pagerank2023-workflow-v1","cases":cases,"counts":counts(cases),"info":info or {}}
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding="utf-8")
    return result

def build(output_dir=None):
    out=Path(output_dir or ROOT/"experiments/output/pagerank2023/main")
    out.mkdir(parents=True,exist_ok=True)
    c={}
    c["notation"]=notation()
    c["notation_other"]=notation([[1],[0,2],[1]],"3/5",[3,1,2])
    c["example"]=run_program(output_dir=out,label="example")
    c["stub"]=run_program(fill_todo=False,output_dir=out,label="stub")
    c["one_step"]=run_program(steps=1,output_dir=out,label="one-step")
    c["sorting_ties"]=sorting()
    c["sorting_unique"]=sorting(["7/10","1/10","1/5"])
    c["directory_parent"]=directory_case("parent",False,out,"parent")
    c["directory_repeat"]=directory_case("repository",False,out,"repeat")
    c["directory_absolute"]=directory_case("repository",True,out,"absolute")
    c["comparison_numeric"]=compare_rankings()
    c["comparison_wrong"]=compare_rankings([3,1,0,2],[1,3,0,2])
    c["comparison_short"]=compare_rankings([1,3,0],[1,3,0,2])
    c["official_1"]=official(1,10,out)
    c["official_2"]=official(2,10,out)
    result=save_cases(out/"calculations.json",c,{"purpose":"Actual official 2023 template/TODO workflow; existing 2021 full computations are reused separately."})
    print(json.dumps({"status":"passed","output":str(out/"calculations.json"),"counts":result["counts"],
                      "official_matches":[c["official_1"]["info"]["matched_positions"],c["official_2"]["info"]["matched_positions"]]},ensure_ascii=False))
    return result

if __name__=="__main__":
    build(Path(sys.argv[1]) if len(sys.argv)>1 else None)
