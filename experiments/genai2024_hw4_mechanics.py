"""2024 HW4：重播官方模板、答案解析、計分與按鈕狀態。"""
from pathlib import Path
from types import SimpleNamespace
import ast, contextlib, csv, json, math, os, pickle, re, time, traceback
import jinja2

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "sources/notebooks/genai2024-hw4-official.ipynb"
NUMBER_PATTERN = r"[-+]?\d*\.\d+|[-+]?\d+"
EXTRACT_SUFFIX = "\nThe answer to the original question is (a number only): "

def original_parts():
    nb = json.loads(OFFICIAL.read_text(encoding="utf-8"))
    sources = {i: "".join(nb["cells"][i]["source"]) for i in [7, 9, 12]}
    ns = {"os": os, "pickle": pickle, "time": time, "traceback": traceback,
          "re": re, "json": json, "jinja2": jinja2,
          "genai": SimpleNamespace(types=SimpleNamespace(GenerationConfig=lambda **kw: kw)),
          "gr": SimpleNamespace(Info=lambda message: None, Warning=lambda message: None)}
    for cell, names in [(7, {"GeminiModel"}), (12, {"assign", "reset", "save_prompt", "clean_commas", "find_and_match_floats"})]:
        nodes = [node for node in ast.parse(sources[cell]).body
                 if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), f"official-cell-{cell}", "exec"), ns)
    exec(compile(ast.parse(sources[9]), "official-cell-9", "exec"), ns)
    return ns

def public_data():
    ns = original_parts()
    return [{"id": i + 1, "question": q, "answer": a}
            for i, (q, a) in enumerate(zip(ns["questions"], ns["answers"]))]

def judge(answer, truth, question_id):
    ns = original_parts()
    if not answer:
        return {"nonempty": False, "cleaned": None, "numbers": [], "numeric_match": False,
                "special_credit": False, "correct": False}
    cleaned = ns["clean_commas"](answer)
    numbers = [float(x) for x in re.findall(NUMBER_PATTERN, cleaned)]
    match = ns["find_and_match_floats"](cleaned, truth)
    special = question_id in [1, 27]
    return {"nonempty": True, "cleaned": cleaned, "numbers": numbers,
            "numeric_match": match, "special_credit": special, "correct": bool(match or special)}

def parser_examples():
    cases = [(21, 1440, "1,440"), (21, 1440, "1,440.0"), (4, .45, "0.45"),
             (4, .45, "45%"), (4, .45, "9/20"), (4, .45, "4.5e-1"),
             (4, .45, "0.45 was an intermediate value. Final answer: 0.5."),
             (4, .45, "0.4500"), (4, .45, "0.449999999"),
             (1, 228, "No valid square."), (1, 228, ""), (27, 9500, "unresolved")]
    return [{"question_id": q, "truth": truth, "response": answer, **judge(answer, truth, q)}
            for q, truth, answer in cases]

def vote_examples():
    truth = 2
    cases = [["2", "2", "9"], ["9", "9", "2"], ["2 and 3", "4 and 2", "9"]]
    result = []
    for responses in cases:
        flags = [judge(x, truth, 10)["correct"] for x in responses]
        result.append({"responses": responses, "correct_flags": flags,
                       "correct_count": sum(flags), "passes": sum(flags) >= 2})

    aggregate_examples = []
    for label, shared, extras in [
        ("A", 4, [[5, 6], [7], [8, 9]]),
        ("B", 5, [[6], [], [7]])]:
        matrix = [[int(q <= shared or q in extras[t]) for t in range(3)]
                  for q in range(1, 31)]
        correct_by_trial = [sum(row[t] for row in matrix) for t in range(3)]
        passed = sum(sum(row) >= 2 for row in matrix)
        aggregate_examples.append({"label": label, "correctness_matrix": matrix,
                                   "trial_correct": correct_by_trial,
                                   "trial_accuracy": sum(correct_by_trial)/90,
                                   "passed_questions": passed, "final_accuracy": passed/30})
    return {"truth": truth, "cases": result,
            "constructed_aggregate_examples": aggregate_examples,
            "independent_trials": [{"p": p, "p_two_of_three": 3*p*p - 2*p*p*p}
                                   for p in [.2, .4, .5, .7, .9]],
            "perfectly_shared_outcome": "The three correctness flags are identical; pass probability stays p."}

@contextlib.contextmanager
def working_directory(path):
    previous = Path.cwd()
    Path(path).mkdir(parents=True, exist_ok=True)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)

def state_examples(directory):
    ns = original_parts()
    ns["my_model"] = SimpleNamespace(prompt_token_num=lambda text: 12)
    first = "Q:{{question}}\nA: Think in short steps."
    edited = "Q:{{question}}\nA: Check the units."
    chat, textbox, template, example, count = ns["assign"]([], first, None, 4)
    steps = [{"event": "Set Prompt A", "textbox": textbox,
              "active_render": template.render(question="DEMO")}]
    textbox = edited
    steps.append({"event": "Edit textbox to B", "textbox": textbox,
                  "active_render": template.render(question="DEMO")})
    with working_directory(directory):
        ns["save_prompt"](chat, textbox)
        saved = json.loads(Path("prompt.json").read_text(encoding="utf-8"))
    steps.append({"event": "Save", "textbox": textbox, "saved_prompt": saved["prompt"],
                  "active_render": template.render(question="DEMO")})
    chat, textbox, count = ns["reset"](chat)
    steps.append({"event": "Clear Prompt", "textbox": textbox,
                  "active_render": template.render(question="DEMO")})
    boundary = []
    for token_count, text in [(1024, first), (1025, first), (12, "Q:{{ question }}\nA:")]:
        ns["my_model"] = SimpleNamespace(prompt_token_num=lambda value, n=token_count: n)
        returned = ns["assign"]([], text, None, 4)
        boundary.append({"provided_counter_value": token_count, "text": text,
                         "accepted": returned[2] is not None})
    return {"counter": "Explicit callback fixture; these numbers are not a Gemini tokenizer run.",
            "steps": steps, "boundary": boundary,
            "spaced_placeholder_jinja_render": jinja2.Template("Q:{{ question }}").render(question="DEMO")}

def grade_examples():
    def points(public, private):
        return (5 if public/30 >= .6 else 0) + (5 if private/100 >= .72 else 3 if private/100 >= .67 else 1 if private/100 >= .62 else 0)
    rows = []
    for public, private in [(17,72), (18,61), (18,62), (18,67), (18,72), (30,61)]:
        public_points = 5 if public/30 >= .6 else 0
        private_points = 5 if private/100 >= .72 else 3 if private/100 >= .67 else 1 if private/100 >= .62 else 0
        rows.append({"public_correct": public, "private_correct": private,
                     "public_accuracy": public/30, "private_accuracy": private/100,
                     "public_points": public_points, "private_points": private_points,
                     "points": public_points+private_points})
    prompt_a = {"public_correct": 18, "private_correct": 61}
    prompt_b = {"public_correct": 17, "private_correct": 72}
    chosen_public = max(prompt_a["public_correct"], prompt_b["public_correct"])
    chosen_private = max(prompt_a["private_correct"], prompt_b["private_correct"])
    separate = {"prompt_A": prompt_a, "prompt_B": prompt_b,
                "selected_public_correct": chosen_public, "selected_private_correct": chosen_private,
                "public_points": points(chosen_public, 0), "private_points": points(0, chosen_private),
                "total_points": points(chosen_public, chosen_private),
                "if_one_whole_prompt_were_selected": max(points(row["public_correct"],row["private_correct"]) for row in [prompt_a,prompt_b]),
                "source": "Video Q&A 3012-3049 seconds: public/private may use different submitted prompts."}
    return {"public_n": 30, "private_n": 100, "rows": rows,
            "two_prompt_example": separate,
            "minimum_correct": {"public_5_points": 18, "private_1_point": 62,
                                "private_3_points": 67, "private_5_points": 72}}

def mechanics(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    data = public_data()
    csv_rows = list(csv.DictReader((ROOT/"sources/data/genai2024-hw4-public.csv").read_text(encoding="utf-8-sig").splitlines()))
    parity = len(csv_rows) == len(data) and all(row["Question"] == item["question"] and float(row["Ground Truth"]) == item["answer"] for row, item in zip(csv_rows, data))
    triangle = {"question_id": 22, "lengths": [11,22,44], "sum": 77,
                "triangle_inequality": 11+22 > 44}
    result = {"source": str(OFFICIAL.relative_to(ROOT)), "public_count": len(data), "csv_matches_notebook": parity,
              "parser": parser_examples(), "voting": vote_examples(),
              "states": state_examples(directory/"button-state"),
              "grading": grade_examples(), "triangle": triangle}
    (directory/"mechanics-results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result

if __name__ == "__main__":
    print(json.dumps(mechanics(ROOT/"experiments/output/genai2024-hw4"), ensure_ascii=False, indent=2))
