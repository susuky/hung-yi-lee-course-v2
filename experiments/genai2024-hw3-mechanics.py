"""Replay official HW3 functions, and run them with a local Qwen adapter.
The recorder returns explicit replay markers. LocalBackend performs real inference.
"""
from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple
from contextlib import contextmanager
import ast, copy, json, os, time

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "sources/notebooks/genai2024-hw3-official.ipynb"
MODEL_PATH = ROOT / "sources/models/genai2024-hw2-qwen2.5-0.5b-instruct"
CELL_MAP = {"gemini": {"summary": 7, "role": 11, "custom": 15},
            "openai": {"summary": 24, "role": 28, "custom": 32}}

DEFAULT = {
    "summary_prompt": "Summarize the article in two short English sentences. Include the start date, weekday hours, and what stays unchanged.",
    "article": "From 6 April, Maple Library will open at 9 a.m. on weekdays instead of 10 a.m. Closing time will remain 6 p.m. Saturday hours will stay unchanged. The three-month trial will help commuters borrow books before work. Staff will review visitor counts in July.",
    "role_prompt": "You are Captain Mira, a friendly pirate. Speak in one short sentence with a pirate expression. Introduce yourself.",
    "character": "Captain Mira, a friendly pirate",
    "role_inputs": ["My name is Lin. Where should we sail?", "What is my name?"],
    "custom_prompt": "Give only the English antonym of the input word. Use one word and no explanation.",
    "description": "Return one English antonym",
    "custom_inputs": ["big", "expensive"],
    "temperature": 0.7,
    "max_new_tokens": 96,
    "seed": 23,
    "sampling": False,
    "threads": 4,
}
VARIANT = {"max_new_tokens": 12}


def normalize_messages(payload):
    if isinstance(payload, str):
        return [{"role": "user", "content": payload}]
    return [{"role": "assistant" if m["role"] == "model" else m["role"],
             "content": m.get("content", "".join(m.get("parts", [])))} for m in payload]

class RecorderBackend:
    """An observable API boundary; replay markers are not model answers."""
    def __init__(self):
        self.calls = []

    def answer(self, messages, temperature, api_kwargs):
        marker = f"[replay response {len(self.calls) + 1}]"
        self.calls.append({"messages": copy.deepcopy(messages), "temperature": temperature,
                           "api_kwargs": copy.deepcopy(api_kwargs), "response": marker,
                           "backend": "recording boundary"})
        return marker

class LocalBackend:
    def __init__(self, cfg):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        torch.set_num_threads(int(cfg["threads"]))
        self.torch = torch
        self.GenerationConfig = GenerationConfig
        self.cfg = dict(cfg)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, local_files_only=True, dtype=torch.float32, attn_implementation="eager")
        self.model.eval()
        self.calls = []

    def answer(self, messages, temperature, api_kwargs):
        torch = self.torch
        cfg = self.cfg
        seed = int(cfg["seed"]) + len(self.calls)
        torch.manual_seed(seed)
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        options = dict(max_new_tokens=int(cfg["max_new_tokens"]),
                       do_sample=bool(cfg["sampling"] and temperature > 0), eos_token_id=[151645, 151643],
                       pad_token_id=151643, repetition_penalty=1.0, use_cache=True)
        if options["do_sample"]:
            options.update(temperature=float(temperature), top_p=1.0, top_k=0)
        generation = self.GenerationConfig(**options)
        started = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**inputs, generation_config=generation)
        generated = out[0, inputs["input_ids"].shape[1]:].tolist()
        response = self.tokenizer.decode(generated, skip_special_tokens=True)
        self.calls.append({
            "messages": copy.deepcopy(messages), "rendered_prompt": text,
            "temperature_argument_from_official_function": float(temperature),
            "api_kwargs_from_official_function": copy.deepcopy(api_kwargs),
            "generation": options, "seed": seed,
            "input_tokens": int(inputs["input_ids"].shape[1]),
            "output_tokens_including_eos": len(generated),
            "generated_token_ids": generated,
            "ended_with_eos": bool(generated and generated[-1] in [151645, 151643]),
            "response": response, "elapsed_seconds": round(time.perf_counter()-started, 4),
            "backend": "Qwen/Qwen2.5-0.5B-Instruct local CPU float32"
        })
        return response

class GeminiAdapter:
    def __init__(self, backend):
        self.backend = backend
    def generate_content(self, payload, generation_config=None, **kwargs):
        temp = generation_config.temperature
        response = self.backend.answer(normalize_messages(payload), temp, kwargs)
        self.backend.calls[-1]["original_payload"] = copy.deepcopy(payload)
        self.backend.calls[-1]["original_format"] = "Gemini contents / parts"
        return SimpleNamespace(text=response)

class OpenAIAdapter:
    def __init__(self, backend):
        self.backend = backend
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
    def create(self, messages, temperature, **kwargs):
        response = self.backend.answer(normalize_messages(messages), temperature, kwargs)
        self.backend.calls[-1]["original_payload"] = copy.deepcopy(messages)
        self.backend.calls[-1]["original_format"] = "OpenAI messages / content"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=response))])

def official_functions(branch, task, backend, cfg):
    notebook = json.loads(OFFICIAL.read_text(encoding="utf-8"))
    cell = CELL_MAP[branch][task]
    source = "".join(notebook["cells"][cell]["source"])
    tree = ast.parse(source)
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    env = {"List": List, "Tuple": Tuple, "json": json,
           "model": GeminiAdapter(backend), "client": OpenAIAdapter(backend),
           "genai": SimpleNamespace(types=SimpleNamespace(GenerationConfig=SimpleNamespace)),
           "prompt_for_roleplay": cfg["role_prompt"]}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), f"official-ipynb-cell-{cell}", "exec"), env)
    return env

@contextmanager
def working_directory(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=True)
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)

def grader_dialogue(history, role_task=False):
    # Mirrors the official check/print cells: omit only initial role prompt.
    lines = []
    for index, (user, bot) in enumerate(history):
        if not (role_task and index == 0):
            lines.append(f"User: {user}")
        lines.append(f"Bot: {bot}")
    return "\n".join(lines) + ("\n" if lines else "")

def official_projection(branch, task):
    notebook = json.loads(OFFICIAL.read_text(encoding="utf-8"))
    cell = {"gemini": {"role": 13, "custom": 17},
            "openai": {"role": 30, "custom": 34}}[branch][task]
    source = "".join(notebook["cells"][cell]["source"])
    nodes = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.With) and any(
                isinstance(item.context_expr, ast.Call) and
                isinstance(item.context_expr.func, ast.Attribute) and
                isinstance(item.context_expr.func.value, ast.Name) and
                item.context_expr.func.value.id == "gr"
                for item in node.items):
            break
        nodes.append(node)
    env = {"json": json}
    exec(compile(ast.Module(body=nodes, type_ignores=[]),
                 f"official-ipynb-cell-{cell}", "exec"), env)
    return {"cell": cell, "dialogue": env["dialogue"],
            "description": env.get("role", env.get("desc"))}

def tutorial_demo(seed=23, inputs=("hello", "What is two plus two?", "Tell me tomorrow's weather.")):
    import numpy as np
    notebook = json.loads((ROOT / "sources/notebooks/genai2024-hw3-colab-gradio-tutorial.ipynb").read_text(encoding="utf-8"))
    source = "".join(notebook["cells"][6]["source"])
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]
    env = {"np": np, "List": List, "Tuple": Tuple}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "official-gradio-tutorial-cell-6", "exec"), env)
    np.random.seed(seed)
    history = []
    for user in inputs:
        env["interact"](history, user)
    return {"seed": seed, "history": history, "reset": env["reset"](),
            "source_cell": 6, "reply_candidates": ["You are right", "HaHa", "I don't know"]}

def run_branch(branch, backend, cfg, outdir):
    start_call = len(backend.calls)
    result = {}
    with working_directory(outdir):
        ns = official_functions(branch, "summary", backend, cfg)
        history = ns["interact_summarization"](cfg["summary_prompt"], cfg["article"], cfg["temperature"])
        ns["export_summarization"](history, cfg["article"])
        result["summary"] = {"history": copy.deepcopy(history),
                             "export": json.loads(Path("part1.json").read_text()),
                             "reset": ns["reset"]()}
        ns = official_functions(branch, "role", backend, cfg)
        history = ns["interact_roleplay"]([], cfg["role_prompt"])  # original startup uses default 1.0
        for user in cfg["role_inputs"]:
            ns["interact_roleplay"](history, user, cfg["temperature"])
        ns["export_roleplay"](history, cfg["character"])
        result["role"] = {"history": copy.deepcopy(history),
                          "export": json.loads(Path("part2.json").read_text()),
                          "grader_dialogue": official_projection(branch, "role")["dialogue"]}
        before_reset_calls = len(backend.calls)
        reset_history = ns["reset"]()
        result["role"]["reset"] = {
            "history": copy.deepcopy(reset_history),
            "new_call_count": len(backend.calls) - before_reset_calls}
        after = ns["interact_roleplay"](reset_history, cfg["role_inputs"][-1], cfg["temperature"])
        result["role"]["after_reset"] = copy.deepcopy(after)
        with working_directory(Path(outdir)/"role-after-reset"):
            ns["export_roleplay"](after, cfg["character"])
            result["role"]["after_reset_export"] = {
                "export": json.loads(Path("part2.json").read_text()),
                "grader_dialogue": official_projection(branch, "role")["dialogue"]}
        ns = official_functions(branch, "custom", backend, cfg)
        history = []
        for user in cfg["custom_inputs"]:
            ns["interact_customize"](history, cfg["custom_prompt"], user, cfg["temperature"])
        ns["export_customized"](history, cfg["description"])
        result["custom"] = {"history": copy.deepcopy(history),
                            "export": json.loads(Path("part3.json").read_text()),
                            "grader_dialogue": official_projection(branch, "custom")["dialogue"],
                            "reset": ns["reset"]()}
    result["calls"] = copy.deepcopy(backend.calls[start_call:])
    result["official_cells"] = CELL_MAP[branch]
    return result

def temperature_example(probabilities=(0.6, 0.3, 0.1), temperatures=(0.5, 1.0, 2.0)):
    import numpy as np
    p = np.asarray(probabilities, dtype=float)
    p = p / p.sum()
    rows = []
    for temp in temperatures:
        q = np.exp(np.log(p) / temp - np.max(np.log(p) / temp))
        q = q/q.sum()
        rows.append({"temperature": float(temp), "probabilities": q.tolist(),
                     "entropy_bits": float(-(q*np.log2(q)).sum())})
    return {"base_probabilities": p.tolist(), "rows": rows}

def run_all(cfg, outdir, local_model=False):
    outdir = Path(outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    backend = LocalBackend(cfg) if local_model else RecorderBackend()
    branches = {}
    for branch in ["gemini", "openai"]:
        branches[branch] = run_branch(branch, backend, cfg, outdir/branch)
        print(json.dumps({"branch":branch,"backend":type(backend).__name__,
                          "calls":len(branches[branch]["calls"])},ensure_ascii=False),flush=True)
    data = {"config": dict(cfg), "backend": type(backend).__name__,
            "source_notebook": OFFICIAL.relative_to(ROOT).as_posix(),
            "model": "Qwen/Qwen2.5-0.5B-Instruct" if local_model else None,
            "branches": branches, "temperature_example": temperature_example(),
            "tutorial": tutorial_demo(cfg["seed"])}
    if local_model:
        import torch, transformers
        data["runtime"] = {"torch":torch.__version__,"transformers":transformers.__version__,
                           "device":"cpu","dtype":"float32","threads":cfg["threads"]}
    (outdir/"results.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    return data

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="experiments/genai2024-hw3/replay-default")
    parser.add_argument("--variant", action="store_true")
    parser.add_argument("--local-model", action="store_true")
    args = parser.parse_args()
    cfg = dict(DEFAULT)
    if args.variant:
        cfg.update(VARIANT)
    data = run_all(cfg, args.outdir, args.local_model)
    print(json.dumps({"output":str(Path(args.outdir)/"results.json"),"backend":data["backend"]}))
