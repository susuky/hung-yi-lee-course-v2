"""以真正的本機 Qwen 逐次執行官方 HW9 摘要迴圈。"""
from pathlib import Path
import argparse
import ast
import contextlib
import io
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import genai2024_hw9_mechanics as mechanics

ROOT = mechanics.ROOT
MODEL = ROOT / "sources/models/genai2024-hw2-qwen2.5-0.5b-instruct"
DEFAULT = {
    "chunk_length": 512,
    "paragraph_max_tokens": 350,
    "final_max_tokens": 550,
    "refinement_max_tokens": 550,
    "seed": 41,
    "threads": 4,
    "run_direct": True,
    "convert_final_to_traditional": True,
}


def literal_setting(cell, name):
    for node in ast.parse(mechanics.source_of(cell)).body:
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                return ast.literal_eval(node.value)
    raise KeyError(name)


class LocalSummarizer:
    def __init__(self, config, output):
        self.config = dict(config)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(config["threads"])
        torch.manual_seed(config["seed"])
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL, local_files_only=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, local_files_only=True, dtype=torch.float32,
            attn_implementation="eager"
        ).eval()
        self.phase = ""
        self.calls = []
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = eos if isinstance(eos, list) else [eos]

    def generate(self, summarization_prompt, max_tokens, **unused):
        messages = [{"role": "user", "content": summarization_prompt}]
        chat = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        encoded = self.tokenizer(chat, return_tensors="pt", add_special_tokens=False)
        before = time.perf_counter()
        with torch.inference_mode():
            full = self.model.generate(
                **encoded, do_sample=False, max_new_tokens=int(max_tokens),
                repetition_penalty=1.0,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new_ids = full[0, encoded["input_ids"].shape[1]:].tolist()
        answer = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        row = {
            "call": len(self.calls) + 1,
            "phase": self.phase,
            "prompt": summarization_prompt,
            "chat_input": chat,
            "input_characters": len(summarization_prompt),
            "input_tokens": int(encoded["input_ids"].shape[1]),
            "max_new_tokens": int(max_tokens),
            "new_token_ids": new_ids,
            "new_tokens": len(new_ids),
            "ended_with_eos": bool(new_ids and new_ids[-1] in self.eos_ids),
            "response": answer,
            "response_characters": len(answer),
            "elapsed_seconds": round(time.perf_counter() - before, 6),
        }
        self.calls.append(row)
        self.save_calls()
        print(json.dumps({"call": row["call"], "phase": self.phase,
                          "input_tokens": row["input_tokens"],
                          "new_tokens": row["new_tokens"],
                          "characters": row["response_characters"],
                          "eos": row["ended_with_eos"]}, ensure_ascii=False), flush=True)
        return answer

    def save_calls(self):
        (self.output / "calls-progress.json").write_text(
            json.dumps({"config": self.config, "model": MODEL.name,
                        "calls": self.calls}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def run_models(config, output, backend=None):
    config = dict(DEFAULT, **config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    text, split = mechanics.prepare_text(output)
    chunks = split(text, config["chunk_length"])
    backend = backend or LocalSummarizer(config, output)
    paragraphs_prompt = literal_setting(38, "summarization_prompt_template")
    final_prompt = literal_setting(44, "summarization_prompt_template")
    first_refine_prompt = literal_setting(49, "summarization_prompt_template")
    refine_prompt = literal_setting(49, "summarization_prompt_refinement_template")
    source_log = io.StringIO()

    def namespace():
        ns = mechanics.official_functions()
        ns.update(
            chunks=chunks, client=None, model_name="Qwen2.5-0.5B-Instruct",
            temperature=0.0, top_p=1.0, time=time,
            summarization=backend.generate,
        )
        return ns

    def run_cell(index, ns):
        # 原迴圈的逐字輸出另存；每一個模型呼叫仍寫入 calls-progress.json。
        with contextlib.redirect_stdout(source_log):
            exec(compile(mechanics.source_of(index), f"official-cell-{index}", "exec"), ns)
        print(json.dumps({"completed_official_cell": index,
                          "model_calls": len(backend.calls)}, ensure_ascii=False), flush=True)

    ns = namespace()
    ns.update(summarization_prompt_template=paragraphs_prompt,
              max_tokens=config["paragraph_max_tokens"])
    backend.phase = "multistage-paragraph"
    run_cell(41, ns)
    summaries = list(ns["paragraph_summarizations"])
    run_cell(42, ns)
    collected = ns["collected_summarization"]
    ns.update(summarization_prompt_template=final_prompt,
              max_tokens=config["final_max_tokens"])
    backend.phase = "multistage-final"
    run_cell(46, ns)
    multistage_final = ns["final_summarization"]

    ns_refine = namespace()
    ns_refine.update(summarization_prompt_template=first_refine_prompt,
                     summarization_prompt_refinement_template=refine_prompt,
                     max_tokens=config["refinement_max_tokens"])
    backend.phase = "refinement"
    run_cell(52, ns_refine)
    refinement_summaries = list(ns_refine["paragraph_summarizations"])
    refinement_final = refinement_summaries[-1]

    direct = None
    if config["run_direct"]:
        backend.phase = "direct"
        direct = backend.generate(
            summarization_prompt=final_prompt.replace("<text>", text),
            max_tokens=config["final_max_tokens"]
        )

    convert = mechanics.OpenCC("s2t").convert
    def final_text(raw):
        return convert(raw) if config["convert_final_to_traditional"] else raw

    result = {
        "complete": True,
        "config": config,
        "model": "Qwen2.5-0.5B-Instruct",
        "model_path": MODEL.relative_to(ROOT).as_posix(),
        "versions": {"torch": torch.__version__,
                     "transformers": __import__("transformers").__version__},
        "decoding": {"do_sample": False, "dtype": "float32", "attention": "eager",
                     "repetition_penalty": 1.0, "eos_ids": backend.eos_ids},
        "input_source": mechanics.SAVED_SRT.relative_to(ROOT).as_posix(),
        "text_characters": len(text),
        "chunks": chunks,
        "chunk_characters": list(map(len, chunks)),
        "prompts": {"paragraph": paragraphs_prompt, "final": final_prompt,
                    "refinement_first": first_refine_prompt, "refinement": refine_prompt},
        "multistage": {"summaries": summaries, "collected": collected,
                      "raw_final": multistage_final, "final": final_text(multistage_final)},
        "refinement": {"summaries": refinement_summaries,
                       "raw_final": refinement_final, "final": final_text(refinement_final),
                       "chunk_text_type_after_loop": type(ns_refine["chunk_text"]).__name__},
        "direct": None if direct is None else {"raw_final": direct, "final": final_text(direct)},
        "calls": backend.calls,
        "source_cells_executed": [41, 42, 46, 52],
        "scope": "Official loops and prompt strings; model calls use local Qwen, with greedy decoding and chosen chunk length. No external API calls or platform grader calls.",
    }
    for method in ("multistage", "refinement", "direct"):
        if result[method] is not None:
            (output / f"{method}-final.txt").write_text(result[method]["final"], encoding="utf-8")
    (output / "official-loop-stdout.txt").write_text(source_log.getvalue(), encoding="utf-8")
    (output / "model-results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    measured = mechanics.notebook_mechanics(output, backend.tokenizer)
    (output / "mechanics-results.json").write_text(
        json.dumps(measured, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    mechanics.original_state_replay(result, output)
    print(json.dumps({"complete": True, "chunks": len(chunks),
                      "calls": len(backend.calls),
                      "final_characters": {k: len(result[k]["final"]) for k in
                                           ("multistage", "refinement", "direct")
                                           if result[k] is not None}}, ensure_ascii=False), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/output/genai2024-hw9/default")
    parser.add_argument("--config", default="{}")
    args = parser.parse_args()
    run_models(json.loads(args.config), ROOT / args.output)
