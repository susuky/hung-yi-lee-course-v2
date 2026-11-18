"""以本機 Qwen 跑真實回應，沿用官方兩階段與快取方法。"""
from pathlib import Path
from types import SimpleNamespace
import argparse, json, pickle, time
import jinja2
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
import genai2024_hw4_mechanics as m

DEFAULT_PROMPTS = {
    "direct": "Q:{{question}}\nA: Give the answer.",
    "steps": "Q:{{question}}\nA: Let's think step by step.",
    "example": "Q: Shawn has five toys. His parents each give him two more. How many toys does he have?\nA: Each of two parents gives two, so he receives 2*2=4 toys. He has 5+4=9 toys. The answer is 9.\nQ:{{question}}\nA:",
    "emotion": "Q:{{question}}\nA: This is very important to my career."
}
DEFAULT = {"question_ids": [4,6,12], "trials": 3, "seed": 17,
           "temperature": 1.0, "max_rationale_tokens": 160, "max_answer_tokens": 32,
           "threads": 4, "prompts": DEFAULT_PROMPTS}

class QwenAdapter:
    def __init__(self, config):
        torch.set_num_threads(config["threads"])
        self.config = config
        path = m.ROOT/"sources/models/genai2024-hw2-qwen2.5-0.5b-instruct"
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.float32, attn_implementation="eager").eval()
        self.calls = []
        self.seed = config["seed"]

    def prompt_tokens(self, text):
        return len(self.tokenizer(text, add_special_tokens=False).input_ids)

    def generate_content(self, content, generation_config=None, request_options=None):
        extraction = content.endswith(m.EXTRACT_SUFFIX)
        stage = 2 if extraction else 1
        call_seed = self.seed + stage
        set_seed(call_seed)
        chat = self.tokenizer.apply_chat_template(
            [{"role":"user", "content": content}], tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(chat, add_special_tokens=False, return_tensors="pt")
        limit = self.config["max_answer_tokens"] if extraction else self.config["max_rationale_tokens"]
        begin = time.perf_counter()
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs, do_sample=True, temperature=self.config["temperature"],
                top_p=1.0, top_k=0, max_new_tokens=limit,
                pad_token_id=self.tokenizer.eos_token_id)
        new = generated[0, inputs.input_ids.shape[1]:]
        text = self.tokenizer.decode(new, skip_special_tokens=True)
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        self.calls.append({"stage":stage, "seed":call_seed, "input":content,
                           "chat_input":chat, "input_tokens":inputs.input_ids.shape[1],
                           "new_tokens":len(new), "reached_eos":bool(len(new) and new[-1].item() in eos),
                           "max_new_tokens":limit, "text":text,
                           "elapsed_seconds":time.perf_counter()-begin})
        return SimpleNamespace(text=text)

def run(config, directory, refresh=True, adapter=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cache_dir = directory/"cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(json.dumps(config))
    if config["trials"] != 3:
        raise ValueError("This notebook follows the official three-trial grading rule.")
    if refresh:
        for trial in range(1, 4):
            p = cache_dir/f"trial-{trial}.pickle"
            if p.exists(): p.unlink()
    adapter = adapter or QwenAdapter(config)
    adapter.config = config
    adapter.calls = []
    original = m.original_parts()["GeminiModel"]
    class LocalCachedModel(original):
        def __init__(self):
            self.model = adapter
            self.cache_file = str(cache_dir/"trial-1.pickle")
            self.cache_dict = self.load_cache()
    local = LocalCachedModel()
    data = {row["id"]:row for row in m.public_data()}
    rows = []
    token_counts = []
    for name, prompt in config["prompts"].items():
        template = jinja2.Template(prompt)
        for question_id in config["question_ids"]:
            question = data[question_id]["question"]
            rendered = template.render(question=question)
            token_counts.append({"prompt_name":name, "question_id":question_id,
                                 "template_tokens_qwen":adapter.prompt_tokens(prompt),
                                 "rendered_tokens_qwen":adapter.prompt_tokens(rendered)})
            for trial in range(1, 4):
                local.set_cache_file(str(cache_dir/f"trial-{trial}.pickle"))
                adapter.seed = config["seed"] + question_id*100 + trial*10
                begin = len(adapter.calls)
                response = local.two_stage_completion(question, rendered)
                local.save_cache()
                judged = m.judge(response["answer"], data[question_id]["answer"], question_id)
                row = {"prompt_name":name, "question_id":question_id, "trial":trial,
                       "question":question, "truth":data[question_id]["answer"],
                       **response, **judged, "calls":adapter.calls[begin:]}
                rows.append(row)
                print(json.dumps({"prompt":name,"question":question_id,"trial":trial,
                                  "correct":row["correct"],"new_calls":len(row["calls"])},
                                 ensure_ascii=False),flush=True)
                partial = {"config":config, "rows":rows, "token_counts":token_counts,
                           "complete":False, "new_model_calls":len(adapter.calls)}
                (directory/"model-results.json").write_text(json.dumps(partial,ensure_ascii=False,indent=2),encoding="utf-8")
    total_calls = len(adapter.calls)
    # Repeat the exact inputs against the same three cache files.
    replay_equal = True
    for row in rows:
        local.set_cache_file(str(cache_dir/f"trial-{row['trial']}.pickle"))
        repeated = local.two_stage_completion(row["question"], row["prompt"])
        replay_equal = replay_equal and all(repeated[k] == row[k] for k in ["prompt","rationale","answer"])
    summaries = []
    for name in config["prompts"]:
        per_question = []
        for question_id in config["question_ids"]:
            matching = [row for row in rows if row["prompt_name"] == name and row["question_id"] == question_id]
            flags = [row["correct"] for row in matching]
            per_question.append({"question_id":question_id,"flags":flags,
                                 "correct_trials":sum(flags),"passes":sum(flags)>=2})
        summaries.append({"prompt_name":name,"questions":per_question,
                          "passed_questions":sum(q["passes"] for q in per_question),
                          "question_count":len(per_question),
                          "trial_accuracy":sum(sum(q["flags"]) for q in per_question)/(3*len(per_question))})
    result = {"config":config,"model":"Qwen2.5-0.5B-Instruct","model_path":"sources/models/genai2024-hw2-qwen2.5-0.5b-instruct",
              "versions":{"torch":torch.__version__,"transformers":__import__("transformers").__version__},
              "complete":True,"rows":rows,"token_counts":token_counts,"summaries":summaries,
              "new_model_calls":total_calls,"repeat_new_model_calls":len(adapter.calls)-total_calls,
              "repeat_responses_identical":replay_equal,
              "source_methods":["GeminiModel.get_completion","GeminiModel.two_stage_completion",
                                "GeminiModel.set_cache_file","GeminiModel.save_cache","GeminiModel.load_cache"]}
    (directory/"model-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",default="experiments/output/genai2024-hw4")
    parser.add_argument("--config")
    parser.add_argument("--reuse-cache",action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else DEFAULT
    result = run(config,m.ROOT/args.output,refresh=not args.reuse_cache)
    print(json.dumps({"summaries":result["summaries"],"calls":result["new_model_calls"],
                      "repeat_calls":result["repeat_new_model_calls"]},ensure_ascii=False,indent=2))
