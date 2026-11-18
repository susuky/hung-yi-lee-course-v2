# -*- coding: utf-8 -*-
"""2025 spring HW1: run the official data path, tokenizer and small mechanics."""
from pathlib import Path
import argparse, ast, asyncio, contextlib, io, json, os, tempfile
from typing import List
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bs4 import BeautifulSoup
from charset_normalizer import detect
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sources/code/root-spring-hw1-rag2025"
NOTEBOOK = ROOT / "sources/notebooks/root-spring-hw1-rag2025-official.ipynb"
MODEL_NAME = "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF"

def official_cell(needle):
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return next("".join(c["source"]) for c in cells
                if c["cell_type"] == "code" and needle in "".join(c["source"]))

def definition(source, name):
    tree = ast.parse(source)
    selected = next(node for node in tree.body if getattr(node, "name", None) == name)
    return ast.fix_missing_locations(ast.Module(body=[selected], type_ignores=[]))

def load_data(tokenizer):
    public = [line.strip().split(",", 1) for line in
              (DATA / "public.txt").read_text(encoding="utf-8").splitlines()]
    private = (DATA / "private.txt").read_text(encoding="utf-8").splitlines()
    rows = []
    for qid, (group, question) in enumerate(
            [("public", p[0]) for p in public] +
            [("private", question) for question in private], 1):
        rows.append({"id": qid, "group": group, "question": question,
                     "characters": len(question), "utf8_bytes": len(question.encode("utf-8")),
                     "tokens": len(tokenizer.encode(question, add_special_tokens=False)),
                     "first_100_characters": question[:100]})
    examples = {
        "bear_full": public[6][0],
        "bear_core": "請問熊仔的碩班指導教授為？",
        "bear_keywords": "熊仔 碩班 指導教授",
        "private31_full": private[0],
        "private31_core": "李宏毅在臺灣大學開設的機器學習2023年春季班，第15個作業的名稱是什麼？",
        "private31_keywords": "李宏毅 機器學習 2023 春季 HW15 作業名稱"}
    measured = {key: {"text": value, "characters": len(value),
                     "utf8_bytes": len(value.encode("utf-8")),
                     "tokens": len(tokenizer.encode(value, add_special_tokens=False))}
                for key, value in examples.items()}
    return public, private, rows, measured

def agent_messages():
    backend = object()
    calls = []
    def record_response(model, messages):
        calls.append({"same_loaded_model": model is backend, "messages": messages})
        return "已記錄輸入"
    namespace = {"llama3": backend, "generate_response": record_response}
    source = official_cell("class LLMAgent")
    exec(compile(definition(source, "LLMAgent"), "<official LLMAgent>", "exec"), namespace)
    Agent = namespace["LLMAgent"]
    roles = [("問題整理員", "只輸出核心問句，保留人物、年份、課程與作業編號。"),
             ("搜尋詞整理員", "只輸出能找到答案的搜尋詞，保留問題要求的關係。"),
             ("回答者", "根據提供的資料，以最短的繁體中文答案回答。")]
    for role, task in roles:
        Agent(role, task).inference("熊仔的碩班指導教授為誰？")
    empty = Agent("回答者", "回答", llm="changed-name-only").inference("測試")
    return {"measurement": "官方類別實際呼叫記錄函式；函式只記錄輸入",
            "calls": calls, "call_count": len(calls),
            "message_counts": [len(c["messages"]) for c in calls],
            "changing_only_model_string_returns": empty}

def search_mechanics(question):
    urls = [f"https://example.org/offline-fixture/{i}" for i in range(1, 7)]
    htmls = [
        "<html><body><p>English advisor name: Professor Example.</p></body></html>",
        None,
        "<html><body><p>這是人工教學網頁，問題的導師姓名寫作甲老師。</p></body></html>",
        "<html><body><p>這是人工教學網頁，這一頁談乙獎項與音樂作品。</p></body></html>",
        "<html><body><p>這是人工教學網頁，這一頁談學校與研究所。</p></body></html>",
        "<html><body><p>這是人工教學網頁，第六頁保留另一段較晚取得的文字。</p></body></html>"]
    requests = []
    def fake_search(keyword, num_results, **kwargs):
        requests.append({"keyword": keyword, "requested_urls": num_results, **kwargs})
        return urls[:num_results]
    async def get_htmls(selected):
        return [htmls[urls.index(url)] for url in selected]
    namespace = {"List": List, "_search": fake_search, "get_htmls": get_htmls,
                 "BeautifulSoup": BeautifulSoup, "detect": detect}
    exec(compile(definition(official_cell("async def search("), "search"),
                 "<official search>", "exec"), namespace)
    runs = []
    for count in [1, 2, 3]:
        text = asyncio.run(namespace["search"](question, n_results=count))
        runs.append({"n_results": count, "request": requests[-1], "texts": text,
                     "returned": len(text)})
    soup_rows = []
    for url, html in zip(urls, htmls):
        if html is None:
            soup_rows.append({"url": url, "available": False})
        else:
            soup = BeautifulSoup(html, "html.parser")
            soup_rows.append({"url": url, "available": True,
                "detected_serialized_encoding": detect(soup.encode()).get("encoding"),
                "official_text": "".join(soup.get_text().split()),
                "text_with_spaces": soup.get_text(" ", strip=True)})
    good = [r for r in soup_rows if r["available"]]
    utf8 = [r for r in good if r["detected_serialized_encoding"] == "utf-8"]
    repaired = [{"url": r["url"], "text": r["text_with_spaces"]} for r in good][:3]
    return {"measurement": "六個人工 HTML fixture；執行官方 search 函式，沒有送出網路要求",
            "runs": runs, "fixtures": soup_rows, "repaired_first_three": repaired,
            "stage_counts": [len(urls), len(good), len(utf8), len(runs[2]["texts"])]}

def budget_mechanics(tokenizer, question, page_tokens, n_ctx):
    raw = [" reference" * n for n in [6000, 7000, 5000]]
    clipped = [tokenizer.decode(tokenizer.encode(t, add_special_tokens=False)[:page_tokens])
               for t in raw]
    role = "你根據提供的資料回答問題，以繁體中文輸出最短正確答案。"
    task = "請根據以下資料回答核心問題。"
    def messages(documents):
        context = "\n\n".join(f"資料 {i}\n{doc}" for i, doc in enumerate(documents, 1))
        return [{"role": "system", "content": role},
                {"role": "user", "content": f"{task}\n核心問題：{question}\n{context}"}]
    def measure(documents):
        msg = messages(documents)
        rendered = tokenizer.apply_chat_template(msg, tokenize=False,
                    add_generation_prompt=True, date_string="28 Feb 2025")
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        prompt = len(ids)
        return {"document_tokens": [len(tokenizer.encode(d, add_special_tokens=False)) for d in documents],
                "prompt_tokens": prompt, "requested_output_tokens": 512,
                "total_requested": prompt + 512, "n_ctx": n_ctx,
                "fits_requested_output": prompt + 512 <= n_ctx,
                "remaining_for_output": max(0, n_ctx - prompt),
                "expected_from_llama_cpp_034_source": "ValueError: prompt >= n_ctx" if prompt >= n_ctx
                    else f"max_tokens={min(512, n_ctx - prompt)}",
                "template_prefix": rendered[:380]}
    config = json.loads((DATA / "llama31-tokenizer/config.json").read_text(encoding="utf-8"))
    kv_bytes_per_token = 2 * config["num_hidden_layers"] * config["num_key_value_heads"] * config["head_dim"] * 2
    return {"measurement": "本地 Llama 3.1 tokenizer 與其保存的 HF chat template；人工 reference 長文本",
            "date_string": "28 Feb 2025", "page_token_cap": page_tokens,
            "raw": measure(raw), "clipped": measure(clipped),
            "kv_assumption": "單序列、每個 K/V 元素 2 bytes，僅 K/V 陣列",
            "kv_bytes_per_token": kv_bytes_per_token,
            "kv_GiB_16384": kv_bytes_per_token * 16384 / 2**30,
            "kv_GiB_131072": kv_bytes_per_token * 131072 / 2**30}

def score(public_correct, private_correct):
    return 4 + sum(public_correct >= k for k in [4, 10, 18]) + sum(private_correct >= k for k in [6, 15, 22])

def resume_mechanics():
    source = official_cell('STUDENT_ID = ""')
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "STUDENT_ID" for t in node.targets) and isinstance(node.value, ast.Constant):
            node.value = ast.Constant("teaching")
    compiled = compile(ast.fix_missing_locations(tree), "<official result loop>", "exec",
                       flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    combine = official_cell("# Combine the results")
    runs = []
    start = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="spring-rag-teaching-") as td:
        work = Path(td)
        for folder, label in [("run-a", "甲"), ("run-a", "乙"), ("run-b", "乙")]:
            here = work / folder
            here.mkdir(exist_ok=True)
            for name in ["public.txt", "private.txt"]:
                (here / name).write_text((DATA / name).read_text(encoding="utf-8"), encoding="utf-8")
            calls = []
            async def pipeline(question):
                calls.append(question)
                return f"教學記號{label}{len(calls)}\n同一筆回答"
            env = {"pipeline": pipeline}
            os.chdir(here)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    asyncio.run(eval(compiled, env))
                    exec(compile(combine, "<official combine loop>", "exec"), env)
                combined = (here / "teaching.txt").read_text(encoding="utf-8").splitlines()
                runs.append({"folder": folder, "pipeline_label": label,
                    "pipeline_calls": len(calls), "combined_lines": len(combined),
                    "first": combined[0], "last": combined[-1]})
            finally:
                os.chdir(start)
    return {"measurement": "官方逐題迴圈與合併程式；輸出為明確標示的教學記號",
            "runs": runs,
            "lexical_order_first_ten": sorted([str(i) for i in range(1, 91)])[:10],
            "numeric_order_first_ten": list(range(1, 11))}

def plot_results(result, out):
    plt.rcParams.update({"font.family": "Microsoft JhengHei", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "#f6f8fc", "axes.facecolor": "#f6f8fc",
                         "axes.titleweight": "bold", "savefig.facecolor": "#f6f8fc"})
    plots = []
    fig, ax = plt.subplots(figsize=(10.8, 5.7), layout="constrained")
    for group, color, label in [("public", "#195c9c", "公開 30 題"), ("private", "#c05a2c", "隱藏 60 題")]:
        rows = [r for r in result["questions"] if r["group"] == group]
        ax.scatter([r["id"] for r in rows], [r["characters"] for r in rows], s=38, color=color, label=label)
    ax.axhline(100, color="#8b2741", linestyle="--", label="搜尋保留前 100 字元")
    first = result["questions"][30]
    ax.annotate(f'第31題：{first["characters"]}字元', (31, first["characters"]),
                xytext=(40, first["characters"] + 50), arrowprops={"arrowstyle": "->"})
    ax.set(xlabel="題號（1–30 公開；31–90 隱藏）", ylabel="完整問題字元數",
           title="問題有多長？先看官方 90 題的實際分布")
    ax.legend(loc="upper right")
    fig.savefig(out / "question_lengths.png", dpi=140); plt.close(fig); plots.append("question_lengths.png")
    fig, ax = plt.subplots(figsize=(9.2, 5.1), layout="constrained")
    counts = result["search"]["stage_counts"]
    bars = ax.bar(["候選網址", "取到 HTML", "通過原程式\nUTF-8 條件", "最後回傳"], counts,
                  color=["#195c9c", "#417db1", "#a05a37", "#c05a2c"])
    ax.bar_label(bars, padding=5); ax.set_ylim(0, 7)
    ax.set(ylabel="頁數", title="六個人工網頁逐步通過官方 search()")
    ax.text(0.02, .95, "英文頁：HTML 取得成功，編碼偵測回傳 ascii", transform=ax.transAxes, va="top", fontsize=10)
    fig.savefig(out / "search_filter.png", dpi=140); plt.close(fig); plots.append("search_filter.png")
    fig, ax = plt.subplots(figsize=(10.4, 5.5), layout="constrained")
    b = result["budget"]
    values = [b["raw"]["prompt_tokens"], b["clipped"]["prompt_tokens"]]
    names = ["三頁全文", f'每頁最多 {b["page_token_cap"]:,} tokens']
    bars = ax.barh(names, values, color=["#c05a2c", "#195c9c"], height=.5)
    ax.barh(names, [512, 512], left=values, color="#83b4b5", height=.5, label="預留回答 512")
    for i, value in enumerate(values):
        ax.text(value/2, i, f'輸入 {value:,}', color="white", ha="center", va="center")
        ax.text(value+650, i, f'合計 {value+512:,}', va="center", fontsize=10)
    ax.axvline(b["raw"]["n_ctx"], color="#8b2741", linestyle="--", label=f'n_ctx={b["raw"]["n_ctx"]:,}')
    ax.set_xlim(0, max(max(values)+3000, b["raw"]["n_ctx"]+2000))
    ax.set(xlabel="tokens（已計入完整 HF chat template）",
           title="輸入與輸出共用上下文：用實際 tokenizer 數一次")
    ax.legend(loc="lower right")
    fig.savefig(out / "context_budget.png", dpi=140); plt.close(fig); plots.append("context_budget.png")
    grid = np.array([[score(p, q) for p in range(31)] for q in range(61)])
    fig, ax = plt.subplots(figsize=(9.4, 6.2), layout="constrained")
    im = ax.imshow(grid, origin="lower", extent=[-.5,30.5,-.5,60.5], aspect="auto",
                   vmin=4, vmax=10, cmap="Blues")
    for p in [4, 10, 18]: ax.axvline(p-.5, color="white", linewidth=1.1)
    for q in [6, 15, 22]: ax.axhline(q-.5, color="white", linewidth=1.1)
    ax.scatter([17,18], [21,22], color=["#edb44d","#c54442"], s=70)
    ax.annotate("(17,21) → 8 分", (17,21), xytext=(5,34), arrowprops={"arrowstyle":"->"}, color="#2b3044")
    ax.annotate("(18,22) → 10 分", (18,22), xytext=(20,43), arrowprops={"arrowstyle":"->","color":"white"}, color="white")
    ax.set(xlabel="公開答對題數（共 30 題）", ylabel="隱藏答對題數（共 60 題）",
           title="2025 HW1 的六個門檻（已完成兩項繳交）")
    fig.colorbar(im, ax=ax, ticks=range(4,11), label="作業分數")
    fig.savefig(out / "score_thresholds.png", dpi=140); plt.close(fig); plots.append("score_thresholds.png")
    return plots

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--page-tokens", type=int, default=3000)
    parser.add_argument("--n-ctx", type=int, default=16384)
    parser.add_argument("--output", default="experiments/spring_rag_agents2025")
    parser.add_argument("--figures", default="assets/experiments/spring-rag-agents2025")
    args = parser.parse_args()
    output, figures = ROOT / args.output, ROOT / args.figures
    output.mkdir(parents=True, exist_ok=True); figures.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(DATA / "llama31-tokenizer", local_files_only=True)
    public, private, rows, examples = load_data(tokenizer)
    result = {"dataset": {"public": len(public), "private": len(private),
                "over_100_characters": {g: sum(r["characters"]>100 for r in rows if r["group"]==g) for g in ["public","private"]}},
              "questions": rows, "examples": examples,
              "agent": agent_messages(), "search": search_mechanics(private[0]),
              "budget": budget_mechanics(tokenizer, examples["private31_core"]["text"], args.page_tokens, args.n_ctx),
              "scores": [{"public":p,"private":q,"score":score(p,q)} for p,q in [(17,21),(18,21),(18,22),(0,0),(30,60)]],
              "resume": resume_mechanics()}
    result["plots"] = plot_results(result, figures)
    (output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in ["questions"]}, ensure_ascii=False, indent=2))
    return result

if __name__ == "__main__":
    main()
