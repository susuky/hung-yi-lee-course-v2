"""原版 HW9 的文字切段、字數與評分格式實算。"""
from pathlib import Path
import ast
import contextlib
import datetime
import io
import json
import re
import sys
import textwrap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".qa/genai2024-hw9-deps"))
from opencc import OpenCC
import srt

OFFICIAL = ROOT / "sources/notebooks/genai2024-hw9-official.ipynb"
SAVED_SRT = ROOT / "sources/transcripts/genai2024-hw9-official-saved.srt"
AUDIO = ROOT / "sources/data/genai2024-hw9/ntu-gen-ai-2024-hw9-16k.mp3"


def cells():
    return json.loads(OFFICIAL.read_text(encoding="utf-8"))["cells"]


def source_of(index):
    return "".join(cells()[index]["source"])


def official_functions():
    ns = {"re": re, "json": json, "OpenCC": OpenCC, "textwrap": textwrap}
    for index in (25, 26, 99):
        tree = ast.parse(source_of(index))
        selected = ast.Module(
            body=[n for n in tree.body if isinstance(n, ast.FunctionDef)],
            type_ignores=[],
        )
        exec(compile(selected, f"official-cell-{index}", "exec"), ns)
    return ns


def prepare_text(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    ns = official_functions()
    with contextlib.redirect_stdout(io.StringIO()):
        text = ns["extract_and_save_text"](
            str(SAVED_SRT), str(output / "transcript.txt")
        )
    return text, ns["chunk_text"]


def grade_2024(summary_score, completed_quiz=False):
    """投影片 p59 的摘要部分，再加 p70–71 的問卷一分。"""
    score = float(summary_score)
    if 95 <= score <= 100:
        summary_points = 9.0
    elif 90 <= score < 95:
        summary_points = 8.5
    elif 85 <= score < 90:
        summary_points = 8.0
    elif 80 <= score < 85:
        summary_points = 7.5
    elif 75 <= score < 80:
        summary_points = 7.0
    elif 70 <= score < 75:
        summary_points = 6.5
    else:
        summary_points = 0.0
    return {"summary": summary_points, "quiz": float(completed_quiz),
            "total": summary_points + float(completed_quiz)}


def check_format_examples(output):
    """人工格式字串供原函式重播，檔案不含平台評分結果。"""
    output = Path(output) / "manual-format-fixtures"
    output.mkdir(parents=True, exist_ok=True)
    check = official_functions()["check_format"]
    cases = [
        ("fullwidth", "總分：95", ".json"),
        ("suffix", "總分：95分", ".json"),
        ("out_of_100", "總分：95/100", ".json"),
        ("ascii_colon", "總分:95", ".json"),
        ("space", "總分： 95", ".json"),
        ("decimal", "總分：95.5", ".json"),
        ("negative", "總分：-5", ".json"),
        ("above_100", "總分：195", ".json"),
        ("last_match", "初評總分：95\n修訂總分：80", ".json"),
        ("uppercase_extension", "總分：95", ".JSON"),
        ("zero", "總分：0", ".json"),
    ]
    rows = []
    for name, text, suffix in cases:
        path = output / (name + suffix)
        payload = {"fixture_origin": "manually written format exercise",
                   "history": [{"messages": [{"content": "人工摘要格式練習"},
                                             {"content": text}]}]}
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            ok, score = check(str(path))
        rows.append({"case": name, "text": text, "extension": suffix,
                     "format_ok": ok, "parsed_score": score,
                     "score_python_type": type(score).__name__,
                     "stdout": log.getvalue().strip()})
    # 最新一輪分數為 99；原函式仍取 history[0].messages[1] 中的 70。
    payload = {"fixture_origin": "manually written history exercise",
               "history": [{"messages": [{"content": "first"}, {"content": "總分：70"}]},
                           {"messages": [{"content": "second"}, {"content": "總分：99"}]}]}
    path = output / "two_histories.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        ok, score = check(str(path))
    rows.append({"case": "two_histories", "text": "first70 / second99",
                 "format_ok": ok, "parsed_score": score,
                 "score_python_type": type(score).__name__})
    return rows


def notebook_mechanics(output, tokenizer=None):
    output = Path(output)
    text, split = prepare_text(output)
    subtitles = list(srt.parse(SAVED_SRT.read_text(encoding="utf-8")))
    chunks_by_width = {}
    for width in (256, 512, 768, 1024):
        chunks = split(text, width)
        item = {"count": len(chunks), "lengths": [len(x) for x in chunks],
                "total_chunk_chars": sum(map(len, chunks)),
                "multistage_calls": len(chunks) + 1, "refinement_calls": len(chunks)}
        if tokenizer is not None:
            item["qwen_tokens"] = [len(tokenizer.encode(x, add_special_tokens=False))
                                   for x in chunks]
        chunks_by_width[str(width)] = item
    ns = official_functions()
    ns.update(output_subtitle_path=str(SAVED_SRT),
              output_raw_text_path=str(output / "literal-512.txt"),
              chunk_length=256)
    with contextlib.redirect_stdout(io.StringIO()):
        exec(source_of(28), ns)
    conversion_in = "软件和软实力，大智，城市能力。"
    fixture = "學問是做出來的。\nsoft skills 很重要。"
    units = {"text": fixture, "python_characters": len(fixture),
             "utf8_bytes": len(fixture.encode("utf-8")),
             "whitespace_fields": len(fixture.split())}
    if tokenizer is not None:
        units["qwen_tokens"] = len(tokenizer.encode(fixture, add_special_tokens=False))
        units["qwen_token_pieces"] = [
            tokenizer.decode([i]) for i in tokenizer.encode(fixture, add_special_tokens=False)
        ]
    example_scores = [18, 17, 19, 18, 16]
    result = {
        "source": str(OFFICIAL.relative_to(ROOT)),
        "transcript": {"source": str(SAVED_SRT.relative_to(ROOT)),
                       "srt_segments": len(subtitles),
                       "start_seconds": subtitles[0].start.total_seconds(),
                       "end_seconds": subtitles[-1].end.total_seconds(),
                       "characters_with_whitespace": len(text),
                       "characters_without_whitespace": len(re.sub(r"\s", "", text)),
                       "utf8_bytes": len(text.encode("utf-8"))},
        "chunks_by_width": chunks_by_width,
        "ignored_chunk_length": {"set_variable": 256,
                                "literal_in_cell28": 512,
                                "actual_chunks": len(ns["chunks"]),
                                "wired_256_chunks": len(split(text, ns["chunk_length"]))},
        "units": units,
        "conversion": {"input": conversion_in,
                       "s2t": OpenCC("s2t").convert(conversion_in)},
        "format_examples": check_format_examples(output),
        "manual_score": {"criteria": example_scores, "sum": sum(example_scores),
                         "grade": grade_2024(sum(example_scores), True)},
        "grade_boundaries": [
            {"score": x, **grade_2024(x, True)}
            for x in (69, 70, 74, 75, 79, 80, 84, 85, 89, 90, 94, 95, 100)
        ],
        "srt_reindex": srt.compose([
            srt.Subtitle(index=0, start=datetime.timedelta(seconds=1.25),
                         end=datetime.timedelta(seconds=2.5), content="學問")
        ]),
    }
    return result


def original_state_replay(model_results, output):
    """用已保存的真實 Qwen 回答重播兩個原 Notebook 狀態問題。"""
    output = Path(output)
    first_real = model_results["refinement"]["summaries"][0]
    last_map = model_results["multistage"]["summaries"][-1]
    chunks = model_results["chunks"][:2]
    ns = official_functions()
    ns.update(chunks=chunks, paragraph_summarizations=[],
              summarization=lambda **kwargs: first_real,
              summarization_prompt_template="摘要：<text>",
              summarization_prompt_refinement_template="合併摘要：<text>",
              client=None, model_name="recorded-Qwen-response",
              temperature=0.0, top_p=1.0, max_tokens=1,
              time=__import__("time"))
    with contextlib.redirect_stdout(io.StringIO()):
        exec(source_of(52), ns)
    try:
        ns["chunk_text"]("重新切段", 2)
        shadow_error = None
    except TypeError as e:
        shadow_error = type(e).__name__ + ": " + str(e)
    display_cases = []
    for has_response in (False, True):
        branch = dict(ns)
        branch.update(chunks=chunks[:1], paragraph_summarizations=[])
        branch.pop("response", None)
        if has_response:
            branch["response"] = last_map
        log = io.StringIO()
        error = None
        try:
            with contextlib.redirect_stdout(log):
                exec(source_of(96), branch)
        except NameError as e:
            error = type(e).__name__ + ": " + str(e)
        display_cases.append({
            "existing_response": has_response,
            "error": error,
            "stored_first_summary": branch["paragraph_summarizations"][0],
            "displayed_response": last_map if has_response else None,
            "stdout": log.getvalue(),
        })
    result = {"scope": "No model calls; exact original cells replayed with saved actual Qwen strings.",
              "chunk_text_type_after_second_refinement": type(ns["chunk_text"]).__name__,
              "calling_chunk_text_again": shadow_error,
              "claude_first_display": display_cases}
    (output / "original-state-replay.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/output/genai2024-hw9")
    args = parser.parse_args()
    out = ROOT / args.output
    result = notebook_mechanics(out)
    (out / "mechanics-results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"characters": result["transcript"]["characters_with_whitespace"],
                      "chunks512": result["chunks_by_width"]["512"]["count"],
                      "format_cases": len(result["format_examples"])}, ensure_ascii=False))
