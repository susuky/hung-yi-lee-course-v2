"""Refresh source-gap records and offline activity links without changing ledger statuses."""
from pathlib import Path
import collections
import html
import json
import re

ROOT = (Path(__file__).resolve().parents[1] / 'course')


def generate():
    production = json.loads((ROOT / "data/production.json").read_text(encoding="utf8"))
    raw = (ROOT / "data/lessons.js").read_text(encoding="utf8")
    lessons = {row["id"]: row for row in json.loads(raw.split("=", 1)[1].strip().removesuffix(";"))}
    courses = {row["id"]: row for row in production["courses"]}
    records = [("影片", row) for row in production["videos"] if row["status"] != "complete"]
    records += [("課程項目", row) for row in production["items"] if row["status"] != "complete"]
    counts = collections.Counter(kind for kind, row in records)
    readable = sum(kind == "課程項目" and bool(row.get("ready_lesson_ids")) for kind, row in records)
    overview = f"目前有 {counts['影片']} 部影片、{counts['課程項目']} 個課程項目保留 partial/blocked 狀態。每項列出原件缺口、已提供的講義與既有核對紀錄。"
    coverage = f"其中 {readable} 個課程項目已有本地講義；其餘活動保留日期、來源紀錄與保存的官方原頁。"
    built = f"資料建置：{production.get('generated_at', '')}。"
    md = ["# 原始來源缺件清單", "", built, "", overview, "", coverage, ""]
    cards = []
    evidence_cache = {}
    offline_records = 0
    esc = html.escape

    for kind, row in records:
        title = row.get("title", row["id"])
        source = row.get("source_read") or {}
        gaps = row.get("remaining") or ["請閱讀此項的來源範圍紀錄。"]
        linked = [sid for sid in row.get("ready_lesson_ids", []) if sid in lessons]
        evidence = source.get("path")
        details = {}
        if not linked and evidence and evidence.endswith(".json") and (ROOT / evidence).is_file():
            if evidence not in evidence_cache:
                saved = json.loads((ROOT / evidence).read_text(encoding="utf8"))
                evidence_cache[evidence] = {item["id"]: item.get("source_evidence", {}) for item in saved.get("items", [])}
            details = evidence_cache[evidence].get(row["id"], {})

        anchor = ("video-" if kind == "影片" else "item-") + row["id"]
        course_ids = [cid for cid in row.get("courses", []) if cid in courses]
        date = str(row.get("date") or details.get("date") or "")
        if date and not re.match(r"^\d{4}[-/]", date) and course_ids:
            year = courses[course_ids[0]].get("year")
            if year:
                date = f"{year}/{date}"
        saved_page = details.get("saved_official_page")
        if saved_page and not (ROOT / saved_page).is_file():
            saved_page = ""
        if saved_page:
            offline_records += 1
        origin = details.get("official_url") or row.get("url")

        md += [f'<a id="{anchor}"></a>', "", f"## {kind}：{title}", "",
               f"- 項目：`{row['id']}`；狀態：{row['status']}。"]
        if date:
            md.append(f"- 日期：{date}")
        for cid in course_ids:
            md.append(f"- 課程：[{courses[cid]['title']}](../index.html#/course/{cid})")
        if saved_page:
            md.append(f"- [保存的官方原頁](../{saved_page})")
        if origin:
            md.append(f"- [線上官方入口]({origin})")
        md += [f"- 缺件：{gap}" for gap in gaps]
        if source.get("scope"):
            md.append("- 已核對範圍：" + str(source["scope"]))
        if source.get("mathematical_content_complete"):
            md.append("- 數學內容：既有核對紀錄標示已完成。")
        if evidence and (ROOT / evidence).exists():
            md.append(f"- [核對紀錄](../{evidence})")
        if linked:
            md.append("- 已提供講義：" + "、".join(f"[{lessons[sid]['title']}](../index.html#/lesson/{sid})" for sid in linked))
        else:
            md.append("- 已提供講義：此原課活動尚無對應的完整講義。")
        md.append("")

        metadata = [esc(date)] if date else []
        metadata += [f'<a href="../index.html#/course/{esc(cid, quote=True)}">{esc(courses[cid]["title"])}</a>' for cid in course_ids]
        metadata += [esc(row["status"])]
        actions = []
        if saved_page:
            actions.append(f'<a href="../{esc(saved_page, quote=True)}">保存的官方原頁</a>')
        if origin:
            actions.append(f'<a href="{esc(origin, quote=True)}" target="_blank" rel="noopener noreferrer">線上官方入口</a>')
        if evidence and (ROOT / evidence).exists():
            actions.append(f'<a href="../{esc(evidence, quote=True)}">核對紀錄</a>')
        lesson_links = "、".join(
            f'<a href="../index.html#/lesson/{esc(sid, quote=True)}">{esc(lessons[sid]["title"])}</a>'
            for sid in linked
        ) or "此原課活動尚無對應的完整講義。"
        scope = f'<p>已核對範圍：{esc(str(source["scope"]))}</p>' if source.get("scope") else ""
        math_note = "<p>數學內容已依既有核對紀錄完成。</p>" if source.get("mathematical_content_complete") else ""
        cards.append(
            f'<article id="{esc(anchor, quote=True)}" tabindex="-1"><h2>{esc(kind)}：{esc(title)}</h2>'
            + f'<p class="meta">{" · ".join(metadata)}</p><p class="record-links">{" · ".join(actions)}</p>'
            + "<ul>" + "".join("<li>" + esc(str(gap)) + "</li>" for gap in gaps) + "</ul>"
            + scope + math_note + f"<p><strong>已提供講義：</strong>{lesson_links}</p>"
            + f'<p class="meta record-id">{esc(row["id"])}</p></article>'
        )

    (ROOT / "docs/source-gaps.md").write_text("\n".join(md), encoding="utf8")
    page = (
        '<!doctype html><html lang="zh-Hant"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>原始來源缺件清單</title><style>'
        'body{font:17px/1.75 system-ui,sans-serif;color:#243028;background:#fafbf7;margin:0}'
        'main{max-width:960px;margin:auto;padding:32px 20px}a{color:#206044}'
        'article{border-top:1px solid #d7ded2;padding:18px 0;scroll-margin-top:16px;overflow-wrap:anywhere}'
        'article:target{border-top-color:#206044}article:focus{outline:none}'
        'a:focus-visible{outline:2px solid #206044;outline-offset:3px}'
        'h1{font-size:2rem}h2{font-size:1.15rem;margin:0 0 8px}'
        '.meta{font-size:.9rem;color:#5b665d;overflow-wrap:anywhere;margin:6px 0}'
        '.record-links{margin:10px 0}.record-id{font-size:.8rem}li{margin-bottom:6px}'
        '@media(max-width:480px){main{padding:20px 16px}h1{font-size:1.65rem}}'
        '</style><main><a href="../index.html#/progress">返回製作進度</a>'
        '<h1>原始來源缺件清單</h1>'
        + "<p>" + esc(built) + "</p><p>" + esc(overview) + "</p><p>" + esc(coverage) + "</p>"
        + "".join(cards) + "</main></html>"
    )
    (ROOT / "docs/source-gaps.html").write_text(page, encoding="utf8")
    print(json.dumps({
        "source_gaps": dict(counts), "status": "unchanged",
        "offline_activity_records": offline_records,
        "reports": ["docs/source-gaps.md", "docs/source-gaps.html"]
    }, ensure_ascii=False))


if __name__ == "__main__":
    generate()
