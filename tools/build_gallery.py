"""Build compact gallery covers from the actual lesson illustrations.

Run after updating content: python scripts/build_gallery.py
The generated catalogue is loaded as a regular script, including from file://.
"""
from __future__ import annotations

import json
import math
import re
import html
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from PIL import Image, ImageOps

ROOT = (Path(__file__).resolve().parents[1] / 'course')
OUTPUT = ROOT / "assets/gallery"
CATALOG = ROOT / "data/gallery.js"

# Editorial choices tie the opening question to an actual illustration in the lesson.
CURATED_COVERS = {
    "gradient-optimization": [
        "assets/diagrams/math-gradient/ravine-trajectories.svg",
        "同一個狹谷，不同學習率的更新軌跡與損失變化"
    ],
    "pca": [
        "assets/frames/morning-factorization2026/iwh5o_M4BNU-1180.webp",
        "PCA：散點資料在不同方向上的投影"
    ],
    "attention-basics": [
        "assets/frames/morning-attentionbase2026/gmsMY5kc-zw/frame-000880.webp",
        "Self-attention：Q、K、V 與注意力矩陣的完整運算"
    ],
    "pytorch-training-loop": [
        "assets/frames/morning-pytorch2026/saZUcwonxwU/0390.webp",
        "DataLoader 將五筆資料合成一個 mini-batch"
    ],
    "rag-workshop": [
        "assets/frames/AyQuAm8p7Wc/frame-000420.webp",
        "RAG：整理資料、檢索證據，再產生有依據的回答"
    ],
    "diffusion-basics": [
        "assets/frames/azBugJzmz-o/frame-000110.webp",
        "逐步去除雜訊，讓貓的輪廓出現"
    ],
    "asr-ctc-transducers-2020": [
        "assets/frames/CGuLuBaLIeI/frame-000625.webp",
        "CTC：多條聲音對齊路徑，對應同一段文字"
    ],
    "q-learning-dqn-2018": [
        "assets/frames/o_g9JUMw1Oc/frame-001176.webp",
        "Pong 不同時刻的動作價值：等待、向上與向下"
    ],
    "circuit-node-analysis-2014": [
        "assets/slides/circuit2014-lecture-2-node-v6/page-013.webp",
        "節點分析：由節點電位寫出三條支路電流"
    ],
    "backpropagation": [
        "assets/frames/ibJpTrp5mcE/frame-001870.webp",
        "反向傳播：前向保留輸入，反向回傳梯度，兩者相乘"
    ],
    "cnn": [
        "assets/frames/FrKWiRv254g/frame-000165.webp",
        "CNN 從貓的像素逐層辨認邊緣、紋理與物件"
    ],
    "adversarial-examples": [
        "assets/frames/xGQKhbjrFRk/frame-000400.webp",
        "看起來相同的貓，擾動後卻被模型判為海星"
    ],
    "generalization-validation": [
        "assets/diagrams/math-generalization/selection-optimism.svg",
        "候選模型越多，最高驗證分數上升，新資料仍是 50%"
    ]
}

class Images(HTMLParser):
    def __init__(self):
        super().__init__()
        self.items = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "img":
            item = dict(attrs)
            if item.get("src"):
                self.items.append(item)

def local_path(value):
    parsed = urlsplit(html.unescape(value))
    if parsed.scheme or parsed.netloc:
        return None
    path = ROOT / unquote(parsed.path).lstrip("/")
    return path if path.is_file() else None

def candidates(lesson):
    found = []
    seen = set()
    sections = lesson.get("sections", [])
    for position, section in enumerate(sections):
        parser = Images()
        parser.feed(section.get("html", ""))
        for n, item in enumerate(parser.items):
            src = html.unescape(item["src"])
            if src in seen:
                continue
            seen.add(src)
            path = local_path(src)
            if path is None or path.suffix.lower() not in {".webp", ".png", ".jpg", ".jpeg", ".svg", ".gif"}:
                continue
            alt = item.get("alt", "") or section["title"]
            text = alt + " " + section["title"]
            score = 15 - position / max(1, len(sections)) * 18 - n * 0.25
            if re.search(r"封面|copyright|logo|thank|agenda|大綱|目錄|課程資訊|繳交|課表|來源範圍|宣告", text, re.I):
                score -= 35
            if re.search(r"架構|流程|示意|幾何|圖解|例子|範例|分布|曲線|網路|矩陣|視覺|構造|比較|步驟|關係|預測|實驗", text, re.I):
                score += 12
            if re.search(r"圖解|figures|diagrams", src, re.I):
                score += 6
            if re.search(r"完整.*原稿|逐頁|附錄|原始.*全部", section["title"]):
                score -= 14
            found.append((score, position, src, alt, section["id"], path))
    return sorted(found, key=lambda row: -row[0])

def svg_shell(title, body):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="720" height="440" viewBox="0 0 720 440" role="img" aria-label="{html.escape(title, quote=True)}">
<rect width="720" height="440" rx="0" fill="#f5f7fc"/>
<style>text{{font-family:Segoe UI,Microsoft JhengHei,Arial,sans-serif;fill:#273550}}.title{{font-size:25px;font-weight:700}}.label{{font-size:20px}}.small{{font-size:16px;fill:#566680}}.axis{{stroke:#aab7cc;stroke-width:2}}.line{{stroke:#425bb5;stroke-width:5;fill:none}}.accent{{fill:#425bb5}}.warm{{fill:#bf6c42}}.panel{{fill:white;stroke:#d5ddeb;stroke-width:2}}</style>
<text x="38" y="50" class="title">{html.escape(title)}</text>{body}</svg>'''

DIAGRAMS = {
 "research-problem-contract": ("把錯誤的代價寫進目標", '''
<rect class="panel" x="38" y="90" width="300" height="215" rx="12"/><text x="65" y="130" class="label">一次決策</text>
<text x="65" y="175" class="small">資訊截止 → 預測 → 動作</text><path d="M70 210H300" class="line"/><text x="65" y="250" class="small">損失 = 5 × FP + FN</text>
<rect class="panel" x="365" y="90" width="315" height="215" rx="12"/><text x="390" y="130" class="label">門檻隨成本改變</text><text x="390" y="188" style="font-size:34px;fill:#425bb5">p &gt; 5 / 6</text><text x="390" y="238" class="small">FP 成本 5，FN 成本 1</text><text x="390" y="272" class="small">依後驗機率決定是否判正</text>
<text x="38" y="365" class="label">先定義成功，再選擇模型。</text><text x="38" y="400" class="small">課內成本示例：固定模型，決策也會因代價而不同。</text>'''),
 "research-numerical-stability": ("同樣 16 位元，不同的數值行為", '''
<text x="42" y="110" class="label">FP16</text><rect x="140" y="82" width="32" height="64" fill="#c27955"/><rect x="172" y="82" width="160" height="64" fill="#677dc8"/><rect x="332" y="82" width="320" height="64" fill="#a8c5d2"/>
<text x="145" y="123" fill="white">1</text><text x="240" y="123" fill="white">5</text><text x="475" y="123">10</text>
<text x="42" y="212" class="label">BF16</text><rect x="140" y="182" width="32" height="64" fill="#c27955"/><rect x="172" y="182" width="256" height="64" fill="#677dc8"/><rect x="428" y="182" width="224" height="64" fill="#a8c5d2"/>
<text x="145" y="223" fill="white">1</text><text x="290" y="223" fill="white">8</text><text x="530" y="223">7</text>
<text x="140" y="292" class="small">符號</text><text x="235" y="292" class="small">指數</text><text x="480" y="292" class="small">尾數小數</text>
<text x="42" y="355" class="label">FP16：精度較細  ·  BF16：範圍較廣</text><text x="42" y="398" class="small">先找第一個 NaN / Inf，再追運算與累積精度。</text>'''),
 "research-roofline-and-serving": ("Roofline：算得快，還是搬得慢？", '''
<path class="axis" d="M90 90V335H655"/><path class="line" d="M90 335L330 140H650"/>
<path d="M330 140V335" stroke="#c9d1e2" stroke-dasharray="7 6" stroke-width="2"/>
<text x="120" y="210" class="label" transform="rotate(-38 120 210)">頻寬限制</text><text x="415" y="120" class="label">運算上限</text>
<text x="280" y="380" class="label">運算強度 FLOP / byte →</text><text x="36" y="285" class="small" transform="rotate(-90 36 285)">可達吞吐 FLOP / s →</text>
<text x="100" y="418" class="small">可達效能 = min（峰值運算，頻寬 × 運算強度）</text>'''),
 "research-split-stress-tests": ("讓評估沿著真實時間前進", '''
<text x="40" y="112" class="small">時間 →</text><path class="axis" d="M130 105H675"/>
<rect x="45" y="150" width="320" height="75" rx="8" fill="#677dc8"/><rect x="385" y="150" width="115" height="75" rx="8" fill="#a8c5d2"/><rect x="520" y="150" width="155" height="75" rx="8" fill="#d7ad86"/>
<text x="160" y="196" style="fill:white;font-size:22px">訓練</text><text x="420" y="196" class="label">驗證</text><text x="568" y="196" class="label">測試</text>
<path d="M375 135V245M510 135V245" stroke="#c05f4c" stroke-width="3" stroke-dasharray="6 5"/>
<text x="43" y="292" class="label">特徵只使用預測當下可知的資料</text><text x="43" y="337" class="small">群組、時間、地區：依部署情境選擇切分方式</text><text x="43" y="390" class="small">觀察平均分數，也檢查最容易失敗的資料切片。</text>'''),
 "research-uncertainty-and-selection": ("比較同一批資料上的差異", '''
<path class="axis" d="M120 112V330H658"/><path d="M382 95V330" stroke="#aab7cc" stroke-dasharray="7 5" stroke-width="2"/>
<text x="42" y="156" class="label">候選 A</text><text x="42" y="228" class="label">候選 B</text><text x="42" y="300" class="label">候選 C</text>
<path d="M245 150H470M245 139V161M470 139V161" class="line"/><circle cx="356" cy="150" r="9" fill="#425bb5"/>
<path d="M410 222H580M410 211V233M580 211V233" class="line"/><circle cx="495" cy="222" r="9" fill="#425bb5"/>
<path d="M290 294H460M290 283V305M460 283V305" class="line"/><circle cx="375" cy="294" r="9" fill="#425bb5"/>
<text x="363" y="360" class="small">0</text><text x="152" y="398" class="small">配對分數差與不確定區間（示意） →</text>'''),
 "research-calibration-and-routing": ("信心，要對得上實際正確率", '''
<path class="axis" d="M90 90V335H405"/><path d="M90 335L405 90" stroke="#aab7cc" stroke-width="3" stroke-dasharray="7 6"/>
<path d="M118 315L165 288L212 250L260 205L307 168L354 130L390 109" class="line"/>
<text x="155" y="377" class="label">預測信心 →</text><text x="40" y="290" class="small" transform="rotate(-90 40 290)">實際正確率 →</text>
<rect class="panel" x="455" y="115" width="225" height="70" rx="10"/><text x="492" y="158" class="label">直接回答</text><rect class="panel" x="455" y="215" width="225" height="70" rx="10"/><text x="483" y="258" class="label">升級／拒答</text>
<text x="455" y="330" class="small">用風險和成本決定路由</text><text x="455" y="365" class="small">校準曲線為概念示意</text>'''),
 "research-path-dependence": ("先讓不同假設競爭", '''
<rect class="panel" x="245" y="85" width="230" height="62" rx="10"/><text x="287" y="124" class="label">同一個問題</text>
<path d="M360 147V180H135V210M360 180V210M360 180H585V210" stroke="#aab7cc" stroke-width="3" fill="none"/>
<rect x="40" y="210" width="190" height="70" fill="#dce3f8" rx="10"/><rect x="265" y="210" width="190" height="70" fill="#dceef0" rx="10"/><rect x="490" y="210" width="190" height="70" fill="#f2e1d3" rx="10"/>
<text x="85" y="254" class="label">資料假設</text><text x="310" y="254" class="label">模型假設</text><text x="535" y="254" class="label">評估假設</text>
<text x="56" y="337" class="label">便宜的區分實驗 → 淘汰 → 才擴大投入</text><text x="56" y="389" class="small">保留反例，定期重問：哪個假設最值得推翻？</text>'''),
 "research-capstone": ("從假設，走到部署決策", '''
<rect class="panel" x="40" y="100" width="190" height="85" rx="10"/><rect class="panel" x="265" y="100" width="190" height="85" rx="10"/><rect class="panel" x="490" y="100" width="190" height="85" rx="10"/>
<text x="88" y="150" class="label">定義決策</text><text x="314" y="150" class="label">切分資料</text><text x="539" y="150" class="label">比較假設</text>
<path d="M232 142H262M457 142H487M585 187V235" stroke="#677dc8" stroke-width="3" fill="none"/>
<rect class="panel" x="490" y="238" width="190" height="85" rx="10"/><rect class="panel" x="265" y="238" width="190" height="85" rx="10"/><rect class="panel" x="40" y="238" width="190" height="85" rx="10"/>
<text x="539" y="288" class="label">壓力測試</text><text x="314" y="288" class="label">量化代價</text><text x="88" y="288" class="label">部署決定</text>
<path d="M487 280H457M262 280H232" stroke="#677dc8" stroke-width="3"/>
<text x="65" y="387" class="small">每一步留下可重做的證據，最後決定是否值得上線。</text>'''),
}

def select_cover(lesson, previous=None):
    best = None
    options = candidates(lesson)
    preferred = CURATED_COVERS.get(lesson["id"])
    if preferred:
        options = [row for row in options if row[2] == preferred[0]]
        if not options:
            raise ValueError("Curated illustration is absent from lesson: " + lesson["id"])
    for score, pos, src, alt, section_id, path in options[:8]:
        if preferred:
            alt = preferred[1]
        try:
            if path.suffix.lower() == ".svg":
                text = path.read_text(encoding="utf8")
                if "svg" not in text:
                    continue
                adjusted = score + 1
                if best is None or adjusted > best[0]:
                    best = (adjusted, src, alt, section_id, path, None)
                break
            with Image.open(path) as image:
                w, h = image.size
                if min(w, h) < 160 or w / h < 0.5 or w / h > 4:
                    continue
                candidate = (score, src, alt, section_id, path, (w, h))
                if w / h < 1:
                    if best is None:
                        best = candidate
                    continue
                best = candidate
                break
        except (OSError, ValueError):
            continue
    if best is None:
        return None
    _, src, alt, section_id, path, size = best
    if size is None:
        view_box = re.search(r'viewBox=["\']([^"\']+)["\']', path.read_text(encoding="utf8"))
        width, height = (640, 400)
        if view_box:
            _, _, width, height = map(float, view_box.group(1).split())
        return {"src": src.split("?")[0], "alt": alt, "source": src, "sectionId": section_id, "kind": "lesson", "width": round(width), "height": round(height)}
    dest = OUTPUT / (lesson["id"] + ".webp")
    if not dest.exists() or path.stat().st_mtime > dest.stat().st_mtime or not previous or previous.get("source") != src:
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
            image.thumbnail((640, 420), Image.Resampling.LANCZOS)
            image.save(dest, "WEBP", quality=83, method=5)
    with Image.open(dest) as image:
        width, height = image.size
    return {"src": dest.relative_to(ROOT).as_posix(), "alt": alt, "source": src, "sectionId": section_id, "kind": "lesson", "width": width, "height": height}

def load_script_data(path):
    return json.JSONDecoder().raw_decode(path.read_text(encoding="utf8").split("=", 1)[1].lstrip())[0]


def source_covers():
    """Select an existing local illustration belonging to each original source."""
    catalog = load_script_data(ROOT / "data/catalog.js")
    production = json.loads((ROOT / "data/production.json").read_text(encoding="utf8"))
    rows = [
        *catalog.get("materials", []), *catalog.get("videos", []),
        *catalog.get("legacy_videos", []), *production.get("videos", []),
        *production.get("items", []),
    ]
    covers = {}
    for row in rows:
        if not row.get("id") or row["id"] in covers:
            continue
        selected = None
        for field in ("slides", "image_paths", "images", "frame_paths", "selected_frames", "frames", "embedded_images"):
            values = row.get(field) or []
            if not isinstance(values, list):
                continue
            for value in values:
                src = value if isinstance(value, str) else (value.get("view_path") or value.get("path") or value.get("src")) if isinstance(value, dict) else None
                if not isinstance(src, str):
                    continue
                path = local_path(src)
                if path is None or path.suffix.lower() not in {".webp", ".png", ".jpg", ".jpeg", ".svg", ".gif"}:
                    continue
                try:
                    if path.suffix.lower() == ".svg":
                        text = path.read_text(encoding="utf8")
                        view_box = re.search(r'viewBox=["\']([^"\']+)["\']', text)
                        width, height = (640, 400)
                        if view_box:
                            _, _, width, height = map(float, view_box.group(1).split())
                    else:
                        with Image.open(path) as image:
                            width, height = image.size
                except (OSError, ValueError):
                    continue
                is_frame = "frame" in field
                title = row.get("title") or row["id"]
                selected = {
                    "src":path.relative_to(ROOT).as_posix(),
                    "alt":("原始影片畫面：" if is_frame else "原始教材圖像：") + title,
                    "width":round(width),"height":round(height),
                    "kind":"source-frame" if is_frame else "source-slide",
                }
                break
            if selected:
                break
        if selected:
            covers[row["id"]] = selected
    return covers

def build():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lesson_paths = sorted((ROOT / "content/lessons").glob("*.json"))
    summaries = {item["id"]:item for item in load_script_data(ROOT / "data/lessons.js")}
    lessons = [summaries.get(path.stem, {"id":path.stem}) for path in lesson_paths]
    previous = {}
    catalog_time = 0
    if CATALOG.exists():
        previous = load_script_data(CATALOG)
        catalog_time = CATALOG.stat().st_mtime
    lesson_times = {path.stem: path.stat().st_mtime for path in lesson_paths}
    result = {}
    missing = []
    for number, lesson in enumerate(lessons):
        existing = previous.get(lesson["id"])
        picture = local_path(existing["src"]) if existing else None
        source = local_path(existing.get("source", "")) if existing else None
        preferred = CURATED_COVERS.get(lesson["id"])
        selection_matches = not preferred or (existing and existing.get("source") == preferred[0] and existing.get("alt") == preferred[1])
        if picture and selection_matches and lesson_times[lesson["id"]] <= catalog_time and (source is None or source.stat().st_mtime <= picture.stat().st_mtime):
            result[lesson["id"]] = existing
            continue
        lesson = json.loads(lesson_paths[number].read_text(encoding="utf8"))
        lessons[number] = lesson
        item = select_cover(lesson, existing)
        if item:
            result[lesson["id"]] = item
        elif lesson["id"] in DIAGRAMS:
            title, body = DIAGRAMS[lesson["id"]]
            dest = OUTPUT / (lesson["id"] + ".svg")
            dest.write_text(svg_shell(title, body), encoding="utf8")
            result[lesson["id"]] = {"src": dest.relative_to(ROOT).as_posix(), "alt": title, "source": "本篇概念圖", "sectionId": lesson["sections"][0]["id"], "kind": "diagram", "width": 720, "height": 440}
        else:
            missing.append(lesson)
        if (number + 1) % 100 == 0:
            print("gallery", number + 1, flush=True)
    related_covers = {"linear-algebra-course-guide-2022": "linear-algebra-course-guide-2021", "peihao-su-guest-report-2017-fall": "task-oriented-dialogue-2017"}
    by_id = {lesson["id"]: lesson for lesson in lessons}
    for lesson in missing:
        preferred = [related_covers.get(lesson["id"]), *(lesson.get("related") or []), *(lesson.get("prerequisites") or [])]
        related = next((item for item in preferred if isinstance(item, str) and item in result), None)
        if related is None:
            related = next((item["id"] for item in lessons if item.get("topic") == lesson.get("topic") and item["id"] in result), None)
        if related is None:
            raise ValueError("No related illustration: " + lesson["id"])
        cover = dict(result[related])
        cover["alt"] = "相關教材圖解：" + cover["alt"]
        cover["relatedLessonId"] = related
        cover["kind"] = "related"
        result[lesson["id"]] = cover
    sources = source_covers()
    catalogue = "window.LESSON_COVERS=" + json.dumps(result, ensure_ascii=False, separators=(",", ":")) + ";\n"
    catalogue += "window.SOURCE_COVERS=" + json.dumps(sources, ensure_ascii=False, separators=(",", ":")) + ";\n"
    if not CATALOG.exists() or CATALOG.read_text(encoding="utf8") != catalogue:
        CATALOG.write_text(catalogue, encoding="utf8")
    absent = [key for key, item in result.items() if not local_path(item["src"])]
    if absent or len(result) != len(lessons):
        raise ValueError("Missing covers: " + str(absent))
    total = sum(path.stat().st_size for path in OUTPUT.iterdir() if path.is_file())
    print(json.dumps({"lessons":len(lessons),"covers":len(result),"source_covers":len(sources),"kinds":dict(Counter(item["kind"] for item in result.values())),"missing":absent,"thumbnail_bytes":total,"catalog_bytes":CATALOG.stat().st_size,"related":{key:item.get("relatedLessonId") for key,item in result.items() if item["kind"]=="related"}}, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    build()
