"""Package the Code-switching LM lesson with its complete saved sources."""
from pathlib import Path, PurePosixPath
from html import escape
from urllib.parse import urlsplit, parse_qs, unquote
import datetime
import json
import posixpath
import re
import shutil
import sys
import zipfile
from PIL import Image

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / '.qa'))
from speech_portable_template import Node, DOM, page

P = '20261123-codeswitch-complete-full'
H = '20261123-remaining-channel-full'
LIDS = ['code-switching-language-model-monolingual-2020']
VIDS = ['qf0j0A0-SVM']
GROUPS = ['codeswitch']
LAB = 'assets/labs/unpaired_codeswitch_2020'
ARCHIVE = LAB + '/codeswitch-complete.zip'
READER = 'assets/readers/' + P + '-sources.html'
NBS = ['notebooks/'+lid+('-custom' if variant=='custom' else '')+'.ipynb' for lid in LIDS for variant in ('default','custom')]
NOTES = ROOT / 'sources/notes'
STAGE = ROOT / '.qa' / (P + '-offline-stage')
STAGE.mkdir(parents=True, exist_ok=True)
lessons = [json.loads((ROOT / 'sources/drafts' / (lid + '.json')).read_text(encoding='utf-8-sig')) for lid in LIDS]
cards = json.loads((NOTES / (P + '-source-cards.json')).read_text(encoding='utf-8-sig'))
video_index = json.loads((NOTES / (P + '-video-segment-index.json')).read_text(encoding='utf-8-sig'))
page_index = json.loads((NOTES / (P + '-page-index.json')).read_text(encoding='utf-8-sig'))
media_index = json.loads((NOTES / (P + '-media-index.json')).read_text(encoding='utf-8-sig'))
reflow_path = NOTES / (P + '-offline-math-reflow.json')
reflow = json.loads(reflow_path.read_text(encoding='utf-8-sig')) if reflow_path.exists() else {'rows': []}
url_to_local = {c['url']: c['local_path'] for c in cards if c.get('local_path')}
cross_refs, link_rewrites, table_preservation = [], [], []


def relative(path, filename):
    return posixpath.relpath(path, str(PurePosixPath(filename).parent))


def rewrite_href(href, filename):
    route = re.search(r'(?:^|index\.html)#/?lesson/([^?]+)(?:\?(.*))?$', href)
    if route:
        lid, query = route.groups()
        sid = parse_qs(query or '').get('section', [''])[0]
        if lid not in LIDS:
            cross_refs.append({'page': filename, 'lesson': lid})
            return None
        return relative(lid + '.html', filename) + ('#' + sid if sid else '#top')
    url = urlsplit(href)
    normalized = posixpath.normpath(posixpath.join(str(PurePosixPath(filename).parent), unquote(url.path)))
    if href.split('#')[0] == ARCHIVE or normalized == ARCHIVE:
        return relative('index.html', filename) + '#lessons'
    if url.hostname in ('www.youtube.com', 'youtube.com', 'youtu.be'):
        query = parse_qs(url.query)
        vid = url.path.strip('/') if url.hostname == 'youtu.be' else query.get('v', [''])[0]
        if vid in VIDS:
            time = query.get('t', query.get('start', ['0']))[0].removesuffix('s')
            return relative('sources/video/' + vid + '.mp4', filename) + '#t=' + time
    key = href.split('#')[0]
    if key in url_to_local:
        return relative(url_to_local[key], filename) + ('#' + url.fragment if url.fragment else '')
    return href


def enhance(text, filename, label):
    for row in reflow['rows']:
        text = text.replace(row['old'], row['new'])
    dom = DOM(text)
    tables_before = [n.plain().replace('下載講義、原片與全部計算檔', '講義入口') for n in dom.root.walk() if n.tag == 'tbody']
    for node in list(dom.root.walk()):
        if node.tag == 'a' and 'href' in node.attrs:
            old = node.attrs['href']
            new = rewrite_href(old, filename)
            if new is None:
                node.tag, node.attrs = 'span', {}
            elif new != old:
                link_rewrites.append({'page': filename, 'from': old, 'to': new})
                node.attrs['href'] = new
                if old.split('#')[0].endswith('codeswitch-complete.zip'):
                    node.attrs.pop('download', None)
                    node.children = [Node(text='講義入口', parent=node)]
        if node.tag == 'table':
            parent = node.parent
            if parent.tag == 'div' and any(k in parent.attrs.get('class', '').split() for k in ('table-scroll', 'table-wrap', 'table-wrapper')):
                wrap = parent
                wrap.attrs['class'] = 'table-scroll'
            else:
                wrap = Node('div', {'class': 'table-scroll'}, parent=parent)
                parent.children[parent.children.index(node)] = wrap
                wrap.add(node)
            wrap.attrs.update({'tabindex': '0', 'role': 'region', 'aria-label': label})
            for th in node.walk():
                if th.tag == 'th' and 'scope' not in th.attrs:
                    th.attrs['scope'] = 'col' if th.parent.parent.tag == 'thead' else 'row'
        if node.tag == 'pre':
            node.attrs.update({'tabindex': '0', 'role': 'region', 'aria-label': label + '程式碼'})
        if node.tag == 'img':
            source = urlsplit(node.attrs.get('src', ''))
            if source.path and not source.scheme:
                image_path = posixpath.normpath(posixpath.join(str(PurePosixPath(filename).parent), unquote(source.path)))
                with Image.open(ROOT / image_path) as image:
                    node.attrs.update({'width': str(image.width), 'height': str(image.height), 'decoding': 'async'})
            ancestors, parent = [], node.parent
            while parent:
                ancestors.append(parent)
                parent = parent.parent
            if not any(n.tag == 'figure' for n in ancestors):
                continue
            if node.parent.tag == 'button' and 'figure-trigger' in node.parent.attrs.get('class', '').split():
                trigger = node.parent
            elif node.parent.tag == 'a' and len([n for n in node.parent.children if n.tag]) == 1:
                trigger = node.parent
                trigger.tag, trigger.attrs = 'button', {}
            else:
                parent = node.parent
                trigger = Node('button', parent=parent)
                parent.children[parent.children.index(node)] = trigger
                trigger.add(node)
            trigger.attrs.update({'type': 'button', 'class': 'figure-trigger', 'aria-label': '放大：' + node.attrs.get('alt', '圖片')})
    tables_after = [n.plain() for n in dom.root.walk() if n.tag == 'tbody']
    assert tables_before == tables_after, (filename, label, 'table cells changed')
    table_preservation.append({'file': filename, 'section': label, 'tbody_count': len(tables_before), 'text_preserved': True, 'authorized_label_rewrite': '下載講義、原片與全部計算檔 → 講義入口'})
    return dom.root.render()


def quiz_html(questions):
    out = '<section id="exercises"><h2>練習題</h2>'
    for i, q in enumerate(questions):
        assert len(q['options']) == len(q['option_explanations']) == 4
        out += '<article class="exercise" id="' + escape(q['id']) + '" data-question="' + str(i) + '"><h3>' + str(i + 1) + '. ' + escape(q['question']) + '</h3><div class="quiz-options">'
        for j, option in enumerate(q['options']):
            out += '<button type="button" class="quiz-option" aria-pressed="false" data-option="' + str(j) + '">' + chr(65 + j) + '. ' + escape(option) + '</button>'
        out += '</div><p class="quiz-feedback" aria-live="polite" hidden></p><details><summary>查看四個選項的說明</summary>'
        out += ''.join('<p><strong>' + chr(65 + j) + '.</strong> ' + escape(reason) + '</p>' for j, reason in enumerate(q['option_explanations']))
        out += '</details><p><a href="#' + escape(q['section_id']) + '">回到相關講解</a></p></article>'
    return out + '</section><script id="exercise-data" type="application/json">' + json.dumps(questions, ensure_ascii=False).replace('</', '<\\/') + '</script>'


htmls = {}
for group, lesson in zip(GROUPS, lessons):
    name = lesson['id'] + '.html'
    links = '<div class="course-links"><a href="#exercises">' + str(len(lesson['exercises'])) + f' 題練習</a><a href="notebooks/{lesson["id"]}.ipynb">預設 Notebook</a><a href="notebooks/{lesson["id"]}-custom.ipynb">改參數 Notebook</a><a href="#source-index">來源</a><a href="README.md">執行方式</a></div>'
    top = '<p><a href="index.html">目錄</a></p><h1 id="top">' + escape(lesson['title']) + '</h1><p>' + escape(lesson['summary']) + '</p>' + links
    toc = '<nav aria-label="本篇目錄"><details><summary>目錄</summary><ol>' + ''.join('<li><a href="#' + escape(s['id']) + '">' + escape(s['title']) + '</a></li>' for s in lesson['sections']) + '</ol></details></nav>'
    body = ''.join('<section id="' + escape(s['id']) + '"><h2>' + escape(s['title']) + '</h2>' + enhance(s['html'], name, s['title']) + '</section>' for s in lesson['sections'])
    htmls[name] = page(lesson['title'], top + toc + body + quiz_html(lesson['exercises']))

index = '<h1 id="top">' + escape(lessons[0]['title']) + '</h1><p>' + escape(lessons[0]['summary']) + '</p><div class="lesson-list" id="lessons">'
for group, lesson in zip(GROUPS, lessons):
    index += '<article><h2><a href="' + lesson['id'] + '.html">閱讀講義</a></h2><div class="course-links"><a href="' + lesson['id'] + '.html#exercises">' + str(len(lesson['exercises'])) + f' 題練習</a><a href="notebooks/{lesson["id"]}.ipynb">預設 Notebook</a><a href="notebooks/{lesson["id"]}-custom.ipynb">改參數 Notebook</a></div></article>'
index += '</div><h2>原始資料</h2><p><a href="' + READER + '">兩版共10頁原論文與完整影片畫面</a>　<a href="README.md">Notebook 執行方式</a>　<a href="sources/notes/' + P + '-video-segment-index.json">完整時間索引</a></p><div class="media-list">'
for vid in VIDS:
    card = next(c for c in cards if c.get('video_id') == vid)
    index += '<details><summary>' + '完整原片（12:05）' + '</summary><video controls preload="none" poster="assets/frames/' + vid + '/frame-000040.webp" src="sources/video/' + vid + '.mp4"></video><p><a href="sources/video/' + vid + '.mp4">完整原片與音訊</a>　<a href="' + card['url'] + '">YouTube 入口</a></p></details>'
index += '</div>'
htmls['index.html'] = page('只用單語資料，讓語言模型接好中英混語', index)
route_js = '<script>(()=>{const m=location.hash.match(/^#\\/?lesson\\/([^?]+)(?:\\?(.*))?$/);if(!m)return;const ids=' + json.dumps(LIDS) + ';if(!ids.includes(m[1]))return;const s=new URLSearchParams(m[2]||"").get("section");location.replace(m[1]+".html"+(s?"#"+encodeURIComponent(s):"#top"));})();</script>'
htmls['index.html'] = htmls['index.html'].replace('</body>', route_js + '</body>')

reader = DOM((ROOT / READER).read_text(encoding='utf-8-sig'))
main = next(n for n in reader.root.walk() if n.tag == 'main')
reader_body = '<p><a href="../../index.html">目錄</a></p>' + ''.join(n.render() for n in main.children)
htmls[READER] = page('只用單語資料，讓語言模型接好中英混語：原稿、原片與原典', enhance(reader_body, READER, '只用單語資料，讓語言模型接好中英混語來源'), '../../')
reader_styles = ''.join(n.plain() for n in reader.root.walk() if n.tag == 'style')
reader_script = next(n.plain() for n in reader.root.walk() if n.tag == 'script' and 'const filter=' in n.plain())
reader_extra_js = 'const filter=' + reader_script.split('const filter=', 1)[1]
htmls[READER] = htmls[READER].replace('</head>', '<style>' + reader_styles + '</style></head>').replace('</body>', '<script>' + reader_extra_js + '</script></body>')

README = (ROOT / '.qa/codeswitch-offline-README.md').read_text(encoding='utf-8')

required = set(NBS + [READER])
required.update(json.loads((NOTES/(P+'-prepared-inputs.json')).read_text(encoding='utf-8'))['files'])
required.update('sources/drafts/' + lid + '.json' for lid in LIDS)
required.update(p.relative_to(ROOT).as_posix() for p in NOTES.glob(P + '*.json'))
required.update('sources/video/' + vid + '.mp4' for vid in VIDS)
required.update('sources/frames/' + vid + '.json' for vid in VIDS)
required.update('sources/notes/' + H + '-' + vid + suffix for vid in VIDS for suffix in ('-stt.json', '-frames.json'))
for folder in [LAB, 'assets/vendor/katex', '.qa/notebook-output-native'] + ['assets/frames/' + vid for vid in VIDS]:
    for path in (ROOT / folder).rglob('*'):
        if path.is_file() and path.suffix.lower() != '.zip' and '__pycache__' not in path.parts:
            required.add(path.relative_to(ROOT).as_posix())
for path in (ROOT / '.qa').glob('speech*.py'):
    required.add(path.relative_to(ROOT).as_posix())
for vid in VIDS:
    for path in (ROOT / '.qa/contact-sheets').glob(vid + '*.jpg'):
        required.add(path.relative_to(ROOT).as_posix())
for name in ('package_codeswitch.py','review_codeswitch.py','execute_codeswitch_notebooks.py','assemble_codeswitch_complete.py','prepare_codeswitch.py','review_codeswitch_layout.py','.qa/codeswitch-offline-README.md','reader-template/style.css','reader-template/viewer-and-script.html'):
    required.add(name)



def collect(value):
    if isinstance(value, dict):
        for child in value.values():
            collect(child)
    elif isinstance(value, list):
        for child in value:
            collect(child)
    elif isinstance(value, str) and '\n' not in value and re.match(r'^(assets|sources|notebooks|\.qa)/', value):
        path = value.split('#')[0].split('?')[0]
        if Path(path).suffix.lower() in {'.json','.py','.lua','.md','.html','.ipynb','.png','.webp','.jpg','.jpeg','.pdf','.mp4','.m4a','.wav','.mp3','.flac','.yaml','.yml','.css','.js','.woff','.woff2','.ttf','.txt','.pptx'} and path != ARCHIVE:
            required.add(path)


collect(cards)
collect(page_index)
collect(video_index)
for filename, html in htmls.items():
    dom = DOM(html)
    for node in dom.root.walk():
        for attr in ('href', 'src', 'poster'):
            value = node.attrs.get(attr, '')
            if not value or value.startswith('#') or re.match(r'^[a-z]+:', value):
                continue
            path = urlsplit(value).path
            path = posixpath.normpath(posixpath.join(str(PurePosixPath(filename).parent), unquote(path)))
            if path not in htmls and path not in ('README.md', 'requirements.txt'):
                required.add(path)
scanned = set()
while True:
    pending = [rel for rel in required - scanned if rel.endswith('.json')]
    if not pending:
        break
    for rel in pending:
        scanned.add(rel)
        path = ROOT / rel
        if path.is_file():
            collect(json.loads(path.read_text(encoding='utf-8-sig')))
required.discard(ARCHIVE)
required.difference_update(htmls)
for rel in sorted(required):
    if (ROOT/rel).is_file():
        continue
    for source_root in [Path('D:/course-materials/learn_cs/李弘毅class'),Path('C:/Users/hpisj/AppData/Local/Temp/hylee-unpaired-codeswitch-media')]:
        if (source_root/rel).is_file():
            (ROOT/rel).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source_root/rel,ROOT/rel)
            break
numeric_proof = ROOT / 'sources/notes/20261123-unpaired-codeswitch-full-codeswitch-independent-numerics-review.json'
assert numeric_proof.is_file() and json.loads(numeric_proof.read_text(encoding='utf-8'))['status'] == 'PASS'
pending_review_paths = []
missing = sorted(rel for rel in required if not (ROOT / rel).is_file())
if missing:
    print(json.dumps({'status': 'MISSING_INPUTS', 'paths': missing}, ensure_ascii=False), flush=True)
    raise FileNotFoundError('Missing package inputs; exact paths printed above')

manifest_rel = 'sources/notes/' + P + '-package-inputs.json'
manifest = {'status': 'complete', 'files': sorted(required), 'source_media': ['sources/video/' + vid + '.mp4' for vid in VIDS], 'notebooks': NBS}
(ROOT / manifest_rel).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
required.add(manifest_rel)
files = {}
print('Copying package inputs', len(required), flush=True)
for rel in sorted(required):
    target = STAGE / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / rel, target)
    files[rel] = target
for filename, html in htmls.items():
    path = STAGE / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding='utf-8')
    files[filename] = path
for filename, value in [('README.md', README), ('requirements.txt', 'numpy\nmatplotlib\njupyter\nnbformat\nnbclient\nipykernel\n')]:
    path = STAGE / filename
    path.write_text(value, encoding='utf-8')
    files[filename] = path

notebook_reports = []
for rel in NBS:
    nb = json.loads((STAGE / rel).read_text(encoding='utf-8'))
    cells = [cell for cell in nb['cells'] if cell['cell_type'] == 'code']
    outputs = [output for cell in cells for output in cell.get('outputs', [])]
    assert all(cell.get('execution_count') is not None for cell in cells), rel
    assert not any(output.get('output_type') == 'error' for output in outputs), rel
    for cell in nb['cells']:
        if cell['cell_type'] != 'markdown':
            continue
        source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        def link(match):
            label, href = match.groups()
            new = rewrite_href(href, rel)
            return label if new is None else '[' + label + '](' + new + ')'
        cell['source'] = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', link, source).splitlines(keepends=True)
    (STAGE / rel).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
    notebook_reports.append({'path': rel, 'code_cells': len(cells), 'png_outputs': sum('image/png' in output.get('data', {}) for output in outputs), 'outputs_preserved': True})

parsed = {name: DOM(value) for name, value in htmls.items()}
anchors = {name: {node.attrs['id'] for node in dom.root.walk() if 'id' in node.attrs} for name, dom in parsed.items()}
bad_targets, bad_anchors, checked_targets = [], [], 0
for filename, dom in parsed.items():
    for node in dom.root.walk():
        for attr in ('href', 'src', 'poster'):
            href = node.attrs.get(attr, '')
            if not href or re.match(r'^[a-z]+:', href):
                continue
            checked_targets += 1
            value = urlsplit(href)
            target = posixpath.normpath(posixpath.join(str(PurePosixPath(filename).parent), unquote(value.path))) if value.path else filename
            if target not in files:
                bad_targets.append({'page': filename, 'target': href})
            elif target in anchors and value.fragment and unquote(value.fragment) not in anchors[target]:
                bad_anchors.append({'page': filename, 'target': href})
assert not bad_targets and not bad_anchors, (bad_targets, bad_anchors)
report = {'status': 'packaged', 'prefix': P, 'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'lessons': [{'id': lesson['id'], 'sections': len(lesson['sections']), 'questions': len(lesson['exercises'])} for lesson in lessons], 'source_cards': len(cards), 'pdf_pages': len(page_index), 'source_frames': sum(len(rows) for rows in media_index['frames'].values()), 'notebooks': notebook_reports, 'local_html_targets': checked_targets, 'missing': bad_targets, 'bad_anchors': bad_anchors, 'table_preservation': table_preservation, 'link_rewrites': link_rewrites, 'cross_course_names_preserved': cross_refs, 'archive': ARCHIVE, 'offline_stage': str(STAGE)}
if reflow_path.exists():
    report['equivalent_formula_reflow'] = 'sources/notes/' + P + '-offline-math-reflow.json'
report['zip'] = ARCHIVE
report['pending_independent_reviews'] = pending_review_paths
report['image_dimensions'] = 'Original file dimensions supplied on every local figure image to reserve its aspect ratio during loading.'
review_suffixes = ['offline-ui-review', 'offline-notebooks-review', 'offline-visual-review']
review_records = {suffix: NOTES / (P + '-' + suffix + '.json') for suffix in review_suffixes}
if all(path.is_file() and json.loads(path.read_text(encoding='utf-8'))['status'] == 'PASS' for path in review_records.values()):
    report['status'] = 'PASS'
    report['acceptance_reports'] = {suffix: path.relative_to(ROOT).as_posix() for suffix, path in review_records.items()}
report_rel = 'sources/notes/' + P + '-offline-package.json'
files[report_rel] = STAGE / report_rel
report.update(file_count=len(files), files=sorted(files))
files[report_rel].write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
destination = ROOT / ARCHIVE
print('Writing ZIP', len(files), flush=True)
with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
    for rel, path in sorted(files.items()):
        archive.write(path, rel, compress_type=zipfile.ZIP_STORED if path.suffix.lower() in ('.mp4', '.png', '.jpg', '.jpeg', '.webp', '.pdf') else zipfile.ZIP_DEFLATED)
report['bytes'] = destination.stat().st_size
(ROOT / report_rel).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({k: v for k, v in report.items() if k not in ('files', 'link_rewrites', 'table_preservation', 'cross_course_names_preserved')}, ensure_ascii=False), flush=True)

