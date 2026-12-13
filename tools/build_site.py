from __future__ import annotations
import argparse
import base64
import gzip
import unicodedata
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree
from PIL import Image
from build_progress import build_progress
from build_gallery import build as build_gallery
from build_study_units import build_study_units, normalize_level, learning_objectives

ROOT = (Path(__file__).resolve().parents[1] / 'course')
TOPICS = ['基礎與訓練', '推論與架構', '模型訓練與調整', 'Agent與評估', '影像生成', '語音與語言', '深入專題', '數學']

class ArticleParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.words = []
        self.images = []
        self.image_tags = {}
        self.unsafe = []
    def handle_data(self, data):
        self.words.append(data)
    def handle_starttag(self, tag, attrs):
        props = dict(attrs)
        if tag in {'script', 'style', 'iframe', 'object', 'embed'}:
            self.unsafe.append(tag)
        if any(key.lower().startswith('on') for key, _ in attrs):
            self.unsafe.append('event attribute')
        if tag == 'img' and props.get('src'):
            self.images.append(props['src'])
            self.image_tags[self.get_starttag_text()] = props

def image_directory_files(parent):
    try:
        with os.scandir(parent) as entries:
            return {os.path.normcase(entry.name) for entry in entries if entry.is_file()}
    except (FileNotFoundError, NotADirectoryError):
        return set()


def local_image_exists(path, directories):
    """Read each image directory once instead of stat-ing every lecture figure."""
    parent = path.parent
    if parent not in directories:
        directories[parent] = image_directory_files(parent)
    return os.path.normcase(path.name) in directories[parent]

def reserve_image_space(sections, image_tags, sizes):
    replacements = {}
    for markup, props in image_tags.items():
        if props.get('width') and props.get('height'):
            continue
        source = props['src'].split('#')[0].split('?')[0]
        path = ROOT / source
        if not path.is_file():
            continue
        if source not in sizes:
            if path.suffix.lower() == '.svg':
                attrs = ElementTree.parse(path).getroot().attrib
                dimensions = []
                for name in ('width', 'height'):
                    match = re.fullmatch(r'([0-9.]+)(pt|px)?', attrs[name])
                    value = float(match.group(1))
                    dimensions.append(round(value * (4 / 3 if match.group(2) == 'pt' else 1)))
                sizes[source] = tuple(dimensions)
            else:
                with Image.open(path) as image:
                    sizes[source] = image.size
        width, height = sizes[source]
        ending = '/>' if markup.endswith('/>') else '>'
        additions = ''.join(f' {name}="{value}"' for name, value in [('width', width), ('height', height)] if not props.get(name))
        replacements[markup] = markup[:-len(ending)] + additions + ending
    for section in sections:
        section['html'] = re.sub(r'<img\b[^>]*>', lambda match: replacements.get(match.group(0), match.group(0)), section.get('html', ''), flags=re.IGNORECASE)

def write_js(path, name, payload):
    text = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
    text = text.replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')
    path.write_text(f'window.{name} = {text};\n', encoding='utf-8')

def normalize_search(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text).lower()).strip()


def search_tokens(text):
    """Literal English words plus Han unigrams/bigrams, with no network tokenizer."""
    result = set(re.findall(r'[a-z0-9_]+|[α-ω∇∂∑∏∫∞]', text))
    for run in re.findall(r'[\u3400-\u9fff]+', text):
        result.update(run)
        result.update(run[index:index + 2] for index in range(len(run) - 1))
    return result


def base36(value):
    alphabet = '0123456789abcdefghijklmnopqrstuvwxyz'
    if not value:
        return '0'
    digits = []
    while value:
        value, digit = divmod(value, 36)
        digits.append(alphabet[digit])
    return ''.join(reversed(digits))


def encode_postings(values):
    previous = 0
    parts = []
    for value in values:
        parts.append(base36(value - previous))
        previous = value
    return '.'.join(parts)


def prune_generated_js(directory, expected):
    # These directories contain only generated JavaScript, never authored files.
    for path in directory.glob('*.js'):
        if path.name not in expected:
            path.unlink()


def packed_js(path, name, payload):
    raw = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    packed = base64.b64encode(gzip.compress(raw, compresslevel=6, mtime=0)).decode('ascii')
    write_js(path, name, packed)
    return len(raw), path.stat().st_size


def plain_text(markup):
    parser = ArticleParser()
    parser.feed(markup)
    return re.sub(r'\s+', ' ', unescape(' '.join(parser.words))).strip()


def term_shard(term):
    first = term[0]
    if 'a' <= first <= 'z' or first == '_':
        return 'latin-' + first
    if '0' <= first <= '9':
        return 'number-' + term[:2]
    return 'unicode-' + format(ord(first) // 256, 'x')


def build_search_manifest(data_dir, lesson_ids, documents, encoded_terms):
    """Load chapter metadata first; fetch only the lexical ranges a query uses."""
    directory = data_dir / 'search-terms'
    directory.mkdir(exist_ok=True)
    groups = {}
    for term, postings in sorted(encoded_terms.items()):
        groups.setdefault(term_shard(term), {})[term] = postings
    term_bytes = raw_term_bytes = 0
    for name, terms in groups.items():
        raw_size, size = packed_js(directory / f'{name}.js',
            f'LECTURE_SEARCH_TERMS[{json.dumps(name)}]', terms)
        raw_term_bytes += raw_size
        term_bytes += size
    prune_generated_js(directory, {f'{name}.js' for name in groups})
    index = {'version': 2, 'lessons': lesson_ids, 'documents': documents,
             'shards': sorted(groups), 'termCount': len(encoded_terms), 'textGroupSize': 8}
    raw_size, index_bytes = packed_js(data_dir / 'search-index.js', 'LECTURE_SEARCH_INDEX', index)
    print(f'Section search: {len(documents)} documents, {len(encoded_terms)} terms, '
          f'{index_bytes:,} entry bytes; {len(groups)} lexical shards ({term_bytes:,} bytes).', flush=True)
    return {'search_documents': len(documents), 'search_terms': len(encoded_terms),
            'search_index_bytes': index_bytes, 'search_index_uncompressed_bytes': raw_size,
            'search_term_shards': len(groups), 'search_terms_bytes': term_bytes,
            'search_terms_uncompressed_bytes': raw_term_bytes,
            'search_index_total_bytes': index_bytes + term_bytes}


def build_search_index(data_dir, lessons):
    """Section postings select candidates; only their lesson text is decoded for snippets."""
    text_dir = data_dir / 'search-text'
    text_dir.mkdir(exist_ok=True)
    postings = {}
    documents = []
    text_bytes = 0
    raw_text_bytes = 0
    text_group = {}
    for lesson_index, lesson in enumerate(lessons):
        identifier = lesson['id']
        texts = {}
        header = normalize_search(' '.join([lesson['title'], *lesson.get('keywords', [])]))
        rows = []
        for section in lesson['sections']:
            markup = section.get('html', '')
            flags = 1
            if re.search(r'\\\(|\\\[|\$\$|class=[\"\'][^\"\']*(?:math|katex)', markup):
                flags |= 2
            if re.search(r'<(?:pre|code)\b', markup, re.I):
                flags |= 4
            rows.append((section['id'], section['title'], plain_text(markup), flags))
        rows.append(('', lesson['title'], lesson.get('summary', ''), 1))
        if lesson.get('sources'):
            rows.append(('__sources__', '來源與閱讀範圍', ' '.join(
                ' '.join(str(source.get(key, '')) for key in ['title', 'year', 'url', 'read'])
                for source in lesson['sources']), 8))
        for section_id, title, text, flags in rows:
            texts[section_id] = text
            document_id = len(documents)
            documents.append([lesson_index, section_id, title, flags, len(text)])
            searchable = normalize_search(title + ' ' + text)
            if not section_id:
                searchable += ' ' + header
            for token in search_tokens(searchable):
                postings.setdefault(token, []).append(document_id)
        text_group[identifier] = texts
        if len(text_group) == 8 or lesson_index + 1 == len(lessons):
            group_name = f'pack-{lesson_index // 8:03}'
            raw_size, compressed_size = packed_js(text_dir / f'{group_name}.js',
                f'LECTURE_SEARCH_TEXT[{json.dumps(group_name)}]', text_group)
            text_bytes += compressed_size
            raw_text_bytes += raw_size
            text_group = {}
        if (lesson_index + 1) % 100 == 0:
            print(f'Indexed {lesson_index + 1}/{len(lessons)} lessons...', flush=True)
    report = build_search_manifest(data_dir, [lesson['id'] for lesson in lessons], documents,
        {term: encode_postings(ids) for term, ids in postings.items()})
    prune_generated_js(text_dir, {f'pack-{i:03}.js' for i in range((len(lessons) + 7) // 8)})
    report.update(search_text_bytes=text_bytes, search_text_uncompressed_bytes=raw_text_bytes,
                  search_text_files=(len(lessons) + 7) // 8)
    return report


def video_id(url):
    match = re.search(r'(?:youtu\.be/|[?&]v=|youtube\.com/(?:embed|shorts)/)([A-Za-z0-9_-]{11})', url or '')
    return match.group(1) if match else None


def prepare_lesson(path):
    lesson = json.loads(path.read_text(encoding='utf-8-sig'))
    if not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', lesson.get('id', '')):
        raise ValueError(f'{path.name}: id must be ASCII kebab-case')
    if not lesson.get('title') or not isinstance(lesson.get('sections'), list):
        raise ValueError(f'{path.name}: title and sections are required')
    if lesson.get('status') not in {'ready', 'draft'}:
        raise ValueError(f'{path.name}: status must be ready or draft')
    parser = ArticleParser()
    for section in lesson['sections']:
        if not section.get('id') or not section.get('title'):
            raise ValueError(f'{path.name}: section id and title are required')
        parser.feed(section.get('html', ''))
    if parser.unsafe:
        raise ValueError(f'{path.name}: embedded active content is not allowed: {parser.unsafe}')
    return path, lesson, parser


def build(strict=False):
    data_dir = ROOT / 'data'
    data_dir.mkdir(exist_ok=True)
    lessons = []
    warnings = []
    seen = set()
    image_sizes = {}
    lesson_paths = sorted((ROOT / 'content' / 'lessons').glob('*.json'))
    print(f'Validating {len(lesson_paths)} lessons and their image files...', flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        prepared = list(pool.map(prepare_lesson, lesson_paths))
    parents = {(ROOT / image.split('#')[0].split('?')[0]).parent
               for _, _, parser in prepared for image in parser.images
               if not image.startswith(('http:', 'https:', 'data:'))}
    with ThreadPoolExecutor(max_workers=8) as pool:
        image_directories = dict(pool.map(lambda parent: (parent, image_directory_files(parent)), parents))
    print(f'Read {len(prepared)} lessons and {len(parents)} image directories.', flush=True)
    for number, (path, lesson, parser) in enumerate(prepared, 1):
        identifier = lesson.get('id', '')
        if identifier in seen:
            raise ValueError(f'Duplicate lesson id: {identifier}')
        seen.add(identifier)
        image_paths = list(dict.fromkeys(parser.images))
        for image in image_paths:
            if image.startswith(('http:', 'https:', 'data:')):
                warnings.append(f'{identifier}: external or inline bitmap image: {image[:160]}')
            elif not local_image_exists(ROOT / image.split('#')[0].split('?')[0], image_directories):
                warnings.append(f'{identifier}: image not found: {image}')
        reserve_image_space(lesson['sections'], parser.image_tags, image_sizes)
        if lesson['status'] == 'ready' and not lesson.get('sources'):
            warnings.append(f'{identifier}: ready lesson has no sources')
        if lesson['status'] == 'ready' and not any(section.get('html', '').strip() for section in lesson['sections']):
            raise ValueError(f'{path.name}: ready lesson has no article')
        lesson['level'] = normalize_level(lesson)
        lesson['learning_objectives'] = learning_objectives(lesson)
        lesson['units'] = build_study_units(lesson)
        if not lesson.get('minutes'):
            lesson['minutes'] = sum(unit['minutes'] for unit in lesson['units'])
        lesson['imageCount'] = len(image_paths)
        lessons.append(lesson)
        if number % 25 == 0 or number == len(lesson_paths):
            print(f'Validated {number}/{len(lesson_paths)}: {identifier}', flush=True)
    topic_order = {topic: index for index, topic in enumerate(TOPICS)}
    lessons.sort(key=lambda item: (item.get('order', 10000), topic_order.get(item.get('topic'), 99), item['id']))
    by_id = {lesson['id']: lesson for lesson in lessons}
    for lesson in lessons:
        for related in lesson.get('prerequisites', []) + lesson.get('related', []):
            if related not in by_id:
                warnings.append(f"{lesson['id']}: related lesson not yet available: {related}")
    catalog_path = ROOT / 'sources' / 'catalog.json'
    catalog = json.loads(catalog_path.read_text(encoding='utf-8-sig')) if catalog_path.exists() else {
        'courses': [], 'videos': [], 'materials': [], 'playlists': [],
        'scope': {'description': '來源清單整理中'}
    }
    for key in ['courses', 'videos', 'materials', 'playlists']:
        catalog.setdefault(key, [])
    lesson_by_video = {}
    lesson_by_url = {}
    lesson_by_material_id = {}
    material_ids = {material['id'] for material in catalog['materials']}
    for lesson in lessons:
        for source in lesson.get('sources', []):
            url = source.get('url', '')
            identifier = video_id(url)
            if identifier:
                lesson_by_video.setdefault(identifier, []).append(lesson['id'])
            if source.get('id') in material_ids:
                lesson_by_material_id.setdefault(source['id'], []).append(lesson['id'])
            elif url:
                lesson_by_url.setdefault(url, []).append(lesson['id'])
    for video in catalog['videos']:
        identifier = video.get('video_id') or video_id(video.get('url', ''))
        video['lesson_ids'] = list(dict.fromkeys(lesson_by_video.get(identifier, [])))
    for material in catalog['materials']:
        material['lesson_ids'] = list(dict.fromkeys(
            lesson_by_material_id.get(material['id'], []) +
            lesson_by_url.get(material.get('url', ''), [])))
    print('Building course progress and output files...', flush=True)
    production = build_progress(ROOT, catalog, lessons)
    warnings.extend(production['warnings'])
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    report = {
        'built_at': now,
        'lessons': len(lessons),
        'ready': sum(lesson['status'] == 'ready' for lesson in lessons),
        'draft': sum(lesson['status'] == 'draft' for lesson in lessons),
        'courses': len(catalog['courses']),
        'indexed_videos': len(catalog['videos']),
        'indexed_legacy_videos': len(catalog.get('legacy_videos', [])),
        'materials': len(catalog['materials']),
        'images_in_lessons': sum(lesson['imageCount'] for lesson in lessons),
        'study_units': sum(len(lesson['units']) for lesson in lessons),
        'exercises': sum(len(lesson.get('exercises', [])) for lesson in lessons),
        'production': production['summary'],
        'course_outline': production['item_summary'],
        'warnings': warnings,
    }
    # Keep navigation lightweight; classic scripts also work when index.html is opened with file://.
    pages_dir = data_dir / 'lesson-pages'
    pages_dir.mkdir(exist_ok=True)
    metadata = []
    page_outputs = []
    navigation_fields = {'id', 'title', 'topic', 'summary', 'level', 'minutes', 'prerequisites',
                         'routes', 'status', 'related', 'updated', 'keywords', 'order',
                         'subtitle', 'imageCount', 'origin'}
    for lesson in lessons:
        identifier = lesson['id']
        item = {key: value for key, value in lesson.items() if key in navigation_fields}
        item['unitCount'] = len(lesson['units'])
        item['exerciseCount'] = len(lesson.get('exercises', []))
        first = lesson['units'][0] if lesson['units'] else None
        item['firstUnit'] = ({key: first[key] for key in ['id', 'title', 'minutes']}
                            | {'sectionIds': first['sectionIds'][:1]} if first else None)
        metadata.append(item)
        page = {key: value for key, value in lesson.items() if key not in navigation_fields}
        page['learning_objectives'] = lesson['learning_objectives']
        page_outputs.append((pages_dir / f'{identifier}.js',
                             f'LESSON_PAGES[{json.dumps(identifier)}]', page))
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda output: write_js(*output), page_outputs))
    prune_generated_js(pages_dir, {output[0].name for output in page_outputs})
    print(f'Wrote {len(page_outputs)} complete lesson pages.', flush=True)
    write_js(data_dir / 'lessons.js', 'LESSONS', metadata)
    search_report = build_search_index(data_dir, lessons)
    report.update(search_report)
    report['lesson_index_bytes'] = (data_dir / 'lessons.js').stat().st_size
    report['lesson_search_bytes'] = search_report['search_index_bytes']
    summary = {
        'courses': [{key: value for key, value in course.items()
                     if key in {'id', 'title', 'year', 'term', 'family', 'url'}}
                    for course in catalog['courses']],
        'counts': {'videos': len(catalog['videos']), 'materials': len(catalog['materials']),
                   'legacy_videos': len(catalog.get('legacy_videos', [])),
                   'playlists': len(catalog['playlists'])},
        'scope': catalog.get('scope', {}),
        'production_summary': production['summary'],
        'item_summary': production['item_summary'],
    }
    write_js(data_dir / 'catalog-summary.js', 'CATALOG_SUMMARY', summary)
    report['catalog_summary_bytes'] = (data_dir / 'catalog-summary.js').stat().st_size
    write_js(data_dir / 'catalog.js', 'CATALOG', catalog)
    write_js(data_dir / 'production.js', 'PRODUCTION', production)
    (data_dir / 'production.json').write_text(json.dumps(production, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (data_dir / 'build-report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    build_gallery()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if strict and warnings:
        raise SystemExit(1)

if __name__ == '__main__':
    args = argparse.ArgumentParser(description='建置可直接開啟的靜態學習講義。')
    args.add_argument('--strict', action='store_true', help='資料或連結缺漏時回傳失敗')
    build(args.parse_args().strict)
