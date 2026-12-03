from __future__ import annotations
import argparse
import json
import re
from datetime import datetime, timezone
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree
from PIL import Image
from build_progress import build_progress

ROOT = Path(__file__).resolve().parents[1]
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

def video_id(url):
    match = re.search(r'(?:youtu\.be/|[?&]v=|youtube\.com/(?:embed|shorts)/)([A-Za-z0-9_-]{11})', url or '')
    return match.group(1) if match else None

def build(strict=False):
    data_dir = ROOT / 'data'
    data_dir.mkdir(exist_ok=True)
    lessons = []
    warnings = []
    seen = set()
    image_sizes = {}
    lesson_paths = sorted((ROOT / 'content' / 'lessons').glob('*.json'))
    print(f'Validating {len(lesson_paths)} lessons and their image files...', flush=True)
    for number, path in enumerate(lesson_paths, 1):
        lesson = json.loads(path.read_text(encoding='utf-8-sig'))
        identifier = lesson.get('id', '')
        if not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', identifier):
            raise ValueError(f'{path.name}: id must be ASCII kebab-case')
        if identifier in seen:
            raise ValueError(f'Duplicate lesson id: {identifier}')
        seen.add(identifier)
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
        image_paths = list(dict.fromkeys(parser.images))
        for image in image_paths:
            if image.startswith(('http:', 'https:', 'data:')):
                warnings.append(f'{identifier}: external or inline bitmap image: {image[:160]}')
            elif not (ROOT / image.split('#')[0].split('?')[0]).is_file():
                warnings.append(f'{identifier}: image not found: {image}')
        reserve_image_space(lesson['sections'], parser.image_tags, image_sizes)
        if lesson['status'] == 'ready' and not lesson.get('sources'):
            warnings.append(f'{identifier}: ready lesson has no sources')
        if lesson['status'] == 'ready' and not any(section.get('html', '').strip() for section in lesson['sections']):
            raise ValueError(f'{path.name}: ready lesson has no article')
        lesson['searchText'] = unescape(' '.join([
            lesson.get('title', ''), lesson.get('summary', ''), lesson.get('topic', ''),
            ' '.join(lesson.get('keywords', [])),
            ' '.join(source.get('title', '') for source in lesson.get('sources', [])),
            ' '.join(section.get('title', '') for section in lesson['sections']),
            ' '.join(parser.words),
        ]))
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
        'production': production['summary'],
        'course_outline': production['item_summary'],
        'warnings': warnings,
    }
    # Keep navigation lightweight; classic scripts also work when index.html is opened with file://.
    pages_dir = data_dir / 'lesson-pages'
    pages_dir.mkdir(exist_ok=True)
    metadata = []
    search_index = {}
    for lesson in lessons:
        identifier = lesson['id']
        metadata.append({key: value for key, value in lesson.items()
                         if key not in {'sections', 'exercises', 'sources', 'searchText'}})
        search_index[identifier] = lesson['searchText']
        page = {key: lesson.get(key, []) for key in ('sections', 'exercises', 'sources')}
        write_js(pages_dir / f'{identifier}.js',
                 f'LESSON_PAGES[{json.dumps(identifier)}]', page)
    write_js(data_dir / 'lessons.js', 'LESSONS', metadata)
    write_js(data_dir / 'lesson-search.js', 'LESSON_SEARCH', search_index)
    report['lesson_index_bytes'] = (data_dir / 'lessons.js').stat().st_size
    report['lesson_search_bytes'] = (data_dir / 'lesson-search.js').stat().st_size
    write_js(data_dir / 'catalog.js', 'CATALOG', catalog)
    write_js(data_dir / 'production.js', 'PRODUCTION', production)
    (data_dir / 'production.json').write_text(json.dumps(production, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (data_dir / 'build-report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if strict and warnings:
        raise SystemExit(1)

if __name__ == '__main__':
    args = argparse.ArgumentParser(description='建置可直接開啟的靜態學習講義。')
    args.add_argument('--strict', action='store_true', help='資料或連結缺漏時回傳失敗')
    build(args.parse_args().strict)
