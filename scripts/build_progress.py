from __future__ import annotations

import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

KINDS = {'lecture', 'assignment', 'tutorial', 'supplement', 'course-information', 'live', 'legacy-video'}
STATUSES = {'complete', 'partial', 'in_progress', 'pending', 'blocked'}


class ImageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = set()

    def handle_starttag(self, tag, attrs):
        if tag == 'img':
            src = dict(attrs).get('src')
            if src:
                self.paths.add(src.split('?')[0].split('#')[0])


def ordered(values):
    return list(dict.fromkeys(value for value in values if value))


def load_json(path, fallback):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else fallback


def local_file(root, value):
    if not isinstance(value, str) or not value or re.match(r'^[a-z]+:', value, re.I):
        return False
    try:
        path = (root / value).resolve()
        path.relative_to(root.resolve())
        return path.is_file()
    except (ValueError, OSError):
        return False


def local_files(root):
    """Reuse directory metadata during one build while resolving link targets."""
    root_path = Path(root).resolve()
    directories = {}
    checked = {}

    def check(value):
        if not isinstance(value, str) or not value or re.match(r'^[a-z]+:', value, re.I):
            return False
        if value in checked:
            return checked[value]
        try:
            path = root_path / value
            parent = path.parent
            if parent not in directories:
                resolved = parent.resolve()
                resolved.relative_to(root_path)
                with os.scandir(resolved) as entries:
                    names = {os.path.normcase(entry.name): entry.is_symlink()
                             for entry in entries if entry.is_file()}
                directories[parent] = (resolved, names)
            resolved, names = directories[parent]
            name = os.path.normcase(path.name)
            exists = name in names
            if exists and names[name]:
                target = (resolved / path.name).resolve()
                target.relative_to(root_path)
                exists = target.is_file()
            checked[value] = exists
        except (ValueError, OSError):
            checked[value] = False
        return checked[value]

    return check


def source_video_id(url):
    match = re.search(r'(?:youtu\.be/|[?&]v=|youtube\.com/(?:embed|shorts)/)([A-Za-z0-9_-]{11})', url or '')
    return match.group(1) if match else None


def infer_kinds(video):
    explicit = [kind for kind in video.get('categories', []) if kind in KINDS]
    explicit.extend(occurrence['kind'] for occurrence in video.get('occurrences', [])
                    if occurrence.get('kind') in KINDS)
    if explicit:
        return ordered(explicit)
    title = ' '.join(str(video.get(key, '')) for key in ('title', 'youtube_title'))
    sections = ' '.join(str(occurrence.get(key, '')) for occurrence in video.get('occurrences', [])
                        for key in ('section', 'anchor_text', 'title'))
    text = title + ' ' + sections
    kinds = []
    if re.search(r'助教|tutorial|\bTA\b|recitation', text, re.I):
        kinds.append('tutorial')
    if video.get('kind') == 'assignment' or re.search(r'作業|功課|homework|assignment|\bHW\s*\d', text, re.I):
        kinds.append('assignment')
    if re.search(r'補充|supplement', text, re.I):
        kinds.append('supplement')
    if re.search(r'直播|live\s*stream', title, re.I):
        kinds.append('live')
    if video.get('kind') == 'course-information' or re.search(r'課程規定|課程簡介|course\s*(?:policy|intro)', title, re.I):
        kinds.append('course-information')
    return kinds or ['lecture']


def resource_title(link):
    label = str(link.get('label') or link.get('title') or '').strip()
    if label and not re.match(r'^https?://', label) and label.lower() not in {'here', 'link', 'code', 'click here'}:
        return label
    url = urlsplit(link.get('url', ''))
    host = url.netloc.lower()
    path = unquote(url.path).strip('/')
    if host == 'github.com':
        return 'GitHub · ' + '/'.join(path.split('/')[:2]) if path else 'GitHub'
    if host == 'colab.research.google.com':
        return 'Colab notebook' + (f"（投影片第 {link['page']} 頁）" if link.get('page') else '')
    if host == 'huggingface.co':
        return 'Hugging Face' + (' · ' + path if path else '')
    if host == 'drive.google.com':
        return 'Google Drive 檔案'
    if host == 'docs.google.com':
        return {'presentation': 'Google 投影片', 'document': 'Google 文件', 'spreadsheets': 'Google 試算表'}.get(path.split('/')[0], 'Google 文件')
    kinds = {'dataset': '資料集', 'competition': '競賽', 'course-platform': '課程平台',
             'shared-file': '檔案', 'shared-document': '文件', 'model-or-tool': '模型與工具'}
    return kinds.get(link.get('kind'), '教材') + (' · ' + host if host else '')


def count_status(rows):
    counts = Counter(row['status'] for row in rows)
    complete = counts['complete']
    return {
        'total': len(rows), 'complete': complete, 'remaining': len(rows) - complete,
        'partial': counts['partial'], 'in_progress': counts['in_progress'],
        'pending': counts['pending'], 'blocked': counts['blocked'],
        'started': counts['partial'] + counts['in_progress'],
        'unstarted': counts['pending'] + counts['blocked'],
    }


def production_records(root, warnings):
    records = {'videos': {}, 'items': {}}
    paths = [root / 'sources/production.json']
    paths.extend(sorted((root / 'sources/production').glob('*.json')))
    with ThreadPoolExecutor(max_workers=8) as pool:
        documents = list(pool.map(lambda path: load_json(path, {}), paths))
    for path, data in zip(paths, documents):
        for group in records:
            incoming = data.get(group, {})
            if not isinstance(incoming, dict):
                raise ValueError(f'{path.name}: {group} must be an object keyed by ID')
            for identifier, record in incoming.items():
                if identifier in records[group]:
                    raise ValueError(f'{path.name}: duplicate production ID {group}/{identifier}')
                if not isinstance(record, dict):
                    raise ValueError(f'{path.name}: production record {identifier} must be an object')
                if record.get('status', 'pending') not in STATUSES:
                    raise ValueError(f'{path.name}: invalid production status for {identifier}')
                records[group][identifier] = record
    return records


def build_progress(root, catalog, lessons):
    root = Path(root)
    has_file = local_files(root)
    warnings = []
    records = production_records(root, warnings)
    lesson_map = {lesson['id']: lesson for lesson in lessons}
    section_titles = {lesson['id']: {section['id']: section.get('title', '')
                                     for section in lesson.get('sections', [])}
                      for lesson in lessons}
    ready_ids = {identifier for identifier, lesson in lesson_map.items() if lesson.get('status') == 'ready'}
    images_by_lesson = {}
    by_video = {}
    by_url = {}
    for lesson in lessons:
        parser = ImageParser()
        for section in lesson.get('sections', []):
            parser.feed(section.get('html', ''))
        images_by_lesson[lesson['id']] = parser.paths
        for source in lesson.get('sources', []):
            identifier = source_video_id(source.get('url', ''))
            if identifier:
                by_video.setdefault(identifier, []).append(lesson['id'])
            if source.get('url'):
                by_url.setdefault(source['url'], []).append(lesson['id'])
    course_map = {course['id']: course for course in catalog.get('courses', [])}
    material_map = {material['id']: material for material in catalog.get('materials', [])}

    def evaluate(identifier, record, linked, video=True):
        explicit_ids = record.get('lesson_ids', [])
        # A completed author record gives the lesson scope; shared archive URLs cover many classes.
        linked = ordered(explicit_ids if record.get('status') == 'complete' and explicit_ids else linked + explicit_ids)
        ready_linked = [item for item in linked if item in ready_ids]
        read = record.get('source_read', {})
        source_complete = read.get('complete') is True and has_file(read.get('path'))
        frames = record.get('frames', [])
        frame_paths = ordered(frame.get('path') if isinstance(frame, dict) else frame for frame in frames)
        images = set().union(*(images_by_lesson.get(item, set()) for item in ready_linked))
        valid_frames = [path for path in frame_paths if has_file(path) and path in images]
        missing = list(record.get('remaining', []))
        if not ready_linked:
            missing.append('尚未編寫講義')
        if not source_complete:
            missing.append('完整講解待核對' if video else '完整資料待核對')
        if video and not valid_frames:
            missing.append('原片關鍵幀待補')
        if record.get('reviewed') is not True:
            missing.append('圖文待覆核')
        explicit_ids = record.get('lesson_ids', [])
        invalid_lessons = [item for item in explicit_ids if item not in ready_ids]
        complete = bool(explicit_ids) and not invalid_lessons and source_complete and record.get('reviewed') is True
        complete = complete and (not video or bool(valid_frames)) and len(valid_frames) == len(frame_paths) and not record.get('remaining')
        requested = record.get('status')
        if requested == 'complete' and complete:
            status = 'complete'
            missing = []
        else:
            status = 'partial' if ready_linked else 'pending'
            if requested in {'partial', 'in_progress', 'blocked'}:
                status = requested
            if requested == 'complete':
                warnings.append(f'production {identifier}: completion evidence is incomplete')
        return {
            'status': status, 'lesson_ids': [item for item in linked if item in lesson_map],
            'ready_lesson_ids': ready_linked, 'source_complete': source_complete,
            'source_read': read, 'frame_count': len(valid_frames),
            'frame_paths': valid_frames, 'reviewed': record.get('reviewed') is True,
            'remaining': ordered(missing), 'note': record.get('note', ''),
            'updated': record.get('updated', ''),
        }

    videos = []
    seen = set()
    legacy_urls = set()
    for source in catalog.get('videos', []) + catalog.get('legacy_videos', []):
        identifier = source.get('video_id') or source.get('id')
        if identifier in seen:
            raise ValueError(f'Duplicate video in catalog: {identifier}')
        seen.add(identifier)
        course_ids = ordered(source.get('courses', []) + [
            occurrence.get('course_id') for occurrence in source.get('occurrences', [])
            if occurrence.get('course_id') in course_map])
        years = sorted({course_map[item].get('year') for item in course_ids if item in course_map and course_map[item].get('year')}, reverse=True)
        transcript_records = source.get('transcripts', [])
        subtitle_records = [record for record in transcript_records if record.get('source_type') != 'local_asr']
        local_asr_records = [record for record in transcript_records if record.get('source_type') == 'local_asr']
        subtitle_available = any(has_file(record.get('json_path')) or has_file(record.get('vtt_path'))
                                 for record in subtitle_records)
        local_asr_available = any(record.get('status') == 'transcribed' and has_file(record.get('json_path'))
                                  for record in local_asr_records)
        media_type = source.get('media_type') or ('youtube' if source_video_id(source.get('url', '')) or re.fullmatch(r'[A-Za-z0-9_-]{11}', identifier or '') else 'legacy-video')
        categories = infer_kinds(source)
        if media_type == 'legacy-video':
            if source.get('url') in legacy_urls:
                raise ValueError(f"Duplicate legacy video URL: {source.get('url')}")
            legacy_urls.add(source.get('url'))
            categories = ordered(categories + ['legacy-video'])
        row = {
            'id': identifier, 'title': source.get('youtube_title') or source.get('display_title') or source.get('title') or identifier,
            'url': source.get('url') or f'https://www.youtube.com/watch?v={identifier}',
            'courses': course_ids, 'years': years, 'categories': categories, 'media_type': media_type,
            'duration': source.get('duration'), 'subtitle_available': subtitle_available,
            'local_asr_available': local_asr_available,
            'subtitle_status': source.get('subtitle_status', 'not_requested'),
            'availability': source.get('availability', ''),
        }
        row.update(evaluate(identifier, records['videos'].get(identifier, {}), ordered(by_video.get(identifier, []) + by_url.get(source.get('url', ''), []))))
        videos.append(row)
    for identifier in records['videos']:
        if identifier not in seen:
            warnings.append(f'production record has no catalog video: {identifier}')
    videos.sort(key=lambda row: (-max(row['years'], default=0), row['title'], row['id']))
    video_map = {video['id']: video for video in videos}

    outline = load_json(root / 'sources/course-outline.json', {'courses': [], 'items': []})
    extra_links = {}
    code_index = load_json(root / 'sources/assignment-code-links.json', {'items': []})
    for link in code_index.get('items', []):
        if link.get('source') != 'pdf-annotation':
            continue
        for item_id in ordered(link.get('outline_item_ids', [])):
            extra_links.setdefault(item_id, []).append({
                'url': link.get('url', ''), 'title': resource_title(link), 'kind': link.get('kind', ''),
                'source': 'pdf-annotation', 'pdf_path': link.get('pdf_path', ''),
                'page': link.get('page'), 'context': link.get('context', ''),
            })
    items = []
    item_ids = set()
    for source in outline.get('items', []):
        identifier = source['id']
        if identifier in item_ids:
            raise ValueError(f'Duplicate course outline item: {identifier}')
        item_ids.add(identifier)
        if source.get('production_required') is False:
            continue
        video_ids = ordered(source.get('video_ids', []))
        related = [video_map[item] for item in video_ids if item in video_map]
        linked = []
        for row in related:
            linked.extend(row['lesson_ids'])
        material_ids = source.get('material_ids', [])
        for material_id in material_ids:
            material = material_map.get(material_id, {})
            linked.extend(material.get('lesson_ids', []))
            linked.extend(by_url.get(material.get('url', ''), []))
        for link in source.get('links', []):
            linked.extend(link.get('lesson_ids', by_url.get(link.get('url', ''), [])))
        record = records['items'].get(identifier, {})
        progress = evaluate(identifier, record, ordered(linked), video=False)
        if not record:
            if any(row['status'] in {'partial', 'complete', 'in_progress'} for row in related) or progress['ready_lesson_ids']:
                progress['status'] = 'partial'
        course_id = source.get('course_id')
        course = course_map.get(course_id, {})
        links = []
        seen_links = set()
        for link in source.get('links', []) + extra_links.get(identifier, []):
            url = link.get('url', '')
            if url not in seen_links and re.match(r'^https?://', url):
                seen_links.add(url)
                entry = {key: link.get(key, '') for key in ('url', 'title', 'kind', 'column', 'role', 'source', 'pdf_path', 'page', 'context')}
                linked_lessons = link.get('lesson_ids', by_url.get(url, []) + by_video.get(source_video_id(url), []))
                entry['lesson_ids'] = [lesson_id for lesson_id in ordered(linked_lessons)
                                       if lesson_id in progress['ready_lesson_ids']]
                entry['lesson_sections'] = link.get('lesson_sections', {})
                links.append(entry)
        items.append({
            'id': identifier, 'title': source.get('title') or identifier,
            'courses': [course_id] if course_id else [], 'years': [course['year']] if course.get('year') else [],
            'categories': ordered(source.get('categories', []) + [source.get('kind', 'supplement')] + (['legacy-video'] if source.get('legacy_video_urls') else [])), 'section': source.get('section', ''),
            'number': source.get('number'), 'date': source.get('date'),
            'url': source.get('source_url') or course.get('url', ''),
            'video_ids': video_ids, 'material_ids': material_ids, 'links': links,
            'lesson_sections': source.get('lesson_sections', {}),
            'lesson_section_titles': {lesson_id: section_titles.get(lesson_id, {}).get(section_id, '')
                                     for lesson_id, section_id in source.get('lesson_sections', {}).items()
                                     if section_id},
            **({'entry_lesson_ids': [lesson_id for lesson_id in source['entry_lesson_ids']
                                    if lesson_id in progress['ready_lesson_ids']]}
               if 'entry_lesson_ids' in source else {}),
            'legacy_video_urls': source.get('legacy_video_urls', []),
            'availability': source.get('availability', 'linked'),
            **progress,
        })
    for identifier in records['items']:
        if identifier not in item_ids:
            warnings.append(f'production record has no outline item: {identifier}')
    courses = []
    for course in catalog.get('courses', []):
        course_videos = [video for video in videos if course['id'] in video['courses']]
        course_items = [item for item in items if course['id'] in item['courses']]
        courses.append({
            **{key: course.get(key) for key in ('id', 'title', 'year', 'family', 'url')},
            'videos': count_status(course_videos), 'items': count_status(course_items),
            'kinds': dict(Counter(kind for item in course_items for kind in item['categories'])),
        })
    courses.sort(key=lambda course: (-int(course.get('year') or 0), course.get('title') or ''))
    summary = count_status(videos)
    summary['youtube_total'] = sum(row['media_type'] == 'youtube' for row in videos)
    summary['legacy_total'] = sum(row['media_type'] == 'legacy-video' for row in videos)
    return {
        'schema_version': 1, 'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'summary': summary, 'item_summary': count_status(items),
        'ready_lessons': sum(lesson.get('status') == 'ready' for lesson in lessons),
        'courses': courses, 'videos': videos, 'items': items,
        'catalog_scope': catalog.get('scope', {}), 'outline_gaps': outline.get('gaps', []),
        'warnings': warnings,
    }
