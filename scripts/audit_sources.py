"""Build the official course outline without changing existing resource IDs."""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import re
import sys
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
ENTRY = 'https://speech.ee.ntu.edu.tw/~hylee/index.php'
LA2020_SCHEDULE = 'https://docs.google.com/document/d/15ByY84G5lQYY_OJ-gILjzGJuZKZSz7AQArAV__u_WvM/edit?usp=sharing'
KINDS = ('lecture', 'assignment', 'tutorial', 'supplement', 'live', 'course-information')


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def read_json(path, default):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def text(node):
    return re.sub(r'\s+', ' ', node.get_text(' ', strip=True)).strip() if node else ''


def poor_title(value):
    return not value or bool(re.fullmatch(r'[\d\s/.,\-]+|HW\s*\d+|x|(?:video|youtube|mp4|watch|link|pdf|pptx?|slides?|code|Chinese|English)(?:\s*[\d/]+)?', value.strip(), re.I))


def canonical(url):
    p = urllib.parse.urlsplit(url.replace('http://speech.ee.ntu.edu.tw/', 'https://speech.ee.ntu.edu.tw/'))
    path = re.sub(r'/+', '/', urllib.parse.unquote(p.path))
    path = urllib.parse.quote(path, safe="/:@-._~!$&'()*+,;=")
    return urllib.parse.urlunsplit((p.scheme.lower(), p.netloc.lower(), path, p.query, ''))


def video_id(url):
    p = urllib.parse.urlsplit(url)
    v = None
    if p.netloc.lower().endswith('youtu.be'):
        v = p.path.strip('/').split('/')[0]
    elif 'youtube.com' in p.netloc.lower():
        v = urllib.parse.parse_qs(p.query).get('v', [None])[0]
        if not v and p.path.startswith(('/embed/', '/shorts/', '/live/')):
            v = p.path.split('/')[2]
    return v if v and re.fullmatch(r'[A-Za-z0-9_-]{11}', v) else None


def playlist_id(url):
    p = urllib.parse.urlsplit(url)
    return urllib.parse.parse_qs(p.query).get('list', [None])[0] if 'youtube.com' in p.netloc.lower() else None


def role(title, section='', column=''):
    title = title.strip()
    if re.search(r'prerequisite|先備', column, re.I):
        return 'supplement'
    if re.search(r'直播|live stream', title + ' ' + column, re.I):
        return 'live'
    if re.search(r'規則|課程規定|課程說明|課程簡介|課程介紹|course (?:intro|policy|rule)|policy', title, re.I):
        return 'course-information'
    if re.search(r'tutorial|(?:pytorch|colab|judge\s*boi)\s*guide|助教教學|助教時間', title, re.I):
        return 'tutorial'
    if re.search(r'\bTA(?: Lecture| Tutorial)?\b|助教', column, re.I):
        return 'tutorial'
    if re.search(r'Intro of HW|^HW$|HW Example', column, re.I):
        return 'assignment'
    if re.search(r'homework|作業', section, re.I) or re.match(r'^(?:HW\s*\d|Bonus\b)', title, re.I):
        return 'assignment'
    if re.search(r'extra|optional|supplement|self study|補充|選讀', column + ' ' + section, re.I):
        return 'supplement'
    if re.search(r'exercises|essence|tutorial|\bTA\b|助教', section, re.I):
        return 'tutorial'
    return 'lecture'


def link_kind(url):
    p = urllib.parse.urlsplit(url)
    path = p.path.lower()
    if video_id(url): return 'video'
    if playlist_id(url): return 'playlist'
    if path.endswith('.mp4') or '.mp4/' in path: return 'legacy-video'
    if path.endswith(('.pdf', '.ppt', '.pptx')): return 'slides'
    if path.endswith(('.rar', '.zip')): return 'archive'
    if path.endswith(('.ipynb', '.py')) or 'colab.research.google.com' in p.netloc or 'github.com' in p.netloc: return 'code'
    if 'arxiv.org' in p.netloc: return 'paper'
    if 'kaggle.com' in p.netloc or 'cool.ntu.edu.tw' in p.netloc or 'ml.ee.ntu.edu.tw/homeworks' in url: return 'platform'
    if 'docs.google.com/presentation' in url: return 'slides'
    if 'drive.google.com' in p.netloc or 'docs.google.com' in p.netloc: return 'resource'
    if p.path.endswith(('.php', '/')) and 'speech.ee.ntu.edu.tw' in p.netloc: return 'related-course'
    return 'reference'


def usable(url):
    p = urllib.parse.urlsplit(url)
    if p.scheme not in ('https', 'http'): return False
    if p.netloc in ('facebook.com', 'www.facebook.com', 'html5up.net'): return False
    if 'youtube.com' in p.netloc and not (video_id(url) or playlist_id(url)): return False
    if p.path in ('/~hylee/index.php', '/~hylee/honor.php', '/~hylee/research.php', '/~hylee/talk.php', '/~hylee/publication.php'): return False
    return True


def expanded_rows(table):
    """Keep column identity through rowspans used by old course tables."""
    spans = {}
    for row_number, row in enumerate(table.find_all('tr'), 1):
        if row.find_parent('table') is not table:
            continue
        active = dict(spans)
        spans = {col: (remaining - 1, cell) for col, (remaining, cell) in spans.items() if remaining > 1}
        grid = {col: cell for col, (_, cell) in active.items()}
        direct = []
        column = 0
        for cell in row.find_all(['td', 'th'], recursive=False):
            while column in grid:
                column += 1
            try: width = max(1, int(cell.get('colspan', 1)))
            except ValueError: width = 1
            try: height = max(1, int(cell.get('rowspan', 1)))
            except ValueError: height = 1
            direct.append((column, cell))
            for off in range(width):
                grid[column + off] = cell
                if height > 1: spans[column + off] = (height - 1, cell)
            column += width
        yield row_number, row, grid, direct


def fetch_page(course):
    if not course.get('html_path'):
        return {'course_id': course['id'], 'status': 'pdf-only', 'url': course['url']}
    try:
        request = urllib.request.Request(canonical(course['url']), headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(request, timeout=40) as response:
            payload = response.read().decode('utf-8', errors='replace')
            if not any(tag in payload.lower() for tag in ('<html', '<table', '<body')): raise ValueError('Expected an HTML course page')
            (ROOT / course['html_path']).write_text(payload, encoding='utf-8')
            return {'course_id': course['id'], 'status': 'refreshed', 'url': course['url'], 'resolved_url': response.geturl()}
    except Exception as exc:
        return {'course_id': course['id'], 'status': 'refresh-failed', 'url': course['url'], 'reason': f'{type(exc).__name__}: {exc}'}


def refresh_pages():
    catalog = read_json(ROOT / 'sources/catalog.json', {})
    request = urllib.request.Request(ENTRY, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(request, timeout=40) as response:
        payload = response.read().decode('utf-8')
    (ROOT / 'sources/pages/homepage.html').write_text(payload, encoding='utf-8')
    soup = BeautifulSoup(payload, 'html.parser')
    discovered = []
    for a in (soup.find('nav') or soup).find_all('a', href=True):
        if re.search(r'20\d\d\s+(Spring|Fall)', text(a)) or text(a) == 'Circuit':
            discovered.append(canonical(urllib.parse.urljoin(ENTRY, a['href'])))
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(fetch_page, catalog['courses']))
    report = {'checked_at': now(), 'entry_url': ENTRY, 'discovered_course_urls': list(dict.fromkeys(discovered)),
              'unindexed_course_urls': sorted(set(discovered) - {canonical(c['url']) for c in catalog['courses']}), 'pages': results}
    write_json(ROOT / 'sources/pages/official-refresh.json', report)
    print(json.dumps({'refreshed': sum(x['status'] == 'refreshed' for x in results), 'failed': sum(x['status'] == 'refresh-failed' for x in results), 'unindexed_courses': report['unindexed_course_urls']}, ensure_ascii=False), flush=True)


def update_source_index(catalog=None):
    owns_catalog = catalog is None
    if owns_catalog: catalog = read_json(ROOT / 'sources/catalog.json', {})
    videos = {v['video_id']: v for v in catalog['videos']}
    materials = {canonical(m['url']): m for m in catalog['materials']}
    playlists = {p['id']: p for p in catalog.get('playlists', [])}
    legacy = {canonical(v['url']): v for v in catalog.get('legacy_videos', [])}
    items, courses, gaps = [], [], []
    observed_video_roles = {}

    for course in catalog['courses']:
        cid = course['id']
        course_items = []
        if not course.get('html_path'):
            entry = {'id': cid + '-course-policy', 'course_id': cid, 'title': '課程介紹與線性系統', 'section': 'Course policy', 'kind': 'course-information',
                     'number': '', 'date': '', 'source_url': course['url'], 'video_ids': [], 'material_ids': [], 'legacy_video_urls': [],
                     'links': [{'url': course['url'], 'title': '課程規則 PDF', 'kind': 'slides', 'column': ''}], 'source_position': {}, 'availability': 'pdf-only'}
            course_items.append(entry)
            schedule_path = ROOT / 'sources/pages/la2020-recording-schedule.txt'
            if cid == 'la2020-fall' and schedule_path.exists():
                schedule = schedule_path.read_text(encoding='utf-8-sig')
                course['schedule_url'] = LA2020_SCHEDULE
                course['schedule_path'] = 'sources/pages/la2020-recording-schedule.txt'
                assignments = {}
                block = 0
                previous_topic = ''
                for line in schedule.splitlines():
                    line = line.strip()
                    if not line or re.fullmatch(r'[=\s\d/]+', line) or re.search(r'考週', line): continue
                    hw = re.match(r'HW(\d+):\s*(.*)', line)
                    if hw:
                        number = 'HW' + hw[1]
                        title = re.split(r'\s+\d{1,2}/\d{1,2}', hw[2])[0].strip()
                        item = assignments.get(number)
                        if item is None:
                            item = {'id': cid + '-' + number.lower(), 'course_id': cid, 'title': title, 'section': 'Homework', 'kind': 'assignment',
                                    'number': number, 'date': '', 'source_url': LA2020_SCHEDULE, 'video_ids': [], 'material_ids': [], 'legacy_video_urls': [],
                                    'links': [{'url': LA2020_SCHEDULE, 'title': '錄影與作業時程', 'kind': 'reference', 'column': ''}], 'source_position': {'document': 'recording-schedule'},
                                    'availability': 'no-public-link', 'source_lines': []}
                            assignments[number] = item
                            course_items.append(item)
                        item['source_lines'].append(line)
                        continue
                    title = re.sub(r'\s+DONE\s*$', '', line).strip()
                    if re.fullmatch(r'Example|Why\?|Application|How\?|Related Theorem', title, re.I) and previous_topic:
                        title = previous_topic + ' / ' + title
                    else: previous_topic = title
                    block += 1
                    course_items.append({'id': cid + f'-schedule-{block:03d}', 'course_id': cid, 'title': title, 'section': 'Recording Schedule', 'kind': 'lecture',
                                         'number': '', 'date': '', 'source_url': LA2020_SCHEDULE, 'video_ids': [], 'material_ids': [], 'legacy_video_urls': [],
                                         'links': [{'url': LA2020_SCHEDULE, 'title': '錄影時程', 'kind': 'reference', 'column': ''}], 'source_position': {'document': 'recording-schedule', 'block': block}, 'availability': 'no-public-link'})
                gaps.append({'course_id': cid, 'kind': 'video-links', 'reason': '已找到課程規則 PDF 連出的錄影與作業時程；文件列出主題及六份作業，未附各項影片與作業檔。', 'source_url': LA2020_SCHEDULE})
            else:
                gaps.append({'course_id': cid, 'kind': 'course-catalog', 'reason': '官方首頁連到課程規則 PDF，未提供本年度逐堂目錄。', 'source_url': course['url']})
        else:
            soup = BeautifulSoup((ROOT / course['html_path']).read_text(encoding='utf-8'), 'html.parser')
            for node in soup.find_all(['nav', 'script', 'style']): node.decompose()
            for node in soup.find_all('footer'):
                if not (node.find_parent('section') and node.select_one('ul.buttons')):
                    node.decompose()
            seen_anchors = set()

            def make_item(node, title, section, position, cell_columns=None, number='', date='', fixed_kind=None):
                if not title: return None
                item_id = cid + (f"-hw{position['homework']}" if 'homework' in position else (f"-t{position['table']:02d}-r{position['row']:03d}" if 'table' in position else f"-block-{position['block']:03d}"))
                if position.get('part'): item_id += '-' + position['part']
                nodes = node if isinstance(node, list) else [node]
                context = ' '.join(text(n) for n in nodes)
                links, vids, mats, oldvids, roles = [], [], [], [], []
                for a in [a for n in nodes for a in n.find_all('a', href=True)]:
                    if id(a) in seen_anchors: continue
                    seen_anchors.add(id(a))
                    original_url = urllib.parse.urljoin(course['url'], a['href'].strip())
                    url = canonical(original_url)
                    if not usable(url): continue
                    column = ''
                    if cell_columns:
                        cell = a.find_parent(['td', 'th'])
                        column = cell_columns.get(id(cell), '')
                    label = text(a)
                    kind = link_kind(url)
                    vid, pid = video_id(url), playlist_id(url)
                    source_role = role(label if label and not re.fullmatch(r'(?:video|youtube|mp4|watch|link)(?:\s*\d+)?', label, re.I) else title, section, column)
                    descriptor = {'url': original_url if 'homework' in position else url, 'title': label or column or title, 'kind': kind, 'column': column, 'role': source_role}
                    links.append(descriptor)
                    occurrence = {'course_id': cid, 'source': 'official-course-outline', 'section': section, 'title': title, 'anchor_text': label,
                                  'context': context[:2400], 'kind': source_role, 'column': column, 'outline_id': item_id, 'source_url': course['url']}
                    if vid:
                        vids.append(vid); roles.append(source_role)
                        v = videos.setdefault(vid, {'id': vid, 'video_id': vid, 'url': 'https://www.youtube.com/watch?v=' + vid, 'title': label or title,
                              'kind': source_role, 'languages': ['unknown'], 'courses': [], 'occurrences': [], 'transcripts': [], 'status': 'indexed'})
                        candidate_title = title if poor_title(label) else label
                        if poor_title(v.get('display_title')): v['display_title'] = candidate_title
                        if poor_title(v.get('title')): v['title'] = candidate_title
                        if cid not in v['courses']: v['courses'].append(cid)
                        previous = [o for o in v['occurrences'] if o.get('course_id') == cid and o.get('anchor_text', '') == label and o.get('source') != 'course-playlist']
                        if previous:
                            for o in previous: o.update({k: occurrence[k] for k in ('kind', 'column', 'outline_id', 'source_url')})
                        else: v['occurrences'].append(occurrence)
                        observed_video_roles.setdefault(vid, set()).add(source_role)
                    if pid:
                        p = playlists.setdefault(pid, {'id': pid, 'url': 'https://www.youtube.com/playlist?list=' + pid, 'title': label or title,
                              'courses': [], 'occurrences': [], 'status': 'indexed'})
                        if cid not in p['courses']: p['courses'].append(cid)
                        if not any(o.get('course_id') == cid and o.get('outline_id') == item_id for o in p['occurrences']):
                            p['occurrences'].append(occurrence)
                    mat = materials.get(url)
                    if mat is None and 'homework' in position and kind in ('slides', 'resource'):
                        material_id = f"{cid.split('-')[0]}-hw{position['homework']}-slides"
                        mat = materials.setdefault(url, {'id': material_id, 'url': original_url, 'title': title + ' 官方作業投影片',
                            'kind': kind, 'courses': [cid], 'occurrences': [occurrence], 'status': 'indexed'})
                    if mat:
                        mats.append(mat['id'])
                        if cid not in mat['courses']: mat['courses'].append(cid)
                        for o in mat['occurrences']:
                            if o.get('course_id') == cid and o.get('anchor_text', '') == label:
                                o.update({'kind': source_role, 'column': column, 'outline_id': item_id})
                    if kind == 'legacy-video':
                        oldvids.append(url)
                        lv = legacy.setdefault(url, {'id': 'legacy-' + item_id + '-' + str(len(oldvids)), 'url': url, 'title': title, 'courses': [], 'occurrences': [], 'status': 'indexed'})
                        if cid not in lv['courses']: lv['courses'].append(cid)
                        if not any(o.get('outline_id') == item_id for o in lv['occurrences']): lv['occurrences'].append(occurrence)
                item_role = fixed_kind or role(title, section)
                if item_role == 'lecture' and roles and all(r == 'course-information' for r in roles): item_role = 'course-information'
                if not links and not context: return None
                for vid in vids:
                    for o in videos[vid]['occurrences']:
                        if o.get('outline_id') == item_id and mats:
                            o['material_ids'] = list(dict.fromkeys(o.get('material_ids', []) + mats))
                            o.setdefault('material_relation', 'same_source_row_or_list')
                return {'id': item_id, 'course_id': cid, 'section': section, 'kind': item_role, 'categories': list(dict.fromkeys([item_role] + [l['role'] for l in links])), 'title': title, 'number': number, 'date': date,
                        'source_url': course['url'], 'video_ids': list(dict.fromkeys(vids)), 'material_ids': list(dict.fromkeys(mats)),
                        'legacy_video_urls': list(dict.fromkeys(oldvids)), 'links': links, 'source_position': position,
                        'availability': 'linked' if links else 'no-public-link'}

            for table_number, table in enumerate(soup.find_all('table'), 1):
                headers = []
                heading = text(table.find_previous(['h1', 'h2', 'h3', 'h4']))
                for row_number, row, grid, direct in expanded_rows(table):
                    if row.find('table'): continue
                    values = [text(grid.get(i)) for i in range(max(grid, default=-1) + 1)]
                    normalized = [v.lower() for v in values]
                    is_header = (any(h in normalized for h in ('topic', 'name', 'homework topic', 'online videos', 'self study')) or ('hw' in normalized and '#' in normalized)) and len(values) >= 3
                    if is_header:
                        headers = values
                        continue
                    if not values or not any(values) or len(direct) == 1: continue
                    if not headers and course['family'] == 'Linear Algebra' and len(values) >= 6:
                        headers = ['DueDate', '', 'Topic', 'YouTube', 'Textbook', 'PDF', 'PPT']
                    hnorm = [h.lower() for h in headers]
                    if cid in ('ml2020-spring', 'dlhlp2020-spring') and ('online videos' in hnorm or 'self study' in hnorm):
                        columns = {id(cell): headers[col] if col < len(headers) else '' for col, cell in direct}
                        groups = ([(1, 'lecture', 'Online Videos'), ([2, 3], 'assignment', 'Homework'), (4, 'tutorial', 'TA Lecture')]
                                  if cid == 'ml2020-spring' else [([4, 5], 'lecture', 'Class Material'), (1, 'supplement', 'Self Study'), (2, 'assignment', 'Homework')])
                        for indices, part, part_section in groups:
                            indices = [indices] if isinstance(indices, int) else indices
                            nodes = [grid[i] for i in indices if i in grid]
                            if not nodes or not any(text(n) or n.find('a', href=True) for n in nodes): continue
                            title = text(nodes[0])
                            if not title or poor_title(title): title = ' '.join(text(n) for n in nodes)
                            title = re.sub(r'\(\s*(?:(?:slides?|video|pdf|ppt|link)\s*[\d,，/\s]*)+\)', '', title, flags=re.I).strip(' ,，')
                            title = re.sub(r'\s+', ' ', title)[:260]
                            if not title: title = part_section
                            actual_kind = 'tutorial' if re.search(r'助教時間|tutorial', title, re.I) else part
                            number = values[0] if cid == 'ml2020-spring' and part == 'assignment' else ''
                            if cid == 'dlhlp2020-spring' and part == 'assignment':
                                match = re.search(r'HW\s*\d+', title, re.I)
                                number = match[0] if match else ''
                            date = values[0] if cid == 'dlhlp2020-spring' else ''
                            result = make_item(nodes, title, part_section, {'table': table_number, 'row': row_number, 'part': part}, columns, number, date, actual_kind)
                            if result: course_items.append(result)
                        continue
                    index = next((hnorm.index(h) for h in ('topic', 'name', 'homework topic', 'hw') if h in hnorm), None)
                    title = values[index] if index is not None and index < len(values) else ''
                    if not title:
                        title = next((v for v in values if v and not re.fullmatch(r'[\d\s/.,\-]+|(?:PDF|PPT|MP4|YouTube|Video|N/A|Slides|Download|Watch|review|overview|basic concept|optional|definition|example|proof|theorem|✓|★|＋|🔍|def\.|ex\.|pf\.|thm\.)', v, re.I)), '')
                    if not title: continue
                    if not row.find('a', href=True) and (not headers or title.lower() in ('topic', 'name', 'hw')): continue
                    if not row.find('a', href=True) and re.search(r'不上課|沒有上課|放假|no class|holiday|midterm|final exam|期中考|期末考', title, re.I): continue
                    date_index = next((i for i, h in enumerate(hnorm) if h in ('date', 'duedate')), None)
                    date = values[date_index] if date_index is not None and date_index < len(values) else ''
                    number_index = hnorm.index('#') if '#' in hnorm else None
                    number = values[number_index] if number_index is not None and number_index < len(values) else ''
                    columns = {id(cell): headers[col] if col < len(headers) else '' for col, cell in direct}
                    result = make_item(row, title, heading, {'table': table_number, 'row': row_number}, columns, number, date)
                    if result: course_items.append(result)
            block_number = 0
            for a in soup.find_all('a', href=True):
                if id(a) in seen_anchors or a.find_parent('table'): continue
                url = canonical(urllib.parse.urljoin(course['url'], a['href'].strip()))
                if not usable(url) or link_kind(url) in ('reference', 'related-course'): continue
                block = a.find_parent('li') or a.find_parent('p') or a.parent
                heading = text(a.find_previous(['h1', 'h2', 'h3', 'h4']))
                title = re.split(r'[:：]', text(block), maxsplit=1)[0]
                if not title or len(title) > 220: title = text(a) or text(block)[:200]
                footer = a.find_parent('footer')
                card = footer.find_parent('section') if footer else None
                header = card.find('header', recursive=False) if card else None
                homework = re.fullmatch(r'HW\s*(\d+)', text(header), re.I) if header else None
                if homework:
                    number = int(homework[1])
                    result = make_item(card, 'HW' + str(number), 'Homework', {'homework': number}, number='HW' + str(number), fixed_kind='assignment')
                else:
                    block_number += 1
                    result = make_item(block, title, heading, {'block': block_number})
                if result: course_items.append(result)
        items.extend(course_items)
        counters = Counter(x['kind'] for x in course_items)
        course_videos = {vid for x in course_items for vid in x['video_ids']}
        course_legacy = {url for x in course_items for url in x.get('legacy_video_urls', [])}
        course.update({'outline_item_count': len(course_items), 'outline_video_count': len(course_videos), 'legacy_video_count': len(course_legacy)})
        courses.append({**{k: course[k] for k in ('id', 'title', 'family', 'year', 'term', 'url', 'status')},
                        'counts': {**{k: counters.get(k, 0) for k in KINDS}, 'legacy-video': len(course_legacy)},
                        'item_count': len(course_items), 'video_count': len(course_videos), 'legacy_video_count': len(course_legacy)})

    for v in videos.values():
        for o in v.get('occurrences', []):
            if o.get('source') == 'course-playlist':
                p = playlists.get(o.get('playlist_id'), {})
                candidate = next((x for x in p.get('occurrences', []) if x.get('course_id') == o.get('course_id') and x.get('kind')), {})
                o['kind'] = candidate.get('kind', 'supplement')
        categories = {o['kind'] for o in v.get('occurrences', []) if o.get('kind') in KINDS}
        categories.update(observed_video_roles.get(v['video_id'], []))
        if not categories: categories = {role(v.get('youtube_title') or v['title'])}
        v['categories'] = [k for k in KINDS if k in categories]
        v['kind'] = next(k for k in ('tutorial', 'assignment', 'live', 'course-information', 'lecture', 'supplement') if k in categories)
    catalog['materials'] = list(materials.values())
    catalog['videos'] = list(videos.values())
    catalog['playlists'] = list(playlists.values())
    for v in legacy.values():
        v['categories'] = list(dict.fromkeys(o.get('kind', 'lecture') for o in v['occurrences']))
        v['media_type'] = 'legacy-video'
    catalog['legacy_videos'] = list(legacy.values())
    catalog['scope'].update({'official_homepage': ENTRY, 'outline_path': 'sources/course-outline.json', 'outline_items': len(items),
                             'legacy_video_urls': len(legacy), 'playlists_discovered': len(playlists),
                             'playlist_status': 'expanded' if all(p.get('status') == 'expanded' for p in playlists.values()) else 'partial'})
    refresh = read_json(ROOT / 'sources/pages/official-refresh.json', {})
    if refresh:
        catalog['scope']['official_checked_at'] = refresh.get('checked_at')
        gaps.extend({'kind': 'course-catalog', 'source_url': u, 'reason': '官方首頁新增課程，尚待擷取課程頁。'} for u in refresh.get('unindexed_course_urls', []))
        gaps.extend({'course_id': x['course_id'], 'kind': 'refresh', 'source_url': x['url'], 'reason': x['reason']} for x in refresh.get('pages', []) if x['status'] == 'refresh-failed')
    outline = {'schema_version': 1, 'generated_at': now(), 'entry_url': ENTRY, 'courses': courses, 'items': items, 'gaps': gaps,
               'summary': {'courses': len(courses), 'items': len(items), 'kinds': dict(Counter(x['kind'] for x in items)),
                           'unique_youtube_video_ids': len({v for x in items for v in x['video_ids']}), 'legacy_video_urls': len(legacy),
                           'no_public_link_items': sum(x['availability'] == 'no-public-link' for x in items)}}
    write_json(ROOT / 'sources/course-outline.json', outline)
    if owns_catalog:
        catalog['generated_at'] = now()
        write_json(ROOT / 'sources/catalog.json', catalog)
        log = read_json(ROOT / 'sources/acquisition.json', {})
        log.update({'updated_at': now(), 'outline': outline['summary'], 'source_gaps': gaps})
        write_json(ROOT / 'sources/acquisition.json', log)
    print(json.dumps(outline['summary'], ensure_ascii=False), flush=True)
    return outline


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser()
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    if args.refresh: refresh_pages()
    update_source_index()
