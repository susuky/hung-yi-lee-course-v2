from __future__ import annotations
import argparse, concurrent.futures, datetime, json, re, sys, time, unicodedata, urllib.parse, urllib.request
from pathlib import Path
from bs4 import BeautifulSoup

ROOT = (Path(__file__).resolve().parents[1] / 'course')
ENTRY = 'https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php'
CATALOG = ROOT / 'sources/catalog.json'
LOG = ROOT / 'sources/acquisition.json'
FAMILIES = {'Machine Learning': 'ml', 'Generative AI': 'genai', 'GenAI-ML': 'genai-ml', 'DLHLP': 'dlhlp', 'MLDS': 'mlds', 'Linear Algebra': 'la', 'Circuit': 'circuit'}
GENERIC = re.compile(r'^(?:Chinese|English|影片|video|Video|slides?|pptx?|pdf|中文|英文|link|code|投影片|程式碼)(?:\s*\d+)?$', re.I)

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')

def slug(value):
    value = unicodedata.normalize('NFKD', value).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z0-9]+', '-', value).strip('-') or 'resource'

def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)

def read_json(path, default):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default

def fetch(url, timeout=35):
    request_url = urllib.parse.quote(url, safe=':/?&=%#')
    req = urllib.request.Request(request_url, headers={'User-Agent': 'Mozilla/5.0 educational-source-archive'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read(), response.geturl(), response.headers.get('Content-Type', '')

def rel(path):
    return path.relative_to(ROOT).as_posix()

def video_id(url):
    p = urllib.parse.urlparse(url)
    if p.netloc.lower().endswith('youtu.be'):
        vid = p.path.strip('/').split('/')[0]
    elif 'youtube.com' in p.netloc.lower():
        vid = urllib.parse.parse_qs(p.query).get('v', [''])[0]
        if not vid and p.path.startswith(('/embed/', '/shorts/', '/live/')):
            vid = p.path.split('/')[2]
    else:
        return None
    return vid if re.fullmatch(r'[A-Za-z0-9_-]{11}', vid or '') else None

def discover_courses(html):
    soup = BeautifulSoup(html, 'html.parser')
    result = []
    nav = soup.find('nav', id='nav') or soup
    for a in nav.find_all('a', href=True):
        label = a.get_text(' ', strip=True)
        m = re.search(r'(20\d\d)\s+(Spring|Fall)', label, re.I)
        if not m and label != 'Circuit':
            continue
        family = None
        for parent in a.parents:
            if getattr(parent, 'name', None) == 'li':
                first = parent.find('a', recursive=False)
                if first and first.get_text(' ', strip=True) in FAMILIES:
                    family = first.get_text(' ', strip=True)
                    break
        if not family:
            continue
        year = int(m[1]) if m else 2014
        season = m[2].lower() if m else 'fall'
        prefix = FAMILIES[family]
        url = urllib.parse.urljoin(ENTRY, a['href']).replace('http://speech.ee.ntu.edu.tw/', 'https://speech.ee.ntu.edu.tw/')
        result.append({'id': f'{prefix}{year}-{season}', 'family': family, 'year': year, 'term': season,
                       'title': f'{family} {year} {season.title()}', 'url': url, 'status': 'pending'})
    return list({x['url']: x for x in result}.values())

def load_course(course):
    try:
        url = course['url']
        if urllib.parse.urlparse(url).path.lower().endswith('.pdf'):
            target = ROOT / 'sources/pdf' / (course['id'] + '-course-policy.pdf')
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                data, _, _ = fetch(url)
                target.write_bytes(data)
            return {**course, 'status': 'pdf_only', 'local_path': rel(target)}, None
        target = ROOT / 'sources/pages' / (course['id'] + '.html')
        if target.exists():
            html = target.read_text(encoding='utf-8')
        else:
            data, final_url, _ = fetch(url)
            html = data.decode('utf-8', errors='replace')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(html, encoding='utf-8')
            course['resolved_url'] = final_url
        return {**course, 'status': 'downloaded', 'html_path': rel(target)}, html
    except Exception as e:
        return {**course, 'status': 'failed', 'reason': f'{type(e).__name__}: {e}'}, None

def section_for(a):
    h = a.find_previous(['h1', 'h2', 'h3', 'h4'])
    return h.get_text(' ', strip=True) if h else ''

def anchor_context(a):
    parent = a.find_parent('tr') or a.find_parent('li') or a.find_parent('p') or a.parent
    text = parent.get_text(' ', strip=True)
    return parent, re.sub(r'\s+', ' ', text).strip()

def anchor_title(a, context):
    title = a.get_text(' ', strip=True)
    if title and not GENERIC.fullmatch(title):
        return title
    parent = a.find_parent('li')
    if parent:
        text = parent.get_text(' ', strip=True)
        if ':' in text:
            return text.split(':', 1)[0].strip()
    row = a.find_parent('tr')
    if row:
        cells = row.find_all(['td', 'th'], recursive=False)
        if len(cells) > 1:
            return cells[1].get_text(' ', strip=True) or title
    return title or context[:160]

def language_for(label, context):
    text = label.lower()
    if 'english' in text or re.fullmatch(r'video\s*\d*', label):
        return 'en'
    if 'chinese' in text or re.search(r'[\u4e00-\u9fff]', label):
        return 'zh-Hant'
    return 'unknown'

def kind_for(title, section):
    if re.search(r'規則|policy|rules|課程介紹|course intro', title, re.I):
        return 'course-information'
    if re.search(r'homework|作業|^HW\s*\d', title + ' ' + section, re.I):
        return 'assignment'
    if re.search(r'tutorial|教學|安裝', title, re.I):
        return 'tutorial'
    return 'lecture'

def build_catalog():
    html_path = ROOT / 'sources/pages/ml2026-spring.html'
    if html_path.exists():
        html = html_path.read_text(encoding='utf-8')
    else:
        html = fetch(ENTRY)[0].decode('utf-8', errors='replace')
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(html, encoding='utf-8')
    courses = discover_courses(html)
    videos, materials, playlists = {}, {}, {}
    id_urls = {}
    all_courses = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        loaded = list(pool.map(load_course, courses))
    for course, content in loaded:
        all_courses.append(course)
        if not content:
            print(f"COURSE {course['id']} {course['status']}", flush=True)
            continue
        soup = BeautifulSoup(content, 'html.parser')
        for el in soup.find_all(['nav', 'script', 'style']):
            el.decompose()
        for el in soup.find_all('footer'):
            if not (el.find_parent('section') and el.select_one('ul.buttons')):
                el.decompose()
        content_links = []
        for a in soup.find_all('a', href=True):
            url = urllib.parse.urljoin(course['url'], a['href'].strip())
            url = canonical_url(url.replace('http://speech.ee.ntu.edu.tw/', 'https://speech.ee.ntu.edu.tw/'))
            if not url.startswith(('https://', 'http://')):
                continue
            parent, context = anchor_context(a)
            section = section_for(a)
            title = anchor_title(a, context)
            footer = a.find_parent('footer')
            card = footer.find_parent('section') if footer else None
            header = card.find('header', recursive=False) if card else None
            homework = re.fullmatch(r'HW\s*(\d+)', header.get_text(' ', strip=True), re.I) if header else None
            if homework:
                title, section, parent, context = 'HW' + homework[1], 'Homework', card, card.get_text(' ', strip=True)
            occurrence = {'course_id': course['id'], 'section': section, 'title': title,
                          'anchor_text': a.get_text(' ', strip=True), 'context': context[:2400]}
            vid = video_id(url)
            path = urllib.parse.urlparse(url).path.lower()
            if vid:
                existing = videos.setdefault(vid, {'id': vid, 'video_id': vid, 'url': f'https://www.youtube.com/watch?v={vid}',
                   'title': title, 'kind': kind_for(title, section), 'languages': [], 'courses': [], 'occurrences': [],
                   'transcripts': [], 'status': 'indexed'})
                lang = language_for(a.get_text(' ', strip=True), context)
                if lang not in existing['languages']:
                    existing['languages'].append(lang)
                if course['id'] not in existing['courses']:
                    existing['courses'].append(course['id'])
                if GENERIC.fullmatch(existing['title'] or '') and not GENERIC.fullmatch(title or ''):
                    existing['title'] = title
                existing['occurrences'].append(occurrence)
                content_links.append((a, 'video', vid, parent))
            elif path.endswith(('.pdf', '.ppt', '.pptx', '.ipynb', '.py', '.zip')) or (homework and urllib.parse.urlparse(url).netloc in ('docs.google.com', 'drive.google.com')):
                if url not in materials:
                    match = re.search(r'/(ml|genai-ml|genai|mlds|dlhlp|la)/[^/]*?(20\d\d)', url, re.I)
                    prefix = match[1].lower() + match[2] if match else FAMILIES[course['family']] + str(course['year'])
                    stem = slug(Path(urllib.parse.unquote(urllib.parse.urlparse(url).path)).stem)
                    suffix = Path(path).suffix[1:]
                    if homework and not suffix:
                        suffix = 'slides' if 'docs.google.com/presentation/' in url else 'resource'
                        resource_id = f"{prefix}-hw{homework[1]}-slides"
                    else:
                        resource_id = f'{prefix}-{stem}' + ('' if suffix == 'pdf' else '-' + suffix)
                    if resource_id in id_urls and id_urls[resource_id] != url:
                        resource_id += '-' + suffix
                    n = 2
                    base_id = resource_id
                    while resource_id in id_urls and id_urls[resource_id] != url:
                        resource_id = base_id + '-' + str(n)
                        n += 1
                    id_urls[resource_id] = url
                    materials[url] = {'id': resource_id, 'url': url, 'title': title if not GENERIC.fullmatch(title or '') else stem,
                                      'kind': suffix, 'courses': [], 'occurrences': [], 'status': 'indexed'}
                item = materials[url]
                if course['id'] not in item['courses']:
                    item['courses'].append(course['id'])
                item['occurrences'].append(occurrence)
                content_links.append((a, 'material', item['id'], parent))
            elif 'youtube.com' in urllib.parse.urlparse(url).netloc and 'list=' in url:
                pid = urllib.parse.parse_qs(urllib.parse.urlparse(url).query).get('list', [''])[0]
                item = playlists.setdefault(pid, {'id': pid, 'url': f'https://www.youtube.com/playlist?list={pid}', 'title': title, 'courses': [], 'occurrences': [], 'status': 'indexed'})
                if course['id'] not in item['courses']:
                    item['courses'].append(course['id'])
                item['occurrences'].append(occurrence)
        for a, typ, identifier, parent in content_links:
            if typ == 'video':
                same = [ident for other_a, t, ident, other_parent in content_links if t == 'material' and other_parent is parent]
                occurrence = next((o for o in reversed(videos[identifier]['occurrences']) if o['course_id'] == course['id'] and o['anchor_text'] == a.get_text(' ', strip=True)), None)
                if occurrence and same:
                    occurrence['material_ids'] = list(dict.fromkeys(same))
                    occurrence['material_relation'] = 'same_source_row_or_list'
        print(f"COURSE {course['id']} {course['status']}", flush=True)
    old = read_json(CATALOG, {})
    old_materials = {canonical_url(x['url']): x for x in old.get('materials', [])}
    old_videos = {x['video_id']: x for x in old.get('videos', [])}
    for url, mat in materials.items():
        if url in old_materials:
            for key in ('local_path', 'text_path', 'page_count', 'slides', 'status', 'reason', 'bytes'):
                if key in old_materials[url]:
                    mat[key] = old_materials[url][key]
    for vid, item in videos.items():
        if vid in old_videos:
            for key in ('transcripts', 'youtube_title', 'duration', 'upload_date', 'subtitle_status'):
                if key in old_videos[vid]:
                    item[key] = old_videos[vid][key]
    catalog = {'schema_version': 1, 'generated_at': now(), 'scope': {'entry_url': ENTRY, 'method': 'Official course navigation and links; unique YouTube video IDs.',
                'channel_status': 'not_yet_enumerated', 'playlist_status': 'indexed_not_yet_expanded'},
               'courses': all_courses, 'videos': list(videos.values()), 'materials': list(materials.values()), 'playlists': list(playlists.values())}
    write_json(CATALOG, catalog)
    write_json(LOG, {'updated_at': now(), 'courses': [{'id': x['id'], 'status': x['status'], 'reason': x.get('reason')} for x in all_courses]})
    print(json.dumps({'courses': len(all_courses), 'videos': len(videos), 'materials': len(materials), 'playlists': len(playlists)}, ensure_ascii=False), flush=True)

def selected_priority(item):
    if item['kind'] != 'pdf':
        return False
    courses = item['courses']
    if any(x in courses for x in ('ml2026-spring', 'ml2025-spring', 'genai-ml2025-fall')):
        return True
    return 'ml2021-spring' in courses and bool(re.search(r'regression|overfit|critical|small|gradient|optimizer|classification|cnn|self_v7|attention|normal|seq2seq|lll|life|bert|intro|deep|auto|drl|tiny|meta', item['url'], re.I))

def download_pdf(item):
    try:
        target = ROOT / 'sources/pdf' / (item['id'] + '.pdf')
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            data, _, _ = fetch(item['url'], timeout=60)
            if not data.lstrip().startswith(b'%PDF'):
                raise ValueError('Response is not a PDF file')
            target.write_bytes(data)
        return {**item, 'status': 'downloaded', 'local_path': rel(target), 'bytes': target.stat().st_size}
    except Exception as e:
        return {**item, 'status': 'failed', 'reason': f'{type(e).__name__}: {e}'}

def process_pdf(item, render=True):
    import pymupdf as fitz
    from PIL import Image
    try:
        path = ROOT / item['local_path']
        doc = fitz.open(path)
        pages, slides = [], []
        output_dir = ROOT / 'assets/slides' / item['id']
        if render:
            output_dir.mkdir(parents=True, exist_ok=True)
        for i, page in enumerate(doc):
            pages.append({'page': i + 1, 'text': page.get_text('text')})
            if render:
                target = output_dir / f'page-{i+1:03d}.webp'
                if not target.exists():
                    scale = min(2.0, 1600 / page.rect.width)
                    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
                    image = Image.frombytes('RGB', [pix.width, pix.height], pix.samples)
                    image.save(target, 'WEBP', quality=88, method=4)
                slides.append({'page': i + 1, 'path': rel(target)})
        text_path = ROOT / 'sources/text' / (item['id'] + '.json')
        write_json(text_path, {'source_id': item['id'], 'url': item['url'], 'page_count': len(doc), 'pages': pages})
        result = {**item, 'status': 'ready', 'text_path': rel(text_path), 'page_count': len(doc)}
        if render:
            result['slides'] = slides
        return result
    except Exception as e:
        return {**item, 'status': 'processing_failed', 'reason': f'{type(e).__name__}: {e}'}

def acquire_pdfs(all_pdfs=False):
    catalog = read_json(CATALOG, {})
    chosen = [x for x in catalog['materials'] if x['kind'] == 'pdf' and (all_pdfs or selected_priority(x))]
    chosen.sort(key=lambda x: (0 if x['id'].startswith('ml2026-') else 1 if x['id'].startswith('ml2025-') else 2 if x['id'].startswith('genai-ml2025-') else 3, 1 if re.search(r'policy|hw\d|bonus|tutorial|judge', x['id']) else 0))
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for item in pool.map(download_pdf, chosen):
            results[item['url']] = item
            print(f"PDF {item['id']} {item['status']} {item.get('bytes', 0)}", flush=True)
    catalog['materials'] = [results.get(x['url'], x) for x in catalog['materials']]
    catalog['generated_at'] = now()
    write_json(CATALOG, catalog)
    for item in chosen:
        item = results[item['url']]
        if item['status'] in ('downloaded', 'ready'):
            results[item['url']] = process_pdf(item, render=False)
    catalog['materials'] = [results.get(x['url'], x) for x in catalog['materials']]
    write_json(CATALOG, catalog)
    print('ALL_TEXT_READY', flush=True)
    for item in chosen:
        item = results[item['url']]
        if item['status'] not in ('downloaded', 'ready'):
            continue
        result = process_pdf(item)
        results[item['url']] = result
        catalog['materials'] = [results.get(x['url'], x) for x in catalog['materials']]
        write_json(CATALOG, catalog)
        print(f"READY {result['id']} {result['status']} pages={result.get('page_count', 0)}", flush=True)
    log = read_json(LOG, {})
    log['updated_at'] = now()
    log['pdf'] = [{'id': x['id'], 'status': x['status'], 'page_count': x.get('page_count'), 'reason': x.get('reason')} for x in results.values()]
    write_json(LOG, log)


def parse_vtt(value):
    def seconds(t):
        fields = t.replace(',', '.').split(':')
        return sum(float(n) * (60 ** i) for i, n in enumerate(reversed(fields)))
    cues = []
    for block in re.split(r'\n\s*\n', value.replace('\r', '')):
        lines = block.strip().split('\n')
        for i, line in enumerate(lines):
            if '-->' not in line:
                continue
            left, right = line.split('-->', 1)
            text = re.sub(r'<[^>]+>', '', '\n'.join(lines[i+1:])).strip()
            if text:
                cues.append({'start': seconds(left.strip()), 'end': seconds(right.strip().split()[0]), 'text': text})
            break
    return cues

def acquire_transcripts(video_ids=None):
    import yt_dlp
    folder = ROOT / 'sources/transcripts'
    folder.mkdir(parents=True, exist_ok=True)
    catalog = read_json(CATALOG, {})
    preferred = ('ml2026-spring', 'ml2025-spring', 'genai-ml2025-fall')
    wanted_materials = ('ml2021-regression-v16', 'ml2021-overfit-v6', 'ml2021-small-gradient-v7', 'ml2021-optimizer-v4', 'ml2021-cnn-v4', 'ml2021-bert-v8', 'ml2021-drl-v5', 'ml2021-tiny-v7')
    chosen = [v for v in catalog['videos'] if (any(c in v['courses'] for c in preferred) or any(m in wanted_materials for o in v['occurrences'] for m in o.get('material_ids', []))) and v['kind'] == 'lecture']
    if video_ids is not None:
        wanted_ids = set(video_ids)
        chosen = [v for v in catalog['videos'] if v['video_id'] in wanted_ids]
    chosen.sort(key=lambda v: min([preferred.index(c) for c in v['courses'] if c in preferred] or [4]))
    index_path = folder / 'index.json'
    previous = read_json(index_path, {'videos': []})
    index = {x['video_id']: x for x in previous.get('videos', [])}
    requested_count = len(set(index) | {v['video_id'] for v in chosen})
    opts = {'skip_download': True, 'quiet': True, 'no_warnings': True, 'socket_timeout': 20,
            'retries': 0, 'extractor_retries': 0,
            'js_runtimes': {'deno': {'path': r'D:\TOBI-Windows-Downloader\tools\deno.exe'}}}
    print(f'TRANSCRIPT_TARGETS {len(chosen)}', flush=True)
    for video in chosen:
        vid = video['video_id']
        if index.get(vid, {}).get('status') == 'downloaded':
            continue
        try:
            meta_path = folder / (vid + '.metadata.json')
            if meta_path.exists():
                info = read_json(meta_path, {})
            else:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    raw = ydl.extract_info(video['url'], download=False)
                info = {k: raw.get(k) for k in ('id', 'title', 'duration', 'subtitles', 'automatic_captions')}
                write_json(meta_path, info)
            source_type, language, track = None, None, None
            preferred_languages = ('zh-TW', 'zh-Hant', 'zh', 'zh-Hans', 'zh-CN', 'en', 'en-US', 'en-US-orig')
            for source_key, typ in (('subtitles', 'creator'), ('automatic_captions', 'automatic')):
                source = info.get(source_key) or {}
                for lang in preferred_languages:
                    variants = source.get(lang, [])
                    chosen_track = next((t for t in variants if t.get('ext') == 'vtt'), None)
                    if chosen_track:
                        source_type, language, track = typ, lang, chosen_track
                        break
                if track:
                    break
            if not track:
                index[vid] = {'video_id': vid, 'url': video['url'], 'status': 'no_public_subtitle'}
            else:
                data, _, _ = fetch(track['url'])
                value = data.decode('utf-8-sig')
                if 'WEBVTT' not in value[:50]:
                    raise ValueError('Caption endpoint did not return WebVTT')
                cues = parse_vtt(value)
                if not cues:
                    raise ValueError('Downloaded WebVTT contains no caption cues')
                vtt_path = folder / f'{vid}.{language}.vtt'
                vtt_path.write_text(value, encoding='utf-8')
                json_path = folder / f'{vid}.{language}.json'
                result = {'video_id': vid, 'url': video['url'], 'title': info.get('title'), 'language': language,
                          'source_type': source_type, 'duration': info.get('duration'), 'cue_count': len(cues),
                          'first_caption': cues[0]['start'], 'last_caption': cues[-1]['end'], 'cues': cues}
                write_json(json_path, result)
                index[vid] = {k: result[k] for k in ('video_id', 'url', 'language', 'source_type', 'duration', 'cue_count', 'first_caption', 'last_caption')}
                index[vid].update({'status': 'downloaded', 'vtt_path': rel(vtt_path), 'json_path': rel(json_path)})
                print(f"SUB {vid} {language} {source_type} cues={len(cues)}", flush=True)
            write_json(index_path, {'updated_at': now(), 'requested': requested_count, 'videos': list(index.values())})
        except Exception as e:
            reason = f'{type(e).__name__}: {e}'
            index[vid] = {'video_id': vid, 'url': video['url'], 'status': 'failed', 'reason': reason}
            write_json(index_path, {'updated_at': now(), 'requested': requested_count, 'videos': list(index.values())})
            print(f'SUB_FAILED {vid} {reason}', flush=True)
            if any(token in reason.lower() for token in ('429', '403', 'sign in', 'not a bot', 'rate limit')):
                print('SUBTITLE_BATCH_STOPPED_ACCESS_RESPONSE', flush=True)
                break
        time.sleep(2)
    from merge_local_asr import merge_transcript_index
    merge_transcript_index(ROOT)

def canonical_url(url):
    p = urllib.parse.urlsplit(url)
    path = re.sub(r'/+', '/', urllib.parse.unquote(p.path))
    path = urllib.parse.quote(path, safe="/:@-._~!$&'()*+,;=")
    return urllib.parse.urlunsplit((p.scheme.lower(), p.netloc.lower(), path, p.query, ''))


def acquire_playlists():
    import yt_dlp
    catalog = read_json(CATALOG, {})
    opts = {'skip_download': True, 'extract_flat': 'in_playlist', 'quiet': True,
            'no_warnings': True, 'socket_timeout': 20, 'retries': 0,
            'extractor_retries': 0, 'ignoreerrors': False}
    for playlist in catalog.get('playlists', []):
        raw_path = ROOT / 'sources/pages' / ('playlist-' + playlist['id'] + '.json')
        try:
            if raw_path.exists():
                info = read_json(raw_path, {})
            else:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    raw = ydl.extract_info(playlist['url'], download=False)
                    info = ydl.sanitize_info(raw)
                if not isinstance(info, dict) or not info.get('entries'):
                    raise ValueError('Playlist extraction returned no public entries')
                write_json(raw_path, info)
            playlist.update({'status': 'expanded', 'raw_path': rel(raw_path),
                             'youtube_title': info.get('title'),
                             'entry_count': len(info.get('entries', [])), 'checked_at': now()})
            playlist.pop('reason', None)
            print(f"PLAYLIST {playlist['id']} entries={playlist['entry_count']}", flush=True)
        except Exception as e:
            playlist.update({'status': 'failed', 'reason': f'{type(e).__name__}: {e}', 'checked_at': now()})
            print(f"PLAYLIST_FAILED {playlist['id']} {playlist['reason']}", flush=True)
        write_json(CATALOG, catalog)
    enrich_catalog()


def merge_cached_playlists(catalog, videos):
    all_ids = set()
    for playlist in catalog.get('playlists', []):
        raw_path = ROOT / 'sources/pages' / ('playlist-' + playlist['id'] + '.json')
        if not raw_path.exists():
            continue
        data = read_json(raw_path, {})
        entries = data.get('entries', [])
        valid = [(pos, entry) for pos, entry in enumerate(entries, 1)
                 if isinstance(entry, dict) and re.fullmatch(r'[A-Za-z0-9_-]{11}', entry.get('id', ''))]
        if not valid:
            continue
        playlist.update({'status': 'expanded', 'raw_path': rel(raw_path),
                         'youtube_title': data.get('title'), 'entry_count': len(entries),
                         'video_count': len(valid), 'video_ids': [entry['id'] for _, entry in valid],
                         'declared_playlist_count': data.get('playlist_count')})
        playlist.pop('reason', None)
        for position, entry in valid:
            vid = entry['id']
            all_ids.add(vid)
            title = entry.get('title') or vid
            v = videos.setdefault(vid, {'id': vid, 'video_id': vid,
                'url': 'https://www.youtube.com/watch?v=' + vid, 'title': title,
                'kind': 'lecture', 'languages': ['unknown'], 'courses': [],
                'occurrences': [], 'transcripts': [], 'status': 'indexed'})
            if not v.get('youtube_title'):
                v['youtube_title'] = title
            if entry.get('duration') is not None and not v.get('duration'):
                v['duration'] = entry['duration']
            if entry.get('availability'):
                v['availability'] = entry['availability']
            if playlist['id'] not in v.setdefault('playlists', []):
                v['playlists'].append(playlist['id'])
            for course_id in playlist.get('courses', []):
                if course_id not in v['courses']:
                    v['courses'].append(course_id)
                occurrence = {'source': 'course-playlist', 'course_id': course_id,
                    'playlist_id': playlist['id'], 'playlist_url': playlist['url'],
                    'playlist_title': data.get('title') or playlist['title'],
                    'playlist_position': position, 'title': title}
                original = next((o for o in playlist.get('occurrences', [])
                                 if o.get('course_id') == course_id), {})
                for key in ('section', 'anchor_text', 'context'):
                    if key in original:
                        occurrence[key] = original[key]
                if not any(o.get('playlist_id') == playlist['id']
                           and o.get('course_id') == course_id
                           and o.get('playlist_position') == position for o in v['occurrences']):
                    v['occurrences'].append(occurrence)
    return all_ids


def enrich_catalog():
    catalog = read_json(CATALOG, {})
    from merge_local_asr import merge_material_metadata
    merge_material_metadata(ROOT, catalog)
    grouped = {}
    for mat in catalog['materials']:
        key = canonical_url(mat['url'])
        mat['url'] = key
        if key not in grouped:
            grouped[key] = mat
            continue
        previous = grouped[key]
        courses = list(dict.fromkeys(previous['courses'] + mat['courses']))
        occurrences = previous['occurrences'] + mat['occurrences']
        if mat.get('status') == 'ready':
            previous.update(mat)
        previous['courses'] = courses
        previous['occurrences'] = occurrences
    catalog['materials'] = list(grouped.values())
    by_url = {m['url']: m for m in catalog['materials']}
    for course in catalog['courses']:
        if not course.get('html_path'):
            continue
        soup = BeautifulSoup((ROOT/course['html_path']).read_text(encoding='utf-8'), 'html.parser')
        for a in soup.find_all('a', href=True):
            url = canonical_url(urllib.parse.urljoin(course['url'],a['href']).replace('http://speech.ee.ntu.edu.tw/','https://speech.ee.ntu.edu.tw/'))
            item = by_url.get(url)
            if not item:
                continue
            label = a.get_text(' ',strip=True)
            candidate = None
            li = a.find_parent('li')
            if li:
                raw = li.get_text(' ',strip=True)
                candidate = re.split(r'[:：]', raw, maxsplit=1)[0]
            if not candidate:
                row = a.find_parent('tr')
                if row:
                    cells = [x.get_text(' ',strip=True) for x in row.find_all(['td','th'],recursive=False)]
                    for value in cells[1:]:
                        if len(value)>3 and not re.fullmatch(r'[\d\s/.-]+',value) and not re.match(r'^(Kaggle|COOL)\s*:',value,re.I):
                            candidate=value
                            break
            if candidate and (not item.get('display_title') or len(candidate)<len(item['display_title'])):
                item['display_title']=re.sub(r'\s+',' ',candidate).strip()[:200]
    names = {'ml2021-regression-v16':'Introduction of ML/DL：模型、損失與梯度下降','ml2021-overfit-v6':'General Guide：模型診斷與一般化','ml2021-small-gradient-v7':'Critical Point、Mini-batch 與 Momentum','ml2021-optimizer-v4':'Adaptive Learning Rate 與 Adam','ml2021-classification-v2':'Classification：Softmax 與 Cross-entropy','ml2021-cnn-v4':'Convolutional Neural Network','ml2021-self-v7':'Self-Attention','ml2021-seq2seq-v9':'Sequence-to-Sequence 與 Transformer','ml2021-bert-v8':'Self-supervised Learning 與 BERT','ml2021-auto-v8':'Autoencoder','ml2021-drl-v5':'Deep Reinforcement Learning','ml2021-tiny-v7':'Network Compression','ml2021-meta-v3':'Meta Learning','ml2021-life-v2':'Life-long Learning','ml2022-validation':'Validation：模型選擇與驗證集','genai-ml2025-llm':'一堂課搞懂生成式人工智慧的基本原理','genai-ml2025-agent':'AI Agent','genai-ml2025-evaluation':'Evaluation：如何評估生成式人工智慧','genai-ml2025-basicml':'機器學習基本原理','genai-ml2025-trainingtip':'機器學習模型訓練技巧','genai-ml2025-llmtraining':'語言模型訓練','genai-ml2025-post':'Post-Training','genai-ml2025-generation':'影像生成：Diffusion 與 Flow Matching','genai-ml2025-speechllm':'語音與大型語言模型'}
    for m in catalog['materials']:
        if m['id'] in names: m['display_title']=names[m['id']]
        elif not m.get('display_title'): m['display_title']=m['title'] if not GENERIC.fullmatch(m.get('title','')) else m['id']
        local=ROOT/'sources/pdf'/(m['id']+'.pdf')
        if m['kind']=='pdf' and local.exists() and m.get('status')!='ready':
            m.update(process_pdf({**m,'local_path':rel(local),'bytes':local.stat().st_size}))
    channel = read_json(ROOT/'sources/pages/channel-videos.json', {})
    videos = {v['video_id']:v for v in catalog['videos']}
    official_ids = {v['video_id'] for v in catalog['videos'] if any(o.get('course_id') and o.get('source') != 'course-playlist' for o in v.get('occurrences', []))}
    for entry in channel.get('entries',[]):
        vid=entry.get('id')
        if not vid or not re.fullmatch(r'[A-Za-z0-9_-]{11}',vid): continue
        v=videos.setdefault(vid, {'id':vid,'video_id':vid,'url':'https://www.youtube.com/watch?v='+vid,'title':entry.get('title',''),'kind':'lecture','languages':['unknown'],'courses':[],'occurrences':[],'transcripts':[],'status':'indexed'})
        v['youtube_title']=entry.get('title')
        v['duration']=entry.get('duration')
        v['channel_listed']=True
        if not any(o.get('source')=='channel-videos-tab' for o in v['occurrences']):
            v['occurrences'].append({'source':'channel-videos-tab','url':'https://www.youtube.com/@HungyiLeeNTU/videos','title':entry.get('title')})
    playlist_ids = merge_cached_playlists(catalog, videos)
    from merge_local_asr import merge_transcript_index, transcript_records, transcript_stats
    trans=merge_transcript_index(ROOT)
    text_stats=transcript_stats(trans)
    for record in trans.get('videos',[]):
        v=videos.get(record['video_id'])
        if not v: continue
        v['subtitle_status']=record['status']
        v['transcripts']=transcript_records(record)
        meta=read_json(ROOT/'sources/transcripts'/(record['video_id']+'.metadata.json'),{})
        if meta.get('title') or record.get('title'): v['youtube_title']=meta.get('title') or record['title']
        if meta.get('duration') or record.get('duration'): v['duration']=meta.get('duration') or record['duration']
    catalog['videos']=list(videos.values())
    catalog['scope'].update({'transcript_local_asr': text_stats['local_asr_completed'], 'transcript_local_asr_reviewed': text_stats['local_asr_reviewed'], 'transcript_available': text_stats['available']})
    catalog['scope'].update({'channel_status':'videos_tab_enumerated','channel_url':'https://www.youtube.com/@HungyiLeeNTU/videos','channel_entries':len(channel.get('entries',[])),'official_direct_video_ids':len(official_ids),'unique_video_ids':len(videos),'transcript_requested':trans.get('requested',0),'transcript_downloaded':sum(x['status']=='downloaded' for x in trans.get('videos',[])),'coverage_note':f"官方導覽中的 {len(catalog['courses'])} 門課程頁面，加上 YouTube 頻道 Videos 分頁；課程播放清單已展開 {sum(p.get('status') == 'expanded' for p in catalog.get('playlists', []))}/{len(catalog.get('playlists', []))} 個。"})
    expanded_count = sum(p.get('status') == 'expanded' for p in catalog.get('playlists', []))
    catalog['scope'].update({'playlist_status': 'expanded' if expanded_count == len(catalog.get('playlists', [])) else 'partial',
                             'playlists_expanded': expanded_count,
                             'playlist_entries': sum(p.get('video_count', 0) for p in catalog.get('playlists', [])),
                             'playlist_unique_video_ids': len(playlist_ids),
                             'official_course_video_ids': len(official_ids | playlist_ids)})
    from audit_sources import update_source_index
    outline = update_source_index(catalog)
    expanded_count = sum(p.get('status') == 'expanded' for p in catalog.get('playlists', []))
    catalog['scope'].update({'playlists_expanded': expanded_count, 'coverage_note': f"官方導覽中的 {len(catalog['courses'])} 門課程頁面，加上 YouTube 頻道 Videos 分頁；課程播放清單已展開 {expanded_count}/{len(catalog.get('playlists', []))} 個。"})
    catalog['generated_at']=now()
    write_json(CATALOG,catalog)
    log=read_json(LOG,{})
    log['updated_at']=now()
    log['pdf']=[{'id':m['id'],'url':m['url'],'status':m['status'],'page_count':m.get('page_count'),'reason':m.get('reason')} for m in catalog['materials'] if m['kind']=='pdf' and m['status']!='indexed']
    log['transcripts']=text_stats
    log['channel']={'status':'videos_tab_enumerated','entries':len(channel.get('entries',[])),'raw_path':'sources/pages/channel-videos.json'}
    log['playlists'] = [{k: p[k] for k in ('id', 'url', 'youtube_title', 'status', 'raw_path', 'entry_count', 'video_count', 'reason') if k in p} for p in catalog.get('playlists', [])]
    log['coverage'] = dict(catalog['scope'])

    log['outline'] = outline['summary']
    log['source_gaps'] = outline['gaps']
    write_json(LOG,log)
    print(json.dumps({'courses':len(catalog['courses']),'videos':len(videos),'materials':len(catalog['materials']),'pdf_ready':sum(m['kind']=='pdf' and m['status']=='ready' for m in catalog['materials']),'subtitle_downloaded':log['transcripts']['downloaded']},ensure_ascii=False),flush=True)

if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser()
    parser.add_argument('--catalog', action='store_true')
    parser.add_argument('--pdf-priority', action='store_true')
    parser.add_argument('--pdf-all', action='store_true')
    parser.add_argument('--transcripts', action='store_true')
    parser.add_argument('--enrich', action='store_true')
    parser.add_argument('--playlists', action='store_true')
    args = parser.parse_args()
    if args.catalog:
        build_catalog()
        enrich_catalog()
    if args.pdf_priority or args.pdf_all:
        acquire_pdfs(all_pdfs=args.pdf_all)

    if args.transcripts:
        acquire_transcripts()

    if args.playlists:
        acquire_playlists()

    if args.enrich and not args.catalog and not args.playlists:
        enrich_catalog()
