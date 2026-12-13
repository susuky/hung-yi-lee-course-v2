"""Verify coverage accounting without changing the shared built site."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_progress import build_progress

with tempfile.TemporaryDirectory(prefix='hylee-progress-') as directory:
    root = Path(directory)
    (root / 'sources/production').mkdir(parents=True)
    (root / 'assets/frames').mkdir(parents=True)
    (root / 'sources/full.txt').write_text('Read source fixture', encoding='utf-8')
    (root / 'assets/frames/a.webp').write_bytes(b'fixture')
    (root / 'assets/frames/b.webp').write_bytes(b'fixture')
    courses = [
        {'id': 'a2026', 'title': 'Course A', 'year': 2026},
        {'id': 'b2025', 'title': 'Course B', 'year': 2025},
    ]
    videos = [
        {'id': 'AAAAAAAAAAA', 'courses': ['a2026', 'b2025'], 'title': 'Lecture', 'transcripts': [{'json_path': 'sources/full.txt'}]},
        {'id': 'BBBBBBBBBBB', 'courses': ['a2026'], 'title': 'TA Tutorial Homework 1', 'kind': 'assignment'},
        {'id': 'CCCCCCCCCCC', 'courses': ['b2025'], 'title': 'Download only', 'transcripts': [{'json_path': 'sources/full.txt'}]},
    ]
    catalog = {'courses': courses, 'videos': videos, 'materials': []}
    lesson = {'id': 'lesson-a', 'status': 'ready', 'sources': [{'url': 'https://youtube.com/watch?v=AAAAAAAAAAA'}],
              'sections': [{'id': 'fixture-section', 'html': '<img src="assets/frames/a.webp">'}]}
    complete = {'status': 'complete', 'lesson_ids': ['lesson-a'],
                'source_read': {'complete': True, 'path': 'sources/full.txt', 'method': 'transcript', 'range': 'full'},
                'frames': [{'path': 'assets/frames/a.webp', 'seconds': 12}], 'reviewed': True}
    path = root / 'sources/production/fixture.json'
    path.write_text(json.dumps({'videos': {'AAAAAAAAAAA': complete}}), encoding='utf-8')
    outline = {'items': [
        {'id': 'a-hw1', 'course_id': 'a2026', 'kind': 'assignment', 'title': 'Homework 1',
         'video_ids': ['BBBBBBBBBBB'], 'availability': 'linked', 'links': []},
        {'id': 'b-hw1', 'course_id': 'b2025', 'kind': 'assignment', 'title': 'Homework 1',
         'video_ids': [], 'availability': 'no-public-link', 'links': []},
    ]}
    (root / 'sources/course-outline.json').write_text(json.dumps(outline), encoding='utf-8')
    result = build_progress(root, catalog, [lesson])
    assert result['summary']['total'] == 3
    assert result['summary']['complete'] == 1
    assert result['summary']['remaining'] == 2
    assert sum(course['videos']['total'] for course in result['courses']) == 4
    assert all(course['videos']['total'] == 2 for course in result['courses'])
    row = {item['id']: item for item in result['videos']}
    assert row['CCCCCCCCCCC']['status'] == 'pending', 'Downloaded source must stay pending'
    assert row['CCCCCCCCCCC']['subtitle_available'] is True
    assert set(row['BBBBBBBBBBB']['categories']) == {'tutorial', 'assignment'}
    assert len(result['items']) == 2 and result['items'][1]['availability'] == 'no-public-link'
    assert result['warnings'] == []
    outline['items'][0]['links'] = [{'url': 'https://colab.research.google.com/drive/example', 'title': '作業程式'}]
    (root / 'sources/course-outline.json').write_text(json.dumps(outline), encoding='utf-8')
    code_links = {'items': [
        {'source': 'pdf-annotation', 'kind': 'notebook', 'url': 'https://colab.research.google.com/drive/example', 'label': 'Colab', 'outline_item_ids': ['a-hw1'], 'page': 2},
        {'source': 'pdf-annotation', 'kind': 'code-repository', 'url': 'https://github.com/course/homework', 'label': 'https://github.com/course/homework', 'outline_item_ids': ['a-hw1'], 'page': 3},
        {'source': 'pdf-annotation', 'kind': 'code-repository', 'url': 'https://github.com/course/homework', 'label': 'Code', 'outline_item_ids': ['a-hw1'], 'page': 5},
        {'source': 'course-outline', 'kind': 'dataset', 'url': 'https://example.org/unrelated', 'outline_item_ids': ['b-hw1']},
    ]}
    (root / 'sources/assignment-code-links.json').write_text(json.dumps(code_links), encoding='utf-8')
    result = build_progress(root, catalog, [lesson])
    assignment_rows = {item['id']: item for item in result['items']}
    assert [link['url'] for link in assignment_rows['a-hw1']['links']] == ['https://colab.research.google.com/drive/example', 'https://github.com/course/homework']
    assert assignment_rows['a-hw1']['links'][1]['title'] == 'GitHub · course/homework'
    assert assignment_rows['a-hw1']['links'][1]['page'] == 3
    assert assignment_rows['b-hw1']['links'] == []
    assert result['summary']['total'] == 3 and result['summary']['complete'] == 1
    (root / 'sources/asr.json').write_text(json.dumps({'complete': True}), encoding='utf-8')
    videos[2]['transcripts'] = [{'source_type': 'local_asr', 'status': 'transcribed', 'json_path': 'sources/asr.json'}]
    videos[2]['subtitle_status'] = 'no_public_subtitle'
    result = build_progress(root, catalog, [lesson])
    asr_row = next(item for item in result['videos'] if item['id'] == 'CCCCCCCCCCC')
    assert asr_row['local_asr_available'] is True and asr_row['subtitle_available'] is False
    assert asr_row['status'] == 'pending' and asr_row['source_complete'] is False
    videos[2]['transcripts'].append({'source_type': 'creator', 'json_path': 'sources/full.txt'})
    result = build_progress(root, catalog, [lesson])
    asr_row = next(item for item in result['videos'] if item['id'] == 'CCCCCCCCCCC')
    assert asr_row['local_asr_available'] is True and asr_row['subtitle_available'] is True
    complete['frames'] = [{'path': 'assets/frames/b.webp', 'seconds': 12}]
    path.write_text(json.dumps({'videos': {'AAAAAAAAAAA': complete}}), encoding='utf-8')
    result = build_progress(root, catalog, [lesson])
    row = next(item for item in result['videos'] if item['id'] == 'AAAAAAAAAAA')
    assert row['status'] == 'partial' and row['frame_count'] == 0
    assert result['summary']['complete'] == 0 and result['warnings']
    complete['frames'] = [{'path': 'assets/frames/a.webp', 'seconds': 12}]
    complete['source_read']['complete'] = False
    path.write_text(json.dumps({'videos': {'AAAAAAAAAAA': complete}}), encoding='utf-8')
    result = build_progress(root, catalog, [lesson])
    assert next(item for item in result['videos'] if item['id'] == 'AAAAAAAAAAA')['status'] == 'partial'
    path.write_text(json.dumps({'videos': {}}), encoding='utf-8')
    result = build_progress(root, catalog, [lesson])
    assert next(item for item in result['videos'] if item['id'] == 'AAAAAAAAAAA')['status'] == 'partial'
    catalog['videos'].append(dict(videos[0]))
    try:
        build_progress(root, catalog, [lesson])
    except ValueError as error:
        assert 'Duplicate video' in str(error)
    else:
        raise AssertionError('Duplicate video must fail instead of inflating total')
    catalog['videos'].pop()
    catalog['legacy_videos'] = [{'id': 'legacy-a-1', 'url': 'https://example.org/lesson.mp4', 'title': 'Original recording', 'courses': ['a2026', 'b2025'], 'media_type': 'legacy-video'}]
    result = build_progress(root, catalog, [lesson])
    assert result['summary']['total'] == 4 and result['summary']['legacy_total'] == 1 and result['summary']['youtube_total'] == 3
    assert 'legacy-video' in next(row for row in result['videos'] if row['id'] == 'legacy-a-1')['categories']
    catalog['legacy_videos'].append({**catalog['legacy_videos'][0], 'id': 'legacy-a-2'})
    try:
        build_progress(root, catalog, [lesson])
    except ValueError as error:
        assert 'Duplicate legacy video URL' in str(error)
    else:
        raise AssertionError('Duplicate legacy URLs must fail instead of inflating total')
print(json.dumps({'ok': True, 'checks': [
    'Unique video total with cross-year memberships',
    'Download-only source stays pending',
    'Local ASR and public subtitles remain separate; transcription alone stays pending',
    'Read-ready illustrated lesson and complete source required for completion',
    'Frames must appear in linked ready lessons',
    'Missing source review downgrades completion',
    'Referenced topic lesson is partial by default',
    'TA/homework overlap and homework without public links retained',
    'Official PDF resources merge into the matching outline item, deduplicated by URL',
    'Duplicate video rejected',
    'Legacy recordings included once with explicit media subtotal',
    'Duplicate legacy URLs rejected',
]}, ensure_ascii=False))
