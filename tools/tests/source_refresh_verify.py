"""Read-only source refresh regression plus temporary course-page updates."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = (Path(__file__).resolve().parents[2] / 'course')
sys.path[:0] = [str(ROOT.parent / '.venv/Lib/site-packages'), str(ROOT.parent / 'tools')]
import audit_sources as audit


def capture_refresh(catalog, previous=None):
    captured = {}
    read_json = audit.read_json

    def read(path, default):
        if previous is not None and path == audit.ROOT / 'sources/course-outline.json':
            return copy.deepcopy(previous)
        return read_json(path, default)

    def capture(path, data):
        captured[Path(path).name] = copy.deepcopy(data)

    with patch.object(audit, 'write_json', capture), patch.object(audit, 'read_json', read):
        with contextlib.redirect_stdout(io.StringIO()):
            audit.update_source_index(catalog)
    return captured['course-outline.json']


def assert_preserved(previous, current):
    old_items = {item['id']: item for item in previous['items']}
    new_items = {item['id']: item for item in current['items']}
    assert len(new_items) == len(current['items']), 'generated item IDs remain unique'
    assert old_items.keys() <= new_items.keys(), 'existing outline IDs are retained'
    authored = ('lesson_ids', 'entry_lesson_ids', 'lesson_sections', 'primary_lesson_id', 'reading_records',
                'material_mapping', 'source_audit', 'source_reading', 'original_schedule_columns',
                'source_chain', 'production_required', 'production_note')
    for item_id, old in old_items.items():
        new = new_items[item_id]
        for key in ('date', 'number'):
            if old.get(key):
                assert new.get(key), (item_id, key, 'blank parser output must retain known information')
        for key in authored:
            if key in old:
                assert new.get(key) == old[key], (item_id, key)
        for link in old.get('links', []):
            if 'lesson_ids' in link:
                fields = ('lesson_ids', 'lesson_sections', 'title', 'role', 'column')
                assert any(candidate.get('url') == link.get('url') and
                           all(candidate.get(key) == link[key] for key in fields if key in link)
                           for candidate in new.get('links', [])), (item_id, 'authored link fields')
    return old_items, new_items


def verify_actual_catalog():
    previous = json.loads((ROOT / 'sources/course-outline.json').read_text(encoding='utf-8'))
    original_catalog = json.loads((ROOT / 'sources/catalog.json').read_text(encoding='utf-8'))
    catalog = copy.deepcopy(original_catalog)
    refreshed = capture_refresh(catalog, previous)
    old_items, new_items = assert_preserved(previous, refreshed)
    old_materials = {item['id']: item for item in original_catalog['materials']}
    new_materials = {item['id']: item for item in catalog['materials']}
    assert old_materials.keys() <= new_materials.keys(), 'same-URL material records retain every ID'
    assert len(new_materials) == len(catalog['materials']), 'new material IDs remain unique'
    for item_id, old in old_materials.items():
        new = new_materials[item_id]
        for key in ('url', 'lesson_ids', 'local_path', 'pdf_path', 'pptx_path', 'source_read'):
            if key in old:
                assert new.get(key) == old[key], (item_id, key)
    for item_id, old in old_items.items():
        for correction in old.get('source_link_corrections', []):
            wrong, right = correction.get('original_video_id'), correction.get('correct_video_id')
            if wrong and right:
                assert right in new_items[item_id]['video_ids'] and wrong not in new_items[item_id]['video_ids'], (item_id, 'authored source correction')
                old_video = next(video for video in original_catalog['videos'] if video['video_id'] == wrong)
                new_video = next(video for video in catalog['videos'] if video['video_id'] == wrong)
                old_refs = {occurrence.get('outline_id') for occurrence in old_video.get('occurrences', [])}
                new_refs = {occurrence.get('outline_id') for occurrence in new_video.get('occurrences', [])}
                assert item_id not in new_refs - old_refs, (item_id, 'wrong source occurrence restored')
    assert new_items['ml2019-spring-t01-r016']['lesson_sections']['transformer-2019'] == 'why'
    assert 'ml2019-spring-original-r015-tutorial' in new_items
    assert all('la2019-fall-hw' + str(number) in new_items for number in range(1, 7))
    for course_id in ('la2021-fall', 'la2022-fall', 'la2023-fall'):
        assert {item['id'] for item in old_items.values() if item['course_id'] == course_id} == {
            item['id'] for item in new_items.values() if item['course_id'] == course_id
        }, (course_id, 'unchanged page must not create legends or duplicate segments')
    assert not any(item['id'] not in old_items and 'QW6uINn7uGk' in item['video_ids']
                   for item in new_items.values()), 'restored subtitle retains the existing parent entry'
    expected_topics = {
        'zzbr1h9sF54':'Tips for Training: Batch and Momentum',
        'HYUXEeh3kwY':'Tips for Training: Adaptive Learning Rate',
        'O2VkP8dJ5FE':'Loss Function: Classification'
    }
    for video_id, title in expected_topics.items():
        assert any(item['course_id'] == 'ml2021-spring' and item['source_title'] == title and
                   video_id in item['video_ids'] for item in new_items.values()), ('complete source subtitle', title)
    for old in old_items.values():
        if old['course_id'] != 'ml2019-spring':
            continue
        for link in old.get('links', []):
            if 'lesson_ids' in link and link.get('role') == 'assignment':
                matches = [candidate for candidate in new_items[old['id']]['links'] if candidate['url'] == link['url']]
                assert len(matches) == 1, (old['id'], 'curated assignment link is not duplicated')
                assert matches[0]['lesson_ids'] == link['lesson_ids']
                assert matches[0].get('lesson_sections') == link.get('lesson_sections')
    repeated = capture_refresh(catalog, refreshed)
    _, repeated_items = assert_preserved(refreshed, repeated)
    assert new_items.keys() == repeated_items.keys(), 'unchanged pages do not create more outline IDs'
    assert new_materials.keys() == {item['id'] for item in catalog['materials']}, 'unchanged sources do not create more material IDs'
    return {
        'original_outline_items': len(old_items),
        'refreshed_outline_items': len(new_items),
        'new_outline_items': [{'id':item_id, 'title':item['title']}
                              for item_id, item in new_items.items() if item_id not in old_items],
        'retained_section_mappings': sum(bool(item.get('lesson_sections')) for item in old_items.values()),
        'original_material_ids': len(old_materials),
        'refreshed_material_ids': len(new_materials),
        'materials_without_occurrences': sum('occurrences' not in item for item in original_catalog['materials'])
    }


def course_page(rows):
    rendered = []
    for date, title, pdf, video in rows:
        video_link = '<a href="https://www.youtube.com/watch?v=' + video + '">video</a>' if video else ''
        rendered.append('<tr><td>' + date + '</td><td>' + title + '</td><td><a href="' + pdf + '">pdf</a>' + video_link + '</td></tr>')
    return '<html><body><h2>Syllabus</h2><table><tr><th>Date</th><th>Topic</th><th>Material</th></tr>' + ''.join(rendered) + '</table></body></html>'


def verify_changed_course():
    with tempfile.TemporaryDirectory(prefix='source-refresh-regression-') as directory:
        root = Path(directory)
        page = root / 'sources/pages/course.html'
        page.parent.mkdir(parents=True)
        row_a = ('3/01', 'Topic A', 'https://example.org/a.pdf', 'AAAAAAAAAAA')
        row_b = ('3/08', 'Topic B', 'https://example.org/b.pdf', 'BBBBBBBBBBB')
        page.write_text(course_page([row_a, row_b]), encoding='utf-8')
        course = {'id':'sample2026-spring', 'title':'Sample course', 'family':'Machine Learning',
                  'year':2026, 'term':'spring', 'url':'https://example.org/course', 'status':'indexed',
                  'html_path':'sources/pages/course.html'}
        catalog = {'courses':[course], 'videos':[], 'materials':[
            {'id':'a-source', 'url':row_a[2], 'title':'Topic A slides', 'kind':'pdf', 'courses':[course['id']], 'lesson_ids':['lesson-a']},
            {'id':'a-historical-source', 'url':row_a[2], 'title':'Historical A slides', 'kind':'pdf', 'courses':['sample2025-spring'], 'lesson_ids':['historical-lesson']},
            {'id':'b-source', 'url':row_b[2], 'title':'Topic B slides', 'kind':'pdf', 'courses':[course['id']]}
        ], 'playlists':[], 'legacy_videos':[], 'scope':{}}
        with patch.object(audit, 'ROOT', root):
            initial = capture_refresh(catalog, {'items':[]})
            by_title = {item['title']: item for item in initial['items']}
            a_id, b_id = by_title['Topic A']['id'], by_title['Topic B']['id']
            for item, lesson, section in [(by_title['Topic A'], 'lesson-a', 'original-a'),
                                          (by_title['Topic B'], 'lesson-b', 'original-b')]:
                item['lesson_ids'] = [lesson, 'shared-supplement']
                item['entry_lesson_ids'] = [lesson]
                item['lesson_sections'] = {lesson:section}
                item['source_audit'] = {'read_complete':True}
                item['links'][0]['lesson_ids'] = [lesson]
            by_title['Topic A']['links'][0].update({
                'title':'HW1: Topic A assignment', 'role':'assignment', 'column':'作業公告'
            })
            by_title['Topic A']['links'][1].update({
                'title':'HW6: Unmapped assignment', 'role':'assignment', 'column':'作業公告', 'lesson_ids':[]
            })
            by_title['Topic A']['links'].append({
                'url':'https://github.com/example/hw8', 'title':'HW8: Compression', 'kind':'code',
                'column':'作業公告', 'role':'assignment', 'lesson_ids':['lesson-a'],
                'lesson_sections':{'lesson-a':'homework-task'}
            })
            manual = {
                'id':'sample-manual-tutorial', 'course_id':course['id'], 'title':'Original manual tutorial',
                'section':'Tutorial', 'kind':'tutorial', 'categories':['tutorial'], 'number':'TA1', 'date':'',
                'source_url':'https://example.org/archive', 'links':[{'url':'https://example.org/manual.pdf', 'title':'Original tutorial', 'kind':'slides'}],
                'video_ids':[], 'material_ids':[], 'legacy_video_urls':[], 'availability':'linked',
                'lesson_ids':['manual-lesson'], 'lesson_sections':{'manual-lesson':'manual-section'}
            }
            by_title['Topic A']['title'] = 'Authored Topic A'
            by_title['Topic A']['number'] = 'Week 1'
            initial['items'].append(manual)
            unchanged = capture_refresh(catalog, initial)
            _, unchanged_items = assert_preserved(initial, unchanged)
            assert len(unchanged_items[a_id]['links']) == 3, 'curated columns do not duplicate source links'
            assert unchanged_items[a_id]['links'][1]['lesson_ids'] == [], 'explicit empty mapping stays empty'
            assert unchanged_items[a_id]['links'][2]['lesson_sections'] == {'lesson-a':'homework-task'}
            assert {item['id'] for item in unchanged['items']} == {a_id, b_id, manual['id']}
            page.write_text(course_page([row_a, row_b]).replace('<th>Date</th>', '<th>When</th>'), encoding='utf-8')
            blank_fields = capture_refresh(catalog, unchanged)
            _, blank_items = assert_preserved(unchanged, blank_fields)
            assert blank_items[a_id]['date'] == '3/01'
            assert blank_items[a_id]['number'] == 'Week 1'
            unchanged = blank_fields

            # New content uses the same date as A and takes its former row number.
            # A's exact source match must be reserved before any date-only match.
            inserted = ('3/01', 'New topic', 'https://example.org/new.pdf', 'CCCCCCCCCCC')
            page.write_text(course_page([inserted, row_a, row_b]), encoding='utf-8')
            shifted = capture_refresh(catalog, unchanged)
            _, shifted_items = assert_preserved(unchanged, shifted)
            assert shifted_items[a_id]['title'] == 'Authored Topic A'
            assert shifted_items[a_id]['source_title'] == 'Topic A'
            assert shifted_items[b_id]['title'] == 'Topic B'
            assert shifted_items[a_id]['source_position']['row'] == 3
            assert shifted_items[b_id]['source_position']['row'] == 4
            new_item = next(item for item in shifted['items'] if item['title'] == 'New topic')
            assert new_item['id'] not in {a_id, b_id, manual['id']}
            assert new_item['material_ids'], 'new lecture PDFs enter the catalog'
            assert not new_item.get('lesson_sections'), 'new source does not inherit another topic mapping'
            assert not new_item.get('entry_lesson_ids'), 'new source does not inherit another topic entry'
            for vid, expected in [('AAAAAAAAAAA', a_id), ('BBBBBBBBBBB', b_id), ('CCCCCCCCCCC', new_item['id'])]:
                video = next(video for video in catalog['videos'] if video['video_id'] == vid)
                assert {occurrence['outline_id'] for occurrence in video['occurrences']} == {expected}, (vid, 'source occurrence points to stable item')

            # B changes both its displayed title and source URL while retaining
            # its course date; its authored reading route belongs to the same item.
            updated_b = ('3/08', 'Topic B revised', 'https://example.org/b-v2.pdf', '')
            page.write_text(course_page([inserted, row_a, updated_b]), encoding='utf-8')
            updated = capture_refresh(catalog, shifted)
            _, updated_items = assert_preserved(shifted, updated)
            assert updated_items[b_id]['title'] == 'Topic B revised'
            assert any(link['url'] == updated_b[2] for link in updated_items[b_id]['links'])
            assert updated_items[b_id]['lesson_sections'] == {'lesson-b':'original-b'}
            row_a_new_date = ('3/02', *row_a[1:])
            page.write_text(course_page([inserted, row_a_new_date, updated_b]), encoding='utf-8')
            dated = capture_refresh(catalog, updated)
            _, dated_items = assert_preserved(updated, dated)
            assert dated_items[a_id]['date'] == '3/02', 'a nonempty official date updates the retained item'
            updated, updated_items = dated, dated_items
            repeated = capture_refresh(catalog, updated)
            _, repeated_items = assert_preserved(updated, repeated)
            assert updated_items.keys() == repeated_items.keys()
            material_ids = {material['id'] for material in catalog['materials']}
            assert {'a-source','a-historical-source','b-source'} <= material_ids
            assert len(material_ids) == len(catalog['materials'])
            assert next(material for material in catalog['materials'] if material['id'] == 'a-historical-source')['lesson_ids'] == ['historical-lesson']
    return ['unchanged course keeps authored and manual entries',
            'canonical lesson entries remain distinct from shared source associations after refresh and insertion',
            'curated link titles, roles, columns, empty mappings and manual homework links survive refresh',
            'inserting a same-date row preserves original IDs, chapter maps and source occurrences',
            'updated title and URL retain the existing dated course item',
            'new source materials receive distinct IDs and repeated refresh is stable',
            'blank dates and numbers retain known values; nonempty official dates update them',
            'same-URL cross-year materials remain separate']


def verify_segment_updates():
    """Keep same-title segments distinct by video start, PDF page and labels."""
    with tempfile.TemporaryDirectory(prefix='source-segments-regression-') as directory:
        root = Path(directory)
        page = root / 'sources/pages/course.html'
        page.parent.mkdir(parents=True)
        rows = [
            ('3/01', 'Determinant of 2x2 and 3x3 matrices', 'https://example.org/det.pdf#page=6', 'AI7xMVBZiQs&t=747'),
            ('3/01', 'Determinant of 2x2 and 3x3 matrices', 'https://example.org/det.pdf#page=7', 'AI7xMVBZiQs&t=876'),
            ('3/08', 'Worksheet discussion', 'https://example.org/exercise.pdf#page=3', ''),
            ('3/08', 'Worksheet discussion', 'https://example.org/exercise.pdf#page=4', '')
        ]
        page.write_text(course_page(rows), encoding='utf-8')
        course = {'id':'segments2026-spring', 'title':'Segmented course', 'family':'Linear Algebra',
                  'year':2026, 'term':'spring', 'url':'https://example.org/course', 'status':'indexed',
                  'html_path':'sources/pages/course.html'}
        catalog = {'courses':[course], 'videos':[], 'materials':[], 'playlists':[], 'legacy_videos':[], 'scope':{}}
        with patch.object(audit, 'ROOT', root):
            initial = capture_refresh(catalog, {'items':[]})
            originals = initial['items']
            assert len(originals) == 4
            for index, item in enumerate(originals):
                item['lesson_sections'] = {'long-lesson':'section-' + str(index)}
            # A verified extra source must not stop the official row matching.
            originals[0]['links'].append({'url':'https://example.org/extra.pdf', 'title':'Verified extra source',
                                           'kind':'slides', 'lesson_ids':['long-lesson']})
            inserted_video = ('3/01', rows[0][1], rows[0][2], 'AI7xMVBZiQs&t=666')
            inserted_pdf = ('3/08', rows[2][1], 'https://example.org/exercise.pdf#page=2', '')
            page.write_text(course_page([inserted_video, *rows[:2], inserted_pdf, *rows[2:]]), encoding='utf-8')
            shifted = capture_refresh(catalog, initial)
            old_items, shifted_items = assert_preserved(initial, shifted)
            assert len(shifted_items) == 6
            for index, old in enumerate(originals):
                current = shifted_items[old['id']]
                assert audit.outline_link_urls(old) == audit.outline_link_urls(current)
                assert current['lesson_sections'] == {'long-lesson':'section-' + str(index)}
            added = [item for item in shifted['items'] if item['id'] not in old_items]
            assert len(added) == 2 and all(not item.get('lesson_sections') for item in added)
            video = next(video for video in catalog['videos'] if video['video_id'] == 'AI7xMVBZiQs')
            assert len({occurrence['outline_id'] for occurrence in video['occurrences']}) == 3
            repeated = capture_refresh(catalog, shifted)
            assert {item['id'] for item in repeated['items']} == shifted_items.keys()

            # Some official entries distinguish segments only in anchor text.
            label_page = course_page([rows[0], rows[0]]).replace('>video</a>', '>44-3</a>', 1)
            label_page = label_page.replace('>video</a>', '>44-4</a>', 1)
            page.write_text(label_page, encoding='utf-8')
            labeled = capture_refresh(copy.deepcopy(catalog), {'items':[]})
            by_label = {next(link['title'] for link in item['links'] if link['kind'] == 'video'):item['id']
                        for item in labeled['items']}
            inserted = course_page([rows[0]]).split('</tr>', 1)[1].split('</table>', 1)[0]
            inserted = inserted.replace('>video</a>', '>44-new</a>')
            page.write_text(label_page.replace('</tr>', '</tr>' + inserted, 1), encoding='utf-8')
            labeled_update = capture_refresh(copy.deepcopy(catalog), labeled)
            for item in labeled_update['items']:
                label = next(link['title'] for link in item['links'] if link['kind'] == 'video')
                if label in by_label:
                    assert item['id'] == by_label[label], 'anchor-only segment keeps its ID'
                else:
                    assert item['id'] not in by_label.values(), 'new anchor gets a new ID'
    return ['same-title video timestamps and PDF pages retain their segment IDs after insertion',
            'authored extra source links do not create duplicate official rows',
            'distinct source anchor labels preserve otherwise identical segments']


def verify_source_boundaries():
    with tempfile.TemporaryDirectory(prefix='source-boundaries-regression-') as directory:
        root = Path(directory)
        page = root / 'sources/pages/course.html'
        page.parent.mkdir(parents=True)
        page.write_text("""<html><body><h2>Course Materials</h2>
          <table><tr><td>✓</td><td colspan="2">review</td><td>🔍</td><td colspan="2">overview</td></tr>
          <tr><td>def.</td><td colspan="2">definition</td><td>ex.</td><td colspan="2">example</td></tr></table>
          <table><tr><td>授課教師</td><td><a href="https://example.org/teacher">Teacher</a></td></tr>
          <tr><td>核心能力關聯</td><td><a href="https://example.org/course-map">Map</a></td></tr></table>
          <p>修課名單: <a href="https://example.org/roster.pdf">名單</a></p>
          <ul><li>When Gradient Is Small: Local Minimum and Saddle Point: <a href="https://example.org/parent.pdf">Chinese</a>
            <ul><li>Tips for Training: Batch and Momentum: <a href="https://example.org/child.pdf">English</a></li>
              <li>Tips for Training: Adaptive Learning Rate: <a href="https://example.org/child2.pdf">English</a></li></ul>
            <li>Loss Function: Classification: <a href="https://example.org/next.pdf">pdf</a></li>
          </li></ul></body></html>""", encoding='utf-8')
        course = {'id':'boundaries2026-spring', 'title':'Boundary course', 'family':'Linear Algebra',
                  'year':2026, 'term':'spring', 'url':'https://example.org/course', 'status':'indexed',
                  'html_path':'sources/pages/course.html'}
        catalog = {'courses':[course], 'videos':[], 'materials':[], 'playlists':[], 'legacy_videos':[], 'scope':{}}
        with patch.object(audit, 'ROOT', root):
            initial = capture_refresh(catalog, {'items':[]})
            assert len(initial['items']) == 4, 'legends and administrative rows are not lessons'
            assert {item['title'] for item in initial['items']} == {
                'When Gradient Is Small: Local Minimum and Saddle Point',
                'Tips for Training: Batch and Momentum',
                'Tips for Training: Adaptive Learning Rate',
                'Loss Function: Classification'
            }, 'topic subtitles stay distinct while source-link labels are omitted'
            assert {tuple(link['url'] for link in item['links']) for item in initial['items']} == {
                ('https://example.org/parent.pdf',),
                ('https://example.org/child.pdf',),
                ('https://example.org/child2.pdf',),
                ('https://example.org/next.pdf',)
            }, 'nested list items keep separate sources'
            repeated = capture_refresh(catalog, initial)
            assert {item['id'] for item in initial['items']} == {item['id'] for item in repeated['items']}
            # Earlier parsing truncated the parent title and included every child link.
            legacy_parent = copy.deepcopy(initial['items'][0])
            legacy_parent['title'] = 'When Gradient Is Small'
            legacy_parent.pop('source_title')
            legacy_parent['links'] = [copy.deepcopy(link) for item in initial['items'] for link in item['links']]
            legacy_parent['lesson_sections'] = {'parent-lesson':'existing-section'}
            legacy = {'items':[legacy_parent]}
            restored = capture_refresh(catalog, legacy)
            _, restored_items = assert_preserved(legacy, restored)
            assert len(restored_items) == 4
            assert restored_items[legacy_parent['id']]['source_title'] == 'When Gradient Is Small: Local Minimum and Saddle Point'
            assert len([item for item in restored['items'] if item['source_title'].startswith('When Gradient Is Small')]) == 1
    return ['legends and administrative rows are excluded while nested source topics remain separate',
            'colon-separated teaching subtitles remain complete and distinct',
            'restoring a truncated parent subtitle keeps its ID while separating nested topics']


if __name__ == '__main__':
    actual = verify_actual_catalog()
    changed = verify_changed_course() + verify_segment_updates() + verify_source_boundaries()
    print(json.dumps({'ok':True, 'actual_catalog':actual, 'checks':changed}, ensure_ascii=False, indent=2))
