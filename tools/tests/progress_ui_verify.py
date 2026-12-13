from __future__ import annotations
import json
import sys
from pathlib import Path
import tempfile

ROOT = (Path(__file__).resolve().parents[2] / 'course')
sys.path.insert(0, str(ROOT.parent / '.qa/deps'))
from playwright.sync_api import sync_playwright, expect

URL = (ROOT / 'index.html').as_uri()
BROWSER = next(path for path in [Path('C:/Program Files/Google/Chrome/Application/chrome.exe'), Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')] if path.is_file())
OUT = Path(tempfile.mkdtemp(prefix='hylee-progress-test-'))
OUT.mkdir(exist_ok=True)
checks, errors = [], []
with sync_playwright() as playwright:
    browser = playwright.chromium.launch(executable_path=str(BROWSER), headless=True)
    context = browser.new_context(viewport={'width': 1536, 'height': 1024}, device_scale_factor=1)
    page = context.new_page()
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.on('console', lambda message: errors.append(message.text) if message.type == 'error' else None)
    page.goto(URL, wait_until='domcontentloaded', timeout=60000)
    expect(page.locator('#main h1')).to_have_text('學習講義')
    data = page.evaluate('window.PRODUCTION')
    expected = data['summary']
    assert page.locator('.production-stats strong').all_text_contents() == [format(expected[k], ',') for k in ['total', 'complete', 'started', 'unstarted']]
    page.locator('.production-home-heading a').click()
    expect(page.locator('#main h1')).to_have_text('製作進度')
    expect(page.locator('.production-results-top .result-count')).to_have_text(format(expected['total'], ',') + ' 支影片')
    expect(page.locator('#production-remaining')).to_have_text('剩 ' + format(expected['remaining'], ',') + ' 支')
    assert page.title() == '李宏毅・學習講義'
    assert page.locator('.production-list li.production-row').count() == min(expected['total'], 60)
    checks.append('Homepage and progress totals match built coverage; 60 rows initially')
    page.screenshot(animations='disabled',path=str(OUT / 'production-desktop.png'))
    if expected['total'] > 60:
        page.locator('#more-production').click()
        assert page.locator('.production-list li.production-row').count() == min(expected['total'], 120)
    page.locator('#production-status').select_option('complete')
    assert page.locator('.production-list li.production-row').count() == min(expected['complete'], 60)
    page.locator('#production-status').select_option('remaining')
    expect(page.locator('.production-results-top .result-count')).to_have_text(format(expected['remaining'], ',') + ' 支影片')
    checks.append('Load-more and complete/remaining status filters')
    page.locator('#production-status').select_option('')
    page.locator('#production-course').select_option('__unassigned')
    unassigned = [video for video in data['videos'] if not video['courses']]
    expect(page.locator('.production-results-top .result-count')).to_have_text(format(len(unassigned), ',') + ' 支影片')
    checks.append('Channel-only videos remain visible')
    page.locator('#production-course').select_option('')
    page.locator('#production-kind').select_option('legacy-video')
    legacy = [video for video in data['videos'] if 'legacy-video' in video['categories']]
    expect(page.locator('.production-results-top .result-count')).to_have_text(format(len(legacy), ',') + ' 支影片')
    checks.append('Legacy videos are included in total and can be filtered')
    page.locator('#production-kind').select_option('')

    page.locator('#production-course').select_option('')
    selected = next((video for video in data['videos'] if 'tutorial' in video['categories'] and video['courses']), None)
    if selected:
        page.locator('#production-course').select_option(selected['courses'][0])
        page.locator('#production-kind').select_option('tutorial')
        expected_ids = {video['id'] for video in data['videos'] if selected['courses'][0] in video['courses'] and 'tutorial' in video['categories']}
        actual_ids = page.locator('.production-row').evaluate_all('(rows)=>rows.map(row=>row.dataset.productionId)')
        assert set(actual_ids).issubset(expected_ids) and len(actual_ids) == min(len(expected_ids), 60)
        page.locator('#production-query').fill(selected['id'])
        expect(page.locator('.production-row')).to_have_count(1)
        page.reload(wait_until='domcontentloaded', timeout=60000)
        expect(page.locator('#production-query')).to_have_value(selected['id'])
        expect(page.locator('#production-course')).to_have_value(selected['courses'][0])
        expect(page.locator('#production-kind')).to_have_value('tutorial')
        expect(page.locator('.production-row')).to_have_count(1)
        checks.append('Course/TA/search filters combine and survive reload')
    page.goto(URL + '#/progress?mode=items&kind=assignment', wait_until='domcontentloaded', timeout=60000)
    expected_items = [item for item in data['items'] if 'assignment' in item['categories']]
    expect(page.locator('.production-results-top .result-count')).to_have_text(format(len(expected_items), ',') + ' 項內容')
    checks.append('Official assignment rows appear independently of video availability')
    no_link = next((item for item in data['items'] if item['availability'] == 'no-public-link'), None)
    if no_link:
        page.goto(URL + '#/progress?mode=items&q=' + no_link['id'], wait_until='domcontentloaded', timeout=60000)
        expect(page.locator('.production-row')).to_have_count(1)
        page.locator('.production-row-details summary').click()
        expect(page.locator('.production-row-details')).to_contain_text('官方頁面尚未提供公開連結')
        checks.append('Official entries without public links remain listed')
    asr_row = next((video for video in data['videos'] if video.get('local_asr_available')), None)
    assert asr_row, 'Completed local ASR should be indexed in production data'
    page.goto(URL + '#/progress?q=' + asr_row['id'], wait_until='domcontentloaded', timeout=60000)
    expect(page.locator('.production-row')).to_have_count(1)
    page.locator('.production-row-details summary').click()
    expect(page.locator('.production-evidence')).to_contain_text('本機轉錄')
    if not asr_row['subtitle_available'] and asr_row['subtitle_status'] == 'no_public_subtitle':
        expect(page.locator('.production-evidence')).to_contain_text('無公開字幕')
    checks.append('Local ASR appears alongside the original public subtitle status')
    resource_item = next((item for item in data['items'] if any(link.get('source') == 'pdf-annotation' for link in item['links'])), None)
    assert resource_item, 'Official PDF resource links should be included'
    page.goto(URL + '#/progress?mode=items&q=' + resource_item['id'], wait_until='domcontentloaded', timeout=60000)
    expect(page.locator('.production-row')).to_have_count(1)
    page.locator('.production-row-details summary').click()
    actual_links = page.locator('.production-resources a').evaluate_all('(links)=>links.map(link=>link.getAttribute("href"))')
    assert len(actual_links) == len(set(actual_links))
    assert {link['url'] for link in resource_item['links']}.issubset(actual_links)
    checks.append('Official PDF resources appear in the correct course item with deduplicated URLs')
    page.goto(URL + '#/progress?mode=items&kind=assignment&course=ml2021-spring', wait_until='domcontentloaded', timeout=60000)
    page.screenshot(animations='disabled',path=str(OUT / 'production-assignments-desktop.png'))
    page.goto(URL + '#/progress', wait_until='domcontentloaded', timeout=60000)
    linked_row = next((video for video in data['videos'] if video['ready_lesson_ids']), None)
    assert linked_row
    page.locator('#production-query').fill(linked_row['id'])
    target = linked_row['ready_lesson_ids'][0]
    page.locator('.production-row-actions a[href="#/lesson/' + target + '"]').click()
    expect(page.locator('#lesson-note')).to_be_visible()
    page.locator('#lesson-note').fill('進度頁驗收：保留我的閱讀進度。')
    page.wait_for_function("id => JSON.parse(localStorage.getItem('hylee-study-notes-v1')).notes[id] === '進度頁驗收：保留我的閱讀進度。'", arg=target)
    page.locator('.reader-end [data-complete]').click()
    page.goto(URL + '#/progress', wait_until='domcontentloaded', timeout=60000)
    page.goto(URL + '#/lesson/' + target, wait_until='domcontentloaded', timeout=60000)
    expect(page.locator('#lesson-note')).to_have_value('進度頁驗收：保留我的閱讀進度。')
    expect(page.locator('.reader-end [data-complete]')).to_have_attribute('aria-pressed', 'true')
    checks.append('Progress row opens linked lesson; personal notes and read status preserved')
    page.set_viewport_size({'width': 390, 'height': 844})
    for route, filename in [('#/', 'production-home-mobile.png'), ('#/progress', 'production-mobile.png'),
                             ('#/progress?mode=items&kind=assignment&course=ml2021-spring', 'production-assignments-mobile.png'), ('#/progress?mode=items&q=' + resource_item['id'], 'production-resources-mobile.png')]:
        page.goto(URL + route, wait_until='domcontentloaded', timeout=60000)
        page.wait_for_selector('#main h1')
        if filename == 'production-resources-mobile.png':
            page.locator('.production-row-details summary').click()
            page.locator('.production-resources').scroll_into_view_if_needed()
        dimensions = page.evaluate('({width:innerWidth,scroll:document.documentElement.scrollWidth})')
        assert dimensions['scroll'] <= dimensions['width'] + 1, (route, dimensions)
        page.screenshot(animations='disabled',path=str(OUT / filename))
    page.locator('.production-courses summary').click()
    dimensions = page.evaluate('({width:innerWidth,scroll:document.documentElement.scrollWidth})')
    assert dimensions['scroll'] <= dimensions['width'] + 1, dimensions
    page.screenshot(animations='disabled',path=str(OUT / 'production-courses-mobile.png'))
    page.locator('#production-query').fill('no-such-hylee-item-98532')
    expect(page.locator('.production-list .production-row')).to_have_count(0)
    expect(page.locator('.empty-state')).to_have_text('沒有符合篩選的項目。')
    page.locator('#production-reset').click()
    expect(page.locator('#production-query')).to_have_value('')
    assert page.locator('.production-row').count() > 0
    checks.append('390px home, video list, assignment list, expanded course list fit; clear filters restores results')
    context.close()
    browser.close()
assert not errors, errors
report = {'ok': True, 'browser': str(BROWSER), 'url': URL, 'viewports': [[1536, 1024], [390, 844]],
          'checks': checks, 'javascript_errors': errors, 'summary': expected,
          'screenshots': [path.name for path in OUT.glob('production-*.png')]}
(OUT / 'production-ui-verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(report, ensure_ascii=False, indent=2))
